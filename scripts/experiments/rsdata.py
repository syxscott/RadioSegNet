# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验：数据准备与划分。

相对 v2 的改动（回应代码评审）:
  1. **返回 padding 掩膜**：letterbox 的补零区在 loss 与指标里必须 mask 掉，
     否则大面积黑边会拉高背景 IoU、并在边界任务里制造伪边缘。
  2. **编解码/letterbox 统一走 common.py**，不再各文件各写一份。
  3. **新增 `split_ids_specimen_disjoint`**：域适应用的 ft_pool / ft_eval 按**标本号**
     分组切分，避免同一标本的两张图分到两边（xiao2021 的 S2_M/S2_N 就是同一标本）。
  4. **新增 `evaluable_attributes(coco, ids, min_n, min_distinct)`**：可按任意
     id 集合（train / val / test）动态判方差，不再只判 train。
"""
import os, io, json, random
import numpy as np
from PIL import Image

from common import ann_to_mask, letterbox, letterbox_mask, REPO_ROOT

DATASET = os.environ.get("RS_DATASET", os.path.join(REPO_ROOT, "dataset"))
IMG_DIR = os.path.join(DATASET, "images")
CACHE_DIR = os.environ.get("RS_CACHE", os.path.join(REPO_ROOT, "data", "experiments", "cache"))
_CACHE = {}


def load_coco():
    with io.open(os.path.join(DATASET, "annotations.json"), encoding="utf-8") as f:
        return json.load(f)


def class_names(coco):
    return [c["name"] for c in coco["categories"]]


def prepare(size, force=False, mode="letterbox"):
    """返回 (imgs uint8[N,s,s], labs uint8[N,s,s], masks bool[N,s,s], ids list[int])。

    masks[i] 为 True 的像素才是真实图像区；False 是 letterbox 补零区，
    训练 loss 与评估指标都必须排除。
    """
    key = (size, force, mode)
    if key in _CACHE:
        return _CACHE[key]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, "cache_%d_%s.npz" % (size, mode))
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        _CACHE[key] = (z["imgs"], z["labs"], z["masks"], list(z["ids"]))
        return _CACHE[key]

    coco = load_coco()
    cats = coco["categories"]
    # 叠加优先级：ignore_region 最低（先写，被别的类覆盖）；其余按 categories 顺序。
    # **注意**：这是互斥 softmax 的口径 —— 空间上重叠的类（zone 在 core 内部）
    # 后写的会覆盖先写的。要保留小类请用 run_mt.py 的拆头方案。
    prio = {c["id"]: (0 if c["name"] == "ignore_region" else 1 + i)
            for i, c in enumerate(cats)}
    idx = {c["id"]: i + 1 for i, c in enumerate(cats)}

    byimg = {}
    for a in coco["annotations"]:
        byimg.setdefault(a["image_id"], []).append(a)

    imgs, labs, masks, ids = [], [], [], []
    for im in sorted(coco["images"], key=lambda x: x["id"]):
        H, W = im["height"], im["width"]
        lab = np.zeros((H, W), dtype=np.uint8)
        for a in sorted(byimg.get(im["id"], []), key=lambda a: prio[a["category_id"]]):
            m = ann_to_mask(a["segmentation"], H, W) > 0
            lab[m] = idx[a["category_id"]]
        lab = letterbox(lab, size, fill=0, is_label=True)
        with Image.open(os.path.join(DATASET, im["file_name"])) as f:
            g0 = np.asarray(f.convert("L"))
        # 掩膜必须用**原图**尺寸算，用 letterbox 后的 (size,size) 算会恒为全 True
        m = letterbox_mask(g0, size)
        g = letterbox(g0, size, fill=0, is_label=False)
        imgs.append(g); labs.append(lab); masks.append(m); ids.append(im["id"])
    imgs = np.stack(imgs); labs = np.stack(labs)
    masks = np.stack(masks); ids = np.asarray(ids)
    np.savez_compressed(cache, imgs=imgs, labs=labs, masks=masks, ids=ids)
    _CACHE[key] = (imgs, labs, masks, list(ids))
    return _CACHE[key]


def split_ids(coco, mode, seed=20261223, n_val=2, n_test=3):
    """返回 dict('train'|'val'|'test' -> [image_id...])。

    mode:
      literature   —— 按文献隔离（dataset/splits.json）
      plateheldout —— 在 xy2022 内部按**图版整体**留出（同图版不跨 split）
      indomain     —— plateheldout 的旧名，保留为别名
    """
    imgs = coco["images"]
    by_name = {im["file_name"].split("/", 1)[1]: im["id"] for im in imgs}
    if mode == "literature":
        with io.open(os.path.join(DATASET, "splits.json"), encoding="utf-8") as f:
            sp = json.load(f)
        return {k: [by_name[f] for f in sp[k]] for k in ("train", "val", "test")}
    if mode in ("plateheldout", "indomain"):
        xy = [im for im in imgs if im["source"] == "xy2022"]
        plates = sorted({im["plate_id"] for im in xy})
        sh = plates[:]
        random.Random(seed).shuffle(sh)
        te = sh[:n_test]; va = sh[n_test:n_test + n_val]; tr = sh[n_test + n_val:]
        out = {"train": [], "val": [], "test": []}
        for im in xy:
            if im["plate_id"] in tr: out["train"].append(im["id"])
            elif im["plate_id"] in va: out["val"].append(im["id"])
            else: out["test"].append(im["id"])
        return out
    raise ValueError(mode)


def split_plates(coco, mode, seed=20261223, n_val=2, n_test=3):
    """返回 dict(name -> 该 split 用到的图版清单)，用于结果可复述。"""
    byid = {im["id"]: im for im in coco["images"]}
    if mode == "specimen":
        sp = specimen_groups(coco, "plateheldout", seed=seed)
    else:
        sp = split_ids(coco, mode, seed=seed, n_val=n_val, n_test=n_test)
    return {k: sorted({byid[v]["plate_id"] for v in ids}) for k, ids in sp.items()}


def specimen_groups(coco, mode, seed=20261223, n_val=2, n_test=3):
    """按**标本号**分组留出（同标本不跨 split）。

    **它防的是「同一标本多图」泄漏，不防「同一图版成像风格」泄漏** ——
    同一图版上的不同标本共享 SEM 拍摄批次、底噪与对比度。
    要防后者请用 plateheldout。两者防的是不同维度，不能简单说谁「最严格」。
    """
    imgs = coco["images"]
    xy = [im for im in imgs if im["source"] == "xy2022"]
    groups = {}
    for im in xy:
        groups.setdefault(im["specimen_id"], []).append(im)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n = len(keys)
    n_test_g = max(1, int(round(n * 0.15)))
    n_val_g = max(1, int(round(n * 0.10)))
    te = keys[:n_test_g]; va = keys[n_test_g:n_test_g + n_val_g]; tr = keys[n_test_g + n_val_g:]
    out = {"train": [], "val": [], "test": []}
    for k in tr: out["train"] += [im["id"] for im in groups[k]]
    for k in va: out["val"] += [im["id"] for im in groups[k]]
    for k in te: out["test"] += [im["id"] for im in groups[k]]
    return out


def split_ids_specimen_disjoint(coco, ids, seed=0, frac=0.5):
    """把给定 id 集合按**标本号**分成两半（域适应的 ft_pool / ft_eval 用）。

    随机按面板切会把同一标本的两张图分到两边（xiao2021 的 S2_M / S2_N 是同一标本
    ST1-2_i026），微调时看到一张、评估时看到另一张，等于泄漏。
    """
    byid = {im["id"]: im for im in coco["images"]}
    groups = {}
    for i in ids:
        groups.setdefault(byid[i]["specimen_id"], []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_a = max(1, int(round(len(keys) * frac)))
    a, b = keys[:n_a], keys[n_a:]
    return ([i for k in a for i in groups[k]], [i for k in b for i in groups[k]])


def attributes(coco):
    """逐面板的图像级属性表（用于属性分类任务）。"""
    rows = []
    for im in coco["images"]:
        at = im.get("attributes") or {}
        rows.append({
            "id": im["id"], "source": im["source"],
            "view": at.get("view"),
            "illumination": at.get("illumination"),
            "specimen_state": at.get("specimen_state"),
            "perforation": at.get("perforation"),
            "preservation": at.get("preservation"),
            "pore_status": at.get("pore_status"),
            "dimorphism_type": at.get("dimorphism_type"),
            "orientation_known": at.get("orientation_known"),
            "dorsal_side": at.get("dorsal_side"),
            "wing_side_verified": at.get("wing_side_verified"),
        })
    return rows


ATTR_KEYS = ["view", "illumination", "specimen_state", "preservation", "dimorphism_type",
             "perforation", "pore_status", "orientation_known", "dorsal_side",
             "wing_side_verified"]


def evaluable_attributes(coco, ids, min_n=20, min_distinct=2):
    """返回在**给定 id 集合内**有方差的属性。

    判据是「这个集合内有 >=min_distinct 个取值且 >=min_n 个非空样本」。
    训练时传 train ids；评估前还应分别传 val / test ids 检查是否退化成常量
    （test 退化成单值会让 macroF1 恒为 1 或 0，产生误导）。
    """
    byid = {im["id"]: im for im in coco["images"]}
    out = []
    for k in ATTR_KEYS:
        vals = []
        for i in ids:
            v = (byid[i].get("attributes") or {}).get(k)
            if v is not None:
                vals.append(str(v))
        if len(vals) >= min_n and len(set(vals)) >= min_distinct:
            out.append(k)
    return out


def attribute_degenerate(coco, ids):
    """返回在给定集合内**退化成常量**的属性（评估时应当排除或单独标注）。"""
    byid = {im["id"]: im for im in coco["images"]}
    out = []
    for k in ATTR_KEYS:
        vals = [str((byid[i].get("attributes") or {}).get(k))
                for i in ids if (byid[i].get("attributes") or {}).get(k) is not None]
        if len(vals) >= 20 and len(set(vals)) < 2:
            out.append((k, vals[0], len(vals)))
    return out

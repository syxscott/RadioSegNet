# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验：数据准备与划分（v4）。

**v4 的根因修复**：v3 及之前 `prepare()` 把 17 个类按 prio 顺序画到**同一张 2D 数组**上
（`lab[m] = idx[...]`），而 zone 类（prio 14-17）嵌套在 shell（prio 1）内部、
shell_boundary（prio 8）又在 shell 内部，于是后写的类把先写的**整块覆盖**。
实测 xiao2021 的 `shell` 单通道残留 **0 px**（逐类 113 624 px）、
`shell_boundary` 残留 **0 px**（逐类 2 256 px）—— 边界任务的 GT 被抹掉了。

现在 `prepare()` 返回**逐类二值栈** `multi[N, C, s, s]`（bool），
由调用方按自己的需要合成单通道（`to_single`）或按头切分（`head_maps`），
**绝不先压平再拆分**。

其它 v4 修复:
  * `attributes()` 按 id 排序，与 `prepare()` 的下标严格对齐（否则属性会静默错位）
  * 缓存文件名带 schema 版本，避免读到旧格式的 npz
  * `specimen_groups` / `split_ids_specimen_disjoint` 按归一化标本号分组
    （去空白 + 大写），与 `verify_dataset_metadata.py` 同口径
  * `evaluable_attributes` 可传任意 id 集合；`attribute_degenerate` 检查 val/test
"""
import os, io, json, random, re
import numpy as np
from PIL import Image

from common import ann_to_mask, letterbox, letterbox_mask, REPO_ROOT

DATASET = os.environ.get("RS_DATASET", os.path.join(REPO_ROOT, "dataset"))
IMG_DIR = os.path.join(DATASET, "images")
CACHE_DIR = os.environ.get("RS_CACHE", os.path.join(REPO_ROOT, "data", "experiments", "cache"))
_CACHE = {}

# 缓存 schema 版本：改这里会让旧缓存自动失效。
# v5：shell_boundary 改成 letterbox 之后重算，旧缓存里的破碎边界必须作废。
CACHE_SCHEMA = "v5-multi"


def load_coco():
    with io.open(os.path.join(DATASET, "annotations.json"), encoding="utf-8") as f:
        return json.load(f)


def class_names(coco):
    return [c["name"] for c in coco["categories"]]


def norm_specimen(s):
    """标本号归一化：去空白 + 大写。与 verify_dataset_metadata.py 同口径。"""
    return re.sub(r"\s+", "", str(s)).upper()


def prepare(size, force=False):
    """返回 (imgs, multi, masks, ids)。

    imgs  : uint8  [N, s, s]        灰度图（letterbox 补零）
    multi : bool   [N, C, s, s]     **逐类二值栈**，C = 类别数；multi[i, c] 是第 c 类的掩膜
    masks : bool   [N, s, s]        有效区（letterbox 补零区为 False）
    ids   : list   与 imgs/multi/masks 下标严格对齐的 image_id
    """
    key = (size, force)
    if key in _CACHE:
        return _CACHE[key]
    os.makedirs(CACHE_DIR, exist_ok=True)
    # 缓存名里带 annotations.json 的短哈希：重建数据集后旧缓存自动失效，
    # 不会静默读到上一版（v3 曾因 9940 -> 9950 而读到旧缓存）。
    import hashlib
    _ann = os.path.join(DATASET, "annotations.json")
    if os.path.exists(_ann):
        with open(_ann, "rb") as _f:
            _h = hashlib.sha256(_f.read()).hexdigest()[:10]
    else:
        _h = "noann"
    cache = os.path.join(CACHE_DIR, "cache_%s_%d_%s.npz" % (CACHE_SCHEMA, size, _h))
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        _CACHE[key] = (z["imgs"], z["multi"], z["masks"], list(z["ids"]))
        return _CACHE[key]

    coco = load_coco()
    cats = coco["categories"]
    idx = {c["id"]: i for i, c in enumerate(cats)}          # 0-based 通道号
    byimg = {}
    for a in coco["annotations"]:
        byimg.setdefault(a["image_id"], []).append(a)

    imgs, multi, masks, ids = [], [], [], []
    for im in sorted(coco["images"], key=lambda x: x["id"]):
        H, W = im["height"], im["width"]
        m = np.zeros((len(cats), H, W), dtype=bool)
        for a in byimg.get(im["id"], []):
            m[idx[a["category_id"]]] |= (ann_to_mask(a["segmentation"], H, W) > 0)
        # 细目标（transverse_band / constriction / caveal_rib / pore / surface_hollow）
        # 在 xiao2021（约 1000 px -> 256）下用 NEAREST 会大量断裂/消失。
        # 缩小时改用 INTER_AREA 再阈值化，能保住细结构；放大时仍用 NEAREST。
        import cv2
        def _rs(mask):
            h, w = mask.shape
            s = min(size / float(h), size / float(w))
            if s >= 1.0:
                return letterbox(mask.astype(np.uint8), size, fill=0, is_label=True) > 0
            nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
            r = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_AREA)
            out = np.zeros((size, size), dtype=bool)
            y0, x0 = (size - nh) // 2, (size - nw) // 2
            out[y0:y0 + nh, x0:x0 + nw] = r > 0
            return out
        m = np.stack([_rs(m[c]) for c in range(len(cats))])
        # **边界必须在 letterbox 之后重算**：原始分辨率下 1 px 宽的 shell_boundary
        # 用 NEAREST 缩到 256（xiao2021 约 1/4 尺度）会丢 3/4 像素、碎成离散点；
        # 而 xy2022 原图只有 150-200 px，缩到 256 反而是放大。跨来源对比会失真。
        # 改成「shell 先 letterbox，再在 256 上做 3x3 腐蚀取壳壁带」，
        # 三个来源在模型输入分辨率下都是连续的 1 px 边界。
        import cv2
        # m 的第 1 维就是 cats 的顺序，直接用位置索引（不要再过 idx，那是 category_id -> 位置）
        _names = [c["name"] for c in cats]
        sh = m[_names.index("shell")].astype(np.uint8)
        er = cv2.erode(sh, np.ones((3, 3), np.uint8))
        m[_names.index("shell_boundary")] = (sh & (1 - er)) > 0
        with Image.open(os.path.join(DATASET, im["file_name"])) as f:
            g0 = np.asarray(f.convert("L"))
        pad = letterbox_mask(g0, size)
        g = letterbox(g0, size, fill=0, is_label=False)
        imgs.append(g); multi.append(m); masks.append(pad); ids.append(im["id"])
    imgs = np.stack(imgs); multi = np.stack(multi)
    masks = np.stack(masks); ids = np.asarray(ids)
    np.savez_compressed(cache, imgs=imgs, multi=multi, masks=masks, ids=ids)
    _CACHE[key] = (imgs, multi, masks, list(ids))
    return _CACHE[key]


def to_single(multi_i, names, classes, priority=None):
    """把某一帧的逐类栈合成单通道标签图。

    classes : 要保留的类名列表（其余当背景）
    priority: 覆盖顺序，**后写的覆盖先写的**；默认 ignore_region 最低、其余按 classes 顺序。
              只在 classes 内的类之间需要区分时才有意义。
    """
    out = np.zeros(multi_i.shape[1:], dtype=np.uint8)
    order = priority if priority is not None else (
        [c for c in ["ignore_region"] if c in classes] +
        [c for c in classes if c != "ignore_region"])
    # **写局部类号（1..len(classes)），不是全局类号**。
    # 写全局号的话，传 zone 4 类会写出 14..17，n_cls=5 的 cross_entropy 直接 CUDA 越界。
    local = {cname: i + 1 for i, cname in enumerate(classes)}
    for cname in order:
        if cname not in local:
            continue
        out[multi_i[names.index(cname)]] = local[cname]
    return out


def head_maps(multi_i, names, heads):
    """按 task_group 切出每个头的单通道标签图（各自独立，互不覆盖）。"""
    out = {}
    for h, classes in heads.items():
        m = np.zeros(multi_i.shape[1:], dtype=np.uint8)
        for k, cname in enumerate(classes, 1):
            m[multi_i[names.index(cname)]] = k
        out[h] = m
    return out


def split_ids(coco, mode, seed=20261223, n_val=2, n_test=3, dedup=False):
    """返回 dict('train'|'val'|'test' -> [image_id...])。

    **划分种子与训练种子是两件事**：这里默认 20261223（与 README/diag.py 一致），
    调用方若要多次重划分交叉验证，请显式传 split_seed，不要复用训练 seed。

    dedup=True 时，从 train 里剔除与 val/test **重复标本**（duplicate_group）的面板。
    literature 划分下有 8 组跨 split 重复（DUP003..007/009 跨 xiao2017<->xy2022，
    DUP010/011 跨 xiao2021<->xy2022），不剔除就是评估泄漏。
    """
    imgs = coco["images"]
    by_name = {im["file_name"].split("/", 1)[1]: im["id"] for im in imgs}
    if mode == "literature":
        with io.open(os.path.join(DATASET, "splits.json"), encoding="utf-8") as f:
            sp = json.load(f)
        out = {k: [by_name[f] for f in sp[k]] for k in ("train", "val", "test")}
        if dedup:
            byid = {im["id"]: im for im in imgs}
            held = set()
            for k in ("val", "test"):
                for i in out[k]:
                    held.add(byid[i].get("duplicate_group") or "")
            held.discard("")
            out["train"] = [i for i in out["train"]
                            if (byid[i].get("duplicate_group") or "") not in held]
        return out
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
    byid = {im["id"]: im for im in coco["images"]}
    if mode == "specimen":
        sp = specimen_groups(coco, seed=seed)
    else:
        sp = split_ids(coco, mode, seed=seed, n_val=n_val, n_test=n_test)
    return {k: sorted({byid[v]["plate_id"] for v in ids}) for k, ids in sp.items()}


def specimen_groups(coco, seed=20261223):
    """按**归一化标本号**分组留出（同标本不跨 split）。

    防的是「同一标本多图」泄漏；**不防**「同一图版成像风格」泄漏（那要用 plateheldout）。
    """
    imgs = coco["images"]
    xy = [im for im in imgs if im["source"] == "xy2022"]
    groups = {}
    for im in xy:
        groups.setdefault(norm_specimen(im["specimen_id"]), []).append(im)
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
    """把给定 id 集合按**归一化标本号**分成两半（域适应的 ft_pool / ft_eval 用）。"""
    byid = {im["id"]: im for im in coco["images"]}
    groups = {}
    for i in ids:
        groups.setdefault(norm_specimen(byid[i]["specimen_id"]), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_a = max(1, int(round(len(keys) * frac)))
    a, b = keys[:n_a], keys[n_a:]
    return ([i for k in a for i in groups[k]], [i for k in b for i in groups[k]])


def attributes(coco):
    """逐面板属性表。**按 id 排序**，与 prepare() 的下标严格对齐。"""
    rows = []
    for im in sorted(coco["images"], key=lambda x: x["id"]):
        at = im.get("attributes") or {}
        rows.append({
            "id": im["id"], "source": im["source"],
            "view": at.get("view"), "illumination": at.get("illumination"),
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
    """返回在**给定 id 集合内**有方差的属性。"""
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


def attribute_degenerate(coco, ids, min_n=1):
    """返回在给定集合内**退化成常量**的属性（评估时应当排除或单独标注）。"""
    byid = {im["id"]: im for im in coco["images"]}
    out = []
    for k in ATTR_KEYS:
        vals = [str((byid[i].get("attributes") or {}).get(k))
                for i in ids if (byid[i].get("attributes") or {}).get(k) is not None]
        if len(vals) >= min_n and len(set(vals)) < 2:
            out.append((k, vals[0], len(vals)))
    return out

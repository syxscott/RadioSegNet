# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验：数据准备与划分（v2，修掉本轮实验暴露的设计缺陷）。

相对 v1 的改动:
  1. **letterbox 而非拉伸**：原实现把变尺寸面板直接 resize 到 size×size，
     实测长宽比 w/h 从 0.16 到 1.93，拉伸最多 6.34 倍 —— 标本被压扁/拉长。
     现在等比缩放到能放进 size×size，再居中补零。
  2. **划分改名**：`indomain` → `plateheldout`（按图版留出，不是同分布）。
     `indomain` 保留为别名，旧结果仍可读。
  3. **多种子划分**：`split_ids(..., seed=...)`，可跑多个 plate 划分给误差棒。
  4. **按标本分组**：`specimen_groups()` 用于「同标本不跨 split」的严格评估。
"""
import os, io, json, random
import numpy as np
from PIL import Image

DATASET = os.environ.get("RS_DATASET", "/root/radioseg/dataset")
IMG_DIR = os.path.join(DATASET, "images")
# 缓存**不能**写进 dataset/ —— 数据集目录必须整洁（无过程文件）。
CACHE_DIR = os.environ.get("RS_CACHE", os.path.join(os.path.dirname(DATASET), "cache"))
_CACHE = {}


def load_coco():
    with io.open(os.path.join(DATASET, "annotations.json"), encoding="utf-8") as f:
        return json.load(f)


def decode_rle(seg, h, w):
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in seg["counts"]:
        c = int(c)
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((h, w), order="F")


def decode_poly(seg, h, w):
    import cv2
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


def ann_to_mask(seg, h, w):
    return decode_rle(seg, h, w) if isinstance(seg, dict) else decode_poly(seg, h, w)


def class_names(coco):
    return [c["name"] for c in coco["categories"]]


def letterbox(arr, size, fill=0, is_label=False):
    """等比缩放到能放进 size×size，再居中补零（不拉伸）。"""
    h, w = arr.shape
    s = min(size / float(h), size / float(w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    interp = Image.NEAREST if is_label else Image.BILINEAR
    r = np.asarray(Image.fromarray(arr).resize((nw, nh), interp))
    out = np.full((size, size), fill, dtype=arr.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def prepare(size, force=False, mode="letterbox"):
    """返回 (imgs uint8[N,size,size], labs uint8[N,size,size], ids list[int])。"""
    key = (size, force, mode)
    if key in _CACHE:
        return _CACHE[key]
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, "cache_%d_%s.npz" % (size, mode))
    if os.path.exists(cache) and not force:
        z = np.load(cache)
        _CACHE[key] = (z["imgs"], z["labs"], list(z["ids"]))
        return _CACHE[key]

    coco = load_coco()
    cats = coco["categories"]
    prio = {c["id"]: (0 if c["name"] == "ignore_region" else 1 + i)
            for i, c in enumerate(cats)}
    idx = {c["id"]: i + 1 for i, c in enumerate(cats)}

    byimg = {}
    for a in coco["annotations"]:
        byimg.setdefault(a["image_id"], []).append(a)

    imgs, labs, ids = [], [], []
    for im in sorted(coco["images"], key=lambda x: x["id"]):
        H, W = im["height"], im["width"]
        lab = np.zeros((H, W), dtype=np.uint8)
        for a in sorted(byimg.get(im["id"], []), key=lambda a: prio[a["category_id"]]):
            m = ann_to_mask(a["segmentation"], H, W) > 0
            lab[m] = idx[a["category_id"]]
        lab = letterbox(lab, size, fill=0, is_label=True)
        with Image.open(os.path.join(DATASET, im["file_name"])) as f:
            g = np.asarray(f.convert("L"))
        g = letterbox(g, size, fill=0, is_label=False)
        imgs.append(g); labs.append(lab); ids.append(im["id"])
    imgs = np.stack(imgs); labs = np.stack(labs); ids = np.asarray(ids)
    np.savez_compressed(cache, imgs=imgs, labs=labs, ids=ids)
    _CACHE[key] = (imgs, labs, list(ids))
    return _CACHE[key]


def split_ids(coco, mode, seed=20261223, n_val=2, n_test=3):
    """返回 dict('train'|'val'|'test' -> [image_id...])。

    mode:
      literature  —— 按文献隔离（dataset/splits.json）
      plateheldout —— 在 xy2022 内部按**图版整体**留出（同图版不跨 split）
      indomain    —— plateheldout 的旧名，保留为别名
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
    """返回 dict(name -> 该 split 用到的图版清单)，用于结果可复述。

    mode='specimen' 走 specimen_groups（按标本号分组），不能走 split_ids。
    """
    byid = {im["id"]: im for im in coco["images"]}
    if mode == "specimen":
        sp = specimen_groups(coco, "plateheldout", seed=seed)
    else:
        sp = split_ids(coco, mode, seed=seed, n_val=n_val, n_test=n_test)
    return {k: sorted({byid[v]["plate_id"] for v in ids}) for k, ids in sp.items()}


def specimen_groups(coco, mode, seed=20261223, n_val=2, n_test=3):
    """严格评估：把同一标本的所有面板并到同一 split（按标本号分组，不按图版）。

    与 plateheldout 的区别：plateheldout 保证同图版不跨 split，但同一标本仍可能
    通过重复成图跨 split（实测 8 组）。本函数按 specimen_id 分组，彻底消除该泄漏。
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


def evaluable_attributes(coco, train_ids):
    """只返回**在实际 train split 内有方差**的属性。

    判据不是「某个来源内有方差」，而是「训练集内有方差」——
    模型只能从 train 学，train 里是常量的属性学不到任何东西。
    实测：preservation 在 xy2022 全 moderate、在 xiao2021/xiao2017 全 good，
    按来源看「有方差」，但按 literature 划分的 train（=xy2022）看是常量。
    """
    byid = {im["id"]: im for im in coco["images"]}
    keys = ["view", "illumination", "specimen_state", "preservation", "dimorphism_type",
            "perforation", "pore_status", "orientation_known", "dorsal_side",
            "wing_side_verified"]
    out = []
    for k in keys:
        vals = []
        for i in train_ids:
            v = (byid[i].get("attributes") or {}).get(k)
            if v is not None:
                vals.append(str(v))
        if len(set(vals)) >= 2 and len(vals) >= 20:
            out.append(k)
    return out

# -*- coding: utf-8 -*-
"""标注规范化：修掉本轮实验暴露出的三类标注缺陷。

  1. merge_multi_instance —— 把违反「1 per specimen」的类（**只有 shell / apical_portion**）
     在同一面板内的多条标注合并成一条（掩膜并集）。
     实测：xiao2021 有 13 个面板 shell 是 2-4 条、1 个面板 apical_portion 2 条。
     **aperture 不合并** —— 手册 §4.6 规定其实例数为 0-2
     （Takemura 1999 记录 Follicucullus 有两个开口），xy2022 那 10 个面板的
     2 条 aperture 是合法的，保留。
  2. recompute_boundary —— 用**统一口径**重算 shell_boundary：
     boundary = shell & ~erode(shell, 3x3)，即 1 px 宽的壳壁带。
     实测三个来源线宽差三个数量级（xy2022 2588 px/面板、xiao2017 1015、xiao2021 0.4），
     统一重算后三者同口径，边界任务的 Dice 才可比。
  3. mark_batch_constant_attributes —— 标出「批内常量」的图像级属性。
     实测：preservation 在 xy2022 全是 moderate、xiao2021/xiao2017 全是 good；
     dimorphism_type 在 xy2022/xiao2017 全是 unknown；perforation / pore_status
     在 xiao2021 整列为空。这些属性不能当逐面板分类目标。

所有函数都是纯函数，输入输出都是 COCO dict，便于在 build_dataset.py 里串起来。
"""
import numpy as np

# 「1 per specimen」的类：同一面板内多条标注必须合并。
#
# **只有这两个**。aperture 不在此列 —— 《标注手册》§4.6 明确写
# 「实例数：0–2。Takemura et al. (1999) 的 Follicucullus 记录
#  "Two apertures present on the lower part"，故允许 2 个」。
# v3 曾把 aperture 也合并成 1 条，那是错的（10 个面板的 2 条被误并）。
# ventral_wing / dorsal_wing 基数是 0–1，但实测每面板本来就恰好 1 条，无需合并。
MERGE_CLASSES = ("shell", "apical_portion")

# 类别 -> 任务层级。17 类混了五个层级，不能塞进同一个分割头。
TASK_GROUP = {
    "shell": "core_instance",
    "apical_portion": "core_instance",
    "ventral_wing": "core_instance",
    "dorsal_wing": "core_instance",
    "spine": "core_instance",
    "aperture": "core_instance",
    "pore": "region",
    "surface_hollow": "region",
    "pseudothorax": "zone",
    "posterior_waist": "zone",
    "pseudoabdomen": "zone",
    "basal_skirt": "zone",
    "shell_boundary": "boundary",
    "ignore_region": "stuff",
    "transverse_band": "line",
    "constriction": "line",
    "caveal_rib": "line",
}

# 类名 -> 语义说明（名实不符的类必须写清）
SEMANTICS = {
    "transverse_band": "宽度剖面谷值处的显著缩颈标记，**不是壳面横带数**",
    "constriction": "宽度剖面谷值处的显著缩颈标记，**不是壳面横带数**",
    "shell_boundary": "shell 的 1 px 壳壁带（统一口径重算），是 shell 的派生表示，不是独立标签",
    "ignore_region": "面板内非标本材料（邻标本/烧录数字/比例尺），stuff 类而非 object 类",
    "pseudothorax": "Ito 分区术语；**pseudothorax 是 apical_portion 的子集**，二者不互斥",
}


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


def rasterize(ann, h, w):
    seg = ann["segmentation"]
    return decode_rle(seg, h, w) if isinstance(seg, dict) else decode_poly(seg, h, w)


def encode_rle(mask):
    """二值掩膜 -> COCO 未压缩 RLE（列优先）。"""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    counts, prev, run = [], 0, 0
    for v in flat:
        if v == prev:
            run += 1
        else:
            counts.append(run); run = 1; prev = int(v)
    counts.append(run)
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def mask_bbox(mask):
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return [0, 0, 0, 0]
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return [x0, y0, x1 - x0 + 1, y1 - y0 + 1]


def merge_multi_instance(images, anns, cat_name):
    """把 MERGE_CLASSES 在同一面板内的多条标注合并成一条。返回 (new_anns, log)。"""
    from collections import defaultdict
    by = defaultdict(list)
    for a in anns:
        by[(a["image_id"], cat_name[a["category_id"]])].append(a)

    merged = {}
    log = []
    for (iid, cname), group in by.items():
        if cname not in MERGE_CLASSES or len(group) < 2:
            continue
        im = next(i for i in images if i["id"] == iid)
        H, W = im["height"], im["width"]
        m = np.zeros((H, W), dtype=np.uint8)
        for a in group:
            m |= rasterize(a, H, W)
        keep = dict(group[0])
        keep["segmentation"] = encode_rle(m)
        keep["area"] = int(m.sum())
        keep["bbox"] = mask_bbox(m)
        merged[group[0]["id"]] = keep
        log.append({"image_id": iid, "class": cname, "merged": len(group),
                    "area": int(m.sum())})

    # 一次性建好「被合并掉的重复条」id 集合，避免在循环里全表扫描（O(N^2)）
    drop_ids = set()
    for (iid, cname), grp in by.items():
        if cname in MERGE_CLASSES and len(grp) > 1:
            drop_ids.update(g["id"] for g in grp[1:])

    out = []
    for a in anns:
        if a["id"] in merged:
            out.append(merged[a["id"]])
        elif a["id"] in drop_ids:
            continue                       # 被合并掉的重复条
        else:
            out.append(a)
    return out, log


def recompute_boundary(images, anns, cat_name, cat_id, band_w=1):
    """用**统一口径**重算 shell_boundary：shell & ~erode(shell, (2w+1)x(2w+1))。

    默认 w=1（3x3 腐蚀 = 1 px 壳壁带），与本项目原有口径一致。

    **为什么不用尺度归一化的带宽**：xiao2017 的壳是薄壁海绵状（微 CT 切面），
    按标本直径 1% 取带宽会得到 4-5 px，而 4 px 腐蚀会把 1-2 px 厚的壳壁**整个侵蚀掉**，
    边界退化成整块壳（实测边界占壳面积 40.7%）。所以带宽必须固定在 1 px。

    代价：1 px 在不同分辨率下物理宽度不同（xy2022 约 0.98 um/px、xiao2017 无标定），
    因此**边界 Dice 只在同一来源内可比**；跨来源请对比容差边界 F1。实验里同时报告
    bF1@tol1（主指标，容差核是 3x3 方形邻域）与 bF1@tol2（跨来源更稳，建议与 tol1
    一起看）。这一点必须写进 README。

    返回 (new_anns, log)。已有的 shell_boundary 标注会被替换。
    """
    import cv2
    from collections import defaultdict
    by_img = defaultdict(list)
    for a in anns:
        by_img[a["image_id"]].append(a)

    bname = "shell_boundary"
    bid = next(cid for cid, n in cat_name.items() if n == bname)

    out = []
    log = []
    for im in images:
        H, W = im["height"], im["width"]
        group = by_img.get(im["id"], [])
        shell = np.zeros((H, W), dtype=np.uint8)
        for a in group:
            if cat_name[a["category_id"]] == "shell":
                shell |= rasterize(a, H, W)
        area = int(shell.sum())
        if area == 0:
            for a in group:
                if cat_name[a["category_id"]] != bname:
                    out.append(a)
            log.append({"image_id": im["id"], "boundary_px": 0, "band_w": 0, "shell_area": 0})
            continue
        d = 2.0 * np.sqrt(area / np.pi)
        w = int(band_w)
        k = 2 * w + 1
        er = cv2.erode(shell, np.ones((k, k), np.uint8))
        bnd = (shell & (1 - er)).astype(np.uint8)
        n_px = int(bnd.sum())
        log.append({"image_id": im["id"], "boundary_px": n_px, "band_w": w,
                    "shell_area": area, "equiv_diam": round(d, 1)})
        for a in group:
            if cat_name[a["category_id"]] == bname:
                continue                   # 旧边界丢弃
            out.append(a)
        if n_px > 0:
            out.append({"id": -1, "image_id": im["id"], "category_id": bid,
                        "segmentation": encode_rle(bnd), "area": n_px,
                        "bbox": mask_bbox(bnd), "iscrowd": 0})
    return out, log


def mark_batch_constant_attributes(images):
    """逐属性统计「是否批内常量 / 是否整列为空」，返回可写进 info 的字典。"""
    from collections import Counter, defaultdict
    keys = ["view", "illumination", "specimen_state", "preservation", "dimorphism_type",
            "perforation", "pore_status", "orientation_known", "dorsal_side",
            "wing_side_verified", "annotation_valid"]
    by_src = defaultdict(list)
    for im in images:
        by_src[im.get("source", "?")].append(im.get("attributes") or {})
    out = {}
    for k in keys:
        per = {}
        for src, rows in by_src.items():
            vals = [r.get(k) for r in rows]
            c = Counter(str(v) for v in vals)
            per[src] = {"n": len(vals), "distinct": len(c),
                        "top": c.most_common(3),
                        "constant": len(c) == 1,
                        "all_null": all(v is None for v in vals)}
        out[k] = per
    return out


def task_groups(categories):
    """给 categories 每条加 task_group / semantics 字段。"""
    out = []
    for c in categories:
        d = dict(c)
        d["task_group"] = TASK_GROUP.get(c["name"], "other")
        if c["name"] in SEMANTICS:
            d["semantics"] = SEMANTICS[c["name"]]
        out.append(d)
    return out

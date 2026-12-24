# -*- coding: utf-8 -*-
"""核心类两两互斥实测 + zone 类包含关系实测。"""
import os, sys, json, collections, itertools
import numpy as np, cv2
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

CORE = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine",
        "aperture", "ignore_region"]
ZONE = ["pseudothorax", "posterior_waist", "pseudoabdomen", "basal_skirt"]
AUX = ["transverse_band", "constriction", "shell_boundary", "caveal_rib",
       "pore", "surface_hollow"]

def rle_decode(rle):
    h, w = rle["size"]
    f = np.zeros(h * w, np.uint8); p = 0; v = 0
    for c in rle["counts"]:
        if v: f[p:p + c] = 1
        p += c; v ^= 1
    return f.reshape((h, w), order="F")

def decode(a, H, W):
    seg = a["segmentation"]
    if isinstance(seg, dict): return rle_decode(seg)
    m = np.zeros((H, W), np.uint8)
    for poly in seg:
        pts = np.round(np.array(poly, float).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m

# v6：补 xiao2021（88 面板 / 1217 条），并检查 zone / line / region 组内互斥。
# 旧版只查 xiao2017/xy2022 的 7 个 core 类，无法支撑"四组组内重叠全为 0"的结论。
GROUPS = {"core": CORE, "zone": ZONE,
          "line": ["transverse_band", "constriction", "caveal_rib"],
          "region": ["pore", "surface_hollow"]}

for tag, d in (("xiao2017", "xiao2017"), ("xiao2021", "xiao2021"), ("xy2022", "xy2022")):
    coco = json.load(open(os.path.join(PROJ, "data", "production", d, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    byimg = collections.defaultdict(list)
    for a in coco["annotations"]: byimg[a["image_id"]].append(a)
    overlap = collections.Counter(); ov_px = collections.Counter()
    zone_in = collections.Counter(); zone_out = collections.Counter()
    aux_ov = collections.Counter()
    n_img = 0
    for im in coco["images"]:
        n_img += 1
        H, W = im["height"], im["width"]
        M = {}
        for a in byimg[im["id"]]:
            nm = cat[a["category_id"]]
            M[nm] = np.maximum(M.get(nm, np.zeros((H, W), np.uint8)), decode(a, H, W))
        for gname, gcls in GROUPS.items():
            for c1, c2 in itertools.combinations(gcls, 2):
                if c1 in M and c2 in M:
                    n = int((M[c1] & M[c2]).sum())
                    if n:
                        overlap[(gname, c1, c2)] += 1; ov_px[(gname, c1, c2)] += n
        for z in ZONE:
            if z not in M: continue
            host = None
            for cand in ("shell", "apical_portion"):
                if cand in M and int((M[z] & (1 - M[cand])).sum()) == 0:
                    host = cand; break
            if host: zone_in[(z, host)] += 1
            else:
                zone_out[z] += 1
                zone_out[(z, "total_px")] += int(M[z].sum())
        for ax in AUX:
            if ax not in M: continue
            for c1 in CORE:
                if c1 in M:
                    n = int((M[ax] & M[c1]).sum())
                    if n: aux_ov[(ax, c1)] += n
    print(f"==== {tag} ({n_img} panels)")
    print("   各 task_group 组内两两重叠 非零面板数 / 总像素:")
    if not overlap:
        print("      全部为 0  (core/zone/line/region 四组组内均互斥)")
    for k, v in sorted(overlap.items(), key=lambda kv: -kv[1]):
        print(f"      {k}: {v} panels / {ov_px[k]} px")
    print("   zone 类包含关系:", dict(zone_in), " 不满足:", dict(zone_out))
    print("   aux 类与核心类重叠像素 (设计允许):", dict(sorted(aux_ov.items(), key=lambda kv: -kv[1])[:8]))

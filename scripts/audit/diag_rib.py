# -*- coding: utf-8 -*-
"""caveal_rib 零命中归因：把 tophat 壳肋检测的每一级过滤逐步计数。"""
import os, sys, json, collections
import numpy as np, cv2
from scipy import ndimage as ndi

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

panels = B.build_xy2022_panels() + B.build_xiao_panels()
stat = collections.Counter()
shapes = []
for p in panels:
    g, m = p["gray"], p["mask"]
    H, W = m.shape
    morph = B.morphotype(p["taxon"])
    stat[f"morph_{morph}"] += 1
    if morph != "albaillellaria":
        stat["skip_non_albaillellaria"] += 1
        continue
    area = float(m.sum())
    wing_all = B.find_wings2(m)
    if wing_all.sum() > 0.45 * area: wing_all = np.zeros_like(m)
    spine = B.X.find_spines(m, H, W, area, wing_all)
    spine = (spine & (1 - wing_all)).astype(np.uint8)
    wing_all = (wing_all & (1 - spine)).astype(np.uint8)
    # 复制 process2 的顶端部切分
    ws = B.X.width_profile((m & (1 - wing_all) & (1 - spine)).astype(np.uint8))
    V = B.X.valleys(ws, H, 0.07)
    cand = [(v, pp) for v, pp in V if 0.12 <= v / H <= 0.65]
    V_main = max(cand, key=lambda t: t[1])[0] if cand else int(0.30 * H)
    apical = np.zeros_like(m); apical[0:V_main, :] = 1
    apical = (apical & m & (1 - wing_all) & (1 - spine)).astype(np.uint8)
    shell_tmp = (m & (1 - wing_all) & (1 - spine) & (1 - apical)).astype(np.uint8)
    stv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(0.05 * H)) | 1))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, stv).astype(np.float32)
    th = th * shell_tmp
    stat["albaillellaria_panels"] += 1
    stat["shell_tmp_empty"] += int(shell_tmp.sum() == 0)
    if th.max() <= 0:
        stat["tophat_all_zero"] += 1
        continue
    p999 = float(np.percentile(th[shell_tmp > 0], 99.9))
    t2 = max(12.0, 0.85 * p999)
    stat["t2_from_p999"] += int(t2 == max(12.0, 0.85 * p999) and t2 > 12.0)
    candm = ((th > t2) & (shell_tmp > 0)).astype(np.uint8)
    stat["cand_before_open"] += int(candm.sum() > 0)
    candm = ndi.binary_opening(candm, np.ones((3, 3))).astype(np.uint8)
    stat["cand_after_open"] += int(candm.sum() > 0)
    lc, nc = ndi.label(candm)
    amin = max(120, 0.0008 * area)
    for j in range(1, nc + 1):
        comp = (lc == j).astype(np.uint8)
        a = int(comp.sum())
        stat["comps"] += 1
        if a < amin:
            stat["fail_area"] += 1
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            stat["fail_nocontour"] += 1
            continue
        cc = max(cnts, key=cv2.contourArea)
        (cx2, cy2), (w1, h1), ang2 = cv2.minAreaRect(cc)
        Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        shapes.append((a, round(Lg, 1), round(Wd, 1), round(Lg / Wd, 2)))
        if Lg / Wd < 3.0:
            stat["fail_ratio"] += 1
            continue
        stat["PASS"] += 1
print("=== caveal_rib 检测分级计数 ===")
for k in sorted(stat):
    print(f"   {k:<28} {stat[k]}")
print("   通过面积过滤但比值不足的候选 (area, Lg, Wd, ratio):")
for s in sorted(shapes, key=lambda t: -t[3])[:15]:
    print("     ", s)

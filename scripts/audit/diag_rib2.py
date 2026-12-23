# -*- coding: utf-8 -*-
"""测量 caveal_rib 候选连通域的面积/长宽比分布，并统计两批数据的有效区面积。"""
import os, sys, json, collections
import numpy as np, cv2
from scipy import ndimage as ndi

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

panels = [p for p in B.build_xy2022_panels() if B.morphotype(p["taxon"]) == "albaillellaria"]
areas = []; ratios = []
tot_panel_px = 0
for p in B.build_xy2022_panels():
    tot_panel_px += p["gray"].size
tot_x = 0
for p in B.build_xiao_panels():
    tot_x += p["gray"].size

for p in panels:
    g, m = p["gray"], p["mask"]
    H, W = m.shape
    area = float(m.sum())
    wing_all = B.find_wings2(m)
    if wing_all.sum() > 0.45 * area: wing_all = np.zeros_like(m)
    spine = B.X.find_spines(m, H, W, area, wing_all)
    spine = (spine & (1 - wing_all)).astype(np.uint8)
    wing_all = (wing_all & (1 - spine)).astype(np.uint8)
    ws = B.X.width_profile((m & (1 - wing_all) & (1 - spine)).astype(np.uint8))
    V = B.X.valleys(ws, H, 0.07)
    cand = [(v, pp) for v, pp in V if 0.12 <= v / H <= 0.65]
    V_main = max(cand, key=lambda t: t[1])[0] if cand else int(0.30 * H)
    apical = np.zeros_like(m); apical[0:V_main, :] = 1
    apical = (apical & m & (1 - wing_all) & (1 - spine)).astype(np.uint8)
    shell_tmp = (m & (1 - wing_all) & (1 - spine) & (1 - apical)).astype(np.uint8)
    stv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(0.05 * H)) | 1))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, stv).astype(np.float32) * shell_tmp
    if th.max() <= 0: continue
    t2 = max(12.0, 0.85 * float(np.percentile(th[shell_tmp > 0], 99.9)))
    candm = ndi.binary_opening(((th > t2) & (shell_tmp > 0)).astype(np.uint8),
                               np.ones((3, 3))).astype(np.uint8)
    lc, nc = ndi.label(candm)
    for j in range(1, nc + 1):
        comp = (lc == j).astype(np.uint8)
        a = int(comp.sum())
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        cc = max(cnts, key=cv2.contourArea)
        (cx, cy), (w1, h1), ang = cv2.minAreaRect(cc)
        Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        areas.append(a); ratios.append(Lg / Wd)
areas = np.array(areas); ratios = np.array(ratios)
print("候选连通域数:", len(areas))
if len(areas):
    print("面积 分位: ", {q: int(np.percentile(areas, q)) for q in (0, 25, 50, 75, 90, 100)})
    print("长宽比分位:", {q: round(float(np.percentile(ratios, q)), 2) for q in (0, 25, 50, 75, 90, 100)})
    for thr in (20, 30, 40, 60, 80, 120):
        for rt in (2.0, 2.5, 3.0):
            n = int(((areas >= thr) & (ratios >= rt)).sum())
            print(f"   area>={thr:<4} ratio>={rt}: {n}")
print()
print("xy2022 面板像素合计:", tot_panel_px, " xiao2017:", tot_x)

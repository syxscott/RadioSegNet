# -*- coding: utf-8 -*-
import os, sys, json, collections
import numpy as np, cv2
from PIL import Image
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

coco = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "coco_full.json"), encoding="utf-8"))
stats = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "full_stats.json"), encoding="utf-8"))
low = []
for pl, recs in stats.items():
    for r in recs:
        if r.get("panel_quality") == "low_fill":
            low.append((pl, r["panel"], r["panel_fill"], r["mask_px"], r["taxon"][:40]))
print("low_fill 面板:", len(low))
for r in sorted(low): print("   ", r)

per = collections.defaultdict(list)
for pl, recs in stats.items():
    for r in recs: per[pl].append(r["mask_px"])
print()
print("各图版 mask_px med/min/max:")
for pl in sorted(per):
    v = sorted(per[pl])
    print(f"   {pl}: med={v[len(v)//2]:6d} min={v[0]:6d} max={v[-1]:6d} n={len(v)}")

g = np.array(Image.open(os.path.join(PROJ, "data", "plates", "plate01.png")).convert("L"))
rowm = g.mean(axis=1); colm = g.mean(axis=0)
print()
print("plate01 形状:", g.shape)
print("行均值最亮 12 行:", sorted(range(len(rowm)), key=lambda i: -rowm[i])[:12])
print("列均值最亮 12 列:", sorted(range(len(colm)), key=lambda i: -colm[i])[:12])
print("整列/整行是否高亮 (>=200):", int((rowm >= 200).sum()), int((colm >= 200).sum()))

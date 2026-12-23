# -*- coding: utf-8 -*-
"""核验 plate19_7 左侧亮条（疑似比例尺/分隔线）是否被标注覆盖。"""
import os, sys, json
import numpy as np, cv2
from scipy import ndimage as ndi
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

coco = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "coco_full.json"), encoding="utf-8"))
cat = {c["id"]: c["name"] for c in coco["categories"]}
byimg = {}
for a in coco["annotations"]:
    byimg.setdefault(a["image_id"], []).append(a)
img = next(i for i in coco["images"] if i["plate"] == "plate19" and i["panel"] == "7")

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

p = next(x for x in B.build_xy2022_panels() if x["plate"] == "plate19" and x["panel"] == "7")
g, m = p["gray"], p["mask"]
H, W = m.shape
cov = np.zeros((H, W), np.uint8)
per = {}
for a in byimg[img["id"]]:
    nm = cat[a["category_id"]]
    d = decode(a, H, W)
    per[nm] = per.get(nm, np.zeros((H, W), np.uint8))
    per[nm] = np.maximum(per[nm], d)
    cov = np.maximum(cov, d)
print("panel", W, "x", H, " 灰度范围", int(g.min()), int(g.max()))
# 左边缘亮条区域
bar = (g[:, :60] > 120)
ys, xs = np.nonzero(bar)
if len(ys):
    print(f"左侧亮条: y {ys.min()}-{ys.max()}, x {xs.min()}-{xs.max()}, 像素 {len(ys)}")
    bm = np.zeros((H, W), np.uint8); bm[ys, xs] = 1
    print("   其中被 ignore_region 覆盖:", int((bm & per.get("ignore_region", 0)).sum()))
    print("   其中被任何类覆盖:", int((bm & cov).sum()))
    print("   该区域灰度分位:", {q: int(np.percentile(np.extract(bar, g), q)) for q in (5, 50, 95)})
    print("   全图背景众数:", int(np.argmax(np.bincount(g.reshape(-1), minlength=256))))
# 全图：亮于 bg+12 但在标本外、且未被覆盖的
hist = np.bincount(g.reshape(-1), minlength=256)
bg = int(np.argmax(hist))
fg = (g > bg + 12).astype(np.uint8)
dil = cv2.dilate(m, np.ones((5, 5))).astype(np.uint8)
un = (fg & (1 - cov) & (1 - dil)).astype(np.uint8)
l, n = ndi.label(un)
print(f"未覆盖的远端前景连通域: {n}")
for j in range(1, n + 1):
    c = (l == j).astype(np.uint8)
    a = int(c.sum())
    if a < 30: continue
    yy, xx = np.nonzero(c)
    print(f"   面积 {a}, bbox y {yy.min()}-{yy.max()} x {xx.min()}-{xx.max()}, 灰度均值 {g[c>0].mean():.0f}")

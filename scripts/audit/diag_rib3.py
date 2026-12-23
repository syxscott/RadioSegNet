# -*- coding: utf-8 -*-
import json, collections, os
import numpy as np, cv2
from scipy import ndimage as ndi
import sys
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))

d = json.load(open(os.path.join(PROJ, "data", "production", "xiao2021", "coco_full.json"), encoding="utf-8"))
cat = {c["id"]: c["name"] for c in d["categories"]}
cc = collections.Counter(cat[a["category_id"]] for a in d["annotations"])
print("上一批 (Xiao 2021, 高分辨率) 各类实例数:")
print("  ", dict(sorted(cc.items(), key=lambda kv: -kv[1])))

# 目视核验：肖异凡图版锥形面板上壳肋是否可见
import x2017_xy2022_full_annot as B

def cv2_write(path, img):
    """cv2.imwrite 在**中文路径**下会静默失败（返回 False），改用 imencode+tofile。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("encode failed: " + str(path))
    buf.tofile(path)
    return True
panels = [p for p in B.build_xy2022_panels() if B.morphotype(p["taxon"]) == "albaillellaria"]
panels.sort(key=lambda p: -p["mask"].sum())
sel = panels[:3]
tiles = []
for p in sel:
    g, m = p["gray"], p["mask"]
    H, W = m.shape
    area = float(m.sum())
    stv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(0.05 * H)) | 1))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, stv).astype(np.float32)
    th = np.clip(th / max(th.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    ov = rgb.copy()
    ov[m > 0] = (0.45 * ov[m > 0] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
    thr = cv2.cvtColor(th, cv2.COLOR_GRAY2RGB)
    tiles.append(np.concatenate([rgb, ov, thr], axis=1))
    print(f"  {p['plate']}_{p['panel']}: panel {W}x{H}, specimen {int(area)} px, tophat max {th.max()}")
hmax = max(t.shape[0] for t in tiles)
wmax = max(t.shape[1] for t in tiles)
canvas = np.full((hmax * len(tiles), wmax, 3), 255, np.uint8)
for i, t in enumerate(tiles):
    canvas[i * hmax:i * hmax + t.shape[0], 0:t.shape[1]] = t
out = os.path.join(PROJ, "data", "interim", "rib_visual.png")
cv2_write(out, canvas)
print("saved", out, canvas.shape)

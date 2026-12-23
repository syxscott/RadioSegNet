# -*- coding: utf-8 -*-
"""目视：plate11 面板 3/6 的连通域与图注位置。"""
import json
import os
import numpy as np, cv2
from PIL import Image

def cv2_write(path, img):
    """cv2.imwrite 在**中文路径**下会静默失败（返回 False），改用 imencode+tofile。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("encode failed: " + str(path))
    buf.tofile(path)
    return True
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

P = json.load(open(os.path.join(PROJ, "data", "interim", "xy_panels2.json")))
lab = np.array(Image.open(os.path.join(PROJ, "data", "panels", "lab_11.png")))
g = np.array(Image.open(os.path.join(PROJ, "data", "plates", "plate11.png")).convert("L"))
base = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
print("plate11 shape", g.shape)
for p in P["11"]["panels"][:6]:
    x, y, w, h = p["bbox"]
    print(p["num"], "bbox", p["bbox"], "comp", p["comp"], "tok", p["tok"], "area", p["area"])
    # 该连通域在整版上的范围
    cm = (lab == p["comp"])
    ys, xs = np.nonzero(cm)
    print("     comp 全版范围 x", xs.min(), xs.max(), "y", ys.min(), ys.max())
tiles = []
for p in P["11"]["panels"][:6]:
    x, y, w, h = p["bbox"]
    x0, y0 = max(0, x - 10), max(0, y - 10)
    x1, y1 = min(g.shape[1], x + w + 10), min(g.shape[0], y + h + 10)
    crop = base[y0:y1, x0:x1].copy()
    cm = (lab[y0:y1, x0:x1] == p["comp"]).astype(np.uint8)
    crop[cm > 0] = (0.45 * crop[cm > 0] + 0.55 * np.array([0, 255, 0])).astype(np.uint8)
    tx, ty = p["tok"]
    cv2.circle(crop, (int(tx - x0), int(ty - y0)), 9, (0, 0, 255), 2)
    cv2.rectangle(crop, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1), (255, 255, 0), 1)
    cv2.putText(crop, f"#{p['num']} comp{p['comp']} a{p['area']}", (3, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    tiles.append(crop)
hh = max(t.shape[0] for t in tiles); ww = max(t.shape[1] for t in tiles)
canvas = np.full((hh, ww * len(tiles), 3), 255, np.uint8)
for i, t in enumerate(tiles):
    canvas[0:t.shape[0], i * ww:i * ww + t.shape[1]] = t
cv2_write(os.path.join(PROJ, "data", "interim", "vis_plate11.png"), canvas)
print("saved", canvas.shape)

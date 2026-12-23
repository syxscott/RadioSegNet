# -*- coding: utf-8 -*-
"""目视确认 plate10_6 / plate29_1 / plate29_10 / plate11_6 / plate04_7 的掩膜命中对象。"""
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
TARGET = [(10, 6), (29, 1), (29, 10), (11, 6), (4, 7)]
tiles = []
for pl, num in TARGET:
    lab = np.array(Image.open(os.path.join(PROJ, "data", "panels", f"lab_{pl:02d}.png")))
    g = np.array(Image.open(os.path.join(PROJ, "data", "plates", f"plate{pl:02d}.png")).convert("L"))
    p = next(x for x in P[str(pl)]["panels"] if x["num"] == num)
    x, y, w, h = p["bbox"]
    x0, y0 = max(0, x - 12), max(0, y - 12)
    x1, y1 = min(g.shape[1], x + w + 12), min(g.shape[0], y + h + 12)
    base = cv2.cvtColor(g[y0:y1, x0:x1], cv2.COLOR_GRAY2RGB)
    cm = (lab[y0:y1, x0:x1] == p["comp"]).astype(np.uint8)
    crop = base.copy()
    crop[cm > 0] = (0.40 * crop[cm > 0] + 0.60 * np.array([0, 255, 0])).astype(np.uint8)
    cv2.circle(crop, (int(p["tok"][0] - x0), int(p["tok"][1] - y0)), 10, (0, 0, 255), 2)
    cv2.putText(crop, f"plate{pl:02d} #{num} area={p['area']}", (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    tiles.append(crop)
    print(f"plate{pl:02d} #{num}: bbox={p['bbox']} comp={p['comp']} area={p['area']} tok={p['tok']}")
hh = max(t.shape[0] for t in tiles); ww = max(t.shape[1] for t in tiles)
canvas = np.full((hh, ww * len(tiles), 3), 255, np.uint8)
for i, t in enumerate(tiles):
    canvas[0:t.shape[0], i * ww:i * ww + t.shape[1]] = t
cv2_write(os.path.join(PROJ, "data", "interim", "vis_suspect.png"), canvas)
print("saved", canvas.shape)

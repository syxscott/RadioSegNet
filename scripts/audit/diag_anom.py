# -*- coding: utf-8 -*-
"""用 bbox 面积相对同图版中位数的倍数，找出面板切分可疑项。"""
import json, collections
import os
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

P = json.load(open(os.path.join(PROJ, "data", "interim", "xy_panels2.json")))
rows = []
for pl in range(1, 33):
    ps = P[str(pl)]["panels"]
    areas = [p["bbox"][2] * p["bbox"][3] for p in ps]
    med = float(np.median(areas))
    for p in ps:
        ba = p["bbox"][2] * p["bbox"][3]
        rows.append((pl, p["num"], ba, round(ba / med, 2), p["area"],
                     round(p["area"] / max(ba, 1), 3)))
rows.sort(key=lambda r: -r[3])
print("bbox 面积 / 同图版中位数 排名 (前 22):")
for r in rows[:22]:
    print(f"   plate{r[0]:02d} #{r[1]:<3} bbox_area={r[2]:7d}  比值={r[3]:5.2f}  "
          f"mask_px={r[4]:6d}  填充率={r[5]:.3f}")
print()
print("比值 > 2.5 的面板数:", sum(1 for r in rows if r[3] > 2.5))
print("比值 > 2.0 的面板数:", sum(1 for r in rows if r[3] > 2.0))
print("比值 > 1.8 的面板数:", sum(1 for r in rows if r[3] > 1.8))
print()
# 对每个比值>1.8的面板，看其连通域里最大的子块（腐蚀后）与整块的关系
print("比值 > 1.8 面板的连通域内部结构:")
for pl in range(1, 33):
    lab = np.array(Image.open(os.path.join(PROJ, "data", "panels", f"lab_{pl:02d}.png")))
    ps = P[str(pl)]["panels"]
    areas = [p["bbox"][2] * p["bbox"][3] for p in ps]
    med = float(np.median(areas))
    for p in ps:
        ba = p["bbox"][2] * p["bbox"][3]
        if ba / med <= 1.8: continue
        cm = (lab == p["comp"])
        l2, n2 = ndi.label(cm)
        sizes = sorted((int((l2 == j).sum()) for j in range(1, n2 + 1)), reverse=True)
        print(f"   plate{pl:02d} #{p['num']:<3} 比值={ba/med:5.2f}  连通域块数={n2} "
              f"最大块={sizes[0] if sizes else 0}  前3={sizes[:3]}")

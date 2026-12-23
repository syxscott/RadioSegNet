# -*- coding: utf-8 -*-
"""统计：albaillellaria 面板里 known=false 却产出 vw/dw 的数量 + 翼实例数。"""
import os, json, collections
import numpy as np

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
coco = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "coco_full.json"), encoding="utf-8"))
cat = {c["id"]: c["name"] for c in coco["categories"]}
per = collections.defaultdict(collections.Counter)
for a in coco["annotations"]:
    per[a["image_id"]][cat[a["category_id"]]] += 1

alb = [i for i in coco["images"] if i["morphotype"] == "albaillellaria"]
kn = collections.Counter()
bad = []
wing_panels = 0
for i in alb:
    known = i["attributes"].get("orientation_known")
    c = per[i["id"]]
    has_wing = c["ventral_wing"] > 0 or c["dorsal_wing"] > 0
    kn[("known", known)] += 1
    if has_wing: wing_panels += 1
    if known is False and has_wing:
        bad.append((i["plate"], i["panel"], c["ventral_wing"], c["dorsal_wing"],
                    i["attributes"].get("dorsal_side")))
print("albaillellaria 面板:", len(alb))
print("  orientation_known 分布:", dict(kn))
print("  含翼实例的面板:", wing_panels)
print("  known=false 但给了翼侧别的面板:", len(bad))
print("  样例:", bad[:12])
# 全库（xy2022）口径
allbad = []
for i in coco["images"]:
    c = per[i["id"]]
    if (c["ventral_wing"] or c["dorsal_wing"]) and i["attributes"].get("orientation_known") is False:
        allbad.append((i["plate"], i["panel"]))
print("  xy2022 全库 known=false 且有翼侧别:", len(allbad), allbad[:8])
# xiao2017
coco2 = json.load(open(os.path.join(PROJ, "data", "production", "xiao2017", "coco_full.json"), encoding="utf-8"))
per2 = collections.defaultdict(collections.Counter)
cat2 = {c["id"]: c["name"] for c in coco2["categories"]}
for a in coco2["annotations"]:
    per2[a["image_id"]][cat2[a["category_id"]]] += 1
xw = sum(1 for i in coco2["images"]
         if per2[i["id"]]["ventral_wing"] or per2[i["id"]]["dorsal_wing"])
print("  xiao2017 含翼实例的面板:", xw)

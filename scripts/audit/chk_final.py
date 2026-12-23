# -*- coding: utf-8 -*-
import json, collections, os
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
d = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "coco_full.json"), encoding="utf-8"))
d2 = json.load(open(os.path.join(PROJ, "data", "production", "xiao2017", "coco_full.json"), encoding="utf-8"))
lm = [f"{i['plate']}_{i['panel']}" for i in d["images"] if "landmarks" in i]
print("xy2022 有 landmark 的面板:", len(lm), lm[:14])
print("xy2022 pore_status:", dict(collections.Counter(i["attributes"].get("pore_status") for i in d["images"])))
print("xy2022 perforation:", dict(collections.Counter(i["attributes"].get("perforation") for i in d["images"])))
print("xiao2017 pore_status:", dict(collections.Counter(i["attributes"].get("pore_status") for i in d2["images"])))
print("xy2022 taxon:", dict(collections.Counter(i["attributes"].get("taxon") for i in d["images"])))
print("xiao2017 taxon:", dict(collections.Counter(i["attributes"].get("taxon") for i in d2["images"])))
print("xy2022 preservation:", dict(collections.Counter(i["attributes"].get("preservation") for i in d["images"])))
print("xy2022 derived 面板:", sum(1 for i in d["images"] if "derived" in i))
print("xy2022 dorsal_side:", dict(collections.Counter(str(i["attributes"].get("dorsal_side")) for i in d["images"])))

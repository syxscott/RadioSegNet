# -*- coding: utf-8 -*-
"""最终统计：报告要用的全部数字 + 棘 position 分布 + schema 一致性。"""
import os, sys, json, collections
import numpy as np
from scipy import ndimage as ndi

PROJ = r"D:\文档\硕士\学习\RadioSegNet"


def rle_decode(rle):
    h, w = rle["size"]
    f = np.zeros(h * w, np.uint8); p = 0; v = 0
    for c in rle["counts"]:
        if v: f[p:p + c] = 1
        p += c; v ^= 1
    return f.reshape((h, w), order="F")


for tag, d in (("xiao2017", "xiao2017"), ("xy2022", "xy2022")):
    coco = json.load(open(os.path.join(PROJ, "data", "production", d, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    cc = collections.Counter()
    for a in coco["annotations"]:
        cc[cat[a["category_id"]]] += 1
    print(f"==== {tag}  images={len(coco['images'])}  anns={len(coco['annotations'])}")
    print("   classes:", dict(sorted(cc.items(), key=lambda kv: -kv[1])))
    # 棘 position
    sp = [a for a in coco["annotations"] if cat[a["category_id"]] == "spine"]
    pos = collections.Counter(a.get("attributes", {}).get("position", "<MISSING>") for a in sp)
    print("   spine position:", dict(pos), " 无 position 字段:", pos.get("<MISSING>", 0))
    # 基数检查
    per_img = collections.defaultdict(collections.Counter)
    for a in coco["annotations"]:
        per_img[a["image_id"]][cat[a["category_id"]]] += 1
    bad = []
    for i in coco["images"]:
        c = per_img[i["id"]]
        if c["shell"] != 1: bad.append((i["plate"], i["panel"], "shell", c["shell"]))
        if c["ventral_wing"] > 1 or c["dorsal_wing"] > 1:
            bad.append((i["plate"], i["panel"], "wing", c["ventral_wing"], c["dorsal_wing"]))
        if c["apical_portion"] > 1:
            bad.append((i["plate"], i["panel"], "apical", c["apical_portion"]))
    print("   基数违规 (shell!=1 / wing>1 / apical>1):", len(bad), bad[:6])
    # area 与 segmentation 解码一致性
    import cv2
    bad_area = 0; tot = 0
    for a in coco["annotations"]:
        seg = a["segmentation"]
        if isinstance(seg, dict):
            m = rle_decode(seg)
        else:
            m = np.zeros((coco["images"][a["image_id"] - 1]["height"],
                          coco["images"][a["image_id"] - 1]["width"]), np.uint8)
            for poly in seg:
                pts = np.round(np.array(poly, float).reshape(-1, 2)).astype(np.int32)
                cv2.fillPoly(m, [pts], 1)
        tot += 1
        if abs(float(m.sum()) - float(a["area"])) > 0.5:
            bad_area += 1
    print(f"   area/geometry 不一致: {bad_area}/{tot}")
    # 图像级属性
    for k in ("morphotype", "aperture_status", "specimen_state", "extra_status", "panel_quality"):
        print(f"   {k}:", dict(collections.Counter(
            str(i.get("attributes", {}).get(k, i.get(k))) for i in coco["images"])))
    lm = sum(1 for i in coco["images"] if "landmarks" in i)
    p6o = sum(1 for i in coco["images"]
              if i.get("landmark_flags", {}).get("P6_outside_image"))
    p6c = sum(1 for i in coco["images"]
              if i.get("landmark_flags", {}).get("P6_clamped"))
    print(f"   有 landmark 的面板: {lm};  P6_outside_image: {p6o};  P6_clamped: {p6c}")
    print("   info.caveat:", coco["info"].get("caveat", "")[:160])

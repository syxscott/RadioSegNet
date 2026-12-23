# -*- coding: utf-8 -*-
import os, json, collections
import numpy as np, cv2
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
for tag, d in (("xiao2017", "xiao2017"), ("xy2022", "xy2022")):
    coco = json.load(open(os.path.join(PROJ, "data", "production", d, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    cnt = collections.Counter(cat[a["category_id"]] for a in coco["annotations"])
    print("====", tag, "images", len(coco["images"]), "anns", len(coco["annotations"]))
    for k, v in cnt.most_common():
        print(f"   {k:<18} {v}")
    mo = collections.Counter(i["morphotype"] for i in coco["images"])
    print("   morphotype:", dict(mo))
    print("   illumination:", dict(collections.Counter(i["attributes"]["illumination"] for i in coco["images"])))
    print("   view:", dict(collections.Counter(i["attributes"]["view"] for i in coco["images"])))
    print("   aperture_status:", dict(collections.Counter(i["aperture_status"] for i in coco["images"])))
    print("   specimen_state:", dict(collections.Counter(i["attributes"]["specimen_state"] for i in coco["images"])))
    # 每图 shell 是否存在
    noshell = [i["id"] for i in coco["images"] if not any(a["image_id"] == i["id"] and cat[a["category_id"]] == "shell" for a in coco["annotations"])]
    print("   images without shell ann:", len(noshell), noshell[:10])
    # 核心类重叠检查
    CORE = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture", "ignore_region"]
    byimg = collections.defaultdict(dict)
    for a in coco["annotations"]:
        n = cat[a["category_id"]]
        if n in CORE:
            byimg[a["image_id"]].setdefault(n, []).append(a)
    bad = 0
    for iid, dd in byimg.items():
        img = next(i for i in coco["images"] if i["id"] == iid)
        H, W = img["height"], img["width"]
        acc = np.zeros((H, W), np.int16)
        for n, lst in dd.items():
            mk = np.zeros((H, W), np.uint8)
            for a in lst:
                seg = a["segmentation"]
                if isinstance(seg, dict):
                    m2 = np.zeros((H, W), np.uint8)
                    cnts = seg["counts"]; s = seg["size"]
                    m2 = np.ascontiguousarray(m2)
                    f = np.zeros(s[0] * s[1], np.uint8); p = 0; v = 0
                    for c in cnts:
                        if v: f[p:p + c] = 1
                        p += c; v ^= 1
                    m2 = f.reshape(s, order="F")
                else:
                    m2 = np.zeros((H, W), np.uint8)
                    for poly in seg:
                        pts = np.round(np.array(poly).reshape(-1, 2)).astype(np.int32)
                        cv2.fillPoly(m2, [pts], 1)
                mk = np.maximum(mk, m2)
            acc += mk
        ov = int((acc > 1).sum())
        if ov > 0:
            bad += 1
            if bad <= 5:
                print(f"   OVERLAP image {iid} {img['plate']}_{img['panel']}: {ov} px  {[(n, int(sum(1 for _ in l))) for n, l in dd.items()]}")
    print("   core-overlap images:", bad)

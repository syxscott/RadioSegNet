# -*- coding: utf-8 -*-
"""目视核验：ignore_region 单独着色 + 最终核类叠加。"""
import os, sys, json
import numpy as np, cv2
PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B

def cv2_write(path, img):
    """cv2.imwrite 在**中文路径**下会静默失败（返回 False），改用 imencode+tofile。"""
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("encode failed: " + str(path))
    buf.tofile(path)
    return True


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

def panel_of(tag, plate, panel):
    d = "xy2022" if tag == "xy2022" else "xiao2017"
    coco = json.load(open(os.path.join(PROJ, "data", "production", d, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    byimg = {}
    for a in coco["annotations"]: byimg.setdefault(a["image_id"], []).append(a)
    img = next(i for i in coco["images"] if i["plate"] == plate and i["panel"] == panel)
    H, W = img["height"], img["width"]
    cls = {}
    for a in byimg[img["id"]]:
        cls[cat[a["category_id"]]] = np.maximum(cls.get(cat[a["category_id"]], np.zeros((H, W), np.uint8)),
                                                 decode(a, H, W))
    return img, cls

tl = B.build_xy2022_panels()
pick = [("xy2022", "plate19", "7"), ("xy2022", "plate11", "3"), ("xy2022", "plate04", "7")]
rows = []
for tag, plate, panel in pick:
    img, cls = panel_of(tag, plate, panel)
    g = next(p["gray"] for p in tl if p["plate"] == plate and p["panel"] == panel)
    H, W = g.shape
    base = np.stack([g.astype(np.uint8)] * 3, -1)
    # (1) 原图
    a1 = base.copy()
    # (2) ignore_region 高亮
    a2 = base.copy()
    ign = cls.get("ignore_region")
    if ign is not None and ign.sum():
        a2[ign > 0] = (0.35 * a2[ign > 0] + 0.65 * np.array([255, 40, 40])).astype(np.uint8)
    # (3) 核类
    a3 = base.copy()
    order = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine",
             "aperture", "pseudothorax", "posterior_waist", "pseudoabdomen", "basal_skirt"]
    cols = {"shell": (200, 200, 200), "apical_portion": (220, 60, 60),
            "ventral_wing": (255, 0, 255), "dorsal_wing": (160, 0, 220),
            "spine": (255, 140, 0), "aperture": (0, 255, 255),
            "pseudothorax": (0, 180, 0), "posterior_waist": (230, 200, 0),
            "pseudoabdomen": (0, 220, 120), "basal_skirt": (90, 90, 255)}
    for k in order:
        mk = cls.get(k)
        if mk is not None and mk.sum():
            a3[mk > 0] = (0.35 * a3[mk > 0] + 0.65 * np.array(cols[k])).astype(np.uint8)
    rows.append(np.concatenate([a1, a2, a3], axis=1))
    print(plate, panel, "ignore px:", int(ign.sum()) if ign is not None else 0,
          "shell px:", int(cls.get("shell", 0).sum()))
wmax = max(r.shape[1] for r in rows); hmax = max(r.shape[0] for r in rows)
canvas = np.full((hmax * len(rows), wmax, 3), 255, np.uint8)
for i, r in enumerate(rows):
    canvas[i * hmax:i * hmax + r.shape[0], 0:r.shape[1]] = r
cv2_write(os.path.join(PROJ, "data", "interim", "vis_ignore.png"), canvas)
print("saved", canvas.shape)

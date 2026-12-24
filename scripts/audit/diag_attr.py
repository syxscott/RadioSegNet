# -*- coding: utf-8 -*-
"""A 组归因验证：漏标像素到底落在哪个类 / 被哪条规则丢掉。"""
import os, sys, json, collections
import numpy as np, cv2
from scipy import ndimage as ndi

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B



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


def comp_info(mask):
    """返回 [(面积, contourArea), ...]"""
    out = []
    l, n = ndi.label(mask)
    for j in range(1, n + 1):
        c = (l == j).astype(np.uint8)
        a = int(c.sum())
        cnts, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        ca = max([cv2.contourArea(x) for x in cnts], default=0.0)
        out.append((a, round(float(ca), 1)))
    return out


panels = B.build_xy2022_panels()
coco = json.load(open(os.path.join(PROJ, "data", "production", "xy2022", "coco_full.json"), encoding="utf-8"))
byimg = collections.defaultdict(list)
for a in coco["annotations"]: byimg[a["image_id"]].append(a)
key2img = {(i["plate"], i["panel"]): i for i in coco["images"]}

TARGET = ["plate08_4", "plate25_23", "plate22_16", "plate22_17", "plate10_5",
          "plate22_18", "plate23_19", "plate19_6", "plate22_8", "plate23_17"]

for p in panels:
    key = f"{p['plate']}_{p['panel']}"
    rec = key2img.get((p["plate"], p["panel"]))
    if rec is None: continue
    g, m = p["gray"], p["mask"]
    H, W = m.shape
    morph = B.morphotype(p["taxon"]); perf = B.perforation(p["taxon"])
    res = B.process2(p["plate"], p["panel"], g, m, p.get("um_per_px"), morph, p["illumination"], perf)
    proc = np.zeros((H, W), np.uint8)
    for v in res["masks"].values(): proc = np.maximum(proc, v)
    for s in res["spots"]["pore"] + res["spots"]["surface_hollow"]: proc = np.maximum(proc, s["mask"])
    cov = np.zeros((H, W), np.uint8)
    for a in byimg[rec["id"]]: cov = np.maximum(cov, decode(a, H, W))

    unc_proc = m & (1 - proc)          # 过程内就没归属
    unc_emit = m & proc & (1 - cov)    # 过程内有、导出丢了
    if unc_proc.sum() == 0 and unc_emit.sum() == 0: continue

    wa = res.get("wing_all")
    vw, dw = res["masks"]["ventral_wing"], res["masks"]["dorsal_wing"]
    wing_all_frag = None
    if wa is not None:
        wing_all_frag = int((unc_proc & wa & (1 - vw) & (1 - dw)).sum())

    print(f"--- {key}  morph={morph}  spec_px={int(m.sum())}")
    print(f"    unc_proc={int(unc_proc.sum())}  unc_emit={int(unc_emit.sum())}"
          f"  in wing_all_frag={wing_all_frag}")
    for cn, cm in res["masks"].items():
        a = int((unc_proc & cm).sum())
        if a: print(f"      unc_proc in {cn:<16} {a}")
    if wa is not None:
        a = int((unc_proc & wa).sum())
        if a: print(f"      unc_proc in wing_all      {a}")
    # 被 largest_comp 丢掉的 vw/dw 碎片（v6：旧版用 wa & (1-cm)，
    # wa 是两翼并集，对 ventral_wing 会把整片 dorsal_wing 算成"未进 ventral_wing"，
    # 归因完全反了。这里只统计"两翼并集里既不属于 ventral 也不属于 dorsal"的碎片）
    if wa is not None:
        lost = int((wa & (1 - vw) & (1 - dw)).sum())
        if lost:
            print(f"      wing_all 里有 {lost} px 既不在 ventral 也不在 dorsal"
                  f"（ventral 连通域 {comp_info(vw)} / dorsal {comp_info(dw)}）")
    # 导出丢失：像素属于哪个类，该类的连通域面积分布
    for cn, cm in res["masks"].items():
        lost = int((unc_emit & cm).sum())
        if not lost: continue
        info = comp_info(cm)
        # v6：阈值用该类自己的 MIN_PX（翼 15 / 棘 8 / 孔 60），
        # 旧版一律 <60 会把 15-59 px 的翼碎片误判成"会被丢弃"
        small = [x for x in info if x[1] < B.MIN_PX.get(cn, 60)]
        print(f"      emit-lost in {cn:<16} {lost} px；该类连通域(面积,contourArea)="
              f"{sorted(info, key=lambda t: t[0])[:8]}  <60的连通域数={len(small)}")

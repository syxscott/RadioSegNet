# -*- coding: utf-8 -*-
"""归因：把"未覆盖"的像素定位到具体环节。
 A) 标本掩膜 m 未被覆盖 -> 是 wing 被 largest_comp 丢掉，还是 emit 导出丢弃小连通域？
 B) 前景未覆盖（标本外） -> 是 5px 膨胀边（rim），还是 <40px 的碎点被过滤，
    还是 emit 的 contourArea<60 丢弃？
"""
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
    if isinstance(seg, dict):
        return rle_decode(seg)
    m = np.zeros((H, W), np.uint8)
    for poly in seg:
        pts = np.round(np.array(poly, float).reshape(-1, 2)).astype(np.int32)
        cv2.fillPoly(m, [pts], 1)
    return m


def fg_mask(g, m):
    hist = np.bincount(g.reshape(-1), minlength=256)
    bg = int(np.argmax(hist))
    b = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]]).astype(np.float32)
    border_med = float(np.median(b))
    mm = float(g[m > 0].mean()) if int(m.sum()) > 0 else float(bg)
    if abs(border_med - bg) > 40.0: return None
    if abs(mm - bg) < 12.0: return None
    if mm >= bg: return (g > bg + 12.0).astype(np.uint8)
    return (g < bg - 12.0).astype(np.uint8)


def run(tag, panels, outdir):
    coco = json.load(open(os.path.join(PROJ, "data", "production", outdir, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    byimg = collections.defaultdict(list)
    for a in coco["annotations"]: byimg[a["image_id"]].append(a)
    key2img = {(i["plate"], i["panel"]): i for i in coco["images"]}

    T = collections.Counter()
    A_ex = []      # 标本未覆盖样例
    B_ex = []      # 前景未覆盖样例
    for p in panels:
        plate, panel = p["plate"], p["panel"]
        rec = key2img.get((plate, panel))
        if rec is None: continue
        g, m = p["gray"], p["mask"]
        H, W = m.shape
        morph = B.morphotype(p["taxon"])
        perf = B.perforation(p["taxon"])
        res = B.process2(plate, panel, g, m, p.get("um_per_px"), morph, p["illumination"], perf)

        # ---- 过程内：所有掩膜的并集 ----
        proc = np.zeros((H, W), np.uint8)
        for v in res["masks"].values():
            proc = np.maximum(proc, v)
        for s in res["spots"]["pore"] + res["spots"]["surface_hollow"]:
            proc = np.maximum(proc, s["mask"])

        # ---- 导出后 ----
        cov = np.zeros((H, W), np.uint8)
        for a in byimg[rec["id"]]:
            cov = np.maximum(cov, decode(a, H, W))

        T["specimen_px"] += int(m.sum())
        T["A_proc_uncovered"] += int((m & (1 - proc)).sum())
        T["A_emit_lost"] += int((m & proc & (1 - cov)).sum())
        T["A_total_uncovered"] += int((m & (1 - cov)).sum())
        if int((m & (1 - cov)).sum()) > 0:
            lost = int((m & proc & (1 - cov)).sum())
            A_ex.append((f"{plate}_{panel}", int((m & (1 - cov)).sum()), lost,
                         int((m & (1 - proc)).sum()), morph))

        # ---- B：前景未覆盖 ----
        fg = fg_mask(g, m)
        if fg is None:
            T["B_panels_skipped"] += 1
            continue
        un = (fg & (1 - cov)).astype(np.uint8)
        dil = cv2.dilate(m, np.ones((5, 5))).astype(np.uint8)
        rim = int((un & dil & (1 - m)).sum())
        far = (un & (1 - dil)).astype(np.uint8)
        lf, nf = ndi.label(far)
        big = 0; small = 0; bigpx = 0
        for j in range(1, nf + 1):
            c = (lf == j)
            a = int(c.sum())
            if a >= 40:
                big += 1; bigpx += a
            else:
                small += a
        T["B_fg_px"] += int(fg.sum())
        T["B_uncovered_px"] += int(un.sum())
        T["B_rim_px"] += rim
        T["B_far_px"] += int(far.sum())
        T["B_far_big_comps"] += big
        T["B_far_big_px"] += bigpx
        T["B_far_small_px"] += small
        if int(far.sum()) > 0:
            B_ex.append((f"{plate}_{panel}", int(far.sum()), big, bigpx, small))
    print(f"==== {tag}")
    for k in sorted(T): print(f"   {k:<28} {T[k]}")
    print("   A top:", sorted(A_ex, key=lambda x: -x[1])[:10])
    print("   B top:", sorted(B_ex, key=lambda x: -x[1])[:10])
    return T


run("xiao2017", B.build_xiao_panels(), "xiao2017")
run("xy2022", B.build_xy2022_panels(), "xy2022")

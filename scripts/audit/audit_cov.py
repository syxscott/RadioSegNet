# -*- coding: utf-8 -*-
"""覆盖率审计（与管线同口径）：
  - 面板灰度/掩膜用 batch_annot.build_*_panels() 重建（不是另起一套切分）
  - 前景判据用 panel_extra_material 的自适应背景逻辑（模式 + 边框守卫 + 极性）
  - covered = 所有类别标注掩膜的并集
报告：
  (a) 标本掩膜未被任何标注覆盖的像素（真漏标）
  (b) 前景中未被标注覆盖的像素，按"在标本内 / 在标本外"分
  (c) 每个面板最大的若干未标注连通块，供目视核验
"""
import os, sys, json, collections
import numpy as np, cv2
from scipy import ndimage as ndi

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import x2017_xy2022_full_annot as B



def rle_decode(rle):
    h, w = rle["size"]
    f = np.zeros(h * w, np.uint8)
    p = 0
    v = 0
    for c in rle["counts"]:
        if v:
            f[p:p + c] = 1
        p += c
        v ^= 1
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


def fg_mask(g, m, aperture=None):
    """与 panel_extra_material 完全一致的前景判据（v6 对齐）。

    旧版只做了背景自适应阈值，**没有**扣 5x5 膨胀的标本掩膜、没扣 aperture、
    也没滤 <40 px 连通块 —— 于是标本边缘 5 px 的"边晕"被大量计成"标本外未覆盖
    材料"（xiao2017 的 fg_uncovered_outside_specimen 209,705 px 里 rim 占
    198,398 px，真正远处材料仅 11,307 px），bad_out 排名也被带偏。
    """
    hist = np.bincount(g.reshape(-1), minlength=256)
    bg = int(np.argmax(hist))
    b = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]]).astype(np.float32)
    border_med = float(np.median(b))
    mm = float(g[m > 0].mean()) if int(m.sum()) > 0 else float(bg)
    if abs(border_med - bg) > 40.0:
        return None, "skipped_nonuniform_background"
    if abs(mm - bg) < 12.0:
        return None, "skipped_low_contrast"
    if mm >= bg:
        fg = (g > bg + 12.0).astype(np.uint8)
    else:
        fg = (g < bg - 12.0).astype(np.uint8)
    md = cv2.dilate(m, np.ones((5, 5))).astype(np.uint8)
    fg = (fg & (1 - md)).astype(np.uint8)
    if aperture is not None:
        fg = (fg & (1 - aperture)).astype(np.uint8)
    l, n = ndi.label(fg)
    for j in range(1, n + 1):
        c = (l == j).astype(np.uint8)
        if int(c.sum()) < 40:
            fg = fg & (1 - c)
    return fg, "ok"


def run(tag, panels, outdir):
    coco = json.load(open(os.path.join(PROJ, "data", "production", outdir, "coco_full.json"), encoding="utf-8"))
    cat = {c["id"]: c["name"] for c in coco["categories"]}
    byimg = collections.defaultdict(list)
    for a in coco["annotations"]:
        byimg[a["image_id"]].append(a)
    imgs = {i["id"]: i for i in coco["images"]}
    key2img = {}
    for i in coco["images"]:
        key2img[(i["plate"], i["panel"])] = i

    tot = collections.Counter()
    bad_spec = []
    bad_out = []
    skipped = collections.Counter()
    for p in panels:
        key = (p["plate"], p["panel"])
        rec = key2img.get(key)
        if rec is None:
            tot["panel_not_in_coco"] += 1
            continue
        g, m = p["gray"], p["mask"]
        H, W = m.shape
        covered = np.zeros((H, W), np.uint8)
        for a in byimg[rec["id"]]:
            covered = np.maximum(covered, decode(a, H, W))
        # (a) 标本掩膜未被覆盖
        miss = int((m & (1 - covered)).sum())
        tot["specimen_px"] += int(m.sum())
        tot["specimen_uncovered_px"] += miss
        if miss > 0:
            tot["panels_specimen_uncovered"] += 1
            bad_spec.append((f"{key[0]}_{key[1]}", miss, int(m.sum())))
        # (b) 前景未覆盖（aperture 与 panel_extra_material 一样要先扣掉）
        ap = None
        for a in byimg[rec["id"]]:
            if cat[a["category_id"]] == "aperture":
                ap = decode(a, H, W)
                break
        fg, st = fg_mask(g, m, ap)
        if fg is None:
            skipped[st] += 1
            tot["panels_fg_skipped"] += 1
            continue
        un = (fg & (1 - covered)).astype(np.uint8)
        tot["fg_px"] += int(fg.sum())
        tot["fg_uncovered_px"] += int(un.sum())
        if un.sum() > 0:
            tot["panels_fg_uncovered"] += 1
            u_in = int((un & m).sum())
            u_out = int((un & (1 - m)).sum())
            tot["fg_uncovered_inside_specimen_px"] += u_in
            tot["fg_uncovered_outside_specimen_px"] += u_out
            if u_out > 0:
                bad_out.append((f"{key[0]}_{key[1]}", u_out, u_in, int(fg.sum())))
    print(f"==== {tag}: {len(panels)} panels")
    for k in sorted(tot):
        print(f"   {k:<42} {tot[k]}")
    if skipped:
        print("   fg skipped:", dict(skipped))
    print("   specimen 未覆盖 top:", sorted(bad_spec, key=lambda x: -x[1])[:12])
    print("   fg 未覆盖(标本外) top:", sorted(bad_out, key=lambda x: -x[1])[:12])
    return tot


run("xiao2017", B.build_xiao_panels(), "xiao2017")
run("xy2022", B.build_xy2022_panels(), "xy2022")

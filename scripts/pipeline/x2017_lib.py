# -*- coding: utf-8 -*-
"""xiao2017 (Fig 1-2) 面板掩膜提取库

- 数据目录（项目内 data/）：
- fig1：整幅图连通域（标签已用 PDF span 核验），面板掩膜 = 该连通域
- fig2：格内最大连通域 + 碎片合并（>= max(frag_min, frag_frac*最大块)），
        并剔除烧录在图上的字母框
- 逐面板极性判定：以实际图像区域（非纯黑）的边框中位数决定前景是亮还是暗
"""
import os, json
import numpy as np, cv2
from PIL import Image

PROJ = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(PROJ, "data", "plates")
INV = os.path.join(PROJ, "data", "inventory", "inventory.json")


def load(fn):
    return np.array(Image.open(os.path.join(RAW, fn)).convert("L"))


def bars_of(fg, hmax=14, wmin=20, ar=2.5, fl=0.55):
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        fill = a / float(w * h)
        if h <= hmax and w >= wmin and w / float(h) >= ar and fill >= fl:
            out.append((int(x), int(y), int(w), int(h)))
        elif w <= hmax and h >= wmin and h / float(w) >= ar and fill >= fl:
            out.append((int(x), int(y), int(w), int(h)))
    return out


def fig1_components():
    """返回 (灰度图, 标签图, stats)；掩膜 = lab == comp"""
    g = load("xiao2017_fig1.png")
    thr, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = (g > thr).astype(np.uint8)
    bm = np.zeros_like(fg)
    for (x, y, w, h) in bars_of(fg):
        bm[y:y + h, x:x + w] = 1
    fg1 = fg & ~bm
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg1, 8)
    return g, lab, stats


def extract_panel(sub, label_xy=None, frag_frac=0.008, frag_min=300, lab_box=140):
    """在面板子图上提取标本掩膜。返回 (mask, info)"""
    H, W = sub.shape
    nz = sub > 12
    if nz.sum() < 50:
        return np.zeros_like(sub, np.uint8), dict(err="empty", area=0)
    ys, xs = np.nonzero(nz)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    reg = sub[y0:y1, x0:x1]
    m = max(3, int(0.03 * min(reg.shape)))
    ring = np.concatenate([reg[:m, :].ravel(), reg[-m:, :].ravel(),
                           reg[:, :m].ravel(), reg[:, -m:].ravel()])
    bmed = float(np.median(ring))
    thr, _ = cv2.threshold(reg, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_bg = bmed > 128
    fg = ((reg < thr) if bright_bg else (reg > thr)).astype(np.uint8)
    bm = np.zeros_like(fg)
    for (bx, by, bw, bh) in bars_of(fg):
        bm[by:by + bh, bx:bx + bw] = 1
    fg2 = fg & ~bm
    # 剔除烧录字母框（图注字母印在格内左上角）
    if label_xy is not None:
        lx, ly = int(label_xy[0]) - x0, int(label_xy[1]) - y0
        bx0, by0 = max(0, lx - 6), max(0, ly - 6)
        bx1, by1 = min(reg.shape[1], lx + lab_box), min(reg.shape[0], ly + lab_box)
        if bx1 > bx0 and by1 > by0:
            fg2[by0:by1, bx0:bx1] = 0
    n, lab, stats, cent = cv2.connectedComponentsWithStats(fg2, 8)
    if n <= 1:
        return np.zeros_like(sub, np.uint8), dict(err="nocomp", area=0)
    k = 1 + int(np.argmax(stats[1:, 4]))
    thr_area = max(float(frag_min), frag_frac * float(stats[k, 4]))
    keep = [i for i in range(1, n) if stats[i, 4] >= thr_area]
    mk = np.isin(lab, keep).astype(np.uint8)
    out = np.zeros_like(sub, np.uint8)
    out[y0:y1, x0:x1] = mk
    return out, dict(region=[x0, y0, x1 - x0, y1 - y0], border_med=round(bmed, 1),
                     bright_bg=bool(bright_bg), thr=float(thr), area=int(mk.sum()),
                     ncomp=len(keep), main_area=int(stats[k, 4]),
                     kept=[int(stats[i, 4]) for i in keep])


def build_all():
    """返回 {(plate, panel): dict(sub=..., mask=..., info=...)}"""
    inv = json.load(open(INV, encoding="utf-8"))
    g1, lab1, st1 = fig1_components()
    g2 = load("xiao2017_fig2.png")
    out = {}
    for p in inv["xiao2017"]:
        x, y, w, h = p["bbox"]
        if p["plate"] == "fig1":
            sub = g1[y:y + h, x:x + w]
            mk = (lab1[y:y + h, x:x + w] == p["comp"]).astype(np.uint8)
            info = dict(region=[0, 0, w, h], border_med=0.0, bright_bg=False,
                        thr=66.0, area=int(mk.sum()), ncomp=1, main_area=int(mk.sum()),
                        kept=[int(mk.sum())])
        else:
            sub = g2[y:y + h, x:x + w]
            # 注意：图注字母并未渲染进位图（H1 标签处像素全为 0），
            # 因此不能按字母框剔除，否则会切掉真实棘尖。
            mk, info = extract_panel(sub)
        out[(p["plate"], p["panel"])] = dict(sub=sub, mask=mk, info=info)
    return out

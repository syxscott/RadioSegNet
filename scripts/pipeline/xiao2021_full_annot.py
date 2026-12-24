# -*- coding: utf-8 -*-
"""
Xiao et al. (2021) Fig. S2-S5 —— 按 RadioSegNet 标签集 v1 的全类别标注
=====================================================================
输出:
  data/production/xiao2021/coco_full.json             COCO 格式，全部类别
  data/production/xiao2021/full/{S2,S3,S4,S5}/*.png   逐面板可视化
  data/production/xiao2021/full_stats.json            逐面板统计
"""
import os, json, math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.signal import find_peaks

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
RAW = os.path.join(PROJ, "data", "raw", "xiao2021_raw")
OUT = os.path.join(PROJ, "data", "production", "xiao2021")
PLATES = [("S2","S2_full.png"),("S3","S3_full.png"),("S4","S4_full.png"),("S5","S5_full.png")]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FONT = r"C:\Windows\Fonts\msyh.ttc"

# ------------------------------------------------------------ 图版说明（p17-p20）
_TAX = """
S2 A Longtanella lanceoliformis sp. nov. 13ST9-1_012
S2 B Longtanella lanceoliformis sp. nov. 13ST9-1_014
S2 C Longtanella lanceoliformis sp. nov. 13ST9-1_086
S2 D Longtanella lanceoliformis sp. nov. paratype ST1-2_i001
S2 E Longtanella lanceoliformis sp. nov. ST1-2_i015
S2 F Longtanella lanceoliformis sp. nov. 13ST9-1_i003
S2 G Longtanella lanceoliformis sp. nov. ST1-2_i028
S2 H Longtanella lanceoliformis sp. nov. ST1-2_i030
S2 I Longtanella lanceoliformis sp. nov. ST1-2_i029
S2 J Longtanella lanceoliformis sp. nov. 13ST9-1_013
S2 K Longtanella lanceoliformis sp. nov. ST1-2_i031
S2 L Longtanella lanceoliformis sp. nov. 13ST9-1_087
S2 M Longtanella lanceoliformis sp. nov. holotype ST1-2_i026
S2 N Longtanella lanceoliformis sp. nov. ST1-2_i026
S2 O Longtanella lanceoliformis sp. nov. ST1-2_i003
S2 P Longtanella lanceoliformis sp. nov. ST1-2_i032
S2 Q Longtanella edamame sp. nov. holotype 13ST15-4_148
S2 R Longtanella edamame sp. nov. 13ST6-1_010
S2 S Longtanella edamame sp. nov. 13ST15-4_149
S2 T Longtanella edamame sp. nov. ST1-3_i060
S2 U Longtanella edamame sp. nov. ST6-1_i001
S2 V Longtanella edamame sp. nov. 13ST6-1_248
S2 W Longtanella edamame sp. nov. paratype 13ST6-1_245
S2 X Longtanella edamame sp. nov. 13ST6-1_250
S2 Y Longtanella sp. 1 ST6-1_i008
S2 Z Longtanella sp. 1 ST9-1_i020
S3 A Longtanella sp. cf. Longtanella edamame ST1-2R_006
S3 B Longtanella sp. cf. Longtanella edamame ST1-3_054
S3 C Longtanella sp. cf. Longtanella edamame ST1-3_055
S3 D Longtanella jingyi sp. nov. paratype ST1-3_061
S3 E Longtanella jingyi sp. nov. ST1-3_i025
S3 F Longtanella jingyi sp. nov. holotype ST1-3_i053
S3 G Longtanella jingyi sp. nov. ST1-3_i039
S3 H Longtanella tokkuriformis sp. nov. 13ST1-4_004
S3 I Longtanella tokkuriformis sp. nov. 13ST1-4_005
S3 J Longtanella tokkuriformis sp. nov. paratype 13ST1-4_072
S3 K Longtanella tokkuriformis sp. nov. 13ST1-4_i005
S3 L Longtanella tokkuriformis sp. nov. holotype ST1-3_i045
S3 M Longtanella tokkuriformis sp. nov. ST1-6_i011
S3 N Longtanella tokkuriformis sp. nov. ST1-3_i030
S3 O Longtanella tokkuriformis sp. nov. ST3-5R_036
S3 P Longtanella turrita sp. nov. ST1-3_049
S3 Q Longtanella turrita sp. nov. paratype ST1-3_048
S3 R Longtanella turrita sp. nov. holotype ST1-3_052
S3 S Longtanella turrita sp. nov. ST1-3_050
S3 T Longtanella turrita sp. nov. ST1-3_051
S3 U Longtanella turrita sp. nov. ST1-3_053
S3 V Longtanella sp. 2 13ST15-4_153
S3 W Longtanella sp. 2 ST1-3_i047
S4 A Longtanella kushidango sp. nov. ST9-1_i001
S4 B Longtanella kushidango sp. nov. ST9-1_i002
S4 C Longtanella kushidango sp. nov. ST9-1_i003
S4 D Longtanella kushidango sp. nov. ST9-1_i004
S4 E Longtanella kushidango sp. nov. holotype ST9-1_i005
S4 F Longtanella kushidango sp. nov. ST9-1_i012
S4 G Longtanella kushidango sp. nov. ST9-1_i007
S4 H Longtanella kushidango sp. nov. paratype ST9-1_i006
S4 I Longtanella kushidango sp. nov. ST9-1_i009
S4 J Longtanella kushidango sp. nov. ST9-1_i013
S4 K Longtanella kushidango sp. nov. ST9-1_i013
S4 L Longtanella kushidango sp. nov. ST9R_178
S4 M Longtanella kushidango sp. nov. ST9-1_i021
S4 N Longtanella kushidango sp. nov. ST9R_181
S4 O Longtanella? sp. 3 ST1-2_i006
S4 P Longtanella? sp. 3 ST1-2_i035
S4 Q Longtanella laxiflexus sp. nov. paratype 13ST9-1_083
S4 R Longtanella laxiflexus sp. nov. ST1-1_i001
S4 S Longtanella laxiflexus sp. nov. ST1-1_i002
S4 T Longtanella laxiflexus sp. nov. 13ST9-1_i004
S4 U Longtanella laxiflexus sp. nov. holotype ST1-2_i011
S4 V Longtanella sp. cf. Longtanella laxiflexus 13ST9-1_i007
S4 W Longtanella sp. cf. Longtanella laxiflexus 13ST9-1_i002
S5 A Longtanella follicucullinoides sp. nov. ST1-2_i025
S5 B Longtanella follicucullinoides sp. nov. ST1-2_i013
S5 C Longtanella follicucullinoides sp. nov. ST1-2_i005
S5 D Longtanella follicucullinoides sp. nov. ST1-2_i016
S5 E Longtanella follicucullinoides sp. nov. ST1-2_i010
S5 F Longtanella follicucullinoides sp. nov. holotype ST1-2_i007
S5 G Longtanella follicucullinoides sp. nov. paratype ST1-2_i022
S5 H Longtanella sp. 4 ST1-6_i006
S5 I Longtanella sp. 4 ST1-6_i004
S5 J Longtanella sp. 4 ST6-1_i005
S5 K Longtanella sp. 5 ST1-2_i008
S5 L Longtanella sp. 5 ST1-3_i026
S5 M Longtanella sp. 5 ST1-3_i032
S5 N Longtanella sp. 5 ST1-3_i033
S5 O Longtanella sp. 5 ST1-2_i004
S5 P Longtanella sp. 5 13ST6-1_257
"""
TAXON = {}
for ln in _TAX.strip().split("\n"):
    p = ln.split()
    TAXON[p[0] + "_" + p[1]] = " ".join(p[2:])

# controlled vocabulary value for the image-level attribute `taxon`
# (schema vocab: Albaillella / Pseudoalbaillella / Follicucullus / Neoalbaillella / Longtanella / other)
TAXON_GENUS = "Longtanella"

# ------------------------------------------------------------ 基础工具
def largest_comp(m):
    l, n = ndi.label(m)
    if n == 0: return np.zeros_like(m)
    sz = ndi.sum(m, l, range(1, n+1))
    return (l == (int(np.argmax(sz)) + 1)).astype(np.uint8)

def main_run(row):
    d = np.diff(np.concatenate(([0], row.astype(np.int8), [0])))
    s = np.nonzero(d == 1)[0]; e = np.nonzero(d == -1)[0]
    if len(s) == 0: return None
    i = int(np.argmax(e - s))
    return int(s[i]), int(e[i])

def edges(m):
    H, W = m.shape
    xl = np.full(H, np.nan); xr = np.full(H, np.nan)
    for y in range(H):
        r = main_run(m[y])
        if r: xl[y] = r[0]; xr[y] = r[1] - 1
    return xl, xr

# ------------------------------------------------------------ 背/腹判定
def dorsal_side(m, wing=None):
    """D-side = 强烈外凸侧（Xiao Supplement 4）。
    先扣除翼，再比较两侧边缘相对**弦**的外凸量（|mean(边缘-弦)|）。
    返回 (side, cL, cR, known)。"""
    H, W = m.shape
    m2 = (m & (1 - wing)).astype(np.uint8) if wing is not None else m
    xl, xr = edges(m2)
    def conv(e, sign):
        ok = ~np.isnan(e)
        if ok.sum() < 10: return 0.0
        ys = np.nonzero(ok)[0].astype(float); v = e[ok]
        ch = v[0] + (v[-1] - v[0]) * (ys - ys[0]) / max(ys[-1] - ys[0], 1.0)
        return float(np.mean((v - ch) * sign))
    cL = conv(xl, -1.0)   # 左缘向左凸 => 正
    cR = conv(xr, +1.0)   # 右缘向右凸 => 正
    side = "L" if cL > cR else "R"
    known = abs(cL - cR) > max(5.0, 0.030 * W)
    return side, cL, cR, known

# ------------------------------------------------------------ 翼 / 刺
def find_wings(m, H, W, area):
    wing = np.zeros_like(m)
    mf = ndi.binary_fill_holes(m).astype(np.uint8)
    xl, xr = edges(mf)
    thr = max(8.0, 0.040 * W); med = max(5, int(H * 0.03)) | 1
    win = max(9, int(H * 0.10)) | 1
    miny = max(25, int(0.035 * H)); mina = 0.005 * area
    for arr, sign, name in [(xl, -1, "L"), (xr, 1, "R")]:
        if np.all(np.isnan(arr)): continue
        v = arr.copy(); fill = np.nan_to_num(v, nan=float(np.nanmean(v)))
        sm = ndi.median_filter(fill, med, mode="nearest")
        base = ndi.uniform_filter1d(sm, win, mode="nearest")
        hit = ((v - base) * sign > thr) & (~np.isnan(v))
        hit = ndi.binary_closing(hit, structure=np.ones(7))
        l2, n2 = ndi.label(hit)
        for j in range(1, n2 + 1):
            ys = np.nonzero(l2 == j)[0]
            if len(ys) < miny: continue
            y0, y1 = int(ys.min()), int(ys.max())
            wm = np.zeros_like(m)
            for y in range(y0, y1 + 1):
                r = main_run(mf[y])
                if not r: continue
                lo_row, hi_row = r[0], r[1] - 1
                edge = int(round(base[y]))
                lo, hi = (lo_row, min(hi_row, edge)) if name == "L" else (max(lo_row, edge), hi_row)
                if hi > lo: wm[y, lo:hi + 1] = 1
            wm = (wm & m).astype(np.uint8)
            if wm.sum() < mina: continue
            wl, wn = ndi.label(wm)
            for q in range(1, wn + 1):
                comp = (wl == q).astype(np.uint8)
                if comp.sum() < mina: continue
                wy = np.nonzero(comp.any(axis=1))[0]
                if len(wy) < miny: continue
                cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not cnts: continue
                c = max(cnts, key=cv2.contourArea)
                hull = cv2.convexHull(c)
                if cv2.contourArea(c) / max(cv2.contourArea(hull), 1.0) < 0.70: continue
                wing = np.maximum(wing, comp)
    return wing

def find_spines(m, H, W, area, exclude):
    r = max(3, int(0.020 * H))
    st = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.morphologyEx(m, cv2.MORPH_OPEN, st)
    core = cv2.dilate(core, st)
    core = largest_comp(core)
    protr = (m & (1 - core) & (1 - exclude)).astype(np.uint8)
    lp, n = ndi.label(protr)
    spine = np.zeros_like(m)
    for j in range(1, n + 1):
        comp = (lp == j).astype(np.uint8)
        a = int(comp.sum())
        if a < max(40, 0.0004 * area): continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), (w1, h1), ang = cv2.minAreaRect(c)
        L, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        if L / Wd > 3.5 and L > 0.050 * H and a < 0.020 * area:
            spine = np.maximum(spine, comp)
    return spine

# ------------------------------------------------------------ 横向结构
def width_profile(m):
    H = m.shape[0]
    w = m.sum(axis=1).astype(float)
    k = max(5, int(H * 0.025)) | 1
    return ndi.uniform_filter1d(w, k, mode="nearest")

def valleys(ws, H, prom):
    wn = ws / max(ws.max(), 1e-6)
    dist = max(8, int(H * 0.03))
    vl, vv = find_peaks(-wn, prominence=prom, distance=dist)
    return [(int(v), float(vv["prominences"][i])) for i, v in enumerate(vl)]

def band_poly(m, y):
    r = main_run(m[y])
    if not r: return None
    return [(r[0], y), (r[1] - 1, y)]

# ------------------------------------------------------------ 暗斑（pore / surface_hollow）
def find_hollows(g, m, H, W, area):
    gg = g.astype(np.float32)
    bg = ndi.uniform_filter(gg, max(15, int(0.06 * H)) | 1)
    dark = np.clip(bg - gg, 0, None) * m
    if dark.max() <= 0: return [], []
    thr = max(13.0, 0.72 * float(np.percentile(dark[m > 0], 99.9)))
    hit = ((dark > thr) & (m > 0)).astype(np.uint8)
    hit = ndi.binary_opening(hit, np.ones((3, 3))).astype(np.uint8)
    l, n = ndi.label(hit)
    pores, hollows = [], []
    for j in range(1, n + 1):
        comp = (l == j).astype(np.uint8)
        a = int(comp.sum())
        if a < max(30, 0.00010 * area): continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts: continue
        cc = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(cc, True)
        circ = 4 * math.pi * cv2.contourArea(cc) / max(peri * peri, 1e-6)
        ys, xs = np.nonzero(comp)
        cy, cx = float(ys.mean()), float(xs.mean())
        d = 2.0 * math.sqrt(a / math.pi)
        # 裁剪边界处的暗斑不是可测结构（椭圆会超出图像），直接丢弃
        if cx - d / 2 < 0 or cx + d / 2 > W or cy - d / 2 < 0 or cy + d / 2 > H:
            continue
        rec = dict(cx=cx, cy=cy, area=a, diam_px=d, circ=round(float(circ), 3), mask=comp)
        if d < max(6.0, 0.012 * H) and circ >= 0.45:
            pores.append(rec)          # 小、圆、深 => 才认作孔
        elif d >= max(6.0, 0.012 * H):
            hollows.append(rec)
    return pores, hollows

# ------------------------------------------------------------ landmarks
def landmarks(m, dor):
    H, W = m.shape
    ys, xs = np.nonzero(m)
    y1 = int(ys.min())
    P1 = (float(xs[ys == y1].mean()), float(y1))
    yb = int(ys.max())
    band = ys >= yb - max(3, int(0.02 * H))
    xb = xs[band]; ybb = ys[band]
    if dor == "L":
        P5 = (float(xb.min()), float(ybb[xb.argmin()]))
        P4 = (float(xb.max()), float(ybb[xb.argmax()]))
    else:
        P5 = (float(xb.max()), float(ybb[xb.argmax()]))
        P4 = (float(xb.min()), float(ybb[xb.argmin()]))
    # 切点：平行于 P1-P4 / P1-P5 的外公切线
    def tangent(P, side):
        d = np.array(P, float) - np.array(P1, float)
        n = np.array([-d[1], d[0]])
        n = n / (np.linalg.norm(n) + 1e-9)
        pts = np.stack([xs, ys], axis=1).astype(float)
        proj = pts @ n
        idx = int(np.argmax(proj)) if side > 0 else int(np.argmin(proj))
        return (float(pts[idx, 0]), float(pts[idx, 1]))
    sgn = 1.0 if dor == "L" else -1.0     # 腹侧在背侧的对侧
    P2 = tangent(P4, -sgn)
    P3 = tangent(P5, +sgn)
    # P6 = P1 在 P4-P5 上的垂足（Ito et al. 2018 的定义是"直线"而非"线段"，
    # 因此强倾斜/弯曲的标本上垂足可能落在 P4-P5 之外，甚至出图；同时给出截断到线段上的点）
    a = np.array(P4, float); b = np.array(P5, float); p = np.array(P1, float)
    ab = b - a
    t = float(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9))
    P6 = tuple(a + t * ab)
    tc = min(1.0, max(0.0, t))
    P6c = tuple(a + tc * ab)
    return dict(P1=P1, P2=P2, P3=P3, P4=P4, P5=P5, P6=P6,
                P6_clamped=P6c, P6_clamped_flag=bool(abs(t - tc) > 1e-9))

def lm_json(lm):
    """landmarks -> JSON-safe: 点是 [x, y]（保留 1 位小数），布尔标志原样保留"""
    out = {}
    for k, v in lm.items():
        if isinstance(v, bool):
            out[k] = v
        else:
            out[k] = [round(float(v[0]), 1), round(float(v[1]), 1)]
    return out

# 折线类里因线长 < 2 px 被跳过的段数（用于报告如实登记）
POLYLINE_SKIPPED = {}


def emit_polyline(coco, cat, imid, rn, segs, h, w, ann, band_h=None):
    """导出折线类实例（transverse_band / constriction）。

    手册 §5.1 / §5.4 规定这两类是**折线**（沿脊线画、不闭合）。COCO 的 polygon
    必须是**闭合、非共线、>=3 顶点**的多边形（pycocotools 的 frPoly 要求如此），
    表达不了开放折线，因此把折线落成**沿脊线的窄带**（band_h px 高）后用矩形
    多边形导出：4 顶点、不共线 -> frPoly 可正常解码；area = 实际像素数。
    band_h 至少 2 px：1 px 高的矩形两行顶点相同，仍然共线，仍然非法。
    """
    if band_h is None:
        band_h = max(2, int(round(h * 0.006)))
    for y, x0, x1 in segs:
        y0 = max(0, int(y)); y1 = min(h, int(y) + band_h)
        # 线长 < 2 px 的段画出来是**竖直**的 1 px 宽条 -> 矩形 4 顶点全部同 x，
        # 仍然共线，仍然是非法多边形；这类段也没有标注意义。
        if y1 <= y0 or x1 - x0 < 2:
            POLYLINE_SKIPPED[rn] = POLYLINE_SKIPPED.get(rn, 0) + 1
            continue
        poly = [int(x0), y0, int(x1) - 1, y0, int(x1) - 1, y1 - 1, int(x0), y1 - 1]
        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                        segmentation=[poly],
                                        area=float((x1 - x0) * (y1 - y0)),
                                        bbox=[int(x0), y0, int(x1 - x0), int(y1 - y0)],
                                        iscrowd=0, source="auto-full"))
        ann += 1
    return ann


def has_holes(m):
    """掩膜是否含内洞（含洞的掩膜不能用 COCO 多边形表达，必须用 RLE）"""
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None: return False
    return bool((hier[0][:, 3] != -1).any())

def rle_encode(m):
    """COCO 未压缩 RLE：列优先，从 0 的游程开始计数"""
    f = m.reshape(-1, order="F").astype(np.uint8)
    d = np.diff(np.concatenate(([0], f, [0])))
    s = np.nonzero(d == 1)[0]; e = np.nonzero(d == -1)[0]
    counts = []; prev = 0
    for a, b in zip(s, e):
        counts.append(int(a - prev)); counts.append(int(b - a)); prev = int(b)
    counts.append(int(len(f) - prev))
    return {"counts": counts, "size": [int(m.shape[0]), int(m.shape[1])]}

def ang(a, b, c):
    v1 = np.array(a, float) - np.array(b, float)
    v2 = np.array(c, float) - np.array(b, float)
    cs = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9))
    return math.degrees(math.acos(max(-1.0, min(1.0, cs))))

# ------------------------------------------------------------ 面板切分
def extract(g):
    fg = g > 20
    lab, n = ndi.label(fg)
    specs = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None: continue
        ys, xs = sl
        h = ys.stop - ys.start; w = xs.stop - xs.start
        area = int((lab[sl] == i).sum())
        if area < 5000: continue
        if ys.start <= 2 and xs.start <= 2: continue
        if h > 8 * w and w < 45: continue
        if h < 120 and area < 8000: continue
        if h < 200 or w < 60: continue
        specs.append(dict(id=i, y0=ys.start, y1=ys.stop, x0=xs.start, x1=xs.stop, h=h, w=w))
    return lab, specs

# ------------------------------------------------------------ 主流程
def process(plate, letter, g, m, px_um):
    H, W = m.shape
    area = float(m.sum())
    wing_all = find_wings(m, H, W, area)
    spine = find_spines(m, H, W, area, wing_all)
    wing_all = (wing_all & (1 - spine)).astype(np.uint8)
    dor, cL, cR, known = dorsal_side(m, wing_all)

    # 翼分侧
    vw = np.zeros_like(m); dw = np.zeros_like(m)
    if wing_all.sum() > 0:
        ys, xs = np.nonzero(wing_all)
        xl, xr = edges(m)
        mid = np.nanmean(np.stack([xl, xr])) if not np.all(np.isnan(xl)) else W / 2
        left = xs < mid
        if dor == "L":
            dw[ys[left], xs[left]] = 1; vw[ys[~left], xs[~left]] = 1
        else:
            vw[ys[left], xs[left]] = 1; dw[ys[~left], xs[~left]] = 1
        # 标签集要求 ventral_wing / dorsal_wing 基数 0-1：
        # 同侧被噪声切成多块时只保留最大的一块（其余并入壳体，不另立实例）
        if vw.sum() > 0: vw = largest_comp(vw)
        if dw.sum() > 0: dw = largest_comp(dw)

    # 横向分区（apical_portion / constriction / aperture）
    # 宽度剖面必须去掉翼和刺：翼是侧向投影，会把该行的宽度撑大，
    # 进而抬高 ws.max()、压低其它谷值的 prominence（S5_E 就是这样把 V_main 逼回 0.30H 兜底值的）
    ws = width_profile((m & (1 - wing_all) & (1 - spine)).astype(np.uint8))
    V = valleys(ws, H, 0.07)
    cand = [(v, p) for v, p in V if 0.12 <= v / H <= 0.65]
    V_main = max(cand, key=lambda t: t[1])[0] if cand else int(0.30 * H)
    pk, pp = find_peaks(ws / max(ws.max(), 1e-6), prominence=0.07, distance=max(8, int(H * 0.03)))
    peaks = [(int(p), float(pp["prominences"][i])) for i, p in enumerate(pk)]
    cand_p = [(p, pr) for p, pr in peaks if p < V_main - 0.02 * H and pr >= 0.12]
    P_th = max(cand_p, key=lambda t: t[0])[0] if cand_p else None

    apical = np.zeros_like(m); apical[0:V_main, :] = 1
    apical = (apical & m & (1 - wing_all) & (1 - spine)).astype(np.uint8)
    # shell = 壳体 - 翼 - 刺 - 顶端部（标签集：shell holds the remainder，二者不重叠）
    shell = (m & (1 - wing_all) & (1 - spine) & (1 - apical)).astype(np.uint8)
    aperture = np.zeros_like(m)
    y0 = int(0.80 * H)
    for y in range(y0, H):
        d = np.diff(np.concatenate(([0], m[y].astype(np.int8), [0])))
        rs = list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))
        if len(rs) < 2: continue
        lo = int(rs[0][0]); hi = int(rs[-1][1]) - 1
        span = hi - lo + 1
        if span < 5: continue
        c0 = lo + int(0.10 * span); c1 = hi - int(0.10 * span)
        for a, b in zip(rs[:-1], rs[1:]):
            if a[1] < c0 or b[0] > c1: continue
            if (b[0] - a[1]) >= 0.20 * span:
                aperture[y, a[1]:b[0]] = 1
    aperture = (aperture & (1 - m)).astype(np.uint8)
    aperture = largest_comp(aperture)

    # 忽略区
    filled = ndi.binary_fill_holes(m)
    hole = (filled & (1 - m) & (1 - aperture)).astype(np.uint8)
    lh, nh = ndi.label(hole)
    ignore = np.zeros_like(m)
    for j in range(1, nh + 1):
        comp = (lh == j)
        if int(comp.sum()) < max(350.0, 0.0035 * area): continue
        ignore = np.maximum(ignore, comp.astype(np.uint8))

    # 横向带 / 缢缩
    tb = valleys(ws, H, 0.030)
    con = valleys(ws, H, 0.100)
    # v1.2（2026-12-23 复核）：同一行可能同时满足两个阈值 -> 同一条壳面横线
    # 被标成"横带"和"缢缩"两份（实测 99/99 条 constriction **全部**与 transverse_band
    # 同行，100% 重复计数）。缢缩是更显著的缩颈，优先占位，横带只保留未被缢缩占用的行。
    con_y = {y for y, _ in con}
    tb = [(y, p) for y, p in tb if y not in con_y]

    # 横向分区（保留 Xiao 作者术语的分区，与 core 类并列输出）
    PW = int(0.88 * H)
    cand_w = [(v, p) for v, p in V if max(0.55 * H, V_main + 0.05 * H) <= v <= 0.95 * H]
    if cand_w:
        PW = max(max(cand_w, key=lambda t: t[0])[0], int(0.80 * H))
        waist = (max(PW - int(0.03 * H), V_main), PW)
        abd = (V_main, waist[0])
    else:
        waist = None; abd = (V_main, PW)
    def band(y0, y1):
        y0 = max(0, int(y0)); y1 = min(H, int(y1))
        if y1 <= y0: return np.zeros_like(m)
        b = np.zeros_like(m); b[y0:y1, :] = 1
        return (m & b & (1 - wing_all) & (1 - spine)).astype(np.uint8)
    pseudothorax = band(P_th, V_main) if P_th else np.zeros_like(m)
    posterior_waist = band(*waist) if waist else np.zeros_like(m)
    pseudoabdomen = band(*abd)
    basal_skirt = band(PW, H)
    # 壳肋：壳体表面沿轴向的亮线（白顶帽，纵向结构元）
    stv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(0.05 * H)) | 1))
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, stv).astype(np.float32) * shell
    caveal_rib = np.zeros_like(m)
    if th.max() > 0:
        t2 = max(12.0, 0.85 * float(np.percentile(th[shell > 0], 99.9)))
        cand = ((th > t2) & (shell > 0)).astype(np.uint8)
        cand = ndi.binary_opening(cand, np.ones((3, 3))).astype(np.uint8)
        lc, nc = ndi.label(cand)
        for j in range(1, nc + 1):
            comp = (lc == j).astype(np.uint8)
            a = int(comp.sum())
            if a < max(120, 0.0008 * area): continue
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts: continue
            cc = max(cnts, key=cv2.contourArea)
            (cx2, cy2), (w1, h1), ang2 = cv2.minAreaRect(cc)
            L, Wd = max(w1, h1), max(min(w1, h1), 1.0)
            if L / Wd < 3.0: continue          # 壳肋应是纵向长条
            caveal_rib = np.maximum(caveal_rib, comp)
    # 暗斑
    pores, hollows = find_hollows(g, shell, H, W, area)

    # landmarks + 派生量
    LM = landmarks(m, dor)
    A1 = ang(LM["P2"], LM["P1"], LM["P3"])
    A2 = ang(LM["P1"], LM["P2"], LM["P4"])
    A3 = ang(LM["P1"], LM["P3"], LM["P5"])
    slim = A2 + A3 - A1
    sh = math.dist(LM["P1"], LM["P6"])
    sw = math.dist(LM["P4"], LM["P5"])
    # shell_curvature: apical_portion 中心线二次拟合
    ay = np.nonzero(apical.any(axis=1))[0]
    curv = 0.0
    if len(ay) > 10:
        cx = np.array([main_run(apical[y])[0] + main_run(apical[y])[1] - 1 for y in ay], float) / 2.0
        co = np.polyfit(ay.astype(float), cx, 2)
        curv = float(2 * co[0])
    # shell_boundary
    er = ndi.binary_erosion(shell, np.ones((3, 3)))
    boundary = (shell & (1 - er)).astype(np.uint8)
    # 壳壁（标本掩膜去掉翼与棘）——折线类（横带/缢缩）的**线长**必须基于它，
    # 否则线会横穿背翼。
    wall = (m & (1 - wing_all) & (1 - spine)).astype(np.uint8)

    return dict(
        dor=dor, cL=cL, cR=cR, known=known,
        masks=dict(shell=shell, apical_portion=apical, ventral_wing=vw, dorsal_wing=dw,
                   spine=spine, aperture=aperture, ignore_region=ignore,
                   shell_boundary=boundary, caveal_rib=caveal_rib,
                   pseudothorax=pseudothorax, posterior_waist=posterior_waist,
                   pseudoabdomen=pseudoabdomen, basal_skirt=basal_skirt),
        bands=dict(transverse_band=tb, constriction=con),
        spots=dict(pore=pores, surface_hollow=hollows),
        lm=LM, metrics=dict(A1=A1, A2=A2, A3=A3, slimness=slim,
                            shell_height_px=sh, shell_width_px=sw,
                            apical_angle=A1, shell_curvature=curv),
        px_um=px_um, wall=wall,
    )

# ------------------------------------------------------------ 渲染
COL = dict(shell=(120,120,120), apical_portion=(225,60,60), ventral_wing=(215,70,215),
           dorsal_wing=(150,60,215), spine=(255,215,0), aperture=(50,210,210),
           ignore_region=(90,90,90), shell_boundary=(0,255,255), caveal_rib=(255,255,0),
           pseudothorax=(240,150,40), posterior_waist=(190,190,60),
           pseudoabdomen=(60,180,110), basal_skirt=(70,130,235))
ZH = dict(shell="壳体", apical_portion="顶端部", ventral_wing="腹翼", dorsal_wing="背翼",
          spine="刺", aperture="主开口", ignore_region="忽略区", shell_boundary="壳体边界",
          caveal_rib="壳肋", pseudothorax="前胸节", posterior_waist="后腰",
          pseudoabdomen="假腹节", basal_skirt="基裙")

def render(plate, letter, g, m, res, scale=2):
    H, W = m.shape
    base = np.stack([g.astype(np.uint8)] * 3, axis=-1)
    lay = np.zeros((H, W, 3), np.uint8)
    for k, mk in res["masks"].items():
        lay[mk > 0] = COL[k]
    ov = base.copy()
    sel = lay.sum(axis=2) > 0
    ov[sel] = (0.40 * base[sel] + 0.60 * lay[sel]).astype(np.uint8)
    img = Image.fromarray(ov).resize((W * scale, H * scale), Image.LANCZOS)
    dr = ImageDraw.Draw(img)
    for k, pts in [("transverse_band", res["bands"]["transverse_band"]),
                   ("constriction", res["bands"]["constriction"])]:
        col = (255, 140, 0) if k == "transverse_band" else (255, 0, 0)
        for y, p in pts:
            r = main_run(res["wall"][y])
            if not r: continue
            dr.line([(r[0] * scale, y * scale), ((r[1] - 1) * scale, y * scale)], fill=col, width=2)
    for rec in res["spots"]["pore"]:
        x, y, d = rec["cx"] * scale, rec["cy"] * scale, rec["diam_px"] * scale
        dr.ellipse([x - d / 2, y - d / 2, x + d / 2, y + d / 2], outline=(0, 255, 0), width=2)
    for rec in res["spots"]["surface_hollow"]:
        x, y, d = rec["cx"] * scale, rec["cy"] * scale, rec["diam_px"] * scale
        dr.ellipse([x - d / 2, y - d / 2, x + d / 2, y + d / 2], outline=(255, 105, 180), width=2)
    for k, p in res["lm"].items():
        if isinstance(p, bool) or k == "P6_clamped":
            continue
        x, y = p[0] * scale, p[1] * scale
        dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 255, 0), outline=(0, 0, 0))
        dr.text((x + 7, y - 7), k, fill=(255, 255, 0))
    if res["lm"].get("P6_clamped_flag"):
        p = res["lm"]["P6_clamped"]
        x, y = p[0] * scale, p[1] * scale
        dr.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(255, 0, 255), width=2)
        dr.text((x + 7, y + 7), "P6c", fill=(255, 0, 255))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        if cv2.contourArea(c) < 200: continue
        pts = [(int(q[0][0] * scale), int(q[0][1] * scale)) for q in c]
        dr.line(pts + [pts[0]], fill=(0, 255, 255), width=1)
    LW = 330
    canvas = Image.new("RGB", (W * scale + LW, H * scale), (250, 250, 250))
    canvas.paste(img, (0, 0))
    dc = ImageDraw.Draw(canvas)
    f1 = ImageFont.truetype(FONT, 22); f2 = ImageFont.truetype(FONT, 14)
    x0 = W * scale + 10; y = 8
    dc.text((x0, y), f"{plate}_{letter}", font=f1, fill=(0, 0, 0)); y += 28
    dc.text((x0, y), f"D-side={res['dor']} known={res['known']}", font=f2, fill=(0, 0, 0)); y += 18
    dc.text((x0, y), f"cL={res['cL']:.1f} cR={res['cR']:.1f}", font=f2, fill=(0, 0, 0)); y += 22
    for k in ["shell", "apical_portion", "pseudothorax", "posterior_waist", "pseudoabdomen",
              "basal_skirt", "ventral_wing", "dorsal_wing", "spine", "aperture",
              "ignore_region", "shell_boundary", "caveal_rib"]:
        if res["masks"][k].sum() > 0:
            dc.rectangle([x0, y, x0 + 16, y + 12], fill=COL[k])
            lbl = f"{ZH[k]} {k}" + ("（轮廓）" if k == "shell" else "")
            dc.text((x0 + 22, y - 2), lbl, font=f2, fill=(0, 0, 0)); y += 17
    y += 6
    dc.text((x0, y), f"transverse_band x{len(res['bands']['transverse_band'])}", font=f2, fill=(255, 140, 0)); y += 17
    dc.text((x0, y), f"constriction x{len(res['bands']['constriction'])}", font=f2, fill=(255, 0, 0)); y += 17
    dc.text((x0, y), f"pore x{len(res['spots']['pore'])}", font=f2, fill=(0, 160, 0)); y += 17
    dc.text((x0, y), f"surface_hollow x{len(res['spots']['surface_hollow'])}", font=f2, fill=(255, 105, 180)); y += 22
    mt = res["metrics"]
    for k in ["A1", "A2", "A3", "slimness", "shell_height_px", "shell_width_px", "apical_angle", "shell_curvature"]:
        dc.text((x0, y), f"{k} = {mt[k]:.2f}", font=f2, fill=(0, 0, 0)); y += 16
    return canvas

# ------------------------------------------------------------ 入口
if __name__ == "__main__":
    summ = json.load(open(os.path.join(OUT, "summary_auto.json"), encoding="utf-8"))
    PX = {}
    for t in summ:
        for it in summ[t]["items"]:
            PX[it["name"]] = it.get("pixel_size_um")
    coco = dict(info=dict(project="RadioSegNet-reference", source="Xiao et al. 2021 Sci Rep 11:6831 Figs S2-S5",
                          method="full label-set v1 annotation (core+aux+derived+landmarks+attributes)",
                          status="PROVISIONAL - algorithm-assisted, needs expert review",
                          not_applicable=dict(
                              internal_skeleton=dict(
                                  classes=["h_frame", "internal_rod", "stapia_outer", "stapia_inner",
                                           "columella", "trabecula", "patagium"],
                                  gate="illumination == transmitted_light",
                                  reason="Fig. S2-S5 are SEM / reflected-light plate images; internal "
                                         "skeleton is not visible, so these 7 classes cannot be annotated "
                                         "on this plate set. Register them as not_applicable, not as empty."),
                              excluded_classes=dict(
                                  classes=["pore_opening", "spine_projection",
                                           "ogane_suzuki_discoid_terms", "taxon_as_instance_class"],
                                  reason="excluded by label-set v1 design")),
                          caveat="ventral_wing / dorsal_wing are assigned from the chord-deviation "
                                 "heuristic (D-side = strongly convex side, Xiao Supplement 4). "
                                 "The a-rod position is NOT visible on these plates, so the side "
                                 "assignment is unverified and must be checked by an expert."),
                categories=[], images=[], annotations=[])
    CATS = ["shell","apical_portion","ventral_wing","dorsal_wing","spine","aperture","ignore_region",
            "shell_boundary","transverse_band","constriction","pore","surface_hollow","caveal_rib",
            "pseudothorax","posterior_waist","pseudoabdomen","basal_skirt"]
    for i, n in enumerate(CATS, 1):
        coco["categories"].append(dict(id=i, name=n))
    cat = {c["name"]: c["id"] for c in coco["categories"]}
    ann = 1; stats = {}
    for tag, fn in PLATES:
        g = np.array(Image.open(os.path.join(RAW, fn)).convert("L"))
        lab, specs = extract(g)
        specs.sort(key=lambda s: (s["y0"] + s["y1"]) / 2)
        rows = []
        for s in specs:
            c = (s["y0"] + s["y1"]) / 2
            if rows and abs(c - rows[-1]["c"]) < 0.45 * max(s["h"], rows[-1]["h"]):
                rows[-1]["items"].append(s); rows[-1]["n"] += 1
                rows[-1]["c"] = (rows[-1]["c"] * (rows[-1]["n"] - 1) + c) / rows[-1]["n"]
            else:
                rows.append(dict(c=c, n=1, h=s["h"], items=[s]))
        seq = []
        k = 0
        for r in rows:
            r["items"].sort(key=lambda s: s["x0"])
            for s in r["items"]:
                s["letter"] = LETTERS[k]; k += 1; seq.append(s)
        pdir = os.path.join(OUT, "full", tag); os.makedirs(pdir, exist_ok=True)
        stats[tag] = []
        for s in seq:
            nm = f"{tag}_{s['letter']}"
            m = (lab[s["y0"]:s["y1"], s["x0"]:s["x1"]] == s["id"]).astype(np.uint8)
            crop = g[s["y0"]:s["y1"], s["x0"]:s["x1"]]
            closeup = (s["h"] / s["w"]) < 1.5
            if closeup:
                res = None
            else:
                res = process(tag, s["letter"], crop, m, PX.get(nm))
            rec = dict(name=nm, plate=tag, letter=s["letter"], closeup=closeup,
                       taxon=TAXON.get(nm, ""), pixel_size_um=PX.get(nm))
            if res:
                rec.update(dor=res["dor"], orientation_known=res["known"],
                           cL=res["cL"], cR=res["cR"],
                           region_px={k: int(v.sum()) for k, v in res["masks"].items()},
                           n_transverse_band=len(res["bands"]["transverse_band"]),
                           n_constriction=len(res["bands"]["constriction"]),
                           n_pore=len(res["spots"]["pore"]),
                           n_surface_hollow=len(res["spots"]["surface_hollow"]),
                           landmarks=lm_json(res["lm"]),
                           metrics={k: round(v, 4) for k, v in res["metrics"].items()})
                canvas = render(tag, s["letter"], crop, m, res)
                canvas.save(os.path.join(pdir, f"{nm}_full.png"))
                imid = len(coco["images"]) + 1
                mt = res["metrics"]
                coco["images"].append(dict(id=imid, file_name=f"{tag}/{nm}.png", width=s["w"], height=s["h"],
                                           plate=tag, letter=s["letter"], taxon=TAXON.get(nm, ""),
                                           landmarks=lm_json(res["lm"]),
                                           derived=dict(A1=round(mt["A1"], 3), A2=round(mt["A2"], 3),
                                                        A3=round(mt["A3"], 3), slimness=round(mt["slimness"], 3),
                                                        shell_height_px=round(mt["shell_height_px"], 2),
                                                        shell_width_px=round(mt["shell_width_px"], 2),
                                                        apical_angle=round(mt["apical_angle"], 3),
                                                        shell_curvature=round(mt["shell_curvature"], 8)),
                                           attributes=dict(view="lateral", illumination="SEM",
                                                           scale_bar_present=True,
                                                           pixel_size_um=PX.get(nm),
                                                           taxon=TAXON_GENUS,
                                                           orientation_known=res["known"],
                                                           dorsal_side=(res["dor"] if res["known"] else None),
                                                           # v6：补 wing_side_verified 键（旧版缺，下游无法区分来源）。
                                                           # 口径与 xy2022 完全一致：= orientation_known（两侧凸度可分）。
                                                           # 注意本来源与 xy2022 都**没有**独立 a-rod 验证；手册 §2.3 的
                                                           # "不得进入训练集或统计"只针对 orientation_known=false 的面板，
                                                           # 那些面板的 dorsal_side 已在 build_dataset 置 null。
                                                           wing_side_verified=bool(res["known"]),
                                                           dorsal_bulge=bool(res["cR" if res["dor"] == "R" else "cL"] > max(5.0, 0.030 * s["w"])),
                                                           specimen_state="complete",
                                                           preservation="good",
                                                           dimorphism_type="normal")))
                # aperture 的检出状态单独记录：
                #   annotated        = 正常导出
                #   filtered_small   = 掩膜层检出，但连通域面积 < 60px 被导出阈值过滤（底缘毛刺，非真基口）
                #   not_detected     = 掩膜层就没有（基部封闭或开口不可见）
                ap_status = "not_detected"
                if res["masks"]["aperture"].sum() > 0:
                    _ap_ok = False
                    for _c in cv2.findContours(res["masks"]["aperture"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        if cv2.contourArea(_c) >= 60: _ap_ok = True; break
                    ap_status = "annotated" if _ap_ok else "filtered_small"
                img_rec = coco["images"][-1]
                img_rec["aperture_status"] = ap_status
                img_rec["aperture_px"] = int(res["masks"]["aperture"].sum())
                _ann0 = len(coco["annotations"])
                for rn, rm in res["masks"].items():
                    if rm.sum() == 0: continue
                    # 含内洞的掩膜（壳体上的暗斑、shell_boundary 这种细带）无法用 COCO 多边形表达
                    # ——多边形是并集，填不出洞，会把整条带子填成整块壳体。这类改用 RLE。
                    if has_holes(rm):
                        coco["annotations"].append(dict(
                            id=ann, image_id=imid, category_id=cat[rn], segmentation=rle_encode(rm),
                            area=float(rm.sum()), bbox=list(cv2.boundingRect(rm)), iscrowd=0,
                            source="auto-full"))
                        ann += 1
                        continue
                    for c in cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
                        if cv2.contourArea(c) < 60: continue
                        # 不做简化，保证导出的多边形栅格化后与掩膜完全一致（核心类零重叠）
                        # area 统一用"栅格化后的像素数"，与 RLE 条目口径一致
                        # （cv2.contourArea 是穿过像素中心的多边形面积，会比像素数小 1-9%）
                        filled = np.zeros_like(rm)
                        cv2.fillPoly(filled, [c], 1)
                        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                            segmentation=[sum([[int(q[0][0]), int(q[0][1])] for q in c], [])],
                            area=float(filled.sum()), bbox=list(cv2.boundingRect(c)), iscrowd=0,
                            source="auto-full"))
                        ann += 1
                # v6：spine 走上面的通用循环，漏填 position（手册 §4.5 必填属性）。
                # 本来源没有顶-基轴（未做 landmarks 主轴判定），统一记 unknown。
                for _a in coco["annotations"][_ann0:]:
                    if _a["category_id"] == cat["spine"]:
                        _a["attributes"] = {"position": "unknown"}
                # 折线类（横带 / 缢缩）：COCO 的 polygon 必须闭合且非共线（>=3 顶点），
                # 而手册 §5.1/§5.4 规定这两类是**折线**。COCO 表达不了开放折线 ->
                # 落成沿脊线的窄带（emit_polyline）。旧实现写 [[x0,y,x1,y]]（2 顶点、
                # 共线、零面积），在 pycocotools 的 frPoly 下是**非法多边形**；
                # 线长还取自含翼的 m，会横穿背翼。v1.2：线长改取 res["wall"]。
                for rn, pts in [("transverse_band", res["bands"]["transverse_band"]),
                                ("constriction", res["bands"]["constriction"])]:
                    segs = []
                    for y, p in pts:
                        r = main_run(res["wall"][y])
                        if not r: continue
                        segs.append((int(y), int(r[0]), int(r[1])))
                    ann = emit_polyline(coco, cat, imid, rn, segs, s["h"], s["w"], ann)
                for rn, lst in [("pore", res["spots"]["pore"]), ("surface_hollow", res["spots"]["surface_hollow"])]:
                    for rc in lst:
                        x, y, d = rc["cx"], rc["cy"], rc["diam_px"]
                        # 标签集里 pore / surface_hollow 的标注类型是 point_or_ellipse：
                        # 用 12 边形近似椭圆（比菱形更接近真实孔洞，面积也接近连通域面积）
                        tha = np.linspace(0, 2 * np.pi, 12, endpoint=False)
                        poly = np.stack([x + (d / 2) * np.cos(tha), y + (d / 2) * np.sin(tha)], 1)
                        pm = np.zeros((s["h"], s["w"]), np.uint8)
                        ipoly = np.round(poly).astype(np.int32)
                        cv2.fillPoly(pm, [ipoly], 1)
                        # v1.2（2026-12-23 复核）：坐标存**整数**。旧实现存 1 位小数的浮点，
                        # 解码时再取整会与当时算 area 的坐标产生 ±1 px 的漂移
                        # （实测 pore 90 条 / surface_hollow 13 条 的 area 与解码像素不符）。
                        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                            segmentation=[[int(v) for v in ipoly.reshape(-1)]],
                            area=float(pm.sum()), bbox=list(cv2.boundingRect(pm)), iscrowd=0,
                            source="auto-full"))
                        ann += 1
            else:
                rec["note"] = "closeup (h/w<1.5): full label set not applicable"
                Image.fromarray(crop).save(os.path.join(pdir, f"{nm}.png"))
                coco["images"].append(dict(id=len(coco["images"]) + 1, file_name=f"{tag}/{nm}.png",
                    width=s["w"], height=s["h"], plate=tag, letter=s["letter"],
                    taxon=TAXON.get(nm, ""), closeup=True,
                    aperture_status="not_applicable", aperture_px=0,
                    attributes=dict(view="unknown", illumination="SEM", scale_bar_present=True,
                                    pixel_size_um=PX.get(nm), taxon=TAXON_GENUS,
                                    orientation_known=False, dorsal_side=None,
                                    specimen_state="partial", dimorphism_type="unknown")))
            stats[tag].append(rec)
        print(f"{tag}: {len(seq)} panels")
    json.dump(coco, open(os.path.join(OUT, "coco_full.json"), "w"), ensure_ascii=False)
    json.dump(stats, open(os.path.join(OUT, "full_stats.json"), "w"), ensure_ascii=False, indent=1)
    print("annotations:", len(coco["annotations"]))
    print("polyline_skipped:", dict(POLYLINE_SKIPPED))

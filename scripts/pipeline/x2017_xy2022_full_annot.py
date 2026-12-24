# -*- coding: utf-8 -*-
"""RadioSegNet —— Xiao 2017 (Fig 1-2) 与肖异凡 2022 博士论文图版 1-32 的全类别标注

与 Xiao 2021 Fig S2-S5 的标注要求一致：
  自动层（面板切分 + 掩膜 + 逐类分割）+ 全标签集 v1 + 校验 + 可视化 + 报告

形态门控（morphotype gate）
-----------------------
标签集 v1 的 Albaillellaria 专属类（apical_portion / ventral_wing / dorsal_wing /
aperture / transverse_band / constriction / caveal_rib / pseudothorax /
posterior_waist / pseudoabdomen / basal_skirt / landmarks P1-P6）是为**锥形**
Albaillellaria 定义的。本批图版含大量球形/多臂/盘状类型，这些类在几何上不存在，
按"登记 not_applicable"处理（与上一批对内部骨骼的处理一致），而不是照搬几何切分。
"""
import os, sys, json, math, collections
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as ndi
from scipy.signal import find_peaks

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
sys.path.insert(0, os.path.join(PROJ, "scripts", "pipeline"))
import xiao2021_full_annot as X
import x2017_lib as L

FONT = r"C:\Windows\Fonts\msyh.ttc"

# ------------------------------------------------------------------ 形态门控
# 依据：肖异凡 2022 博士论文的**系统分类章**（Order/Family/Genus 层级由
# scripts/audit/tax_hier2.py 从 PDF 直接提取，见 data/interim/thesis_taxonomy.json），
# 以及论文 p117 对 Albaillella 的定义：
#   "any species with **unperforated conical sack** with one/two wings and two rods"
#
# v1.2 修正（2026-12-23 审计）：v1.1 的 CONICAL 是**按形状**的操作性分组，
# 把目 Latentifistularia 的属（Ishigaum / Ishigum / Cauletella / Shangella /
# Foremanhelena / Ormistonella / Quadricaulis …）误当成了 Albaillellaria，
# 导致 Albaillellaria 专属类（apical_portion / 翼 / Ito 分区 / P1-P6）被套用到
# 别的目。论文的再鉴定表显示这些属与 Latentifistula 同族（Latentifistulidae /
# Ishigaidae / Ormistonellidae），属**目 Latentifistularia**，不是 Albaillellaria。
# 改为**按目**门控。

# 目 Albaillellaria（Albaillellidae + Follicucullidae）—— 不穿孔锥形囊
ALBAILLELLARIA = {
    "Albaillella", "Albeillella", "Pseudoalbaillella", "Neoalbaillella", "Longtanella",
}
# 目 Latentifistularia—— 近端管不穿孔、远端多孔/海绵状（论文 p143 Foremanhelena）
LATENTIFISTULARIA = {
    "Ishigaum", "Ishigum", "Cauletella", "Foremanhelena", "Shangella",
    "Ormistonella", "Quadricaulis", "Latentifistula", "Latentifistularia",
    "Latentidiota", "Latentibifistula", "Ruzhencevispongus", "Pseudotormentus",
    "Kashiwara", "Triplanospongos", "Quinqueremis", "Palaeoxyphostylus",
}
# 目 Entactinaria（Polycystinea）—— 穿孔
POLYCYSTINEA = {
    "Entactinia", "Entactinia?", "Astroentactinia", "Astroentactinia?",
    "Triaenosphaera", "Triaenosphaera?", "Trilonche", "Trilonche?",
    "Paratriposphaera", "Hegleria", "Paracopicyntra", "Paracopicyntra?",
    "Copicyntra", "Klaengspongus", "Stigmosphaerostylus", "Spongentactinella",
    "Wuyia",
}
# 目 Spumellaria —— 穿孔/海绵状
SPUMELLARIA = {
    "Copicyntroides", "Tetrapaurinella", "Paurinella", "Yujingella",
    "Zhuangodiscus", "Tetraspongodiscus", "Tetraspongodiscus?", "Dalongicaepa",
    "Archaeospongoprunum",
}
ILL_MAP = {"SEM": "SEM", "micro-XCT": "micro_xct", "TLM": "transmitted_light"}
GENUS_VOCAB = {"Albaillella": "Albaillella", "Albeillella": "Albaillella",
               "Pseudoalbaillella": "Pseudoalbaillella", "Neoalbaillella": "Neoalbaillella",
               "Longtanella": "Longtanella"}


def genus_of(taxon):
    return taxon.split()[0] if taxon else ""


def morphotype(taxon):
    g = genus_of(taxon)
    if g in ALBAILLELLARIA:
        return "albaillellaria"
    if g in LATENTIFISTULARIA:
        return "latentifistularia"
    if g in POLYCYSTINEA:
        return "polycystinea"
    if g in SPUMELLARIA:
        return "spumellaria"
    return "unclassified"


def perforation(taxon):
    """壳体穿孔性（门控 pore 类）。
    imperforate：目 Albaillellaria（论文 p117 "unperforated conical sack"）
    porous_distal：目 Latentifistularia（近端管不穿孔、远端海绵状）
    perforate：目 Entactinaria / Spumellaria
    """
    mt = morphotype(taxon)
    if mt == "albaillellaria":
        return "imperforate"
    if mt == "latentifistularia":
        return "porous_distal"
    if mt in ("polycystinea", "spumellaria"):
        return "perforate"
    return "unknown"

def genus_vocab(taxon):
    return GENUS_VOCAB.get(genus_of(taxon), "other")


# ------------------------------------------------------------------ 通用棘检测
def find_spines_radial(m, ratio=1.15, nb=180, min_frac=0.0004):
    """径向扇区法：以最大内切圆心为极点，r(theta) 超过中位半径 ratio 倍的角扇区算棘。

    对球形/多臂类型（Dalongicaepa 的 2 根极刺、Tetraspongodiscus 的 4 根交叉刺）
    比开运算/测地法可靠：棘本身就是"径向伸出去"的部分。
    """
    H, W = m.shape
    if m.sum() < 100:
        return np.zeros_like(m)
    mf = ndi.binary_fill_holes(m).astype(np.uint8)
    dt = ndi.distance_transform_edt(mf)
    iy, ix = np.unravel_index(int(np.argmax(dt)), dt.shape)
    cy, cx = float(iy), float(ix)
    ys, xs = np.nonzero(m)
    rr = np.hypot(ys - cy, xs - cx)
    th = np.arctan2(ys - cy, xs - cx)
    bi = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    rmax = np.zeros(nb)
    np.maximum.at(rmax, bi, rr)
    rmax = ndi.uniform_filter1d(rmax, 5, mode="wrap")
    base = float(np.median(rmax))
    sel = rmax > ratio * base
    spine = np.zeros_like(m)
    k = sel[bi] & (rr > base)
    spine[ys[k], xs[k]] = 1
    lp, n = ndi.label(spine)
    out = np.zeros_like(m)
    for j in range(1, n + 1):
        comp = (lp == j).astype(np.uint8)
        a = int(comp.sum())
        if a < max(30, min_frac * m.sum()):
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        (ccx, ccy), (w1, h1), ang = cv2.minAreaRect(c)
        Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        if Lg / Wd < 1.8:
            continue
        out = np.maximum(out, comp)
    return out


def find_spines_generic(m, frac=0.05, min_frac=0.0004):
    """测地重建法：把"细而长"的突起从壳体上剥下来当棘。

    对锥形 Albaillellaria 的短刺与球形类型的长刺都适用（X.find_spines 的
    开运算+长宽比判据只对短刺有效，对 Dalongicaepa 这类长刺会漏检）。
    """
    H, W = m.shape
    area = float(m.sum())
    if area < 50:
        return np.zeros_like(m)
    r = max(2, int(frac * max(H, W)))
    # 多孔/网格状壳体的距离变换最大值很小（最近背景就在孔边），必须先在"填洞后的
    # 实心轮廓"上算距离变换，否则种子为空、整块壳体被误判成棘。
    mf = ndi.binary_fill_holes(m).astype(np.uint8)
    dt = ndi.distance_transform_edt(mf)
    if dt.max() <= r:
        k = max(3, int(0.03 * max(H, W))) | 1
        stc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mf2 = cv2.morphologyEx(m, cv2.MORPH_CLOSE, stc)
        mf2 = ndi.binary_fill_holes(mf2).astype(np.uint8)
        dt2 = ndi.distance_transform_edt(mf2)
        if dt2.max() > dt.max():
            mf, dt = mf2, dt2
    seed = (dt > r).astype(np.uint8)
    if seed.sum() < 20:
        return np.zeros_like(m)
    seed = X.largest_comp(seed)
    # 注意：不能用测地重建（binary_propagation 会沿掩膜灌满整条棘），
    # 必须用"种子按 r 膨胀后交集"来定义虫体，细刺才会被剥下来。
    st = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    body = (cv2.dilate(seed, st) & mf).astype(np.uint8)
    protr = (mf & (1 - body) & m).astype(np.uint8)
    lp, n = ndi.label(protr)
    spine = np.zeros_like(m)
    for j in range(1, n + 1):
        comp = (lp == j).astype(np.uint8)
        a = int(comp.sum())
        if a < max(30, min_frac * area):
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        (cx, cy), (w1, h1), ang = cv2.minAreaRect(c)
        Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        if Lg / Wd >= 2.5 and Lg >= 0.03 * max(H, W):
            spine = np.maximum(spine, comp)
    return spine


def find_wings2(m, r_f=0.10, y_top=0.15, y_bot=0.88, min_a_f=0.004,
                min_l_f=0.05, edge_f=0.40):
    """锥形壳（Albaillella 等）的侧向突起（翼）。

    X.find_wings 用"边缘相对平滑基线的外凸"，对**宽基底、向尖端渐细**的长突起
    会漏检（基线窗口 0.10H 比突起本身还窄，基线被突起自身拉偏）。这里改用
    各向同性圆盘开运算：填洞后壳体竖向/横向都厚实，突起是"细"的，开运算把
    突起剥掉，剩下的就是壳体主体；突起 = 掩膜 - 主体。

    伪突起过滤：
      * 顶端 15% / 基部 12% 的行直接清零（锥顶与基部裙边会被开运算削掉）；
      * 质心必须落在掩膜左右外缘 40% 之内（排除横贯全宽的基部裙边）。

    掩膜致密度门限：面板切分错误时掩膜会是细弧/杆状（fill < 0.20），
    圆盘开运算必然把这种掩膜整块判成突起，此时直接返回 0。
    """
    H, W = m.shape
    area = float(m.sum())
    ys0, xs0 = np.nonzero(m)
    bbox_a = max(1, (int(ys0.max()) - int(ys0.min()) + 1) *
                 (int(xs0.max()) - int(xs0.min()) + 1))
    if area / bbox_a < 0.20:
        return np.zeros_like(m)
    mf = ndi.binary_fill_holes(m).astype(np.uint8)
    r = max(3, int(r_f * min(H, W)))
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    body = cv2.morphologyEx(mf, cv2.MORPH_OPEN, se)
    body = X.largest_comp(body)
    body = cv2.dilate(body, se)
    proj = (mf & (1 - body) & m).astype(np.uint8)
    proj[:int(y_top * H), :] = 0
    proj[int(y_bot * H):, :] = 0
    ys, xs = np.nonzero(m)
    xmin, xmax = int(xs.min()), int(xs.max())
    span = max(1, xmax - xmin)
    l, n = ndi.label(proj)
    out = np.zeros_like(m)
    for j in range(1, n + 1):
        c = (l == j).astype(np.uint8)
        a = int(c.sum())
        if a < max(40, min_a_f * area):
            continue
        cy, cx = np.nonzero(c)
        cxm = float(cx.mean())
        if not (cxm < xmin + edge_f * span or cxm > xmax - edge_f * span):
            continue
        cnts, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cc = max(cnts, key=cv2.contourArea)
        (ccx, ccy), (w1, h1), ang = cv2.minAreaRect(cc)
        Lg = max(w1, h1)
        if Lg < min_l_f * max(H, W):
            continue
        out = np.maximum(out, c)
    return out


def spines_peak(m, nb=360, base_pct=20, prom_f=0.20, dist_f=8, sec_f=0.40,
                min_a_f=0.004, lwr=1.8, min_l_f=0.05):
    """球形/网格壳（Tetraspongodiscus、Dalongicaepa）的径向棘。

    以最大内切圆心为极点算 r(theta)，用**低分位**（20%）而不是中位数作壳体
    半径基线（棘占的角域可达 1/3，中位数会被抬高），再在 r(theta) 上找**峰**，
    每个峰 = 一根棘，扇区取峰两侧 r(theta) > base + 0.40*(peak-base) 的连续角域。
    这样相邻棘不会经壳缘连成一块（旧实现用单阈值，A1 的 4 根棘会并成 2 块）。
    """
    H, W = m.shape
    area = float(m.sum())
    mf = ndi.binary_fill_holes(m).astype(np.uint8)
    dt = ndi.distance_transform_edt(mf)
    iy, ix = np.unravel_index(int(np.argmax(dt)), dt.shape)
    cy, cx = float(iy), float(ix)
    ys, xs = np.nonzero(m)
    rr = np.hypot(ys - cy, xs - cx)
    th = np.arctan2(ys - cy, xs - cx)
    bi = ((th + np.pi) / (2 * np.pi) * nb).astype(int) % nb
    rmax = np.zeros(nb)
    np.maximum.at(rmax, bi, rr)
    base = float(np.percentile(rmax, base_pct))
    rs = ndi.uniform_filter1d(rmax, 3, mode="wrap")
    pk, props = find_peaks(rs, prominence=max(0.10 * base, prom_f * (rs.max() - base)),
                           distance=max(6, nb // dist_f))
    sp = np.zeros_like(m)
    for p in pk:
        thr_j = base + sec_f * (rs[p] - base)
        lo = p
        while lo > 0 and rs[lo - 1] > thr_j and (p - lo) < nb // 4:
            lo -= 1
        hi = p
        while hi < nb - 1 and rs[hi + 1] > thr_j and (hi - p) < nb // 4:
            hi += 1
        bins = np.zeros(nb, bool)
        bins[lo:hi + 1] = True
        k = bins[bi] & (rr > base)
        sp[ys[k], xs[k]] = 1
    # 同一根棘可能被壳缘/裁切打断成几块（B2、D 各有一根被拆成 2 块），
    # 按角向质心合并 |dtheta| < 20 deg 的相邻碎块。
    l, n = ndi.label(sp)
    comps = []
    for j in range(1, n + 1):
        c = (l == j).astype(np.uint8)
        a = int(c.sum())
        if a < max(60, min_a_f * area):
            continue
        cnts, _ = cv2.findContours(c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cc = max(cnts, key=cv2.contourArea)
        (ccx, ccy), (w1, h1), ang = cv2.minAreaRect(cc)
        Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
        if Lg / Wd < lwr or Lg < min_l_f * max(H, W):
            continue
        ys2, xs2 = np.nonzero(c)
        th2 = math.atan2(float(ys2.mean()) - cy, float(xs2.mean()) - cx)
        comps.append([c, a, th2])
    comps.sort(key=lambda t: t[2])
    merged = []
    for c, a, th2 in comps:
        if merged and abs(th2 - merged[-1][2]) < math.radians(20.0):
            merged[-1][0] = np.maximum(merged[-1][0], c)
            merged[-1][1] += a
        else:
            merged.append([c, a, th2])
    if len(merged) > 1 and abs(merged[0][2] + 2 * math.pi - merged[-1][2]) < math.radians(20.0):
        merged[0][0] = np.maximum(merged[0][0], merged[-1][0])
        merged[0][1] += merged[-1][1]
        merged.pop()
    out = np.zeros_like(m)
    cnt = 0
    for c, a, th2 in merged:
        out = np.maximum(out, c)
        cnt += 1
    return out, cnt


# ------------------------------------------------------------------ 面板材料检测
def panel_extra_material(g, m, aperture=None):
    """面板裁剪内、标本之外的"材料"（邻标本 / 烧录数字 / 比例尺条）。

    背景电平必须**按面板自适应**：
    * 用灰度直方图的**众数**而不是固定阈值 —— 固定 `g > 30` 在浅底面板
      （Xiao 2017 Fig.2B2 的 TLM 浅底，中间 235 / 四周黑框）会把整块背景
      判成 ignore_region；
    * 用**裁剪边框中位数**与众数的一致性做守卫：背景不均匀（浅底 + 黑框）
      或标本与背景对比不足时**直接跳过**，宁可不标也不误标；
    * 按标本与背景的**极性**决定阈值（深底 / 浅底两种情况）；
    * 扣掉 aperture（主开口是壳体空腔，不是外来材料）。

    返回 (extra_mask, status)。
    """
    H, W = g.shape
    md = cv2.dilate(m, np.ones((5, 5))).astype(np.uint8)
    hist = np.bincount(g.reshape(-1), minlength=256)
    bg = int(np.argmax(hist))
    b = np.concatenate([g[0, :], g[-1, :], g[:, 0], g[:, -1]]).astype(np.float32)
    border_med = float(np.median(b))
    mm = float(g[m > 0].mean()) if int(m.sum()) > 0 else float(bg)
    if abs(border_med - bg) > 40.0:
        return np.zeros_like(m), "skipped_nonuniform_background"
    if abs(mm - bg) < 12.0:
        return np.zeros_like(m), "skipped_low_contrast"
    if mm >= bg:
        fg = (g > bg + 12.0).astype(np.uint8)      # 标本比背景亮（深底图）
    else:
        fg = (g < bg - 12.0).astype(np.uint8)      # 标本比背景暗（浅底图）
    extra = (fg & (1 - md)).astype(np.uint8)
    if aperture is not None:
        extra = (extra & (1 - aperture)).astype(np.uint8)
    lx, nx = ndi.label(extra)
    for j in range(1, nx + 1):
        c = (lx == j).astype(np.uint8)
        if int(c.sum()) < 40:
            extra = extra & (1 - c)
    return extra, "ok"


# ------------------------------------------------------------------ 孔洞分类
def classify_holes(m, shell, H, W, area, aperture_seed=None, wing=None, spine=None,
                     apical=None, perforation="unknown", basal_opening=False):
    """壳掩膜上的洞：可分辨且成圆 => pore；大而畸形 => ignore_region；
    锥形的基部大洞 => 主开口（basal aperture）。

    **两遍法**（v1.2 审计修复）：第一遍先找出基部大洞并入 aperture，
    再用**最终**的 aperture 重新扣除，才能保证 aperture 与 ignore_region
    互斥（单遍法时行间开口把基部洞切成两半，一半进 aperture、一半进
    ignore_region，审计在 8 个面板上抓到了这类重叠）。

    v1.2 修正：
    * **pore 必须可分辨**：d >= max(8.0, 0.03*min(H,W)) px。
      该图版只有 ~128 dpi（标本 150–200 px），2–4 px 的暗点是阈值噪声而不是孔；
      旧判据（只要 d <= 9.6 就算孔）把噪声全收成"孔"，而真正的穿孔（d 8–12 px）
      反而因 d > 9.6 被判成 ignore_region —— 判据正好反了。
    * **perforation == "imperforate"（目 Albaillellaria）不产 pore**，
      改记显式负标签（schema 的 requires_negative_label）。
    """
    filled = ndi.binary_fill_holes(shell)
    hole_all = (filled & (1 - shell)).astype(np.uint8)
    d_min = max(8.0, 0.03 * min(H, W))
    a_big = max(150.0, 0.020 * area)
    # ---- 第一遍：基部大洞 -> 主开口 ----
    ap_hole = np.zeros_like(m)
    if basal_opening:
        lh, nh = ndi.label(hole_all)
        for j in range(1, nh + 1):
            comp = (lh == j).astype(np.uint8)
            a = int(comp.sum())
            if a < a_big:
                continue
            cy = float(np.nonzero(comp)[0].mean())
            if cy > 0.70 * H:
                ap_hole = np.maximum(ap_hole, comp)
    aperture = np.zeros_like(m)
    if aperture_seed is not None:
        aperture = aperture_seed.astype(np.uint8).copy()
    aperture = np.maximum(aperture, ap_hole)
    aperture = (aperture & (1 - m)).astype(np.uint8)
    # ---- 第二遍：扣掉最终 aperture / 翼 / 棘 / 顶端部后再分类 ----
    ex = aperture.copy()
    for extra in (wing, spine, apical):
        if extra is not None:
            ex = np.maximum(ex, extra)
    hole = (hole_all & (1 - ex)).astype(np.uint8)
    lh, nh = ndi.label(hole)
    pores, ignore = [], np.zeros_like(m)
    sub_res = 0
    for j in range(1, nh + 1):
        comp = (lh == j).astype(np.uint8)
        a = int(comp.sum())
        if a < 4:
            continue
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        circ = 4 * math.pi * cv2.contourArea(c) / max(peri * peri, 1e-6)
        d = 2.0 * math.sqrt(a / math.pi)
        ys, xs = np.nonzero(comp)
        if perforation == "imperforate":
            ignore = np.maximum(ignore, comp)      # 不穿孔：洞都是破损/缺失
            continue
        if d >= d_min and circ >= 0.40 and a <= max(150.0, 0.010 * area):
            pores.append(dict(cx=float(xs.mean()), cy=float(ys.mean()), area=a,
                              diam_px=d, circ=round(float(circ), 3), mask=comp))
        else:
            if d < d_min and a <= max(150.0, 0.010 * area):
                sub_res += 1
            ignore = np.maximum(ignore, comp)
    return pores, ignore, aperture, sub_res


# ------------------------------------------------------------------ v1.3 修补
# 噪声阈值改成**像素面积**而不是 contourArea：
#   v1.2 的 cv2.contourArea(c) < 60 会把 1 px 宽的细棘当成噪声丢掉
#   （审计实测：面积 98 px / contourArea 0.5 的棘被静默丢弃）。
MIN_PX = dict(shell=60, apical_portion=60, ventral_wing=15, dorsal_wing=15,
              spine=8, aperture=60, ignore_region=40, shell_boundary=60,
              caveal_rib=60)


def keep_wing_fragments(mask, min_px=20):
    """保留翼的**全部**碎片（>=min_px 的连通域）。

    v1.3 修正：旧实现用 X.largest_comp 只留最大连通块，被棘切断的次级翼碎片
    直接丢失（审计实测 4280 px / 41 个面板；plate08_4 一例 503 px，
    且 unc_proc 与"落在 wing_all 碎片上的像素"逐面板完全相等）。
    翼的边界本来就允许被棘切断（手册 §7.3 规则 3），碎片仍属同一片翼，
    因此不丢弃；只有 <min_px 的噪声斑点才丢。
    """
    l, n = ndi.label(mask)
    if n <= 1:
        return mask
    keep = np.zeros_like(mask)
    for j in range(1, n + 1):
        c = (l == j).astype(np.uint8)
        if int(c.sum()) >= min_px:
            keep = np.maximum(keep, c)
    return keep


def reconcile_orphans(core, m, ignore_name="ignore_region", min_px=None):
    """像素归属对账（手册 §5 验收线：核心类掩膜导出后必须满足
    shell + apical + wings + spines + aperture + ignore == 有效区，容差 ≤0.5%）。

    两步：
    (a) **过小的类整块改归最近邻**：某个核心类总面积低于导出阈值时，
        导出阶段会被整条丢弃，它的像素就成了无归属像素
        （实测：plate22_14 的 ventral_wing 只有 2 px，导出时被丢，2 px 悬空）。
    (b) 剩余无归属像素按最近邻并入已有核心类。
    保证 §7.1 规则 3「所有像素必须归属且仅归属一个核心类」。
    ignore_region 优先（标注顺序第一条），其像素不参与再分配。
    返回被并入/改归的像素数。
    """
    names = ("shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine")
    ign = core.get(ignore_name)
    protected = (m > 0)
    if ign is not None:
        protected &= (ign == 0)
    lab = np.zeros(m.shape, np.int32)
    for i, cn in enumerate(names, start=1):
        lab[core[cn] > 0] = i
    n = 0
    # (a) 过小的类整块改归最近邻
    if min_px:
        for i, cn in enumerate(names, start=1):
            if cn == "shell":
                continue
            if int((lab == i).sum()) < min_px.get(cn, 0):
                n += int((lab == i).sum())
                lab[lab == i] = 0
    # (b) 无归属像素按最近邻分配
    orphan = protected & (lab == 0)
    n += int(orphan.sum())
    if orphan.sum():
        if (lab > 0).sum() == 0:
            lab[orphan] = 1
        else:
            idx = ndi.distance_transform_edt(lab == 0, return_distances=False,
                                             return_indices=True)
            src = lab[idx[0], idx[1]]
            lab[orphan] = src[orphan]
    # (c) 写回（lab 天然互斥）
    for i, cn in enumerate(names, start=1):
        core[cn] = (lab == i).astype(np.uint8)
    return n


def spine_position(comp, axis):
    """棘的 position（手册 §4.5 必填属性）。

    词表：apical / dorsal / ventral / lateral / apertural_marginal / unknown。
    判定（v1.3 规则）：
      t = 棘质心沿"壳体主轴（顶->基）"的归一化投影
      t <= 0.25  -> apical
      t >= 0.85  -> apertural_marginal
      否则：
        腹背侧已知（orientation_known=true 且 dorsal_side 有值）-> dorsal / ventral
        否则 -> lateral（手册定义："侧向，腹背不明"）
      主轴不存在（球形/盘状等无顶基之分的类群）-> unknown
    """
    if not axis:
        return "unknown"
    (ax, ay), (bx, by) = axis["apex"], axis["base"]
    ys, xs = np.nonzero(comp)
    cx, cy = float(xs.mean()), float(ys.mean())
    vx, vy = bx - ax, by - ay
    L = math.hypot(vx, vy)
    if L <= 1e-6:
        return "unknown"
    ux, uy = vx / L, vy / L
    t = ((cx - ax) * ux + (cy - ay) * uy) / L
    if t <= 0.25:
        return "apical"
    if t >= 0.85:
        return "apertural_marginal"
    if not axis.get("known", False) or axis.get("dorsal") is None:
        return "lateral"
    off = (cx - ax) * (-uy) + (cy - ay) * ux
    side = "L" if off < 0 else "R"
    return "dorsal" if side == axis["dorsal"] else "ventral"


# ------------------------------------------------------------------ 主流程
def process2(plate, panel, g, m, px_um, morph, illum, perf="unknown"):
    H, W = m.shape
    area = float(m.sum())
    R = dict(morph=morph, not_applicable={}, perf=perf)

    wing_all = np.zeros_like(m)
    spine = np.zeros_like(m)
    n_spine = 0
    if morph == "albaillellaria":
        # Albaillella 的侧向突起宽基底、向尖端渐细，X.find_wings 的"边缘外凸"
        # 判据会漏检（基线窗口比突起还窄）。改用圆盘开运算剥离（find_wings2）。
        # 与 Xiao 2021 同序：先定翼 -> 以翼为 exclude 找刺 -> 翼再扣掉刺。
        wing_all = find_wings2(m)
        # 保护必须放在 vw/dw 拆分**之前**：否则翼被清零而 vw/dw 仍保留，
        # shell 会与 ventral_wing / dorsal_wing 大面积重叠（plate11_3/6 曾发生）。
        if wing_all.sum() > 0.45 * area:
            wing_all = np.zeros_like(m)
        spine = X.find_spines(m, H, W, area, wing_all)
        spine = (spine & (1 - wing_all)).astype(np.uint8)
        wing_all = (wing_all & (1 - spine)).astype(np.uint8)
    elif morph == "latentifistularia":
        # 目 Latentifistularia（Ishigaidae / Latentifistulidae / Ormistonellidae）：
        # 壳体 = 中央球 + 1–4 条臂（论文 p143 "Central sphere smooth. Arm represents
        # an unperforated tube…"）——**臂是 test 的一部分，不是"翼"**。
        # 因此臂必须留在 shell 里（否则这些像素不归属任何核心类，违反
        # 论证文档 §7.1 规则 3）；臂只用来把棘判据排除掉。
        arms = find_wings2(m)
        if arms.sum() > 0.45 * area:
            arms = np.zeros_like(m)
        spine = X.find_spines(m, H, W, area, arms)
        spine = (spine & (1 - arms)).astype(np.uint8)
        wing_all = np.zeros_like(m)
    else:
        # 球形/网格/多臂壳：棘是实心粗杆，用径向峰值扇区法
        spine, n_spine = spines_peak(m)
        if spine.sum() > 0.60 * area:
            spine = np.zeros_like(m)
    dor, cL, cR, known = "R", 0.0, 0.0, False
    vw = np.zeros_like(m); dw = np.zeros_like(m)
    apical = np.zeros_like(m); aperture = np.zeros_like(m)
    tb, con = [], []
    caveal_rib = np.zeros_like(m)
    pseudothorax = np.zeros_like(m); posterior_waist = np.zeros_like(m)
    pseudoabdomen = np.zeros_like(m); basal_skirt = np.zeros_like(m)
    LM = None; metrics = dict(A1=0.0, A2=0.0, A3=0.0, slimness=0.0,
                              shell_height_px=0.0, shell_width_px=0.0,
                              apical_angle=0.0, shell_curvature=0.0)

    if morph == "albaillellaria":
        dor, cL, cR, known = X.dorsal_side(m, wing_all)
        if wing_all.sum() > 0:
            ys, xs = np.nonzero(wing_all)
            xl, xr = X.edges(m)
            mid = np.nanmean(np.stack([xl, xr])) if not np.all(np.isnan(xl)) else W / 2
            left = xs < mid
            if dor == "L":
                dw[ys[left], xs[left]] = 1; vw[ys[~left], xs[~left]] = 1
            else:
                vw[ys[left], xs[left]] = 1; dw[ys[~left], xs[~left]] = 1
            # v1.3：**保留翼的全部碎片**（旧实现 largest_comp 只留最大块，
            # 被棘切断的次级碎片整块丢失 —— 翼边界本就允许被棘切断）。
            vw = keep_wing_fragments(vw)
            dw = keep_wing_fragments(dw)
        ws = X.width_profile((m & (1 - wing_all) & (1 - spine)).astype(np.uint8))
        V = X.valleys(ws, H, 0.07)
        cand = [(v, p) for v, p in V if 0.12 <= v / H <= 0.65]
        V_main = max(cand, key=lambda t: t[1])[0] if cand else int(0.30 * H)
        pk, pp = find_peaks(ws / max(ws.max(), 1e-6), prominence=0.07,
                            distance=max(8, int(H * 0.03)))
        peaks = [(int(p), float(pp["prominences"][i])) for i, p in enumerate(pk)]
        cand_p = [(p, pr) for p, pr in peaks if p < V_main - 0.02 * H and pr >= 0.12]
        P_th = max(cand_p, key=lambda t: t[0])[0] if cand_p else None
        apical = np.zeros_like(m); apical[0:V_main, :] = 1
        apical = (apical & m & (1 - wing_all) & (1 - spine)).astype(np.uint8)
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
        aperture = X.largest_comp(aperture)
        tb = X.valleys(ws, H, 0.030)
        con = X.valleys(ws, H, 0.100)
        # v1.4（2026-12-23 复核）：同一行可能同时满足两个阈值 -> 同一条壳面横线
        # 被标成"横带"和"缢缩"两份。实测 271/271 条 constriction **全部**与
        # transverse_band 同行（100% 重复计数）。缢缩是更显著的缩颈，优先占位，
        # 横带只保留未被缢缩占用的行。
        con_y = {y for y, _ in con}
        tb = [(y, p) for y, p in tb if y not in con_y]
        PW = int(0.88 * H)
        cand_w = [(v, p) for v, p in V if max(0.55 * H, V_main + 0.05 * H) <= v <= 0.95 * H]
        if cand_w:
            PW = max(max(cand_w, key=lambda t: t[0])[0], int(0.80 * H))
            waist = (max(PW - int(0.03 * H), V_main), PW)
            abd = (V_main, waist[0])
        else:
            waist = None; abd = (V_main, PW)
        def band(y0_, y1_):
            y0_ = max(0, int(y0_)); y1_ = min(H, int(y1_))
            if y1_ <= y0_: return np.zeros_like(m)
            b = np.zeros_like(m); b[y0_:y1_, :] = 1
            return (m & b & (1 - wing_all) & (1 - spine)).astype(np.uint8)
        pseudothorax = band(P_th, V_main) if P_th else np.zeros_like(m)
        posterior_waist = band(*waist) if waist else np.zeros_like(m)
        pseudoabdomen = band(*abd)
        basal_skirt = band(PW, H)
        stv = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(9, int(0.05 * H)) | 1))
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, stv).astype(np.float32)
        shell_tmp = (m & (1 - wing_all) & (1 - spine) & (1 - apical)).astype(np.uint8)
        th = th * shell_tmp
        if th.max() > 0:
            t2 = max(12.0, 0.85 * float(np.percentile(th[shell_tmp > 0], 99.9)))
            cand = ((th > t2) & (shell_tmp > 0)).astype(np.uint8)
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
                Lg, Wd = max(w1, h1), max(min(w1, h1), 1.0)
                if Lg / Wd < 3.0: continue
                caveal_rib = np.maximum(caveal_rib, comp)
        LM = X.landmarks(m, dor)
        A1 = X.ang(LM["P2"], LM["P1"], LM["P3"])
        A2 = X.ang(LM["P1"], LM["P2"], LM["P4"])
        A3 = X.ang(LM["P1"], LM["P3"], LM["P5"])
        slim = A2 + A3 - A1
        sh = math.dist(LM["P1"], LM["P6"])
        sh_c = math.dist(LM["P1"], LM["P6_clamped"])
        sw = math.dist(LM["P4"], LM["P5"])
        ay = np.nonzero(apical.any(axis=1))[0]
        curv = 0.0
        if len(ay) > 10:
            cx = np.array([X.main_run(apical[y])[0] + X.main_run(apical[y])[1] - 1 for y in ay], float) / 2.0
            co = np.polyfit(ay.astype(float), cx, 2)
            curv = float(2 * co[0])
        metrics = dict(A1=A1, A2=A2, A3=A3, slimness=slim, shell_height_px=sh,
                       shell_height_px_clamped=sh_c,
                       shell_width_px=sw, apical_angle=A1, shell_curvature=curv)
    else:
        R["not_applicable"] = dict(
            apical_portion="morphotype != albaillellaria：顶端部/顶锥是 Albaillellaria 的分区术语",
            ventral_wing="morphotype != albaillellaria：腹翼是 Albaillellaria 的壳面构造",
            dorsal_wing="morphotype != albaillellaria：背翼/背褶是 Albaillellaria 的壳面构造",
            aperture="morphotype != albaillellaria：主开口（基口/筛板）定义针对 Albaillellaria",
            transverse_band="morphotype != albaillellaria：横带是 Albaillellaria 壳面构造",
            constriction="morphotype != albaillellaria：缢缩/节是 Albaillellaria 壳面构造",
            caveal_rib="morphotype != albaillellaria：壳肋是 Albaillellaria 壳面构造",
            pseudothorax="morphotype != albaillellaria：Xiao / Ito 的锥形分区术语",
            posterior_waist="morphotype != albaillellaria：Xiao / Ito 的锥形分区术语",
            pseudoabdomen="morphotype != albaillellaria：Xiao / Ito 的锥形分区术语",
            basal_skirt="morphotype != albaillellaria：Xiao / Ito 的锥形分区术语",
            landmarks="morphotype != albaillellaria：P1-P6 是 Ito et al. (2018) 为 Albaillella 定义的测量点",
        )

    # 棘的定位主轴（只有锥形 Albaillellaria 有明确的顶-基轴；
    # 球形/盘状类群没有顶基之分，position 一律 unknown）
    spine_axis = None
    if LM is not None:
        P1, P4, P5 = LM["P1"], LM["P4"], LM["P5"]
        spine_axis = dict(apex=(float(P1[0]), float(P1[1])),
                          base=(float((P4[0] + P5[0]) / 2.0),
                                float((P4[1] + P5[1]) / 2.0)),
                          dorsal=dor, known=bool(known))
    # 保护：棘/翼判据失控时会把整块壳体判成棘。plate04 #7 的掩膜是环形
    # （5101 px），旧实现在其中判出 5018 px 的"棘"，shell 只剩 83 px。
    # 棘或翼占比 > 60% 时直接放弃该层（宁可漏检，不可把壳体判成棘）。
    if spine.sum() > 0.60 * area:
        spine = np.zeros_like(m)
    if wing_all.sum() > 0.60 * area:
        wing_all = np.zeros_like(m)
    shell = (m & (1 - wing_all) & (1 - spine) & (1 - apical)).astype(np.uint8)
    # 壳壁（标本掩膜去掉翼与棘）—— 宽度剖面与折线类（横带/缢缩）的**线长**
    # 都必须基于它：旧实现导出时用 main_run(m[y])（m 含翼），线会横穿背翼
    # （plate09_2 目视确认：constriction 曾整条画在 dorsal_wing 上）。
    wall = (m & (1 - wing_all) & (1 - spine)).astype(np.uint8)
    # 面板裁剪内、标本之外的前景（邻标本 / 烧录数字 / 比例尺条）→ ignore_region。
    # 论证文档 §7.1 规则 3 要求"所有像素必须归属且仅归属一个核心类"，
    # 而旧实现把这些像素整个丢在外面（606/606 面板共 241 万 px 未标注）。
    pores, ignore, aperture, sub_res = classify_holes(
        m, shell, H, W, area, aperture_seed=aperture,
        wing=wing_all, spine=spine, apical=apical,
        perforation=perf, basal_opening=(morph == "albaillellaria"))
    # extra 必须在**最终** aperture 之后算，才能扣掉主开口
    extra, extra_status = panel_extra_material(g, m, aperture)
    ignore = np.maximum(ignore, extra)
    # v1.3：像素归属对账（手册 §5：核心类掩膜导出后必须满足
    #   shell + apical + wings + spines + aperture + ignore == 有效区，容差 ≤0.5%）
    _core = dict(shell=shell, apical_portion=apical, ventral_wing=vw,
                 dorsal_wing=dw, spine=spine, aperture=aperture,
                 ignore_region=ignore)
    n_orphan = reconcile_orphans(_core, m, min_px=MIN_PX)
    shell = _core["shell"]; apical = _core["apical_portion"]
    vw = _core["ventral_wing"]; dw = _core["dorsal_wing"]
    spine = _core["spine"]; aperture = _core["aperture"]
    ignore = _core["ignore_region"]
    # 暗斑（固体壳面上的凹坑）
    _, hollows = X.find_hollows(g, shell, H, W, area)
    er = ndi.binary_erosion(shell, np.ones((3, 3)))
    boundary = (shell & (1 - er)).astype(np.uint8)

    R.update(
        dor=dor, cL=cL, cR=cR, known=known,
        masks=dict(shell=shell, apical_portion=apical, ventral_wing=vw, dorsal_wing=dw,
                   spine=spine, aperture=aperture, ignore_region=ignore,
                   shell_boundary=boundary, caveal_rib=caveal_rib,
                   pseudothorax=pseudothorax, posterior_waist=posterior_waist,
                   pseudoabdomen=pseudoabdomen, basal_skirt=basal_skirt),
        bands=dict(transverse_band=tb, constriction=con),
        spots=dict(pore=pores, surface_hollow=hollows),
        lm=LM, metrics=metrics, px_um=px_um,
        sub_res_holes=sub_res, extra_status=extra_status,
        wing_all=wing_all, n_orphan=n_orphan, spine_axis=spine_axis,
        wall=wall,
    )
    # pore 状态（含 schema 要求的显式负标签）
    if perf == "imperforate":
        R["pore_status"] = "imperforate_by_taxon"
    elif len(pores) > 0:
        R["pore_status"] = "annotated"
    elif sub_res > 0:
        R["pore_status"] = "unresolved_at_resolution"
    else:
        R["pore_status"] = "absent"
    return R


# ------------------------------------------------------------------ 渲染
COL = dict(X.COL)
COL.update(pore=(0, 200, 0), surface_hollow=(255, 105, 180))
ZH = dict(X.ZH)
ZH.update(pore="小孔", surface_hollow="壳面凹坑")


def render(plate, panel, g, m, res, scale=2):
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
            r = X.main_run(res["wall"][y])
            if not r: continue
            dr.line([(r[0] * scale, y * scale), ((r[1] - 1) * scale, y * scale)], fill=col, width=2)
    for rec in res["spots"]["pore"]:
        x, y, d = rec["cx"] * scale, rec["cy"] * scale, rec["diam_px"] * scale
        dr.ellipse([x - d / 2, y - d / 2, x + d / 2, y + d / 2], outline=(0, 255, 0), width=2)
    for rec in res["spots"]["surface_hollow"]:
        x, y, d = rec["cx"] * scale, rec["cy"] * scale, rec["diam_px"] * scale
        dr.ellipse([x - d / 2, y - d / 2, x + d / 2, y + d / 2], outline=(255, 105, 180), width=2)
    if res["lm"]:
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
    dc.text((x0, y), f"{plate}_{panel}", font=f1, fill=(0, 0, 0)); y += 28
    dc.text((x0, y), f"morph={res['morph']} perf={res.get('perf','?')}", font=f2, fill=(0, 0, 0)); y += 18
    if res["morph"] == "albaillellaria":
        dc.text((x0, y), f"D-side={res['dor']} known={res['known']}", font=f2, fill=(0, 0, 0)); y += 18
        dc.text((x0, y), f"cL={res['cL']:.1f} cR={res['cR']:.1f}", font=f2, fill=(0, 0, 0)); y += 22
    for k in ["shell", "apical_portion", "pseudothorax", "posterior_waist", "pseudoabdomen",
              "basal_skirt", "ventral_wing", "dorsal_wing", "spine", "aperture",
              "ignore_region", "shell_boundary", "caveal_rib"]:
        if res["masks"][k].sum() > 0:
            dc.rectangle([x0, y, x0 + 16, y + 12], fill=COL[k])
            dc.text((x0 + 22, y - 2), f"{ZH[k]} {k}", font=f2, fill=(0, 0, 0)); y += 17
    y += 6
    dc.text((x0, y), f"transverse_band x{len(res['bands']['transverse_band'])}", font=f2, fill=(255, 140, 0)); y += 17
    dc.text((x0, y), f"constriction x{len(res['bands']['constriction'])}", font=f2, fill=(255, 0, 0)); y += 17
    dc.text((x0, y), f"pore x{len(res['spots']['pore'])}", font=f2, fill=(0, 160, 0)); y += 17
    dc.text((x0, y), f"surface_hollow x{len(res['spots']['surface_hollow'])}", font=f2, fill=(255, 105, 180)); y += 22
    if res["morph"] == "albaillellaria" and res["lm"]:
        mt = res["metrics"]
        for k in ["A1", "A2", "A3", "slimness", "shell_height_px", "shell_width_px", "apical_angle", "shell_curvature"]:
            dc.text((x0, y), f"{k} = {mt[k]:.2f}", font=f2, fill=(0, 0, 0)); y += 16
    return canvas


# ------------------------------------------------------------------ COCO 写出
CATS = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture",
        "ignore_region", "shell_boundary", "transverse_band", "constriction", "pore",
        "surface_hollow", "caveal_rib", "pseudothorax", "posterior_waist",
        "pseudoabdomen", "basal_skirt"]


def new_coco(source, extra_info):
    coco = dict(info=dict(project="RadioSegNet-reference", source=source,
                          method="full label-set v1 annotation (core+aux+derived+landmarks+attributes)",
                          status="PROVISIONAL - algorithm-assisted, needs expert review",
                          **extra_info),
                categories=[dict(id=i, name=n) for i, n in enumerate(CATS, 1)],
                images=[], annotations=[])
    return coco


def emit(coco, cat, imid, rn, rm, h, w, ann, split=True):
    """导出掩膜实例。

    split=True（默认）：一个实例 = 一个连通域。整块掩膜若含内洞就整块走 RLE，
    会把同类的多个实例（例如 4 根棘）合并成 1 条标注，实例数就数错了。
    split=False：整块作为 1 条标注（用于 schema 基数 "1 per specimen" 的
    shell / apical_portion —— 它们被翼/棘切断成几块，但仍是同一个标本的同一件）。

    v1.2（2026-12-23 审计）：**多边形导出必须无损**。多边形的 fillPoly 栅格化
    与原掩膜有 1–2 px 的出入（审计发现 76 px 的 shell_boundary 溢出 shell、
    1003 条 pore/surface_hollow 的 area 与几何对不上）。现在只有当多边形
    栅格化结果与原连通域**逐像素相同**时才用多边形，否则回退到未压缩 RLE。
    """
    minpx = MIN_PX.get(rn, 60)
    if rm.sum() < minpx:
        # 如实登记被阈值丢弃的像素（v6）：旧实现静默 return，
        # 导致 full_stats.region_px 与实际导出的标注面积对不上
        # （xy2022 有 9 个面板的 ignore_region 整类被丢掉，共约 3563 px）。
        EMIT_DROPPED[(imid, rn)] = EMIT_DROPPED.get((imid, rn), 0) + int(rm.sum())
        return ann
    if not split:
        # schema 基数 "1 per specimen"：无论连通块数、是否有内洞，**只导出 1 条**标注。
        # （v1.2 修正：旧实现对每条外轮廓各导一条，被翼/棘切断成多块的 shell
        #   会被拆成多条标注，违反 "1 per specimen"。多块或有内洞时整块走 RLE。）
        l0, n0 = ndi.label(rm)
        if n0 == 1 and not X.has_holes(rm):
            c = cv2.findContours(rm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0][0]
            filled = np.zeros_like(rm)
            cv2.fillPoly(filled, [c], 1)
            if int((filled != rm).sum()) == 0:
                coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                                segmentation=[sum([[int(q[0][0]), int(q[0][1])] for q in c], [])],
                                                area=float(rm.sum()), bbox=list(cv2.boundingRect(rm)),
                                                iscrowd=0, source="auto-full"))
                return ann + 1
        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                        segmentation=X.rle_encode(rm),
                                        area=float(rm.sum()),
                                        bbox=list(cv2.boundingRect(rm)), iscrowd=0,
                                        source="auto-full"))
        return ann + 1
    l, n = ndi.label(rm)
    for j in range(1, n + 1):
        comp = (l == j).astype(np.uint8)
        if comp.sum() < minpx:
            EMIT_DROPPED[(imid, rn)] = EMIT_DROPPED.get((imid, rn), 0) + int(comp.sum())
            continue
        if X.has_holes(comp):
            coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                            segmentation=X.rle_encode(comp),
                                            area=float(comp.sum()),
                                            bbox=list(cv2.boundingRect(comp)), iscrowd=0,
                                            source="auto-full"))
            ann += 1
            continue
        for c in cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            # v1.3：噪声阈值用**像素面积**（minpx），不再用 contourArea ——
            # 1 px 宽的细棘 contourArea≈0.5，会被旧阈值当噪声丢掉。
            # v1.4（2026-12-23 复核）：**退化轮廓**（顶点 < 3 或全部共线）不是合法
            # COCO 多边形（pycocotools 的 frPoly 要求 >=3 点且非共线）。这类轮廓
            # 来自面板边缘的 1 px 裁剪伪影（plate17_10 顶行 / plate21_20 顶行 /
            # plate25_17 最左列），旧实现写成 2 顶点共线多边形 -> 改走 RLE。
            cpts = c.reshape(-1, 2)
            # 退化：顶点数 < 3，或所有点同 y（水平线），或所有点同 x（竖直线）
            degenerate = ((len(cpts) < 3)
                         or (len(set(cpts[:, 1].tolist())) < 2)
                         or (len(set(cpts[:, 0].tolist())) < 2))
            filled = np.zeros_like(comp)
            cv2.fillPoly(filled, [c], 1)
            if (not degenerate) and int((filled != comp).sum()) == 0:
                coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                                segmentation=[sum([[int(q[0][0]), int(q[0][1])] for q in c], [])],
                                                area=float(comp.sum()), bbox=list(cv2.boundingRect(comp)),
                                                iscrowd=0, source="auto-full"))
            else:
                coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                                segmentation=X.rle_encode(comp),
                                                area=float(comp.sum()),
                                                bbox=list(cv2.boundingRect(comp)), iscrowd=0,
                                                source="auto-full"))
            ann += 1
    return ann


# 折线类里因线长 < 2 px 被跳过的段数（用于报告如实登记）
POLYLINE_SKIPPED = {}
# 被 MIN_PX 阈值丢弃的像素数，键 (image_id, 类名)（v6：让统计与导出面积一致）
EMIT_DROPPED = {}


def emit_polyline(coco, cat, imid, rn, segs, h, w, ann, band_h=None):
    """导出折线类实例（transverse_band / constriction）。

    手册 §5.1 / §5.4 规定这两类是**折线**（沿脊线画、不闭合）。COCO 的 polygon
    必须是**闭合、非共线、>=3 顶点**的多边形（pycocotools 的 frPoly 要求如此），
    表达不了开放折线，因此把折线落成**沿脊线的窄带**（band_h px 高）后用矩形
    多边形导出：
      * 4 顶点、不共线 -> frPoly 可正常解码，不再是退化多边形；
      * area = 实际像素数，与 segmentation 解码结果逐像素一致；
      * bbox 反映窄带的真实尺寸（旧实现写死 h=1）。
    band_h 至少 2 px：1 px 高的矩形两行顶点相同，仍然共线，仍然非法。
    """
    if band_h is None:
        band_h = max(2, int(round(h * 0.006)))
    for y, x0, x1 in segs:
        y0 = max(0, int(y)); y1 = min(h, int(y) + band_h)
        # 线长 < 2 px 的段画出来是**竖直**的 1 px 宽条 -> 矩形的 4 个顶点全部同 x，
        # 仍然共线，仍然是非法多边形；这类段（壳壁在该行只剩 1 px）也没有标注意义。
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


def emit_spines(coco, cat, imid, rm, h, w, ann, axis=None):
    """棘逐个建实例，并填 position（手册 §4.5 必填属性）。

    v1.3：不再走 emit() 的通用路径，因为棘要带 attributes；
    噪声阈值用像素面积（MIN_PX['spine']），细棘以 RLE 导出
    （多边形栅格化对 1 px 宽的细线有损，会与 area 对不上）。
    """
    if rm.sum() == 0:
        return ann
    l, n = ndi.label(rm)
    for j in range(1, n + 1):
        comp = (l == j).astype(np.uint8)
        if int(comp.sum()) < MIN_PX["spine"]:
            continue
        seg = None
        if not X.has_holes(comp):
            cnts = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                filled = np.zeros_like(comp)
                cv2.fillPoly(filled, [c], 1)
                if int((filled != comp).sum()) == 0:
                    seg = [sum([[int(q[0][0]), int(q[0][1])] for q in c], [])]
        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat["spine"],
                                        segmentation=seg if seg is not None else X.rle_encode(comp),
                                        area=float(comp.sum()),
                                        bbox=list(cv2.boundingRect(comp)), iscrowd=0,
                                        attributes=dict(position=spine_position(comp, axis)),
                                        source="auto-full"))
        ann += 1
    return ann


def emit_spots(coco, cat, imid, rn, lst, h, w, ann):
    for rc in lst:
        x, y, d = rc["cx"], rc["cy"], rc["diam_px"]
        tha = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        poly = np.stack([x + (d / 2) * np.cos(tha), y + (d / 2) * np.sin(tha)], 1)
        pm = np.zeros((h, w), np.uint8)
        ipoly = np.round(poly).astype(np.int32)
        cv2.fillPoly(pm, [ipoly], 1)
        # 存**与栅格化完全一致**的整数多边形：否则 area 与 segmentation 解码结果
        # 对不上（审计发现 1003 条 pore/surface_hollow 的 area 与几何不一致）。
        # bbox 必须是**栅格化后掩膜**的外接框，不是圆的理论外接框（浮点、比实际大 1-2 px）。
        # 旧实现写 [x-d/2, y-d/2, d, d]，全库 332/586 条 pore/surface_hollow 的 bbox
        # 与 segmentation 解码结果不符（v6 修复，与 xiao2021 的 cv2.boundingRect 口径一致）。
        coco["annotations"].append(dict(id=ann, image_id=imid, category_id=cat[rn],
                                        segmentation=[[int(v) for v in ipoly.reshape(-1)]],
                                        area=float(pm.sum()), bbox=list(cv2.boundingRect(pm)),
                                        iscrowd=0, source="auto-full"))
        ann += 1
    return ann


# ------------------------------------------------------------------ 驱动
def touch_state(m, plate_border):
    """完整度判据（provisional）：
    1) 掩膜触到图版/图幅边缘 => 被裁切；
    2) 掩膜在自身 bbox 边上的像素数 > 2% 周长 => 有一条长直切边（破碎标本）。

    **v6 修复**：判据本身不变，改的是**调用方**——旧版 xy2022 传的是已经裁到 bbox
    的掩膜（`m[y0:y1, x0:x1]`），裁切后掩膜必然贴住四边，只要 tl>0 判据就恒真，
    211/601 个面板被误标 partial。现在传**整幅**掩膜：完整标本的四边只有切点附近
    几个像素（tl≈0），真正的直切边（xiao2017 fig2_C 的 sides=[108,0,0,0]）仍会被
    这条判据抓住。曾试过改成"单边占比 >= 50%"，会把 fig2_C 这种 108/400 px 的
    真直切边误判成 complete，已回退。
    """
    H, W = m.shape
    tl = int(m[0, :].sum() + m[-1, :].sum() + m[:, 0].sum() + m[:, -1].sum())
    return bool(plate_border or tl > 0.02 * 2 * (H + W))


def run_dataset(name, source, panels, outdir, extra_info):
    os.makedirs(outdir, exist_ok=True)
    # v6：EMIT_DROPPED 的键是 (imid, 类名)，而 imid 在每个批次内从 1 重新计数
    # （xiao2017 的 1-22 与 xy2022 的 1-22 会撞键），必须每批清空。
    EMIT_DROPPED.clear()
    coco = new_coco(source, extra_info)
    cat = {c["name"]: c["id"] for c in coco["categories"]}
    stats = {}
    ann = 1
    issues = []
    for p in panels:
        plate, panel = p["plate"], p["panel"]
        g, m = p["gray"], p["mask"]
        H, W = m.shape
        morph = morphotype(p["taxon"])
        perf = perforation(p["taxon"])
        res = process2(plate, panel, g, m, p.get("um_per_px"), morph, p["illumination"], perf)
        state = "partial" if p.get("touch") else "complete"
        rec = dict(name=f"{plate}_{panel}", plate=plate, panel=panel, morph=morph,
                   taxon=p["taxon"], specimen=p.get("specimen", ""), status=p.get("status", ""),
                   illumination=p["illumination"], image_type=p.get("image_type"), view=p["view"],
                   scale_bar_present=bool(p.get("scale_bar_present", False)),
                   pixel_size_um=p.get("um_per_px"),
                   mask_px=int(m.sum()),
                   panel_fill=round(float(m.sum()) / max(1, H * W), 4),
                   panel_quality=("low_fill" if float(m.sum()) / max(1, H * W) < 0.15 else "ok"),
                   region_px={k: int(v.sum()) for k, v in res["masks"].items()},
                   n_transverse_band=len(res["bands"]["transverse_band"]),
                   n_constriction=len(res["bands"]["constriction"]),
                   n_pore=len(res["spots"]["pore"]),
                   n_surface_hollow=len(res["spots"]["surface_hollow"]),
                   extra_status=res.get("extra_status", "n/a"),
                   perforation=perf, pore_status=res["pore_status"],
                   panel_split_status=p.get("split_status", "ok"),
                   n_orphan=res.get("n_orphan", 0),
                   shell_components=int(ndi.label(res["masks"]["shell"])[1]),
                   not_applicable=res["not_applicable"])
        # schema 门控：landmarks 只在 specimen_state == complete 且 view == lateral 时给。
        # 被图版边缘裁切的标本，其顶端/基端缺失，P1/P4/P5 不可靠 -> 不给 landmark。
        lm_ok = bool(res["lm"]) and state == "complete" and p["view"] == "lateral"
        if lm_ok:
            rec["landmarks"] = X.lm_json(res["lm"])
            rec["metrics"] = {k: round(v, 4) for k, v in res["metrics"].items()}
            rec["orientation_known"] = res["known"]
            rec["dorsal_side"] = res["dor"]
        pdir = os.path.join(outdir, "full", plate)
        os.makedirs(pdir, exist_ok=True)
        canvas = render(plate, panel, g, m, res)
        canvas.save(os.path.join(pdir, f"{plate}_{panel}_full.png"))
        imid = len(coco["images"]) + 1
        attrs = dict(view=p["view"], illumination=p["illumination"],
                     scale_bar_present=bool(p.get("scale_bar_present", False)),
                     pixel_size_um=p.get("um_per_px"),
                     taxon=genus_vocab(p["taxon"]),
                     specimen_state=state, preservation=p.get("preservation", "moderate"),
                     dimorphism_type="unknown")
        attrs.update(perforation=perf, pore_status=res["pore_status"])
        split_status = p.get("split_status", "ok")
        attrs.update(panel_split_status=split_status,
                     annotation_valid=(split_status == "ok"))
        # v1.3：把"能否判定背腹向"与"是否出了 landmark"**拆开**。
        # 旧实现对所有没出 landmark 的面板一律 orientation_known=False，把两个
        # 概念混在一起，导致"翼侧别未验证"的面板数被算错（18 vs 39）。
        # 手册 §2.3：orientation_known=false 时不得给翼分配 ventral/dorsal 侧别。
        # 判据：两侧凸度可分（|cL-cR| > max(5, 0.03W)）**且**标本完整
        #       （被裁切的标本弦拟合不可靠）。
        if res["morph"] == "albaillellaria":
            orient_ok = bool(res["known"]) and (state == "complete")
            # 手册 AT11：orientation_known=false 时 dorsal_side 置 null
            # （v6 修复：旧版即使 orient_ok=False 也写 L/R，attr 实验因此把
            # 未经 a-rod 验证的侧别当标签训练/统计）
            attrs.update(orientation_known=orient_ok,
                         dorsal_side=(res["dor"] if orient_ok else None),
                         dorsal_bulge=(bool((res["cR"] if res["dor"] == "R" else res["cL"])
                                            > max(5.0, 0.030 * W)) if orient_ok else None),
                         wing_side_verified=orient_ok)
            # 批量层例外（手册 §2.3）：保留弦偏差启发式的侧别，但必须登记 issue，
            # 并声明这类标签只能用于方法学试验、不得进入训练集或统计。
            if not orient_ok and (res["masks"]["ventral_wing"].sum() > 0 or
                                   res["masks"]["dorsal_wing"].sum() > 0):
                issues.append(dict(id="wing_side_unverified", panel=f"{plate}_{panel}",
                                   rule="标注手册 §2.3 视角判定流程 / §7.3 翼-棘-壳的交接",
                                   description="两侧凸度接近 (|cL-cR| <= max(5, 0.03W)) 或标本被裁切，"
                                               "orientation_known=false，但翼仍按弦偏差启发式分配了"
                                               "腹/背侧别；侧别未经 a-rod 验证。",
                                   usable_for_training=False))
        else:
            attrs.update(orientation_known=False, dorsal_side=None, dorsal_bulge=None,
                         wing_side_verified=None)
        img = dict(id=imid, file_name=f"{plate}/{plate}_{panel}.png", width=W, height=H,
                   plate=plate, panel=panel, taxon=p["taxon"], morphotype=morph,
                   image_type=p.get("image_type"),
                   specimen=p.get("specimen", ""), status=p.get("status", ""),
                   panel_fill=round(float(m.sum()) / max(1, H * W), 4),
                   panel_quality=("low_fill" if float(m.sum()) / max(1, H * W) < 0.15 else "ok"),
                   extra_status=res.get("extra_status", "n/a"),
                   panel_split_status=p.get("split_status", "ok"),
                   attributes=attrs, not_applicable=res["not_applicable"])
        if lm_ok:
            img["landmarks"] = X.lm_json(res["lm"])
            img["landmark_flags"] = dict(
                P6_clamped=bool(res["lm"].get("P6_clamped_flag", False)),
                P6_outside_image=bool(not (0 <= res["lm"]["P6"][0] < W and 0 <= res["lm"]["P6"][1] < H)))
            mt = res["metrics"]
            img["derived"] = dict(A1=round(mt["A1"], 3), A2=round(mt["A2"], 3), A3=round(mt["A3"], 3),
                                  slimness=round(mt["slimness"], 3),
                                  shell_height_px=round(mt["shell_height_px"], 2),
                                  shell_height_px_clamped=round(mt.get("shell_height_px_clamped", 0.0), 2),
                                  shell_width_px=round(mt["shell_width_px"], 2),
                                  apical_angle=round(mt["apical_angle"], 3),
                                  shell_curvature=round(mt["shell_curvature"], 8))
        ap_status = "not_applicable"
        if res["morph"] == "albaillellaria":
            ap_status = "not_detected"
            if res["masks"]["aperture"].sum() > 0:
                # v1.3：与导出口径一致，用**像素面积**（>=MIN_PX['aperture']）判定，
                # 不用 contourArea（细长开口的 contourArea 会偏小）。
                l_ap, n_ap = ndi.label(res["masks"]["aperture"])
                ok = any(int((l_ap == j).sum()) >= MIN_PX["aperture"]
                         for j in range(1, n_ap + 1))
                ap_status = "annotated" if ok else "filtered_small"
        img["aperture_status"] = ap_status
        img["aperture_px"] = int(res["masks"]["aperture"].sum())
        coco["images"].append(img)
        for rn, rm in res["masks"].items():
            if rn == "spine":
                continue          # 棘单独导出（要逐实例填 position 属性）
            # schema 基数：shell / apical_portion 是 "1 per specimen"，翼是 "0-1"。
            # 它们被翼/棘切断成几块时仍属同一标本的同一件 -> 导出为**一条**标注。
            nosplit = rn in ("shell", "apical_portion", "ventral_wing", "dorsal_wing")
            ann = emit(coco, cat, imid, rn, rm, H, W, ann, split=not nosplit)
        ann = emit_spines(coco, cat, imid, res["masks"]["spine"], H, W, ann,
                          res.get("spine_axis"))
        # v6：emit 之后才统计被 MIN_PX 丢弃的像素（旧版在 emit 之前取，永远为空；
        # 且只记 >0 的类，避免把空掩膜记成 0）。写进 images[] 让 dataset 里也能看到
        # full_stats.region_px 与实际导出面积的差异。
        _drop = {k[1]: v for k, v in EMIT_DROPPED.items() if k[0] == imid and v > 0}
        if _drop:
            coco["images"][-1]["emit_dropped_px"] = _drop
            rec["emit_dropped_px"] = _drop
        # 折线类（横带 / 缢缩）：COCO 的 polygon 必须闭合且非共线（>=3 顶点），
        # 而手册 §5.1/§5.4 规定这两类是**折线**。COCO 表达不了开放折线 -> 落成
        # 沿脊线的窄带（emit_polyline）。旧实现写 [[x0,y,x1,y]]（2 顶点、共线、
        # 零面积），在 pycocotools 的 frPoly 下是**非法多边形**；线长还取自含翼的
        # m，会横穿背翼。v1.4：线长改取 res["wall"]（壳壁掩膜）。
        for rn, pts in [("transverse_band", res["bands"]["transverse_band"]),
                        ("constriction", res["bands"]["constriction"])]:
            segs = []
            for y, _p in pts:
                r = X.main_run(res["wall"][y])
                if not r: continue
                segs.append((int(y), int(r[0]), int(r[1])))
            ann = emit_polyline(coco, cat, imid, rn, segs, H, W, ann)
        ann = emit_spots(coco, cat, imid, "pore", res["spots"]["pore"], H, W, ann)
        ann = emit_spots(coco, cat, imid, "surface_hollow", res["spots"]["surface_hollow"], H, W, ann)
        stats.setdefault(plate, []).append(rec)
    if issues:
        coco["info"]["issues"] = issues
        coco["info"]["issue_counts"] = dict(collections.Counter(i["id"] for i in issues))
    json.dump(coco, open(os.path.join(outdir, "coco_full.json"), "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(stats, open(os.path.join(outdir, "full_stats.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"[{name}] images={len(coco['images'])} annotations={len(coco['annotations'])}")
    print(f"[{name}] polyline_skipped={dict(POLYLINE_SKIPPED)}")
    return coco, stats


def build_xiao_panels():
    """构造 Xiao 2017 Fig.1-2 的 22 个面板（灰度 + 掩膜 + 元数据）。

    抽成独立函数，让审计脚本 audit_cov.py 能用**完全相同**的口径重建面板，
    使覆盖率核对不是"另一套切分"。"""
    inv = json.load(open(L.INV, encoding="utf-8"))
    res = L.build_all()
    panels = []
    for p in inv["xiao2017"]:
        k = (p["plate"], p["panel"])
        r = res[k]
        # 标签集 v1.1 的 illumination 枚举：SEM | transmitted_light | optical | micro_xct
        # 原始成像方式（SEM / micro-XCT / TLM）另存 image_type，避免丢失信息。
        bx, by, bw, bh = p["bbox"]
        if p["plate"] == "fig1":
            FH, FW = 3213, 2879
            pb = (bx <= 1 or by <= 1 or bx + bw >= FW - 1 or by + bh >= FH - 1)
        else:
            pb = False
        touch = touch_state(r["mask"], pb)
        panels.append(dict(plate=p["plate"], panel=p["panel"], gray=r["sub"], mask=r["mask"],
                           touch=touch,
                           info=r["info"], taxon=p["taxon"], specimen=p["specimen"],
                           status=p["status"],
                           illumination=ILL_MAP.get(p["illumination"], p["illumination"]),
                           image_type=p["illumination"],
                           view=("lateral" if p["illumination"] == "SEM" else "unknown"),
                           scale_bar_present=p.get("scale_bar_present", False),
                           um_per_px=p.get("um_per_px"), preservation="good"))
    return panels


# v1.3（2026-12-23 逐面板目视核验）：这 5 个面板的连通域在像素上与相邻的
# 支撑/邻接结构连在一起，横跨了多个照片格，导致掩膜抓到的是**非目标结构**
# （真实标本根本没被选中）。图版的照片格之间没有像素级白色分隔（白线有断口），
# 自动重切不可靠（bbox 面积比规则会误伤真实的大标本，如 plate19_14 / plate30_22），
# 因此这里用**人工确认清单**显式标记，这 5 个面板的标注不得进入训练集。
VERIFIED_WRONG_MASK = {("plate10", "6"), ("plate11", "3"), ("plate11", "6"),
                       ("plate29", "1"), ("plate29", "10")}


def build_xy2022_panels():
    """构造肖异凡 2022 博士论文图版 1-32 的 606 个面板（灰度 + 掩膜 + 分类学元数据）。"""
    P = json.load(open(os.path.join(PROJ, "data", "interim", "xy_panels2.json")))
    T = json.load(open(os.path.join(PROJ, "data", "interim", "xy_taxon.json")))
    panels = []
    for pl in range(1, 33):
        lab = np.array(Image.open(os.path.join(PROJ, "data", "panels", f"lab_{pl:02d}.png")))
        g = np.array(Image.open(os.path.join(PROJ, "data", "plates", f"plate{pl:02d}.png")).convert("L"))
        for p in P[str(pl)]["panels"]:
            m = (lab == p["comp"]).astype(np.uint8)
            ys, xs = np.nonzero(m)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            e = T[str(pl)].get(str(p["num"]), {})
            pb = (y0 <= 1 or x0 <= 1 or y1 >= g.shape[0] - 1 or x1 >= g.shape[1] - 1)
            # 传**整幅**掩膜：裁到 bbox 后再判会恒真（v6 修复，见 touch_state）
            touch = touch_state(m, pb)
            panels.append(dict(plate=f"plate{pl:02d}", panel=str(p["num"]),
                               gray=g[y0:y1, x0:x1], mask=m[y0:y1, x0:x1], touch=touch,
                               info=dict(area=int(m.sum())), taxon=e.get("taxon", ""),
                               specimen=e.get("specimen", ""), status=e.get("status", ""),
                               illumination="SEM", image_type="SEM", view="lateral",
                               scale_bar_present=True, um_per_px=p["um_per_px"],
                               preservation="moderate",
                               split_status=("verified_wrong_mask"
                                             if (f"plate{pl:02d}", str(p["num"])) in VERIFIED_WRONG_MASK
                                             else "ok")))
    return panels


def main():
    run_dataset("xiao2017", "Xiao et al. 2017a micro-XCT, Fig. 1-2", build_xiao_panels(),
                os.path.join(PROJ, "data", "production", "xiao2017"),
                dict(not_applicable=dict(
                    internal_skeleton=dict(
                        classes=["h_frame", "internal_rod", "stapia_outer", "stapia_inner",
                                 "columella", "trabecula", "patagium"],
                        gate="illumination == transmitted_light",
                        reason="Fig. 1-2 是 SEM / micro-XCT 切面 / TLM；除 Fig. 2F (TLM) 外内部骨骼不可见。"
                               "micro-XCT 切面显示的是同心壳圈与放射梁，不是 H-frame 术语集。"),
                    excluded_classes=dict(
                        classes=["pore_opening", "spine_projection",
                                 "ogane_suzuki_discoid_terms", "taxon_as_instance_class"],
                        reason="excluded by label-set v1 design"),
                    scale_bar=dict(
                        classes=["pixel_size_um"],
                        reason="图注写 Scale bars 100 um (Fig.1) / 50 um (Fig.2)，但位图里没有任何比例尺条"
                               "（原始嵌入图 xref 25/35 全图搜索矩形连通域 0 命中），因此不做 um 标定。")),
                    caveat="Dalongicaepa bipolaris 是球形壳 + 两根极刺，Tetraspongodiscus 是球形壳 + 四根交叉刺；"
                           "两者都不是锥形 Albaillellaria，Albaillellaria 专属类登记 not_applicable。"))
    run_dataset("xy2022", "Xiao Yifan (2022) PhD dissertation, China University of Geosciences (Wuhan), 《二叠纪放射虫生物地层划分及古生态的统计学研究》, Plates 1-32",
                build_xy2022_panels(), os.path.join(PROJ, "data", "production", "xy2022"),
                dict(not_applicable=dict(
                    internal_skeleton=dict(
                        classes=["h_frame", "internal_rod", "stapia_outer", "stapia_inner",
                                 "columella", "trabecula", "patagium"],
                        gate="illumination == transmitted_light",
                        reason="32 个图版全部是 SEM 表面观察，内部骨骼不可见。"),
                    excluded_classes=dict(
                        classes=["pore_opening", "spine_projection",
                                 "ogane_suzuki_discoid_terms", "taxon_as_instance_class"],
                        reason="excluded by label-set v1 design")),
                    caveat="图版分辨率低（整版 738x1045 px，约 128 dpi，单个标本 150-200 px，"
                           "壳面孔洞仅 2-4 px），pore / surface_hollow 的可分辨性受限；"
                           "morphotype v1.2 按**目**分组（论文系统分类章）：Albaillellaria（不穿孔）"
                           "/ Latentifistularia / Entactinaria / Spumellaria / unclassified；"
                           "Albaillellaria 专属类（顶端部、翼、Ito 分区、P1-P6）只对目 Albaillellaria 适用。",
                           wing_side_caveat="手册 §2.3 批量层例外：两侧凸度接近的锥形面板"
                                            "（orientation_known=false）仍保留了弦偏差启发式的翼侧别，"
                                            "侧别未经 a-rod 验证，只能用于方法学试验，"
                                            "不得进入训练集或统计；逐面板清单见 info.issues。"))


if __name__ == "__main__":
    main()

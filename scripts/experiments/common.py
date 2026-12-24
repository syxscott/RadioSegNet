# -*- coding: utf-8 -*-
"""实验公共模块：编解码 / 指标 / 数据集 / letterbox。

**为什么要抽出来**：v2 之前 `decode_rle`/`decode_poly` 在 ann_norm.py 与 rsdata.py 各一份，
`boundary_f1` 在 run.py / run_mt.py / adapt.py 各一份，逐图 IoU 口径三处重复，
`SegDS` 在 run.py 与 adapt.py 重名定义。只要改了一处的容差或 ignore 逻辑而漏改另外两处，
三组实验的横向对比就会静默失效。现在统一从这里导入。

**行列序**：COCO 未压缩 RLE 是**列优先（Fortran order）**，`reshape((h,w), order="F")`。
写错成 C order 会让掩膜整体转置，形状不变、不报错，但 IoU 直接崩。
"""
import os
import json
import tempfile
import numpy as np

def _find_root():
    """定位仓库根目录（不依赖当前工作目录）。

    兼容两种布局：
      本地   <repo>/scripts/experiments/common.py  -> <repo>
      远端   /root/radioseg/exp/common.py          -> /root/radioseg
    判据是「该目录下存在 dataset/」，找不到就回退到上两级。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    cands = [os.path.dirname(os.path.dirname(here)),   # scripts/experiments -> repo
             os.path.dirname(here),                     # exp -> radioseg
             here]
    for c in cands:
        if os.path.isdir(os.path.join(c, "dataset")):
            return c
    return os.path.dirname(os.path.dirname(here))


REPO_ROOT = _find_root()


def atomic_write_text(path, text):
    """文本原子落盘，供 report.md 等非 JSON 交付物使用。"""
    path = os.path.abspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".text_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_json(path, obj):
    """JSON 原子落盘：先写同目录临时文件，再 os.replace。

    训练/适配/汇总都直接写结果文件；中断会留下截断 JSON，下一轮又按
    "文件存在" 跳过，造成静默缺组。原子写保证读者只看到完整旧文件或完整新文件。
    """
    path = os.path.abspath(path)
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".json_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ------------------------------------------------------------------ 编解码
def decode_rle(seg, h, w):
    """COCO 未压缩 RLE -> uint8 mask。**列优先**。

    严格校验：size 必须与 (h, w) 一致、counts 非负、总和必须等于 h*w。
    以前只做 flat[pos:pos+c] = 1，坏 RLE 会静默截断成"部分掩膜"而不报错。
    """
    size = seg.get("size")
    if size is not None and tuple(size) != (h, w):
        raise ValueError("RLE size %r != image (%d, %d)" % (size, h, w))
    counts = [int(c) for c in seg["counts"]]
    if any(c < 0 for c in counts):
        raise ValueError("RLE counts contain negative value")
    if sum(counts) != h * w:
        raise ValueError("RLE counts sum %d != h*w %d" % (sum(counts), h * w))
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in counts:
        if val:
            flat[pos:pos + c] = 1
        pos += c
        val ^= 1
    return flat.reshape((h, w), order="F")


def decode_poly(seg, h, w):
    """多边形列表 -> uint8 mask。"""
    import cv2
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) >= 3:
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m


def encode_rle(mask):
    """二值掩膜 -> COCO 未压缩 RLE（列优先）。"""
    flat = np.asarray(mask, dtype=np.uint8).flatten(order="F")
    counts, prev, run = [], 0, 0
    for v in flat:
        if v == prev:
            run += 1
        else:
            counts.append(run); run = 1; prev = int(v)
    counts.append(run)
    return {"counts": counts, "size": [int(mask.shape[0]), int(mask.shape[1])]}


def ann_to_mask(seg, h, w):
    return decode_rle(seg, h, w) if isinstance(seg, dict) else decode_poly(seg, h, w)


# ------------------------------------------------------------------ letterbox
def letterbox(arr, size, fill=0, is_label=False):
    """等比缩放到能放进 size×size，再居中补零（**不拉伸**）。"""
    from PIL import Image
    h, w = arr.shape
    s = min(size / float(h), size / float(w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    interp = Image.NEAREST if is_label else Image.BILINEAR
    r = np.asarray(Image.fromarray(arr).resize((nw, nh), interp))
    out = np.full((size, size), fill, dtype=arr.dtype)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = r
    return out


def letterbox_mask(arr, size):
    """返回与 letterbox 同形状的**有效区掩膜**（补零区为 0）。

    训练 loss 与评估指标都必须用它 masking，否则大面积黑边会：
      * 拉高背景/ stuff 类的 IoU；
      * 在边界任务里制造伪边缘（黑边与图像的交界）。
    """
    h, w = arr.shape
    s = min(size / float(h), size / float(w))
    nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
    m = np.zeros((size, size), dtype=bool)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    m[y0:y0 + nh, x0:x0 + nw] = True
    return m


# ------------------------------------------------------------------ 指标
def boundary_f1(pred_bin, gt_bin, tol=1, valid=None):
    """容差边界 F1：预测与 GT 各膨胀 tol 像素后匹配。

    tol=1 是严格口径（GT 是 1 px 壳壁带）；tol=2 宽松，容易高估。
    valid 为 False 的像素（letterbox 补零区）不参与，否则黑边会造出伪边缘。
    """
    import cv2
    # 显式转 uint8：调用方可能传 bool，np.where(..., 0) 会升成 int64，cv2.dilate 会报错
    pred_bin = np.asarray(pred_bin).astype(np.uint8)
    gt_bin = np.asarray(gt_bin).astype(np.uint8)
    if valid is not None:
        pred_bin = np.where(valid, pred_bin, 0).astype(np.uint8)
        gt_bin = np.where(valid, gt_bin, 0).astype(np.uint8)
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    gd = cv2.dilate(gt_bin, k); pd = cv2.dilate(pred_bin, k)
    tp = np.logical_and(pred_bin > 0, gd > 0).sum()
    fp = np.logical_and(pred_bin > 0, gd == 0).sum()
    fn = np.logical_and(gt_bin > 0, pd == 0).sum()
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return 2 * prec * rec / max(1e-9, prec + rec), prec, rec


# ------------------------------------------------------------------ 类别口径
# core 6 类经审计是**像素级互斥**的，可以安全地放在一个 softmax 头里。
# zone / line / region 类空间上与 core 重叠，不能进同一个单通道头。
CORE_CLASSES = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture"]


def seg_label_map(multi_i, names, include_stuff):
    """core 6 类 + 可选 ignore_region -> 单通道（1..k，**局部类号**）。"""
    classes = CORE_CLASSES + (["ignore_region"] if include_stuff else [])
    out = np.zeros(multi_i.shape[1:], dtype=np.uint8)
    # ignore_region 最低优先（先写），core 类后写覆盖它
    order = (["ignore_region"] if include_stuff else []) + CORE_CLASSES
    for cname in order:
        out[multi_i[names.index(cname)]] = classes.index(cname) + 1
    return out, classes


def safe_batch_size(n, requested):
    """选一个不会产生 BatchNorm 单样本尾批的 batch size。

    只在余数为 1 时缩批；不能要求 n 必须整除 bs（例如 n=592、bs=12 时
    余 4 完全安全，旧 v6 实现却一路降到 8，悄悄改变源域训练步数）。
    n < 2 时无法训练 BatchNorm，直接报错。
    """
    if n < 2:
        raise ValueError("BatchNorm 训练至少需要 2 个样本，当前 %d" % n)
    bs = min(int(requested), n)
    while bs > 2 and n % bs == 1:
        bs -= 1
    if bs < 2 or n % bs == 1:
        bs = n
    return bs


def class_weights(hist, n_cls, mode="sqrt"):
    """类别权重（run.py / run_mt.py / adapt.py **共用一套公式**，避免三处漂移）。

    hist : 长度 n_cls 的像素计数（必须来自**最终有效区**：masks 去掉补零区，
           有 --ignore-stuff 时再扣掉 ignore_region）
    mode : none   -> 全 1（真正的不加权，背景也是 1）
           median -> median-frequency balancing（med/freq，仅 freq>0）
           sqrt   -> 1/sqrt(freq)，按 freq>0 的均值归一后再裁剪
    返回值归一化到总和 = n_cls（与均匀权重的总体尺度一致）。
    """
    hist = np.asarray(hist, dtype=np.float64)
    if mode == "none":
        w = np.ones(n_cls, dtype=np.float64)
    else:
        freq = hist / max(1.0, hist.sum())
        if mode == "median":
            pos = freq > 0
            med = float(np.median(freq[pos])) if pos.any() else 0.0
            w = np.where(pos, med / np.maximum(freq, 1e-9), 0.0)
        elif mode == "sqrt":
            w = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-9)), 0.0)
            w = w / max(1e-9, w[freq > 0].mean())
        else:
            raise ValueError(mode)
        # 与 v2-v5 保持一致：clip 会把 freq==0 的类从 0 抬到 0.05
        w = np.clip(w, 0.05, 10.0)
    return w / max(1e-9, w.sum()) * n_cls


# ------------------------------------------------------------------ 指标（全局累计）
class IoUAccumulator:
    """**全数据集像素级累计** IoU / Dice（语义分割的标准口径）。

    为什么不用逐图均值：逐图平均会让「只在 10% 的图里出现的类」被另外 90% 的
    空图稀释 —— 空图上 GT 为空但模型误报 1 px 时，逐图 IoU 记 0 并参与平均，
    把稀疏类的 IoU 压低数倍；而逐图逐类 IoU 在空图上直接返回 nan，又完全不惩罚
    假阳性。两套口径互相矛盾，横向对比就失效了。

    正确做法：整个 split 累加 total_inter / total_union / total_pred / total_gt，
    最后统一算 IoU = inter/union、Dice = 2*inter/(pred+gt)。
    """

    def __init__(self, n_cls):
        self.n_cls = n_cls
        self.inter = np.zeros(n_cls, dtype=np.float64)
        self.union = np.zeros(n_cls, dtype=np.float64)
        self.pred = np.zeros(n_cls, dtype=np.float64)
        self.gt = np.zeros(n_cls, dtype=np.float64)

    def add(self, p, g, valid=None):
        p = np.asarray(p).ravel(); g = np.asarray(g).ravel()
        if valid is not None:
            v = np.asarray(valid).ravel()
            p = p[v]; g = g[v]
        for c in range(self.n_cls):
            pm = p == c; gm = g == c
            self.inter[c] += np.logical_and(pm, gm).sum()
            self.union[c] += np.logical_or(pm, gm).sum()
            self.pred[c] += pm.sum(); self.gt[c] += gm.sum()

    def result(self):
        iou = np.where(self.union > 0, self.inter / np.maximum(self.union, 1), np.nan)
        denom = self.pred + self.gt
        dice = np.where(denom > 0, 2.0 * self.inter / np.maximum(denom, 1), np.nan)
        present = self.gt > 0
        return iou, dice, present

    def miou(self, skip=()):
        iou, _, present = self.result()
        idx = [c for c in range(1, self.n_cls) if present[c] and c not in skip]
        return float(np.nanmean([iou[c] for c in idx])) if idx else 0.0


# ------------------------------------------------------------------ 聚合
def mean_std(vals):
    """mean/std，过滤 None / NaN；全空返回 None。

    **空头必须过滤**：run_mt 的 zone/line 头在 literature 的 xiao2017 test 上
    一个类都没有，mIoU 记 None。不过滤直接 np.mean 会抛 TypeError，
    或者（如果记 0.0）把总 mIoU 拉低。
    """
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4),
            "n": len(v)} if v else None


def macro_f1(p, g, n_cls):
    """macro F1。返回 (present_mean, all_mean, present_classes)。

    **只在 GT 中出现过的类上平均**：对全词表计 0 时，某个只在 2 张图里出现的
    取值会把上限压到 2/n_cls，不同属性之间不可比。`all_mean` 保留全词表口径
    便于对照，报告里两个都给。
    """
    p = np.asarray(p); g = np.asarray(g)
    f1_all, f1_present, present = [], [], []
    for c in range(n_cls):
        tp = int(((p == c) & (g == c)).sum())
        fp = int(((p == c) & (g != c)).sum())
        fn = int(((p != c) & (g == c)).sum())
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        f1_all.append(f1)
        if (g == c).any():
            f1_present.append(f1); present.append(c)
    return (float(np.mean(f1_present)) if f1_present else None,
            float(np.mean(f1_all)),
            present)


# ------------------------------------------------------------------ 数据集
class SegDS:
    """分割数据集。返回 **(x, y, pad, valid)**。

    pad   : letterbox 补零区掩膜，**只**用于光度增强后把黑边重新清零。
    valid : 额外扣除 exclude（例如 --ignore-stuff 时的 ignore_region），
            只用于 loss 与指标。

    **两者必须分开**：v5 曾用 masks & ~stuff 当 masks 传给 SegDS，
    于是 x = x * v 把训练图里的邻标本/比例尺/烧录文字涂成纯黑，
    而验证/测试不执行这行 —— 训练输入泄漏了 GT 位置，且训练/测试分布撕裂。
    """

    def __init__(self, imgs, labs, masks, ids, keep, augment=False, exclude=None):
        self.imgs = imgs; self.labs = labs; self.masks = masks; self.ids = ids
        self.exclude = exclude
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch
        import random
        i = self.idx[k]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(self.labs[i]).long()
        pad = torch.from_numpy(self.masks[i]).bool()
        exc = (torch.zeros_like(pad) if self.exclude is None
               else torch.from_numpy(self.exclude[i]).bool())
        if self.augment:
            # **几何变换必须同时作用到 x / y / pad / exc**。
            # v5 修复：原来只变换 x/y/pad，valid 是增强**之前**算好的 ——
            # 带 exclude（--ignore-stuff）时掩膜与图像错位，loss 和指标全歪。
            fh = random.random() < 0.5          # 左右翻转
            fv = random.random() < 0.5          # 上下翻转
            rk = random.choice([0, 1, 2, 3])    # 旋转 90° 的倍数

            def T(t, d0):
                """d0 = t 的第一个空间维下标（x 是 1，y/pad/exc 是 0）。"""
                if fh:
                    t = torch.flip(t, [d0 + 1])
                if fv:
                    t = torch.flip(t, [d0])
                if rk:
                    t = torch.rot90(t, rk, [d0, d0 + 1])
                return t

            x = T(x, 1); y = T(y, 0); pad = T(pad, 0); exc = T(exc, 0)
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
            # 亮度/对比度抖动会把补零区从 0 抬成随机灰度，而验证/测试时补零区恒为 0。
            # 必须重新清零，否则训练/评估分布不一致。**只清补零区，不清 ignore_region**。
            x = x * pad.unsqueeze(0).float()
        valid = pad & (~exc)
        return x, y, pad, valid


class AttrDS:
    """属性分类数据集。返回 (x, y_dict, valid)。"""

    def __init__(self, imgs, masks, ids, keep, rows, tasks, augment=False):
        self.imgs = imgs; self.masks = masks; self.ids = ids; self.rows = rows
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.tasks = tasks; self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        import torch
        import random
        i = self.idx[k]; r = self.rows[i]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        v = torch.from_numpy(self.masks[i]).bool()
        # 词表的键是 str（run.py 用 str(r[t]) 建的），而 r[t] 可能是 Python bool，
        # 直接 .get(True) 恒返回 -1 —— 必须 str() 一下。
        y = {t: torch.tensor(self.tasks[t]["map"].get(str(r[t]), -1)
                             if r[t] is not None else -1, dtype=torch.long)
             for t in self.tasks}
        if self.augment:
            # 翻转必须同步作用到 valid 掩膜，否则补零区位置与图像对不上
            if random.random() < 0.5:
                x = torch.flip(x, [2]); v = torch.flip(v, [1])
                # 水平翻转后背侧左右互换：dorsal_side 的 L/R 标签必须同步交换，
                # 否则 50% 的样本被人为标成相反类（v2 的 macroF1 卡在 0.5094 就是它）。
                if "dorsal_side" in self.tasks and y["dorsal_side"] >= 0:
                    vals = self.tasks["dorsal_side"]["vals"]
                    cur = vals[y["dorsal_side"].item()]
                    # 只翻明确的对侧；"unknown" 等非 L/R 取值保持不变（否则会被错翻成 L）
                    swap = {"L": "R", "R": "L"}.get(cur)
                    if swap is not None and swap in self.tasks["dorsal_side"]["map"]:
                        y["dorsal_side"] = torch.tensor(
                            self.tasks["dorsal_side"]["map"][swap], dtype=torch.long)
            if random.random() < 0.5:
                x = torch.flip(x, [1]); v = torch.flip(v, [0])
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
            x = x * v.unsqueeze(0).float()
        return x, y, v

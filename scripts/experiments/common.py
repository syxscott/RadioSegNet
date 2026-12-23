# -*- coding: utf-8 -*-
"""实验公共模块：编解码 / 指标 / 数据集 / letterbox。

**为什么要抽出来**：v2 之前 `decode_rle`/`decode_poly` 在 ann_norm.py 与 rsdata.py 各一份，
`boundary_f1` 在 run.py / run_mt.py / adapt.py 各一份，`iou_table`/`iou_dice` 三处重复，
`SegDS` 在 run.py 与 adapt.py 重名定义。只要改了一处的容差或 ignore 逻辑而漏改另外两处，
三组实验的横向对比就会静默失效。现在统一从这里导入。

**行列序**：COCO 未压缩 RLE 是**列优先（Fortran order）**，`reshape((h,w), order="F")`。
写错成 C order 会让掩膜整体转置，形状不变、不报错，但 IoU 直接崩。
"""
import os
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


# ------------------------------------------------------------------ 编解码
def decode_rle(seg, h, w):
    """COCO 未压缩 RLE -> uint8 mask。**列优先**。"""
    flat = np.zeros(h * w, dtype=np.uint8)
    pos, val = 0, 0
    for c in seg["counts"]:
        c = int(c)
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
def iou_table(pred, gt, n_cls, valid=None):
    """逐类 IoU / Dice / 是否出现。valid 为 False 的像素不参与。"""
    if valid is not None:
        pred = np.where(valid, pred, -1)
        gt = np.where(valid, gt, -1)
    inter = np.zeros(n_cls); union = np.zeros(n_cls); dice_d = np.zeros(n_cls)
    p = pred.ravel(); g = gt.ravel()
    for c in range(n_cls):
        pm = p == c; gm = g == c
        i = np.logical_and(pm, gm).sum(); u = np.logical_or(pm, gm).sum()
        inter[c] = i; union[c] = u
        # GT 与预测都没有该类时，Dice 必须记 nan 而不是 0 ——
        # 否则某类只在 10% 的图里出现时，即使 100% 预测正确，报告 Dice 上限也只有 0.10。
        denom = pm.sum() + gm.sum()
        dice_d[c] = (2.0 * i / denom) if denom > 0 else np.nan
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    present = np.array([np.any(gt == c) for c in range(n_cls)])
    return iou, dice_d, present


def iou_dice(pred, gt, n_cls, valid=None):
    """逐类 (IoU, Dice) 列表，GT 中不存在的类给 (nan, nan)。"""
    if valid is not None:
        pred = np.where(valid, pred, -1)
        gt = np.where(valid, gt, -1)
    out = []
    for c in range(1, n_cls):
        pm = pred == c; gm = gt == c
        if not gm.any():
            out.append((np.nan, np.nan)); continue
        i = np.logical_and(pm, gm).sum(); u = np.logical_or(pm, gm).sum()
        out.append((i / max(1, u), 2.0 * i / max(1, pm.sum() + gm.sum())))
    return out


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


# ------------------------------------------------------------------ 指标（全局累计）
class IoUAccumulator:
    """**全数据集像素级累计** IoU / Dice（语义分割的标准口径）。

    为什么不用逐图均值：逐图平均会让「只在 10% 的图里出现的类」被另外 90% 的
    空图稀释 —— 空图上 GT 为空但模型误报 1 px 时，逐图 IoU 记 0 并参与平均，
    把稀疏类的 IoU 压低数倍；而 iou_dice 在空图上直接返回 nan，又完全不惩罚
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


# ------------------------------------------------------------------ 数据集
class SegDS:
    """分割数据集。返回 (x, y, valid)；valid 标出 letterbox 补零区。"""

    def __init__(self, imgs, labs, masks, ids, keep, augment=False):
        self.imgs = imgs; self.labs = labs; self.masks = masks; self.ids = ids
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
        v = torch.from_numpy(self.masks[i]).bool()
        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, [2]); y = torch.flip(y, [1]); v = torch.flip(v, [1])
            if random.random() < 0.5:
                x = torch.flip(x, [1]); y = torch.flip(y, [0]); v = torch.flip(v, [0])
            if random.random() < 0.5:
                k_ = random.choice([1, 2, 3])
                x = torch.rot90(x, k_, [1, 2]); y = torch.rot90(y, k_, [0, 1])
                v = torch.rot90(v, k_, [0, 1])
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
            # 亮度/对比度抖动会把补零区从 0 抬成随机灰度，而验证/测试时补零区恒为 0。
            # 必须重新清零，否则训练/评估分布不一致。
            x = x * v.unsqueeze(0).float()
        return x, y, v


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
                    if "L" in vals and "R" in vals:
                        y["dorsal_side"] = torch.tensor(
                            self.tasks["dorsal_side"]["map"][
                                "R" if vals[y["dorsal_side"].item()] == "L" else "L"],
                            dtype=torch.long)
            if random.random() < 0.5:
                x = torch.flip(x, [1]); v = torch.flip(v, [0])
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
            x = x * v.unsqueeze(0).float()
        return x, y, v

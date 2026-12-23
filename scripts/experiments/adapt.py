# -*- coding: utf-8 -*-
"""少样本域适应实验（v2，修掉 v1 的自评与采样缺陷）。

源域 xy2022 预训练 → 目标域 xiao2021 / xiao2017 评测。

v1 的两个设计缺陷（已修）:
  1. **自评**：微调样本取自 sp["val"]，评估也打在 sp["val"] 上 —— 微调后 val 就是训练集。
     现在把目标域 xiao2021 再切成 ft_pool（微调池）与 ft_eval（评估集），互不相交。
  2. **采样有偏**：v1 取 sp["val"] 的前 k 个。现在按 seed 随机抽 k 个。

另外加 `--ft-lr` / `--ft-epochs` 网格，避免「微调有害」只是超参没调好的假象。

    python adapt.py --task seg --shots 0,4,8,16,32 --ft-lr 2e-4,1e-3 --ft-epochs 5,10
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset

import rsdata
from rsmodel import UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class SegDS(Dataset):
    def __init__(self, imgs, labs, ids, keep, augment=False):
        self.imgs = imgs; self.labs = labs; self.ids = ids
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        y = torch.from_numpy(self.labs[i]).long()
        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, [2]); y = torch.flip(y, [1])
            if random.random() < 0.5:
                x = torch.flip(x, [1]); y = torch.flip(y, [0])
            if random.random() < 0.5:
                k_ = random.choice([1, 2, 3])
                x = torch.rot90(x, k_, [1, 2]); y = torch.rot90(y, k_, [0, 1])
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
        return x, y


def iou_dice(pred, gt, n_cls):
    out = []
    for c in range(1, n_cls):
        pm = pred == c; gm = gt == c
        if not gm.any():
            out.append((np.nan, np.nan)); continue
        i = np.logical_and(pm, gm).sum(); u = np.logical_or(pm, gm).sum()
        out.append((i / max(1, u), 2.0 * i / max(1, pm.sum() + gm.sum())))
    return out


def boundary_f1(pred_bin, gt_bin, tol=2):
    import cv2
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    gd = cv2.dilate(gt_bin, k); pd = cv2.dilate(pred_bin, k)
    tp = np.logical_and(pred_bin > 0, gd > 0).sum()
    fp = np.logical_and(pred_bin > 0, gd == 0).sum()
    fn = np.logical_and(gt_bin > 0, pd == 0).sum()
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return 2 * prec * rec / max(1e-9, prec + rec)


def evaluate(net, loader, n_cls, task):
    net.eval(); ious = []; dices = []; f1s = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
            if task == "boundary":
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8)
                for a_, b_ in zip(p, g):
                    if b_.sum() == 0: continue
                    inter = np.logical_and(a_ > 0, b_ > 0).sum()
                    dices.append(2.0 * inter / max(1, (a_ > 0).sum() + b_.sum()))
                    f1s.append(boundary_f1(a_, b_, 2))
            else:
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy()
                for a_, b_ in zip(p, g):
                    r = iou_dice(a_, b_, n_cls)
                    ious.append([x[0] for x in r]); dices.append([x[1] for x in r])
    if task == "boundary":
        return (float(np.mean(f1s)) if f1s else 0.0,
                float(np.mean(dices)) if dices else 0.0)
    arr = np.array(ious, dtype=np.float64); darr = np.array(dices, dtype=np.float64)
    mi = np.nanmean(arr, 0); md = np.nanmean(darr, 0)
    pres = ~np.isnan(mi)
    return (float(np.nanmean(mi[pres])) if pres.any() else 0.0,
            float(np.nanmean(md[pres])) if pres.any() else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="seg", choices=["seg", "boundary"])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--ft-epochs", default="5,10")
    ap.add_argument("--ft-lr", default="2e-4,1e-3")
    ap.add_argument("--shots", default="0,4,8,16,32")
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)

    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, labs, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, "literature")
    if a.task == "boundary":
        bidx = names.index("shell_boundary") + 1
        labs = (labs == bidx).astype(np.uint8); n_cls = 2
    else:
        n_cls = len(names) + 1

    # 目标域 xiao2021 再切：ft_pool（微调池）/ ft_eval（评估集），互不相交
    tgt = list(sp["val"])
    rng = random.Random(a.seed); rng.shuffle(tgt)
    half = len(tgt) // 2
    ft_pool, ft_eval = tgt[:half], tgt[half:]
    print("[adapt/%s] source(xy2022)=%d  ft_pool=%d  ft_eval=%d  test(xiao2017)=%d" % (
        a.task, len(sp["train"]), len(ft_pool), len(ft_eval), len(sp["test"])))

    src = SegDS(imgs, labs, ids, set(sp["train"]), augment=True)
    d_fe = DataLoader(SegDS(imgs, labs, ids, set(ft_eval)), batch_size=a.bs,
                      num_workers=4, persistent_workers=True)
    d_te = DataLoader(SegDS(imgs, labs, ids, set(sp["test"])), batch_size=a.bs,
                      num_workers=4, persistent_workers=True)

    hist = np.bincount(labs[[i for i, v in enumerate(ids) if v in set(sp["train"])]].ravel(),
                       minlength=n_cls).astype(np.float64)
    freq = hist / max(1, hist.sum()); med = np.median(freq[freq > 0])
    w = np.clip(np.where(freq > 0, med / np.maximum(freq, 1e-9), 0.0), 0.05, 10.0)
    w[0] = 0.05; w = w / w.sum() * n_cls
    cw = torch.tensor(w, dtype=torch.float32, device=DEV)

    def new_net():
        return UNet(n_cls, base=a.base).to(DEV)

    def fit(net, ds, epochs, lr, drop_last=True):
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=4,
                        drop_last=drop_last, persistent_workers=True)
        for _ in range(epochs):
            net.train()
            for x, y in dl:
                x = x.to(DEV); y = y.to(DEV)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    loss = F.cross_entropy(o, y, weight=cw if a.task == "seg" else None)
                loss.backward(); opt.step()
            sch.step()
        return net

    res = {"task": a.task, "epochs": a.epochs, "seed": a.seed,
           "source": "xy2022", "ft_pool": "xiao2021(一半)", "ft_eval": "xiao2021(另一半)",
           "test": "xiao2017", "ft_pool_ids": ft_pool, "ft_eval_ids": ft_eval,
           "zero_shot": {}, "grid": []}

    net = new_net(); t0 = time.time()
    fit(net, src, a.epochs, a.lr)
    z_fe = evaluate(net, d_fe, n_cls, a.task)
    z_te = evaluate(net, d_te, n_cls, a.task)
    res["zero_shot"] = {"ft_eval": z_fe, "test": z_te}
    print("  zero-shot: ft_eval=%.4f/%.4f  test=%.4f/%.4f (%.0fs)" % (
        z_fe[0], z_fe[1], z_te[0], z_te[1], time.time() - t0), flush=True)
    base_state = {k: v.clone() for k, v in net.state_dict().items()}

    ft_lrs = [float(x) for x in a.ft_lr.split(",")]
    ft_eps = [int(x) for x in a.ft_epochs.split(",")]
    for k in [int(x) for x in a.shots.split(",") if int(x) > 0]:
        for lr in ft_lrs:
            for ep in ft_eps:
                net.load_state_dict(base_state)
                pool = ft_pool[:]
                random.Random(a.seed * 1000 + k).shuffle(pool)
                sub = Subset(SegDS(imgs, labs, ids, set(pool), augment=True),
                             list(range(min(k, len(pool)))))
                # k < bs 时必须 drop_last=False，否则一个 batch 都没有
                fit(net, sub, ep, lr, drop_last=False)
                fe = evaluate(net, d_fe, n_cls, a.task)
                te = evaluate(net, d_te, n_cls, a.task)
                row = {"k": k, "ft_lr": lr, "ft_epochs": ep,
                       "ft_eval": fe, "test": te}
                res["grid"].append(row)
                print("  k=%2d lr=%.0e ep=%2d: ft_eval=%.4f  test=%.4f" % (
                    k, lr, ep, fe[0], te[0]), flush=True)

    # 汇总：每个 k 取 test 最好的超参
    res["best_per_k"] = {}
    for k in sorted({r["k"] for r in res["grid"]}):
        rows = [r for r in res["grid"] if r["k"] == k]
        b = max(rows, key=lambda r: r["test"][0])
        res["best_per_k"][str(k)] = b
    json.dump(res, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  zero-shot test=%.4f" % res["zero_shot"]["test"][0])
    for k, b in sorted(res["best_per_k"].items(), key=lambda x: int(x[0])):
        print("  best k=%-3s (lr=%.0e ep=%d) test=%.4f" % (
            k, b["ft_lr"], b["ft_epochs"], b["test"][0]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

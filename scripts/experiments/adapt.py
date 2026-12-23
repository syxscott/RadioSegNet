# -*- coding: utf-8 -*-
"""少样本域适应实验（v4）。

源域 xy2022 预训练 → 目标域 xiao2021 / xiao2017 评测。

**样本数澄清**：`--shots 0,4,8,16,32` 抽的是 **xiao2021（88 面板）**，不是 xiao2017（22）。
xiao2021 按**归一化标本号**切成 ft_pool / ft_eval 两半（各约 44 面板），
32-shot 放得下。xiao2017 只作最终 test，不参与微调。

**v4 修复**（回应代码评审）:
  1. **测试集选超参**：v3 用 `max(rows, key=lambda r: r["test"][0])` 在 test 上挑最优
     (ft_lr, ft_epochs) —— 典型泄漏。现在按 **ft_eval** 选，再报告该配置的 test。
  2. **shuffle 被 set() 抵消**：v3 先 shuffle(pool) 再 `set(pool)`，顺序被销毁，
     `Subset(..., range(k))` 永远取排序最靠前的 k 张。现在直接 `set(pool[:k])`。
  3. **逐类二值栈**：边界任务从 `multi[:, shell_boundary]` 直接取，不再经过单通道。
  4. **sqrt 加权**：v3 硬编码 median（v2 已证明 median 最差）。
  5. **BatchNorm 单样本**：k % bs == 1 时 drop_last=False 会让 BN 收到 1 个样本而崩。
     现在把 bs 降到能整除 k 的值。
  6. **letterbox 补零区 mask 掉**。

**关于验证集泄漏**：源域模型训练是固定 epoch、不做早停、不看 val，
所以不存在「用 xiao2021 选模再用它评估」的直接泄漏。
但 `--epochs` 这个超参本身是在 xiao2021 上调出来的（间接泄漏），
严格做法是把 xiao2021 再切出第三块做超参选择。这一点在报告里必须写明。
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import rsdata
from common import SegDS, iou_dice, boundary_f1, REPO_ROOT
from rsmodel import UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(net, loader, n_cls, task):
    net.eval(); ious = []; dices = []; f1s = []
    with torch.no_grad():
        for x, y, v in loader:
            x = x.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
            vv = v.numpy()
            if task == "boundary":
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8)
                for a_, b_, v_ in zip(p, g, vv):
                    if b_.sum() == 0: continue
                    pa = np.where(v_, a_, 0); ga = np.where(v_, b_, 0)
                    inter = np.logical_and(pa > 0, ga > 0).sum()
                    dices.append(2.0 * inter / max(1, (pa > 0).sum() + (ga > 0).sum()))
                    f1s.append(boundary_f1(a_, b_, 1, valid=v_)[0])
            else:
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy()
                for a_, b_, v_ in zip(p, g, vv):
                    r = iou_dice(a_, b_, n_cls, valid=v_)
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
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, "literature")
    if a.task == "boundary":
        labs = multi[:, names.index("shell_boundary")].astype(np.uint8)
        n_cls = 2
    else:
        # 域适应沿用 core 6 类（像素级互斥），与 run.py 的 seg 口径一致
        from run import seg_label_map
        labs = np.stack([seg_label_map(multi[i], names, False)[0] for i in range(len(ids))])
        n_cls = 7

    ft_pool, ft_eval = rsdata.split_ids_specimen_disjoint(coco, sp["val"], seed=a.seed)
    print("[adapt/%s] source(xy2022)=%d  ft_pool=%d  ft_eval=%d  test(xiao2017)=%d" % (
        a.task, len(sp["train"]), len(ft_pool), len(ft_eval), len(sp["test"])))

    src = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True)
    d_fe = DataLoader(SegDS(imgs, labs, masks, ids, set(ft_eval)), batch_size=a.bs,
                      num_workers=4, persistent_workers=True)
    d_te = DataLoader(SegDS(imgs, labs, masks, ids, set(sp["test"])), batch_size=a.bs,
                      num_workers=4, persistent_workers=True)

    tr_idx = [i for i, v in enumerate(ids) if v in set(sp["train"])]
    if a.task == "boundary":
        # 边界是二分类，用与 run.py 的 train_boundary 一致的 [1.0, 3.0]。
        # 不能套 sqrt 权重：二分类下前景占比约 4%，sqrt 会把正样本顶到背景的几十倍。
        cw = torch.tensor([1.0, 3.0], dtype=torch.float32, device=DEV)
    else:
        hist = np.bincount(labs[tr_idx][masks[tr_idx]].ravel(), minlength=n_cls).astype(np.float64)
        freq = hist / max(1, hist.sum())
        w = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-9)), 0.0)
        w = w / max(1e-9, w[freq > 0].mean())
        # 不要硬编码 w[0] = 0.05 —— 那会把前景权重顶到背景的几十倍
        cw = torch.tensor(w / w.sum() * n_cls, dtype=torch.float32, device=DEV)

    def new_net():
        return UNet(n_cls, base=a.base).to(DEV)

    def fit(net, ds, epochs, lr):
        # BatchNorm 收到 1 个样本会崩：把 bs 降到能整除 len(ds) 的值。
        # **不要 drop_last** —— k=16/32 时 drop_last 会丢掉 25% 的少样本。
        n = len(ds)
        bs = min(a.bs, n)
        while bs > 1 and n % bs == 1:
            bs -= 1
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        # 小样本（k <= 32）用 num_workers=0：反复拉起销毁 64 个工作进程既慢又易漏句柄
        nw = 0 if n <= 64 else 4
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw,
                        drop_last=False, persistent_workers=(nw > 0))
        for _ in range(epochs):
            net.train()
            for x, y, v in dl:
                x = x.to(DEV); y = y.to(DEV); v = v.to(DEV)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    t = torch.where(v, y, torch.full_like(y, -1))
                    loss = F.cross_entropy(o, t, weight=cw, ignore_index=-1)
                loss.backward(); opt.step()
            sch.step()
        return net

    res = {"task": a.task, "epochs": a.epochs, "seed": a.seed,
           "source": "xy2022", "ft_pool": "xiao2021(按标本切一半)",
           "ft_eval": "xiao2021(另一半)", "test": "xiao2017",
           "ft_pool_ids": ft_pool, "ft_eval_ids": ft_eval,
           "shots_are_on": "xiao2021 (88 panels), NOT xiao2017 (22 panels)",
           "selection_metric": "ft_eval (NOT test)",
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
        if k > len(ft_pool):
            print("  skip k=%d > ft_pool=%d" % (k, len(ft_pool)), flush=True)
            continue
        for lr in ft_lrs:
            for ep in ft_eps:
                net.load_state_dict(base_state)
                pool = ft_pool[:]
                random.Random(a.seed * 1000 + k).shuffle(pool)
                # 直接取前 k 个（pool 已 shuffle），不要 set() —— set 会销毁顺序
                sub = SegDS(imgs, labs, masks, ids, set(pool[:k]), augment=True)
                fit(net, sub, ep, lr)
                fe = evaluate(net, d_fe, n_cls, a.task)
                te = evaluate(net, d_te, n_cls, a.task)
                res["grid"].append({"k": k, "ft_lr": lr, "ft_epochs": ep,
                                    "ft_eval": fe, "test": te})
                print("  k=%2d lr=%.0e ep=%2d: ft_eval=%.4f  test=%.4f" % (
                    k, lr, ep, fe[0], te[0]), flush=True)

    # **按 ft_eval 选最优**，再报告该配置的 test —— 不能拿 test 选超参
    res["best_per_k"] = {}
    for k in sorted({r["k"] for r in res["grid"]}):
        rows = [r for r in res["grid"] if r["k"] == k]
        res["best_per_k"][str(k)] = max(rows, key=lambda r: r["ft_eval"][0])
    json.dump(res, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  zero-shot test=%.4f" % res["zero_shot"]["test"][0])
    for k, b in sorted(res["best_per_k"].items(), key=lambda x: int(x[0])):
        print("  best k=%-3s (lr=%.0e ep=%d) ft_eval=%.4f test=%.4f" % (
            k, b["ft_lr"], b["ft_epochs"], b["ft_eval"][0], b["test"][0]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

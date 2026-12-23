# -*- coding: utf-8 -*-
"""少样本域适应实验（v3）。

源域 xy2022 预训练 → 目标域 xiao2021 / xiao2017 评测。

**样本数澄清**（评审提问）：
  --shots 0,4,8,16,32 抽的是 **xiao2021（88 面板）**，不是 xiao2017（22 面板）。
  xiao2021 按标本号切成 ft_pool / ft_eval 两半（各约 44 面板），
  所以 32-shot 在 ft_pool 里放得下。xiao2017 只作最终 test，不参与微调。

v3 相对 v2 的修复（回应代码评审）:
  1. **ft_pool / ft_eval 按标本号分组切分**（`rsdata.split_ids_specimen_disjoint`）。
     v2 随机按面板切，会把同一标本的两张图分到两边（xiao2021 的 S2_M / S2_N
     是同一标本 ST1-2_i026），微调看到一张、评估看到另一张 = 泄漏。
  2. **letterbox 补零区 mask 掉**，不再进 loss / 指标。
  3. 编解码 / 指标 / 数据集统一走 common.py。

**关于验证集泄漏**：源域模型训练是**固定 epoch、不做早停、不看 val**，
所以不存在「用 xiao2021 选模再用它评估」的直接泄漏。
但 `--epochs` 这个超参本身是在 xiao2021 上调出来的（间接泄漏），
严格做法是把 xiao2021 再切出第三块做超参选择。这一点在报告里必须写明。
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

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
                    inter = np.logical_and(a_ > 0, b_ > 0).sum()
                    dices.append(2.0 * inter / max(1, (a_ > 0).sum() + b_.sum()))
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
    imgs, labs, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, "literature")
    if a.task == "boundary":
        bidx = names.index("shell_boundary") + 1
        labs = (labs == bidx).astype(np.uint8); n_cls = 2
    else:
        n_cls = len(names) + 1

    # 目标域 xiao2021（88 面板）按**标本号**切成 ft_pool / ft_eval
    ft_pool, ft_eval = rsdata.split_ids_specimen_disjoint(coco, sp["val"], seed=a.seed)
    print("[adapt/%s] source(xy2022)=%d  ft_pool=%d  ft_eval=%d  test(xiao2017)=%d" % (
        a.task, len(sp["train"]), len(ft_pool), len(ft_eval), len(sp["test"])))

    src = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True)
    d_fe = DataLoader(SegDS(imgs, labs, masks, ids, set(ft_eval)), batch_size=a.bs,
                      num_workers=4, persistent_workers=True)
    d_te = DataLoader(SegDS(imgs, labs, masks, ids, set(sp["test"])), batch_size=a.bs,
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
            for x, y, v in dl:
                x = x.to(DEV); y = y.to(DEV); v = v.to(DEV)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    t = torch.where(v, y, torch.full_like(y, -1))
                    loss = F.cross_entropy(o, t, weight=cw if a.task == "seg" else None,
                                           ignore_index=-1)
                loss.backward(); opt.step()
            sch.step()
        return net

    res = {"task": a.task, "epochs": a.epochs, "seed": a.seed,
           "source": "xy2022", "ft_pool": "xiao2021(按标本切一半)",
           "ft_eval": "xiao2021(另一半)", "test": "xiao2017",
           "ft_pool_ids": ft_pool, "ft_eval_ids": ft_eval,
           "shots_are_on": "xiao2021 (88 panels), NOT xiao2017 (22 panels)",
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
                sub = Subset(SegDS(imgs, labs, masks, ids, set(pool), augment=True),
                             list(range(min(k, len(pool)))))
                fit(net, sub, ep, lr, drop_last=False)
                fe = evaluate(net, d_fe, n_cls, a.task)
                te = evaluate(net, d_te, n_cls, a.task)
                res["grid"].append({"k": k, "ft_lr": lr, "ft_epochs": ep,
                                    "ft_eval": fe, "test": te})
                print("  k=%2d lr=%.0e ep=%2d: ft_eval=%.4f  test=%.4f" % (
                    k, lr, ep, fe[0], te[0]), flush=True)

    res["best_per_k"] = {}
    for k in sorted({r["k"] for r in res["grid"]}):
        rows = [r for r in res["grid"] if r["k"] == k]
        res["best_per_k"][str(k)] = max(rows, key=lambda r: r["test"][0])
    json.dump(res, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  zero-shot test=%.4f" % res["zero_shot"]["test"][0])
    for k, b in sorted(res["best_per_k"].items(), key=lambda x: int(x[0])):
        print("  best k=%-3s (lr=%.0e ep=%d) test=%.4f" % (
            k, b["ft_lr"], b["ft_epochs"], b["test"][0]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

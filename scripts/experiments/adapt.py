# -*- coding: utf-8 -*-
"""少样本域适应实验（v5）。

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

**v5 修复**（回应第三轮评审）:
  7. **逐图均值 -> 全局累计**：seg 原来用 `iou_dice` 逐图算再平均。空图上 GT 为空时
     `iou_dice` 返回 nan（完全不惩罚假阳性），有图时又被空图稀释 —— 稀疏类被压低数倍。
     现在用 `IoUAccumulator` 全数据集像素级累计（与 run.py 的 seg 口径一致）。
  8. **单种子 -> 多种子**：`--seeds 0,1,2`。ft_pool/ft_eval 的切分用 **--split-seed**
     （与训练种子独立），保证各 seed 评的是同一批图，seed 间的方差不是数据方差。
  9. **断点跳过**：结果文件已存在时默认跳过，`--force` 重跑。
 10. **不再 from run import**：全部走 `common`，避免导入 run.py 时执行 argparse。

**关于验证集泄漏**：源域模型训练是固定 epoch、不做早停、不看 val，
所以不存在「用 xiao2021 选模再用它评估」的直接泄漏。
但 `--epochs` 这个超参本身是在 xiao2021 上调出来的（间接泄漏），
严格做法是把 xiao2021 再切出第三块做超参选择。这一点在报告里必须写明。
"""
import os, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import rsdata
from common import (SegDS, IoUAccumulator, boundary_f1, class_weights,
                    safe_batch_size, atomic_write_json, CORE_CLASSES, seg_label_map)
from rsmodel import UNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def evaluate(net, loader, n_cls, task):
    """返回 (primary, secondary)。

    seg      : (mIoU, mDice)，**全数据集像素级累计**（IoUAccumulator），
               不是逐图均值 —— 逐图平均会被空图稀释稀疏类，且完全不惩罚假阳性。
    boundary : (bF1@tol1, Dice)
    """
    net.eval()
    acc = IoUAccumulator(n_cls) if task != "boundary" else None
    f1s, dices = [], []
    with torch.no_grad():
        for x, y, pad, valid in loader:
            x = x.to(DEV)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
            vv = valid.numpy()
            if task == "boundary":
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8)
                for a_, b_, v_ in zip(p, g, vv):
                    if b_.sum() == 0:
                        continue
                    pa = np.where(v_, a_, 0); ga = np.where(v_, b_, 0)
                    inter = np.logical_and(pa > 0, ga > 0).sum()
                    dices.append(2.0 * inter / max(1, (pa > 0).sum() + (ga > 0).sum()))
                    f1s.append(boundary_f1(a_, b_, 1, valid=v_)[0])
            else:
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy()
                for a_, b_, v_ in zip(p, g, vv):
                    acc.add(a_, b_, v_)
    if task == "boundary":
        return (float(np.mean(f1s)) if f1s else 0.0,
                float(np.mean(dices)) if dices else 0.0)
    iou, dice, pres = acc.result()
    idx = [c for c in range(1, n_cls) if pres[c]]
    if not idx:
        return 0.0, 0.0
    return (float(np.nanmean([iou[c] for c in idx])),
            float(np.nanmean([dice[c] for c in idx])))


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
    ap.add_argument("--seeds", default="0", help="训练随机种子，逗号分隔")
    ap.add_argument("--split-seed", type=int, default=20261223,
                    help="ft_pool/ft_eval 的切分种子（与训练种子独立，"
                         "保证各 seed 评的是同一批图）")
    ap.add_argument("--no-dedup", action="store_true",
                    help="保留与 val/test 重复标本的源域面板（默认剔除）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="结果已存在时也重跑")
    a = ap.parse_args()
    # v6：与 run.py 同口径的输入校验（U-Net 要求 16 的倍数；BatchNorm 要求 bs>=2）
    if a.size % 16:
        raise SystemExit("--size 必须是 16 的倍数（U-Net 4 次下采样/上采样对齐），当前 %d" % a.size)
    if a.bs < 2:
        raise SystemExit("--bs 必须 >= 2（BatchNorm 在 batch=1 时会崩），当前 %d" % a.bs)
    if a.epochs < 1:
        raise SystemExit("--epochs 必须 >= 1（0 轮会用随机权重写结果）")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if os.path.exists(a.out) and not a.force:
        print("skip %s (exists; --force to rerun)" % a.out, flush=True)
        return
    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]

    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    # 源域固定用 literature 划分的 train（xy2022），目标域固定 xiao2021 / xiao2017，
    # 与训练种子无关 —— 否则每个 seed 的源域都不一样，seed 方差里混进了数据方差。
    sp = rsdata.split_ids(coco, "literature", seed=a.split_seed, dedup=not a.no_dedup)
    if a.task == "boundary":
        labs = multi[:, names.index("shell_boundary")].astype(np.uint8)
        n_cls = 2
        exclude = None
    else:
        # 域适应沿用 core 6 类（像素级互斥），与 run.py 的 seg 口径一致。
        # **ignore_region 必须 mask 掉**，否则少样本微调会把邻标本/比例尺当负样本学。
        labs = np.stack([seg_label_map(multi[i], names, False)[0] for i in range(len(ids))])
        n_cls = len(CORE_CLASSES) + 1
        exclude = multi[:, names.index("ignore_region")]

    # ft_pool / ft_eval 用 split-seed 切，与训练种子无关
    ft_pool, ft_eval = rsdata.split_ids_specimen_disjoint(coco, sp["val"], seed=a.split_seed)
    print("[adapt/%s] source(xy2022)=%d  ft_pool=%d  ft_eval=%d  test(xiao2017)=%d" % (
        a.task, len(sp["train"]), len(ft_pool), len(ft_eval), len(sp["test"])), flush=True)

    src = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True, exclude=exclude)
    d_fe = DataLoader(SegDS(imgs, labs, masks, ids, set(ft_eval), exclude=exclude),
                      batch_size=a.bs, num_workers=4, persistent_workers=True)
    d_te = DataLoader(SegDS(imgs, labs, masks, ids, set(sp["test"]), exclude=exclude),
                      batch_size=a.bs, num_workers=4, persistent_workers=True)

    tr_idx = [i for i, v in enumerate(ids) if v in set(sp["train"])]
    # 直方图用**最终有效区**：seg 模式下 ignore_region 在 labs 里是 0，
    # 不扣掉就会把它算成背景（v5 的 bug）。
    valid_tr = masks[tr_idx] if exclude is None else (masks[tr_idx] & ~exclude[tr_idx])
    if a.task == "boundary":
        # 边界是二分类，用与 run.py 的 train_boundary 一致的 [1.0, 3.0]。
        # 不能套 sqrt 权重：二分类下前景占比约 4%，sqrt 会把正样本顶到背景的几十倍。
        cw = torch.tensor([1.0, 3.0], dtype=torch.float32, device=DEV)
    else:
        hist = np.bincount(labs[tr_idx][valid_tr].ravel(), minlength=n_cls).astype(np.float64)
        w = class_weights(hist, n_cls, "sqrt")     # 与 run.py / run_mt.py 共用同一公式
        cw = torch.tensor(w, dtype=torch.float32, device=DEV)

    def new_net():
        return UNet(n_cls, base=a.base).to(DEV)

    def fit(net, ds, epochs, lr):
        # BatchNorm 收到 1 个样本会崩：把 bs 降到能整除 len(ds) 的值。
        # **不要 drop_last** —— k=16/32 时 drop_last 会丢掉 25% 的少样本。
        n = len(ds)
        # 只避开余 1 的尾批；不能要求整除（592/12 余 4 是安全的，
        # 旧 v6 实现却降到 8，悄悄把源域每 epoch 50 step 变成 74 step）。
        bs = safe_batch_size(n, a.bs)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        # 小样本（k <= 32）用 num_workers=0：反复拉起销毁 64 个工作进程既慢又易漏句柄
        nw = 0 if n <= 64 else 4
        dl = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=nw,
                        drop_last=False, persistent_workers=(nw > 0))
        for _ in range(epochs):
            net.train()
            for x, y, pad, valid in dl:
                x = x.to(DEV); y = y.to(DEV); valid = valid.to(DEV)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    t = torch.where(valid, y, torch.full_like(y, -1))
                    loss = F.cross_entropy(o, t, weight=cw, ignore_index=-1)
                loss.backward(); opt.step()
            sch.step()
        return net

    # v6：容忍尾逗号/空项（旧版 "--shots 0,4," 会 ValueError 直接退出）
    ft_lrs = [float(x) for x in a.ft_lr.split(",") if x.strip()]
    ft_eps = [int(x) for x in a.ft_epochs.split(",") if x.strip()]
    if not ft_lrs or any(x <= 0 for x in ft_lrs):
        raise SystemExit("--ft-lr 必须全是正数")
    if not ft_eps or any(x < 1 for x in ft_eps):
        raise SystemExit("--ft-epochs 必须全是 >=1 的整数")
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        t0 = time.time()
        net = new_net()
        fit(net, src, a.epochs, a.lr)
        z_fe = evaluate(net, d_fe, n_cls, a.task)
        z_te = evaluate(net, d_te, n_cls, a.task)
        print("  [seed %d] zero-shot: ft_eval=%.4f/%.4f  test=%.4f/%.4f (%.0fs)" % (
            sd, z_fe[0], z_fe[1], z_te[0], z_te[1], time.time() - t0), flush=True)
        base_state = {k: v.clone() for k, v in net.state_dict().items()}

        # 嵌套 shot：每个种子只打乱一次，k=4 的样本集是 k=8、k=16… 的前缀子集。
        # 以前每个 k 各自按 sd*1000+k 重打乱，4-shot 与 8-shot 的样本身份无关，
        # 曲线上的差异混入了「抽到哪些标本」的随机性。
        shot_pool = ft_pool[:]
        random.Random(sd * 1000 + 7).shuffle(shot_pool)
        grid = []
        for k in [int(x) for x in a.shots.split(",") if x.strip() and int(x) > 0]:
            if k > len(ft_pool):
                print("  skip k=%d > ft_pool=%d" % (k, len(ft_pool)), flush=True)
                continue
            # k=1 时 BatchNorm 收到单样本会崩（bs 降到 1 也救不了）：整档跳过并说明，
            # 不要静默产 NaN，也不要放进内层循环重复打印 N 次。
            if k < 2:
                print("  skip k=%d (< 2：BatchNorm 需要 >= 2 个样本)" % k, flush=True)
                continue
            for lr in ft_lrs:
                for ep in ft_eps:
                    net.load_state_dict(base_state)
                    # 直接取前 k 个（pool 已 shuffle），不要 set() —— set 会销毁顺序；
                    # 同一 k 下各 (lr, ep) 必须用同一批少样本。
                    # **exclude 必须带上**：少样本微调同样不能把邻标本/比例尺
                    # 当负样本学（v5 漏了这一处，src/d_fe/d_te 都带了）。
                    sub = SegDS(imgs, labs, masks, ids, set(shot_pool[:k]),
                                augment=True, exclude=exclude)
                    fit(net, sub, ep, lr)
                    fe = evaluate(net, d_fe, n_cls, a.task)
                    te = evaluate(net, d_te, n_cls, a.task)
                    grid.append({"k": k, "ft_lr": lr, "ft_epochs": ep,
                                 "ft_eval": fe, "test": te})
                    print("  [seed %d] k=%2d lr=%.0e ep=%2d: ft_eval=%.4f  test=%.4f" % (
                        sd, k, lr, ep, fe[0], te[0]), flush=True)

        # **按 ft_eval 选最优**，再报告该配置的 test —— 不能拿 test 选超参
        best_per_k = {}
        for k in sorted({r["k"] for r in grid}):
            rows = [r for r in grid if r["k"] == k]
            best_per_k[str(k)] = max(rows, key=lambda r: r["ft_eval"][0])
        runs.append({"seed": sd, "zero_shot": {"ft_eval": z_fe, "test": z_te},
                     "grid": grid, "best_per_k": best_per_k,
                     "seconds": round(time.time() - t0, 1)})
        print("  [seed %d] done %.0fs" % (sd, time.time() - t0), flush=True)

    def _ms(vals):
        v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4),
                "n": len(v)} if v else None

    ks = sorted({k for r in runs for k in r["best_per_k"]}, key=int)
    out = {
        # 显式类型标记：summarize 靠它把 adapt 结果从主结果表里剔出去。
        # 以前靠 "zero_shot" in d 判断，v5 改了输出结构后就失效了。
        "kind": "adapt",
        "task": a.task, "seeds": seeds, "split_seed": a.split_seed,
        "dataset_sha": rsdata.dataset_sha(), "size": a.size, "bs": a.bs,
        "base": a.base, "lr": a.lr,
        "dedup": not a.no_dedup,
        "epochs": a.epochs, "source": "xy2022",
        "ft_pool": "xiao2021(按标本切一半)", "ft_eval": "xiao2021(另一半)",
        "test": "xiao2017",
        "ft_pool_ids": ft_pool, "ft_eval_ids": ft_eval,
        "shots_are_on": "xiao2021 (88 panels), NOT xiao2017 (22 panels)",
        "selection_metric": "ft_eval (NOT test)",
        "primary_metric": "mIoU" if a.task == "seg" else "bF1@tol1",
        "runs": runs,
        "zero_shot_ft_eval": _ms([r["zero_shot"]["ft_eval"][0] for r in runs]),
        "zero_shot_test": _ms([r["zero_shot"]["test"][0] for r in runs]),
        "best_per_k": {},
    }
    for k in ks:
        rows = [r["best_per_k"][k] for r in runs if k in r["best_per_k"]]
        out["best_per_k"][k] = {
            "n": len(rows),
            "ft_eval": _ms([b["ft_eval"][0] for b in rows]),
            "test": _ms([b["test"][0] for b in rows]),
            "ft_lr": sorted({b["ft_lr"] for b in rows}),
            "ft_epochs": sorted({b["ft_epochs"] for b in rows}),
        }
    atomic_write_json(a.out, out)
    print("== adapt/%s seeds=%s split_seed=%d ==" % (a.task, seeds, a.split_seed))
    for k in ("zero_shot_ft_eval", "zero_shot_test"):
        if out[k]:
            print("   %-16s %.4f ± %.4f" % (k, out[k]["mean"], out[k]["std"]))
    for k, b in sorted(out["best_per_k"].items(), key=lambda x: int(x[0])):
        print("   best k=%-3s (lr=%s ep=%s) ft_eval=%.4f test=%.4f" % (
            k, b["ft_lr"], b["ft_epochs"], b["ft_eval"]["mean"], b["test"]["mean"]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

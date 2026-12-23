# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验主程序（v4）。

    python run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 60
    python run.py --task boundary --split specimen --seeds 0,1,2 --epochs 60
    python run.py --task attr --split specimen --seeds 0,1,2 --epochs 60

**v4 根因修复**：v3 及之前 `rsdata.prepare()` 把 17 类压成**单通道**，
zone 类（prio 14-17）把 shell（prio 1）和 shell_boundary（prio 8）整块覆盖。
实测 xiao2021 的 shell 单通道残留 0 px（逐类 113 624 px）。
现在 `prepare()` 返回**逐类二值栈** `multi[N,C,s,s]`，由本脚本按需要合成单通道。

**seg 任务的类别口径**：core 6 类（shell/apical_portion/ventral_wing/dorsal_wing/
spine/aperture）+ 可选 ignore_region。这 6 类经审计是**像素级互斥**的，
可以安全地放在一个 softmax 头里。zone / line / region 类**空间上与 core 重叠**，
不能进同一个单通道头 —— 它们只在 `run_mt.py` 的拆头方案里评估。

**划分种子与训练种子分离**：`--split-seed`（默认 20261223，与 README/diag.py 一致）
与 `--seeds`（训练随机性）是两个独立参数。v3 把两者混用，导致每个训练种子都在
不同的测试图版上评测，val/test 方差被夸大。
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

import rsdata
from common import SegDS, AttrDS, iou_table, boundary_f1, REPO_ROOT
from rsmodel import UNet, AttrNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# seg 任务用的类：core 6 类（像素级互斥）+ 可选 stuff
CORE_CLASSES = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture"]


def seg_label_map(multi_i, names, include_stuff):
    """core 6 类 + 可选 ignore_region -> 单通道（1..k）。"""
    classes = CORE_CLASSES + (["ignore_region"] if include_stuff else [])
    out = np.zeros(multi_i.shape[1:], dtype=np.uint8)
    # ignore_region 最低优先（先写），core 类后写覆盖它
    order = (["ignore_region"] if include_stuff else []) + CORE_CLASSES
    for cname in order:
        out[multi_i[names.index(cname)]] = classes.index(cname) + 1
    return out, classes


def masked_targets(y, valid, drop_idx=None):
    """补零区（以及可选的某类）改成 -1，配合 cross_entropy(ignore_index=-1)。"""
    t = torch.where(valid, y, torch.full_like(y, -1))
    if drop_idx is not None:
        t = torch.where(t == drop_idx, torch.full_like(t, -1), t)
    return t


def train_seg(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, seed=a.split_seed)
    labs = np.stack([seg_label_map(multi[i], names, not a.ignore_stuff)[0]
                     for i in range(len(ids))])
    classes = seg_label_map(multi[0], names, not a.ignore_stuff)[1]
    n_cls = len(classes) + 1
    stuff_idx = classes.index("ignore_region") + 1 if (not a.ignore_stuff and "ignore_region" in classes) else None

    tr = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True)
    va = SegDS(imgs, labs, masks, ids, set(sp["val"]))
    te = SegDS(imgs, labs, masks, ids, set(sp["test"]))

    # 类别权重直方图必须用 masks 过滤补零区，否则 32.8% 的黑边会拉偏 freq
    tr_idx = [i for i, v in enumerate(ids) if v in set(sp["train"])]
    hist = np.bincount(labs[tr_idx][masks[tr_idx]].ravel(), minlength=n_cls).astype(np.float64)
    w = class_weights(hist, n_cls, a.class_weight, stuff_idx)
    cw = torch.tensor(w, dtype=torch.float32, device=DEV)

    net = UNet(n_cls, base=a.base).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True)
    dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
    dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)

    def evaluate(loader):
        net.eval(); ious = []; dices = []; pres = []
        with torch.no_grad():
            for x, y, v in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy(); vv = v.numpy()
                for a_, b_, v_ in zip(p, g, vv):
                    # --ignore-stuff 时把 stuff 像素从有效区里扣掉，
                    # 否则模型在 stuff 区的任何预测都会被算成该类的 False Positive
                    v_eval = v_ if stuff_idx is None else (v_ & (b_ != stuff_idx))
                    i_, d_, pr = iou_table(a_, b_, n_cls, valid=v_eval)
                    ious.append(i_); dices.append(d_); pres.append(pr)
        iou = np.nanmean(np.stack(ious), 0)
        dice = np.nanmean(np.stack(dices), 0)      # 用 nanmean，空类不参与
        pres = np.any(np.stack(pres), 0)
        if stuff_idx is not None:
            pres[stuff_idx] = False
        return iou, dice, pres

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, v in dl:
            x = x.to(DEV); y = y.to(DEV); v = v.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                t = masked_targets(y, v, stuff_idx)
                loss = F.cross_entropy(o, t, weight=cw, ignore_index=-1)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        iou, dice, pres = evaluate(dlv)
        # 选模指标与 val_mIoU_present 同口径：只对 GT 中存在的类求均值
        m = float(np.nanmean([iou[c] for c in range(1, n_cls) if pres[c]])) if pres[1:].any() else 0.0
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_mIoU": m})
        if m > best:
            best = m; torch.save({"model": net.state_dict()}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_mIoU=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), m, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "seg", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "class_weight": a.class_weight, "ignore_stuff": bool(a.ignore_stuff),
           "classes": classes, "best_val_mIoU": best, "epochs": a.epochs,
           "split_plates": rsdata.split_plates(coco, a.split, seed=a.split_seed),
           "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        iou, dice, pres = evaluate(loader)
        res[nm] = {classes[c - 1]: {"IoU": (None if np.isnan(iou[c]) else round(float(iou[c]), 4)),
                                    "Dice": (None if np.isnan(dice[c]) else round(float(dice[c]), 4)),
                                    "present_in_gt": bool(pres[c])}
                   for c in range(1, n_cls)}
        res[nm + "_mIoU_present"] = round(float(np.nanmean(
            [iou[c] for c in range(1, n_cls) if pres[c]])), 4)
    return res


def train_boundary(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, seed=a.split_seed)
    # 边界直接从逐类栈取，不再经过单通道
    blabs = multi[:, names.index("shell_boundary")].astype(np.uint8)

    tr = SegDS(imgs, blabs, masks, ids, set(sp["train"]), augment=True)
    va = SegDS(imgs, blabs, masks, ids, set(sp["val"]))
    te = SegDS(imgs, blabs, masks, ids, set(sp["test"]))

    net = UNet(2, base=a.base).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True)
    dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
    dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)
    pos_w = torch.tensor([1.0, 3.0], device=DEV)

    def evaluate(loader):
        net.eval(); ds = []; f1s = []; ps = []; rs = []; f1s2 = []
        with torch.no_grad():
            for x, y, v in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8); vv = v.numpy()
                for a_, b_, v_ in zip(p, g, vv):
                    if b_.sum() == 0: continue
                    # Dice 也必须用同一个有效区，否则与 boundary_f1 口径不一致
                    pa = np.where(v_, a_, 0); ga = np.where(v_, b_, 0)
                    inter = np.logical_and(pa > 0, ga > 0).sum()
                    ds.append(2.0 * inter / max(1, (pa > 0).sum() + (ga > 0).sum()))
                    f, pr, rc = boundary_f1(a_, b_, 1, valid=v_); f1s.append(f); ps.append(pr); rs.append(rc)
                    f1s2.append(boundary_f1(a_, b_, 2, valid=v_)[0])
        return (float(np.mean(ds)) if ds else 0.0, float(np.mean(f1s)) if f1s else 0.0,
                float(np.mean(ps)) if ps else 0.0, float(np.mean(rs)) if rs else 0.0,
                float(np.mean(f1s2)) if f1s2 else 0.0)

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, v in dl:
            x = x.to(DEV); y = y.to(DEV); v = v.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                t = masked_targets(y, v)
                loss = F.cross_entropy(o, t, weight=pos_w, ignore_index=-1)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        d, f, _, _, f2 = evaluate(dlv)
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_dice": d,
                         "val_bF1_tol1": f, "val_bF1_tol2": f2})
        if f > best:
            best = f; torch.save({"model": net.state_dict()}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_Dice=%.4f bF1(tol1)=%.4f bF1(tol2)=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), d, f, f2, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "boundary", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "best_val_bF1_tol1": best, "epochs": a.epochs, "primary_metric": "boundary_F1_tol1",
           "split_plates": rsdata.split_plates(coco, a.split, seed=a.split_seed), "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        d, f, p, r, f2 = evaluate(loader)
        res[nm] = {"boundary_F1_tol1": round(f, 4), "boundary_F1_tol2": round(f2, 4),
                   "Dice": round(d, 4), "precision": round(p, 4), "recall": round(r, 4)}
    return res


def train_attr(a, seed):
    coco = rsdata.load_coco()
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    rows = rsdata.attributes(coco)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, seed=a.split_seed)
    ev = rsdata.evaluable_attributes(coco, sp["train"])
    tasks = {}
    for t in ev:
        # 词表**只从 train 建**，否则只出现在 test 的取值会进分类头（词表泄漏）
        tr_rows = [rows[i] for i, v in enumerate(ids) if v in set(sp["train"])]
        vals = sorted({str(r[t]) for r in tr_rows if r[t] is not None})
        if len(vals) < 2: continue
        tasks[t] = {"vals": vals, "map": {v: i for i, v in enumerate(vals)}}
    if not tasks:
        return {"task": "attr", "split": a.split, "seed": seed, "error": "no evaluable attribute"}
    tr = AttrDS(imgs, masks, ids, set(sp["train"]), rows, tasks, augment=True)
    va = AttrDS(imgs, masks, ids, set(sp["val"]), rows, tasks)
    te = AttrDS(imgs, masks, ids, set(sp["test"]), rows, tasks)

    net = AttrNet({k: len(v["vals"]) for k, v in tasks.items()}, width=a.base).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True)
    dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
    dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)

    def evaluate(loader):
        net.eval(); out = {t: ([], []) for t in tasks}
        with torch.no_grad():
            for x, y, v in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                for t in tasks:
                    p = o[t].argmax(1).cpu().numpy(); g = y[t].numpy(); m = g >= 0
                    out[t][0].extend(p[m].tolist()); out[t][1].extend(g[m].tolist())
        r = {}
        for t in tasks:
            p = np.array(out[t][0]); g = np.array(out[t][1])
            if len(g) == 0:
                r[t] = {"acc": None, "macroF1": None, "n": 0}
                continue
            acc = float((p == g).mean())
            f1s = []
            for c in range(len(tasks[t]["vals"])):
                tp = ((p == c) & (g == c)).sum()
                fp = ((p == c) & (g != c)).sum(); fn = ((p != c) & (g == c)).sum()
                f1s.append(2 * tp / max(1, 2 * tp + fp + fn))
            r[t] = {"acc": round(acc, 4), "macroF1": round(float(np.mean(f1s)), 4), "n": int(len(g))}
        return r

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, v in dl:
            x = x.to(DEV); y = {k: v_.to(DEV) for k, v_ in y.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                parts = [F.cross_entropy(o[t], y[t], ignore_index=-1)
                         for t in tasks if (y[t] >= 0).any()]
                if not parts:
                    continue
                loss = sum(parts) / len(parts)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        r = evaluate(dlv)
        vals = [r[t]["macroF1"] for t in tasks if r[t]["macroF1"] is not None]
        m = float(np.mean(vals)) if vals else 0.0
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_macroF1": m})
        if m > best:
            best = m; torch.save({"model": net.state_dict(), "tasks": tasks}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_macroF1=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), m, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    degen = {"val": rsdata.attribute_degenerate(coco, sp["val"]),
             "test": rsdata.attribute_degenerate(coco, sp["test"])}
    res = {"task": "attr", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "best_val_macroF1": best, "epochs": a.epochs,
           "evaluable_attributes": ev, "degenerate": degen,
           "task_values": {k: v["vals"] for k, v in tasks.items()}, "history": hist_out,
           "val": evaluate(dlv), "test": evaluate(dlt)}
    return res


def class_weights(hist, n_cls, mode, stuff_idx=None):
    """类别权重。

    none   : 全 1（真正的「不加权」；背景也 1，不搞 w[0]=0.05 那套隐式加权）
    median : median-frequency balancing
    sqrt   : 1/sqrt(freq)，v2 实测最好
    """
    if mode == "none":
        w = np.ones(n_cls)
    else:
        freq = hist / max(1, hist.sum())
        if mode == "median":
            med = np.median(freq[freq > 0])
            w = np.where(freq > 0, med / np.maximum(freq, 1e-9), 0.0)
            w = np.clip(w, 0.05, 10.0)
        elif mode == "sqrt":
            w = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-9)), 0.0)
            w = w / max(1e-9, w[freq > 0].mean())
            w = np.clip(w, 0.05, 10.0)
        else:
            raise ValueError(mode)
    if stuff_idx is not None:
        w[stuff_idx] = 0.0
    return w / max(1e-9, w.sum()) * n_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["seg", "boundary", "attr"])
    ap.add_argument("--split", default="plateheldout",
                    choices=["literature", "plateheldout", "indomain", "specimen"])
    ap.add_argument("--seeds", default="0", help="训练随机种子，逗号分隔")
    ap.add_argument("--split-seed", type=int, default=20261223,
                    help="划分种子（与训练种子独立；默认与 README/diag.py 一致）")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--class-weight", default="none", choices=["none", "median", "sqrt"])
    ap.add_argument("--ignore-stuff", action="store_true",
                    help="把 ignore_region 从 loss 与指标里 mask 掉")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    base_ckpt = a.ckpt or a.out.replace(".json", "")
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        a.ckpt = "%s_s%d.pt" % (base_ckpt, sd)      # 每次从 base 重新拼，不雪球
        t0 = time.time()
        fn = {"seg": train_seg, "boundary": train_boundary, "attr": train_attr}[a.task]
        r = fn(a, sd)
        r["seconds"] = round(time.time() - t0, 1)
        runs.append(r)
        print("  [seed %d] %.1fs" % (sd, r["seconds"]), flush=True)

    agg = {"task": a.task, "split": a.split, "seeds": seeds, "split_seed": a.split_seed,
           "epochs": a.epochs, "class_weight": a.class_weight,
           "ignore_stuff": bool(a.ignore_stuff), "runs": runs}
    def ms(vals):
        v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4),
                "n": len(v)} if v else None
    if a.task == "seg":
        agg["val_mIoU"] = ms([r.get("val_mIoU_present") for r in runs])
        agg["test_mIoU"] = ms([r.get("test_mIoU_present") for r in runs])
    elif a.task == "boundary":
        agg["val_bF1_tol1"] = ms([r["val"]["boundary_F1_tol1"] for r in runs])
        agg["test_bF1_tol1"] = ms([r["test"]["boundary_F1_tol1"] for r in runs])
        agg["val_bF1_tol2"] = ms([r["val"]["boundary_F1_tol2"] for r in runs])
        agg["test_bF1_tol2"] = ms([r["test"]["boundary_F1_tol2"] for r in runs])
    else:
        agg["val_macroF1"] = ms([r.get("best_val_macroF1") for r in runs])
        agg["test_macroF1"] = ms([
            float(np.mean([v["macroF1"] for v in r["test"].values()
                           if v["macroF1"] is not None])) for r in runs
            if "test" in r and any(v["macroF1"] is not None for v in r["test"].values())])
    json.dump(agg, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  == %s/%s seeds=%s split_seed=%d ==" % (a.task, a.split, seeds, a.split_seed))
    for k in ("val_mIoU", "test_mIoU", "val_bF1_tol1", "test_bF1_tol1",
              "val_bF1_tol2", "test_bF1_tol2", "val_macroF1", "test_macroF1"):
        if k in agg and agg[k]:
            print("     %-14s %.4f ± %.4f" % (k, agg[k]["mean"], agg[k]["std"]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

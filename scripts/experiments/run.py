# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验主程序（v3）。

    python run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 60
    python run.py --task boundary --split specimen --seeds 0,1,2 --epochs 60
    python run.py --task attr --split specimen --seeds 0,1,2 --epochs 60

task:
  seg      逐像素多类语义分割（面板内单标本，实例数恒为 1）
  boundary 二值边界检测（shell_boundary），**主指标 = 容差边界 F1（tol=1）**
  attr     图像级属性多任务分类（只用「在 train 内有方差」的属性）

split:
  literature   按文献隔离（dataset/splits.json）
  plateheldout 在 xy2022 内部按图版整体留出（防「同一图版成像风格」泄漏）
  specimen     在 xy2022 内部按标本号分组留出（防「同一标本多图」泄漏）

v3 相对 v2 的修复（回应代码评审）:
  * **letterbox 补零区进 loss / 指标** —— 现在用 mask 排除，否则黑边会拉高背景 IoU、
    并在边界任务里制造伪边缘。
  * **ignore_region 可选 mask**（--ignore-stuff）—— 默认仍当普通类，
    但可以用开关把它从 loss 与指标里剔除，避免 stuff 类主导 mIoU。
  * 编解码 / 指标 / 数据集统一走 common.py，不再各文件各写一份。
  * 工作目录用 Path(__file__) 定位，不再依赖 cwd。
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


def masked_targets(y, valid, ignore_idx=None):
    """把补零区（以及可选的 ignore_region）改成 -1，配合 cross_entropy(ignore_index=-1)。"""
    t = torch.where(valid, y, torch.full_like(y, -1))
    if ignore_idx is not None:
        t = torch.where(t == ignore_idx, torch.full_like(t, -1), t)
    return t


def train_seg(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    n_cls = len(names) + 1
    imgs, labs, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, "plateheldout", seed=seed)
    tr = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True)
    va = SegDS(imgs, labs, masks, ids, set(sp["val"]))
    te = SegDS(imgs, labs, masks, ids, set(sp["test"]))

    stuff_idx = names.index("ignore_region") + 1 if a.ignore_stuff else None
    hist = np.bincount(labs[[i for i, v in enumerate(ids) if v in set(sp["train"])]].ravel(),
                       minlength=n_cls).astype(np.float64)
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
                    i_, d_, pr = iou_table(a_, b_, n_cls, valid=v_)
                    ious.append(i_); dices.append(d_); pres.append(pr)
        iou = np.nanmean(np.stack(ious), 0); dice = np.mean(np.stack(dices), 0)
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
        m = float(np.nanmean(iou[1:]))
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_mIoU": m})
        if m > best:
            best = m; torch.save({"model": net.state_dict()}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_mIoU=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), m, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "seg", "split": a.split, "seed": seed, "class_weight": a.class_weight,
           "ignore_stuff": bool(a.ignore_stuff), "best_val_mIoU": best, "epochs": a.epochs,
           "split_plates": rsdata.split_plates(coco, a.split, seed=seed),
           "class_names": names, "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        iou, dice, pres = evaluate(loader)
        res[nm] = {names[c - 1]: {"IoU": (None if np.isnan(iou[c]) else round(float(iou[c]), 4)),
                                  "Dice": round(float(dice[c]), 4),
                                  "present_in_gt": bool(pres[c])}
                   for c in range(1, n_cls)}
        res[nm + "_mIoU_present"] = round(float(np.nanmean(
            [iou[c] for c in range(1, n_cls) if pres[c]])), 4)
    return res


def train_boundary(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    bidx = names.index("shell_boundary") + 1
    imgs, labs, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, "plateheldout", seed=seed)
    blabs = (labs == bidx).astype(np.uint8)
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
                    inter = np.logical_and(a_ > 0, b_ > 0).sum()
                    ds.append(2.0 * inter / max(1, (a_ > 0).sum() + b_.sum()))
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
    res = {"task": "boundary", "split": a.split, "seed": seed, "best_val_bF1_tol1": best,
           "epochs": a.epochs, "primary_metric": "boundary_F1_tol1",
           "split_plates": rsdata.split_plates(coco, a.split, seed=seed), "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        d, f, p, r, f2 = evaluate(loader)
        res[nm] = {"boundary_F1_tol1": round(f, 4), "boundary_F1_tol2": round(f2, 4),
                   "Dice": round(d, 4), "precision": round(p, 4), "recall": round(r, 4)}
    return res


def train_attr(a, seed):
    coco = rsdata.load_coco()
    imgs, labs, masks, ids = rsdata.prepare(a.size)
    rows = rsdata.attributes(coco)
    sp = rsdata.split_ids(coco, a.split, seed=seed) if a.split != "specimen" \
        else rsdata.specimen_groups(coco, "plateheldout", seed=seed)
    ev = rsdata.evaluable_attributes(coco, sp["train"])
    tasks = {}
    for t in ev:
        vals = sorted({str(r[t]) for r in rows if r[t] is not None})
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
            acc = float((p == g).mean()) if len(g) else float("nan")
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
        m = float(np.mean([r[t]["macroF1"] for t in tasks]))
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_macroF1": m})
        if m > best:
            best = m; torch.save({"model": net.state_dict(), "tasks": tasks}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_macroF1=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), m, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    # 评估前检查 val / test 是否退化成常量
    degen = {"val": rsdata.attribute_degenerate(coco, sp["val"]),
             "test": rsdata.attribute_degenerate(coco, sp["test"])}
    res = {"task": "attr", "split": a.split, "seed": seed, "best_val_macroF1": best,
           "epochs": a.epochs, "evaluable_attributes": ev, "degenerate": degen,
           "task_values": {k: v["vals"] for k, v in tasks.items()}, "history": hist_out,
           "val": evaluate(dlv), "test": evaluate(dlt)}
    return res


def class_weights(hist, n_cls, mode, stuff_idx=None):
    if mode == "none":
        w = np.ones(n_cls); w[0] = 0.05
        return w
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
    w[0] = 0.05
    if stuff_idx is not None:
        w[stuff_idx] = 0.0
    return w / max(1e-9, w.sum()) * n_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["seg", "boundary", "attr"])
    ap.add_argument("--split", default="plateheldout",
                    choices=["literature", "plateheldout", "indomain", "specimen"])
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--class-weight", default="none", choices=["none", "median", "sqrt"])
    ap.add_argument("--ignore-stuff", action="store_true",
                    help="把 ignore_region 从 loss 与指标里 mask 掉（stuff 类不参与 mIoU）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        a.ckpt = (a.ckpt or a.out.replace(".json", "")) + "_s%d.pt" % sd
        t0 = time.time()
        fn = {"seg": train_seg, "boundary": train_boundary, "attr": train_attr}[a.task]
        r = fn(a, sd)
        r["seconds"] = round(time.time() - t0, 1)
        runs.append(r)
        print("  [seed %d] %.1fs" % (sd, r["seconds"]), flush=True)

    agg = {"task": a.task, "split": a.split, "seeds": seeds, "epochs": a.epochs,
           "class_weight": a.class_weight, "ignore_stuff": bool(a.ignore_stuff), "runs": runs}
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
            float(np.mean([v["macroF1"] for v in r["test"].values()])) for r in runs
            if "test" in r])
    json.dump(agg, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  == %s/%s seeds=%s ==" % (a.task, a.split, seeds))
    for k in ("val_mIoU", "test_mIoU", "val_bF1_tol1", "test_bF1_tol1",
              "val_bF1_tol2", "test_bF1_tol2", "val_macroF1", "test_macroF1"):
        if k in agg and agg[k]:
            print("     %-14s %.4f ± %.4f" % (k, agg[k]["mean"], agg[k]["std"]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

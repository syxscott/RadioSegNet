# -*- coding: utf-8 -*-
"""RadioSegNet 基线实验主程序（v2）。

    python run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 60
    python run.py --task boundary --split literature --epochs 60
    python run.py --task attr --split plateheldout --epochs 60

task:
  seg      逐像素多类语义分割（面板内单标本，实例数恒为 1）
  boundary 二值边界检测（shell_boundary），**主指标 = 容差边界 F1**，Dice 仅作参考
  attr     图像级属性多任务分类（只用「在每个来源内都有方差」的属性）

split:
  literature   按文献隔离（dataset/splits.json）
  plateheldout 在 xy2022 内部按图版整体留出（同图版不跨 split）
  specimen     在 xy2022 内部按**标本号**分组留出（同标本不跨 split，最严格）

v2 相对 v1 的修复:
  * 多种子（--seeds），结果给 mean±std，不再只有单点数字
  * 类别加权可选 none/median/sqrt（v1 写死 median，实测负收益）
  * letterbox 而非拉伸（在 rsdata.prepare 里）
  * 边界主指标改为容差 F1
  * 属性任务自动过滤批内常量属性
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import rsdata
from rsmodel import UNet, AttrNet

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


class AttrDS(Dataset):
    def __init__(self, imgs, ids, keep, rows, tasks, augment=False):
        self.imgs = imgs; self.ids = ids; self.rows = rows
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.tasks = tasks; self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]; r = self.rows[i]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        if self.augment:
            if random.random() < 0.5: x = torch.flip(x, [2])
            if random.random() < 0.5: x = torch.flip(x, [1])
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
        y = {t: torch.tensor(self.tasks[t]["map"].get(r[t], -1), dtype=torch.long)
             for t in self.tasks}
        return x, y


def iou_table(pred, gt, n_cls):
    inter = np.zeros(n_cls); union = np.zeros(n_cls); dice_d = np.zeros(n_cls)
    p = pred.ravel(); g = gt.ravel()
    for c in range(n_cls):
        pm = p == c; gm = g == c
        i = np.logical_and(pm, gm).sum(); u = np.logical_or(pm, gm).sum()
        inter[c] = i; union[c] = u; dice_d[c] = 2.0 * i / max(1, pm.sum() + gm.sum())
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
    present = np.array([np.any(gt == c) for c in range(n_cls)])
    return iou, dice_d, present


def boundary_f1(pred_bin, gt_bin, tol=2):
    import cv2
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    gd = cv2.dilate(gt_bin, k); pd = cv2.dilate(pred_bin, k)
    tp = np.logical_and(pred_bin > 0, gd > 0).sum()
    fp = np.logical_and(pred_bin > 0, gd == 0).sum()
    fn = np.logical_and(gt_bin > 0, pd == 0).sum()
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return 2 * prec * rec / max(1e-9, prec + rec), prec, rec


def class_weights(hist, n_cls, mode):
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
        w = w / w[freq > 0].mean()
        w = np.clip(w, 0.05, 10.0)
    else:
        raise ValueError(mode)
    w[0] = 0.05
    return w / w.sum() * n_cls


def make_split(coco, mode, seed):
    if mode == "specimen":
        return rsdata.specimen_groups(coco, "plateheldout", seed=seed)
    return rsdata.split_ids(coco, mode, seed=seed)


def train_seg(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    n_cls = len(names) + 1
    imgs, labs, ids = rsdata.prepare(a.size)
    sp = make_split(coco, a.split, seed)
    tr = SegDS(imgs, labs, ids, set(sp["train"]), augment=True)
    va = SegDS(imgs, labs, ids, set(sp["val"])); te = SegDS(imgs, labs, ids, set(sp["test"]))

    hist = np.bincount(labs[[i for i, v in enumerate(ids) if v in set(sp["train"])]].ravel(),
                       minlength=n_cls).astype(np.float64)
    w = class_weights(hist, n_cls, a.class_weight)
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
            for x, y in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy()
                for a_, b_ in zip(p, g):
                    i_, d_, pr = iou_table(a_, b_, n_cls)
                    ious.append(i_); dices.append(d_); pres.append(pr)
        iou = np.nanmean(np.stack(ious), 0); dice = np.mean(np.stack(dices), 0)
        pres = np.any(np.stack(pres), 0)
        return iou, dice, pres

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y in dl:
            x = x.to(DEV); y = y.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x); loss = F.cross_entropy(o, y, weight=cw)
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
           "best_val_mIoU": best, "epochs": a.epochs,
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
    imgs, labs, ids = rsdata.prepare(a.size)
    sp = make_split(coco, a.split, seed)
    blabs = (labs == bidx).astype(np.uint8)
    tr = SegDS(imgs, blabs, ids, set(sp["train"]), augment=True)
    va = SegDS(imgs, blabs, ids, set(sp["val"])); te = SegDS(imgs, blabs, ids, set(sp["test"]))

    net = UNet(2, base=a.base).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    persistent_workers=True)
    dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
    dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)
    pos_w = torch.tensor([1.0, 3.0], device=DEV)

    def evaluate(loader, tol=2):
        net.eval(); ds = []; f1s = []; ps = []; rs = []
        f1s1 = []
        with torch.no_grad():
            for x, y in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8)
                for a_, b_ in zip(p, g):
                    if b_.sum() == 0: continue
                    inter = np.logical_and(a_ > 0, b_ > 0).sum()
                    ds.append(2.0 * inter / max(1, (a_ > 0).sum() + b_.sum()))
                    f, pr, rc = boundary_f1(a_, b_, tol); f1s.append(f); ps.append(pr); rs.append(rc)
                    f1s1.append(boundary_f1(a_, b_, 1))
        return (float(np.mean(ds)) if ds else 0.0, float(np.mean(f1s)) if f1s else 0.0,
                float(np.mean(ps)) if ps else 0.0, float(np.mean(rs)) if rs else 0.0,
                float(np.mean(f1s1)) if f1s1 else 0.0)

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y in dl:
            x = x.to(DEV); y = y.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x); loss = F.cross_entropy(o, y, weight=pos_w)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        d, f, _, _, f1 = evaluate(dlv)
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_dice": d,
                         "val_bF1": f, "val_bF1_tol1": f1})
        if f1 > best:
            best = f1; torch.save({"model": net.state_dict()}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_Dice=%.4f bF1(tol2)=%.4f bF1(tol1)=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), d, f, f1, time.time() - t0), flush=True)
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "boundary", "split": a.split, "seed": seed, "best_val_bF1_tol1": best,
           "epochs": a.epochs, "primary_metric": "boundary_F1_tol1",
           "split_plates": rsdata.split_plates(coco, a.split, seed=seed), "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        d, f, p, r, f1 = evaluate(loader)
        res[nm] = {"boundary_F1_tol1": round(f1, 4), "boundary_F1_tol2": round(f, 4),
                   "Dice": round(d, 4), "precision": round(p, 4), "recall": round(r, 4)}
    return res


def train_attr(a, seed):
    coco = rsdata.load_coco()
    imgs, labs, ids = rsdata.prepare(a.size)
    rows = rsdata.attributes(coco)
    sp = make_split(coco, a.split, seed)
    ev = rsdata.evaluable_attributes(coco, sp["train"])
    tasks = {}
    for t in ev:
        vals = sorted({str(r[t]) for r in rows if r[t] is not None})
        if len(vals) < 2: continue
        tasks[t] = {"vals": vals, "map": {v: i for i, v in enumerate(vals)}}
    if not tasks:
        return {"task": "attr", "split": a.split, "seed": seed, "error": "no evaluable attribute"}
    tr = AttrDS(imgs, ids, set(sp["train"]), rows, tasks, augment=True)
    va = AttrDS(imgs, ids, set(sp["val"]), rows, tasks)
    te = AttrDS(imgs, ids, set(sp["test"]), rows, tasks)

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
            for x, y in loader:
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
        for x, y in dl:
            x = x.to(DEV); y = {k: v.to(DEV) for k, v in y.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                # 属性为 None 时目标是 -1，必须 ignore_index=-1，否则 CUDA 断言失败。
                # 若某个属性整批都是 -1，cross_entropy 会返回 nan，跳过该属性。
                parts = []
                for t in tasks:
                    if (y[t] >= 0).any():
                        parts.append(F.cross_entropy(o[t], y[t], ignore_index=-1))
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
    res = {"task": "attr", "split": a.split, "seed": seed, "best_val_macroF1": best,
           "epochs": a.epochs, "evaluable_attributes": ev,
           "task_values": {k: v["vals"] for k, v in tasks.items()}, "history": hist_out,
           "val": evaluate(dlv), "test": evaluate(dlt)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=["seg", "boundary", "attr"])
    ap.add_argument("--split", default="plateheldout",
                    choices=["literature", "plateheldout", "indomain", "specimen"])
    ap.add_argument("--seeds", default="0", help="逗号分隔，多个种子给 mean±std")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--class-weight", default="none", choices=["none", "median", "sqrt"])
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

    # 聚合 mean±std
    agg = {"task": a.task, "split": a.split, "seeds": seeds, "epochs": a.epochs,
           "class_weight": a.class_weight, "runs": runs}
    def ms(vals):
        v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4),
                "n": len(v)} if v else None
    if a.task == "seg":
        agg["val_mIoU"] = ms([r.get("val_mIoU_present") for r in runs])
        agg["test_mIoU"] = ms([r.get("test_mIoU_present") for r in runs])
    elif a.task == "boundary":
        agg["val_bF1"] = ms([r["val"]["boundary_F1_tol2"] for r in runs])
        agg["test_bF1"] = ms([r["test"]["boundary_F1_tol2"] for r in runs])
        agg["val_Dice"] = ms([r["val"]["Dice"] for r in runs])
        agg["test_Dice"] = ms([r["test"]["Dice"] for r in runs])
    else:
        agg["val_macroF1"] = ms([r.get("best_val_macroF1") for r in runs])
        agg["test_macroF1"] = ms([
            float(np.mean([v["macroF1"] for v in r["test"].values()])) for r in runs
            if "test" in r])
    json.dump(agg, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("  == %s/%s seeds=%s ==" % (a.task, a.split, seeds))
    for k in ("val_mIoU", "test_mIoU", "val_bF1", "test_bF1", "val_Dice", "test_Dice",
              "val_macroF1", "test_macroF1"):
        if k in agg and agg[k]:
            print("     %-14s %.4f ± %.4f" % (k, agg[k]["mean"], agg[k]["std"]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

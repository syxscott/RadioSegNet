# -*- coding: utf-8 -*-
"""按 task_group 拆头的多任务分割实验。

    python run_mt.py --split plateheldout --seeds 0,1,2 --epochs 40

头划分（与 annotations.json 的 categories[].task_group 一致）:
  core     shell / apical_portion / ventral_wing / dorsal_wing / spine / aperture
  zone     pseudothorax / posterior_waist / pseudoabdomen / basal_skirt
  line     transverse_band / constriction / caveal_rib
  region   pore / surface_hollow
  boundary shell_boundary
  stuff    ignore_region

每个头独立 softmax，互不抢梯度。评估按头给 IoU，再汇总。
"""
import os, io, json, time, argparse, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import rsdata
from rsmodel import MultiHeadUNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"

HEADS = {
    "core": ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture"],
    "zone": ["pseudothorax", "posterior_waist", "pseudoabdomen", "basal_skirt"],
    "line": ["transverse_band", "constriction", "caveal_rib"],
    "region": ["pore", "surface_hollow"],
    "boundary": ["shell_boundary"],
    "stuff": ["ignore_region"],
}


def head_label_maps(labs, names):
    """把 1..17 的全局标签图转成每个头的 1..k 标签图（0=背景）。"""
    idx = {n: i + 1 for i, n in enumerate(names)}
    out = {}
    for h, classes in HEADS.items():
        m = np.zeros_like(labs)
        for k, cname in enumerate(classes, 1):
            m[labs == idx[cname]] = k
        out[h] = m
    return out


class MTDataset(Dataset):
    def __init__(self, imgs, head_labs, ids, keep, augment=False):
        self.imgs = imgs; self.hl = head_labs; self.ids = ids
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        y = {h: torch.from_numpy(self.hl[h][i]).long() for h in self.hl}
        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, [2]); y = {h: torch.flip(v, [1]) for h, v in y.items()}
            if random.random() < 0.5:
                x = torch.flip(x, [1]); y = {h: torch.flip(v, [0]) for h, v in y.items()}
            if random.random() < 0.5:
                k_ = random.choice([1, 2, 3])
                x = torch.rot90(x, k_, [1, 2])
                y = {h: torch.rot90(v, k_, [0, 1]) for h, v in y.items()}
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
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


def boundary_f1(pred_bin, gt_bin, tol):
    import cv2
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    gd = cv2.dilate(gt_bin, k); pd = cv2.dilate(pred_bin, k)
    tp = np.logical_and(pred_bin > 0, gd > 0).sum()
    fp = np.logical_and(pred_bin > 0, gd == 0).sum()
    fn = np.logical_and(gt_bin > 0, pd == 0).sum()
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return 2 * prec * rec / max(1e-9, prec + rec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="plateheldout")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, labs, ids = rsdata.prepare(a.size)
    hl = head_label_maps(labs, names)
    heads = {h: len(v) + 1 for h, v in HEADS.items()}

    seeds = [int(s) for s in a.seeds.split(",")]
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        sp = rsdata.split_ids(coco, a.split, seed=sd) if a.split != "specimen" \
            else rsdata.specimen_groups(coco, "plateheldout", seed=sd)
        tr = MTDataset(imgs, hl, ids, set(sp["train"]), augment=True)
        va = MTDataset(imgs, hl, ids, set(sp["val"]))
        te = MTDataset(imgs, hl, ids, set(sp["test"]))
        dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                        persistent_workers=True)
        dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
        dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)

        # 每个头的类别权重（sqrt 加权，v2 实测最好）
        cw = {}
        for h in heads:
            hist = np.bincount(hl[h][[i for i, v in enumerate(ids) if v in set(sp["train"])]].ravel(),
                               minlength=heads[h]).astype(np.float64)
            freq = hist / max(1, hist.sum())
            w = np.where(freq > 0, 1.0 / np.sqrt(np.maximum(freq, 1e-9)), 0.0)
            w = w / max(1e-9, w[freq > 0].mean())
            w = np.clip(w, 0.05, 10.0); w[0] = 0.05
            cw[h] = torch.tensor(w / w.sum() * heads[h], dtype=torch.float32, device=DEV)

        net = MultiHeadUNet(heads, base=a.base).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

        def evaluate(loader, tol=1):
            net.eval(); acc = {h: [] for h in heads}; bf = []
            with torch.no_grad():
                for x, y in loader:
                    x = x.to(DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                        o = net(x)
                    for h in heads:
                        p = o[h].float().argmax(1).cpu().numpy(); g = y[h].numpy()
                        for a_, b_ in zip(p, g):
                            acc[h].append(iou_table(a_, b_, heads[h]))
                    if "boundary" in heads:
                        pb = (o["boundary"].float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                        gb = y["boundary"].numpy().astype(np.uint8)
                        for a_, b_ in zip(pb, gb):
                            if b_.sum() > 0:
                                bf.append(boundary_f1(a_, b_, tol))
            res = {}
            for h in heads:
                arr = np.array(acc[h], dtype=np.float64)
                if arr.ndim != 3:          # 该头一个 batch 都没跑到时跳过，不要崩
                    continue
                iou = np.nanmean(arr[:, :, 0], 0); dice = np.nanmean(arr[:, :, 1], 0)
                pres = ~np.isnan(iou)
                res[h] = {"mIoU": round(float(np.nanmean(iou[pres])), 4) if pres.any() else 0.0,
                          "per_class": {HEADS[h][c - 1]: (None if c >= len(iou) or np.isnan(iou[c])
                                                          else round(float(iou[c]), 4))
                                        for c in range(1, min(heads[h], len(iou)))}}
            res["boundary_F1_tol%d" % tol] = round(float(np.mean(bf)), 4) if bf else 0.0
            return res

        best = -1.0; hist_out = []
        ckpt = a.out.replace(".json", "_s%d.pt" % sd)
        for ep in range(1, a.epochs + 1):
            net.train(); tot = 0.0; nb = 0; t0 = time.time()
            for x, y in dl:
                x = x.to(DEV); y = {h: v.to(DEV) for h, v in y.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    loss = sum(F.cross_entropy(o[h], y[h], weight=cw[h]) for h in heads) / len(heads)
                loss.backward(); opt.step()
                tot += loss.item(); nb += 1
            sched.step()
            r = evaluate(dlv)
            m = float(np.mean([r[h]["mIoU"] for h in heads]))
            hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_mIoU": m})
            if m > best:
                best = m; torch.save({"model": net.state_dict()}, ckpt)
            if ep % 10 == 0 or ep == 1 or ep == a.epochs:
                print("  ep%3d loss=%.4f val_mIoU=%.4f (%.1fs)" % (
                    ep, tot / max(1, nb), m, time.time() - t0), flush=True)
        ck = torch.load(ckpt, map_location=DEV); net.load_state_dict(ck["model"])
        runs.append({"seed": sd, "best_val_mIoU": best, "val": evaluate(dlv), "test": evaluate(dlt),
                     "history": hist_out})
        print("  [seed %d] val=%.4f test=%.4f" % (
            sd, runs[-1]["val"]["mIoU"] if "mIoU" in runs[-1]["val"] else best,
            runs[-1]["test"]["mIoU"] if "mIoU" in runs[-1]["test"] else 0), flush=True)

    def agg(key, field):
        v = [r[key][field] for r in runs if field in r.get(key, {})]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "n": len(v)} if v else None

    def agg_head(key, h):
        # r[key][h] 是 {"mIoU":..., "per_class":{...}}，要取 mIoU
        v = [r[key][h]["mIoU"] for r in runs if h in r.get(key, {})]
        return {"mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v)), 4), "n": len(v)} if v else None

    out = {"task": "multitask", "split": a.split, "seeds": seeds, "epochs": a.epochs,
           "heads": heads, "runs": runs,
           "val_mIoU": agg("val", "mIoU"), "test_mIoU": agg("test", "mIoU"),
           "val_bF1_tol1": agg("val", "boundary_F1_tol1"),
           "test_bF1_tol1": agg("test", "boundary_F1_tol1"),
           "per_head_val": {h: agg_head("val", h) for h in heads},
           "per_head_test": {h: agg_head("test", h) for h in heads}}
    json.dump(out, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("== multitask/%s seeds=%s ==" % (a.split, seeds))
    for k in ("val_mIoU", "test_mIoU", "val_bF1_tol1", "test_bF1_tol1"):
        if out[k]:
            print("   %-14s %.4f ± %.4f" % (k, out[k]["mean"], out[k]["std"]))
    print("   per-head val:", {h: (out["per_head_val"][h] or {}).get("mean") for h in heads})
    print("   -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

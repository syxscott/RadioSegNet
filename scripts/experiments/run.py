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
import os, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import rsdata
from common import (SegDS, AttrDS, boundary_f1, IoUAccumulator,
                    macro_f1, class_weights, mean_std, atomic_write_json)
from rsmodel import UNet, AttrNet

DEV = "cuda" if torch.cuda.is_available() else "cpu"

from common import seg_label_map


def train_seg(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed, dedup=not a.no_dedup) \
        if a.split != "specimen" else rsdata.specimen_groups(coco, seed=a.split_seed)
    # --ignore-stuff 的语义：ignore_region **既不当类、也不当背景**，
    # 而是从 valid 掩膜里整块扣掉（否则它会被当成背景负样本，逼模型把邻标本判成非壳体）。
    # **注意**：不能把扣掉后的掩膜传给 SegDS 当 pad 用 —— 那会把输入图像涂黑（GT 泄漏）。
    include_stuff = not a.ignore_stuff
    labs = np.stack([seg_label_map(multi[i], names, include_stuff)[0]
                     for i in range(len(ids))])
    classes = seg_label_map(multi[0], names, include_stuff)[1]
    n_cls = len(classes) + 1
    exclude = multi[:, names.index("ignore_region")] if a.ignore_stuff else None

    tr = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True, exclude=exclude)
    va = SegDS(imgs, labs, masks, ids, set(sp["val"]), exclude=exclude)
    te = SegDS(imgs, labs, masks, ids, set(sp["test"]), exclude=exclude)

    # 类别权重直方图必须用**最终的有效区**：
    #   * masks 过滤补零区（32.8% 黑边会拉偏 freq）；
    #   * --ignore-stuff 时 ignore_region 在 labs 里是 0，不扣掉就会把它算成背景，
    #     背景频次被抬高、前景权重被压低（v5 的 bug）。
    tr_idx = [i for i, v in enumerate(ids) if v in set(sp["train"])]
    valid_tr = masks[tr_idx] if exclude is None else (masks[tr_idx] & ~exclude[tr_idx])
    hist = np.bincount(labs[tr_idx][valid_tr].ravel(), minlength=n_cls).astype(np.float64)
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
        net.eval()
        acc = IoUAccumulator(n_cls)      # 全数据集像素级累计，不是逐图均值
        with torch.no_grad():
            for x, y, pad, valid in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = o.float().argmax(1).cpu().numpy(); g = y.numpy(); vv = valid.numpy()
                for a_, b_, v_ in zip(p, g, vv):
                    acc.add(a_, b_, v_)
        iou, dice, pres = acc.result()
        return iou, dice, pres

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, pad, valid in dl:
            x = x.to(DEV); y = y.to(DEV); valid = valid.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                t = torch.where(valid, y, torch.full_like(y, -1))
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
    # v6：epochs=0 或所有 epoch 指标都是 nan 时不会写 checkpoint；旧版无条件
    # torch.load 会 FileNotFoundError，或读到上一次运行残留的旧权重（静默错评）
    if not os.path.exists(a.ckpt):
        raise RuntimeError("未生成 checkpoint %s（epochs=%d, best=%s）——"
                           "检查 --epochs 或验证指标是否全为 nan" % (a.ckpt, a.epochs, best))
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "seg", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "dataset_sha": rsdata.dataset_sha(),
           "class_weight": a.class_weight, "ignore_stuff": bool(a.ignore_stuff),
           "classes": classes, "best_val_mIoU": best, "epochs": a.epochs,
           "split_plates": rsdata.split_plates(coco, a.split, seed=a.split_seed,
                                                dedup=not a.no_dedup),
           "dedup": not a.no_dedup, "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        iou, dice, pres = evaluate(loader)
        res[nm] = {classes[c - 1]: {"IoU": (None if np.isnan(iou[c]) else round(float(iou[c]), 4)),
                                    "Dice": (None if np.isnan(dice[c]) else round(float(dice[c]), 4)),
                                    "present_in_gt": bool(pres[c])}
                   for c in range(1, n_cls)}
        # 空集保护：全空时 np.nanmean([]) 会写出非标准 NaN 到 JSON
        _pi = [c for c in range(1, n_cls) if pres[c]]
        res[nm + "_mIoU_present"] = (round(float(np.nanmean([iou[c] for c in _pi])), 4)
                                     if _pi else 0.0)
    return res


def train_boundary(a, seed):
    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed, dedup=not a.no_dedup) \
        if a.split != "specimen" else rsdata.specimen_groups(coco, seed=a.split_seed)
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
            for x, y, pad, valid in loader:
                x = x.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                p = (o.float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                g = y.numpy().astype(np.uint8); vv = valid.numpy()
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
        for x, y, pad, valid in dl:
            x = x.to(DEV); y = y.to(DEV); valid = valid.to(DEV)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x)
                t = torch.where(valid, y, torch.full_like(y, -1))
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
    if not os.path.exists(a.ckpt):
        raise RuntimeError("未生成 checkpoint %s（epochs=%d, best=%s）" % (a.ckpt, a.epochs, best))
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    res = {"task": "boundary", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "dataset_sha": rsdata.dataset_sha(),
           "best_val_bF1_tol1": best, "epochs": a.epochs, "primary_metric": "boundary_F1_tol1",
           "split_plates": rsdata.split_plates(coco, a.split, seed=a.split_seed,
                                                dedup=not a.no_dedup),
           "dedup": not a.no_dedup, "history": hist_out}
    for nm, loader in (("val", dlv), ("test", dlt)):
        d, f, p, r, f2 = evaluate(loader)
        res[nm] = {"boundary_F1_tol1": round(f, 4), "boundary_F1_tol2": round(f2, 4),
                   "Dice": round(d, 4), "precision": round(p, 4), "recall": round(r, 4)}
    return res


def train_attr(a, seed):
    coco = rsdata.load_coco()
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    rows = rsdata.attributes(coco)
    sp = rsdata.split_ids(coco, a.split, seed=a.split_seed, dedup=not a.no_dedup) \
        if a.split != "specimen" else rsdata.specimen_groups(coco, seed=a.split_seed)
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
    # 在 val / test 内退化成常量的属性：只有模型也从不预测其它类时 macroF1 才 = 1.0；
    # 一旦误报其它类，该类 recall 下降，macroF1 会落在 [0,1)。它仍会虚高且跨划分
    # 不可比，**选模与汇总都必须排除**。
    degen = {"val": rsdata.attribute_degenerate(coco, sp["val"]),
             "test": rsdata.attribute_degenerate(coco, sp["test"])}
    degen_val = {t[0] for t in degen["val"]}
    degen_test = {t[0] for t in degen["test"]}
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
        """逐属性 acc / macroF1。

        **v5 修复**：
          * 主干改成掩膜池化，必须把 valid 传进 net（原来 `net(x)` 把补零区也池化进去）。
          * macroF1 **只在 GT 中出现过的类上平均**。原来对全词表计 0 ——
            某个只在 2 张图里出现的取值会把上限压到 2/n_cls，属性之间不可比。
            `macroF1_all` 保留全词表口径，便于对照。
        """
        net.eval(); pairs = {t: ([], []) for t in tasks}
        with torch.no_grad():
            for x, y, valid in loader:
                x = x.to(DEV); valid = valid.to(DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x, valid)
                for t in tasks:
                    g = y[t].numpy(); m = g >= 0        # -1 = 该面板没有这个属性
                    if not m.any():
                        continue
                    pairs[t][0].append(o[t].argmax(1).cpu().numpy()[m])
                    pairs[t][1].append(g[m])
        r = {}
        for t, (ps, gs) in pairs.items():
            if not gs:
                r[t] = {"acc": None, "macroF1": None, "macroF1_all": None,
                        "n": 0, "classes_present": []}
                continue
            p = np.concatenate(ps); g = np.concatenate(gs)
            n_cls = len(tasks[t]["vals"])
            f1p, f1a, pres = macro_f1(p, g, n_cls)
            r[t] = {"acc": round(float((p == g).mean()), 4),
                    "macroF1": None if f1p is None else round(f1p, 4),
                    "macroF1_all": round(f1a, 4),
                    "n": int(len(g)),
                    "classes_present": [tasks[t]["vals"][c] for c in pres]} 
        return r

    def attr_macro_f1(res, exclude=()):
        """跨属性平均 macroF1，排除退化属性与「评估上只剩单一类」的属性。

        排除两类：
          * exclude：GT 在 split 内只有一个取值（attribute_degenerate）；
          * len(classes_present) < 2：词表外取值被 AttrDS 映成 -1 后，实际进入
            评估的 GT 只剩一类 —— 这时常数预测也能拿 macroF1=1，必须排除。
        macroF1 本身仍用 common.macro_f1（只在 GT 出现类上平均）。
        **不要叫 macro_f1** —— 模块级已从 common 导入同名函数，嵌套函数会遮蔽它。
        """
        vals = [res[t]["macroF1"] for t in res
                if t not in exclude and res[t].get("macroF1") is not None
                and len(res[t].get("classes_present") or []) >= 2]
        return float(np.mean(vals)) if vals else None

    best = -1.0; hist_out = []
    for ep in range(1, a.epochs + 1):
        net.train(); tot = 0.0; nb = 0; t0 = time.time()
        for x, y, v in dl:
            x = x.to(DEV); y = {k: v_.to(DEV) for k, v_ in y.items()}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                o = net(x, v.to(DEV))
                parts = [F.cross_entropy(o[t], y[t], ignore_index=-1)
                         for t in tasks if (y[t] >= 0).any()]
                if not parts:
                    continue
                loss = sum(parts) / len(parts)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        r = evaluate(dlv)
        m = attr_macro_f1(r, degen_val)
        m = 0.0 if m is None else m
        hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_macroF1": m})
        if m > best:
            best = m; torch.save({"model": net.state_dict(), "tasks": tasks}, a.ckpt)
        if ep % 10 == 0 or ep == 1 or ep == a.epochs:
            print("  ep%3d loss=%.4f val_macroF1=%.4f (%.1fs)" % (
                ep, tot / max(1, nb), m, time.time() - t0), flush=True)
    if not os.path.exists(a.ckpt):
        raise RuntimeError("未生成 checkpoint %s（epochs=%d, best=%s）" % (a.ckpt, a.epochs, best))
    ck = torch.load(a.ckpt, map_location=DEV); net.load_state_dict(ck["model"])
    val_r = evaluate(dlv); test_r = evaluate(dlt)
    # 另一类不可用属性：词表外 GT 取值被 AttrDS 映成 -1，评估到的 GT 类只剩 1 个。
    # 与常量属性一起从均值里排除，并逐属性标记，下游按标记显示而不再靠猜。
    single_val = {t for t, r in val_r.items()
                  if r.get("n", 0) > 0 and len(r.get("classes_present") or []) < 2}
    single_test = {t for t, r in test_r.items()
                   if r.get("n", 0) > 0 and len(r.get("classes_present") or []) < 2}
    degen_val_all = set(degen_val) | single_val
    degen_test_all = set(degen_test) | single_test
    for t, r in val_r.items():
        r["degenerate"] = t in degen_val_all
        r["no_data"] = r.get("n", 0) == 0
        r["single_class_only"] = t in single_val
    for t, r in test_r.items():
        r["degenerate"] = t in degen_test_all
        r["no_data"] = r.get("n", 0) == 0
        r["single_class_only"] = t in single_test
    res = {"task": "attr", "split": a.split, "seed": seed, "split_seed": a.split_seed,
           "dataset_sha": rsdata.dataset_sha(),
           "best_val_macroF1": best, "epochs": a.epochs,
           "evaluable_attributes": ev, "degenerate": degen,
           "degenerate_attributes_val": sorted(degen_val_all),
           "degenerate_attributes_test": sorted(degen_test_all),
           "constant_attributes_val": sorted(degen_val),
           "constant_attributes_test": sorted(degen_test),
           "single_class_attributes_val": sorted(single_val),
           "single_class_attributes_test": sorted(single_test),
           "task_values": {k: v["vals"] for k, v in tasks.items()}, "history": hist_out,
           "val": val_r, "test": test_r,
           "val_macroF1": attr_macro_f1(val_r, degen_val_all),
           "test_macroF1": attr_macro_f1(test_r, degen_test_all)}
    return res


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
    ap.add_argument("--no-dedup", action="store_true",
                    help="literature 划分下保留与 val/test 重复标本的 train 面板"
                         "（默认剔除，防评估泄漏）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", default=None)
    a = ap.parse_args()
    # v6：输入校验。U-Net 有 4 次 MaxPool + 4 次 ConvTranspose，H/W 必须能被 16
    # 整除，否则 torch.cat 尺寸不匹配（--size 200 会直接崩）；BatchNorm 在
    # batch=1 时抛 "Expected more than 1 value per channel"。
    if a.size % 16:
        raise SystemExit("--size 必须是 16 的倍数（U-Net 4 次下采样/上采样对齐），当前 %d" % a.size)
    if a.bs < 2:
        raise SystemExit("--bs 必须 >= 2（BatchNorm 在 batch=1 时会崩），当前 %d" % a.bs)
    if a.epochs < 1:
        raise SystemExit("--epochs 必须 >= 1（0 轮不会写 checkpoint，旧版会读到残留权重）")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)

    seeds = [int(s) for s in a.seeds.split(",") if s.strip() != ""]
    base_ckpt = a.ckpt or a.out.replace(".json", "")
    # v6：--ckpt 指向不存在的目录时，第一个 epoch 的 torch.save 会 FileNotFoundError
    os.makedirs(os.path.dirname(base_ckpt) or ".", exist_ok=True)
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        a.ckpt = "%s_s%d.pt" % (base_ckpt, sd)      # 每次从 base 重新拼，不雪球
        # v6：训练前删掉旧 checkpoint。否则"本次没保存（指标全 nan）+ 旧文件还在"
        # 会静默加载上一次运行的权重做评估。
        if os.path.exists(a.ckpt):
            os.remove(a.ckpt)
        t0 = time.time()
        fn = {"seg": train_seg, "boundary": train_boundary, "attr": train_attr}[a.task]
        r = fn(a, sd)
        r["seconds"] = round(time.time() - t0, 1)
        runs.append(r)
        print("  [seed %d] %.1fs" % (sd, r["seconds"]), flush=True)

    agg = {"task": a.task, "split": a.split, "seeds": seeds, "split_seed": a.split_seed,
           "dataset_sha": rsdata.dataset_sha(), "size": a.size, "bs": a.bs,
           "base": a.base, "lr": a.lr,
           "epochs": a.epochs, "class_weight": a.class_weight,
           "ignore_stuff": bool(a.ignore_stuff), "dedup": not a.no_dedup, "runs": runs}
    ms = mean_std       # 空头/空属性过滤在 common.mean_std 里，selfcheck 直接测它
    if a.task == "seg":
        agg["val_mIoU"] = ms([r.get("val_mIoU_present") for r in runs])
        agg["test_mIoU"] = ms([r.get("test_mIoU_present") for r in runs])
    elif a.task == "boundary":
        agg["val_bF1_tol1"] = ms([r["val"]["boundary_F1_tol1"] for r in runs])
        agg["test_bF1_tol1"] = ms([r["test"]["boundary_F1_tol1"] for r in runs])
        agg["val_bF1_tol2"] = ms([r["val"]["boundary_F1_tol2"] for r in runs])
        agg["test_bF1_tol2"] = ms([r["test"]["boundary_F1_tol2"] for r in runs])
    else:
        # 直接用 train_attr 里**已排除退化属性**的 val/test macroF1；
        # 不要在这里对全词表重算一遍（会把恒定属性当 1.0 混进均值）。
        agg["val_macroF1"] = ms([(r.get("val_macroF1") if r.get("val_macroF1") is not None
                                  else r.get("best_val_macroF1")) for r in runs])
        agg["test_macroF1"] = ms([r.get("test_macroF1") for r in runs])
    atomic_write_json(a.out, agg)
    print("  == %s/%s seeds=%s split_seed=%d ==" % (a.task, a.split, seeds, a.split_seed))
    for k in ("val_mIoU", "test_mIoU", "val_bF1_tol1", "test_bF1_tol1",
              "val_bF1_tol2", "test_bF1_tol2", "val_macroF1", "test_macroF1"):
        if k in agg and agg[k]:
            print("     %-14s %.4f ± %.4f" % (k, agg[k]["mean"], agg[k]["std"]))
    print("  -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""按 task_group 拆头的多任务分割实验（v4）。

    python run_mt.py --split plateheldout --seeds 0,1,2 --epochs 40

**为什么拆头**：17 类不是一个层级，且空间上互相重叠。单头 softmax 下
`rsdata.prepare()` 的写入顺序会让后写的类覆盖先写的 —— 实测 xiao2021 的
`shell` 在单通道里残留 **0 px**（逐类 113 624 px）、`shell_boundary` 残留 **0 px**。
拆头后每个头从**逐类二值栈**直接取自己的掩膜，互不覆盖。

头划分:
  core     shell / apical_portion / ventral_wing / dorsal_wing / spine / aperture
  zone     pseudothorax / posterior_waist / pseudoabdomen / basal_skirt
  line     transverse_band / constriction / caveal_rib
  region   pore / surface_hollow
  boundary shell_boundary
  stuff    ignore_region

**注意**：zone 类在空间上是 core 的子集，所以 zone 头的「背景」包含 shell 等。
这是有意的 —— zone 头学的是「在壳内找分区」，不是「把像素分成 6 类」。

**v4 修复**：`iou_table` 返回 (iou, dice, present) 三个长度为 n_cls 的一维数组，
`np.array(acc)` 的形状是 (N, 3, n_cls)。v3 写成 `arr[:, :, 0]` 取到的是
**第 0 类（背景）的三个指标**，长度恒为 3 —— mIoU 和 per_class 全是错数。
现在改为 `arr[:, 0, :]` / `arr[:, 1, :]` / `arr[:, 2, :]`。
"""
import os, time, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import rsdata
from common import boundary_f1, IoUAccumulator, class_weights, mean_std, atomic_write_json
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


class MTDataset(Dataset):
    """返回 (x, y_dict, pad, valid_dict)。

    pad        : letterbox 补零区，只用于光度增强后清零。
    valid_dict : 每个头各自的 valid（core 头额外扣掉 ignore_region）。
    """

    def __init__(self, imgs, head_labs, masks, ids, keep, augment=False, head_valid=None):
        self.imgs = imgs; self.hl = head_labs; self.masks = masks; self.ids = ids
        self.head_valid = head_valid
        self.idx = [i for i, v in enumerate(ids) if v in keep]
        self.augment = augment

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        x = torch.from_numpy(self.imgs[i]).float().unsqueeze(0) / 255.0
        y = {h: torch.from_numpy(self.hl[h][i]).long() for h in self.hl}
        pad = torch.from_numpy(self.masks[i]).bool()
        if self.head_valid is None:
            vh = {h: pad for h in self.hl}
        else:
            vh = {h: torch.from_numpy(self.head_valid[h][i]).bool() for h in self.hl}
        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, [2]); y = {h: torch.flip(v_, [1]) for h, v_ in y.items()}
                pad = torch.flip(pad, [1]); vh = {h: torch.flip(v_, [1]) for h, v_ in vh.items()}
            if random.random() < 0.5:
                x = torch.flip(x, [1]); y = {h: torch.flip(v_, [0]) for h, v_ in y.items()}
                pad = torch.flip(pad, [0]); vh = {h: torch.flip(v_, [0]) for h, v_ in vh.items()}
            if random.random() < 0.5:
                k_ = random.choice([1, 2, 3])
                x = torch.rot90(x, k_, [1, 2])
                y = {h: torch.rot90(v_, k_, [0, 1]) for h, v_ in y.items()}
                pad = torch.rot90(pad, k_, [0, 1])
                vh = {h: torch.rot90(v_, k_, [0, 1]) for h, v_ in vh.items()}
            b = 0.8 + 0.4 * random.random(); c = 0.8 + 0.4 * random.random()
            x = torch.clamp((x - 0.5) * c + 0.5 + (b - 1.0) * 0.3, 0, 1)
            # 补零区被抖成随机灰度，与验证/测试的纯黑不一致
            x = x * pad.unsqueeze(0).float()
        return x, y, pad, vh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="plateheldout")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split-seed", type=int, default=20261223)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true",
                    help="结果文件已存在时也重跑（默认跳过，便于断点续跑）")
    ap.add_argument("--no-dedup", action="store_true",
                    help="literature 划分下保留与 val/test 重复标本的面板（默认剔除）")
    a = ap.parse_args()
    # v6：MultiHeadUNet 与 UNet 同样要求 H/W 能被 16 整除
    if a.size % 16:
        raise SystemExit("--size 必须是 16 的倍数（U-Net 4 次下采样/上采样对齐），当前 %d" % a.size)
    if a.bs < 2:
        raise SystemExit("--bs 必须 >= 2（BatchNorm 在 batch=1 时会崩），当前 %d" % a.bs)
    if a.epochs < 1:
        raise SystemExit("--epochs 必须 >= 1（0 轮不会训练）")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if os.path.exists(a.out) and not a.force:
        print("skip %s (exists; --force to rerun)" % a.out, flush=True)
        return

    coco = rsdata.load_coco(); names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    # 每个头的标签图从**逐类栈**直接切，不经过单通道。
    # 一次算完所有头（v3 是每张图调 6 次 head_maps、每次丢 5 个头）。
    head_labs = {h: [] for h in HEADS}
    for i in range(len(ids)):
        hm = rsdata.head_maps(multi[i], names, HEADS)
        for h in HEADS:
            head_labs[h].append(hm[h])
    head_labs = {h: np.stack(v) for h, v in head_labs.items()}
    heads = {h: len(v) + 1 for h, v in HEADS.items()}
    # core 头里 ignore_region 像素是背景（0），会被当负样本训练。
    # 邻标本/比例尺/文字不该参与 core 的损失，所以 core 头单独 mask 掉它们。
    # **v5 算了 head_valid 却从没传进去**（死代码），现在真正用上。
    stuff_mask = multi[:, names.index("ignore_region")]
    head_valid = {h: masks for h in HEADS}
    head_valid["core"] = masks & (~stuff_mask)

    seeds = [int(s) for s in a.seeds.split(",")]
    runs = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        sp = rsdata.split_ids(coco, a.split, seed=a.split_seed, dedup=not a.no_dedup) \
            if a.split != "specimen" else rsdata.specimen_groups(coco, seed=a.split_seed)
        tr = MTDataset(imgs, head_labs, masks, ids, set(sp["train"]), augment=True,
                       head_valid=head_valid)
        va = MTDataset(imgs, head_labs, masks, ids, set(sp["val"]), head_valid=head_valid)
        te = MTDataset(imgs, head_labs, masks, ids, set(sp["test"]), head_valid=head_valid)
        dl = DataLoader(tr, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                        persistent_workers=True)
        dlv = DataLoader(va, batch_size=a.bs, num_workers=4, persistent_workers=True)
        dlt = DataLoader(te, batch_size=a.bs, num_workers=4, persistent_workers=True)

        cw = {}
        tr_idx = [i for i, v in enumerate(ids) if v in set(sp["train"])]
        for h in heads:
            # **用该头自己的有效区**，不是 masks：core 头扣掉了 ignore_region，
            # 用 masks 会把 stuff 的像素算成 core 的背景，背景频次被抬高。
            hist = np.bincount(head_labs[h][tr_idx][head_valid[h][tr_idx]].ravel(),
                               minlength=heads[h]).astype(np.float64)
            # 与 run.py / adapt.py 共用 class_weights（sqrt 权重 + clip(0.05, 10)）；
            # 不要把 w[0] 硬编码成 0.05 —— 对二分类/稀疏头会把前景权重顶到
            # 背景的几十倍（line/region 头实测 200 倍），模型大面积误报。
            w = class_weights(hist, heads[h], "sqrt")
            cw[h] = torch.tensor(w, dtype=torch.float32, device=DEV)

        net = MultiHeadUNet(heads, base=a.base).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)

        def evaluate(loader, tol=1):
            net.eval()
            acc = {h: IoUAccumulator(heads[h]) for h in heads}
            bf = []
            with torch.no_grad():
                for x, y, pad, vh in loader:
                    x = x.to(DEV)
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                        o = net(x)
                    for h in heads:
                        p = o[h].float().argmax(1).cpu().numpy(); g = y[h].numpy()
                        vv = vh[h].numpy()
                        for a_, b_, v_ in zip(p, g, vv):
                            acc[h].add(a_, b_, v_)
                    pb = (o["boundary"].float().argmax(1) > 0).cpu().numpy().astype(np.uint8)
                    gb = y["boundary"].numpy().astype(np.uint8)
                    # **显式取 boundary 头的 valid**：上面那个 for h in heads 循环结束后
                    # vv 是最后一个头（stuff）的掩膜，直接复用会在 HEADS 顺序变化时
                    # 悄悄用错掩膜。
                    vvb = vh["boundary"].numpy()
                    for a_, b_, v_ in zip(pb, gb, vvb):
                        if b_.sum() > 0:
                            bf.append(boundary_f1(a_, b_, tol, valid=v_)[0])
            res = {}
            for h in heads:
                iou, dice, pres = acc[h].result()
                fg = [c for c in range(1, heads[h]) if pres[c]]
                # 空头记 None 而不是 0.0 —— 否则 literature 的 xiao2017 test 上
                # zone/line 全空，会被当成 0 拉低总 mIoU。
                # v5 之前 dice 算出来就丢了（只存 iou），现在 IoU/Dice 都存。
                res[h] = {"mIoU": (round(float(np.nanmean([iou[c] for c in fg])), 4)
                                   if fg else None),
                          "mDice": (round(float(np.nanmean([dice[c] for c in fg])), 4)
                                    if fg else None),
                          "per_class": {HEADS[h][c - 1]: (None if np.isnan(iou[c])
                                                          else round(float(iou[c]), 4))
                                        for c in range(1, heads[h])},
                          "per_class_dice": {HEADS[h][c - 1]: (None if np.isnan(dice[c])
                                                               else round(float(dice[c]), 4))
                                             for c in range(1, heads[h])}}
            vals = [res[h]["mIoU"] for h in heads if res[h]["mIoU"] is not None]
            res["mIoU"] = round(float(np.mean(vals)), 4) if vals else None
            dvals = [res[h]["mDice"] for h in heads if res[h]["mDice"] is not None]
            res["mDice"] = round(float(np.mean(dvals)), 4) if dvals else None
            res["boundary_F1_tol%d" % tol] = round(float(np.mean(bf)), 4) if bf else 0.0
            return res

        best = -1.0; hist_out = []
        ckpt = a.out.replace(".json", "_s%d.pt" % sd)
        # v6：重跑前删旧 checkpoint，避免本次没有新 best 时加载上一次运行的权重
        if os.path.exists(ckpt):
            os.remove(ckpt)
        for ep in range(1, a.epochs + 1):
            net.train(); tot = 0.0; nb = 0; t0 = time.time()
            for x, y, pad, vh in dl:
                x = x.to(DEV); y = {h: v_.to(DEV) for h, v_ in y.items()}
                vh = {h: v_.to(DEV) for h, v_ in vh.items()}
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DEV == "cuda"):
                    o = net(x)
                    parts = []
                    for h in heads:
                        t = torch.where(vh[h], y[h], torch.full_like(y[h], -1))
                        parts.append(F.cross_entropy(o[h], t, weight=cw[h], ignore_index=-1))
                    loss = sum(parts) / len(parts)
                loss.backward(); opt.step()
                tot += loss.item(); nb += 1
            sched.step()
            r = evaluate(dlv)
            m = r["mIoU"]
            hist_out.append({"epoch": ep, "loss": tot / max(1, nb), "val_mIoU": m})
            if m is not None and m > best:
                best = m; torch.save({"model": net.state_dict()}, ckpt)
            if ep % 10 == 0 or ep == 1 or ep == a.epochs:
                # m 可能是 None（所有头在 val 上都没有 GT）—— 直接 %f 会 TypeError
                print("  ep%3d loss=%.4f val_mIoU=%s (%.1fs)" % (
                    ep, tot / max(1, nb), ("%.4f" % m) if m is not None else "n/a",
                    time.time() - t0), flush=True)
        # 一个 epoch 都没存下 ckpt（m 恒为 None）时不要 torch.load，否则 FileNotFoundError
        if os.path.exists(ckpt):
            ck = torch.load(ckpt, map_location=DEV); net.load_state_dict(ck["model"])
        else:
            print("  [seed %d] 警告：没有任何 epoch 优于初始值，ckpt 未生成，"
                  "用最后一轮权重评估" % sd, flush=True)
        runs.append({"seed": sd, "best_val_mIoU": best, "val": evaluate(dlv),
                     "test": evaluate(dlt), "history": hist_out})
        print("  [seed %d] val=%.4f" % (sd, best), flush=True)

    _ms = mean_std          # 空头过滤在 common.mean_std 里，selfcheck 直接测它

    def agg(key, field):
        # 空头可能是 None，不过滤会让 np.mean 抛 TypeError
        return _ms([r[key].get(field) for r in runs if field in r.get(key, {})])

    def agg_head(key, h, field="mIoU"):
        return _ms([r[key][h].get(field) for r in runs if h in r.get(key, {})])

    # 划分用的面板 id / 图版号一起写进结果：没有它，别人无法复现这次对比，
    # 也无法判断两次运行是不是同一批图（v5 之前只记 split 名字）。
    sp_ref = rsdata.split_ids(coco, a.split, seed=a.split_seed, dedup=not a.no_dedup) \
        if a.split != "specimen" else rsdata.specimen_groups(coco, seed=a.split_seed)
    out = {"task": "multitask", "split": a.split, "seeds": seeds, "split_seed": a.split_seed,
           "dataset_sha": rsdata.dataset_sha(), "size": a.size, "bs": a.bs,
           "base": a.base, "lr": a.lr,
           "epochs": a.epochs, "heads": heads, "runs": runs,
           "split_ids": {k: sorted(v) for k, v in sp_ref.items()},
           "split_plates": rsdata.split_plates(coco, a.split, seed=a.split_seed,
                                                dedup=not a.no_dedup),
           "dedup": not a.no_dedup,
           "val_mIoU": agg("val", "mIoU"), "test_mIoU": agg("test", "mIoU"),
           "val_mDice": agg("val", "mDice"), "test_mDice": agg("test", "mDice"),
           "val_bF1_tol1": agg("val", "boundary_F1_tol1"),
           "test_bF1_tol1": agg("test", "boundary_F1_tol1"),
           "per_head_val": {h: agg_head("val", h) for h in heads},
           "per_head_test": {h: agg_head("test", h) for h in heads},
           "per_head_val_dice": {h: agg_head("val", h, "mDice") for h in heads},
           "per_head_test_dice": {h: agg_head("test", h, "mDice") for h in heads}}
    atomic_write_json(a.out, out)
    print("== multitask/%s seeds=%s split_seed=%d ==" % (a.split, seeds, a.split_seed))
    for k in ("val_mIoU", "test_mIoU", "val_bF1_tol1", "test_bF1_tol1"):
        if out[k]:
            print("   %-14s %.4f ± %.4f" % (k, out[k]["mean"], out[k]["std"]))
    print("   per-head val:", {h: (out["per_head_val"][h] or {}).get("mean") for h in heads})
    print("   -> %s" % a.out, flush=True)


if __name__ == "__main__":
    main()

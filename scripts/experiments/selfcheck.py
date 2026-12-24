# -*- coding: utf-8 -*-
"""不训练的自检：把数据链、划分、属性、模型前向全部走一遍。

    python selfcheck.py

**v4 新增的检查**（都是上一轮漏掉、导致 bug 溜过去的）:
  * `prepare()` 之后 xiao2021 的 `shell` / `shell_boundary` 是否还有像素
    —— v3 的单通道覆写会把它们抹成 0，这个检查能直接抓住
  * `SegDS` / `AttrDS` 的 __getitem__（能抓住 AttrDS 的 bool/str 键不匹配）
  * `MultiHeadUNet` 前向（v3 没测，导致拆头脚本带病上线）
  * 补零区占比（v3 没测，导致 32.8% 黑边进了 loss）
"""
import sys
import numpy as np

import rsdata

fails = []
def ck(cond, msg):
    if not cond:
        fails.append(msg)
    return cond

print("=== 数据 ===")
coco = rsdata.load_coco()
names = rsdata.class_names(coco)
print("  panels=%d anns=%d classes=%d" % (len(coco["images"]), len(coco["annotations"]), len(names)))
ck(len(coco["images"]) == 711, "面板数 != 711")
# 9975 = v5 的 9950 + 25 条翼。v6 修 touch_state 后，xy2022 的 211 个误标 partial
# 面板恢复 complete，orient_ok=True，其翼标注不再被 build_dataset 剔除
# （dorsal_wing 86->99、ventral_wing 62->74）。
ck(len(coco["annotations"]) == 9975, "标注数 != 9975（v6 重建后应为 9975）")

imgs, multi, masks, ids = rsdata.prepare(64, force=True)
print("  imgs", imgs.shape, "multi", multi.shape, "masks", masks.shape)
ck(imgs.shape == (711, 64, 64), "imgs shape 不对")
ck(multi.shape == (711, len(names), 64, 64), "multi shape 不对: %s" % (multi.shape,))
ck(masks.shape == (711, 64, 64), "masks shape 不对")
ck(masks.dtype == bool, "masks 应为 bool")

pad = 1.0 - masks.mean()
print("  补零区占比: %.1f%%" % (100 * pad))
ck(0.05 < pad < 0.8, "补零区占比异常: %.3f（letterbox 掩膜可能算错）" % pad)

print("=== 逐类栈是否保住了被覆盖的类 ===")
# 这是 v3 单通道覆写的回归测试：xiao2021 的 shell / shell_boundary 必须有像素
pos21 = [i for i, im in enumerate(sorted(coco["images"], key=lambda x: x["id"]))
         if im["source"] == "xiao2021"]
for cname in ("shell", "shell_boundary", "apical_portion"):
    c = names.index(cname)
    px = int(multi[pos21, c].sum())
    print("  xiao2021 %-18s %8d px" % (cname, px))
    ck(px > 1000, "xiao2021 的 %s 在逐类栈里只剩 %d px —— 单通道覆写没修好" % (cname, px))

print("=== 划分 ===")
for m in ("literature", "plateheldout", "indomain", "specimen"):
    sp = rsdata.split_ids(coco, m) if m != "specimen" else rsdata.specimen_groups(coco)
    tot = len(sp["train"]) + len(sp["val"]) + len(sp["test"])
    print("  %-13s train=%3d val=%3d test=%3d" % (m, len(sp["train"]), len(sp["val"]), len(sp["test"])))
    # literature 默认 dedup：601 -> 592（剔掉 9 个与 val/test 重复标本的 train 面板），
    # 总覆盖 711 -> 702。其余划分仍是 601（plateheldout / indomain / specimen）。
    expect = {"literature": 702}.get(m, 601)
    ck(tot == expect, "%s 划分覆盖 %d 面板，应为 %d" % (m, tot, expect))
    ck(len(set(sp["train"]) & set(sp["val"])) == 0, "%s train/val 相交" % m)
    ck(len(set(sp["train"]) & set(sp["test"])) == 0, "%s train/test 相交" % m)
    ck(len(set(sp["val"]) & set(sp["test"])) == 0, "%s val/test 相交" % m)

print("=== dedup 是否真的剔除了跨 split 重复 ===")
ck(sum(len(v) for v in rsdata.split_ids(coco, "literature", dedup=False).values()) == 711,
   "dedup=False 时 literature 应覆盖全部 711 面板")
_sp_lit = rsdata.split_ids(coco, "literature")
_sp_raw = rsdata.split_ids(coco, "literature", dedup=False)
_byid = {im["id"]: im for im in coco["images"]}
_held = set()
for _k in ("val", "test"):
    for _i in _sp_lit[_k]:
        _held.add(_byid[_i].get("duplicate_group") or "")
_held.discard("")
_leak = [i for i in _sp_lit["train"] if (_byid[i].get("duplicate_group") or "") in _held]
ck(len(_leak) == 0, "literature 划分仍跨 split 重复: %d 个面板" % len(_leak))
ck(len(_sp_raw["train"]) > len(_sp_lit["train"]),
   "dedup 没有剔除任何面板（开关没生效）")
print("  literature train: %d (dedup) vs %d (no-dedup)，跨 split 重复面板 %d"
      % (len(_sp_lit["train"]), len(_sp_raw["train"]), len(_leak)))

print("=== 多种子划分是否不同 ===")
sigs = set()
for s in (0, 1, 2):
    sp = rsdata.split_ids(coco, "plateheldout", seed=s)
    sigs.add(tuple(sorted(sp["test"])))
ck(len(sigs) == 3, "多个 seed 给出相同划分（seed 没生效）")
print("  3 个 seed 的 test 划分互不相同:", len(sigs) == 3)

print("=== 属性 ===")
rows = rsdata.attributes(coco)
ck(len(rows) == len(ids), "attributes() 行数 %d != prepare() 面板数 %d" % (len(rows), len(ids)))
ck([r["id"] for r in rows] == list(ids), "attributes() 与 prepare() 的 id 顺序不一致（会静默错位）")
for m in ("literature", "plateheldout", "specimen"):
    sp = rsdata.split_ids(coco, m) if m != "specimen" else rsdata.specimen_groups(coco)
    ev = rsdata.evaluable_attributes(coco, sp["train"])
    print("  %-13s 可评估=%s" % (m, ev))
    for k in ev:
        ck(k in rows[0], "evaluable_attributes 返回了 attributes() 没有的键: %s" % k)

print("=== 聚合工具（common.mean_std / macro_f1 / safe_batch_size）===")
from common import mean_std, macro_f1 as macro_f1_cls, IoUAccumulator, safe_batch_size
# v6 回归：只避开余 1 的尾批，不能要求整除（592/12 余 4 安全；
# 3/2 余 1 且不能降到 1，退到 bs=n=3）。
ck(safe_batch_size(592, 12) == 12, "safe_batch_size(592,12) 应保持 12")
ck(safe_batch_size(592, 16) == 16, "safe_batch_size(592,16) 应保持 16")
ck(safe_batch_size(3, 2) == 3, "safe_batch_size(3,2) 应退到 3")
ck(safe_batch_size(5, 4) == 3, "safe_batch_size(5,4) 应退到 3")
ck(mean_std([None, None]) is None, "mean_std 全 None 应返回 None（空头）")
ck(mean_std([0.5, None])["n"] == 1, "mean_std 没有过滤 None")
ck(mean_std([float("nan"), 1.0])["n"] == 1, "mean_std 没有过滤 NaN")
# 逐类 macro F1：只在 GT 出现过的类上平均
_p = np.array([1, 1, 2, 2]); _g = np.array([1, 2, 2, 2])
_f1p, _f1a, _pres = macro_f1_cls(_p, _g, 4)
ck(_pres == [1, 2], "macro_f1 的 present 类不对: %s" % _pres)
# p=[1,1,2,2] g=[1,2,2,2]：类1 F1=2/3，类2 F1=4/5，类0/3 都是 0
ck(abs(_f1a - (2.0 / 3 + 4.0 / 5) / 4) < 1e-9, "macro_f1_all 口径不对: %.4f" % _f1a)
ck(abs(_f1p - (2.0 / 3 + 4.0 / 5) / 2) < 1e-9, "macro_f1(present) 口径不对: %.4f" % _f1p)
print("  macro_f1 present=%.4f all=%.4f present_cls=%s" % (_f1p, _f1a, _pres))

print("=== IoUAccumulator 全局累计 ===")
_acc = IoUAccumulator(3)
# 图1：类1 全对；图2：GT 空但预测出 1 px 假阳性 —— 全局 union 必须把它算进去
_acc.add(np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0]))
_acc.add(np.array([1, 0, 0, 0]), np.array([0, 0, 0, 0]))
_iou, _dice, _pres = _acc.result()
ck(abs(_iou[1] - 2.0 / 3.0) < 1e-9, "IoUAccumulator 类1 IoU 应为 2/3，实得 %.4f" % _iou[1])
ck(bool(_pres[1]) and not bool(_pres[2]), "IoUAccumulator present 判错")
ck(np.isnan(_iou[2]), "GT 与预测都没有的类应给 nan，不是 0")
print("  IoU(1)=%.4f  present=%s" % (_iou[1], _pres.tolist()))

print("=== 数据集 __getitem__ / 模型前向 ===")
try:
    import torch
except Exception as ex:
    # 只吞「torch 本身装不上」这一种情况。common / rsmodel 的导入错误
    # 必须直接失败，否则会把模型代码 bug 静默跳过（v6 审查漏检点）。
    print("  跳过（本机 torch 不可用: %s）" % str(ex)[:80])
    torch = None

if torch is not None:
    from common import SegDS, AttrDS
    from rsmodel import UNet, AttrNet, MultiHeadUNet
    sp = rsdata.split_ids(coco, "plateheldout")
    core = ["shell", "apical_portion", "ventral_wing", "dorsal_wing", "spine", "aperture"]
    labs = np.stack([rsdata.to_single(multi[i], names, core) for i in range(len(ids))])
    stuff = multi[:, names.index("ignore_region")]

    ds = SegDS(imgs, labs, masks, ids, set(sp["train"]))
    xa, ya, pada, vala = ds[0]
    ck(tuple(xa.shape) == (1, 64, 64), "SegDS x shape: %s" % (tuple(xa.shape),))
    ck(tuple(ya.shape) == (64, 64), "SegDS y shape: %s" % (tuple(ya.shape),))
    # **四元组**：v5 之前是三元组，写错会 ValueError
    ck(tuple(pada.shape) == (64, 64) and tuple(vala.shape) == (64, 64),
       "SegDS 应返回 (x, y, pad, valid) 四元组")
    ck(torch.equal(pada, vala), "无 exclude 时 pad 应等于 valid")
    print("  SegDS ->", tuple(xa.shape), tuple(ya.shape), tuple(pada.shape), tuple(vala.shape))

    # **--ignore-stuff 的语义**：exclude 只扣 valid，**绝不能**把输入涂黑。
    # 取训练集里 ignore_region 非空的面板 —— 不能假设第 0 张就是（数据一变就误报）。
    tr_ids = set(sp["train"])
    cand_all = [i for i in range(len(ids)) if ids[i] in tr_ids and stuff[i].any()]
    # 几何检查需要「rot90 后 pad 会变」的面板，否则检验是空转。
    # 实测 711 个面板里 691 个是非对称的，正常都能挑到。
    cand = [i for i in cand_all
            if not np.array_equal(np.rot90(masks[i], 1), masks[i])] or cand_all
    ck(bool(cand), "训练集里找不到 ignore_region 非空的面板，无法验证 --ignore-stuff")
    if cand:
        j = ds.idx.index(cand[0])
        xa2, _, _, _ = ds[j]
        dsx = SegDS(imgs, labs, masks, ids, tr_ids, exclude=stuff)
        xb, yb, padb, valb = dsx[j]
        ck(torch.equal(xa2, xb), "exclude 改变了输入图像 —— exclude 必须只作用于 valid")
        s0 = torch.from_numpy(stuff[cand[0]]).bool()
        ck(int((valb.numpy() & s0.numpy()).sum()) == 0, "valid 没有扣掉 ignore_region")
        ck(int((padb.numpy() & s0.numpy()).sum()) > 0,
           "pad 被扣掉了 ignore_region（pad 只该是 letterbox 区）")
        print("  exclude: valid 扣掉 ignore_region %d px；输入图像与无 exclude 时逐像素相同"
              % int((padb.numpy() & s0.numpy()).sum()))

        # 增强后 ignore_region 不能被整块清零（v5 曾把 exclude 当 pad 用，训练图被涂黑）。
        # **必须关掉几何变换**：否则 xc 与未变换的 s1 位置对不上，
        # 量出来的是「错位的两个掩膜」，不是「被涂黑的 ignore_region」。
        import random as _rnd0
        _sv0 = (_rnd0.random, _rnd0.choice)
        _rnd0.random = lambda: 0.9         # fh=False, fv=False（亮度抖动仍在）
        _rnd0.choice = lambda seq: 0       # rk=0
        try:
            torch.manual_seed(0)
            ds_aug = SegDS(imgs, labs, masks, ids, {int(ids[cand[0]])},
                           augment=True, exclude=stuff)
            xc, _, _, _ = ds_aug[0]
        finally:
            _rnd0.random, _rnd0.choice = _sv0
        s1 = stuff[ds_aug.idx[0]]
        raw = imgs[ds_aug.idx[0]].astype(np.float32) / 255.0
        fz = float((xc[0].numpy()[s1] == 0).mean())
        ck(fz < 0.99, "增强后 ignore_region 被整块涂黑（%.1f%% 为 0）—— exclude 被当成 pad 用了"
           % (100 * fz))
        print("  增强后 ignore_region 内为 0 的比例: %.1f%%（原始 %.1f%%）"
              % (100 * fz, 100 * float((raw[s1] == 0).mean())))

        # **几何变换必须同步作用到 valid**：强制「只 rot90(k=1)」，
        # 若 valid 没跟着转，它就不等于 rot90(pad & ~exclude)。
        # （翻转/旋转都保像素数，所以只能比位置，不能比个数。）
        import random as _rnd
        _sv = (_rnd.random, _rnd.choice)
        _rnd.random = lambda: 0.9          # fh=False, fv=False
        _rnd.choice = lambda seq: 1        # rk=1
        try:
            torch.manual_seed(0)
            _, _, padr, valr = ds_aug[0]
        finally:
            _rnd.random, _rnd.choice = _sv
        _pad0 = torch.from_numpy(masks[ds_aug.idx[0]]).bool()
        _exc0 = torch.from_numpy(stuff[ds_aug.idx[0]]).bool()
        _pad_e = torch.rot90(_pad0, 1, [0, 1])
        _val_e = _pad_e & (~torch.rot90(_exc0, 1, [0, 1]))
        ck(torch.equal(padr, _pad_e), "pad 没有跟着 rot90")
        ck(torch.equal(valr, _val_e),
           "valid 没有跟着几何变换走 —— 带 exclude 时掩膜与图像错位")
        print("  增强几何同步: pad/valid 与 rot90 后的 (pad, pad&~exclude) 逐像素一致")

    # AttrDS：bool 键 + 水平翻转同步交换 dorsal_side 的 L/R
    tasks = {"orientation_known": {"vals": ["False", "True"],
                                    "map": {"False": 0, "True": 1}}}
    ads = AttrDS(imgs, masks, ids, set(sp["train"]), rows, tasks, augment=True)
    x, y, v = ads[0]
    ck(y["orientation_known"].item() >= 0,
       "AttrDS 把 bool 属性映射成了 -1（词表键是 str，取的时候必须 str()）")
    print("  AttrDS ->", tuple(x.shape), y["orientation_known"].item())

    tsk = {"dorsal_side": {"vals": ["L", "R"], "map": {"L": 0, "R": 1}}}
    rows2 = [dict(r, dorsal_side="L") for r in rows]
    ads2 = AttrDS(imgs, masks, ids, {ids[0]}, rows2, tsk, augment=True)
    seen = set()
    for _ in range(40):
        _, yy, _ = ads2[0]
        seen.add(int(yy["dorsal_side"]))
    ck(seen == {0, 1}, "AttrDS 水平翻转没有交换 dorsal_side（40 次只看到 %s）" % seen)
    print("  AttrDS 翻转 dorsal_side 取值集合:", sorted(seen))

    x = torch.zeros(2, 1, 64, 64)
    net = UNet(7, base=16)
    ck(tuple(net(x).shape) == (2, 7, 64, 64), "UNet 输出形状不对")
    print("  UNet ->", tuple(net(x).shape))

    heads = {"core": 7, "zone": 5, "line": 4, "region": 3, "boundary": 2, "stuff": 2}
    mnet = MultiHeadUNet(heads, base=16)
    o = mnet(x)
    ck(set(o) == set(heads), "MultiHeadUNet 头不对")
    for h, n in heads.items():
        ck(tuple(o[h].shape) == (2, n, 64, 64), "MultiHeadUNet %s 输出 %s" % (h, tuple(o[h].shape)))
    print("  MultiHeadUNet ->", {h: tuple(o[h].shape) for h in heads})

    # AttrNet：掩膜池化。valid 全 1 时应等于普通池化；valid 之外的像素必须被忽略
    an = AttrNet({"a": 2, "b": 3}, width=16).eval()
    o = an(x)
    ck(set(o) == {"a", "b"}, "AttrNet 头不对")
    vfull = torch.ones(2, 1, 64, 64, dtype=torch.bool)
    ck(torch.allclose(an(x, vfull)["a"], o["a"], atol=1e-6),
       "AttrNet 掩膜池化在 valid 全 1 时与普通池化不等")
    # **3 维 valid** 才是训练时的真实形状（AttrDS 逐样本 [H,W]，DataLoader 批成 [N,H,W]）
    v3 = torch.ones(2, 64, 64, dtype=torch.bool)
    ck(torch.allclose(an(x, v3)["a"], o["a"], atol=1e-6),
       "AttrNet 不接受 3 维 valid（[N,H,W]）—— 训练第一个 batch 就会崩")
    # 直接比对「掩膜池化」与手工实现的掩膜平均。
    # 不能拿「valid 之外全 1 的输入」去比 —— 卷积本身会把 valid 外的像素卷进感受野，
    # 那样比的是卷积，不是池化。
    vq = torch.zeros(2, 64, 64, dtype=torch.bool); vq[:, :32, :32] = True   # 3 维
    xr = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        zf = an.body(xr)
        vv = torch.nn.functional.interpolate(vq.float().unsqueeze(1), size=zf.shape[-2:],
                                             mode="nearest")
        zm = (zf * vv).sum(dim=(2, 3)) / vv.sum(dim=(2, 3)).clamp(min=1.0)
        exp = {k: h(zm) for k, h in an.heads.items()}
    o3 = an(xr, vq)
    ck(all(torch.allclose(o3[k], exp[k], atol=1e-6) for k in exp),
       "AttrNet 的掩膜池化与手工掩膜平均不一致")
    print("  AttrNet ->", {k: tuple(v.shape) for k, v in o.items()}, "（掩膜池化 OK）")

    # run_mt 的空头聚合：GT 里一个类都没有时 mIoU 必须记 None，不能记 0.0
    acc0 = IoUAccumulator(5)
    acc0.add(np.zeros((8, 8), np.uint8), np.zeros((8, 8), np.int64))
    i0, d0, p0 = acc0.result()
    fg0 = [c for c in range(1, 5) if p0[c]]
    ck(fg0 == [], "空头判定不对: %s" % fg0)
    ck(mean_std([None]) is None, "空头 mIoU 应记 None")
    print("  空头聚合 -> fg=%s, mean_std([None])=%s" % (fg0, mean_std([None])))

print("=== 边界重算口径 ===")
n = coco["info"]["annotation_normalization"]["recomputed_shell_boundary"]
for k, v in n["per_source"].items():
    print("  %-9s mean=%.1f median=%.0f min=%d" % (k, v["mean_px"], v["median_px"], v["min"]))
    ck(v["mean_px"] > 100, "%s 边界像素过少（%.1f），口径可能没生效" % (k, v["mean_px"]))

print("=== 1-per-specimen ===")
from collections import Counter, defaultdict
cat = {c["id"]: c["name"] for c in coco["categories"]}
by = defaultdict(Counter)
for a in coco["annotations"]:
    by[cat[a["category_id"]]][a["image_id"]] += 1
# shell / apical_portion 基数 1；shell_boundary 由 ann_norm 统一重算成 1；
# aperture 基数是 **0-2**（手册 §4.6），允许多条，不能断言 == 1。
for cls in ("shell", "shell_boundary", "apical_portion"):
    d = dict(Counter(by[cls].values()))
    print("  %-16s %s" % (cls, d))
    ck(set(d) == {1}, "%s 仍有多条面板: %s" % (cls, d))
d = dict(Counter(by["aperture"].values()))
print("  %-16s %s  (基数 0-2，允许多条)" % ("aperture", d))
ck(max(d) <= 2, "aperture 出现 %d 条/面板，超过手册允许的 2" % max(d))

print()
if fails:
    print("失败 %d 项:" % len(fails))
    for f in fails:
        print("   ", f)
    sys.exit(1)
print("自检全部通过")

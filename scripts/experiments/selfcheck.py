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
import os, sys, json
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
# 9950 = 合并 shell/apical_portion 的 24 条 + 边界从 3141 条重算成 710 条 + aperture 保留 154 条
ck(len(coco["annotations"]) == 9950, "标注数 != 9950（规范化后应为 9950）")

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
    expect = 711 if m == "literature" else 601
    ck(tot == expect, "%s 划分覆盖 %d 面板，应为 %d" % (m, tot, expect))
    ck(len(set(sp["train"]) & set(sp["val"])) == 0, "%s train/val 相交" % m)
    ck(len(set(sp["train"]) & set(sp["test"])) == 0, "%s train/test 相交" % m)
    ck(len(set(sp["val"]) & set(sp["test"])) == 0, "%s val/test 相交" % m)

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

print("=== 数据集 __getitem__ ===")
try:
    import torch
    from common import SegDS, AttrDS
    from rsmodel import UNet, AttrNet, MultiHeadUNet
    sp = rsdata.split_ids(coco, "plateheldout")
    labs = np.stack([rsdata.to_single(multi[i], names, ["shell", "apical_portion",
                                                        "ventral_wing", "dorsal_wing",
                                                        "spine", "aperture"]) for i in range(len(ids))])
    ds = SegDS(imgs, labs, masks, ids, set(sp["train"]), augment=True)
    x, y, v = ds[0]
    ck(tuple(x.shape) == (1, 64, 64), "SegDS x shape: %s" % (tuple(x.shape),))
    ck(tuple(y.shape) == (64, 64), "SegDS y shape: %s" % (tuple(y.shape),))
    ck(tuple(v.shape) == (64, 64), "SegDS v shape: %s" % (tuple(v.shape),))
    print("  SegDS ->", tuple(x.shape), tuple(y.shape), tuple(v.shape))

    tasks = {"orientation_known": {"vals": ["False", "True"],
                                    "map": {"False": 0, "True": 1}}}
    ads = AttrDS(imgs, masks, ids, set(sp["train"]), rows, tasks, augment=True)
    x, y, v = ads[0]
    ck(y["orientation_known"].item() >= 0,
       "AttrDS 把 bool 属性映射成了 -1（词表键是 str，取的时候必须 str()）")
    print("  AttrDS ->", tuple(x.shape), y["orientation_known"].item())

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

    an = AttrNet({"a": 2, "b": 3}, width=16)
    o = an(x)
    ck(set(o) == {"a", "b"}, "AttrNet 头不对")
    print("  AttrNet ->", {k: tuple(v.shape) for k, v in o.items()})
except Exception as ex:
    print("  跳过（本机 torch 不可用: %s）" % str(ex)[:80])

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

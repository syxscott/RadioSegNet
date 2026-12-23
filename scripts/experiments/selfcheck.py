# -*- coding: utf-8 -*-
"""不训练的自检：把数据链、划分、属性、模型前向全部走一遍。

    python selfcheck.py
"""
import os, sys, json
import numpy as np

import rsdata

fails = []
def ck(c, m):
    if not c: fails.append(m)
    return c

print("=== 数据 ===")
coco = rsdata.load_coco()
names = rsdata.class_names(coco)
print("  panels=%d anns=%d classes=%d" % (len(coco["images"]), len(coco["annotations"]), len(names)))
ck(len(coco["images"]) == 711, "面板数 != 711")
ck(len(coco["annotations"]) == 9940, "标注数 != 9940（规范化后应为 9940）")

imgs, labs, masks, ids = rsdata.prepare(64, force=True, mode="letterbox")
print("  imgs", imgs.shape, "labs", labs.shape)
ck(imgs.shape == (711, 64, 64), "imgs shape 不对")
ck(labs.shape == (711, 64, 64), "labs shape 不对")
ck(masks.shape == (711, 64, 64), "masks shape 不对")
ck(masks.dtype == bool, "masks 应为 bool")
ck(0.5 < masks.mean() < 1.0, "补零区占比异常: %.3f" % masks.mean())
print("  padding 占比: %.1f%%" % (100.0 * (1 - masks.mean())))
ck(int(labs.max()) == len(names), "标签最大值 != 类别数")

print("=== 划分 ===")
for m in ("literature", "plateheldout", "indomain", "specimen"):
    sp = rsdata.split_ids(coco, m) if m != "specimen" else rsdata.specimen_groups(coco, "plateheldout")
    tot = len(sp["train"]) + len(sp["val"]) + len(sp["test"])
    print("  %-13s train=%3d val=%3d test=%3d" % (m, len(sp["train"]), len(sp["val"]), len(sp["test"])))
    # literature 覆盖全部 711 面板；其余三种只在 xy2022 内部划分（601 面板）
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
for m in ("literature", "plateheldout", "specimen"):
    sp = rsdata.split_ids(coco, m) if m != "specimen" else rsdata.specimen_groups(coco, "plateheldout")
    ev = rsdata.evaluable_attributes(coco, sp["train"])
    print("  %-13s 可评估=%s" % (m, ev))
    for k in ev:
        ck(k in rows[0], "evaluable_attributes 返回了 attributes() 没有的键: %s" % k)

print("=== 模型前向 ===")
try:
    import torch
    from rsmodel import UNet, AttrNet
except Exception as ex:
    print("  跳过（本机 torch 不可用: %s）" % str(ex)[:80])
    torch = None
if torch is not None:
  x = torch.zeros(2, 1, 64, 64)
  net = UNet(len(names) + 1, base=16)
  y = net(x)
  ck(tuple(y.shape) == (2, len(names) + 1, 64, 64), "UNet 输出形状不对: %s" % (tuple(y.shape),))
  print("  UNet ->", tuple(y.shape))

  an = AttrNet({"a": 2, "b": 3}, width=16)
  o = an(x)
  ck(set(o) == {"a", "b"}, "AttrNet 头不对")
  print("  AttrNet ->", {k: tuple(v.shape) for k, v in o.items()})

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
for cls in ("shell", "shell_boundary", "aperture", "apical_portion"):
    d = dict(Counter(by[cls].values()))
    print("  %-16s %s" % (cls, d))
    ck(set(d) == {1}, "%s 仍有多条面板: %s" % (cls, d))

print()
if fails:
    print("失败 %d 项:" % len(fails))
    for f in fails: print("   ", f)
    sys.exit(1)
print("自检全部通过")

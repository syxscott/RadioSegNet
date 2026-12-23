# -*- coding: utf-8 -*-
"""审计 dataset/ 的图像元数据（15 字段）。

检查项：
  1. annotations.json 的每个 images[] 都带齐 15 个字段
  2. metadata.csv 行数 = 面板数，列 = 15 字段 + file_name，且与 images[] 逐值一致
  3. 每个字段取值都来自显式输入表 data/interim/dataset_metadata.json（无硬编码、无臆造）
  4. duplicate_group 与按 specimen_id 重算的分组一致；跨 split 组清单一致
  5. split 字段与 splits.json 一致（train/val/test -> train/validation/test）
  6. dataset/ 内无版本号残留（文件名 + 文本内容）
  7. 被剔除的面板不出现在 dataset/ 里

用法:  conda run -n dev python scripts/audit/verify_dataset_metadata.py
"""
import os, io, re, sys, csv, json
from collections import defaultdict, Counter

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
DS = os.path.join(PROJ, "dataset")
INTERIM = os.path.join(PROJ, "data", "interim")

FIELDS = ["image_id", "publication_id", "plate_id", "specimen_id", "taxon_name",
          "geological_age", "locality", "SEM_instrument", "magnification",
          "pixel_size", "scale_bar_length", "image_quality", "completeness",
          "duplicate_group", "split"]
CSV_COLUMNS = ["image_id", "file_name"] + FIELDS[1:]
SPLIT_FIELD = {"train": "train", "val": "validation", "test": "test"}

fails = []
def ck(cond, msg):
    if not cond:
        fails.append(msg)
    return cond


def rj(p):
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    d = rj(os.path.join(DS, "annotations.json"))
    meta = rj(os.path.join(INTERIM, "dataset_metadata.json"))
    spec = rj(os.path.join(INTERIM, "xiao2021_specimens.json"))
    splits = rj(os.path.join(DS, "splits.json"))
    imgs = d["images"]

    # 1) 字段齐备
    for im in imgs:
        for f in FIELDS:
            ck(f in im, "images[] 缺字段 %s: %s" % (f, im.get("file_name")))
    ck(d["info"].get("metadata_fields") == FIELDS, "info.metadata_fields 与字段表不一致")

    # 2) metadata.csv
    rows = list(csv.DictReader(io.open(os.path.join(DS, "metadata.csv"), encoding="utf-8")))
    ck(len(rows) == len(imgs), "metadata.csv 行数 %d != 面板数 %d" % (len(rows), len(imgs)))
    ck(list(rows[0].keys()) == CSV_COLUMNS, "metadata.csv 列不符: %s" % list(rows[0].keys()))
    by_name = {r["file_name"]: r for r in rows}
    ck(len(by_name) == len(rows), "metadata.csv file_name 不唯一")
    for im in imgs:
        fn = im["file_name"].split("/", 1)[1]
        r = by_name.get(fn)
        if not ck(r is not None, "metadata.csv 缺行: %s" % fn):
            continue
        for f in FIELDS:
            v = im.get(f, "")
            v = "" if v is None else v
            ck(str(r[f]) == str(v), "metadata.csv 与 images[] 不一致 %s.%s: %r vs %r"
               % (fn, f, r[f], v))

    # 3) 取值可回溯到显式输入表
    pub = meta["publication"]
    for im in imgs:
        b = im["source"]
        ck(im["publication_id"] == pub[b]["publication_id"],
           "publication_id 不符: %s" % im["file_name"])
        ill = (im.get("attributes") or {}).get("illumination")
        ck(im["SEM_instrument"] == (pub[b]["sem_instrument"] if ill == "SEM" else ""),
           "SEM_instrument 不符: %s" % im["file_name"])
        ck(im["magnification"] in ("", None), "magnification 应留空: %s" % im["file_name"])
        ck(im["completeness"] == {"complete": "complete",
                                  "partial": "partially_broken"}.get(
                                      (im.get("attributes") or {}).get("specimen_state"), ""),
           "completeness 不符: %s" % im["file_name"])
        if b == "xiao2017":
            ck(im["scale_bar_length"] == meta["xiao2017"]["scale_bar_length_um"][im["plate"]],
               "xiao2017 scale_bar_length 不符: %s" % im["file_name"])
            ck(im["pixel_size"] in ("", None), "xiao2017 不应有 pixel_size: %s" % im["file_name"])
            hit = [x for x in meta["xiao2017"]["blocks"]
                   if x["plate"] == im["plate"] and im["panel"] in x["panels"]]
            ck(len(hit) == 1, "xiao2017 图注分块表未覆盖: %s" % im["file_name"])
            if hit:
                ck(im["geological_age"] == hit[0]["geological_age"]
                   and im["locality"] == hit[0]["locality"],
                   "xiao2017 时代/产地不符: %s" % im["file_name"])
        elif b == "xiao2021":
            x = meta["xiao2021"]
            key = "%s_%s" % (im["plate"], im.get("panel") or im.get("letter"))
            ck(im["scale_bar_length"] == x["scale_bar_length_um_exceptions"].get(
                key, x["scale_bar_length_um"]), "xiao2021 scale_bar_length 不符: %s" % im["file_name"])
            ck(im["geological_age"] == x["geological_age"]
               and im["locality"] == x["locality"], "xiao2021 时代/产地不符: %s" % im["file_name"])
            ck(im["specimen_id"] == spec[im["plate"]][im.get("panel") or im.get("letter")],
               "xiao2021 specimen_id 与图注表不符: %s" % im["file_name"])
            ck(im["image_quality"] == "", "xiao2021 image_quality 应留空: %s" % im["file_name"])
            ck(not re.search(r"\s(?:holotype|paratype)?\s*\S*ST[\w\-]*_\w+$", im["taxon_name"]),
               "xiao2021 taxon_name 仍含标本号: %s" % im["file_name"])
        else:
            pm = meta["xy2022"]["plate_meta"][im["plate"]]
            ck(im["geological_age"] == pm["geological_age"]
               and im["locality"] == pm["locality"]
               and im["scale_bar_length"] == pm["scale_bar_length_um"],
               "xy2022 时代/产地/比例尺不符: %s" % im["file_name"])
            corr = meta["xy2022"]["specimen_corrections"].get(
                "%s_%s" % (im["plate"], im.get("panel") or im.get("letter")))
            if corr:
                ck(im["specimen_id"] == corr["to"],
                   "xy2022 标本号修正未生效: %s" % im["file_name"])

    # 4) duplicate_group 重算
    def dk(s):
        return re.sub(r"\s+", "", str(s)).upper()
    groups = defaultdict(list)
    for im in imgs:
        groups[dk(im["specimen_id"])].append(im["file_name"].split("/", 1)[1][:-4])
    expect = {}
    multi = sorted((k, v) for k, v in groups.items() if len(v) > 1)
    for i, (k, names) in enumerate(multi, 1):
        expect["DUP%03d" % i] = names
    ck(expect == d["info"].get("duplicate_groups"),
       "duplicate_groups 与按 specimen_id 重算的不一致")
    got_dup = {im["file_name"].split("/", 1)[1][:-4]: im["duplicate_group"] for im in imgs}
    for gid, names in expect.items():
        for n in names:
            ck(got_dup[n] == gid, "duplicate_group 标注不符: %s" % n)
    ck(sum(1 for v in got_dup.values() if v) == sum(len(v) for v in expect.values()),
       "duplicate_group 非空计数不符")

    # 5) split
    split_of = {}
    for k in ("train", "val", "test"):
        for fn in splits[k]:
            split_of[fn] = SPLIT_FIELD[k]
    for im in imgs:
        ck(im["split"] == split_of.get(os.path.basename(im["file_name"])),
           "split 与 splits.json 不一致: %s" % im["file_name"])
    allf = splits["train"] + splits["val"] + splits["test"]
    ck(len(allf) == len(imgs) and len(set(allf)) == len(imgs),
       "splits.json 未覆盖全部面板或有重复")

    # 跨 split 组清单
    cs = []
    for gid, names in sorted(expect.items()):
        sp = sorted({split_of[n + ".png"] for n in names})
        if len(sp) > 1:
            cs.append({"duplicate_group": gid, "splits": sp, "panels": names})
    ck(cs == d["info"].get("duplicate_groups_cross_split"), "跨 split 重复组清单不一致")

    # 6) 版本号残留
    VER = re.compile(r"(?i)\bv\d+(?:\.\d+)?\b")
    for root, _dirs, files in os.walk(DS):
        for fn in files:
            ck(not VER.search(fn), "文件名含版本号: %s" % fn)
            if fn.endswith((".json", ".csv", ".yaml", ".md")):
                t = io.open(os.path.join(root, fn), encoding="utf-8", errors="replace").read()
                ck(not VER.search(t), "内容含版本号: %s" % fn)

    # 7) 被剔除面板不在 dataset/ 里
    delivered = {im["file_name"].split("/", 1)[1][:-4] for im in imgs}
    for e in d["info"]["excluded_panels"]:
        nm = "%s_%s_%s" % (e["source"], e["plate"], e["panel"])
        ck(nm not in delivered, "被剔除面板仍存在: %s" % nm)

    print("面板 %d / 标注 %d / 重复组 %d（跨 split %d）"
          % (len(imgs), len(d["annotations"]), len(expect), len(cs)))
    print("空值统计: " + ", ".join(
        "%s=%d" % (f, sum(1 for im in imgs if im.get(f) in ("", None))) for f in FIELDS))
    if fails:
        print("\n失败 %d 项:" % len(fails))
        for f in fails[:40]:
            print("   ", f)
        return 1
    print("元数据审计全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())

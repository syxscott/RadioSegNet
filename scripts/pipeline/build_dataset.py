# -*- coding: utf-8 -*-
"""从三批管线产出生成最终交付数据集 dataset/。

用法:
    conda run -n dev python scripts/pipeline/build_dataset.py           # 若 dataset/annotations.json 已存在则拒绝覆盖
    conda run -n dev python scripts/pipeline/build_dataset.py --force   # 覆盖（旧 annotations.json 备份到 backups/）

输出（全部落在 dataset/，无版本号、无三级目录、无过程文件）:
    dataset/annotations.json   合并 COCO（三批合一，file_name 指向 images/）
    dataset/images/*.png       全部面板像素（平铺，不按文献分目录，统一 8-bit 灰度）
    dataset/splits.json        按文献隔离的 train/val/test
    dataset/metadata.csv       逐图一行的 15 字段元数据平表

图像元数据（15 字段，同时写入 annotations.json 的 images[] 与 metadata.csv）:
    image_id / publication_id / plate_id / specimen_id / taxon_name /
    geological_age / locality / SEM_instrument / magnification /
    pixel_size / scale_bar_length / image_quality / completeness /
    duplicate_group / split

    取值来源全部是**显式输入表** data/interim/dataset_metadata.json 与
    data/interim/xiao2021_specimens.json（图注派生），不含任何推断填充；
    逐字段的出处写在 dataset/README.md 与输入表自身的 *_source 键里。

标签集不在本脚本产出：dataset/labels.yaml 与 dataset/labels.csv 由人工维护，
是标签口径的唯一真值来源（手工改过不会被本脚本覆盖）。

数据处理规则（均来自项目文档，非本脚本自创）:
  1. 面板切分经核验为错的（panel_split_status=verified_wrong_mask 且 annotation_valid=false）
     整块剔除，不进数据集 —— 报告 §6.1
  2. orientation_known=false 的面板，其腹/背翼标注按「标注手册 §2.3」不得进入训练集，
     故在数据集中剔除这些翼标注（面板本身与其余标注保留）
  3. 其余标注原样保留，不改写任何 segmentation / area / bbox
"""
import os, io, json, shutil, sys, hashlib, argparse, re, csv
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ann_norm as AN

PROJ = r"D:\文档\硕士\学习\RadioSegNet"
PROD = os.path.join(PROJ, "data", "production")
INTERIM = os.path.join(PROJ, "data", "interim")
DS = os.path.join(PROJ, "dataset")
IMG = os.path.join(DS, "images")
PLATES = os.path.join(PROJ, "data", "plates")

BATCHES = [
    ("xiao2017", os.path.join(PROD, "xiao2017")),
    ("xiao2021", os.path.join(PROD, "xiao2021")),
    ("xy2022", os.path.join(PROD, "xy2022")),
]
WING_CATS = {"ventral_wing", "dorsal_wing"}

import numpy as np
from PIL import Image

VER_TOK = re.compile(r"(?i)\bv\d+(?:\.\d+)?\b")

# ---- 15 字段（顺序即 metadata.csv 的列序，image_id 在前） ----
META_FIELDS = [
    "image_id", "publication_id", "plate_id", "specimen_id", "taxon_name",
    "geological_age", "locality", "SEM_instrument", "magnification",
    "pixel_size", "scale_bar_length", "image_quality", "completeness",
    "duplicate_group", "split",
]
CSV_COLUMNS = ["image_id", "file_name"] + META_FIELDS[1:]

# split 字段取值（用户给的表）与 splits.json 键名的对应关系
SPLIT_FIELD = {"train": "train", "val": "validation", "test": "test"}


def sanitize(o):
    """递归剥离散文里的版本号标记（数据集本身不带版本号）。"""
    if isinstance(o, str):
        t = VER_TOK.sub("", o)
        return re.sub(r"[ \t]{2,}", " ", t)
    if isinstance(o, list):
        return [sanitize(x) for x in o]
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    return o


def read_json(p):
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_inventory():
    inv = read_json(os.path.join(PROJ, "data", "inventory", "inventory.json"))
    out = {}
    for key in ("xiao2017", "tianli"):
        for e in inv[key]:
            out[(e["plate"], str(e["panel"]))] = e["bbox"]
    return out


def panel_pixels(batch, img, bbox_map):
    """返回 (源图路径, crop_box)；crop_box 为 None 表示整图即面板。"""
    if batch == "xiao2021":
        p = os.path.join(PROD, "xiao2021", img["plate"], "panels",
                         "%s_%s.png" % (img["plate"], img["letter"]))
        return p, None
    key = (img["plate"], str(img["panel"]))
    if key not in bbox_map:
        raise KeyError("inventory 无此面板: %s %s" % key)
    if batch == "xiao2017":
        src = os.path.join(PLATES, "xiao2017_fig%s.png" % img["plate"][-1])
    else:
        src = os.path.join(PLATES, "%s.png" % img["plate"])
    x, y, w, h = bbox_map[key]
    return src, (x, y, x + w, y + h)


def to_gray(im):
    """统一为 8-bit 灰度；仅当三个通道逐像素完全相同时才允许从 RGB 转换。"""
    if im.mode == "L":
        return im, "L"
    if im.mode == "RGB":
        r = im.getchannel("R").tobytes()
        g = im.getchannel("G").tobytes()
        b = im.getchannel("B").tobytes()
        if r != g or g != b:
            raise ValueError("源图含真实彩色，无法无损转灰度: %s" % im.filename)
        return im.convert("L"), "RGB->L"
    return im.convert("L"), "%s->L" % im.mode


# ------------------------------------------------------------------ 元数据
def specimen_id_of(raw):
    """标本号归一化：去馆藏前缀 LGFEC、压缩空白。原始著录串保留在 images[].specimen。"""
    t = re.sub(r"\s+", " ", str(raw)).strip()
    return re.sub(r"^LGFEC\s+", "", t)


def dup_key(sid):
    """重复分组的比较键：去空白 + 大写（保留 - 与 _，因为 ST1-3_054 与 ST1-3_i025 是不同标本）。"""
    return re.sub(r"\s+", "", str(sid)).upper()


def x2021_taxon_name(raw):
    """xiao2021 的 taxon 字段把标本号（与 holotype/paratype）拼在了学名后面，这里剥掉。

    **v6 修复**：旧实现先剥 "holotype/paratype + 标本号"，再用 `
    re.sub(r"\s+\S+$", "")` 剥末尾词 —— 对 "… sp. nov. holotype ST1-2_i011"
    会先得到 "… sp. nov."，再被第二步剥成 "… sp."，16 个面板的学名被截坏
    （"Longtanella edamame sp." vs "… sp. nov." 并存）。现在第二步只剥**标本号**
    （含 - 或 _ 且以数字结尾的 token），"sp. nov." / "sp. 3" 这类学名单词保留。
    """
    s = str(raw).strip()
    s = re.sub(r"\s+(?:holotype|paratype)\s+\S+$", "", s)
    s = re.sub(r"\s+[\w.]*(?:[-_][\w.]*)\d[\w.]*$", "", s)
    return s.strip()


def build_meta_resolver(meta):
    """返回 (batch, im) -> dict(15 字段中除 image_id/split/duplicate_group 外的字段)。"""
    pub = meta["publication"]
    x17 = meta["xiao2017"]
    x21 = meta["xiao2021"]
    x22 = meta["xy2022"]

    x17_block = {}
    for b in x17["blocks"]:
        for p in b["panels"]:
            x17_block[(b["plate"], p)] = b

    x21_spec = read_json(os.path.join(INTERIM, "xiao2021_specimens.json"))

    def resolve(batch, im):
        at = im.get("attributes") or {}
        ill = at.get("illumination")
        plate = im.get("plate")
        panel = im.get("panel") or im.get("letter")
        out = {
            "publication_id": pub[batch]["publication_id"],
            "plate_id": plate,
            "magnification": meta.get("magnification_all"),
            "SEM_instrument": pub[batch]["sem_instrument"] if ill == "SEM" else "",
            "pixel_size": at.get("pixel_size_um"),
            "image_quality": "",
            "completeness": {"complete": "complete",
                             "partial": "partially_broken"}.get(at.get("specimen_state"), ""),
        }

        if batch == "xiao2017":
            blk = x17_block.get((plate, panel))
            if blk is None:
                raise KeyError("xiao2017 图注分块表缺面板 %s_%s" % (plate, panel))
            out["geological_age"] = blk["geological_age"]
            out["locality"] = blk["locality"]
            out["scale_bar_length"] = x17["scale_bar_length_um"][plate]
            out["taxon_name"] = str(im.get("taxon") or "").strip()
            out["specimen_id"] = specimen_id_of(im.get("specimen"))

        elif batch == "xiao2021":
            out["geological_age"] = x21["geological_age"]
            out["locality"] = x21["locality"]
            out["scale_bar_length"] = x21["scale_bar_length_um_exceptions"].get(
                "%s_%s" % (plate, panel), x21["scale_bar_length_um"])
            out["taxon_name"] = x2021_taxon_name(im.get("taxon"))
            sid = x21_spec.get(plate, {}).get(panel)
            if sid is None:
                raise KeyError("xiao2021 图注标本表缺面板 %s_%s" % (plate, panel))
            out["specimen_id"] = specimen_id_of(sid)

        else:  # xy2022
            pm = x22["plate_meta"][plate]
            out["geological_age"] = pm["geological_age"]
            out["locality"] = pm["locality"]
            out["scale_bar_length"] = pm["scale_bar_length_um"]
            out["taxon_name"] = str(im.get("taxon") or "").strip()
            key = "%s_%s" % (plate, panel)
            corr = x22["specimen_corrections"].get(key)
            out["specimen_id"] = specimen_id_of(corr["to"] if corr else im.get("specimen"))

        # image_quality：xiao2017 / xy2022 有 panel_quality + extra_status；xiao2021 无源（留空）
        if batch != "xiao2021":
            pq = im.get("panel_quality")
            es = im.get("extra_status")
            if es == "skipped_nonuniform_background":
                out["image_quality"] = "nonuniform_background"
            elif pq == "low_fill":
                out["image_quality"] = "low_fill"
            elif pq == "ok" and es in ("ok", None):
                out["image_quality"] = "good"
        return out

    return resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="覆盖已存在的 dataset/annotations.json")
    args = ap.parse_args()

    ann_path = os.path.join(DS, "annotations.json")
    if os.path.exists(ann_path) and not args.force:
        print("dataset/annotations.json 已存在；加 --force 才会重建（旧文件会先备份）。")
        return 2

    bbox_map = load_inventory()
    meta = read_json(os.path.join(INTERIM, "dataset_metadata.json"))
    resolve_meta = build_meta_resolver(meta)
    os.makedirs(IMG, exist_ok=True)

    merged_images, merged_anns = [], []
    categories = None
    infos = []
    excluded_panels = []
    dropped_wings = defaultdict(list)
    stats = {}
    new_id = 1
    ann_id = 1

    for batch, bdir in BATCHES:
        coco = read_json(os.path.join(bdir, "coco_full.json"))
        if categories is None:
            categories = coco["categories"]
        else:
            assert coco["categories"] == categories, "三批 categories 不一致"
        infos.append({"batch": batch, "info": coco.get("info", {})})

        cat = {c["id"]: c["name"] for c in coco["categories"]}
        byimg = defaultdict(list)
        for a in coco["annotations"]:
            byimg[a["image_id"]].append(a)

        n_img = n_ann = n_drop = 0
        for im in coco["images"]:
            at = im.get("attributes") or {}
            if im.get("panel_split_status") == "verified_wrong_mask" or at.get("annotation_valid") is False:
                excluded_panels.append({"source": batch, "plate": im.get("plate"),
                                        "panel": im.get("panel") or im.get("letter"),
                                        "reason": "panel_split_status=verified_wrong_mask, annotation_valid=false"})
                continue

            src, box = panel_pixels(batch, im, bbox_map)
            if not os.path.exists(src):
                raise FileNotFoundError(src)
            if batch == "xiao2021":
                ident = "%s_%s_%s" % (batch, im["plate"], im["letter"])
            else:
                ident = "%s_%s_%s" % (batch, im["plate"], im["panel"])
            fname = "images/%s.png" % ident
            dst = os.path.join(DS, fname.replace("/", os.sep))
            with Image.open(src) as im2:
                if box:
                    im2 = im2.crop(box)
                im2, _mode = to_gray(im2)
                im2.save(dst)

            newim = dict(im)
            newim["id"] = new_id
            newim["file_name"] = fname
            newim["source"] = batch
            newim.update(resolve_meta(batch, im))
            # 手册 AT11：orientation_known=false 时 dorsal_side 置 null。
            # 这些面板的翼侧别未经 a-rod 验证（info.issues 中 39 条
            # usable_for_training=false），翼标注已按 §2.3 剔除，但旧版把
            # dorsal_side 属性原样留着 —— attr 实验因此把它当标签训练/统计
            # （v6 修复：与已剔除的翼标注保持同一口径）。
            if at.get("orientation_known") is False:
                newim["attributes"] = dict(at, dorsal_side=None)
            newim["image_id"] = new_id
            merged_images.append(newim)
            n_img += 1

            orient_ok = at.get("orientation_known", True)
            for a in byimg.get(im["id"], []):
                if orient_ok is False and cat.get(a["category_id"]) in WING_CATS:
                    dropped_wings[batch].append(
                        {"panel": "%s_%s" % (im.get("plate"), im.get("panel") or im.get("letter")),
                         "category": cat[a["category_id"]], "annotation_id": a["id"]})
                    n_drop += 1
                    continue
                na = dict(a)
                na["id"] = ann_id
                na["image_id"] = new_id
                merged_anns.append(na)
                ann_id += 1
                n_ann += 1
            new_id += 1
        stats[batch] = {"images": n_img, "annotations": n_ann, "dropped_wing_annotations": n_drop}
        print("[%s] images=%d annotations=%d dropped_wings=%d" % (batch, n_img, n_ann, n_drop))

    # ---- 重复图像分组（在交付面板上全量重算） ----
    groups = defaultdict(list)
    for im in merged_images:
        groups[dup_key(im["specimen_id"])].append(im)
    dup_groups = {}
    n_dup_panels = 0
    multi = sorted((k, v) for k, v in groups.items() if len(v) > 1)
    for i, (k, members) in enumerate(multi, 1):
        gid = "DUP%03d" % i
        dup_groups[gid] = [m["file_name"].split("/", 1)[1][:-4] for m in members]
        for m in members:
            m["duplicate_group"] = gid
            n_dup_panels += 1
    for im in merged_images:
        im.setdefault("duplicate_group", "")

    # ---- splits：按文献隔离（键名保持 train/val/test；split 字段写 train/validation/test） ----
    per = defaultdict(list)
    for im in merged_images:
        per[im["source"]].append(os.path.basename(im["file_name"]))
    splits = {
        "policy": "literature-isolated: no source literature spans two splits "
                  "(外部测试集按文献隔离)",
        "note": "Default suggestion. xiao2017 is the smallest and morphologically distinct "
                "(spumellarian Dalongicaepa) source, so it serves as the external test set; "
                "xiao2021 is the validation set; xy2022 is the training set. "
                "Edit freely - just keep each literature within one split.",
        "field_values": SPLIT_FIELD,
        "train": sorted(per["xy2022"]),
        "val": sorted(per["xiao2021"]),
        "test": sorted(per["xiao2017"]),
    }
    split_of = {}
    for key in ("train", "val", "test"):
        for fn in splits[key]:
            split_of[fn] = SPLIT_FIELD[key]
    for im in merged_images:
        im["split"] = split_of[os.path.basename(im["file_name"])]

    # 跨 split 的重复组（同一标本同时落在两个 split —— 评估泄漏风险，必须在 README 点名）
    cross_split = []
    for gid, names in sorted(dup_groups.items()):
        sp = sorted({split_of[n + ".png"] for n in names})
        if len(sp) > 1:
            cross_split.append({"duplicate_group": gid, "splits": sp, "panels": names})

    info = {
        "project": "RadioSegNet",
        "dataset": "RadioSeg-Albaillellaria",
        "description": "Permian radiolarian reference annotation dataset (instance segmentation "
                       "+ image-level attributes + landmarks + derived morphometrics).",
        "sources": [
            {"batch": "xiao2017", "source": "Xiao et al. 2017a micro-XCT, Fig. 1-2",
             "panels": stats["xiao2017"]["images"]},
            {"batch": "xiao2021", "source": "Xiao et al. 2021 Sci Rep 11:6831 Figs S2-S5",
             "panels": stats["xiao2021"]["images"]},
            {"batch": "xy2022", "source": "Xiao Yifan (2022) PhD dissertation, China University of "
                                          "Geosciences (Wuhan), Plates 1-32",
             "panels": stats["xy2022"]["images"]},
        ],
        "method": "full label-set annotation (core + zone + aux + derived + landmarks + attributes)",
        "status": "PROVISIONAL - algorithm-assisted, needs expert review",
        "license_note": "Source literature plates are for INTERNAL RESEARCH USE ONLY. "
                        "Do not redistribute the plate images with the dataset.",
        "metadata_fields": META_FIELDS,
        "metadata_units": {
            "pixel_size": "um per pixel (from the detected scale bar of the panel raster)",
            "scale_bar_length": "um (length the scale bar stands for)",
            "magnification": "x (not stated in any of the three sources; left empty)",
            "image_quality": "good | low_fill | nonuniform_background (empty where the source "
                             "pipeline produced no quality column)",
            "completeness": "complete | partially_broken (no severely_broken instance exists)",
            "duplicate_group": "DUPnnn for specimens illustrated more than once, empty otherwise",
            "split": "train | validation | test",
        },
        "metadata_sources": {
            "publication_id": "DOI printed on the first page of each paper; the thesis has no DOI "
                              "and uses the local identifier CUG-PhD-2022-XiaoYifan",
            "SEM_instrument": "Materials and methods of each source; filled only for SEM panels "
                              "(micro-XCT panels used SkyScan 1172, TLM panel instrument not stated)",
            "geological_age": "figure captions; empty for xy2022 plates 22-32 whose captions do "
                              "not state an age",
            "locality": "figure captions",
            "scale_bar_length": "figure captions (xiao2017: declared in the caption only, no bar "
                                "in the raster); xiao2021 S2_N is the 50 um exception",
            "pixel_size": "um_per_px measured from the detected scale bar (xiao2017 has no bar in "
                          "the raster, so pixel_size is empty there)",
            "specimen_id": "normalized specimen number (collection prefix LGFEC dropped); the "
                           "verbatim string stays in images[].specimen",
            "image_quality": "mapped from panel_quality / extra_status",
            "completeness": "mapped from attributes.specimen_state",
            "duplicate_group": "recomputed on the delivered panels by normalized specimen_id",
            "split": "from dataset/splits.json (train/val/test -> train/validation/test)",
        },
        "excluded_panels": excluded_panels,
        "dropped_wing_annotations": {k: v for k, v in dropped_wings.items() if v},
        "duplicate_groups": dup_groups,
        "duplicate_groups_cross_split": cross_split,
        "caveats": [b["info"].get("caveat") for b in infos if b["info"].get("caveat")],
        "not_applicable": infos[-1]["info"].get("not_applicable"),
        "issues": infos[-1]["info"].get("issues", []),
        "issue_counts": infos[-1]["info"].get("issue_counts", {}),
        "wing_side_caveat": infos[-1]["info"].get("wing_side_caveat"),
    }

    # ---- 标注规范化（修掉本轮实验暴露的三类标注缺陷） ----
    cat_name = {c["id"]: c["name"] for c in categories}
    cat_id = {c["name"]: c["id"] for c in categories}
    n_before = len(merged_anns)

    merged_anns, merge_log = AN.merge_multi_instance(merged_images, merged_anns, cat_name)
    merged_anns, bnd_log = AN.recompute_boundary(merged_images, merged_anns, cat_name, cat_id)

    # 重新编号（合并/新增后 id 必须连续且唯一）
    merged_anns.sort(key=lambda x: (x["image_id"], x["category_id"]))
    for i, a in enumerate(merged_anns, 1):
        a["id"] = i

    categories = AN.task_groups(categories)

    bnd_by_src = defaultdict(list)
    for e in bnd_log:
        im = next(i for i in merged_images if i["id"] == e["image_id"])
        bnd_by_src[im["source"]].append(e["boundary_px"])
    bnd_summary = {k: {"panels": len(v), "mean_px": round(float(np.mean(v)), 1),
                       "median_px": float(np.median(v)), "min": int(min(v)), "max": int(max(v))}
                   for k, v in bnd_by_src.items()}

    info["annotation_normalization"] = {
        "merged_multi_instance": {
            "classes": list(AN.MERGE_CLASSES),
            "groups_merged": len(merge_log),
            "detail": merge_log,
            "reason": "《标注手册》要求 shell/apical_portion 每标本 1 条；"
                      "实测 xiao2021 有 13 个面板 shell 是 2-4 条、1 个面板 apical_portion 2 条，"
                      "已按掩膜并集合并为 1 条。"
                      "**aperture 不合并** —— 手册 §4.6 规定其实例数为 0-2"
                      "（Takemura 1999 记录 Follicucullus 有两个开口），"
                      "xy2022 那 10 个面板的 2 条 aperture 是合法的，保留。",
        },
        "recomputed_shell_boundary": {
            "rule": "shell & ~erode(shell, 3x3)，即 1 px 壳壁带，三个来源统一重算",
            "reason": "原数据三个来源线宽差三个数量级（xy2022 2588 px/面板、xiao2017 1015、"
                      "xiao2021 0.4 —— 后者等于没有），边界任务的 Dice 因此不可比。",
            "per_source": bnd_summary,
            "caveat": "1 px 带在不同分辨率下物理宽度不同，边界 Dice 只在同一来源内可比；"
                      "跨来源请用容差边界 F1（容忍 2 px）。",
        },
        "annotations_before": n_before,
        "annotations_after": len(merged_anns),
    }
    info["attribute_evaluability"] = AN.mark_batch_constant_attributes(merged_images)
    info["attribute_evaluability_note"] = (
        "constant=true 表示该属性在某个来源内是常量（按批次填的，不是逐面板观测），"
        "不能当分类目标；all_null=true 表示该来源整列为空。"
        "实测：preservation 在 xy2022 全 moderate、在 xiao2021/xiao2017 全 good；"
        "dimorphism_type 在 xy2022/xiao2017 全 unknown；perforation 与 pore_status 在 xiao2021 整列为空。"
    )

    info = sanitize(info)
    coco = {"info": info, "categories": categories,
            "images": merged_images, "annotations": merged_anns}

    if os.path.exists(ann_path):
        bak_dir = os.path.join(PROJ, "backups", "dataset_snapshot")
        os.makedirs(bak_dir, exist_ok=True)
        shutil.copy2(ann_path, os.path.join(bak_dir, "annotations.json"))
        print("旧 annotations.json 已备份到 backups/dataset_snapshot/")

    with io.open(ann_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(coco, ensure_ascii=False))

    with io.open(os.path.join(DS, "splits.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(splits, ensure_ascii=False, indent=1))

    # ---- metadata.csv（逐图一行，15 字段 + file_name） ----
    csv_path = os.path.join(DS, "metadata.csv")
    with io.open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        for im in sorted(merged_images, key=lambda x: x["id"]):
            row = {"image_id": im["image_id"],
                   "file_name": im["file_name"].split("/", 1)[1]}
            for k in META_FIELDS[1:]:
                v = im.get(k, "")
                row[k] = "" if v is None else v
            w.writerow([row[c] for c in CSV_COLUMNS])

    catmap = {c["id"]: c["name"] for c in categories}
    cn = Counter()
    for a in merged_anns:
        cn[catmap[a["category_id"]]] += 1

    print()
    print("面板总数: %d   标注总数: %d   类别: %d" % (len(merged_images), len(merged_anns), len(categories)))
    print("剔除错切面板: %d" % len(excluded_panels))
    print("剔除翼标注(orientation_known=false): %d" % sum(len(v) for v in dropped_wings.values()))
    print("重复组: %d 组 / %d 面板，其中跨 split 的 %d 组" % (len(dup_groups), n_dup_panels, len(cross_split)))
    for c in cross_split:
        print("   跨 split:", c["duplicate_group"], c["splits"], c["panels"])
    print("类别计数:")
    for k, v in cn.most_common():
        print("   %-22s %5d" % (k, v))
    print("splits: train=%d val=%d test=%d" % (len(splits["train"]), len(splits["val"]), len(splits["test"])))
    print("annotations.json sha256:", sha256(ann_path))
    print("metadata.csv     sha256:", sha256(csv_path))
    return 0


if __name__ == "__main__":
    sys.exit(main())

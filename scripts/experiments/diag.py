# -*- coding: utf-8 -*-
"""平凡解对照 + 线宽诊断：给所有绝对数字一个参照系。

    python diag.py --out results/diag.json

**v4 修复**：v3 解包了 masks 却完全没用，补零区（32.8% 像素）仍在拉偏
class_pixel_pct 和 trivial_majority_class_IoU；而且只跑 literature/indomain，
漏了 specimen。现在三个划分都跑，且所有统计都按 masks 过滤补零区。
"""
import os, json, argparse
import numpy as np
import rsdata
from common import atomic_write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--split-seed", type=int, default=20261223,
                    help="划分种子（必须与 run.py/run_mt.py/adapt.py 的 --split-seed 一致）")
    ap.add_argument("--no-dedup", action="store_true",
                    help="literature 划分下保留与 val/test 重复标本的面板（默认剔除）")
    ap.add_argument("--out", default="results/diag.json")
    a = ap.parse_args()

    coco = rsdata.load_coco()
    names = rsdata.class_names(coco)
    imgs, multi, masks, ids = rsdata.prepare(a.size)
    idpos = {v: i for i, v in enumerate(ids)}
    out = {"size": a.size, "split_seed": a.split_seed, "dedup": not a.no_dedup,
           "dataset_sha": rsdata.dataset_sha(), "class_names": names, "splits": {}}

    for mode in ("literature", "plateheldout", "specimen"):
        if mode == "specimen":
            sp = rsdata.specimen_groups(coco, seed=a.split_seed)
        else:
            sp = rsdata.split_ids(coco, mode, seed=a.split_seed, dedup=not a.no_dedup)
        d = {}
        for nm in ("train", "val", "test"):
            pos = [idpos[v] for v in sp[nm]]
            sub = multi[pos]                 # [n, C, s, s] bool
            msk = masks[pos]                 # [n, s, s] bool
            # 逐类像素数：只统计有效区
            px = np.array([int((sub[:, c] & msk).sum()) for c in range(len(names))])
            total = int(msk.sum())
            # 背景也是多数类候选：旧版只取 17 个前景类的 px.max()，
            # 而 9 个 split 的背景都是最大类，literature/test 因此报 0.1916
            #  instead of 真背景 IoU 0.6486。
            fg_union = int((sub.any(axis=1) & msk).sum())
            px_with_bg = np.concatenate([[total - fg_union], px])
            d[nm] = {
                "panels": len(pos),
                "valid_pixels": total,
                "class_pixel_pct": {names[c]: round(100.0 * px[c] / max(1, total), 4)
                                    for c in range(len(names))},
                "class_px_per_panel": {names[c]: round(float(px[c]) / max(1, len(pos)), 2)
                                       for c in range(len(names))},
                "trivial_all_background_mIoU": 0.0,
                "trivial_majority_class": ("background" if int(px_with_bg.argmax()) == 0
                                            else names[int(px_with_bg.argmax()) - 1]),
                "trivial_majority_class_IoU": round(float(px_with_bg.max() / max(1, total)), 4),
            }
        out["splits"][mode] = d

    # 线宽诊断：shell_boundary 的逐面板像素数（按来源，只算有效区）
    bidx = names.index("shell_boundary")
    lw = {}
    for src in ("xiao2017", "xiao2021", "xy2022"):
        pos = [idpos[im["id"]] for im in coco["images"] if im["source"] == src]
        bpx = np.array([int((multi[i, bidx] & masks[i]).sum()) for i in pos])
        area = np.array([int((multi[i].any(0) & masks[i]).sum()) for i in pos])
        lw[src] = {
            "panels": len(pos),
            "boundary_px_per_panel_mean": round(float(bpx.mean()), 2),
            "boundary_px_per_panel_median": float(np.median(bpx)),
            "boundary_px_per_panel_max": int(bpx.max()),
            "fg_px_per_panel_mean": round(float(area.mean()), 1),
            "boundary_pct_of_fg": round(100.0 * bpx.sum() / max(1, area.sum()), 3),
        }
    out["shell_boundary_line_width_by_source"] = lw

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    atomic_write_json(a.out, out)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""平凡解对照 + 线宽诊断：给所有绝对数字一个参照系。

    python diag.py --out results/diag.json
"""
import os, io, json, argparse
import numpy as np
import rsdata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--out", default="results/diag.json")
    a = ap.parse_args()

    coco = rsdata.load_coco()
    names = rsdata.class_names(coco)
    imgs, labs, masks, ids = rsdata.prepare(a.size)
    idpos = {v: i for i, v in enumerate(ids)}
    out = {"size": a.size, "class_names": names, "splits": {}}

    for mode in ("literature", "indomain"):
        sp = rsdata.split_ids(coco, mode)
        d = {}
        for nm in ("train", "val", "test"):
            pos = [idpos[v] for v in sp[nm]]
            sub = labs[pos]
            hist = np.bincount(sub.ravel(), minlength=len(names) + 1)
            total = hist.sum()
            d[nm] = {
                "panels": len(pos),
                "pixels": int(total),
                "class_pixel_pct": {names[c - 1]: round(100.0 * hist[c] / total, 4)
                                    for c in range(1, len(names) + 1)},
                "class_px_per_panel": {names[c - 1]: round(float(hist[c]) / max(1, len(pos)), 2)
                                       for c in range(1, len(names) + 1)},
                "trivial_all_background_mIoU": 0.0,
                "trivial_majority_class_IoU": round(float(hist[1:].max() / total), 4),
            }
        out["splits"][mode] = d

    # 线宽诊断：shell_boundary 的逐面板像素数与面板面积（按来源）
    bidx = names.index("shell_boundary") + 1
    lw = {}
    for src in ("xiao2017", "xiao2021", "xy2022"):
        pos = [i for i, v in enumerate(ids) if coco["images"][v - 1]["source"] == src] \
            if False else [i for i, im in enumerate(coco["images"]) if im["source"] == src]
        pos = [idpos[coco["images"][i]["id"]] for i in pos]
        sub = labs[pos]
        bpx = (sub == bidx).sum(axis=(1, 2))
        area = (sub > 0).sum(axis=(1, 2))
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
    json.dump(out, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1)[:4000])


if __name__ == "__main__":
    main()

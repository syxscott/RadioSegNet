# -*- coding: utf-8 -*-
"""属性任务的多数类基线（不训练，直接由 GT 统计）。

    python attr_baseline.py --out results/attr_majority_baseline.json

每个 split（literature / plateheldout / specimen）的 train/val/test 下，
对 10 个属性逐个算「永远预测多数类」的 accuracy 与 macroF1（口径与
run.py 的 macro_f1 一致：只在 GT 出现过的类上平均）。**不看模型预测**，
只依赖 dataset 与划分，因此与硬件/训练种子无关。

用途：判断属性模型是否真的学到了东西 —— 若模型 macroF1 不高于多数类基线，
说明该属性上模型等同于常量预测。
"""
import os, io, json, argparse
from collections import Counter
import numpy as np
import rsdata
from common import macro_f1


def majority_stats(values):
    vals = [str(v) for v in values if v is not None]
    if not vals:
        return None
    cnt = Counter(vals)
    maj, n_maj = cnt.most_common(1)[0]
    vocab = sorted(cnt)
    idx = {v: i for i, v in enumerate(vocab)}
    g = np.array([idx[v] for v in vals], dtype=np.int64)
    p = np.full_like(g, idx[maj])
    f1p, f1a, pres = macro_f1(p, g, len(vocab))
    return {"n": len(vals), "values": dict(cnt), "majority": maj,
            "majority_acc": round(n_maj / len(vals), 4),
            "majority_macroF1": None if f1p is None else round(float(f1p), 4),
            "n_classes": len(vocab)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-seed", type=int, default=20261223)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--out", default="results/attr_majority_baseline.json")
    a = ap.parse_args()

    coco = rsdata.load_coco()
    rows = rsdata.attributes(coco)
    byid = {r["id"]: r for r in rows}
    out = {"split_seed": a.split_seed, "dedup": not a.no_dedup,
           "definition": "constant majority-class predictor; macroF1 over GT-present classes",
           "splits": {}}
    for mode in ("literature", "plateheldout", "specimen"):
        sp = (rsdata.specimen_groups(coco, seed=a.split_seed) if mode == "specimen"
              else rsdata.split_ids(coco, mode, seed=a.split_seed,
                                    dedup=not a.no_dedup))
        m = {}
        for nm in ("train", "val", "test"):
            sub = [byid[i] for i in sp[nm]]
            m[nm] = {}
            for k in rsdata.ATTR_KEYS:
                st = majority_stats([r.get(k) for r in sub])
                if st is not None:
                    m[nm][k] = st
        out["splits"][mode] = m

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for mode in ("literature", "plateheldout", "specimen"):
        print("==", mode)
        for k in rsdata.ATTR_KEYS:
            tr = out["splits"][mode]["train"].get(k)
            va = out["splits"][mode]["val"].get(k)
            te = out["splits"][mode]["test"].get(k)
            def s(x):
                return "—" if x is None else "%.4f(n=%d,acc=%.4f)" % (
                    x["majority_macroF1"], x["n"], x["majority_acc"])
            print("  %-20s val %-28s test %s" % (k, s(va), s(te)))
    print("->", a.out, flush=True)


if __name__ == "__main__":
    main()

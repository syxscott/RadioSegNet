# -*- coding: utf-8 -*-
"""属性任务的多数类基线（不训练，直接由 GT 统计）。

    python attr_baseline.py --out results/attr_majority_baseline.json

两种口径：

  * **train_majority（正式基线）**：多数类与类别词表都**只由 train 决定**；固定
    预测该多数类，在 val / test 上评估。词表外（OOV）取值按 run.py 的同一规则剔除，
    并记录 n_oov / oov_values / oov_ratio 以暴露「只剩多少样本可评」。macroF1 只在
    GT 出现过的类上平均（同 common.macro_f1）。
  * split_majority_descriptive：每个 split 各自取自己的多数类。**会用到 val/test
    的标签分布，不能当预测基线**，只用于描述各 split 内部的类别分布。

用途：模型 macroF1 不高于 train_majority 基线 -> 该属性上模型不优于常量预测。
**不看模型预测**，只依赖 dataset 与划分，与硬件 / 训练种子无关。
"""
import os, io, json, argparse
from collections import Counter
import numpy as np
import rsdata
from common import macro_f1


def split_majority_stats(values):
    """单个 split 内部的多数类统计（描述用，不是预测基线）。"""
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


def train_majority_eval(train_vals, eval_vals):
    """train 定词表 + 多数类，固定预测，在 eval 上评估（OOV 剔除并计数）。"""
    tr = [str(v) for v in train_vals if v is not None]
    if not tr:
        return None
    cnt = Counter(tr)
    vocab = sorted(cnt)
    idx = {v: i for i, v in enumerate(vocab)}
    # 计数并列时取字典序最小者，保证可复现（Counter.most_common 依赖插入顺序）
    maj = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    # 只统计「有标注」的样本（值为 None = 该面板未标这个属性，既不算 OOV 也不进评估）
    raw = [str(v) for v in eval_vals if v is not None]
    oov = Counter(v for v in raw if v not in idx)
    kept = [v for v in raw if v in idx]
    out = {"train_majority": maj, "train_vocab": vocab, "train_n": len(tr),
           "n_total": len(raw), "n_kept": len(kept),
           "n_oov": sum(oov.values()), "oov_values": dict(oov),
           "oov_ratio": round(sum(oov.values()) / max(1, len(raw)), 4)}
    if not kept:
        out["majority_acc"] = None
        out["majority_macroF1"] = None
        return out
    g = np.array([idx[v] for v in kept], dtype=np.int64)
    p = np.full_like(g, idx[maj])
    f1p, _f1a, _pres = macro_f1(p, g, len(vocab))
    out["majority_acc"] = round(float((p == g).mean()), 4)
    out["majority_macroF1"] = None if f1p is None else round(float(f1p), 4)
    out["eval_majority"] = sorted(Counter(kept).items(),
                                  key=lambda kv: (-kv[1], kv[0]))[0][0]
    return out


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
           "definition": ("majority class and vocabulary chosen on TRAIN only; "
                          "fixed prediction evaluated on val/test; OOV excluded "
                          "(same rule as run.py); macroF1 over GT-present classes"),
           "splits": {}}
    for mode in ("literature", "plateheldout", "specimen"):
        sp = (rsdata.specimen_groups(coco, seed=a.split_seed) if mode == "specimen"
              else rsdata.split_ids(coco, mode, seed=a.split_seed,
                                    dedup=not a.no_dedup))
        tm = {}
        for k in rsdata.ATTR_KEYS:
            tr = [byid[i].get(k) for i in sp["train"]]
            if not any(v is not None for v in tr):
                continue
            va = train_majority_eval(tr, [byid[i].get(k) for i in sp["val"]])
            te = train_majority_eval(tr, [byid[i].get(k) for i in sp["test"]])
            tm[k] = {"train_majority": va["train_majority"], "val": va, "test": te}
        sm = {}
        for nm in ("train", "val", "test"):
            sub = [byid[i] for i in sp[nm]]
            sm[nm] = {}
            for k in rsdata.ATTR_KEYS:
                st = split_majority_stats([r.get(k) for r in sub])
                if st is not None:
                    sm[nm][k] = st
        out["splits"][mode] = {"train_majority": tm,
                               "split_majority_descriptive": sm}

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with io.open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for mode in ("literature", "plateheldout", "specimen"):
        print("==", mode, "(train-majority baseline)")
        for k, v in out["splits"][mode]["train_majority"].items():
            def s(x):
                if x["majority_macroF1"] is None:
                    return "-" if x["n_kept"] == 0 else "%.4f" % x["majority_macroF1"]
                return "%.4f(n_kept=%d,oov=%d)" % (
                    x["majority_macroF1"], x["n_kept"], x["n_oov"])
            print("  %-20s maj=%-24s val %-28s test %s" % (
                k, v["train_majority"], s(v["val"]), s(v["test"])))
    print("->", a.out, flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""汇总 results/*.json 成对照表（Markdown）。适配 v4 的键名与 multitask。

    python summarize.py --dir results --out report.md

**v4 修复**：v3 的 summarize 还在读旧键 `val_bF1` / `test_bF1`（v3 已改成
`val_bF1_tol1` / `test_bF1_tol1`），导致边界实验全输出 —；而且完全不支持
run_mt.py 的 multitask；attr 某次运行返回 error 时会 KeyError。
"""
import os, io, json, argparse, glob, math, sys

from common import atomic_write_text


def is_adapt(d):
    """adapt 结果（v5 起带 kind 标记；旧结果用 zero_shot 键）。"""
    return d.get("kind") == "adapt" or "zero_shot" in d


def fmt(v, n=4):
    if v is None:
        return "—"
    if isinstance(v, float) and math.isnan(v):
        return "—"
    if isinstance(v, dict):
        if "mean" not in v:
            return "—"
        return "%.4f ± %.4f" % (v["mean"], v["std"]) if v.get("n", 1) > 1 else "%.4f" % v["mean"]
    return ("%.*f" % (n, v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--out", default="report.md")
    a = ap.parse_args()

    R = {}
    bad_json = []
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        b = os.path.basename(f)
        if b.startswith("smoke") or b in ("diag.json", "split_plates.json"):
            continue
        try:
            with io.open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception as ex:
            bad_json.append((b, str(ex)))
            continue
        if "task" not in d:
            continue
        R[b[:-5]] = d
    if bad_json:
        for b, ex in bad_json:
            print("错误：结果 JSON 损坏 %s: %s" % (b, ex), file=sys.stderr)

    # 属性任务的多数类基线（attr_baseline.py 产出；没有就留空列）
    BL = None
    for f in sorted(glob.glob(os.path.join(a.dir, "attr_majority_baseline*.json"))):
        try:
            with io.open(f, encoding="utf-8") as fh:
                BL = json.load(fh)
        except Exception:
            pass
    # v6：当前数据集哈希 + 基线必须与结果**精确**同口径。
    # 旧版用集合成员判断，split_seed=20261223 与 1 混合时仍会共用同一基线。
    try:
        import rsdata as _rs0
        _current_sha = _rs0.dataset_sha()
    except Exception as ex:
        raise SystemExit("无法读取当前数据集（RS_DATASET=%s）: %s" %
                         (os.environ.get("RS_DATASET", "default"), ex))
    if BL is not None:
        _seeds = {d.get("split_seed") for d in R.values() if d.get("split_seed") is not None}
        _dedups = {d.get("dedup") for d in R.values() if "dedup" in d}
        _bad = None
        if BL.get("dataset_sha") != _current_sha:
            _bad = "dataset_sha 基线=%s 当前=%s" % (BL.get("dataset_sha"), _current_sha)
        elif len(_seeds) > 1 or len(_dedups) > 1:
            _bad = "结果本身混了多套口径 split_seed=%s dedup=%s" % (sorted(_seeds), sorted(_dedups))
        elif _seeds and BL.get("split_seed") not in _seeds:
            _bad = "split_seed 基线=%s 结果=%s" % (BL.get("split_seed"), sorted(_seeds))
        elif _dedups and BL.get("dedup") not in _dedups:
            _bad = "dedup 基线=%s 结果=%s" % (BL.get("dedup"), sorted(_dedups))
        if _bad:
            print("警告：多数类基线与结果口径不一致（%s），忽略基线列；"
                  "请用同一数据集/--split-seed/--no-dedup 重跑 attr_baseline.py" % _bad)
            BL = None

    L = []
    A = L.append
    A("# RadioSegNet 基线实验结果\n")
    A("dataset_sha: `%s`\n" % _current_sha)
    # v6：逐结果核对 dataset_sha。旧版只要"任一结果"有 sha 就不报警，
    # 旧+新混合时反而静默；现在缺 sha 或哈希不匹配都明确列出。
    _missing_sha = sorted(k for k, d in R.items() if not d.get("dataset_sha"))
    _wrong_sha = sorted(k for k, d in R.items()
                        if d.get("dataset_sha") and d["dataset_sha"] != _current_sha)
    if _missing_sha or _wrong_sha:
        A("> ⚠️ **结果与当前数据集版本不一致**（当前 dataset_sha=%s）：" % _current_sha)
        if _missing_sha:
            A("> 缺 dataset_sha: %s" % ", ".join(_missing_sha))
        if _wrong_sha:
            A("> 哈希不匹配: %s" % ", ".join(_wrong_sha))
        A("> **这些结果不能作为当前 v6 数据集的正式结论；需在 GPU 上重跑。**\n")
    _coco = _rs0.load_coco()
    _n_img, _n_ann = len(_coco["images"]), len(_coco["annotations"])
    A("数据：%d 面板 / **%s** 标注 / 17 类。" % (_n_img, format(_n_ann, ",").replace(",", " ")))
    A("图像 letterbox 到 256×256（不拉伸），**补零区已从 loss 与指标中 mask 掉**。")
    A("多种子结果给 **mean ± std**；划分种子固定 `%s`。\n" %
      next((str(d.get("split_seed")) for d in R.values() if d.get("split_seed")), "20261223"))
    A("> 口径：每面板单标本（实例数恒为 1），`seg` 是**逐像素多类语义分割**，"
      "不是实例分割，不要拿 COCO AP 对照。\n")

    A("## 1. 主结果\n")
    A("| 作业 | 划分 | 主指标 val | 主指标 test |")
    A("|---|---|---|---|")
    for k in sorted(R):
        d = R[k]
        if is_adapt(d):           # adapt_* 的 task 是 seg/boundary，但不是主表成员
            continue
        t = d["task"]
        if t == "seg":
            v, te = d.get("val_mIoU"), d.get("test_mIoU")
        elif t == "boundary":
            # v2 的旧结果键名是 val_bF1 / test_bF1，v3 起改成 *_tol1
            v = d.get("val_bF1_tol1", d.get("val_bF1"))
            te = d.get("test_bF1_tol1", d.get("test_bF1"))
        elif t == "multitask":
            v, te = d.get("val_mIoU"), d.get("test_mIoU")
        else:
            v, te = d.get("val_macroF1"), d.get("test_macroF1")
        A("| `%s` | %s | %s | %s |" % (k, d.get("split", "-"), fmt(v), fmt(te)))

    A("\n### 1.1 划分规模\n")
    A("| 划分 | train | val | test | 防什么泄漏 | 不防什么 |")
    A("|---|---:|---:|---:|---|---|")
    A("| literature | 592 | 88 | 22 | 跨文献（不同成像制度） | test 只有 14 标本 / 2 物种 |")
    A("| plateheldout | 507 | 37 | 57 | 同一图版的成像风格 | 同一标本跨图版出现 |")
    A("| specimen | 451 | 60 | 90 | 同一标本的多张图 | 同一图版上不同标本共享拍摄批次 |")
    A("\n> 表中为默认 `DEDUP=1` 口径；`DEDUP=0`（`--no-dedup`）时仅 literature 的 train "
      "变为 601（含 8 组与 val/test 同标本的面板），其余两行不变。\n")

    # 逐类 IoU（seg）—— **跨种子聚合**，不能只打印 runs[0]
    for k in sorted(R):
        d = R[k]
        if is_adapt(d) or d.get("task") != "seg" or not d.get("runs"):
            continue
        rr = d["runs"]
        classes = []
        for r in rr:
            # v2 的旧结果键名是 class_names，v3 起改成 classes
            for c in (r.get("classes") or r.get("class_names") or []):
                if c not in classes:
                    classes.append(c)

        def agg_cls(nm, field, name):
            xs = [r[nm][name].get(field) for r in rr
                  if name in r.get(nm, {}) and r[nm][name].get(field) is not None
                  and not (isinstance(r[nm][name].get(field), float)
                           and math.isnan(r[nm][name].get(field)))]
            if not xs:
                return "—"
            mu = sum(xs) / len(xs)
            sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
            return "%.4f ± %.4f" % (mu, sd) if len(xs) > 1 else "%.4f" % mu

        A("\n## 2. 语义分割逐类 IoU（%s，%d 个种子）\n" % (k, len(rr)))
        A("| 类别 | val IoU | val Dice | test IoU | test Dice | GT 中存在 |")
        A("|---|---|---|---|---|---|")
        for name in classes:
            if not any(name in r.get("val", {}) for r in rr):
                continue
            present = any(r.get("val", {}).get(name, {}).get("present_in_gt") or
                          r.get("test", {}).get(name, {}).get("present_in_gt") for r in rr)
            A("| `%s` | %s | %s | %s | %s | %s |" % (
                name, agg_cls("val", "IoU", name), agg_cls("val", "Dice", name),
                agg_cls("test", "IoU", name), agg_cls("test", "Dice", name),
                "yes" if present else "—"))

    # 多头逐头
    for k in sorted(R):
        d = R[k]
        if d.get("task") != "multitask":
            continue
        A("\n## 3. 多头逐头 mIoU（%s）\n" % k)
        A("| 头 | val mIoU | test mIoU |")
        A("|---|---|---|")
        for h in d.get("heads", {}):
            A("| `%s` | %s | %s |" % (h, fmt(d.get("per_head_val", {}).get(h)),
                                      fmt(d.get("per_head_test", {}).get(h))))

    # 边界
    for k in sorted(R):
        d = R[k]
        if is_adapt(d) or d.get("task") != "boundary":
            continue
        A("\n## 4. 边界检测（%s）\n" % k)
        A("| 集合 | 边界F1(tol=1) | 边界F1(tol=2) | Dice | precision | recall |")
        A("|---|---|---|---|---|---|")
        for nm in ("val", "test"):
            vals = [r[nm] for r in d.get("runs", []) if nm in r]
            if not vals:
                continue
            def m(key):
                # v2 的旧结果里边界 F1 叫 boundary_F1，v3 起叫 boundary_F1_tol1
                alt = "boundary_F1" if key == "boundary_F1_tol1" else key
                xs = [x.get(key, x.get(alt)) for x in vals
                      if x.get(key, x.get(alt)) is not None]
                if not xs:
                    return "—"
                mu = sum(xs) / len(xs)
                sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
                return "%.4f ± %.4f" % (mu, sd) if len(xs) > 1 else "%.4f" % xs[0]
            A("| %s | %s | %s | %s | %s | %s |" % (
                nm, m("boundary_F1_tol1"), m("boundary_F1_tol2"), m("Dice"),
                m("precision"), m("recall")))

    # 属性 —— **跨种子聚合**，并标出退化属性
    for k in sorted(R):
        d = R[k]
        if d.get("task") != "attr" or not d.get("runs"):
            continue
        rr = d["runs"]
        ev, tv = [], {}
        for r in rr:
            for t in r.get("evaluable_attributes", []):
                if t not in ev:
                    ev.append(t)
            for t, vals in r.get("task_values", {}).items():
                for v in vals:
                    if v not in tv.setdefault(t, []):
                        tv[t].append(v)
        dv = sorted({t for r in rr
                     for t in (list(r.get("degenerate_attributes_val") or [])
                               + list(r.get("single_class_attributes_val") or []))})
        dt = sorted({t for r in rr
                     for t in (list(r.get("degenerate_attributes_test") or [])
                               + list(r.get("single_class_attributes_test") or []))})
        A("\n## 5. 图像级属性（%s，%d 个种子，可评估=%s）\n" % (
            k, len(rr), ", ".join(ev)))
        if dv or dt:
            A("> **† 退化/不可评估属性**（该 split 内 GT 只有一个取值，或词表外取值被 -1 "
              "过滤后评估集只剩一个类；**已从均值中排除**）：val = %s；test = %s。"
              "退化属性的 macroF1 仅在模型从不预测其它类时等于 1.0，一旦误报就会落在 "
              "[0,1)，仍会虚高且跨划分不可比。\n" % (dv or "无", dt or "无"))
        A("| 属性 | 取值 | val acc | val macroF1 | test acc | test macroF1 | n(test) | "
          "多数类基线 test macroF1（train 多数类） |")
        A("|---|---|---|---|---|---|---|---|")

        def agg_attr(nm, t, field):
            xs = [r[nm][t].get(field) for r in rr
                  if t in r.get(nm, {}) and r[nm][t].get(field) is not None
                  and not (isinstance(r[nm][t].get(field), float)
                           and math.isnan(r[nm][t].get(field)))]
            if not xs:
                return "—"
            mu = sum(xs) / len(xs)
            sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
            return "%.4f ± %.4f" % (mu, sd) if len(xs) > 1 else "%.4f" % mu

        for t in ev:
            ns = [r["test"][t].get("n") for r in rr if t in r.get("test", {})]
            ns = [x for x in ns if x is not None]
            marks = []
            if t in dv:
                marks.append("val")
            if t in dt:
                marks.append("test")
            label = "`%s`%s" % (t, (" †" + "/".join(marks)) if marks else "")
            # 基线 = 只用 train 定多数类、固定预测 val/test（词表外取值同 run.py 剔除）
            bl = None
            if BL is not None:
                tm = BL.get("splits", {}).get(d.get("split", ""), {}).get("train_majority", {})
                bb = (tm.get(t) or {}).get("test") or {}
                bl = bb.get("majority_macroF1")
                if bb.get("n_total") == 0:
                    bl = "—(无标注)"
                elif bb.get("n_kept") == 0:
                    bl = "—(全OOV %d/%d)" % (bb.get("n_oov", 0), bb.get("n_total", 0))
                elif bl is not None:
                    bl = "%.4f" % bl
                elif t in tm:
                    bl = "—"
            A("| %s | %s | %s | %s | %s | %s | %s | %s |" % (
                label, "/".join(tv.get(t, [])), agg_attr("val", t, "acc"),
                agg_attr("val", t, "macroF1"), agg_attr("test", t, "acc"),
                agg_attr("test", t, "macroF1"),
                ("%d" % round(sum(ns) / len(ns))) if ns else "-",
                bl if bl is not None else "—"))
        if BL is not None:
            tm = BL.get("splits", {}).get(d.get("split", ""), {}).get("train_majority", {})
            oov_notes = []
            for t, ent in tm.items():
                for nm in ("val", "test"):
                    nn = (ent.get(nm) or {}).get("n_oov")
                    if nn:
                        oov_notes.append("%s/%s %d/%d" % (t, nm, nn, ent[nm]["n_total"]))
            if oov_notes:
                A("\n> 词表外取值（OOV，按 run.py 规则被剔除）: %s。" % "；".join(oov_notes))

    # 域适应
    for k in sorted(R):
        d = R[k]
        if not is_adapt(d):
            continue
        seeds = d.get("seeds") or ([d["seed"]] if "seed" in d else [])
        pm = d.get("primary_metric") or "指标"
        A("\n## 6. 域适应（%s，%d 个种子）\n" % (k, len(seeds) or 1))
        A("源域 %s → 目标域 %s / %s\n" % (
            d.get("source", "xy2022"), d.get("ft_pool", "xiao2021(一半)"),
            d.get("test", "xiao2017")))
        A("**超参按 %s 选，不按 test 选。** 主指标 = %s。\n" % (
            d.get("selection_metric", "ft_eval"), pm))
        A("| 微调样本 | 种子数 | ft_lr | ft_epochs | %s | test |" % pm)
        A("|---|---:|---|---|---|---|")

        def _mean_std(v):
            """把 v4 的 [x] / v5 的 {mean,std,n} 统一成 fmt 认的形状。"""
            if isinstance(v, dict):
                return v
            if isinstance(v, (list, tuple)):
                return {"mean": v[0]} if v and v[0] is not None else None
            return {"mean": v} if v is not None else None

        zfe = _mean_std(d.get("zero_shot_ft_eval"))
        zte = _mean_std(d.get("zero_shot_test"))
        if zfe is None and "zero_shot" in d:          # v4 旧格式
            z = d["zero_shot"] or {}
            zfe = _mean_std(z.get("ft_eval"))
            zte = _mean_std(z.get("test"))
        A("| 0 | %d | — | — | %s | %s |" % (len(seeds) or 1, fmt(zfe), fmt(zte)))

        for kk, b in sorted(d.get("best_per_k", {}).items(), key=lambda x: int(x[0])):
            if isinstance(b.get("ft_eval"), dict):    # v5：跨种子聚合
                fe, te = b["ft_eval"], b["test"]
                lrs = b.get("ft_lr") or []
                eps = b.get("ft_epochs") or []
                lr_s = "/".join("%.0e" % x for x in lrs) if lrs else "—"
                ep_s = "/".join(str(x) for x in eps) if eps else "—"
                n_s = b.get("n", len(seeds))
            else:                                      # v4：单种子
                fe = {"mean": b["ft_eval"][0]} if b["ft_eval"][0] is not None else None
                te = {"mean": b["test"][0]} if b["test"][0] is not None else None
                lr_s, ep_s, n_s = "%.0e" % b["ft_lr"], str(b["ft_epochs"]), 1
            A("| %s | %s | %s | %s | %s | %s |" % (kk, n_s, lr_s, ep_s, fmt(fe), fmt(te)))

    txt = "\n".join(L) + "\n"
    atomic_write_text(a.out, txt)
    print(txt)
    if bad_json:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

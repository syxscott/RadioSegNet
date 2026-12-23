# -*- coding: utf-8 -*-
"""汇总 results/*.json 成对照表（Markdown）。适配 v4 的键名与 multitask。

    python summarize.py --dir results --out report.md

**v4 修复**：v3 的 summarize 还在读旧键 `val_bF1` / `test_bF1`（v3 已改成
`val_bF1_tol1` / `test_bF1_tol1`），导致边界实验全输出 —；而且完全不支持
run_mt.py 的 multitask；attr 某次运行返回 error 时会 KeyError。
"""
import os, io, json, argparse, glob


def fmt(v, n=4):
    if v is None:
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
    for f in sorted(glob.glob(os.path.join(a.dir, "*.json"))):
        b = os.path.basename(f)
        if b.startswith("smoke") or b in ("diag.json", "split_plates.json"):
            continue
        try:
            with io.open(f, encoding="utf-8") as fh:
                d = json.load(fh)
        except Exception:
            continue
        if "task" not in d:
            continue
        R[b[:-5]] = d

    L = []
    A = L.append
    A("# RadioSegNet 基线实验结果（v4）\n")
    A("数据：711 面板 / **9 950** 标注 / 17 类。")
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
        if "zero_shot" in d:      # adapt_* 的 task 是 seg/boundary，但不是主表成员
            continue
        t = d["task"]
        if t == "seg":
            v, te = d.get("val_mIoU"), d.get("test_mIoU")
        elif t == "boundary":
            v, te = d.get("val_bF1_tol1"), d.get("test_bF1_tol1")
        elif t == "multitask":
            v, te = d.get("val_mIoU"), d.get("test_mIoU")
        else:
            v, te = d.get("val_macroF1"), d.get("test_macroF1")
        A("| `%s` | %s | %s | %s |" % (k, d.get("split", "-"), fmt(v), fmt(te)))

    A("\n### 1.1 划分规模\n")
    A("| 划分 | train | val | test | 防什么泄漏 | 不防什么 |")
    A("|---|---:|---:|---:|---|---|")
    A("| literature | 601 | 88 | 22 | 跨文献（不同成像制度） | test 只有 14 标本 / 2 物种 |")
    A("| plateheldout | 507 | 37 | 57 | 同一图版的成像风格 | 同一标本跨图版出现 |")
    A("| specimen | 451 | 60 | 90 | 同一标本的多张图 | 同一图版上不同标本共享拍摄批次 |")

    # 逐类 IoU（seg）
    for k in sorted(R):
        d = R[k]
        if "zero_shot" in d or d.get("task") != "seg" or not d.get("runs"):
            continue
        r0 = d["runs"][0]
        A("\n## 2. 语义分割逐类 IoU（%s，seed %s）\n" % (k, r0.get("seed")))
        A("| 类别 | val IoU | val Dice | test IoU | test Dice | GT 中存在 |")
        A("|---|---|---|---|---|---|")
        for name in r0.get("classes", []):
            v = r0["val"].get(name); t = r0["test"].get(name)
            if v is None:
                continue
            A("| `%s` | %s | %s | %s | %s | %s |" % (
                name, fmt(v["IoU"]), fmt(v["Dice"]), fmt(t["IoU"]), fmt(t["Dice"]),
                "yes" if (v["present_in_gt"] or t["present_in_gt"]) else "—"))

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
        if "zero_shot" in d or d.get("task") != "boundary":
            continue
        A("\n## 4. 边界检测（%s）\n" % k)
        A("| 集合 | 边界F1(tol=1) | 边界F1(tol=2) | Dice | precision | recall |")
        A("|---|---|---|---|---|---|")
        for nm in ("val", "test"):
            vals = [r[nm] for r in d.get("runs", []) if nm in r]
            if not vals:
                continue
            def m(key):
                xs = [x[key] for x in vals if x.get(key) is not None]
                if not xs:
                    return "—"
                mu = sum(xs) / len(xs)
                sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
                return "%.4f ± %.4f" % (mu, sd) if len(xs) > 1 else "%.4f" % xs[0]
            A("| %s | %s | %s | %s | %s | %s |" % (
                nm, m("boundary_F1_tol1"), m("boundary_F1_tol2"), m("Dice"),
                m("precision"), m("recall")))

    # 属性
    for k in sorted(R):
        d = R[k]
        if "zero_shot" in d or d.get("task") != "attr" or not d.get("runs"):
            continue
        r0 = d["runs"][0]
        A("\n## 5. 图像级属性（%s，可评估=%s）\n" % (
            k, ", ".join(r0.get("evaluable_attributes", []))))
        A("| 属性 | 取值 | val acc | val macroF1 | test acc | test macroF1 | n(test) |")
        A("|---|---|---|---|---|---|---|")
        for t, vals in r0.get("task_values", {}).items():
            v = r0.get("val", {}).get(t, {}); te = r0.get("test", {}).get(t, {})
            A("| `%s` | %s | %s | %s | %s | %s | %s |" % (
                t, "/".join(vals), fmt(v.get("acc")), fmt(v.get("macroF1")),
                fmt(te.get("acc")), fmt(te.get("macroF1")), te.get("n", "-")))

    # 域适应
    for k in sorted(R):
        d = R[k]
        if d.get("task") != "adapt" and "zero_shot" not in d:
            continue
        A("\n## 6. 域适应（%s）\n" % k)
        A("源域 xy2022 → 目标域 xiao2021(一半微调/一半评估) / xiao2017(测试)\n")
        A("**超参按 ft_eval 选，不按 test 选。**\n")
        A("| 微调样本 | ft_lr | ft_epochs | ft_eval | test |")
        A("|---|---|---|---|---|")
        z = d.get("zero_shot", {})
        A("| 0 | - | - | %s | %s |" % (fmt(z.get("ft_eval", [None])[0]),
                                       fmt(z.get("test", [None])[0])))
        for kk, b in sorted(d.get("best_per_k", {}).items(), key=lambda x: int(x[0])):
            A("| %s | %.0e | %d | %s | %s |" % (
                kk, b["ft_lr"], b["ft_epochs"], fmt(b["ft_eval"][0]), fmt(b["test"][0])))

    txt = "\n".join(L) + "\n"
    with io.open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

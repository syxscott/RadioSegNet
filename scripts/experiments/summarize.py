# -*- coding: utf-8 -*-
"""汇总 results/*.json 成对照表（Markdown）。适配 v2 的 mean±std 格式。

    python summarize.py --dir results --out report.md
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
    A("# RadioSegNet 基线实验结果（v2，规范化后数据集）\n")
    A("数据：711 面板 / **9 940** 标注 / 17 类（标注已规范化：1-per-specimen + 边界统一重算）。")
    A("图像 letterbox 到 256×256（不拉伸），U-Net base=32，bf16。")
    A("多种子结果给 **mean ± std**。\n")
    A("> 口径：每面板单标本（实例数恒为 1），`seg` 是**逐像素多类语义分割**，"
      "不是实例分割，不要拿 COCO AP 对照。\n")

    A("## 1. 主结果\n")
    A("| 作业 | 划分 | 主指标 val | 主指标 test |")
    A("|---|---|---|---|")
    order = ["seg_literature", "seg_plateheldout", "seg_specimen",
             "seg_plateheldout_cwmedian", "seg_plateheldout_cwsqrt", "seg_plateheldout_b64",
             "boundary_literature", "boundary_plateheldout", "boundary_specimen",
             "boundary_plateheldout_b64",
             "attr_literature", "attr_plateheldout", "attr_specimen"]
    for k in order:
        d = R.get(k)
        if not d:
            continue
        t = d["task"]
        if t == "seg":
            v, te = d.get("val_mIoU"), d.get("test_mIoU")
        elif t == "boundary":
            v, te = d.get("val_bF1"), d.get("test_bF1")
        else:
            v, te = d.get("val_macroF1"), d.get("test_macroF1")
        A("| `%s` | %s | %s | %s |" % (k, d.get("split", "-"), fmt(v), fmt(te)))

    A("\n### 1.1 划分规模\n")
    A("| 划分 | train | val | test | 说明 |")
    A("|---|---|---|---|---|")
    A("| literature | 601 | 88 | 22 | 按文献隔离：train=xy2022 / val=xiao2021 / test=xiao2017 |")
    A("| plateheldout | 507 | 37 | 57 | xy2022 内部按**图版整体**留出 |")
    A("| specimen | 451 | 60 | 90 | xy2022 内部按**标本号**分组留出（最严格） |")

    d = R.get("seg_plateheldout")
    if d and d.get("runs"):
        r0 = d["runs"][0]
        A("\n## 2. 语义分割逐类 IoU（plateheldout，seed %s）\n" % r0.get("seed"))
        A("| 类别 | val IoU | val Dice | test IoU | test Dice | GT 中存在 |")
        A("|---|---|---|---|---|---|")
        for name in r0["class_names"]:
            v = r0["val"].get(name); t = r0["test"].get(name)
            if v is None:
                continue
            A("| `%s` | %s | %s | %s | %s | %s |" % (
                name, fmt(v["IoU"]), fmt(v["Dice"]), fmt(t["IoU"]), fmt(t["Dice"]),
                "yes" if (v["present_in_gt"] or t["present_in_gt"]) else "—"))

    for k in ("boundary_literature", "boundary_plateheldout", "boundary_specimen"):
        d = R.get(k)
        if not d:
            continue
        A("\n## 3. 边界检测（%s）\n" % k)
        A("| 集合 | 边界F1(tol=2) | Dice | precision | recall |")
        A("|---|---|---|---|---|")
        for nm in ("val", "test"):
            vals = [r[nm] for r in d["runs"]]
            def m(key):
                xs = [x[key] for x in vals]
                mu = sum(xs) / len(xs)
                sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5
                return "%.4f ± %.4f" % (mu, sd) if len(xs) > 1 else "%.4f" % xs[0]
            A("| %s | %s | %s | %s | %s |" % (
                nm, m("boundary_F1_tol2"), m("Dice"), m("precision"), m("recall")))

    for k in ("attr_literature", "attr_plateheldout", "attr_specimen"):
        d = R.get(k)
        if not d or not d.get("runs"):
            continue
        r0 = d["runs"][0]
        A("\n## 4. 图像级属性（%s，可评估属性=%s）\n" % (
            k, ", ".join(r0.get("evaluable_attributes", []))))
        A("| 属性 | 取值 | val acc | val macroF1 | test acc | test macroF1 | n(test) |")
        A("|---|---|---|---|---|---|---|")
        for t, vals in r0.get("task_values", {}).items():
            v = r0["val"].get(t, {}); te = r0["test"].get(t, {})
            A("| `%s` | %s | %s | %s | %s | %s | %s |" % (
                t, "/".join(vals), fmt(v.get("acc")), fmt(v.get("macroF1")),
                fmt(te.get("acc")), fmt(te.get("macroF1")), te.get("n", "-")))

    for k in ("adapt_seg", "adapt_boundary"):
        d = R.get(k)
        if not d:
            continue
        A("\n## 5. 域适应（%s）\n" % k)
        A("源域 xy2022 → 目标域 xiao2021(一半微调/一半评估) / xiao2017(测试)\n")
        A("| 微调样本 | ft_lr | ft_epochs | ft_eval | test |")
        A("|---|---|---|---|---|")
        z = d.get("zero_shot", {})
        A("| 0 | - | - | %s | %s |" % (fmt(z.get("ft_eval", [None])[0]),
                                       fmt(z.get("test", [None])[0])))
        for r in d.get("grid", []):
            A("| %d | %.0e | %d | %s | %s |" % (
                r["k"], r["ft_lr"], r["ft_epochs"], fmt(r["ft_eval"][0]), fmt(r["test"][0])))

    txt = "\n".join(L) + "\n"
    with io.open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()

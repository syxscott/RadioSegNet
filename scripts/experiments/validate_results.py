# -*- coding: utf-8 -*-
"""v6 正式队列的机器验收：15 组结果必须存在、完整、且与当前数据集/参数一致。

    python validate_results.py --dir results_v6 --expect-sha 298d6d2f4945096b

任何缺组、坏 JSON、dataset_sha 不符、size/bs/epochs/seeds/split_seed/dedup 不符、
指标为空或域适应切分不一致，都非零退出。run_v6.sh 在最后调用它，
避免"进程都跑完了但结果不完整/口径漂移"。
"""
import argparse
import json
import math
import os
import sys

import rsdata


EXPECTED = {
    "seg_literature_v6": dict(task="seg", split="literature", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="sqrt", ignore_stuff=True),
    "seg_plateheldout_v6": dict(task="seg", split="plateheldout", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="sqrt", ignore_stuff=True),
    "seg_specimen_v6": dict(task="seg", split="specimen", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="sqrt", ignore_stuff=True),
    "seg_plateheldout_cwnone_v6": dict(task="seg", split="plateheldout", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="none", ignore_stuff=True),
    "seg_plateheldout_cwmedian_v6": dict(task="seg", split="plateheldout", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="median", ignore_stuff=True),
    "boundary_literature_v6": dict(task="boundary", split="literature", epochs=40, seeds=[0, 1, 2, 3, 4], bs=16, class_weight="none", ignore_stuff=False),
    "boundary_plateheldout_v6": dict(task="boundary", split="plateheldout", epochs=40, seeds=[0, 1, 2, 3, 4], bs=16, class_weight="none", ignore_stuff=False),
    "boundary_specimen_v6": dict(task="boundary", split="specimen", epochs=40, seeds=[0, 1, 2, 3, 4], bs=16, class_weight="none", ignore_stuff=False),
    "attr_literature_v6": dict(task="attr", split="literature", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="none", ignore_stuff=False),
    "attr_plateheldout_v6": dict(task="attr", split="plateheldout", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="none", ignore_stuff=False),
    "attr_specimen_v6": dict(task="attr", split="specimen", epochs=40, seeds=[0, 1, 2], bs=16, class_weight="none", ignore_stuff=False),
    "mt_plateheldout_v6": dict(task="multitask", split="plateheldout", epochs=30, seeds=[0, 1], bs=12),
    "mt_specimen_v6": dict(task="multitask", split="specimen", epochs=30, seeds=[0, 1], bs=12),
    "adapt_seg_v6": dict(task="seg", kind="adapt", epochs=40, seeds=[0, 1], bs=16),
    "adapt_boundary_v6": dict(task="boundary", kind="adapt", epochs=40, seeds=[0, 1], bs=16),
}

ADAPT_GRID = {(k, lr, ep) for k in (4, 8, 16, 32)
              for lr in (0.0002, 0.001) for ep in (5, 10)}


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_v6")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--split-seed", type=int, default=20261223)
    ap.add_argument("--expect-sha", default=os.environ.get("RS_EXPECT_SHA"))
    a = ap.parse_args()

    sha = rsdata.dataset_sha()
    if a.expect_sha and sha != a.expect_sha:
        print("FAIL 当前数据集哈希 %s != 期望 %s" % (sha, a.expect_sha))
        return 1

    coco = rsdata.load_coco()
    sp = rsdata.split_ids(coco, "literature", seed=a.split_seed, dedup=True)
    expected_pool, expected_eval = rsdata.split_ids_specimen_disjoint(
        coco, sp["val"], seed=a.split_seed)

    errors = []
    def check(cond, msg):
        if not cond:
            errors.append(msg)

    def check_metric(obj, key, name, expected_n):
        v = obj.get(key)
        if not isinstance(v, dict) or v.get("mean") is None:
            errors.append("%s 缺 %s" % (name, key))
            return
        try:
            mean = float(v["mean"])
            std = float(v["std"])
        except (KeyError, TypeError, ValueError):
            errors.append("%s %s 的 mean/std 不是数值" % (name, key))
            return
        check(math.isfinite(mean) and math.isfinite(std),
              "%s %s 的 mean/std 不是有限数" % (name, key))
        check(v.get("n") == expected_n,
              "%s %s n=%r，期望 %d" % (name, key, v.get("n"), expected_n))
        check(0.0 <= mean <= 1.0, "%s %s mean 超出 [0,1]" % (name, key))
        check(std >= 0.0, "%s %s std 为负" % (name, key))

    for name, exp in EXPECTED.items():
        path = os.path.join(a.dir, name + ".json")
        if not os.path.exists(path):
            errors.append("缺文件: " + path)
            continue
        try:
            d = _read_json(path)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
            errors.append("坏 JSON %s: %s" % (path, ex))
            continue
        check(d.get("dataset_sha") == sha, "%s dataset_sha=%r" % (name, d.get("dataset_sha")))
        check(d.get("size") == a.size, "%s size=%r" % (name, d.get("size")))
        check(d.get("bs") == exp["bs"], "%s bs=%r" % (name, d.get("bs")))
        check(d.get("epochs") == exp["epochs"], "%s epochs=%r" % (name, d.get("epochs")))
        check(d.get("seeds") == exp["seeds"], "%s seeds=%r" % (name, d.get("seeds")))
        check(d.get("split_seed") == a.split_seed, "%s split_seed=%r" % (name, d.get("split_seed")))
        check(d.get("dedup") is True, "%s dedup=%r" % (name, d.get("dedup")))
        check(d.get("base") == 32, "%s base=%r" % (name, d.get("base")))
        check(d.get("lr") == 0.002, "%s lr=%r" % (name, d.get("lr")))
        check(d.get("task") == exp["task"], "%s task=%r" % (name, d.get("task")))
        if "split" in exp:
            check(d.get("split") == exp["split"], "%s split=%r" % (name, d.get("split")))
        if "kind" in exp:
            check(d.get("kind") == exp["kind"], "%s kind=%r" % (name, d.get("kind")))
        if "class_weight" in exp:
            check(d.get("class_weight") == exp["class_weight"],
                  "%s class_weight=%r" % (name, d.get("class_weight")))
            check(d.get("ignore_stuff") is exp["ignore_stuff"],
                  "%s ignore_stuff=%r" % (name, d.get("ignore_stuff")))

        runs = d.get("runs", [])
        check(isinstance(runs, list) and len(runs) == len(exp["seeds"]),
              "%s runs 数不足" % name)
        if isinstance(runs, list):
            check([r.get("seed") for r in runs if isinstance(r, dict)] == exp["seeds"],
                  "%s runs seed 序列不符" % name)

        task = exp["task"]
        if "kind" in exp:
            pass  # adapt 只有 zero_shot_* / best_per_k，不走普通顶层指标检查
        elif task == "seg":
            for k in ("val_mIoU", "test_mIoU"):
                check_metric(d, k, name, len(exp["seeds"]))
        elif task == "boundary":
            for k in ("val_bF1_tol1", "test_bF1_tol1"):
                check_metric(d, k, name, len(exp["seeds"]))
        elif task == "attr":
            for k in ("val_macroF1", "test_macroF1"):
                check_metric(d, k, name, len(exp["seeds"]))
        elif task == "multitask":
            for k in ("val_mIoU", "test_mIoU"):
                check_metric(d, k, name, len(exp["seeds"]))

        if "kind" in exp:
            for k in ("zero_shot_ft_eval", "zero_shot_test"):
                check_metric(d, k, name, len(exp["seeds"]))

            def check_pair(value, label):
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    errors.append("%s %s 不是二值指标" % (name, label))
                    return
                try:
                    ok = all(math.isfinite(float(x)) for x in value)
                except (TypeError, ValueError):
                    ok = False
                check(ok, "%s %s 含非有限值" % (name, label))

            for run in runs if isinstance(runs, list) else []:
                if not isinstance(run, dict):
                    continue
                zero = run.get("zero_shot")
                check(isinstance(zero, dict), "%s seed=%r 缺 zero_shot" %
                      (name, run.get("seed")))
                if isinstance(zero, dict):
                    check_pair(zero.get("ft_eval"), "seed=%r zero_shot.ft_eval" % run.get("seed"))
                    check_pair(zero.get("test"), "seed=%r zero_shot.test" % run.get("seed"))
                grid = run.get("grid")
                check(isinstance(grid, list) and len(grid) == len(ADAPT_GRID),
                      "%s seed=%r grid 不是 %d 条" %
                      (name, run.get("seed"), len(ADAPT_GRID)))
                got = set()
                if isinstance(grid, list):
                    for row in grid:
                        if not isinstance(row, dict):
                            continue
                        try:
                            got.add((int(row["k"]), float(row["ft_lr"]), int(row["ft_epochs"])))
                        except (KeyError, TypeError, ValueError):
                            errors.append("%s grid 行缺 k/ft_lr/ft_epochs" % name)
                        check_pair(row.get("ft_eval"), "grid k=%r ft_eval" % row.get("k"))
                        check_pair(row.get("test"), "grid k=%r test" % row.get("k"))
                check(got == ADAPT_GRID, "%s seed=%r grid 档位不全或重复" %
                      (name, run.get("seed")))

            best = d.get("best_per_k")
            check(isinstance(best, dict) and set(best) == {"4", "8", "16", "32"},
                  "%s best_per_k 档位不符" % name)
            if isinstance(best, dict):
                for k, b in best.items():
                    if not isinstance(b, dict):
                        errors.append("%s best_per_k[%s] 不是对象" % (name, k))
                        continue
                    check(b.get("n") == len(exp["seeds"]),
                          "%s best_per_k[%s] n=%r" % (name, k, b.get("n")))
                    check_metric(b, "ft_eval", "%s best_per_k[%s]" % (name, k),
                                 len(exp["seeds"]))
                    check_metric(b, "test", "%s best_per_k[%s]" % (name, k),
                                 len(exp["seeds"]))
            check(d.get("ft_pool_ids") == expected_pool,
                  "%s ft_pool_ids 与当前 split_seed 不符" % name)
            check(d.get("ft_eval_ids") == expected_eval,
                  "%s ft_eval_ids 与当前 split_seed 不符" % name)
            check(not (set(d.get("ft_pool_ids", [])) & set(d.get("ft_eval_ids", []))),
                  "%s ft_pool/ft_eval 有交集" % name)

    diag_path = os.path.join(a.dir, "diag.json")
    if not os.path.exists(diag_path):
        errors.append("缺文件: " + diag_path)
    else:
        try:
            d = _read_json(diag_path)
            check(d.get("dataset_sha") == sha, "diag dataset_sha 不符")
            check(d.get("size") == a.size, "diag size 不符")
            check(d.get("split_seed") == a.split_seed, "diag split_seed 不符")
            check(d.get("dedup") is True, "diag dedup 不符")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
            errors.append("坏 JSON %s: %s" % (diag_path, ex))

    base_path = os.path.join(a.dir, "attr_majority_baseline_v6.json")
    if not os.path.exists(base_path):
        errors.append("缺文件: " + base_path)
    else:
        try:
            d = _read_json(base_path)
            check(d.get("dataset_sha") == sha, "attr baseline dataset_sha 不符")
            check(d.get("split_seed") == a.split_seed, "attr baseline split_seed 不符")
            check(d.get("dedup") is True, "attr baseline dedup 不符")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as ex:
            errors.append("坏 JSON %s: %s" % (base_path, ex))

    report_path = os.path.join(a.dir, "report.md")
    if not os.path.exists(report_path):
        errors.append("缺文件: " + report_path)
    else:
        try:
            with open(report_path, encoding="utf-8") as f:
                report = f.read()
            for marker in ("# RadioSegNet 基线实验结果", "## 1. 主结果",
                           "| 作业 | 划分 | 主指标 val | 主指标 test |",
                           "## 4. 边界检测", "## 5. 图像级属性", "## 6. 域适应",
                           "dataset_sha: `%s`" % sha):
                check(marker in report, "report.md 缺标记: " + marker)
            for name in EXPECTED:
                check(name in report, "report.md 缺作业 " + name)
        except (OSError, UnicodeDecodeError) as ex:
            errors.append("无法读取 report.md: %s" % ex)

    if errors:
        print("VALIDATION FAIL (%d 项):" % len(errors))
        for e in errors:
            print("  -", e)
        return 1
    print("VALIDATION PASS: 15/15 作业 + diag + attr baseline + report")
    return 0


if __name__ == "__main__":
    sys.exit(main())

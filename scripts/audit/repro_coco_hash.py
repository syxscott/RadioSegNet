# -*- coding: utf-8 -*-
"""COCO 产物逐字节可复现性检查（与基线哈希比对）。

    conda run -n dev python scripts/audit/repro_coco_hash.py            # 比对基线
    conda run -n dev python scripts/audit/repro_coco_hash.py --record   # 记录新基线

**v6 修复**：旧版在基线文件缺失时直接把当前哈希写成基线并 return 0，
打印 "recorded baseline" + 全部 reproducible=True —— 等于永远"通过"，
无法发现产物不可复现。基线在 data/interim/（被 .gitignore 排除），
干净检出/归档里必然不存在，所以首次运行必须显式 --record。

同时把 dataset/annotations.json 也纳入比对（它是最终交付物，
只比对三批 production COCO 会漏掉 build_dataset 的改动）。
"""
import io, os, json, hashlib, sys, argparse

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASELINE = os.path.join(ROOT, "data", "interim", "coco_sha_v14.json")
TARGETS = [
    ("xiao2017", os.path.join(ROOT, "data", "production", "xiao2017", "coco_full.json")),
    ("xiao2021", os.path.join(ROOT, "data", "production", "xiao2021", "coco_full.json")),
    ("xy2022", os.path.join(ROOT, "data", "production", "xy2022", "coco_full.json")),
    ("dataset", os.path.join(ROOT, "dataset", "annotations.json")),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="store_true",
                    help="把当前哈希写成新基线（覆盖旧基线）")
    a = ap.parse_args()

    cur = {}
    for name, p in TARGETS:
        if not os.path.exists(p):
            print("缺少产物: %s" % p)
            return 2
        cur[name] = sha(p)

    if a.record or not os.path.exists(BASELINE):
        if not a.record:
            print("基线 %s 不存在；拒绝静默记录（旧版会因此永远'通过'）。"
                  "确认要记录当前哈希请加 --record。" % BASELINE)
            return 2
        os.makedirs(os.path.dirname(BASELINE), exist_ok=True)
        with io.open(BASELINE, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(cur, ensure_ascii=False, indent=1))
        print("recorded baseline:", {k: v[:16] for k, v in cur.items()})
        return 0

    before = json.load(io.open(BASELINE, encoding="utf-8"))
    bad = 0
    for name, _p in TARGETS:
        same = before.get(name) == cur[name]
        print("%-16s reproducible=%s" % (name, same))
        if not same:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

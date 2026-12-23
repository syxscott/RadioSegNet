# -*- coding: utf-8 -*-
"""COCO 产物逐字节可复现性检查：与基线 data/interim/coco_sha_v14.json 比对。

用法:
    conda run -n dev python scripts/audit/repro_coco_hash.py

基线文件缺失时会自动写入当前哈希（相当于记录一次基线）。
"""
import io, os, json, hashlib, sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASELINE = os.path.join(ROOT, "data", "interim", "coco_sha_v14.json")
DATASETS = ("xiao2021", "xiao2017", "xy2022")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    out = {}
    for d in DATASETS:
        out[d] = sha(os.path.join(ROOT, "data", "production", d, "coco_full.json"))

    if not os.path.exists(BASELINE):
        with io.open(BASELINE, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(out, ensure_ascii=False, indent=1))
        print("recorded baseline:", {k: v[:16] for k, v in out.items()})
        return 0

    before = json.load(io.open(BASELINE, encoding="utf-8"))
    bad = 0
    for d in DATASETS:
        same = before.get(d) == out[d]
        print("%-16s reproducible=%s" % (d, same))
        if not same:
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
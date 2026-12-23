#!/bin/bash
# 远端环境准备 + 冒烟。开机后第一件事就跑这个。
set -eu
cd "$(dirname "$0")"

# results/ 和 logs/ 都在 .gitignore 里，干净仓库拉下来没有这两个目录，
# 不先建会让后面的重定向直接报错退出。
mkdir -p results logs

echo "=== 1. 依赖检查（只需 torch / numpy / cv2 / PIL）==="
python3 - <<'PY'
import sys
need = ["torch", "numpy", "cv2", "PIL"]
missing = []
for m in need:
    try:
        __import__(m)
    except Exception as e:
        missing.append((m, str(e)[:80]))
if missing:
    print("缺失:", missing); sys.exit(1)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY

echo "=== 2. 数据自检 ==="
python3 selfcheck.py

echo "=== 3. 冒烟（1 epoch / 64px / 单种子）==="
for t in seg boundary attr; do
  python3 run.py --task "$t" --split plateheldout --seeds 0 --epochs 1 --size 64 --bs 8 \
    --out "results/smoke_${t}.json" > "logs/smoke_${t}.log" 2>&1 \
    && echo "  OK $t" || { echo "  FAIL $t"; tail -20 "logs/smoke_${t}.log"; }
done

echo "=== 4. 多头冒烟 ==="
# --force：run_mt / adapt 默认「结果存在就跳过」，不加会让第二次冒烟静默跳过
python3 run_mt.py --split plateheldout --seeds 0 --epochs 1 --size 64 --bs 8 --force \
  --out results/smoke_mt.json > logs/smoke_mt.log 2>&1 \
  && echo "  OK multitask" || { echo "  FAIL multitask"; tail -20 logs/smoke_mt.log; }

echo "=== 5. 域适应冒烟 ==="
python3 adapt.py --task seg --shots 0,4 --ft-lr 2e-4 --ft-epochs 2 \
  --epochs 2 --size 64 --force --out results/smoke_adapt.json > logs/smoke_adapt.log 2>&1 \
  && echo "  OK adapt" || { echo "  FAIL adapt"; tail -20 logs/smoke_adapt.log; }

echo "=== 6. 汇总冒烟 ==="
python3 summarize.py --dir results --out results/smoke_report.md > /dev/null 2>&1 \
  && echo "  OK summarize" || echo "  FAIL summarize"

echo "=== 全部冒烟完成。正式跑: EPOCHS=60 SEEDS=0,1,2 bash run_all.sh ==="

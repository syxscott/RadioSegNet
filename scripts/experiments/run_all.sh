#!/bin/bash
# RadioSegNet 基线实验矩阵（v2）
#
#   bash run_all.sh                 # 全矩阵
#   EPOCHS=40 SEEDS=0,1,2 bash run_all.sh
#   ONLY=seg bash run_all.sh        # 只跑某个任务
#   FORCE=1 bash run_all.sh         # 覆盖已有结果
#
# 队列项格式： task|split|extra_args|tag
# 用 | 分隔，避免 set -- 把 --class-weight 当成位置参数。
set -u
cd "$(dirname "$0")"
mkdir -p results logs

EPOCHS=${EPOCHS:-60}
SEEDS=${SEEDS:-0,1,2}
SIZE=${SIZE:-256}
BS=${BS:-16}
JOBS=${JOBS:-6}
ONLY=${ONLY:-all}
FORCE=${FORCE:-0}

run_one() {
  local task=$1 split=$2 extra=$3 tag=$4
  local out="results/${task}_${split}${tag}.json"
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    echo "skip $out"; return 0
  fi
  if python3 run.py --task "$task" --split "$split" --seeds "$SEEDS" \
      --epochs "$EPOCHS" --size "$SIZE" --bs "$BS" $extra --out "$out" \
      > "logs/${task}_${split}${tag}.log" 2>&1; then
    echo "done $out"
  else
    echo "FAIL $out  (见 logs/${task}_${split}${tag}.log)"
  fi
}

queue=()
if [ "$ONLY" = "all" ] || [ "$ONLY" = "seg" ]; then
  queue+=("seg|literature|--class-weight none|")
  queue+=("seg|plateheldout|--class-weight none|")
  queue+=("seg|specimen|--class-weight none|")
  queue+=("seg|plateheldout|--class-weight median|_cwmedian")
  queue+=("seg|plateheldout|--class-weight sqrt|_cwsqrt")
  queue+=("seg|plateheldout|--base 64|_b64")
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "boundary" ]; then
  queue+=("boundary|literature|--class-weight none|")
  queue+=("boundary|plateheldout|--class-weight none|")
  queue+=("boundary|specimen|--class-weight none|")
  queue+=("boundary|plateheldout|--base 64|_b64")
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "attr" ]; then
  queue+=("attr|literature|--class-weight none|")
  queue+=("attr|plateheldout|--class-weight none|")
  queue+=("attr|specimen|--class-weight none|")
fi

echo "=== 队列 ${#queue[@]} 个作业，并行 $JOBS ==="
i=0
for item in "${queue[@]}"; do
  IFS='|' read -r t s e g <<< "$item"
  run_one "$t" "$s" "$e" "$g" &
  i=$((i+1))
  if [ $((i % JOBS)) -eq 0 ]; then wait; fi
done
wait

echo "=== 域适应 ==="
for task in seg boundary; do
  python3 adapt.py --task "$task" --shots 0,4,8,16,32 \
    --ft-lr 2e-4,1e-3 --ft-epochs 5,10 \
    --out "results/adapt_${task}.json" > "logs/adapt_${task}.log" 2>&1 &
done
wait

echo "=== 诊断与汇总 ==="
python3 diag.py --out results/diag.json > logs/diag.log 2>&1
python3 summarize.py --dir results --out results/report.md
echo "ALL DONE"

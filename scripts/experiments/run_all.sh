#!/bin/bash
# RadioSegNet 基线实验矩阵（v4）
#
#   bash run_all.sh                 # 全矩阵
#   EPOCHS=60 SEEDS=0,1,2 bash run_all.sh
#   ONLY=seg bash run_all.sh        # 只跑某个任务
#   FORCE=1 bash run_all.sh         # 覆盖已有结果
#
# 队列项格式： task|split|extra_args|tag
# 用 | 分隔，避免 set -- 把 --class-weight 当成位置参数。
set -u
cd "$(dirname "$0")"
mkdir -p results logs || { echo "无法创建 results/logs" >&2; exit 1; }
# 失败作业名逐行追加；结束时非空则整体 exit 1，避免自动化把失败当成功。
FAILS="logs/.failed"
: > "$FAILS" || { echo "无法写入 $FAILS" >&2; exit 1; }

EPOCHS=${EPOCHS:-60}
SEEDS=${SEEDS:-0,1,2}
SPLIT_SEED=${SPLIT_SEED:-20261223}
SIZE=${SIZE:-256}
BS=${BS:-12}
# 单卡 16 GB：每个作业约 2.5-4 GB，JOBS 默认 3，别开 6。
JOBS=${JOBS:-3}
case "$JOBS" in ''|*[!0-9]*) echo "JOBS 必须是正整数" >&2; exit 1 ;; esac
[ "$JOBS" -ge 1 ] || { echo "JOBS 必须 >= 1" >&2; exit 1; }
ONLY=${ONLY:-all}
case "$ONLY" in all|seg|boundary|attr|mt|adapt) ;; *) echo "ONLY 必须是 all/seg/boundary/attr/mt/adapt，当前 $ONLY" >&2; exit 1 ;; esac
FORCE=${FORCE:-0}
# 1 = 剔除与 val/test 重复标本的 train 面板（默认，防评估泄漏）；0 = 保留。
DEDUP=${DEDUP:-1}

DEDUP_FLAG=""; [ "$DEDUP" = "1" ] || DEDUP_FLAG="--no-dedup"

run_one() {
  local task=$1 split=$2 extra=$3 tag=$4
  local out="results/${task}_${split}${tag}.json"
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    echo "skip $out"; return 0
  fi
  if python3 run.py --task "$task" --split "$split" --seeds "$SEEDS" \
      --split-seed "$SPLIT_SEED" --epochs "$EPOCHS" --size "$SIZE" --bs "$BS" \
      $DEDUP_FLAG $extra \
      --out "$out" > "logs/${task}_${split}${tag}.log" 2>&1; then
    echo "done $out"
  else
    echo "FAIL $out  (见 logs/${task}_${split}${tag}.log)"
    echo "${task}_${split}${tag}" >> "$FAILS"
    return 1
  fi
}

wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
}

run_bg() {
  # mt/adapt 共用：后台跑，日志落 logs/<name>.log，打印 done/FAIL（与 run_one 一致）
  local name="$1"; shift
  if "$@" > "logs/${name}.log" 2>&1; then
    echo "done ${name}"
  else
    echo "FAIL ${name}  (见 logs/${name}.log)"
    echo "${name}" >> "$FAILS"
    return 1
  fi
}

queue=()
if [ "$ONLY" = "all" ] || [ "$ONLY" = "seg" ]; then
  queue+=("seg|literature|--class-weight sqrt --ignore-stuff|")
  queue+=("seg|plateheldout|--class-weight sqrt --ignore-stuff|")
  queue+=("seg|specimen|--class-weight sqrt --ignore-stuff|")
  queue+=("seg|plateheldout|--class-weight none --ignore-stuff|_cwnone")
  queue+=("seg|plateheldout|--class-weight median --ignore-stuff|_cwmedian")
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "boundary" ]; then
  # boundary 是二分类，权重在 train_boundary 里固定 [1.0, 3.0]（v2 实测 sqrt 会把
  # 正样本顶到背景的几十倍）。这里**不传 --class-weight**，传了也是被忽略的死参数。
  queue+=("boundary|literature||")
  queue+=("boundary|plateheldout||")
  queue+=("boundary|specimen||")
fi
if [ "$ONLY" = "all" ] || [ "$ONLY" = "attr" ]; then
  # attr 是图像级多标签分类，类别权重不适用（每个属性头各自 softmax）。
  queue+=("attr|literature||")
  queue+=("attr|plateheldout||")
  queue+=("attr|specimen||")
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

if [ "$ONLY" = "all" ] || [ "$ONLY" = "mt" ]; then
  echo "=== 多头（按 task_group 拆头）==="
  MT_FORCE=""; [ "$FORCE" = "1" ] && MT_FORCE="--force"
  for split in plateheldout specimen; do
    wait_slot
    run_bg "mt_${split}" python3 run_mt.py --split "$split" --seeds "$SEEDS" \
      --split-seed "$SPLIT_SEED" --epochs "$EPOCHS" --size "$SIZE" --bs "$BS" \
      $MT_FORCE $DEDUP_FLAG --out "results/mt_${split}.json" &
  done
  wait
fi

if [ "$ONLY" = "all" ] || [ "$ONLY" = "adapt" ]; then
  echo "=== 域适应 ==="
  AD_FORCE=""; [ "$FORCE" = "1" ] && AD_FORCE="--force"
  for task in seg boundary; do
    wait_slot
    run_bg "adapt_${task}" python3 adapt.py --task "$task" --shots 0,4,8,16,32 \
      --ft-lr 2e-4,1e-3 --ft-epochs 5,10 --epochs "$EPOCHS" --size "$SIZE" --bs "$BS" \
      --seeds "$SEEDS" --split-seed "$SPLIT_SEED" $AD_FORCE $DEDUP_FLAG \
      --out "results/adapt_${task}.json" &
  done
  wait
fi

echo "=== 属性基线与诊断汇总 ==="
# 正式队列必须生成多数类基线，否则汇总表的属性基线列为空。
if python3 attr_baseline.py --split-seed "$SPLIT_SEED" $DEDUP_FLAG \
    --out results/attr_majority_baseline.json > logs/attr_baseline.log 2>&1; then
  echo "done attr_baseline"
else
  echo "FAIL attr_baseline  (见 logs/attr_baseline.log)"
  echo "attr_baseline" >> "$FAILS"
fi
# diag 必须收到同一个 --size：它统计的是 letterbox 后的像素占比，
# 用默认 256 而实验跑 512 时，class_pixel_pct 与实验结果对不上。
# --split-seed / $DEDUP_FLAG 必须与上面各任务一致：diag 统计的是同一套划分。
if python3 diag.py --size "$SIZE" --split-seed "$SPLIT_SEED" $DEDUP_FLAG \
    --out results/diag.json > logs/diag.log 2>&1; then
  echo "done diag"
else
  echo "FAIL diag  (见 logs/diag.log)"
  echo "diag" >> "$FAILS"
fi
if python3 summarize.py --dir results --out results/report.md; then
  echo "done summarize"
else
  echo "FAIL summarize  (见上方输出)"
  echo "summarize" >> "$FAILS"
fi
if [ -s "$FAILS" ]; then
  echo "FAILED jobs:"
  sort "$FAILS"
  exit 1
fi
echo "ALL DONE"

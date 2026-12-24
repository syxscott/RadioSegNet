#!/bin/bash
# RadioSegNet v6 正式 15 组一键队列（与 v5 实际任务设置对齐，全部在同一台服务器上跑）。
#
#   JOBS=4 bash run_v6.sh       # RTX 3090 24GB：4 路
#   JOBS=3 bash run_v6.sh       # RTX 4080 16GB：3 路
#   FORCE=0 bash run_v6.sh      # 断点续跑：跳过已存在的作业（仅限同配置）
#
# 与 run_all.sh 的区别：run_all.sh 是统一默认矩阵（60 epoch / 3 seeds / BS12），
# 不是 v5 实际设置。本脚本固定：
#   run.py  : 40 epoch / BS16；boundary 5 seeds，其余 3 seeds
#   run_mt  : 30 epoch / BS12 / 2 seeds
#   adapt   : 40 epoch / BS16 / 2 seeds
# 输出目录版本化为 results_v6/，避免与旧 v5 结果混用。
set -u
# 高并发 DataLoader 会打开大量共享内存 fd；容器默认 1024 会触发 worker 被杀。
ulimit -n 65535 2>/dev/null || true
cd "$(dirname "$0")"

SIZE="${SIZE:-256}"
SPLIT_SEED="${SPLIT_SEED:-20261223}"
JOBS="${JOBS:-4}"
FORCE="${FORCE:-1}"
DEDUP="${DEDUP:-1}"
RS_EXPECT_SHA="${RS_EXPECT_SHA:-298d6d2f4945096b}"
case "$JOBS" in ''|*[!0-9]*) echo "JOBS 必须是正整数" >&2; exit 1 ;; esac
[ "$JOBS" -ge 1 ] || { echo "JOBS 必须 >= 1" >&2; exit 1; }
case "$SPLIT_SEED" in ''|*[!0-9]*) echo "SPLIT_SEED 必须是非负整数" >&2; exit 1 ;; esac
[ "$DEDUP" = "1" ] || { echo "v6 正式队列固定 DEDUP=1（防评估泄漏）" >&2; exit 1; }
case "$FORCE" in 0|1) ;; *) echo "FORCE 必须是 0 或 1" >&2; exit 1 ;; esac
DEDUP_FLAG=""
FORCE_FLAG=""; [ "$FORCE" = "1" ] && FORCE_FLAG="--force"

mkdir -p results_v6 logs_v6 || { echo "无法创建 results_v6/logs_v6" >&2; exit 1; }
FAILS="logs_v6/.failed"
: > "$FAILS" || { echo "无法写入 $FAILS" >&2; exit 1; }
export PYTHONIOENCODING=utf-8
export PYTHONHASHSEED=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

run_job() {
  local name="$1"; shift
  local out="results_v6/${name}.json"
  if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
    echo "[$(date +%T)] SKIP $name (exists)" | tee -a logs_v6/queue_v6.log
    return 0
  fi
  echo "[$(date +%T)] START $name" >> logs_v6/queue_v6.log
  python3 "$@" --out "$out" > "logs_v6/${name}.log" 2>&1
  local rc=$?
  echo "[$(date +%T)] END $name rc=$rc" >> logs_v6/queue_v6.log
  if [ "$rc" -ne 0 ]; then
    echo "FAIL $name (见 logs_v6/${name}.log)"
    echo "$name" >> "$FAILS"
    return 1
  fi
  echo "done $name"
  return 0
}

wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
}

echo "=== v6 预检：CUDA/bf16/磁盘/三模型 256px + 串行缓存预热 ==="
python3 preflight.py --size "$SIZE" --expect-sha "$RS_EXPECT_SHA" \
  --results results_v6 --logs logs_v6 || {
  echo "PREFLIGHT FAIL，正式队列未启动" >&2; exit 1;
}

echo "=== v6 属性多数类基线 ==="
python3 attr_baseline.py --split-seed "$SPLIT_SEED" $DEDUP_FLAG \
  --out results_v6/attr_majority_baseline_v6.json > logs_v6/attr_baseline.log 2>&1 || {
  echo "FAIL attr_baseline (见 logs_v6/attr_baseline.log)" >&2; exit 1;
}

echo "=== v6 正式队列：15 组，并行 $JOBS ==="
# 5 seg
wait_slot
run_job seg_literature_v6 run.py --task seg --split literature --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" --class-weight sqrt --ignore-stuff $DEDUP_FLAG &
wait_slot
run_job seg_plateheldout_v6 run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" --class-weight sqrt --ignore-stuff $DEDUP_FLAG &
wait_slot
run_job seg_specimen_v6 run.py --task seg --split specimen --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" --class-weight sqrt --ignore-stuff $DEDUP_FLAG &
wait_slot
run_job seg_plateheldout_cwnone_v6 run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" --class-weight none --ignore-stuff $DEDUP_FLAG &
wait_slot
run_job seg_plateheldout_cwmedian_v6 run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" --class-weight median --ignore-stuff $DEDUP_FLAG &
# 3 boundary（5 seeds）
wait_slot
run_job boundary_literature_v6 run.py --task boundary --split literature --seeds 0,1,2,3,4 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
wait_slot
run_job boundary_plateheldout_v6 run.py --task boundary --split plateheldout --seeds 0,1,2,3,4 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
wait_slot
run_job boundary_specimen_v6 run.py --task boundary --split specimen --seeds 0,1,2,3,4 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
# 3 attr（3 seeds）
wait_slot
run_job attr_literature_v6 run.py --task attr --split literature --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
wait_slot
run_job attr_plateheldout_v6 run.py --task attr --split plateheldout --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
wait_slot
run_job attr_specimen_v6 run.py --task attr --split specimen --seeds 0,1,2 --epochs 40 --size "$SIZE" --bs 16 --split-seed "$SPLIT_SEED" $DEDUP_FLAG &
# 2 multitask（30 epoch / 2 seeds / BS12）
wait_slot
run_job mt_plateheldout_v6 run_mt.py --split plateheldout --seeds 0,1 --epochs 30 --size "$SIZE" --bs 12 --split-seed "$SPLIT_SEED" $FORCE_FLAG $DEDUP_FLAG &
wait_slot
run_job mt_specimen_v6 run_mt.py --split specimen --seeds 0,1 --epochs 30 --size "$SIZE" --bs 12 --split-seed "$SPLIT_SEED" $FORCE_FLAG $DEDUP_FLAG &
# 2 adapt（40 epoch / 2 seeds / BS16）
wait_slot
run_job adapt_seg_v6 adapt.py --task seg --shots 0,4,8,16,32 --ft-lr 2e-4,1e-3 --ft-epochs 5,10 --epochs 40 --size "$SIZE" --bs 16 --seeds 0,1 --split-seed "$SPLIT_SEED" $FORCE_FLAG $DEDUP_FLAG &
wait_slot
run_job adapt_boundary_v6 adapt.py --task boundary --shots 0,4,8,16,32 --ft-lr 2e-4,1e-3 --ft-epochs 5,10 --epochs 40 --size "$SIZE" --bs 16 --seeds 0,1 --split-seed "$SPLIT_SEED" $FORCE_FLAG $DEDUP_FLAG &
wait

echo "=== v6 诊断 / 汇总 / 机器验收 ==="
python3 diag.py --size "$SIZE" --split-seed "$SPLIT_SEED" $DEDUP_FLAG \
  --out results_v6/diag.json > logs_v6/diag.log 2>&1 || {
  echo "FAIL diag (见 logs_v6/diag.log)"; echo "diag" >> "$FAILS";
}
python3 summarize.py --dir results_v6 --out results_v6/report.md > logs_v6/summarize.log 2>&1 || {
  echo "FAIL summarize (见 logs_v6/summarize.log)"; echo "summarize" >> "$FAILS";
}
python3 validate_results.py --dir results_v6 --size "$SIZE" --split-seed "$SPLIT_SEED" --expect-sha "$RS_EXPECT_SHA" \
  > logs_v6/validate.log 2>&1 || {
  echo "FAIL validate (见 logs_v6/validate.log)"; echo "validate" >> "$FAILS";
}

if [ -s "$FAILS" ]; then
  echo "V6 DONE WITH FAILURES:"
  sort "$FAILS"
  exit 1
fi
echo "V6 ALL DONE + VALIDATION PASS ($(date +%T))" | tee -a logs_v6/queue_v6.log

#!/bin/bash
# v5 第二阶段（后 9 组）实际使用的运行脚本（RTX 3090 / torch 2.9.1 上执行）。
#
# 与 run_all.sh 的差异（这些是实际跑 v5 时的设置）：
#   * run.py / adapt.py 未传 --bs -> 用各自 argparse 默认值（BS=16）；
#   * boundary 跑 5 个种子（SPECIMEN/LITERATURE/PLATEHELDOUT 都是 0..4）；
#   * run_mt.py 只跑 30 epoch / 2 种子 / BS 默认 12；run_all.sh 会给统一 EPOCHS/SEEDS/BS；
#   * 4 路并行（3090 24 GB：4 路约 7-9 GB 显存）。
# 前 6 组在另一台 RTX 4080 上单独跑过（见 docs/基线实验报告_v5_20261223.md §6）。
set -u
cd "$(dirname "$0")"
mkdir -p results logs
export PYTHONIOENCODING=utf-8
FAILS="logs/.failed"
: > "$FAILS"

run_job() {
  local name="$1"; shift
  echo "[$(date +%T)] START $name" >> logs/queue_rest.log
  python3 "$@" --out "results/${name}.json" > "logs/${name}.log" 2>&1
  local rc=$?
  echo "[$(date +%T)] END $name rc=$rc" >> logs/queue_rest.log
  # 函数最终返回 python 的退出码，并把失败作业名记下来（否则 echo 会吞掉失败）
  [ "$rc" -eq 0 ] || echo "$name" >> "$FAILS"
  return $rc
}

wait_slot() {
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 5; done
}

wait_slot; run_job seg_literature_v5 run.py --task seg --split literature --seeds 0,1,2 --epochs 40 --class-weight sqrt --ignore-stuff &
wait_slot; run_job boundary_literature_v5 run.py --task boundary --split literature --seeds 0,1,2,3,4 --epochs 40 &
wait_slot; run_job attr_literature_v5 run.py --task attr --split literature --seeds 0,1,2 --epochs 40 &
wait_slot; run_job seg_plateheldout_cwnone_v5 run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 40 --class-weight none --ignore-stuff &
wait_slot; run_job seg_plateheldout_cwmedian_v5 run.py --task seg --split plateheldout --seeds 0,1,2 --epochs 40 --class-weight median --ignore-stuff &
wait_slot; run_job boundary_plateheldout_v5 run.py --task boundary --split plateheldout --seeds 0,1,2,3,4 --epochs 40 &
wait_slot; run_job attr_plateheldout_v5 run.py --task attr --split plateheldout --seeds 0,1,2 --epochs 40 &
wait_slot; run_job mt_specimen_v5 run_mt.py --split specimen --seeds 0,1 --epochs 30 --force &
wait_slot; run_job adapt_boundary_v5 adapt.py --task boundary --shots 0,4,8,16,32 --ft-lr 2e-4,1e-3 --ft-epochs 5,10 --epochs 40 --seeds 0,1 --force &
wait
if [ -s "$FAILS" ]; then
  echo "ALL_DONE_WITH_FAILURES $(date +%T)" >> logs/queue_rest.log
  echo "FAILED jobs:"
  sort "$FAILS"
  exit 1
fi
echo "ALL_DONE $(date +%T)" >> logs/queue_rest.log

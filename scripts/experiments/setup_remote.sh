#!/bin/bash
# 远端环境准备 + 冒烟。开机后第一件事就跑这个。
set -eu
cd "$(dirname "$0")"

# results/ 和 logs/ 都在 .gitignore 里，干净仓库拉下来没有这两个目录，
# 不先建会让后面的重定向直接报错退出。
mkdir -p results logs

echo "=== 1. 依赖检查（只需 torch / numpy / cv2 / PIL）==="
python3 - <<'PY'
import os, sys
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
# v6：CPU 版 torch / 驱动不匹配时旧版只打印 cuda False 然后继续，
# 正式队列会在 CPU 上跑很久才失败。默认必须 CUDA 可用；显式 ALLOW_CPU=1 才放行。
if not torch.cuda.is_available():
    if os.environ.get("ALLOW_CPU") == "1":
        print("警告：ALLOW_CPU=1，继续使用 CPU（仅调试）")
    else:
        print("错误：CUDA 不可用。请检查 GPU、驱动和 torch 安装；"
              "如确需 CPU 调试请设 ALLOW_CPU=1")
        sys.exit(1)
if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
    print("错误：当前 GPU 不支持 bfloat16，而训练代码固定使用 bf16 autocast")
    sys.exit(1)
PY

echo "=== 2. 数据自检 ==="
python3 selfcheck.py

echo "=== 2.5 正式尺寸 GPU 预检（256px / bf16 / 三模型 forward+backward）==="
python3 preflight.py --size 256 --expect-sha "${RS_EXPECT_SHA:-298d6d2f4945096b}"

echo "=== 3. 冒烟（1 epoch / 64px / 单种子）==="
# v6：冒烟失败必须让脚本非零退出（旧版用 "&& echo OK || { echo FAIL; tail; }"，
# 失败分支的最后一条命令返回 0，set -eu 拦不住，脚本会打印「全部冒烟完成」并 exit 0）。
SMOKE_FAIL=0
for t in seg boundary attr; do
  if python3 run.py --task "$t" --split plateheldout --seeds 0 --epochs 1 --size 64 --bs 8 \
      --out "results/smoke_${t}.json" > "logs/smoke_${t}.log" 2>&1; then
    echo "  OK $t"
  else
    echo "  FAIL $t"; tail -20 "logs/smoke_${t}.log"; SMOKE_FAIL=1
  fi
done

echo "=== 4. 多头冒烟 ==="
# --force：run_mt / adapt 默认「结果存在就跳过」，不加会让第二次冒烟静默跳过
if python3 run_mt.py --split plateheldout --seeds 0 --epochs 1 --size 64 --bs 8 --force \
    --out results/smoke_mt.json > logs/smoke_mt.log 2>&1; then
  echo "  OK multitask"
else
  echo "  FAIL multitask"; tail -20 logs/smoke_mt.log; SMOKE_FAIL=1
fi

echo "=== 5. 域适应冒烟 ==="
if python3 adapt.py --task seg --shots 0,4 --ft-lr 2e-4 --ft-epochs 2 \
    --epochs 2 --size 64 --force --out results/smoke_adapt.json > logs/smoke_adapt.log 2>&1; then
  echo "  OK adapt"
else
  echo "  FAIL adapt"; tail -20 logs/smoke_adapt.log; SMOKE_FAIL=1
fi

echo "=== 6. 汇总冒烟 ==="
if python3 summarize.py --dir results --out results/smoke_report.md > /dev/null 2>&1; then
  echo "  OK summarize"
else
  echo "  FAIL summarize"; SMOKE_FAIL=1
fi

if [ "$SMOKE_FAIL" -ne 0 ]; then
  echo "=== 冒烟有失败项，见上方日志 ===" >&2
  exit 1
fi
echo "=== 全部冒烟完成。正式跑 v6 15 组: JOBS=4 bash run_v6.sh ==="

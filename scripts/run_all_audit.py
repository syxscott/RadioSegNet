# -*- coding: utf-8 -*-
"""批量实跑 scripts/audit/ 下的全部审计脚本，汇总成功/失败。

用法:
    conda run -n dev python scripts/run_all_audit.py

注意: 本脚本刻意放在 scripts/ 根目录而不是 scripts/audit/，
      否则它会把自己也列入扫描清单而无限递归。
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUD = os.path.join(ROOT, "scripts", "audit")

ok = 0
fail = 0
for f in sorted(os.listdir(AUD)):
    if not f.endswith(".py"):
        continue
    p = os.path.join(AUD, f)
    try:
        r = subprocess.run([sys.executable, p], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600,
                           cwd=ROOT, env={**os.environ, "OMP_NUM_THREADS": "1"})
    except subprocess.TimeoutExpired:
        # v6：旧版不捕获，一个脚本超时（全量扫描在慢盘上可能 >600s）会抛
        # traceback 中止整批，后续审计不再执行，也打印不出成功/失败汇总。
        fail += 1
        print("  [FAIL] %-26s timeout after 600s" % f)
        continue
    last = [l for l in (r.stdout or "").strip().split("\n") if l.strip()][-1:] or [""]
    if r.returncode == 0:
        ok += 1
        print("  [OK ] %-26s %s" % (f, last[0][:80]))
    else:
        fail += 1
        err = [l for l in (r.stderr or "").strip().split("\n") if l.strip()]
        print("  [FAIL] %-26s %s" % (f, err[-1][:160] if err else "?"))
print()
print("成功 %d / 失败 %d" % (ok, fail))
sys.exit(1 if fail else 0)
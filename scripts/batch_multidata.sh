#!/usr/bin/env bash
# M22 多数据集批量轨迹积累编排：等 HumanEval 批量完成 → 下载 MBPP+/LCB 数据
# → MBPP 批量 → LCB 批量 → 汇总。SWE-bench 仅生成任务清单（M23 执行器未上线）。
set -u
cd /Users/weixiaobin/repos/xbw/rsi
LOG=runs/batch/multidata.log
echo "== 编排启动 $(date +%H:%M:%S) ==" >> "$LOG"

# 1) 等 HumanEval 批量（PID 28127）结束
while kill -0 28127 2>/dev/null; do sleep 60; done
echo "== HumanEval 批量完成 $(date +%H:%M:%S) ==" >> "$LOG"

# 2) datasets 可用性检查
if ! .venv/bin/python -c "import datasets" 2>/dev/null; then
  echo "错误: datasets 未安装，编排终止" >> "$LOG"; exit 1
fi

# 3) 导出数据集为本地 JSONL（MBPP+ 前 80 题 / LCB 前 40 题 / SWE-bench 清单 50 题）
mkdir -p data
.venv/bin/python - <<'PYEOF' >> "$LOG" 2>&1
import json
from datasets import load_dataset

mbpp = load_dataset("evalplus/mbppplus")["test"]
with open("data/mbppplus.jsonl", "w", encoding="utf-8") as f:
    for r in list(mbpp)[:80]:
        f.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
print("MBPP+ 导出: 80 题")

lcb = load_dataset("livecodebench/code_generation")["test"]
with open("data/lcb.jsonl", "w", encoding="utf-8") as f:
    for r in list(lcb)[:40]:
        f.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
print("LCB 导出: 40 题")

swe = load_dataset("princeton-nlp/SWE-bench_Lite")["test"]
with open("data/swebench_lite.jsonl", "w", encoding="utf-8") as f:
    for r in list(swe)[:50]:
        f.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
print("SWE-bench Lite 清单: 50 题")
PYEOF

# 4) MBPP 批量（80 题 × ~400 tokens/题预算）
for i in $(seq 0 9); do
  off=$((i * 8))
  echo "== MBPP 分片 $i offset=$off $(date +%H:%M:%S) ==" >> "$LOG"
  .venv/bin/python -u -m rsi.cli evaluate --dataset mbpp --dataset-path data/mbppplus.jsonl \
    --dataset-offset $off --tasks 8 --concurrency 1 --max-tokens 400000 >> "$LOG" 2>&1
  sleep 15
done

# 5) LCB 批量（40 题 = 5 片 × 8）
for i in $(seq 0 4); do
  off=$((i * 8))
  echo "== LCB 分片 $i offset=$off $(date +%H:%M:%S) ==" >> "$LOG"
  .venv/bin/python -u -m rsi.cli evaluate --dataset lcb --dataset-path data/lcb.jsonl \
    --dataset-offset $off --tasks 8 --concurrency 1 --max-tokens 400000 >> "$LOG" 2>&1
  sleep 15
done

# 6) SWE-bench 清单生成（不跑轨迹——M23 执行器未上线）
.venv/bin/python -u -m rsi.cli evaluate --dataset swebench --dataset-path data/swebench_lite.jsonl \
  --tasks 10 --max-tokens 100000 >> "$LOG" 2>&1

# 7) 汇总
echo "== 汇总 $(date +%H:%M:%S) ==" >> "$LOG"
.venv/bin/python - <<'PYEOF' >> "$LOG" 2>&1
import json, glob
total, verified = 0, 0
for p in glob.glob("runs/trajectories/*.jsonl"):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            s = json.loads(line)
            total += 1
            verified += 1 if s.get("verified") else 0
print(f"轨迹总量: {total}, verified: {verified}")
PYEOF
echo "== 编排完成 $(date +%H:%M:%S) ==" >> "$LOG"

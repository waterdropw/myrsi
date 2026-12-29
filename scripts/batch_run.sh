#!/bin/zsh
# M11~M13 批处理总控：多模型队列下依次执行全部实验，最后汇总 runs/final_summary.json
# 每步失败不中断（日志独立），汇总时记录各步状态。
set -u
cd /Users/weixiaobin/repos/xbw/rsi
PY=.venv/bin/python
mkdir -p runs
PROGRESS=runs/batch_progress.log

step() {
  echo "== $(date '+%H:%M:%S') $1 ==" >> "$PROGRESS"
}

step "E0 单测回归"
$PY -m pytest -q > runs/e0_pytest.log 2>&1 && echo "E0 PASS" >> "$PROGRESS" || echo "E0 FAIL" >> "$PROGRESS"

step "E1 多模型连通验证"
$PY -m rsi.cli ping > runs/e1_ping.log 2>&1 && echo "E1 PASS" >> "$PROGRESS" || echo "E1 FAIL" >> "$PROGRESS"

step "E2 M11-R: code-only headroom 复测（多模型队列，6 代）"
$PY -u -m rsi.cli evolve --humaneval 5 --concurrency 4 --generations 6 --pop-size 2 --code-only --max-tokens 3000000 > runs/e2_codeonly_multi.log 2>&1
echo "E2 DONE" >> "$PROGRESS"

step "E3 M11-L: 10 代长跑（多模型队列）"
$PY -u -m rsi.cli evolve --humaneval 5 --concurrency 4 --generations 10 --pop-size 3 --max-tokens 5000000 > runs/e3_longrun_multi.log 2>&1
echo "E3 DONE" >> "$PROGRESS"

step "E4 M12: 多分支分解（branching=2）+ 树执行 + Shapley credit 验证"
$PY -u -m rsi.cli decompose --humaneval-id 1 --depth 2 --branching 2 --solve --max-tokens 500000 > runs/e4_decompose.log 2>&1
$PY -u -m rsi.cli execute --humaneval-id 1 --depth 2 --max-tokens 500000 > runs/e4_execute.log 2>&1
echo "E4 DONE" >> "$PROGRESS"

step "汇总 runs/final_summary.json"
$PY - <<'PYEOF'
import glob
import json

summary: dict = {"steps": {}}

# 各步状态
for line in open("runs/batch_progress.log"):
    line = line.strip()
    if line.startswith("E") and ("PASS" in line or "FAIL" in line or "DONE" in line):
        step_id, status = line.split(maxsplit=1)
        summary["steps"][step_id] = status

# E2/E3 轨迹要点
for eid, pattern in (("E2", "runs/e2_*.log"), ("E3", "runs/e3_*.log")):
    logs = sorted(glob.glob(pattern))
    if not logs:
        continue
    text = open(logs[-1]).read()
    rec = {}
    for line in text.splitlines():
        if line.strip().startswith("gen "):
            rec.setdefault("last_gen_line", line.strip())
        if "已入库" in line:
            rec["commit_line"] = line.strip()
    summary[eid] = {"log": logs[-1], **rec}

# 最新 evolve JSON（含 equal_budget 声明）
evolves = sorted(glob.glob("runs/evolve_*.json"))
if evolves:
    data = json.load(open(evolves[-1]))
    summary["latest_evolve"] = {
        "file": evolves[-1],
        "equal_budget": data.get("equal_budget"),
        "best": data.get("best", {}).get("fitness"),
        "records_tail": data.get("records", [])[-3:],
    }

# E4 树执行报告
execs = sorted(glob.glob("runs/execute_*.json"))
if execs:
    summary["E4_execute"] = json.load(open(execs[-1]))

json.dump(summary, open("runs/final_summary.json", "w"), ensure_ascii=False, indent=2)
print("final_summary.json written")
PYEOF
echo "BATCH COMPLETE $(date '+%H:%M:%S')" >> "$PROGRESS"

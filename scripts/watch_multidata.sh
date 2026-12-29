#!/usr/bin/env bash
# 完成监控：轮询编排日志直到出现"编排完成"，然后写汇总文件。
cd /Users/weixiaobin/repos/xbw/rsi
LOG=runs/batch/multidata.log
while ! grep -q "编排完成" "$LOG" 2>/dev/null; do sleep 120; done
sleep 5
{
  echo "== 最终汇总 $(date +%H:%M:%S) =="
  grep -E "^== |根节点验证|已验证轨迹入库|MBPP\+ 导出|LCB 导出|SWE-bench Lite 清单|轨迹总量" "$LOG" | tail -40
  .venv/bin/python - <<'PYEOF'
import json, glob, collections
total, verified = 0, 0
by_prefix = collections.Counter()
for p in glob.glob("runs/trajectories/*.jsonl"):
    for line in open(p, encoding="utf-8"):
        if line.strip():
            s = json.loads(line)
            total += 1
            if s.get("verified"):
                verified += 1
            by_prefix[s.get("task_id", "?").split("/")[0]] += 1
print(f"轨迹总量: {total}, verified: {verified}")
print("按数据集分布:", dict(by_prefix))
PYEOF
} > runs/batch/FINAL_SUMMARY.txt 2>&1
echo "done"

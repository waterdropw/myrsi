"""observed 分桶真实统计（含去重判断）。"""

import collections
import glob
import json

seen_keys = set()
total, dup = 0, 0
projects = collections.Counter()
for p in sorted(glob.glob("runs/trajectories/observed_*.jsonl")):
    n_file = 0
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        s = json.loads(line)
        key = (s.get("task_id") or s.get("prompt", "")[:100], s.get("solution", "")[:100])
        n_file += 1
        total += 1
        if key in seen_keys:
            dup += 1
            continue
        seen_keys.add(key)
        projects[s.get("project", "本机/未知")] += 1

print(f"observed 总行数: {total}  唯一样本: {total - dup}  重复: {dup}")
print("按来源项目（唯一样本）:")
for k, v in projects.most_common(15):
    print(f"  {k}: {v}")

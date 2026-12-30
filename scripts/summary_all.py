"""全量轨迹汇总（跨全部日期文件，按数据集分布）。"""

import glob
import json
import collections

total, verified = 0, 0
by_ds = collections.Counter()
for p in sorted(glob.glob("runs/trajectories/*.jsonl")):
    for line in open(p, encoding="utf-8"):
        if not line.strip():
            continue
        s = json.loads(line)
        total += 1
        if s.get("verified"):
            verified += 1
        tid = s.get("task_id", "?")
        ds = tid.split("/")[0] if "/" in tid else "LADDER变体"
        by_ds[ds] += 1

print(f"轨迹总量: {total}  verified: {verified}")
print("按数据集分布:")
for ds, n in by_ds.most_common(10):
    print(f"  {ds}: {n}")

"""验证 MBPP 适配器修复（一次性）。"""

from rsi.verify.mbpp import load_mbpp_tasks

tasks = load_mbpp_tasks(limit=3, source_path="data/mbppplus.jsonl")
print("MBPP 加载:", len(tasks), "题")
if tasks:
    print("首题:", tasks[0].id, "|", tasks[0].prompt[:60].replace("\n", " "))

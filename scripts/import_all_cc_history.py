"""M21 全量历史回流：扫描 ~/.claude/projects 全部项目的历史 CC 会话。"""

import collections
from pathlib import Path

from rsi.verify.observed import ObservedFlywheel, TranscriptImporter

projects = Path.home() / ".claude" / "projects"
importer = TranscriptImporter(source="claude_code")
fw = ObservedFlywheel()

files = sorted(projects.glob("*/*.jsonl"))
print(f"扫描 {len(files)} 个 CC 会话文件（{len(list(projects.iterdir()))} 个项目）")

total = 0
by_project = collections.Counter()
failed = 0
for f in files:
    try:
        samples = importer.parse(f)
        if samples:
            project = f.parent.name.replace("-Users-weixiaobin-", "").replace("-Users-weixiaobin-", "")
            for s in samples:
                s["project"] = project  # 来源项目标注（分层数据治理用）
            total += fw.add_observed(samples)
            by_project[project] = len(samples)
    except Exception:  # noqa: BLE001  坏文件跳过不阻塞
        failed += 1

print(f"导入完成: {total} 条观测样本（verified=False, bucket=observed）")
print(f"跳过坏文件: {failed}")
print("按项目分布（Top 10）:")
for project, n in by_project.most_common(10):
    print(f"  {project}: {n}")

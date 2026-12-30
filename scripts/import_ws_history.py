"""M21 扩展回流：ws33/ws34 远程机器的 CC 历史会话导入（带机器来源标注）。"""

import collections
from pathlib import Path

from rsi.verify.observed import ObservedFlywheel, TranscriptImporter

fw = ObservedFlywheel()
importer = TranscriptImporter(source="claude_code")

total, failed = 0, 0
by_src = collections.Counter()
for machine in ("ws33", "ws34"):
    root = Path(f"data/cc_{machine}")
    files = sorted(root.rglob("*.jsonl"))
    print(f"{machine}: {len(files)} 个会话文件")
    for f in files:
        try:
            samples = importer.parse(f)
            if samples:
                # 来源标注: 机器 + 远程项目目录（cwd 对应项目）
                project = f.parent.name.replace("-Users-weixiaobin-", "")
                for s in samples:
                    s["project"] = f"{machine}/{project}"
                    s["machine"] = machine
                total += fw.add_observed(samples)
                by_src[machine] = len(samples)
        except Exception:  # noqa: BLE001  坏文件跳过
            failed += 1

print(f"导入完成: {total} 条观测样本（observed 分桶）")
print(f"跳过坏文件: {failed}")
print("按机器分布:", dict(by_src))

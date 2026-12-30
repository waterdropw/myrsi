"""验证真实 CC transcript 格式兼容性（一次性，取其它项目的真实历史会话）。"""

import json
from pathlib import Path

from rsi.verify.observed import TranscriptImporter

# 取一个真实项目（neurapi）的历史会话
sample = Path(
    "/Users/weixiaobin/.claude/projects/-Users-weixiaobin-Repos-xbw-neurapi/"
    "e46138df-0be9-4635-ac02-0bca4e3ce722.jsonl"
)
print("文件存在:", sample.exists(), "大小:", sample.stat().st_size if sample.exists() else 0)

# 看原始结构（首 3 行的 type/content 形状）
for i, line in enumerate(sample.read_text(encoding="utf-8").splitlines()[:5]):
    if not line.strip():
        continue
    try:
        rec = json.loads(line)
        msg = rec.get("message") or {}
        content = msg.get("content")
        shape = type(content).__name__
        if isinstance(content, list) and content:
            shape += f"[{content[0].get('type', '?') if isinstance(content[0], dict) else '?'}]"
        print(f"  行{i}: type={rec.get('type')} content={shape} len={len(str(content))}")
    except Exception as exc:  # noqa: BLE001
        print(f"  行{i}: 解析失败 {exc}")

# 用真实适配器解析
importer = TranscriptImporter(source="claude_code")
samples = importer.parse(sample)
print(f"解析产出: {len(samples)} 条观测样本")
if samples:
    print("样例 prompt:", samples[0]["prompt"][:80].replace("\n", " "))
    print("样例 solution 长度:", len(samples[0]["solution"]))

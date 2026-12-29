"""M21：观测飞轮——真实使用轨迹的独立分桶（与门验证主飞轮严格隔离）。

数据污染防线（继承主飞轮原则）：
- 观测样本来自真实使用（Claude Code 会话等），**没有验证门背书** → 标注
  `verified=False`、`source=<运行时名>`，写入独立分桶文件（observed_*.jsonl），
  绝不混入主轨迹库——GRPO 训练侧按分桶取用（verified 直接训练，observed 作
  弱标签/偏好数据，需二次确认）。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rsi.decompose.data_flywheel import DEFAULT_TRAJECTORY_DIR


class ObservedFlywheel:
    """观测轨迹分桶库（observed_*.jsonl，与主轨迹库物理隔离）。"""

    def __init__(self, output_dir: str | Path = DEFAULT_TRAJECTORY_DIR):
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path_for_today(self) -> Path:
        return self._dir / f"observed_{time.strftime('%Y%m%d')}.jsonl"

    def add_observed(self, samples: list[dict[str, Any]], path: str | Path | None = None) -> int:
        """写入观测轨迹批次。每个样本强制标注 verified=False + source。"""
        written = 0
        target = Path(path) if path else self._path_for_today()
        with target.open("a", encoding="utf-8") as f:
            for sample in samples:
                enforced = {**sample, "verified": False, "bucket": "observed"}
                if not enforced.get("source"):
                    enforced["source"] = "unknown_runtime"
                enforced["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                f.write(json.dumps(enforced, ensure_ascii=False) + "\n")
                written += 1
        return written

    def load(self, path: str | Path | None = None) -> list[dict[str, Any]]:
        target = Path(path) if path else self._path_for_today()
        if not target.exists():
            return []
        out = []
        for line in target.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out


class TranscriptImporter:
    """Claude Code 会话 transcript（JSONL）→ 观测轨迹样本。

    Claude Code 的会话记录在 ~/.claude/projects/<project>/*.jsonl，
    每行含 type=user/assistant 的消息结构。解析为"任务-响应"轨迹对，
    标注 unverified——交由 ObservedFlywheel 分桶。
    """

    def __init__(self, source: str = "claude_code"):
        self._source = source

    def parse(self, transcript_path: str | Path) -> list[dict[str, Any]]:
        """解析 transcript，抽取 (prompt, response) 对作为观测样本。"""
        samples: list[dict[str, Any]] = []
        pending_prompt: str | None = None
        for line in Path(transcript_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue  # 坏行跳过（宁可丢样本不可崩）
            msg_type = record.get("type")
            message = record.get("message") or {}
            content = self._extract_text(message.get("content"))
            if msg_type == "user" and content:
                pending_prompt = content
            elif msg_type == "assistant" and content and pending_prompt:
                samples.append(
                    {
                        "source": self._source,
                        "prompt": pending_prompt,
                        "solution": content,
                        "session_file": Path(transcript_path).name,
                    }
                )
                pending_prompt = None
        return samples

    @staticmethod
    def _extract_text(content: Any) -> str:
        """兼容 content 为字符串或分块列表两种结构。"""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
            )
        return ""

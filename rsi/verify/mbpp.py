"""MBPP+ 数据集接入： Mostly Basic Python Problems（加强测试版）。

- 原始数据: HuggingFace `mbpp` (sanitized) / `evalplus/mbppplus`（MBPP+）
- 字段: task_id / text（题面）/ code（参考解）/ test_list（assert 测试列表）
- 转换: Task(prompt=text, test=join(test_list) + ALL_PASS 尾)
- MBPP+ 的测试以 `assert` 为主，与框架沙盒协议天然兼容
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsi.verify.tasks import Task


def load_mbpp_tasks(
    limit: int | None = None,
    offset: int = 0,
    source_path: str | Path | None = None,
) -> list[Task]:
    """加载 MBPP+ 任务。

    source_path: 本地 JSONL/JSON 文件（每行/每项含 task_id/text/test_list/code）；
    缺省时尝试 datasets 库从 HuggingFace 拉取 evalplus/mbppplus（需联网+datasets）。
    """
    records = _load_records(source_path)
    tasks: list[Task] = []
    for rec in records[offset:]:
        text = str(rec.get("text") or rec.get("prompt") or rec.get("question", "")).strip()
        tests = rec.get("test_list") or rec.get("test") or []
        if isinstance(tests, str):
            tests = [tests]
        if not text or not tests:
            continue
        task_id = f"MBPP/{rec.get('task_id', len(tasks) + offset + 1)}"
        # entry_point 从参考解提取（供 HumanEval 风格 check 包装，可选）
        entry = _extract_entry(rec.get("code", ""))
        test_body = "\n".join(str(t).rstrip() for t in tests if str(t).strip())
        test = test_body + "\nprint('ALL_PASS')\n"
        prompt = f"{text}\n\n参考函数签名：\n```python\n{entry}\n```\n"
        tasks.append(Task(id=task_id, prompt=prompt, test=test))
        if limit and len(tasks) >= limit:
            break
    return tasks


def _extract_entry(code: str) -> str:
    """从参考解提取首个函数签名（缺省回退占位）。"""
    for line in code.splitlines():
        if line.strip().startswith("def "):
            return line.strip()
    return "def solution():\n    ..."


def _load_records(source_path: str | Path | None) -> list[dict[str, Any]]:
    """加载原始记录：本地文件优先，否则 datasets 库拉取。"""
    if source_path:
        path = Path(source_path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [data])
    try:
        from datasets import load_dataset  # 延迟导入：离线环境不炸
    except ImportError as exc:
        raise RuntimeError("未安装 datasets 库，且未提供本地 source_path") from exc
    ds = load_dataset("evalplus/mbppplus")["test"]
    return [dict(r) for r in ds]

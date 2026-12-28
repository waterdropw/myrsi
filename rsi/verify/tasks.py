"""Frozen 评测任务加载：evals/ 目录对演化算子只读（L3 审计强制）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_DEFAULT_EVALS = Path(__file__).resolve().parent.parent.parent / "evals" / "tasks.json"


@dataclass(frozen=True)
class Task:
    id: str
    prompt: str
    test: str          # assert 断言代码，与解法代码拼接后运行


def load_tasks(path: str | Path = _DEFAULT_EVALS, limit: int | None = None) -> list[Task]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    tasks = [Task(id=t["id"], prompt=t["prompt"], test=t["test"]) for t in raw]
    return tasks if limit is None else tasks[:limit]

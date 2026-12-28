"""HumanEval 适配器：把 openai/human-eval 数据转换为 RSI 的 Task 格式。

评测协议（HumanEval 标准）：
- executor 收到函数签名 + docstring，产出完整实现（含签名）
- 沙盒运行：解法代码 + test 代码 + `check(<entry_point>)`

原始数据 `evals/humaneval/HumanEval.jsonl(.gz)` 为 frozen，演化不可触碰（L3 门约束）。
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from rsi.verify.tasks import Task

_DEFAULT_DATA = Path(__file__).resolve().parent.parent.parent / "evals" / "humaneval" / "HumanEval.jsonl"

_COMPLETION_INSTRUCTION = (
    "完成以下 Python 函数的实现（函数体可能为空或仅有文档字符串，需要补全逻辑）：\n\n"
    "```python\n{signature}\n```"
)


def load_humaneval_tasks(
    path: str | Path = _DEFAULT_DATA, limit: int = 20, offset: int = 0
) -> list[Task]:
    """加载 HumanEval 子集（默认前 20 题，task_id 顺序稳定 = frozen）。"""
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    tasks: list[Task] = []
    with opener(p, "rt", encoding="utf-8") as f:  # type: ignore[operator]
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            tasks.append(_convert(raw))
    return tasks[offset : offset + limit]


def _convert(raw: dict) -> Task:
    entry_point = raw["entry_point"]
    # HumanEval 测试以 check(candidate) 形式编写，把入口函数注入候选
    test = f"{raw['test']}\ncheck({entry_point})\nprint('ALL_PASS')"
    return Task(
        id=raw["task_id"],
        prompt=_COMPLETION_INSTRUCTION.format(signature=raw["prompt"]),
        test=test,
    )

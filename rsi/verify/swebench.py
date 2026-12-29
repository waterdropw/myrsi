"""SWE-bench Lite 数据集接入：真实 GitHub issue 修复（仓库级工程任务）。

当前阶段（M23 前置）：仅实现**数据加载与格式转换**——
Task(id=instance_id, prompt=issue 描述, test=<meta 标记>)；
真正的执行需要 repo 环境（依赖安装 + test_patch 应用 + 测试套件运行），
由 M23 专用沙盒执行器承接（与现有 run_script 单文件沙盒不同架构）。

Task.test 约定：占位 "print('SWEBENCH_PENDING')\n"——防止误用单文件沙盒
跑仓库级任务产生假阳性；evaluate/批量脚本按 task.id 前缀 SWEBENCH/ 跳过执行。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsi.verify.tasks import Task

PENDING_TEST = "print('SWEBENCH_PENDING')\n"


def load_swebench_tasks(
    limit: int | None = None,
    offset: int = 0,
    source_path: str | Path | None = None,
) -> list[Task]:
    """加载 SWE-bench Lite 任务（本地 JSONL/JSON 优先，否则 datasets 拉取）。"""
    records = _load_records(source_path)
    tasks: list[Task] = []
    for rec in records[offset:]:
        issue = str(rec.get("problem_statement", "")).strip()
        instance_id = str(rec.get("instance_id", f"swebench_{len(tasks) + offset + 1}"))
        repo = str(rec.get("repo", ""))
        if not issue:
            continue
        prompt = (
            f"[仓库级任务] {repo}\n\n"
            f"Issue 描述：\n{issue}\n\n"
            "请在目标仓库中定位并修复该 issue（M23 沙盒执行器上线前仅作为规划任务）。\n"
        )
        tasks.append(
            Task(
                id=f"SWEBENCH/{instance_id}",
                prompt=prompt,
                test=PENDING_TEST,  # 占位：M23 执行器替换为 repo 测试套件
            )
        )
        if limit and len(tasks) >= limit:
            break
    return tasks


def _load_records(source_path: str | Path | None) -> list[dict[str, Any]]:
    if source_path:
        path = Path(source_path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [data])
    try:
        from datasets import load_dataset  # 延迟导入
    except ImportError as exc:
        raise RuntimeError("未安装 datasets 库，且未提供本地 source_path") from exc
    ds = load_dataset("princeton-nlp/SWE-bench_Lite")["test"]
    return [dict(r) for r in ds]

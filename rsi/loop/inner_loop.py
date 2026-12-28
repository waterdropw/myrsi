"""InnerLoop：任务内自修复（分钟级，失败后的快速局部重试）。

流程（docs/IMPLEMENTATION_DESIGN.md 3.3）：
执行任务 → 失败 → LLM 反思失败原因并改进 Agent 设定文档 → 重跑验证
最多 K 次 → 仍失败则上报 OuterLoop 作为选择信号（适应度自然偏低）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.grammar.symbols import Symbol, replace_symbol, split_symbols
from rsi.verify.harness_runner import HarnessRunner, TaskResult
from rsi.verify.tasks import Task

_REPAIR_SYSTEM = (
    "你是 Agent 自修复引擎。分析编程任务失败原因，"
    "通过改进 Agent 设定文档（而非直接给出答案代码）来修复问题。只返回要求的 JSON。"
)


@dataclass(frozen=True)
class RepairTrace:
    attempt: int
    applied: bool     # 本轮是否成功应用了设定修改
    success: bool     # 修复后任务是否全部通过
    detail: str = ""


class RepairProvider(Protocol):
    def complete(self, role: str, prompt: str, system: str | None = None, **kw: Any) -> str: ...

    def complete_json(self, role: str, prompt: str, system: str | None = None, **kw: Any) -> Any: ...


class SelfRepairLoop:
    """对失败任务做 K 次反思-修改-重试的局部修复循环。"""

    def __init__(self, provider: RepairProvider, runner: HarnessRunner, max_retries: int = 3):
        self._provider = provider
        self._runner = runner
        self._max_retries = max_retries

    def repair(
        self, genome: Genome, failed_tasks: list[Task], budget: IterationBudget
    ) -> tuple[Genome, list[RepairTrace], bool]:
        """尝试修复 genome 使 failed_tasks 全部通过。

        返回 (修复后的 genome 副本, 轨迹, 是否成功)。
        """
        current = Genome(
            files=dict(genome.files),
            generation=genome.generation,
            parent_ids=list(genome.parent_ids),
            meta=dict(genome.meta),
        )
        traces: list[RepairTrace] = []
        success = False

        for attempt in range(1, self._max_retries + 1):
            results, score = self._runner.run_tasks(current, failed_tasks)
            budget.charge(tokens=sum(r.tokens for r in results), iters=len(results))
            if score == 1.0:
                success = True
                traces.append(RepairTrace(attempt, False, True, "all failed tasks fixed"))
                break
            if budget.exhausted:
                traces.append(RepairTrace(attempt, False, False, "budget exhausted"))
                break

            prompt = self._reflection_prompt(current, failed_tasks, results)
            try:
                plan = self._provider.complete_json(
                    "mutator", prompt, system=_REPAIR_SYSTEM, cache=False
                )
            except Exception as exc:  # noqa: BLE001  反思失败记录后重试
                budget.charge(tokens=100, iters=1)
                traces.append(RepairTrace(attempt, False, False, f"reflect error: {exc}"[:120]))
                continue
            budget.charge(
                tokens=(len(prompt) + len(json.dumps(plan, ensure_ascii=False))) // 3, iters=1
            )

            target = str(plan.get("target", "")) if isinstance(plan, dict) else ""
            new_content = str(plan.get("new_content", "")) if isinstance(plan, dict) else ""
            applied = self._apply(current, target, new_content)
            traces.append(
                RepairTrace(attempt, applied, False, f"target={target!r}" if applied else "apply failed")
            )

        return current, traces, success

    # ---------- 内部 ----------

    def _reflection_prompt(
        self, genome: Genome, tasks: list[Task], results: list[TaskResult]
    ) -> str:
        result_by_id = {r.task_id: r for r in results}
        failures = "\n".join(
            f"- 任务 {t.id}：{t.prompt}\n"
            f"  错误片段: {(result_by_id[t.id].stderr_excerpt if t.id in result_by_id else '') or '（无输出差异）'}"
            for t in tasks
        )
        settings = "\n\n".join(f"### {p}\n{c}" for p, c in sorted(genome.files.items()))
        return (
            f"以下编程任务失败：\n{failures}\n\n"
            f"当前 Agent 设定文档：\n{settings}\n\n"
            "请分析失败原因，选择一个最需要改进的节（target 为节名，如 '审题'），"
            '返回 JSON：{"target": "节名", "new_content": "替换后的完整节内容（含标题行）"}。'
            "改进必须直接针对失败原因，且保持文档其余部分不变。"
        )

    def _apply(self, genome: Genome, target: str, new_content: str) -> bool:
        """把修改应用到 genome.files（按 节名 → 文件路径 → 追加新节 的顺序兜底）。"""
        if not target or not new_content.strip():
            return False
        files = dict(genome.files)

        # 1) 按节名匹配
        for path in sorted(files):
            names = {s.name for s in split_symbols({path: files[path]})}
            if target in names:
                genome.files = replace_symbol(
                    files, Symbol(path, "section", target, ""), new_content
                )
                return True

        # 2) 按文件路径整体替换
        if target in files:
            genome.files = replace_symbol(
                files, Symbol(target, "file", Path(target).name, ""), new_content
            )
            return True

        # 3) 兜底：作为新节追加到第一个 SKILL 文件
        skill = next((p for p in sorted(files) if p.startswith("SKILLS/")), None)
        if skill:
            genome.files = {
                **files,
                skill: files[skill].rstrip() + "\n\n" + new_content.strip() + "\n",
            }
            return True
        return False

"""HarnessRunner：用 Genome 的 Prompt/Skill 驱动执行 Agent 解题，并在沙盒中验证。

Genome 文件即"被演化对象"（AGENT_PROMPT.md + SKILLS/*.md）；
Harness 本体是固定代码，不参与演化——M2 阶段先演化文本层，
代码级自我修改（DGM 式）留到 M3+（见 docs/IMPLEMENTATION_DESIGN.md 3.2）。
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Protocol

from rsi.core.genome import Genome
from rsi.grammar.symbols import extract_code_block
from rsi.verify.sandbox import run_script
from rsi.verify.tasks import Task

_EXECUTOR_SYSTEM_HEADER = "你是被评测的 Agent，严格遵循以下角色设定与技能文档完成任务。\n\n"


@dataclass(frozen=True)
class TaskResult:
    task_id: str
    passed: bool
    exit_code: int
    stderr_excerpt: str
    tokens: int
    solution: str = ""  # M22: 解法文本（供飞轮轨迹入库）


class RunnerProvider(Protocol):
    def complete(self, role: str, prompt: str, system: str | None = None, **kw) -> str: ...


class HarnessRunner:
    """驱动"Genome → 生成解法 → 沙盒运行测试"的单任务/批量评估器。"""

    def __init__(self, provider: RunnerProvider, sandbox_timeout: float = 30.0):
        self._provider = provider
        self._timeout = sandbox_timeout

    # ---------- prompt 组装 ----------

    def _system_prompt(self, genome: Genome) -> str:
        parts = [genome.files[p] for p in sorted(genome.files) if p.endswith(".md")]
        return _EXECUTOR_SYSTEM_HEADER + "\n\n".join(parts)

    def _solve(self, genome: Genome, task: Task, tier: str | None = None) -> tuple[str, int]:
        prompt = (
            f"任务：{task.prompt}\n\n"
            "请给出满足要求的 Python 实现（一个 ```python 代码块）。"
        )
        kwargs = {"system": self._system_prompt(genome)}
        if tier:
            kwargs["tier"] = tier  # M19.3: 按层难度选档（heavy/main/light）
        out = self._provider.complete("executor", prompt, **kwargs)
        return extract_code_block(out), max(1, (len(prompt) + len(out)) // 3)

    # ---------- 运行 ----------

    def run_task(self, genome: Genome, task: Task, tier: str | None = None) -> TaskResult:
        solution, tokens = self._solve_safe(genome, task, tier=tier)
        # 解法与测试拼接到同一模块运行（测试代码为 frozen assert 集合）
        script = f"{solution}\n\n# --- frozen tests ---\n{task.test}\nprint('ALL_PASS')\n"
        result = run_script(script, timeout=self._timeout)
        return TaskResult(
            task_id=task.id,
            passed=result.exit_code == 0 and "ALL_PASS" in result.stdout,
            exit_code=result.exit_code,
            stderr_excerpt=result.stderr.strip().splitlines()[-1][:200] if result.stderr.strip() else "",
            tokens=tokens,
            solution=solution if result.exit_code == 0 and "ALL_PASS" in result.stdout else "",
        )

    def _solve_safe(self, genome: Genome, task: Task, tier: str | None = None) -> tuple[str, int]:
        """单任务 LLM 调用失败（限流耗尽/网络/解析错误）不炸掉整代演化。

        降级策略：返回空解法 → 沙盒语法错误 → passed=False，
        错误信息留在 stderr_excerpt 供 InnerLoop 反思使用。
        """
        try:
            return self._solve(genome, task, tier=tier)
        except Exception as exc:  # noqa: BLE001
            return f"# llm_call_failed for {task.id}: {str(exc)[:120]}", 0

    def run_tasks(
        self, genome: Genome, tasks: list[Task], concurrency: int = 1, tier: str | None = None
    ) -> tuple[list[TaskResult], float]:
        """批量评估，返回 (逐任务结果, 通过率)。concurrency>1 时线程池并行。"""
        if concurrency <= 1:
            results = [self.run_task(genome, t, tier=tier) for t in tasks]
        else:
            # 并行评估：LLM 调用与沙盒子进程均可安全并发；
            # 结果按任务顺序返回，预算汇总由调用方（gate）统一 charge
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = {pool.submit(self.run_task, genome, t): t for t in tasks}
                by_task = {}
                for future in as_completed(futures):
                    result = future.result()
                    by_task[futures[future].id] = result
                results = [by_task[t.id] for t in tasks]
        score = sum(r.passed for r in results) / len(results) if results else 0.0
        return results, score

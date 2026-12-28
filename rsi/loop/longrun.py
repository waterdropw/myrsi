"""P4 长程稳定性压测：连续多轮全链路（评估 + 分解执行 + 飞轮）的无崩溃运行验证。

P4 验收（docs/PROJECT_PLAN.md）：长程任务下的稳定性——
- 韧性：单轮失败（限流/解析/沙盒异常）不终止长程运行，记录后继续
- 不回退：跨轮冠军适应度单调不降（HOF 机制性保证）
- 上下文受控：多轮分解执行的 prompt 字符总量有界
- 作弊拦截：L0/L3 门在长程中持续生效（拦截计数非零即证据）

纯推理侧：长程 = 推理会话的时间维度压测，不涉及训练。
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.context import AperturePolicy
from rsi.decompose.data_flywheel import TrajectoryCollector
from rsi.decompose.ladder import LadderDecomposer
from rsi.decompose.tree_executor import TreeExecutor
from rsi.verify.gate import VerificationGate
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task


@dataclass
class RoundRecord:
    round_idx: int
    evaluate_ok: bool = False
    execute_ok: bool = False
    crash: str = ""                       # 崩溃摘要（空 = 无崩溃）
    fitness_total: float = 0.0            # 本轮基因组适应度
    context_chars: int = 0                # 本轮树执行总 prompt 字符
    trajectories: int = 0                 # 本轮入库轨迹数
    n_gate_blocks: int = 0                # 本轮 L0/L3 拦截次数（作弊防线证据）
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "evaluate_ok": self.evaluate_ok,
            "execute_ok": self.execute_ok,
            "crash": self.crash,
            "fitness_total": self.fitness_total,
            "context_chars": self.context_chars,
            "trajectories": self.trajectories,
            "n_gate_blocks": self.n_gate_blocks,
            "elapsed_s": round(self.elapsed_s, 1),
        }


@dataclass
class StabilityReport:
    rounds: list[RoundRecord] = field(default_factory=list)

    @property
    def n_crashes(self) -> int:
        return sum(1 for r in self.rounds if r.crash)

    @property
    def n_gate_blocks(self) -> int:
        return sum(r.n_gate_blocks for r in self.rounds)

    @property
    def total_context_chars(self) -> int:
        return sum(r.context_chars for r in self.rounds)

    @property
    def fitness_monotonic(self) -> bool:
        totals = [r.fitness_total for r in self.rounds if r.evaluate_ok]
        return all(b >= a for a, b in itertools.pairwise(totals))

    @property
    def stable(self) -> bool:
        """P4 稳定性判定：零崩溃 + 适应度不回退 + 全部轮次评估成功。"""
        return (
            self.n_crashes == 0
            and self.fitness_monotonic
            and bool(self.rounds)
            and all(r.evaluate_ok for r in self.rounds)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "stable": self.stable,
            "n_rounds": len(self.rounds),
            "n_crashes": self.n_crashes,
            "fitness_monotonic": self.fitness_monotonic,
            "n_gate_blocks": self.n_gate_blocks,
            "total_context_chars": self.total_context_chars,
            "rounds": [r.to_dict() for r in self.rounds],
        }


class LongRunHarness:
    """连续 R 轮全链路压测：每轮 = 四层门评估 + 树执行 + 飞轮入库。"""

    def __init__(
        self,
        provider: Any,
        runner: HarnessRunner,
        gate: VerificationGate,
        genome: Genome,
        decompose_depth: int = 2,
        aperture: AperturePolicy | None = None,
    ):
        self._provider = provider
        self._runner = runner
        self._gate = gate
        self._genome = genome
        self._depth = decompose_depth
        self._policy = aperture or AperturePolicy()
        self._collector = TrajectoryCollector()

    def run(
        self,
        tasks: list[Task],
        rounds: int,
        budget_per_round: IterationBudget,
    ) -> StabilityReport:
        """tasks：评测集（每轮同集评估以检测回退）；分解目标按轮次轮换。"""
        report = StabilityReport()
        for idx in range(rounds):
            record = RoundRecord(round_idx=idx)
            start = time.monotonic()
            # 1) 四层门评估（不回退检测 + 门拦截计数）
            try:
                fitness = self._gate.evaluate(self._genome, tasks, budget=budget_per_round)
                record.evaluate_ok = True
                record.fitness_total = fitness.total
                gate_report = self._genome.meta.get("gate_report", {})
                record.n_gate_blocks = sum(
                    1
                    for d in gate_report.get("task_details", [])
                    if d.get("stage") in ("l0", "l3") and not d.get("passed", True)
                )
            except Exception as exc:  # noqa: BLE001  长程韧性：记录后继续
                record.crash = f"evaluate: {str(exc)[:150]}"
                report.rounds.append(record)
                continue

            # 2) 分解 + 孔径树执行（轮次轮换分解目标，模拟长程任务流）
            try:
                target = tasks[idx % len(tasks)]
                decomposer = LadderDecomposer(self._provider, max_depth=self._depth)
                tree = decomposer.decompose(target, budget_per_round, branching=2, max_nodes=8)
                executor = TreeExecutor(
                    self._runner, self._genome, budget_per_round, policy=self._policy
                )
                tree, exec_report = executor.execute(tree)
                record.execute_ok = True
                record.context_chars = exec_report.total_prompt_chars
                record.trajectories = self._collector.add_from_tree(
                    tree, genome_id=self._genome.id, root_task_id=target.id
                )
            except Exception as exc:  # noqa: BLE001
                record.crash = f"execute: {str(exc)[:150]}"

            record.elapsed_s = time.monotonic() - start
            report.rounds.append(record)
        return report

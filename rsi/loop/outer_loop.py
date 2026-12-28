"""OuterLoop：种群级演化（小时/天级，双时间尺度的慢变量）。

每代流程（docs/IMPLEMENTATION_DESIGN.md 3.3）：
1. 对种群中每个个体做一轮 L-系统重写（RewriteEngine）
2. 四层验证门评估（含相对父代的回归检查）
3. 选择：top-N 个体存活 + Hall of Fame 冠军保底入种群（单调不回退的机制保证）
4. 可选 InnerLoop 自修复：smoke 未满分时先修复再评估，取更优
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rsi.core.budget import IterationBudget
from rsi.core.genome import Fitness, Genome
from rsi.grammar.rewrite_engine import RewriteEngine
from rsi.grammar.rule_evolution import RuleWeightEvolver
from rsi.loop.hall_of_fame import HallOfFame
from rsi.loop.inner_loop import SelfRepairLoop
from rsi.verify.gate import VerificationGate
from rsi.verify.tasks import Task


@dataclass
class GenerationRecord:
    """一代演化的统计快照。"""

    generation: int
    best_total: float        # 含 HOF 后的代内最优
    mean_total: float        # 新评估个体的均值
    best_genome_id: str
    hof_total: float
    best_l2: float = 0.0         # 最优个体的 L2 回归分（M4 验收：不回退）
    best_cost: int = 0           # 最优个体的评估成本（M4 验收：成本效率）
    mean_cost: float = 0.0       # 本代新评估个体的平均评估成本
    rule_weights: dict[str, float] = field(default_factory=dict)  # 归一化规则权重快照（M5）
    n_code_rewrite: int = 0        # 本代 applied 的 rewrite_code 次数（M10 观测）
    mean_strategy_quality: float | None = None  # 本代策略质量分均值（M10 观测）
    n_escape: int = 0        # 被淘汰（total==0）的个体数
    n_regression_fail: int = 0
    n_inner_repair: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation": self.generation,
            "best_total": self.best_total,
            "mean_total": self.mean_total,
            "best_genome_id": self.best_genome_id,
            "hof_total": self.hof_total,
            "best_l2": self.best_l2,
            "best_cost": self.best_cost,
            "mean_cost": self.mean_cost,
            "rule_weights": self.rule_weights,
            "n_code_rewrite": self.n_code_rewrite,
            "mean_strategy_quality": self.mean_strategy_quality,
            "n_escape": self.n_escape,
            "n_regression_fail": self.n_regression_fail,
            "n_inner_repair": self.n_inner_repair,
            "notes": self.notes,
        }


class OuterLoop:
    """种群演化主循环。"""

    def __init__(
        self,
        engine: RewriteEngine,
        gate: VerificationGate,
        hof: HallOfFame,
        inner: SelfRepairLoop | None = None,
        evolve_rules: bool = True,
        evolver_learning_rate: float = 0.25,
    ):
        self._engine = engine
        self._gate = gate
        self._hof = hof
        self._inner = inner
        # M5：产生式规则权重元演化（按过门率乘性更新）
        self._evolver: RuleWeightEvolver | None = None
        if evolve_rules:
            self._evolver = RuleWeightEvolver(
                engine.rule_names,
                learning_rate=evolver_learning_rate,
                base_weights=engine.current_weights(),
            )
        self._baseline_chars: int | None = None

    @property
    def rule_evolver(self) -> RuleWeightEvolver | None:
        return self._evolver

    def run(
        self,
        seed: Genome,
        tasks: list[Task],
        generations: int,
        pop_size: int,
        budget: IterationBudget,
        smoke_count: int = 2,
        use_splice: bool = False,
        concurrency: int = 1,
    ) -> list[GenerationRecord]:
        """运行演化，返回逐代记录。HOF.best 即最终冠军。"""
        records: list[GenerationRecord] = []
        # M5：文法复杂度基线 = 种子总字符量（超出即触发奥卡姆剃刀惩罚）
        self._baseline_chars = sum(len(c) for c in seed.files.values())

        # 第 0 代：评估种子作为基线（也是后续回归检查的父代）
        seed_fitness = self._gate.evaluate(
            seed, tasks, parent=None, budget=budget, smoke_count=smoke_count,
            concurrency=concurrency, baseline_chars=self._baseline_chars,
        )
        self._hof.update(seed, seed_fitness, generation=0)
        population: list[tuple[Genome, Fitness | None]] = [(seed, seed_fitness)]
        records.append(self._record(0, [], population))

        for gen in range(1, generations + 1):
            # 1) 重写产生子代（重写统计在评估前采集，避免预算耗尽时漏计）
            offspring: list[tuple[Genome, Genome, Fitness | None]] = []
            for genome, pfit in population:
                if budget.exhausted:
                    break
                child, _ = self._engine.rewrite(genome, budget)
                offspring.append((child, genome, pfit))
            code_rewrites = self._count_code_rewrites(offspring)
            if use_splice and len(offspring) >= 2 and not budget.exhausted:
                from rsi.grammar.operators import op_splice

                a, _, _ = offspring[0]
                b, _, _ = offspring[1]
                offspring.append((op_splice(a, b), a, None))

            # 2) 评估子代（父代适应度用于回归检查）
            scored: list[tuple[Genome, Fitness | None]] = []
            for child, parent, pfit in offspring:
                if budget.exhausted:
                    break
                fitness = self._gate.evaluate(
                    child, tasks, parent=parent, parent_fitness=pfit,
                    budget=budget, smoke_count=smoke_count, concurrency=concurrency,
                    baseline_chars=self._baseline_chars,
                )
                self._update_rule_weights(child, fitness, pfit)
                # 2.5) 可选 InnerLoop 自修复：smoke 不满分时先修复再评估，取更优
                repair_used = False
                if self._inner is not None and fitness.l1_unit < 1.0 and not budget.exhausted:
                    failed = self._failed_tasks(child, tasks)
                    if failed:
                        repaired, _, ok = self._inner.repair(child, failed, budget)
                        if ok:
                            fitness2 = self._gate.evaluate(
                                repaired, tasks, parent=parent, parent_fitness=pfit,
                                budget=budget, smoke_count=smoke_count,
                                concurrency=concurrency, baseline_chars=self._baseline_chars,
                            )
                            if fitness2.total > fitness.total:
                                fitness, child = fitness2, repaired
                            repair_used = True
                self._hof.update(child, fitness, generation=gen)
                scored.append((child, fitness))
                if repair_used:
                    child.meta = {**child.meta, "inner_repaired": True}

            # 3) 选择：候选池 = 本代子代 + 上一代幸存者，取 top-N
            candidates = scored + population
            candidates.sort(key=lambda x: (x[1].total if x[1] else 0.0), reverse=True)
            survivors = candidates[:max(1, pop_size)]
            # 4) HOF 冠军保底入种群（单调不回退的机制保证）
            hof_best = self._hof.best
            if hof_best is not None and all(g.id != hof_best.id for g, _ in survivors):
                survivors.append((hof_best, self._hof.best_fitness))
            population = survivors

            records.append(self._record(gen, scored, population, code_rewrites=code_rewrites))
            if budget.exhausted:
                records[-1].notes.append("budget exhausted, evolution stopped early")
                break
        return records

    def _update_rule_weights(self, child: Genome, fitness: Fitness, pfit: Fitness | None) -> None:
        """M5 元演化：以子代相对父代的适应度变化为奖励信号，更新产生式权重。

        奖励 = clamp((child.total − parent.total) × 5, −1, 1)；
        只对 status=applied 的操作记账（skip/error 不产生能力信号）。
        """
        if self._evolver is None:
            return
        reward = 0.0
        if pfit is not None:
            reward = max(-1.0, min(1.0, (fitness.total - pfit.total) * 5))
        elif fitness.total > 0:
            reward = 0.5  # 无父代参照（splice 产物）：通过验证门即正奖励
        else:
            reward = -1.0
        for trace in child.meta.get("rewrite_traces", []):
            if trace.get("status") == "applied":
                self._evolver.update(trace.get("rule", ""), reward)
        self._engine.set_weights(self._evolver.effective_weights())

    # ---------- 内部 ----------

    def _failed_tasks(self, genome: Genome, tasks: list[Task]) -> list[Task]:
        report = genome.meta.get("gate_report", {})
        failed_ids = {d["id"] for d in report.get("task_details", []) if not d["passed"]}
        return [t for t in tasks if t.id in failed_ids]

    def _count_code_rewrites(
        self, offspring: list[tuple[Genome, Genome, Fitness | None]]
    ) -> int:
        """统计本代 offspring 中 applied 的 rewrite_code 次数（含未评估子代，M11）。"""
        return sum(
            1
            for child, _, _ in offspring
            for t in child.meta.get("rewrite_traces", [])
            if t.get("rule") == "rewrite_code" and t.get("status") == "applied"
        )

    def _record(
        self,
        generation: int,
        scored: list[tuple[Genome, Fitness | None]],
        population: list[tuple[Genome, Fitness | None]],
        code_rewrites: int = 0,
    ) -> GenerationRecord:
        totals = [f.total for _, f in scored if f is not None]
        all_totals = [f.total for _, f in population if f is not None]
        best_pair = max(
            (list(population) + list(scored)), key=lambda x: (x[1].total if x[1] else 0.0)
        )
        best_genome, best_fitness = best_pair
        best_cost = best_fitness.cost_tokens if best_fitness else 0
        return GenerationRecord(
            generation=generation,
            best_total=max(all_totals) if all_totals else self._hof.best_total,
            mean_total=sum(totals) / len(totals) if totals else self._hof.best_total,
            best_genome_id=best_genome.id,
            hof_total=self._hof.best_total,
            best_l2=best_fitness.l2_regression if best_fitness else 0.0,
            best_cost=best_cost,
            mean_cost=(
                sum(f.cost_tokens for _, f in scored if f is not None) / len(totals)
                if totals
                else 0.0
            ),
            n_escape=sum(1 for _, f in scored if f is not None and f.total == 0.0),
            rule_weights=(
                self._evolver.effective_weights() if self._evolver else {}
            ),
            n_regression_fail=sum(
                1
                for g, f in scored
                if f is not None and g.meta.get("gate_report", {}).get("l2_regression_fail")
            ),
            n_code_rewrite=code_rewrites,
            mean_strategy_quality=(
                sum(quals) / len(quals)
                if (quals := [
                    d.get("quality")
                    for g, _ in population
                    for d in g.meta.get("gate_report", {}).get("task_details", [])
                    if d.get("stage") == "l25" and d.get("quality") is not None
                ])
                else None
            ),
        )

"""重写引擎：一轮代内的并行重写循环（DOL-system 的并行重写语义）。

单代流程（docs/IMPLEMENTATION_DESIGN.md 3.1）：
1. 加权随机抽取产生式规则（IFS 混沌游戏思想）
2. 依预算触发算子，产出变异 Genome 与 RewriteTrace
3. 消耗预算账户；超限即停止（逃逸半径约束）
"""

from __future__ import annotations

import random
from typing import Any, Protocol

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.grammar.operators import (
    _OPERATORS,
    RULES,
    ProductionRule,
    RewriteTrace,
    op_splice,
)


class MutatorProvider(Protocol):
    def complete(self, role: str, prompt: str, system: str | None = None, **kw) -> str: ...

    def complete_json(self, role: str, prompt: str, system: str | None = None, **kw) -> Any: ...


class RewriteEngine:
    """单代重写引擎。"""

    def __init__(
        self,
        provider: MutatorProvider,
        rules: dict[str, ProductionRule] | None = None,
        rng: random.Random | None = None,
    ):
        self._provider = provider
        self._rules = list((rules or RULES).values())
        self._weights = {r.name: r.weight for r in self._rules}
        self._rng = rng or random.Random()

    @property
    def rule_names(self) -> list[str]:
        return [r.name for r in self._rules]

    def set_weights(self, weights: dict[str, float]) -> None:
        """由 RuleWeightEvolver 每代更新抽取权重（未知规则名忽略，下限 0.01）。"""
        for name, w in weights.items():
            if name in self._weights:
                self._weights[name] = max(0.01, w)

    def current_weights(self) -> dict[str, float]:
        return dict(self._weights)

    def _pick_rule(self) -> ProductionRule:
        weights = [self._weights[r.name] for r in self._rules]
        return self._rng.choices(self._rules, weights=weights, k=1)[0]

    def rewrite(self, genome: Genome, budget: IterationBudget) -> tuple[Genome, list[RewriteTrace]]:
        """对单个 Genome 执行一轮变异，返回 (新 Genome, 操作轨迹)。"""
        current = genome
        traces: list[RewriteTrace] = []
        rule_usage: dict[str, int] = {r.name: 0 for r in self._rules}

        while not budget.exhausted:
            rule = self._pick_rule()
            if rule_usage[rule.name] >= rule.max_rewrites:
                candidates = [r for r in self._rules if rule_usage[r.name] < r.max_rewrites]
                if not candidates:
                    break
                rule = self._rng.choice(candidates)
            rule_usage[rule.name] += 1

            operator = _OPERATORS[rule.operator]
            try:
                current, trace, tokens = operator(current, self._provider, self._rng, rule)
            except Exception as exc:  # noqa: BLE001  单算子失败不中断整代（记录后继续）
                traces.append(RewriteTrace(rule.name, "", "error", str(exc)[:120]))
                budget.charge(tokens=100)
                continue
            budget.charge(tokens=tokens, iters=1)
            traces.append(trace)
        current.meta = {**current.meta, "rewrite_traces": [t.__dict__ for t in traces]}
        return current, traces

    def evolve_population(self, population: list[Genome], budget: IterationBudget,
                          use_splice: bool = False) -> list[Genome]:
        """种群级重写：逐个变异；可选对前两名做 splice 交叉（M3 OuterLoop 预留）。"""
        offspring: list[Genome] = []
        for genome in population:
            child, _ = self.rewrite(genome, budget)
            offspring.append(child)
        if use_splice and len(offspring) >= 2:
            # 交叉算子不消耗 LLM 预算（确定性启发式）
            offspring.append(op_splice(offspring[0], offspring[1], self._rng))
        return offspring

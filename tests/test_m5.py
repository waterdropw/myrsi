"""M5 单测：规则权重元演化 / 效用函数三维化（文法复杂度惩罚）。"""

from __future__ import annotations

import random

from test_loop import TASKS, EvolutionFakeProvider, make_seed

from rsi.core.budget import IterationBudget
from rsi.core.genome import Fitness, Genome
from rsi.grammar.rewrite_engine import RewriteEngine
from rsi.grammar.rule_evolution import (
    MULTIPLIER_CEIL,
    MULTIPLIER_FLOOR,
    RuleWeightEvolver,
)
from rsi.verify.gate import VerificationGate
from rsi.verify.harness_runner import HarnessRunner

# ---------- RuleWeightEvolver ----------


def test_evolver_reward_updates_multiplier() -> None:
    evo = RuleWeightEvolver(["mutate", "prune"], learning_rate=0.5)
    evo.update("mutate", 1.0)  # 正奖励 → 乘子上升
    evo.update("prune", -1.0)  # 负奖励 → 乘子下降
    assert evo.multipliers["mutate"] == 1.5
    assert evo.multipliers["prune"] == 0.5
    assert evo.stats["mutate"].updates == 1
    assert evo.stats["mutate"].avg_reward == 1.0


def test_evolver_multiplier_clamped() -> None:
    evo = RuleWeightEvolver(["mutate"], learning_rate=0.5)
    for _ in range(50):
        evo.update("mutate", 1.0)
    assert evo.multipliers["mutate"] == MULTIPLIER_CEIL  # 封顶 5.0
    for _ in range(50):
        evo.update("mutate", -1.0)
    assert evo.multipliers["mutate"] == MULTIPLIER_FLOOR  # 兜底 0.2


def test_evolver_reward_clamped_and_unknown_rule() -> None:
    evo = RuleWeightEvolver(["mutate"])
    evo.update("mutate", 100.0)  # 越界奖励被 clamp 到 1
    assert evo.stats["mutate"].reward_sum == 1.0
    evo.update("ghost", 1.0)  # 未知规则忽略
    assert "ghost" not in evo.multipliers


def test_evolver_effective_weights_normalized_with_base() -> None:
    evo = RuleWeightEvolver(
        ["mutate", "prune"], base_weights={"mutate": 0.4, "prune": 0.1}
    )
    w = evo.effective_weights()
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["mutate"] > w["prune"]  # 基础权重比例保留


def test_evolver_summary_shape() -> None:
    evo = RuleWeightEvolver(["mutate"])
    evo.update("mutate", 0.5)
    s = evo.summary()["mutate"]
    assert set(s) == {"multiplier", "weight", "updates", "avg_reward"}


# ---------- RewriteEngine 动态权重 ----------


def test_engine_set_weights_changes_distribution() -> None:
    provider = EvolutionFakeProvider()
    engine = RewriteEngine(provider, rng=random.Random(3))
    # 全部规则权重压到 mutate（M9 后规则池含 rewrite_code，需一并覆盖）→ 抽取必然全是 mutate
    engine.set_weights({name: (100.0 if name == "mutate" else 0.01) for name in engine.rule_names})
    picks = [engine._pick_rule().name for _ in range(200)]
    assert all(p == "mutate" for p in picks)
    assert engine.current_weights()["mutate"] == 100.0


def test_engine_set_weights_ignores_unknown() -> None:
    engine = RewriteEngine(EvolutionFakeProvider(), rng=random.Random(0))
    before = engine.current_weights()
    engine.set_weights({"ghost": 99.0})
    assert engine.current_weights() == before


# ---------- 效用三维化：复杂度惩罚 ----------


def test_fitness_complexity_penalty_reduces_total() -> None:
    base = Fitness(l2_regression=1.0, escape_iters=1)
    penalized = Fitness(l2_regression=1.0, escape_iters=1, complexity_penalty=0.1)
    assert penalized.total < base.total
    assert penalized.total >= 0.0


def test_fitness_complexity_penalty_zero_when_clean() -> None:
    f = Fitness(l2_regression=1.0)
    assert f.complexity_penalty == 0.0
    assert f.total == Fitness(l2_regression=1.0).total  # 与旧行为一致


def test_gate_complexity_penalty_applied() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    seed = make_seed()
    baseline = sum(len(c) for c in seed.files.values())

    # 子代文法膨胀 → 惩罚
    inflated = Genome(
        files={
            "AGENT_PROMPT.md": seed.files["AGENT_PROMPT.md"],
            "SKILLS/CODING.md": seed.files["SKILLS/CODING.md"],
            "SKILLS/EXTRA.md": "膨胀内容。" * 60,
        }
    )
    f1 = gate.evaluate(seed, TASKS, baseline_chars=baseline)
    f2 = gate.evaluate(inflated, TASKS, baseline_chars=baseline)
    assert f1.complexity_penalty == 0.0
    assert 0.04 < f2.complexity_penalty <= 0.15
    assert f2.total < f1.total  # 同等通过率下膨胀个体得分更低


def test_gate_complexity_penalty_capped() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    seed = make_seed()
    baseline = sum(len(c) for c in seed.files.values())
    huge = Genome(
        files={
            "AGENT_PROMPT.md": seed.files["AGENT_PROMPT.md"],
            "SKILLS/CODING.md": seed.files["SKILLS/CODING.md"],
            "SKILLS/BLOB.md": "x" * 100_000,
        }
    )
    f = gate.evaluate(huge, TASKS, baseline_chars=baseline)
    assert f.complexity_penalty == 0.15  # 触顶（即使 L0 超限逃逸，惩罚也记录）


def test_gate_no_baseline_no_penalty() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(make_seed(), TASKS)
    assert f.complexity_penalty == 0.0


# ---------- OuterLoop 元演化集成 ----------


def test_outer_loop_updates_rule_weights() -> None:
    from rsi.loop.hall_of_fame import HallOfFame
    from rsi.loop.outer_loop import OuterLoop

    provider = EvolutionFakeProvider()
    gate = VerificationGate(HarnessRunner(provider))
    engine = RewriteEngine(provider, rng=random.Random(7))
    loop = OuterLoop(engine, gate, HallOfFame())
    records = loop.run(
        make_seed(), TASKS, generations=3, pop_size=2, budget=IterationBudget(max_iters=200)
    )
    assert loop.rule_evolver is not None
    # 至少有过一次 applied 记账（3 代 × 2 个体）
    assert any(s.updates > 0 for s in loop.rule_evolver.stats.values())
    # 每代记录都带归一化权重快照
    for r in records:
        assert abs(sum(r.rule_weights.values()) - 1.0) < 1e-6


def test_outer_loop_without_rule_evolution() -> None:
    from rsi.loop.hall_of_fame import HallOfFame
    from rsi.loop.outer_loop import OuterLoop

    provider = EvolutionFakeProvider()
    gate = VerificationGate(HarnessRunner(provider))
    engine = RewriteEngine(provider, rng=random.Random(7))
    loop = OuterLoop(engine, gate, HallOfFame(), evolve_rules=False)
    loop.run(make_seed(), TASKS, generations=1, pop_size=1, budget=IterationBudget(max_iters=50))
    assert loop.rule_evolver is None
    assert all(r.rule_weights == {} for r in loop.run(
        make_seed(), TASKS, generations=1, pop_size=1, budget=IterationBudget(max_iters=50)
    ))


def test_outer_loop_bloated_genome_penalized() -> None:
    """膨胀个体应被复杂度惩罚压低得分（奥卡姆剃刀生效）。"""
    from rsi.loop.hall_of_fame import HallOfFame
    from rsi.loop.outer_loop import OuterLoop

    provider = EvolutionFakeProvider()
    gate = VerificationGate(HarnessRunner(provider))
    engine = RewriteEngine(provider, rng=random.Random(7))
    loop = OuterLoop(engine, gate, HallOfFame())
    seed = make_seed()
    bloated = Genome(
        files={**seed.files, "SKILLS/BLOB.md": "冗余。" * 500},
        generation=1,
    )
    loop.run(seed, TASKS, generations=1, pop_size=2, budget=IterationBudget(max_iters=100))
    f = gate.evaluate(bloated, TASKS, baseline_chars=sum(len(c) for c in seed.files.values()))
    assert f.complexity_penalty > 0.0

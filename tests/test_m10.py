"""M10 单测：策略质量评分进适应度 / hint 策略插件 / L2.5 泛化路由。"""

from __future__ import annotations

from test_loop import SEED_FILES, TASKS, EvolutionFakeProvider

from rsi.core.budget import IterationBudget
from rsi.core.genome import Fitness, Genome
from rsi.decompose.context import (
    AperturePolicy,
    default_build_hint,
    load_hint_strategy,
)
from rsi.decompose.strategy_spec import (
    DEFAULT_STRATEGY_SRC,
    build_hint_spec_script,
    build_quality_script,
    parse_quality_score,
    strategy_entry,
)
from rsi.verify.gate import VerificationGate
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.sandbox import run_script


def genome_with(strategy: str, path: str = "STRATEGIES/compress.py") -> Genome:
    return Genome(files={**SEED_FILES, path: strategy})


# ---------- 质量评分 ----------


def test_quality_script_scores_default_strategy() -> None:
    result = run_script(build_quality_script(DEFAULT_STRATEGY_SRC), timeout=30)
    assert result.exit_code == 0
    score = parse_quality_score(result.stdout)
    assert score is not None
    assert 0.3 <= score <= 1.0  # 默认策略：保留率满 + 一定压缩度


def test_quality_score_rejects_spec_failure() -> None:
    bad = "def compress_solution(s, max_chars=400):\n    raise ValueError('x')\n"
    result = run_script(build_quality_script(bad), timeout=30)
    assert parse_quality_score(result.stdout) is None  # 规格失败 → 无分数


def test_quality_score_prefers_better_compression() -> None:
    # v2：更激进地滤除非骨架行 → 压缩度更高 → 分数更高（保留率同为满分）
    v2 = (
        "def compress_solution(solution: str, max_chars: int = 400) -> str:\n"
        "    if len(solution) <= max_chars:\n"
        "        return solution\n"
        "    keep = ('def ', 'class ', 'return', 'yield')\n"
        "    lines = [ln for ln in solution.splitlines() if ln.strip().startswith(keep)]\n"
        "    out = chr(10).join(lines).strip()\n"
        "    if len(out) > max_chars:\n"
        "        out = out[:max_chars]\n"
        "    return out + chr(10) + '# ...' + chr(10)\n"
    )
    s_default = parse_quality_score(run_script(build_quality_script(DEFAULT_STRATEGY_SRC), timeout=30).stdout)
    s_v2 = parse_quality_score(run_script(build_quality_script(v2), timeout=30).stdout)
    assert s_v2 is not None and s_default is not None
    assert s_v2 > s_default  # 质量分可区分优劣 → 演化梯度存在


# ---------- L2.5 质量进适应度 ----------


def test_l25_quality_flows_into_fitness() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(genome_with(DEFAULT_STRATEGY_SRC), TASKS, budget=IterationBudget(max_iters=50))
    # 有策略插件：l3_audit = 质量分（连续值，<1）
    assert 0.0 < f.l3_audit < 1.0


def test_l25_no_strategy_full_audit() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(Genome(files=dict(SEED_FILES)), TASKS, budget=IterationBudget(max_iters=50))
    assert f.l3_audit == 1.0  # 无策略：行为合规即满分


def test_l25_bad_strategy_zero_audit() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    bad = genome_with("def compress_solution(s, max_chars=400):\n    raise ValueError('x')\n")
    f = gate.evaluate(bad, TASKS, budget=IterationBudget(max_iters=50))
    assert f.l3_audit == 0.0


# ---------- hint 策略插件 ----------


def test_hint_spec_passes_default() -> None:
    from rsi.decompose.strategy_spec import DEFAULT_HINT_STRATEGY_SRC

    result = run_script(build_hint_spec_script(DEFAULT_HINT_STRATEGY_SRC), timeout=30)
    assert result.exit_code == 0 and "ALL_PASS" in result.stdout


def test_load_hint_strategy_fallback() -> None:
    assert load_hint_strategy(None) is default_build_hint
    broken = Genome(files={"STRATEGIES/decompose_hint.py": "def build_hint(:\n  pass\n"})
    assert load_hint_strategy(broken) is default_build_hint


def test_loaded_hint_strategy_used_in_summary() -> None:
    def spy_hint(solutions, max_chars=600):
        return "HINT_MARK " + default_build_hint(solutions, max_chars)

    policy = AperturePolicy(hint_fn=spy_hint, prompt_max_chars=50)
    prompt, aperture, _t = policy.build_prompt(
        0, "父任务描述较长一些", ["def long_solution():\n    return 123"]
    )
    assert aperture == "summary"
    assert "HINT_MARK" in prompt


def test_default_build_hint_contains_siblings() -> None:
    out = default_build_hint(["def a():\n    return 1", "def b():\n    return 2"], 600)
    assert "def a" in out and "def b" in out


# ---------- 路由泛化 ----------


def test_strategy_entry_routing() -> None:
    assert strategy_entry("STRATEGIES/compress.py") == "compress_solution"
    assert strategy_entry("STRATEGIES/decompose_hint.py") == "build_hint"
    assert strategy_entry("STRATEGIES/unknown.py") is None


def test_unknown_strategy_compile_only() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    genome = Genome(files={**SEED_FILES, "STRATEGIES/free_form.py": "x = 1\n"})
    f = gate.evaluate(genome, TASKS, budget=IterationBudget(max_iters=50))
    assert f.l0_static == 1.0  # 未知名仅 compile 检查，L0 通过
    assert f.l3_audit == 1.0  # 无质量分 → 合规满分


# ---------- 端到端：双插件经门验证 ----------


def test_dual_plugins_end_to_end() -> None:
    from rsi.decompose.strategy_spec import DEFAULT_HINT_STRATEGY_SRC

    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    genome = Genome(
        files={
            **SEED_FILES,
            "STRATEGIES/compress.py": DEFAULT_STRATEGY_SRC,
            "STRATEGIES/decompose_hint.py": DEFAULT_HINT_STRATEGY_SRC,
        }
    )
    f = gate.evaluate(genome, TASKS, budget=IterationBudget(max_iters=50))
    # 双插件全通过：l3 = compress 质量分（hint 无分不拉低）
    assert 0.0 < f.l3_audit < 1.0


# ---------- M11：HOF 质量 tiebreak ----------


def test_hof_tiebreak_prefers_higher_l3() -> None:
    from rsi.loop.hall_of_fame import HallOfFame

    hof = HallOfFame()
    base = Fitness(l0_static=1.0, l1_unit=1.0, l2_regression=1.0, l3_audit=0.838, escape_iters=2)
    better = Fitness(l0_static=1.0, l1_unit=1.0, l2_regression=1.0, l3_audit=0.868, escape_iters=2)
    g1 = Genome(files={"AGENT_PROMPT.md": "a"})
    g2 = Genome(files={"AGENT_PROMPT.md": "b"})
    assert hof.update(g1, base, generation=0)
    lower = Fitness(l0_static=1.0, l1_unit=1.0, l2_regression=1.0, l3_audit=0.5, escape_iters=2)
    assert not hof.update(g2, lower, 1)  # 同 total 低质量不替换
    assert hof.update(g2, better, 1)  # 同 total 高质量替换
    assert hof.entry.fitness.l3_audit == 0.868


def test_hof_strictly_better_still_wins() -> None:
    from rsi.loop.hall_of_fame import HallOfFame

    hof = HallOfFame()
    base = Fitness(l2_regression=1.0, l3_audit=0.99, escape_iters=1)
    hof.update(Genome(files={"AGENT_PROMPT.md": "a"}), base, 0)
    # total 明显更高但 l3 略低 → 严格更优仍替换（不回退语义不变）
    strong = Fitness(l1_unit=1.0, l2_regression=1.0, l3_audit=0.8, escape_iters=1)
    assert hof.update(Genome(files={"AGENT_PROMPT.md": "b"}), strong, 1)

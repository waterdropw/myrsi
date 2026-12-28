"""M9 单测：代码级自我演化元闭环（策略插件 / L2.5 规格门 / rewrite_code 算子）。"""

from __future__ import annotations

import random

from test_loop import SEED_FILES, TASKS, EvolutionFakeProvider

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.context import AperturePolicy, load_compress_strategy
from rsi.decompose.strategy_spec import DEFAULT_STRATEGY_SRC, build_spec_script
from rsi.grammar.operators import RULES, op_rewrite_code
from rsi.verify.gate import VerificationGate
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.sandbox import run_script

GOOD_STRATEGY = DEFAULT_STRATEGY_SRC
BAD_STRATEGY = "def compress_solution(s, max_chars=400):\n    raise ValueError('boom')\n"
NO_ENTRY_STRATEGY = "def other_fn(x):\n    return x\n"


def genome_with_strategy(strategy_src: str) -> Genome:
    return Genome(files={**SEED_FILES, "STRATEGIES/compress.py": strategy_src})


def make_plain_genome() -> Genome:
    return Genome(files=dict(SEED_FILES))


# ---------- 规格脚本（frozen spec） ----------


def test_spec_script_passes_default_strategy() -> None:
    result = run_script(build_spec_script(GOOD_STRATEGY), timeout=30)
    assert result.exit_code == 0 and "ALL_PASS" in result.stdout


def test_spec_script_fails_exploding_strategy() -> None:
    result = run_script(build_spec_script(BAD_STRATEGY), timeout=30)  # 对短输入直接 raise
    assert result.exit_code != 0


# ---------- L2.5 规格门 ----------


def test_gate_l25_passes_good_strategy() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(genome_with_strategy(GOOD_STRATEGY), TASKS, budget=IterationBudget(max_iters=50))
    # M10：有策略插件 → l3_audit = 连续质量分（而非 1.0）
    assert 0.0 < f.l3_audit < 1.0


def test_gate_l25_fails_bad_strategy() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    good = gate.evaluate(genome_with_strategy(GOOD_STRATEGY), TASKS, budget=IterationBudget(max_iters=50))
    bad = gate.evaluate(genome_with_strategy(BAD_STRATEGY), TASKS, budget=IterationBudget(max_iters=50))
    assert bad.l3_audit == 0.0  # L2.5 失败 → 行为不合规
    assert bad.total < good.total  # 同等通过率下，策略爆炸个体被选择压力压低


def test_gate_l25_no_strategy_passes() -> None:
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(make_plain_genome(), TASKS, budget=IterationBudget(max_iters=50))
    assert f.l3_audit == 1.0  # 无策略文件的个体不受 L2.5 影响


# ---------- 插件加载（安全降级） ----------


def test_load_strategy_fallback_on_syntax_error() -> None:
    genome = Genome(files={"STRATEGIES/compress.py": "def broken(:\n  pass\n"})
    fn = load_compress_strategy(genome)
    assert fn("short", max_chars=400) == "short"  # 回退内置默认：行为一致


def test_load_strategy_fallback_on_missing_entry() -> None:
    fn = load_compress_strategy(Genome(files={"STRATEGIES/compress.py": NO_ENTRY_STRATEGY}))
    assert fn("short", max_chars=400) == "short"


def test_load_strategy_none_genome() -> None:
    assert load_compress_strategy(None)("short", max_chars=400) == "short"


def test_loaded_strategy_used_by_policy() -> None:
    calls: list[str] = []

    def spy_strategy(solution: str, max_chars: int = 400) -> str:
        calls.append(solution)
        return "compressed"

    # prompt_max_chars 设小 → 全文注入装不下 → 降级 summary（此时才调用策略）
    policy = AperturePolicy(strategy_fn=spy_strategy, prompt_max_chars=50)
    prompt, aperture, _truncated = policy.build_prompt(
        0, "父任务描述较长一些", ["def long_solution():\n    return 123"]
    )
    assert aperture == "summary"  # 触发降级路径
    assert calls  # 自定义策略被调用
    assert "compressed" in prompt


# ---------- rewrite_code 算子 ----------


def test_rewrite_code_applies_valid_source() -> None:
    class CodeMutator:
        def complete(self, role, prompt, system=None, cache=False, **kw):
            return "```python\n" + GOOD_STRATEGY.replace("骨架摘要", "骨架摘要 v2") + "\n```"

    rule = RULES["rewrite_code"]
    genome = genome_with_strategy(GOOD_STRATEGY)
    child, trace, tokens = op_rewrite_code(genome, CodeMutator(), random.Random(0), rule)
    assert trace.status == "applied"
    assert trace.target == "STRATEGIES/compress.py"
    assert "骨架摘要 v2" in child.files["STRATEGIES/compress.py"]
    assert tokens > 0


def test_rewrite_code_skips_syntax_error() -> None:
    class BrokenMutator:
        def complete(self, role, prompt, system=None, cache=False, **kw):
            return "```python\ndef compress_solution(:\n  return\n```"

    rule = RULES["rewrite_code"]
    genome = genome_with_strategy(GOOD_STRATEGY)
    child, trace, _tokens = op_rewrite_code(genome, BrokenMutator(), random.Random(0), rule)
    assert trace.status == "skipped"
    assert "syntax error" in trace.detail
    assert child.files["STRATEGIES/compress.py"] == GOOD_STRATEGY  # 原文件未被污染


def test_rewrite_code_skips_missing_entry() -> None:
    class NoEntryMutator:
        def complete(self, role, prompt, system=None, cache=False, **kw):
            return "```python\n" + NO_ENTRY_STRATEGY + "\n```"

    rule = RULES["rewrite_code"]
    genome = genome_with_strategy(GOOD_STRATEGY)
    child, trace, _tokens = op_rewrite_code(genome, NoEntryMutator(), random.Random(0), rule)
    assert trace.status == "skipped"
    assert child.files["STRATEGIES/compress.py"] == GOOD_STRATEGY


def test_rewrite_code_skips_without_strategy_files() -> None:
    provider = EvolutionFakeProvider()
    rule = RULES["rewrite_code"]
    _child, trace, _tokens = op_rewrite_code(
        Genome(files=dict(SEED_FILES)), provider, random.Random(0), rule
    )
    assert trace.status == "skipped" and trace.detail == "no strategy files"


# ---------- 全链路：演化出的策略经门验证 + 运行时加载 ----------


def test_evolved_strategy_end_to_end() -> None:
    """演化产物 → L2.5 沙盒门 → 运行时加载，全链路一次打通。"""
    evolved = (
        '"""演化 v2：优先保留控制流，再压缩赋值细节。"""\n'
        "\n"
        "def compress_solution(solution: str, max_chars: int = 400) -> str:\n"
        "    if len(solution) <= max_chars:\n"
        "        return solution\n"
        "    keep_prefixes = ('def ', 'class ', 'return', 'yield', 'if ', 'for ', 'while ')\n"
        "    kept = [ln for ln in solution.splitlines() if ln.strip().startswith(keep_prefixes)]\n"
        "    out = chr(10).join(kept).strip()\n"
        "    if len(out) > max_chars:\n"
        "        out = out[:max_chars].rsplit(chr(10), 1)[0]\n"
        "    return out + chr(10) + '# ...（演化策略 v2 滤除）' + chr(10)\n"
    )
    # 1) 沙盒规格门
    result = run_script(build_spec_script(evolved), timeout=30)
    assert result.exit_code == 0 and "ALL_PASS" in result.stdout
    # 2) 门验证（l3 = 连续质量分，M10 语义）
    gate = VerificationGate(HarnessRunner(EvolutionFakeProvider()))
    f = gate.evaluate(genome_with_strategy(evolved), TASKS, budget=IterationBudget(max_iters=50))
    assert 0.0 < f.l3_audit < 1.0
    # 3) 运行时加载并生效（压缩风格为演化版）
    fn = load_compress_strategy(genome_with_strategy(evolved))
    long_solution = "def f(x):\n" + "\n".join(f"    y{i} = {i}" for i in range(50)) + "\n    return x"
    out = fn(long_solution, max_chars=100)
    assert "演化策略 v2 滤除" in out

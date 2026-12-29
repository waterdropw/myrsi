"""M20 单测：组织结构进入演化循环（branching.py 作为可演化 genome 文件）。"""

from __future__ import annotations

from rsi.core.genome import Genome
from rsi.decompose.ladder import _SIMPLIFY_STRATEGIES, LadderDecomposer
from rsi.decompose.strategy_spec import (
    build_branching_spec_script,
    build_strategy_check_script,
    strategy_entry,
)
from rsi.verify.sandbox import run_script


def _seed_branching_src() -> str:
    return open("axioms/STRATEGIES/branching.py", encoding="utf-8").read()


def test_seed_branching_passes_frozen_spec() -> None:
    """种子组织策略必须通过 frozen 规格（预算守恒/非负/异常安全）。"""
    check = run_script(build_branching_spec_script(_seed_branching_src()), timeout=30)
    assert check.exit_code == 0 and "ALL_PASS" in check.stdout


def test_evolved_violating_spec_rejected() -> None:
    """演化产物破坏规格（预算不守恒）→ check 脚本 FAIL（L2.5 拒绝入库）。"""
    bad_src = (
        "def allocate_branches(base, credit_prior):\n"
        "    return {0: base + 1, 1: 0, 2: 0, 3: 0}\n"  # 预算不守恒
    )
    check = run_script(build_strategy_check_script("STRATEGIES/branching.py", bad_src), timeout=30)
    assert check.exit_code != 0  # 规格门拒绝


def test_strategy_entry_routes_branching() -> None:
    assert strategy_entry("STRATEGIES/branching.py") == "allocate_branches"


def test_ladder_consumes_evolved_branching() -> None:
    """genome 自定义组织策略生效（如全部预算给功劳最高的策略 S1）。"""
    custom = (
        "def allocate_branches(base, credit_prior):\n"
        "    best = max(range(4), key=lambda i: (credit_prior or {}).get(f'R_L1S{i}', 0.0))\n"
        "    return {i: (base if i == best else 0) for i in range(4)}\n"
    )
    genome = Genome(files={"STRATEGIES/branching.py": custom})
    decomp = LadderDecomposer(None, genome=genome, max_depth=1)
    order, quota = decomp._strategy_plan(4, {"R_L1S2": 1.0})
    assert order[0] == 2  # 演化策略生效：预算全给功劳最高的 S2
    assert quota[2] == 4 and sum(quota.values()) == 4


def test_violating_output_falls_back_to_builtin() -> None:
    """演化产物违规（预算不守恒）→ 回退内置实现（保底），不炸。"""
    bad = "def allocate_branches(base, credit_prior):\n    return {0: base + 9}\n"
    genome = Genome(files={"STRATEGIES/branching.py": bad})
    decomp = LadderDecomposer(None, genome=genome, max_depth=1)
    _order, quota = decomp._strategy_plan(2, None)
    assert sum(quota.values()) == 2  # 回退内置（均匀）


def test_no_genome_uses_builtin() -> None:
    decomp = LadderDecomposer(None, genome=None, max_depth=1)
    _order, quota = decomp._strategy_plan(2, None)
    assert sum(quota.values()) == 2 and len(_SIMPLIFY_STRATEGIES) == 4

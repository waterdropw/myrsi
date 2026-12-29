"""M19.1 单测：credit 驱动的策略顺序与分支配额（动态分支拓扑）。"""

from __future__ import annotations

from rsi.decompose.ladder import _SIMPLIFY_STRATEGIES, LadderDecomposer


def _decomposer() -> LadderDecomposer:
    return LadderDecomposer(None, max_depth=1)  # 仅测 _strategy_plan，不触 LLM


def test_no_credit_prior_falls_back_to_legacy_rotation() -> None:
    """旧版行为等价：兄弟总数 = branching，策略按索引轮换。"""
    order, quota = _decomposer()._strategy_plan(2, None)
    assert order == [0, 1, 2, 3]
    assert quota[0] == 1 and quota[1] == 1 and quota[2] == 0 and quota[3] == 0
    assert sum(quota.values()) == 2


def test_high_credit_strategy_gets_priority_and_quota() -> None:
    prior = {"ROOT_L1S1": 1.0, "ROOT_L2S1": 1.0, "ROOT_L2S0": -0.5}
    order, quota = _decomposer()._strategy_plan(4, prior)
    assert order[0] == 1  # 高功劳策略优先
    assert quota[1] == max(quota.values())  # 高功劳配额最大
    assert sum(quota.values()) == 4  # 总预算守恒（最大余额法）
    assert quota[0] < quota[1]  # 低功劳策略被削减


def test_zero_credit_variance_uniform() -> None:
    # 全部功劳相同 → 回退均匀（无差异无信号）
    prior = {f"ROOT_L1S{i}": 0.5 for i in range(4)}
    order, quota = _decomposer()._strategy_plan(2, prior)
    assert order == [0, 1, 2, 3]
    assert quota[0] == 1 and quota[1] == 1
    assert sum(quota.values()) == 2


def test_non_strategy_task_ids_ignored() -> None:
    # 无 S<idx> 后缀的功劳（如来自 execute --shapley 的其它节点）不参与策略聚合
    prior = {"some_other_node": 1.0, "another_branch": -1.0}
    order, quota = _decomposer()._strategy_plan(2, prior)
    assert order == [0, 1, 2, 3]
    assert sum(quota.values()) == 2


def test_credit_clamped_to_valid_range() -> None:
    prior = {"ROOT_L1S0": 99.0, "ROOT_L1S1": -99.0}  # 超界功劳被截断
    order, quota = _decomposer()._strategy_plan(4, prior)
    assert order[0] == 0 and quota[0] == max(quota.values())  # S0 最高配额
    assert sum(quota.values()) == 4  # 总预算守恒
    assert len(_SIMPLIFY_STRATEGIES) == 4  # 策略池完整

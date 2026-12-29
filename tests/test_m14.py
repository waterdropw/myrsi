"""M14 单测：Shapley credit 接入 M5 奖励 + hold-out 验证集分离。"""

from __future__ import annotations

from rsi.cli import _split_holdout
from rsi.grammar.rule_evolution import RuleWeightEvolver

# ---------- Shapley → 规则奖励 ----------


def test_update_from_credits_mean_reward() -> None:
    ev = RuleWeightEvolver(["expand", "mutate"], learning_rate=0.5)
    before = ev.multipliers["expand"]
    mean = ev.update_from_credits({"A": 1.0, "B": 0.0, "C": -1.0})  # 均值 0
    assert mean == 0.0
    assert ev.multipliers["expand"] == before  # 均值 0 → 不变


def test_update_from_credits_positive_bias() -> None:
    ev = RuleWeightEvolver(["expand"], learning_rate=0.5)
    mean = ev.update_from_credits({"A": 1.0, "B": 1.0})  # 均值 +1
    assert mean == 1.0
    assert ev.multipliers["expand"] > 1.0  # 正功劳 → 权重上升


def test_update_from_credits_negative_bias() -> None:
    ev = RuleWeightEvolver(["expand"], learning_rate=0.5)
    ev.update_from_credits({"A": -1.0})  # 负功劳 → 降权
    assert ev.multipliers["expand"] < 1.0


def test_update_from_credits_empty_noop() -> None:
    ev = RuleWeightEvolver(["expand"])
    assert ev.update_from_credits({}) == 0.0
    assert ev.multipliers["expand"] == 1.0


def test_update_from_credits_unknown_rule_noop() -> None:
    ev = RuleWeightEvolver(["mutate"])
    assert ev.update_from_credits({"A": 1.0}, rule="expand") == 1.0
    assert "expand" not in ev.multipliers  # 规则不在池中 → 忽略，不新增键
    assert ev.multipliers["mutate"] == 1.0  # 其它规则不受影响


# ---------- hold-out 验证集分离 ----------


def test_split_holdout_basic() -> None:
    tasks = list(range(10))
    train, hold = _split_holdout(tasks, 2)
    assert len(train) == 8 and len(hold) == 2
    assert set(train) & set(hold) == set()  # 不相交
    assert hold == [8, 9]  # 尾部作为 hold-out


def test_split_holdout_disabled() -> None:
    tasks = list(range(10))
    train, hold = _split_holdout(tasks, 0)
    assert len(train) == 10 and hold == []


def test_split_holdout_too_small() -> None:
    tasks = [1, 2]  # 总量不足 holdout+1 → 不切分（避免空训练集）
    train, hold = _split_holdout(tasks, 2)
    assert train == tasks and hold == []

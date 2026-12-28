"""变异算子 / 重写引擎 / 交叉算子的离线单测（FakeProvider 注入）。"""

from __future__ import annotations

import json
import random

import pytest

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.grammar.operators import (
    RULES,
    ProductionRule,
    op_expand,
    op_mutate,
    op_parameterize,
    op_prune,
    op_splice,
)
from rsi.grammar.rewrite_engine import RewriteEngine

SEED_FILES = {
    "AGENT_PROMPT.md": "# Agent\n\n你是 Python 工程师。\n\n## 输出要求\n\n只输出代码。\n",
    "SKILLS/CODING.md": "# 编码技巧\n\n## 审题\n\n列三要素，用样例演算。\n",
}


class FakeProvider:
    """根据提示关键词返回固定响应的最小 Provider。"""

    def __init__(self, responder):
        self._responder = responder
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, role, prompt, system=None, **kw):
        self.calls.append(("complete", role, prompt[:50]))
        return self._responder(prompt)

    def complete_json(self, role, prompt, system=None, **kw):
        self.calls.append(("json", role, prompt[:50]))
        return json.loads(self._responder(prompt))


def make_genome() -> Genome:
    return Genome(files=dict(SEED_FILES), generation=0)


# ---------- 单算子 ----------


def test_op_mutate_rewrites_symbol() -> None:
    provider = FakeProvider(lambda p: "## 审题\n\n逐字读题并写出函数签名后再实现。")
    child, trace, tokens = op_mutate(make_genome(), provider, random.Random(0), RULES["mutate"])
    assert trace.status == "applied"
    assert tokens > 0
    assert child.generation == 1
    assert child.files != SEED_FILES
    assert "逐字读题" in child.files["SKILLS/CODING.md"]


def test_op_mutate_no_change_skips() -> None:
    provider = FakeProvider(lambda p: "")
    _, trace, _ = op_mutate(make_genome(), provider, random.Random(0), RULES["mutate"])
    assert trace.status == "skipped"


def test_op_expand_appends_section() -> None:
    provider = FakeProvider(lambda p: "## 测试自检\n\n写完后用样例逐条断言。")
    child, trace, _ = op_expand(make_genome(), provider, random.Random(0), RULES["expand"])
    assert trace.status == "applied"
    assert "## 测试自检" in child.files["SKILLS/CODING.md"]
    assert "## 审题" in child.files["SKILLS/CODING.md"]  # 原内容保留


def test_op_expand_rejects_non_section() -> None:
    provider = FakeProvider(lambda p: "这不是二级节内容")
    _, trace, _ = op_expand(make_genome(), provider, random.Random(0), RULES["expand"])
    assert trace.status == "skipped"


def test_op_prune_enforces_shrink() -> None:
    long_doc = "# 长\n\n" + "冗余内容。" * 100
    genome = Genome(files={"SKILLS/BIG.md": long_doc})
    shorter = "# 长\n\n压缩后内容。"
    provider = FakeProvider(lambda p: shorter)
    child, trace, _ = op_prune(genome, provider, random.Random(0), RULES["prune"])
    assert trace.status == "applied"
    assert len(child.files["SKILLS/BIG.md"]) < len(long_doc)

    # 剪枝结果反而更长 → skip
    provider2 = FakeProvider(lambda p: long_doc + "更长")
    _, trace2, _ = op_prune(genome, provider2, random.Random(0), RULES["prune"])
    assert trace2.status == "skipped"


def test_op_parameterize_bounded_change() -> None:
    genome = Genome(files={"SKILLS/CODING.md": "# 技巧\n\n超时上限 60 秒，重试比例 0.5。\n"})
    provider = FakeProvider(lambda p: '{"changes": {"60": "70", "0.5": "0.4"}}')
    child, trace, _ = op_parameterize(genome, provider, random.Random(0), RULES["parameterize"])
    assert trace.status == "applied"
    assert "70 秒" in child.files["SKILLS/CODING.md"]
    assert "0.4" in child.files["SKILLS/CODING.md"]

    # 越界变更（+100%）应被拒绝
    provider2 = FakeProvider(lambda p: '{"changes": {"60": "200"}}')
    _, trace2, _ = op_parameterize(genome, provider2, random.Random(0), RULES["parameterize"])
    assert trace2.status == "skipped"


# ---------- splice ----------


def test_op_splice_union_of_sections() -> None:
    a = make_genome()
    b = Genome(
        files={
            "AGENT_PROMPT.md": "# Agent\n\n你是 Python 专家。\n\n## 风格\n\n简洁优先。\n",
            "SKILLS/NEW.md": "# 新技能\n\n独有内容。\n",
        },
        generation=2,
    )
    child = op_splice(a, b)
    assert child.parent_ids == [a.id, b.id]
    assert child.generation == 3
    # a 独有节保留，b 独有节并入
    assert "## 输出要求" in child.files["AGENT_PROMPT.md"]  # 来自 a
    assert "## 风格" in child.files["AGENT_PROMPT.md"]  # 来自 b
    assert "SKILLS/NEW.md" in child.files  # b 独有路径
    assert "## 审题" in child.files["SKILLS/CODING.md"]  # a 独有路径


# ---------- 引擎 ----------


def test_engine_respects_budget_and_records_traces() -> None:
    provider = FakeProvider(lambda p: "## 审题 v2\n\n改进后的内容。")
    engine = RewriteEngine(provider, rng=random.Random(42))
    budget = IterationBudget(max_iters=2)
    child, traces = engine.rewrite(make_genome(), budget)
    assert len(traces) == 2
    assert budget.spent_iters == 2
    assert budget.exhausted
    assert "rewrite_traces" in child.meta


def test_engine_survives_operator_exception() -> None:
    # 需要足够长的内容，避免 prune 因“太短”短路而不触发 provider 调用
    long_files = {
        # 内容含数字，保证 parameterize 也会触发 provider 调用
        "AGENT_PROMPT.md": "# Agent\n\n你是 Python 工程师，只输出代码。\n\n## 要求\n\n超时 100 毫秒，" + "细节。" * 80,
        "SKILLS/CODING.md": "# 技巧\n\n" + "要点。" * 80,
    }

    class BoomProvider(FakeProvider):
        def complete(self, role, prompt, system=None, **kw):
            raise RuntimeError("boom")

        def complete_json(self, role, prompt, system=None, **kw):
            raise RuntimeError("boom")

    engine = RewriteEngine(BoomProvider(lambda p: ""), rng=random.Random(0))
    budget = IterationBudget(max_iters=2)
    _, traces = engine.rewrite(Genome(files=long_files), budget)
    # M9 后规则池含 rewrite_code：无 STRATEGIES 文件时安全 skip（不调 provider），
    # 其余算子异常被捕获记 error——两种状态都证明"不炸整代"
    assert traces
    assert all(t.status in {"error", "skipped"} for t in traces)
    assert any(t.status == "error" for t in traces)  # 异常确实被捕获记录


def test_rule_weights_pick_mutate_mostly() -> None:
    rng = random.Random(1)
    rules = list(RULES.values())
    picks = [rng.choices(rules, weights=[r.weight for r in rules], k=1)[0] for _ in range(200)]
    names = [p.name for p in picks]
    assert names.count("mutate") > names.count("parameterize")  # 权重高的被抽中更多


def test_custom_rule_only_prune() -> None:
    provider = FakeProvider(lambda p: "压缩后")
    rule = ProductionRule(name="prune", operator="prune", prompt_template="{content}", weight=1.0)
    engine = RewriteEngine(provider, rules={"prune": rule}, rng=random.Random(0))
    _, traces = engine.rewrite(make_genome(), IterationBudget(max_iters=1))
    assert traces[0].rule == "prune"


@pytest.mark.parametrize("op_name", ["mutate", "expand", "prune", "parameterize"])
def test_all_operators_registered(op_name: str) -> None:
    from rsi.grammar.operators import _OPERATORS

    assert op_name in _OPERATORS

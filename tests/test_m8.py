"""M8/P4 单测：分解器多分支生成 + 长程稳定性压测（LongRunHarness）。"""

from __future__ import annotations

from test_loop import TASKS, EvolutionFakeProvider, make_seed

from rsi.core.budget import IterationBudget
from rsi.decompose.ladder import LadderDecomposer
from rsi.loop.longrun import LongRunHarness, StabilityReport
from rsi.verify.gate import VerificationGate
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task

ROOT_TASK = Task(
    id="HumanEval/0",
    prompt="```python\ndef solve(nums):\n    ...\n```",
    test="def check(candidate):\n    assert candidate([1, 2]) == 3\ncheck(solve)\nprint('ALL_PASS')",
)


class MultiBranchProvider:
    """分解：按调用序返回变体；executor 全部可解。"""

    def __init__(self, fail_call: int = -1):
        self.calls = 0
        self.fail_call = fail_call  # 指定分解调用序号返回非法输出（测试分支终止）

    def complete_json(self, role, prompt, system=None, cache=False, **kw):
        self.calls += 1
        if self.calls == self.fail_call:
            return {"prompt": "", "test": "", "entry_point": ""}
        return {
            "task_id": f"V{self.calls}",
            "prompt": f"```python\ndef solve(nums):\n    ...（变体 {self.calls}）\n```",
            "test": "def check(candidate):\n    assert candidate([1, 2]) == 3\ncheck(solve)\nprint('ALL_PASS')",
            "entry_point": "solve",
        }

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "executor":
            return "```python\ndef solve(nums):\n    return sum(nums)\n```"
        return "## 审题\n\n无操作。"


# ---------- 多分支分解 ----------


def test_branching_generates_sibling_variants() -> None:
    provider = MultiBranchProvider()
    decomp = LadderDecomposer(provider, max_depth=2)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=200), branching=2)
    # 根 + L1×2 兄弟 + L2×2（沿每个兄弟展开）= 7 节点
    assert len(tree.nodes) == 7
    l1 = [n for n in tree.nodes.values() if n.level == 1]
    assert len(l1) == 2  # 兄弟
    assert all(n.parent_id == "HumanEval/0" for n in l1)
    l2 = [n for n in tree.nodes.values() if n.level == 2]
    assert len(l2) == 4
    assert {n.parent_id for n in l2} == {n.task_id for n in l1}


def test_max_nodes_caps_tree_growth() -> None:
    provider = MultiBranchProvider()
    decomp = LadderDecomposer(provider, max_depth=3)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=500), branching=3, max_nodes=6)
    assert len(tree.nodes) == 6  # 硬上限生效


def test_branch_terminates_on_invalid_variant() -> None:
    provider = MultiBranchProvider(fail_call=2)  # 第 2 次分解输出非法
    decomp = LadderDecomposer(provider, max_depth=2)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=200), branching=2)
    # 非法分支终止，其余分支继续：根 + L1×1 + L2×2 = 4 节点
    assert len(tree.nodes) == 4
    l1 = [n for n in tree.nodes.values() if n.level == 1]
    assert len(l1) == 1
    l2 = [n for n in tree.nodes.values() if n.level == 2]
    assert len(l2) == 2 and all(n.parent_id == l1[0].task_id for n in l2)


def test_single_branch_backwards_compatible() -> None:
    """branching=1（默认）应与旧单链行为等价。"""
    provider = MultiBranchProvider()
    decomp = LadderDecomposer(provider, max_depth=2)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=200))
    assert len(tree.nodes) == 3  # 根 + L1 + L2 直线链


# ---------- P4 长程稳定性 ----------


def test_longrun_stable_across_rounds() -> None:
    provider = EvolutionFakeProvider()
    runner = HarnessRunner(provider)
    gate = VerificationGate(runner)
    harness = LongRunHarness(provider, runner, gate, make_seed(), decompose_depth=1)
    report = harness.run(TASKS, rounds=3, budget_per_round=IterationBudget(max_iters=200))

    assert len(report.rounds) == 3
    assert report.n_crashes == 0
    assert report.stable
    assert report.fitness_monotonic
    assert report.total_context_chars > 0  # 每轮树执行有上下文消耗


def test_longrun_survives_round_crash() -> None:
    """长程韧性：中间某轮崩溃（评估异常）不终止整体运行。"""

    class FragileGate(VerificationGate):
        """第 2 轮评估时抛异常（模拟瞬时故障）。"""

        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.calls = 0

        def evaluate(self, genome, tasks, **kw):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("simulated transient failure")
            return super().evaluate(genome, tasks, **kw)

    provider = EvolutionFakeProvider()
    runner = HarnessRunner(provider)
    fragile = FragileGate(runner)
    harness = LongRunHarness(provider, runner, fragile, make_seed(), decompose_depth=1)
    report = harness.run(TASKS, rounds=3, budget_per_round=IterationBudget(max_iters=200))

    assert len(report.rounds) == 3  # 崩溃轮被记录，运行继续
    assert report.rounds[1].crash.startswith("evaluate:")
    assert report.n_crashes == 1
    assert report.rounds[0].evaluate_ok and report.rounds[2].evaluate_ok  # 前后轮正常
    assert not report.stable  # 有崩溃 → 判不稳定（诚实报告）


def test_stability_report_judgements() -> None:
    empty = StabilityReport()
    assert not empty.stable  # 无轮次不算稳定
    assert empty.n_crashes == 0 and empty.fitness_monotonic

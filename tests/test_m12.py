"""M12 单测：多模型队列调度 + Shapley 分支功劳 + 组级标签 + 协调成本。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from test_loop import SEED_FILES
from test_m7 import make_tree

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.data_flywheel import TrajectoryCollector
from rsi.decompose.ladder import LadderTree, SubProblem
from rsi.decompose.tree_executor import TreeExecutor
from rsi.llm.scheduler import ModelScheduler
from rsi.loop.shapley_credit import branch_credit
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task

# ---------- 多模型队列调度 ----------


def test_scheduler_order_round_robin() -> None:
    sched = ModelScheduler(["m1", "m2", "m3"], {"m1": 10, "m2": 10, "m3": 10})
    order1 = sched.order("m1")
    assert order1[0] == "m1"  # 主模型可用则最优先
    sched.record("m1")
    order2 = sched.order("m1")
    assert order2[0] == "m1" and order2[1] != "m1"  # 轮转：其余按最久未用优先


def test_scheduler_rpm_window_throttles() -> None:
    sched = ModelScheduler(["m1", "m2"], {"m1": 2, "m2": 10})
    sched.record("m1")
    sched.record("m1")
    order = sched.order("m1")  # m1 窗口满（RPM=2）→ 被垫底等待窗口，m2 提前
    assert order.index("m2") < order.index("m1")


def test_scheduler_throttled_forces_failover() -> None:
    sched = ModelScheduler(["m1", "m2"], {"m1": 10, "m2": 10})
    sched.throttled("m1")  # 网关 429 → m1 立即被挤出窗口
    assert sched.order("m1")[0] == "m2"


# ---------- 协调成本计价 ----------


class _MultiExecProvider:
    """父层只有聚合提示才可解（与 M7 fake 同构）。"""

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "executor":
            if "ROOT" in prompt and "参考子任务" not in prompt:
                return "```python\nraise NotImplementedError\n```"
            return "```python\ndef solve(nums):\n    return sum(nums)\n```"
        return "## 审题\n\n无操作。"


class _SelectiveParentProvider:
    """SUB_A 携带关键信息（partA）：剔除它父层必败，剔除 SUB_B 父层仍过。"""

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "executor":
            if "ROOT" in prompt and "参考子任务" not in prompt:
                return "```python\nraise NotImplementedError\n```"
            if "子任务 A" in prompt:
                return "```python\ndef solve(nums):\n    # partA\n    return sum(nums)\n```"
            if "子任务 B" in prompt:
                return "```python\ndef solve(nums):\n    # partB\n    return sum(nums)\n```"
            if "partA" in prompt:  # 父层：partA 在场才可解（B 是冗余分支）
                return "```python\ndef solve(nums):\n    return sum(nums)\n```"
            return "```python\ndef solve(nums):\n    return -1\n```"
        return "## 审题\n\n无操作。"


def _built_verified_tree() -> tuple[LadderTree, TreeExecutor]:
    runner = HarnessRunner(_MultiExecProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=100))
    tree = make_tree()
    tree, report = executor.execute(tree)
    assert report.root_verified
    return tree, executor


def test_coordination_chars_separated() -> None:
    runner = HarnessRunner(_MultiExecProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=50))
    _tree, report = executor.execute(make_tree())
    assert report.coordination_chars > 0  # 协调成本（hint 注入）与任务 prompt 分列
    assert report.coordination_chars <= report.total_prompt_chars


# ---------- Shapley 分支功劳 ----------


def _shapley_tree() -> LadderTree:
    """ROOT 测试带行为校验（check(candidate([1,2])==3)），错误解法会真实失败。"""
    tree = LadderTree(root_id="ROOT")
    tree.add(
        SubProblem(
            level=0,
            task=Task(
                id="ROOT",
                prompt="实现 ROOT 任务",
                test="def check(candidate):\n    assert candidate([1, 2]) == 3\ncheck(solve)\nprint('ALL_PASS')",
            ),
        )
    )
    tree.add(SubProblem(level=1, task=Task(id="SUB_A", prompt="子任务 A", test="print('ALL_PASS')"), parent_id="ROOT"))
    tree.add(SubProblem(level=1, task=Task(id="SUB_B", prompt="子任务 B", test="print('ALL_PASS')"), parent_id="ROOT"))
    return tree


def test_branch_credit_distinguishes_contributions() -> None:
    runner = HarnessRunner(_SelectiveParentProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=100))
    tree = _shapley_tree()
    tree, report = executor.execute(tree)
    assert report.root_verified

    credit = branch_credit(tree, executor, IterationBudget(max_iters=100), "ROOT")
    assert credit.n_evaluations >= 3  # baseline + 每分支一次剔除
    # partA 关键分支：剔除后父层必败 → 正贡献；partB 冗余：剔除后父层仍过 → 0
    # （确定性键名断言：测试树由本文件构造，键名固定）
    assert credit.credits["SUB_A"] > 0.0
    assert credit.credits["SUB_B"] == 0.0
    assert credit.credits["SUB_A"] != credit.credits["SUB_B"]  # 贡献可区分


def test_branch_credit_single_child_noop() -> None:
    tree = LadderTree(root_id="R")
    tree.add(SubProblem(level=0, task=Task(id="R", prompt="p", test="t")))
    tree.add(SubProblem(level=1, task=Task(id="A", prompt="pa", test="ta"), parent_id="R"))
    runner = HarnessRunner(_MultiExecProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=10))
    report = branch_credit(tree, executor, IterationBudget(max_iters=10), "R")
    assert report.credits == {} and report.n_evaluations == 0  # 单子节点无法定义功劳


def test_branch_credit_unverified_parent_noop() -> None:
    tree = LadderTree(root_id="R")
    tree.add(SubProblem(level=0, task=Task(id="R", prompt="p", test="t")))
    runner = HarnessRunner(_MultiExecProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=10))
    report = branch_credit(tree, executor, IterationBudget(max_iters=10), "R")
    assert report.credits == {}


# ---------- 组级结果标签 ----------


def test_flywheel_group_labels() -> None:
    tree, _executor = _built_verified_tree()
    collector = TrajectoryCollector()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "traj.jsonl"
        written = collector.add_from_tree(tree, genome_id="g1", root_task_id="ROOT", path=path)
        assert written > 0
        samples = collector.load(path)
        assert all(s["root_verified"] is True for s in samples)  # 组级标签存在
        assert all(s["tree_quality"] == 1.0 for s in samples)  # 全树验证通过

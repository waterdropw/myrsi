"""M7 单测：Context Aperture / 预算裁剪 / 树执行器（多尺度推理）。"""

from __future__ import annotations

from test_loop import SEED_FILES

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.context import (
    AperturePolicy,
    compress_solution,
    fit_budget,
    sanitize_child_solution,
)
from rsi.decompose.ladder import LadderTree, SubProblem
from rsi.decompose.tree_executor import TreeExecutor
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task

GOOD_SOLUTION = (
    "def solve(nums):\n"
    "    total = 0\n"
    "    for x in nums:\n"
    "        total += x\n"
    "    return total"
)

# ---------- Aperture：解法压缩 ----------


def test_compress_short_solution_unchanged() -> None:
    assert compress_solution(GOOD_SOLUTION, max_chars=400) == GOOD_SOLUTION


def test_compress_long_solution_keeps_skeleton() -> None:
    body = "\n".join(f"    x_{i} = {i} * detail_detail_detail" for i in range(60))
    long_solution = f"def solve(nums):\n{body}\n    return 0"
    compressed = compress_solution(long_solution, max_chars=200)
    assert len(compressed) <= 200 + len("\n# ...（孔径滤除：细节已压缩）\n")
    assert "def solve" in compressed  # 签名保留
    assert "return" in compressed  # 返回行保留
    assert "孔径滤除" in compressed  # 省略标记
    assert "x_30" not in compressed  # 细节被滤除


# ---------- Aperture：预算裁剪 ----------


def test_fit_budget_no_truncation_when_fits() -> None:
    prompt, truncated = fit_budget("任务" * 10, "提示" * 5, 1000)
    assert not truncated
    assert "任务" in prompt and "提示" in prompt


def test_fit_budget_truncates_hint_first() -> None:
    task_prompt = "任务描述" * 20  # 80 字
    hint = "子层提示" * 100  # 400 字
    prompt, truncated = fit_budget(task_prompt, hint, 300)
    assert truncated
    assert prompt.startswith("任务描述")  # 任务优先保全
    assert "提示已按预算截断" in prompt
    assert len(prompt) <= 320  # 允许标记行的少量溢出


def test_fit_budget_extreme_truncates_task() -> None:
    task_prompt = "很长的任务" * 500  # 2500 字
    hint = "提示" * 400  # 800 字
    prompt, truncated = fit_budget(task_prompt, hint, 1000)
    assert truncated
    assert len(prompt) <= 1050
    assert "提示" in prompt


# ---------- Aperture：孔径策略 ----------


def test_policy_no_children_aperture_none() -> None:
    policy = AperturePolicy()
    prompt, aperture, truncated = policy.build_prompt(0, "任务", [])
    assert aperture == "none"
    assert not truncated
    assert prompt == "任务"


def test_policy_full_when_fits() -> None:
    policy = AperturePolicy(prompt_max_chars=8000)
    prompt, aperture, _truncated = policy.build_prompt(0, "任务", [GOOD_SOLUTION])
    assert aperture == "full"
    assert GOOD_SOLUTION in prompt


def test_policy_downgrades_to_summary_when_overflow() -> None:
    body = "\n".join(f"    x_{i} = {i} * 3" for i in range(100))
    big_solution = f"def solve(nums):\n{body}\n    return 0"
    policy = AperturePolicy(summary_max_chars=120, prompt_max_chars=500)
    prompt, aperture, _truncated = policy.build_prompt(0, "父任务：" + "描述" * 50, [big_solution])
    assert aperture == "summary"
    assert "def solve" in prompt  # 签名经压缩策略保留
    assert "x_50" not in prompt  # 细节被滤除
    assert len(prompt) <= 500 + 50  # 长度受控


# ---------- 子层解法卫生检查 ----------


def test_sanitize_rejects_broken_solution() -> None:
    assert sanitize_child_solution("def broken(:\n  return") is None
    assert sanitize_child_solution("") is None
    assert sanitize_child_solution(GOOD_SOLUTION) == GOOD_SOLUTION


# ---------- 树执行器 ----------


class TreeExecFakeProvider:
    """executor：父层任务只有聚合提示后才可解（模拟多分支聚合价值）。"""

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "executor":
            if "ROOT" in prompt and "参考子任务" not in prompt:
                return "```python\nraise NotImplementedError\n```"
            return "```python\ndef solve(nums):\n    return sum(nums)\n```"
        return "## 审题\n\n无操作。"


def make_tree() -> LadderTree:
    """手工构造多分支树：根 + 两个兄弟子节点（聚合语义测试）。"""
    tree = LadderTree(root_id="ROOT")
    root = SubProblem(level=0, task=Task(id="ROOT", prompt="实现 ROOT 任务", test="print('ALL_PASS')"))
    left = SubProblem(
        level=1, task=Task(id="SUB_A", prompt="子任务 A", test="print('ALL_PASS')"), parent_id="ROOT"
    )
    right = SubProblem(
        level=1, task=Task(id="SUB_B", prompt="子任务 B", test="print('ALL_PASS')"), parent_id="ROOT"
    )
    for n in (root, left, right):
        tree.add(n)
    return tree


def test_tree_executor_aggregates_siblings_and_verifies_root() -> None:
    runner = HarnessRunner(TreeExecFakeProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=50))
    tree = make_tree()
    tree, report = executor.execute(tree)

    assert report.root_verified
    assert len(report.verified_ids) == 3
    # 兄弟节点先执行（none 孔径），根节点拿到聚合提示（full 孔径）
    by_level = {u.level: u for u in report.usage}
    assert by_level[1].aperture == "none"
    assert by_level[0].aperture == "full"
    assert root_hint_chars(by_level) > 0


def root_hint_chars(by_level: dict) -> int:
    return by_level[0].hint_chars


def test_tree_executor_downgrade_on_brothers_overflow() -> None:
    class BigSolutionsProvider(TreeExecFakeProvider):
        def complete(self, role, prompt, system=None, cache=True, **kw):
            if role == "executor" and "子任务" in prompt:
                body = "\n".join(f"    x_{i} = {i}" for i in range(80))
                return f"```python\ndef solve(nums):\n{body}\n    return 0\n```"
            return super().complete(role, prompt, system=system, cache=cache, **kw)

    runner = HarnessRunner(BigSolutionsProvider())
    policy = AperturePolicy(summary_max_chars=100, prompt_max_chars=600)
    executor = TreeExecutor(
        runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=50), policy=policy
    )
    tree = make_tree()
    tree, report = executor.execute(tree)
    root_usage = next(u for u in report.usage if u.level == 0)
    # 两个大解法聚合超出预算 → 孔径降级为 summary
    assert root_usage.aperture == "summary"
    assert report.n_aperture_downgrades == 1


def test_tree_executor_budget_exhaustion_early_stop() -> None:
    runner = HarnessRunner(TreeExecFakeProvider())
    executor = TreeExecutor(runner, Genome(files=dict(SEED_FILES)), IterationBudget(max_iters=0))
    tree = make_tree()
    tree, report = executor.execute(tree)
    assert report.usage == []  # 预算即耗尽，无执行
    assert not report.root_verified

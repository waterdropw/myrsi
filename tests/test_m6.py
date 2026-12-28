"""M6 单测：LADDER 递归分解 / 数据飞轮 / Skill 蒸馏。"""

from __future__ import annotations

import json
from pathlib import Path

from test_loop import SEED_FILES

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.data_flywheel import TrajectoryCollector, distill_skill_text
from rsi.decompose.ladder import LadderDecomposer, LadderTree, SubProblem
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task

ROOT_TASK = Task(
    id="HumanEval/0",
    prompt="```python\ndef has_close_elements(numbers, threshold):\n    ...\n```",
    test="def check(candidate):\n    assert candidate([1.0, 2.0, 2.2], 0.3) == True\ncheck(has_close_elements)\nprint('ALL_PASS')",
)

VARIANTS = {
    1: {
        "task_id": "HumanEval_0_L1",
        "prompt": "```python\ndef has_close_elements(numbers, threshold):\n    ...（放宽：不含浮点边界）\n```",
        "test": "def check(candidate):\n    assert candidate([1.0, 2.0, 2.2], 0.5) == True\ncheck(has_close_elements)\nprint('ALL_PASS')",
        "entry_point": "has_close_elements",
    },
    2: {
        "task_id": "HumanEval_0_L2",
        "prompt": "```python\ndef has_close_elements(numbers, threshold):\n    ...（最简：两元素列表）\n```",
        "test": "def check(candidate):\n    assert candidate([1.0, 2.0], 1.5) == True\ncheck(has_close_elements)\nprint('ALL_PASS')",
        "entry_point": "has_close_elements",
    },
}

CORRECT_SOLUTION = "def has_close_elements(numbers, threshold):\n    return any(abs(a-b) < threshold for a in numbers for b in numbers if a != b)"


class DecomposeFakeProvider:
    """mutator 按调用序返回固定变体；executor 模拟难度阶梯价值。"""

    def __init__(self, fail_levels: tuple[int, ...] = ()):
        self.fail_levels = fail_levels
        self.decompose_calls = 0

    def complete_json(self, role, prompt, system=None, cache=False, **kw):
        self.decompose_calls += 1
        level = self.decompose_calls  # 第 n 次分解 = L n
        return VARIANTS.get(level) or VARIANTS[2]

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "executor":
            # 原任务只有在拿到子层提示后才可解（模拟阶梯价值）
            if "L0" in prompt and "参考更简单变体" not in prompt:
                return "```python\nraise NotImplementedError\n```"
            # 指定层初始失败；带子层提示的重试则成功
            if (
                "HumanEval_0_L1" in prompt
                and 1 in self.fail_levels
                and "参考更简单变体" not in prompt
            ):
                return "```python\ndef has_close_elements(numbers, threshold):\n    return None\n```"
            return f"```python\n{CORRECT_SOLUTION}\n```"
        return "## 审题\n\n无操作。"


def make_task(tid: str, prompt: str, test: str) -> Task:
    return Task(id=tid, prompt=prompt, test=test)


# ---------- 分解 ----------


def test_decompose_builds_variant_chain() -> None:
    provider = DecomposeFakeProvider()
    decomp = LadderDecomposer(provider, max_depth=2)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=100))
    assert tree.root_id == "HumanEval/0"
    assert len(tree.nodes) == 3  # 根 + L1 + L2
    levels = tree.levels_descending_difficulty()
    assert [len(lv) for lv in levels] == [1, 1, 1]
    assert levels[0][0].level == 0 and levels[-1][0].level == 2
    # 变体测试统一了验证协议（check + ALL_PASS）
    for n in tree.nodes.values():
        if n.level > 0:
            assert "check(" in n.task.test and "ALL_PASS" in n.task.test


def test_decompose_stops_on_invalid_output() -> None:
    class RejectingProvider(DecomposeFakeProvider):
        def complete_json(self, role, prompt, system=None, cache=False, **kw):
            return {"prompt": "", "test": "", "entry_point": ""}  # 非法输出

    decomp = LadderDecomposer(RejectingProvider(), max_depth=3)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=100))
    assert len(tree.nodes) == 1  # 只剩根节点，分支安全终止


def test_decompose_respects_budget() -> None:
    provider = DecomposeFakeProvider()
    decomp = LadderDecomposer(provider, max_depth=5)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=0))  # 预算即耗尽
    assert len(tree.nodes) == 1


# ---------- 自底向上求解 ----------


def test_solve_bottom_up_propagates_hints() -> None:
    provider = DecomposeFakeProvider(fail_levels=(1,))
    runner = HarnessRunner(provider)
    decomp = LadderDecomposer(provider, runner=runner, genome=Genome(files=dict(SEED_FILES)), max_depth=2)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=200))
    tree = decomp.solve_bottom_up(tree, IterationBudget(max_iters=200))

    # 最简层可解 → 提示上传 → 上层即使初始失败也重试成功
    l2 = next(n for n in tree.nodes.values() if n.level == 2)
    assert l2.verified and l2.solution
    l1 = next(n for n in tree.nodes.values() if n.level == 1)
    assert l1.verified  # 借助提示通过
    assert "参考更简单变体" not in l1.solution  # 回写的是干净解法


def test_solve_requires_runner_and_genome() -> None:
    decomp = LadderDecomposer(DecomposeFakeProvider(), max_depth=1)
    tree = decomp.decompose(ROOT_TASK, IterationBudget(max_iters=50))
    try:
        decomp.solve_bottom_up(tree, IterationBudget(max_iters=50))
        raised = False
    except ValueError:
        raised = True
    assert raised


# ---------- 数据飞轮 ----------


def test_trajectory_roundtrip(tmp_path: Path) -> None:
    tree = LadderTree(root_id="HumanEval/0")
    tree.add(SubProblem(level=0, task=ROOT_TASK, solution=CORRECT_SOLUTION, verified=True))
    tree.add(SubProblem(level=1, task=make_task("L1", "p", "t"), solution="", verified=False))
    collector = TrajectoryCollector(tmp_path)
    written = collector.add_from_tree(tree, genome_id="abc", root_task_id="HumanEval/0")
    assert written == 1  # 未验证节点被拒之门外
    samples = collector.load()
    assert len(samples) == 1
    assert samples[0]["level"] == 0 and samples[0]["verified"] is True
    assert samples[0]["genome_id"] == "abc"


def test_trajectory_rejects_unverified_sample(tmp_path: Path) -> None:
    collector = TrajectoryCollector(tmp_path)
    try:
        collector.add_sample({"task_id": "x", "verified": False})
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_trajectory_jsonl_format(tmp_path: Path) -> None:
    collector = TrajectoryCollector(tmp_path)
    collector.add_sample({"task_id": "t", "verified": True, "solution": "s"}, path=tmp_path / "f.jsonl")
    lines = (tmp_path / "f.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["task_id"] == "t"


# ---------- Skill 蒸馏 ----------


def test_distill_skill_text_contains_chain() -> None:
    tree = LadderTree(root_id="HumanEval/0")
    tree.add(SubProblem(level=0, task=ROOT_TASK, solution=CORRECT_SOLUTION, verified=True))
    tree.add(SubProblem(level=1, task=make_task("L1", "简化变体", "t"), solution="x", verified=True))
    text = distill_skill_text(tree, "HumanEval/0")
    assert text.startswith("## 递归分解策略")
    assert "L1" in text and "L0" in text
    assert "自底向上" in text


def test_distill_skill_text_no_verified_raises() -> None:
    tree = LadderTree(root_id="HumanEval/0")
    tree.add(SubProblem(level=0, task=ROOT_TASK))
    try:
        distill_skill_text(tree, "HumanEval/0")
        raised = False
    except ValueError:
        raised = True
    assert raised

"""M12：Shapley 分支功劳分配（借鉴 arXiv 2611.32606 §4.3，leave-one-out 近似）。

多分支分解树中，兄弟分支解法聚合注入父层后父层验证才通过——但各分支的贡献不同。
方法：对每个多子父节点，逐个剔除一个兄弟分支后重跑父层验证；
  credit(child) = 父层(完整兄弟集)通过 − 父层(剔除该分支)通过
credit > 0：该分支有正贡献；= 0：冗余；< 0：剔除后反而更好（干扰）。
credit 反馈给 M5 元演化：生成该分支的算子获得分支级精确奖励（替代整代平均）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from rsi.core.budget import IterationBudget
from rsi.decompose.ladder import LadderTree, SubProblem
from rsi.decompose.tree_executor import TreeExecutor


@dataclass
class CreditReport:
    """分支功劳报告：child_task_id -> 边际贡献（-1 ~ +1）。"""

    credits: dict[str, float]
    n_evaluations: int = 0                # leave-one-out 重跑次数（成本核算）

    def to_dict(self) -> dict[str, Any]:
        return {"credits": self.credits, "n_evaluations": self.n_evaluations}


def branch_credit(
    tree: LadderTree,
    executor: TreeExecutor,
    budget: IterationBudget,
    parent_id: str,
) -> CreditReport:
    """对一个父节点的兄弟集合做 leave-one-out 功劳分配。

    前提：父节点已验证（否则无法定义贡献）。剔除重跑复用 TreeExecutor 的
    单节点求解路径（完整 harness 验证），预算逐次扣费。
    """
    children = tree.children(parent_id)
    if len(children) < 2:
        return CreditReport(credits={}, n_evaluations=0)
    parent = tree.nodes[parent_id]
    if not parent.verified:
        return CreditReport(credits={}, n_evaluations=0)

    solutions = {c.task_id: c.solution for c in children if c.verified and c.solution}
    if len(solutions) < 2:
        return CreditReport(credits={}, n_evaluations=0)

    def parent_passes(subset: dict[str, str]) -> bool:
        """用指定子集的解法重跑父层验证（临时替换 hint，不改动树）。"""
        node = SubProblem(
            level=parent.level,
            task=parent.task,
            parent_id=parent.parent_id,
            solution="",
        )
        # 直接以子集为 hint 构造 prompt 求解父节点（与 executor 主路径同验证标准）
        ok, _sol = executor.rerun_with_hint(node, list(subset.values()), budget)
        return ok

    baseline = parent_passes(solutions)
    n_evals = 1
    credits: dict[str, float] = {}
    for child_id in solutions:
        if budget.exhausted:
            credits[child_id] = 0.0
            continue
        subset = {k: v for k, v in solutions.items() if k != child_id}
        without = parent_passes(subset)
        n_evals += 1
        # 贡献 = 有它在时的通过 − 剔除后的通过（1/0 → +1/0/-1）
        credits[child_id] = float(baseline) - float(without)
    return CreditReport(credits=credits, n_evaluations=n_evals)


def tree_branch_credits(
    tree: LadderTree,
    executor: TreeExecutor,
    budget: IterationBudget,
) -> dict[str, CreditReport]:
    """对整棵树的所有多子父节点计算分支功劳。返回 parent_id -> CreditReport。"""
    reports: dict[str, CreditReport] = {}
    for node in tree.nodes.values():
        if len(tree.children(node.task_id)) >= 2 and node.verified:
            reports[node.task_id] = branch_credit(tree, executor, budget, node.task_id)
    return reports

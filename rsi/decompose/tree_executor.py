"""树执行器：把 LADDER 分解树升级为可执行的推理子图（P3 核心，纯推理侧）。

与 LadderDecomposer.solve_bottom_up 的区别：
- 支持多分支树（同层多兄弟节点，解法聚合后注入父层）
- 孔径感知：子层解法按 AperturePolicy 降级注入（full → summary → none）
- 上下文用量报告：逐层记录孔径模式与字符消耗（P3 验收指标）
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.context import AperturePolicy, ContextUsage, sanitize_child_solution
from rsi.decompose.ladder import LadderTree, SubProblem
from rsi.decompose.tree_state import tree_id_for
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task


@dataclass
class ExecutionReport:
    """一次树执行的汇总报告（P3 验收依据）。"""

    usage: list[ContextUsage] = field(default_factory=list)
    verified_ids: list[str] = field(default_factory=list)
    resumed_ids: list[str] = field(default_factory=list)  # M17.1: 从磁盘恢复（未调 LLM）的节点
    fact_shared_ids: list[str] = field(default_factory=list)  # M19.2: 消费了共享事实的节点
    root_verified: bool = False

    @property
    def total_prompt_chars(self) -> int:
        return sum(u.prompt_chars for u in self.usage)

    @property
    def n_aperture_downgrades(self) -> int:
        return sum(1 for u in self.usage if u.aperture == "summary")

    @property
    def coordination_chars(self) -> int:
        """协调成本（M12，论文附录 E）：hint 注入 = 纯协调开销，与任务 prompt 分列。"""
        return sum(u.hint_chars for u in self.usage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_verified": self.root_verified,
            "verified_ids": self.verified_ids,
            "total_prompt_chars": self.total_prompt_chars,
            "coordination_chars": self.coordination_chars,
            "n_aperture_downgrades": self.n_aperture_downgrades,
            "usage": [u.to_dict() for u in self.usage],
        }


class TreeExecutor:
    """自底向上执行分解树：兄弟聚合 → 孔径注入 → 沙盒验证。"""

    def __init__(
        self,
        runner: HarnessRunner,
        genome: Genome,
        budget: IterationBudget,
        policy: AperturePolicy | None = None,
        resume_store: Any = None,
        fact_sharing: bool = False,
        tier_routing: bool = False,
    ):
        self._runner = runner
        self._genome = genome
        self._budget = budget
        self._resume_store = resume_store  # M17.1: TreeStateStore，启用断点续跑
        self._fact_sharing = fact_sharing  # M19.2: 同层兄弟受控事实共享
        self._tier_routing = tier_routing  # M19.3: 按层难度选模型档（Claude Code 分级语义）
        if policy is None:
            # M9/M10：默认注入 genome 携带的演化策略插件（缺失/非法回退内置默认）
            from rsi.decompose.context import load_compress_strategy, load_hint_strategy

            policy = AperturePolicy(
                strategy_fn=load_compress_strategy(genome),
                hint_fn=load_hint_strategy(genome),
            )
        self._policy = policy

    def execute(self, tree: LadderTree) -> tuple[LadderTree, ExecutionReport]:
        """执行整棵树（原地更新节点验证状态与解法），返回 (tree, report)。

        M17.1: 启用 resume_store 时，已验证节点从磁盘恢复（不再调 LLM），
        新验证成功的节点立即落盘——中断重启后只补未完成部分。
        """
        tree_id = None
        stored: dict[str, dict[str, Any]] = {}
        if self._resume_store is not None:
            tree_id = tree_id_for(tree.nodes[tree.root_id].task.prompt)
            stored = self._resume_store.load(tree_id)
        report = ExecutionReport()
        by_parent: dict[str | None, list[SubProblem]] = {}
        for node in tree.nodes.values():
            by_parent.setdefault(node.parent_id, []).append(node)

        # 自底向上：最简层先执行
        for level_nodes in reversed(tree.levels_descending_difficulty()):
            sibling_facts: list[str] = []  # M19.2: 同层已验证事实（验证通过的解法骨架）
            for node in level_nodes:
                if self._budget.exhausted:
                    return tree, report
                # M17.1: 断点续跑——已验证节点从磁盘恢复，不调 LLM
                saved = stored.get(node.task_id)
                if saved and saved.get("verified") and saved.get("solution"):
                    node.solution = saved["solution"]
                    node.verified = True
                    report.verified_ids.append(node.task_id)
                    if node.task_id == tree.root_id:
                        report.root_verified = True
                    report.resumed_ids.append(node.task_id)
                    continue
                children = by_parent.get(node.task_id, [])
                child_solutions = [
                    s for s in (sanitize_child_solution(c.solution) for c in children) if s
                ]
                prompt, aperture, truncated = self._policy.build_prompt(
                    node.level, node.task.prompt, child_solutions
                )
                if sibling_facts and self._fact_sharing:
                    # M19.2: 受控事实共享——只注入验证通过的压缩骨架（非全文/非推理过程），
                    # 语义是"相关变体的可行解法骨架，参考结构勿照抄"（保持信息不对称）
                    fact_block = "\n".join(f"- {f}" for f in sibling_facts)
                    prompt = (
                        f"相关兄弟变体的已验证事实（参考其结构，勿照抄）：\n{fact_block}\n\n"
                        + prompt
                    )
                    report.fact_shared_ids.append(node.task_id)
                verified = self._solve_node(node, prompt, tier=self._tier_for(node.level))
                report.usage.append(
                    ContextUsage(
                        level=node.level,
                        task_id=node.task_id,
                        aperture=aperture,
                        prompt_chars=len(prompt),
                        hint_chars=sum(len(s) for s in child_solutions),
                        truncated=truncated,
                    )
                )
                if verified:
                    report.verified_ids.append(node.task_id)
                    if node.task_id == tree.root_id:
                        report.root_verified = True
                    if self._resume_store is not None and tree_id:
                        self._resume_store.save_node(tree_id, node.task_id, node.solution)
                    if self._fact_sharing:
                        # M19.2: 验证成功 → 解法骨架进入同层事实池（后续兄弟可见）
                        fact = sanitize_child_solution(node.solution)
                        if fact:
                            sibling_facts.append(fact[:200])
        return tree, report

    # ---------- M12：Shapley leave-one-out 支持 ----------

    def rerun_with_hint(
        self, node: SubProblem, solutions: list[str], budget: IterationBudget
    ) -> tuple[bool, str]:
        """用指定子集的兄弟解法重跑一次父层验证（不改动树，供 Shapley 功劳计算）。"""
        prompt, _aperture, _trunc = self._policy.build_prompt(node.level, node.task.prompt, solutions)
        probe = SubProblem(level=node.level, task=node.task, parent_id=node.parent_id)
        verified = self._solve_node(probe, prompt)
        budget.charge(tokens=len(prompt) // 3, iters=1)
        return verified, probe.solution

    # ---------- 内部 ----------

    def _solve_node(self, node: SubProblem, prompt: str, tier: str | None = None) -> bool:
        solve_task = Task(id=node.task.id, prompt=prompt, test=node.task.test)
        results, score = self._runner.run_tasks(self._genome, [solve_task], tier=tier)
        self._budget.charge(tokens=sum(r.tokens for r in results), iters=1)
        if score != 1.0:
            return False
        solution, _ = self._runner._solve(self._genome, solve_task, tier=tier)
        node.solution = solution
        node.verified = True
        return True

    def _tier_for(self, level: int) -> str | None:
        """M19.3: 按层难度选模型档（Claude Code opus/sonnet/haiku 语义）。

        难层（L0/L1）用 heavy，中层（L2）用 main，简单层（L3+）用 light——
        越简单的变体越不需要强模型（成本优化）；未启用 tier_routing 返回 None。
        """
        if not self._tier_routing:
            return None
        if level <= 1:
            return "heavy"
        if level == 2:
            return "main"
        return "light"

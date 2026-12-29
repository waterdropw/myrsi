"""LADDER 递归分解器：把高难度编程任务拆解为难度递减的同构变体树。

LADDER 思想（docs/PROJECT_PLAN.md 7.2/7.3，几何替换范式的数据侧应用）：
- 分解：LLM 把任务改写为"难度更低但结构同构"的变体，同时产出变体的验证测试
- 求解：自底向上——先解最简单变体，其解法作为上一层提示（难度阶梯）
- 内化：成功轨迹沉淀为 GRPO 训练数据（data_flywheel），分解策略回流公理库

安全约束：变体测试与原任务测试同源（check(candidate) 协议），全部经沙盒验证，
未验证轨迹不得进入训练集（防幻觉数据污染）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.tasks import Task

_DECOMPOSE_SYSTEM = (
    "你是递归任务分解引擎（LADDER）。把给定的编程任务改写为一个难度更低但结构同构的变体，"
    "并给出该变体的验证测试。保持函数签名风格与 check(candidate) 测试协议一致。只返回要求的 JSON。"
)

# 多分支生成：各兄弟采用不同的简化策略（几何替换的多个投影方向）
_SIMPLIFY_STRATEGIES = (
    "缩小问题规模（如减少输入长度/元素个数）",
    "放宽约束（如去掉边界情况/特殊值处理）",
    "拆分子函数（把原任务中最难的一个子步骤独立成变体）",
    "降低精度要求（如从精确匹配改为前缀/近似判断）",
)


@dataclass
class SubProblem:
    """分解树的一个节点。level=0 为原任务，level 越大越简单。"""

    level: int
    task: Task
    parent_id: str | None = None
    solution: str = ""
    verified: bool = False
    hint_from_child: str = ""  # 子层解法（作为本层求解的提示）

    @property
    def task_id(self) -> str:
        return self.task.id


@dataclass
class LadderTree:
    root_id: str
    nodes: dict[str, SubProblem] = field(default_factory=dict)
    order: list[str] = field(default_factory=list)  # 生成顺序

    def add(self, node: SubProblem) -> None:
        self.nodes[node.task_id] = node
        self.order.append(node.task_id)

    def get(self, task_id: str) -> SubProblem | None:
        return self.nodes.get(task_id)

    def children(self, parent_id: str) -> list[SubProblem]:
        """返回指定父节点的全部子节点（M12 Shapley leave-one-out 依赖）。"""
        return [n for n in self.nodes.values() if n.parent_id == parent_id]

    def levels_descending_difficulty(self) -> list[list[SubProblem]]:
        """按难度从高到低分层返回（level 0 → 最深）。"""
        by_level: dict[int, list[SubProblem]] = {}
        for n in self.nodes.values():
            by_level.setdefault(n.level, []).append(n)
        return [by_level[lv] for lv in sorted(by_level)]

    def verified_chain(self) -> list[SubProblem]:
        """全部已验证节点，按难度从低到高（内化蒸馏的优质样本序）。"""
        return [n for n in sorted(self.nodes.values(), key=lambda x: -x.level) if n.verified]

    def to_dict(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "nodes": [
                {
                    "task_id": n.task_id,
                    "level": n.level,
                    "parent_id": n.parent_id,
                    "verified": n.verified,
                    "has_solution": bool(n.solution),
                }
                for n in (self.nodes[tid] for tid in self.order)
            ],
        }


class DecomposeProvider(Protocol):
    def complete_json(self, role: str, prompt: str, system: str | None = None, **kw: Any) -> Any: ...


class LadderDecomposer:
    """递归分解 + 自底向上求解。"""

    def __init__(
        self,
        provider: DecomposeProvider,
        runner: HarnessRunner | None = None,
        genome: Genome | None = None,
        max_depth: int = 3,
    ):
        self._provider = provider
        self._runner = runner
        self._genome = genome
        self._max_depth = max_depth
        self._pool_texts: list[str] | None = None  # M19.4: 演化池的策略文本（_strategy_plan 填充）

    def _strategy_text(self, index: int) -> str:
        """M19.4: 取策略文本——演化池优先，回退内置四策略。"""
        if self._pool_texts and index < len(self._pool_texts):
            return self._pool_texts[index]
        return _SIMPLIFY_STRATEGIES[index % len(_SIMPLIFY_STRATEGIES)]

    def decompose(
        self,
        task: Task,
        budget: IterationBudget,
        branching: int = 1,
        max_nodes: int = 16,
        credit_prior: dict[str, float] | None = None,
    ) -> LadderTree:
        """递归生成难度递减的变体树（仅分解，不求解）。

        branching>1 时每层生成多个兄弟变体（各采用不同简化策略），
        下一层沿每个兄弟继续展开（节点总数受 max_nodes 保护防爆炸）。

        M19.1: credit_prior（M14 Shapley 功劳，task_id 含 S<idx> 策略后缀）非空时，
        策略按历史功劳降序排列且高功劳策略获得更多分支配额（动态拓扑）；
        缺省时与旧版行为完全一致（均匀轮换）。
        """
        order, quota = self._strategy_plan(branching, credit_prior)
        tree = LadderTree(root_id=task.id)
        tree.add(SubProblem(level=0, task=task))
        frontier = [task]
        for level in range(1, self._max_depth + 1):
            next_frontier: list[Task] = []
            for parent_task in frontier:
                produced_by: dict[int, int] = {}
                for strategy_index in order:
                    if produced_by.get(strategy_index, 0) >= quota.get(strategy_index, 0):
                        continue  # 该策略配额已用尽（低功劳策略可能为 0 → 被裁剪）
                    if budget.exhausted or len(tree.nodes) >= max_nodes:
                        return tree
                    variant = self._make_variant(
                        parent_task, level, task.id,
                        strategy_index=strategy_index,
                        strategy_text=self._strategy_text(strategy_index),
                    )
                    if variant is None:
                        continue  # LLM 拒绝简化或输出非法 → 该分支终止
                    budget.charge(tokens=300, iters=1)
                    tree.add(SubProblem(level=level, task=variant, parent_id=parent_task.id))
                    next_frontier.append(variant)
                    produced_by[strategy_index] = produced_by.get(strategy_index, 0) + 1
            frontier = next_frontier
            if not frontier:
                break
        return tree

    def solve_bottom_up(self, tree: LadderTree, budget: IterationBudget) -> LadderTree:
        """自底向上求解：先解最简单层，解法逐层上传作为提示。"""
        if self._runner is None or self._genome is None:
            raise ValueError("solve_bottom_up 需要 runner 与 genome")
        for level_nodes in reversed(tree.levels_descending_difficulty()):
            for node in level_nodes:
                if budget.exhausted:
                    return tree
                solved = self._solve_one(tree, node, budget)
                if solved and node.level > 0:
                    # 解法上传为父层提示
                    parent = tree.nodes.get(_parent_key(tree, node))
                    if parent is not None:
                        parent.hint_from_child = node.solution
        return tree

    # ---------- 内部 ----------

    def _strategy_plan(
        self, branching: int, credit_prior: dict[str, float] | None
    ) -> tuple[list[int], dict[int, int]]:
        """M19.1+M19.4+M20: 组织策略与分工词汇表均由 genome 决定。

        genome 的 STRATEGIES/branching.py 提供 STRATEGY_POOL（分工词汇表）与
        allocate_branches（分配逻辑），两者均可演化；
        输出违规 → 回退内置实现（保底）；无 genome → 内置线性分配。
        """
        n = len(_SIMPLIFY_STRATEGIES)
        total = max(1, branching)
        # M20: 优先演化产物（池 + 分配逻辑）
        evolved = self._load_branching_strategy()
        if evolved is not None:
            try:
                raw = evolved(total, credit_prior or {})
                pairs = [(str(k), int(v)) for k, v in raw.items()]
                if sum(v for _, v in pairs) == total and all(v >= 0 for _, v in pairs):
                    pool = self._load_strategy_pool()
                    # id → 策略文本（池条目优先，未知 id 回退占位）
                    desc = {e["id"]: e["description"] for e in pool}
                    self._pool_texts = [desc.get(sid, sid) for sid, _ in pairs]
                    quota = {}
                    for i, (sid, v) in enumerate(pairs):
                        quota[i] = v
                    order = sorted(range(len(pairs)), key=lambda i: -quota[i])
                    return order, quota
            except Exception:  # noqa: BLE001, S110  违规/异常 → 保底内置
                pass
        if not credit_prior:
            base, extra = divmod(total, n)
            quota = {i: base + (1 if i < extra else 0) for i in range(n)}
            return list(range(n)), quota
        # task_id 形如 <root>_L<level>S<idx>——按 S<idx> 后缀聚合回策略类型
        sums = [0.0] * n
        counts = [0] * n
        for tid, credit in credit_prior.items():
            match = re.search(r"S(\d+)$", tid)
            if match:
                idx = int(match.group(1)) % n
                sums[idx] += max(-1.0, min(1.0, credit))
                counts[idx] += 1
        means = [sums[i] / counts[i] if counts[i] else 0.0 for i in range(n)]
        if all(m == means[0] for m in means):  # 功劳无差异 → 均匀
            base, extra = divmod(total, n)
            quota = {i: base + (1 if i < extra else 0) for i in range(n)}
            return list(range(n)), quota
        shifted = [m - min(means) for m in means]
        total_pos = sum(shifted) or 1.0
        raw = [total * s / total_pos for s in shifted]
        quota = {i: int(raw[i]) for i in range(n)}
        # 最大余额法：余数按小数部分降序补 1（总和恒 = branching）
        remainder = total - sum(quota.values())
        for i in sorted(range(n), key=lambda i: raw[i] - quota[i], reverse=True)[:max(0, remainder)]:
            quota[i] += 1
        order = sorted(range(n), key=lambda i: -means[i])
        return order, quota

    def _load_branching_strategy(self):
        """M20: 从 genome 动态加载组织策略（STRATEGIES/branching.py）。"""
        if self._genome is None:
            return None
        src = self._genome.files.get("STRATEGIES/branching.py")
        if not src:
            return None
        try:
            namespace: dict[str, Any] = {}
            exec(compile(src, "STRATEGIES/branching.py", "exec"), namespace)  # noqa: S102 沙盒内容受 L0 白名单约束
            fn = namespace.get("allocate_branches")
            return fn if callable(fn) else None
        except Exception:  # noqa: BLE001
            return None

    def _load_strategy_pool(self) -> list[dict[str, str]]:
        """M19.4: 从 genome 动态加载分工词汇表（无则回退内置四策略）。"""
        if self._genome is None:
            return [{"id": f"s{i}", "description": d} for i, d in enumerate(_SIMPLIFY_STRATEGIES)]
        src = self._genome.files.get("STRATEGIES/branching.py")
        if not src:
            return [{"id": f"s{i}", "description": d} for i, d in enumerate(_SIMPLIFY_STRATEGIES)]
        try:
            namespace: dict[str, Any] = {}
            exec(compile(src, "STRATEGIES/branching.py", "exec"), namespace)  # noqa: S102
            pool = namespace.get("STRATEGY_POOL")
            if isinstance(pool, (list, tuple)) and pool:
                return list(pool)
        except Exception:  # noqa: BLE001, S110
            pass
        return [{"id": f"s{i}", "description": d} for i, d in enumerate(_SIMPLIFY_STRATEGIES)]

    def _make_variant(
        self, task: Task, level: int, root_id: str,
        strategy_index: int = 0, strategy_text: str | None = None,
    ) -> Task | None:
        strategy = strategy_text or _SIMPLIFY_STRATEGIES[strategy_index % len(_SIMPLIFY_STRATEGIES)]
        prompt = (
            f"原任务：\n{task.prompt}\n\n原任务验证测试：\n{task.test}\n\n"
            f"请生成一个难度降低一级的同构变体，简化策略：{strategy}。"
            "同样的函数签名风格，但逻辑更简单。"
            '返回 JSON：{"task_id": "...", "prompt": "变体任务描述（含函数签名代码块）", '
            '"test": "变体验证测试（check(candidate) 形式，末尾含 check(<entry>) 与 print(\'ALL_PASS\')）", '
            '"entry_point": "入口函数名"}'
        )
        try:
            plan = self._provider.complete_json("mutator", prompt, system=_DECOMPOSE_SYSTEM, cache=False)
        except Exception:  # noqa: BLE001  分解失败视为叶子
            return None
        if not isinstance(plan, dict):
            return None
        variant_prompt = str(plan.get("prompt", "")).strip()
        variant_test = str(plan.get("test", "")).strip()
        entry = str(plan.get("entry_point", "")).strip()
        if not variant_prompt or not variant_test or not entry:
            return None
        # 统一验证协议：补 check(entry) 与 ALL_PASS 探针
        if f"check({entry})" not in variant_test:
            variant_test = f"{variant_test}\ncheck({entry})"
        if "ALL_PASS" not in variant_test:
            variant_test = f"{variant_test}\nprint('ALL_PASS')"
        tid = str(plan.get("task_id", "")) or f"{root_id}_L{level}S{strategy_index}"
        return Task(id=f"{tid}#L{level}", prompt=variant_prompt, test=variant_test)

    def _solve_one(self, tree: LadderTree, node: SubProblem, budget: IterationBudget) -> bool:
        assert self._runner is not None and self._genome is not None
        results, score = self._runner.run_tasks(self._genome, [node.task])
        budget.charge(tokens=sum(r.tokens for r in results), iters=1)
        if score == 1.0:
            # 从沙盒无法直接取回解法文本，重跑一次 executor 提取（缓存命中，零成本）
            solution, _ = self._runner._solve(self._genome, node.task)
            node.solution = solution
            node.verified = True
            return True
        if node.hint_from_child:
            # 带子层提示重试一次
            hinted = Task(
                id=node.task.id,
                prompt=(
                    f"{node.task.prompt}\n\n参考更简单变体的实现思路：\n"
                    f"```python\n{node.hint_from_child}\n```"
                ),
                test=node.task.test,
            )
            results2, score2 = self._runner.run_tasks(self._genome, [hinted])
            budget.charge(tokens=sum(r.tokens for r in results2), iters=1)
            if score2 == 1.0:
                solution, _ = self._runner._solve(self._genome, hinted)
                node.solution = solution
                node.verified = True
                return True
        return False


def _parent_key(tree: LadderTree, node: SubProblem) -> str | None:
    pid = node.parent_id
    return pid if pid in tree.nodes else None

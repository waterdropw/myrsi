"""算力预算账户：对应逃逸时间算法的"最大迭代步数 / 逃逸半径"约束。

见 docs/IMPLEMENTATION_DESIGN.md 3.2 节。每个 Genome 绑定一个账户，
超限即判为"发散"并淘汰，杜绝演化循环无限展开。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class IterationBudget:
    """单轮演化/验证的预算上限。"""

    max_iters: int = 5            # 最大迭代步数（逃逸半径）
    max_depth: int = 4            # expand 分叉递归深度（Base Case 终止条件）
    concurrency: int = 4          # 并行重写并发数
    max_tokens: int = 1_000_000   # token 预算（默认 1M，对应 [1m] 上下文变体）
    timeout_seconds: float = 600.0

    # 运行时消耗计数（非配置项）
    spent_iters: int = field(default=0, init=False)
    spent_tokens: int = field(default=0, init=False)

    def charge(self, tokens: int = 0, iters: int = 0) -> None:
        self.spent_tokens += tokens
        self.spent_iters += iters

    @property
    def exhausted(self) -> bool:
        return self.spent_iters >= self.max_iters or self.spent_tokens >= self.max_tokens

    @property
    def escaped(self) -> bool:
        """是否已"逃逸"（迭代超限 = 发散路径，应淘汰）。"""
        return self.spent_iters >= self.max_iters

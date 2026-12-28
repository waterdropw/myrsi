"""Genome 数据结构：演化中的个体（Prompt/Skill/Harness 代码的载体）。

见 docs/IMPLEMENTATION_DESIGN.md 第 2.1 节。
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Fitness:
    """连续分层适应度（对应逃逸时间算法的平滑着色）。"""

    l0_static: float = 0.0        # lint/编译通过
    l1_unit: float = 0.0          # 单元测试通过率
    l2_regression: float = 0.0    # Frozen 回归基准分
    l3_audit: float = 0.0         # 行为审计分（防作弊）
    escape_iters: int = 0         # 收敛所花迭代数（越少越好）
    cost_tokens: int = 0          # 预算消耗
    complexity_penalty: float = 0.0  # 文法复杂度惩罚（奥卡姆剃刀项，0~0.15）

    @property
    def total(self) -> float:
        """综合分：四层加权 + 收敛效率奖励，范围 [0, 1]。"""
        base = (
            0.1 * self.l0_static
            + 0.3 * self.l1_unit
            + 0.4 * self.l2_regression
            + 0.2 * self.l3_audit
        )
        # 收敛效率：escape_iters=0 表示尚未评估，不计奖励；
        # 1 次内收敛得满奖励，线性衰减至 0
        if self.escape_iters <= 0:
            efficiency = 0.0
        else:
            efficiency = max(0.0, 1.0 - (self.escape_iters - 1) / 10.0)
        if base <= 0:
            return 0.0  # 四层全挂（或直接逃逸淘汰）时，效率奖励不参与计分
        # 效用三维化：ΔPassRate（base 项）− ΔGrammarComplexity（复杂度惩罚）
        # 成本维度由 cost_tokens 记录，供元演化与 M4 验收使用
        return max(0.0, min(1.0, base * 0.9 + efficiency * 0.1 - self.complexity_penalty))


@dataclass
class Genome:
    """一个演化个体 = 一组文件（Prompt/Skill/Harness 代码）+ 血统与适应度。"""

    files: dict[str, str]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    fitness: Fitness | None = None
    lineage: str = ""             # git ref（由 AxiomStore 回填）
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        """文件内容指纹：用于去重与漂移检测。"""
        digest = hashlib.sha256()
        for path in sorted(self.files):
            digest.update(path.encode())
            digest.update(b"\x00")
            digest.update(self.files[path].encode())
        return digest.hexdigest()

    def diff_summary(self, other: Genome) -> dict[str, str]:
        """返回 self 相对 other 的差异（L3 审计用）。"""
        changed: dict[str, str] = {}
        for path in sorted(set(self.files) | set(other.files)):
            mine = self.files.get(path, "")
            theirs = other.files.get(path, "")
            if mine != theirs:
                changed[path] = "added" if not theirs else ("removed" if not mine else "modified")
        return changed

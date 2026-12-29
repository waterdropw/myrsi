"""M20：组织策略插件（可被演化重写，接口契约见 rsi/decompose/strategy_spec.py）。

本文件是"组织结构进入演化循环"的载体：分支预算分配策略由 genome 决定，
演化可以重写分配逻辑（如改用 softmax、按难度分级等），但必须通过 frozen
规格测试（预算守恒/非负/异常安全），否则 L2.5 规格门拒绝入库。
"""

from __future__ import annotations

N_STRATEGIES = 4


def allocate_branches(base: int, credit_prior: dict | None) -> dict[int, int]:
    """按历史功劳分配分支预算（M19.1 线性分配 + 最大余额法）。

    规格：
    - 返回 {策略索引: 配额}，sum(values) == base，全部为非负 int
    - credit_prior 为 None/空/无差异 → 均匀分配
    - 任何输入不得抛出未捕获异常
    """
    total = max(1, int(base))
    n = N_STRATEGIES
    sums = [0.0] * n
    counts = [0] * n
    for tid, credit in (credit_prior or {}).items():
        idx = None
        if isinstance(tid, str) and tid.rsplit("S", 1)[-1].isdigit():
            idx = int(tid.rsplit("S", 1)[-1]) % n
        if idx is not None:
            try:
                sums[idx] += max(-1.0, min(1.0, float(credit)))
                counts[idx] += 1
            except (TypeError, ValueError):
                continue
    means = [sums[i] / counts[i] if counts[i] else 0.0 for i in range(n)]
    base_, extra = divmod(total, n)
    if all(m == means[0] for m in means):
        return {i: base_ + (1 if i < extra else 0) for i in range(n)}
    shifted = [m - min(means) for m in means]
    total_pos = sum(shifted) or 1.0
    raw = [total * s / total_pos for s in shifted]
    quota = [int(r) for r in raw]
    remainder = total - sum(quota)
    order = sorted(range(n), key=lambda i: raw[i] - quota[i], reverse=True)
    for i in order[:max(0, remainder)]:
        quota[i] += 1
    return {i: q for i, q in enumerate(quota)}

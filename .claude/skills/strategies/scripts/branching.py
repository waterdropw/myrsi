"""M19.4/M20：组织策略插件（可被演化重写，接口契约见 rsi/decompose/strategy_spec.py）。

分工词汇表（STRATEGY_POOL）与分配逻辑（allocate_branches）都在 genome 内——
演化可新增/修改/删除策略条目（基因突变），功劳是选择压力（环境选择），
新生条目保底配额是表达保护（不被立即淘汰）。
"""

from __future__ import annotations

# 分工词汇表：演化可增删改条目（id 唯一、description 非空）
STRATEGY_POOL = (
    {"id": "shrink", "description": "缩小问题规模（如减少输入长度/元素个数）"},
    {"id": "relax", "description": "放宽约束（如去掉边界情况/特殊值处理）"},
    {"id": "split_fn", "description": "拆分子函数（把原任务中最难的一个子步骤独立成变体）"},
    {"id": "loosen", "description": "降低精度要求（如从精确匹配改为前缀/近似判断）"},
)


def allocate_branches(base: int, credit_prior: dict | None) -> dict[str, int]:
    """按功劳分配分支预算（键 = 策略条目 id）。

    规格：
    - 返回 {条目 id: 配额}，键 ⊆ 池内 id，sum(values) == base，全部为非负 int
    - 无功劳/无差异 → 均匀；**零功劳条目保底 1**（新策略探索保护）
    - 任何输入不得抛出未捕获异常
    """
    total = max(1, int(base))
    pool_ids = [e["id"] for e in STRATEGY_POOL]
    n = len(pool_ids)
    credits = credit_prior or {}
    means: dict[str, float] = {}
    for sid in pool_ids:
        vals = [
            max(-1.0, min(1.0, float(v)))
            for k, v in credits.items()
            if isinstance(k, str) and (k == sid or k.endswith("_" + sid) or k.endswith("S" + str(pool_ids.index(sid))))
            if isinstance(v, (int, float))
        ]
        means[sid] = sum(vals) / len(vals) if vals else 0.0
    values = [means[sid] for sid in pool_ids]
    base_, extra = divmod(total, n)
    if all(v == values[0] for v in values):
        quota = {sid: base_ + (1 if i < extra else 0) for i, sid in enumerate(pool_ids)}
    else:
        shifted = [v - min(values) for v in values]
        total_pos = sum(shifted) or 1.0
        raw = [total * s / total_pos for s in shifted]
        quota = {sid: int(r) for sid, r in zip(pool_ids, raw)}
        remainder = total - sum(quota.values())
        ranked = sorted(pool_ids, key=lambda s: raw[pool_ids.index(s)] - quota[s], reverse=True)
        for sid in ranked[:max(0, remainder)]:
            quota[sid] += 1
    # 探索保护：零功劳条目保底 1（从有功劳者扣，保持预算守恒）
    for sid in pool_ids:
        if means[sid] == 0.0 and quota[sid] == 0 and sum(quota.values()) >= 1:
            donor = max(quota, key=lambda s: quota[s])
            if quota[donor] > 1:
                quota[donor] -= 1
                quota[sid] += 1
    return quota

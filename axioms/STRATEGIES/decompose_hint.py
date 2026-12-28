"""聚合提示策略插件（可被演化重写，接口契约见 rsi/decompose/strategy_spec.py）。"""


def build_hint(solutions, max_chars=600):
    """把兄弟解法聚合为注入父层的提示文本。"""
    if not solutions:
        return ""
    parts = []
    for i, s in enumerate(solutions):
        parts.append(
            "参考子任务 " + str(i + 1) + " 的实现：" + chr(10)
            + "```python" + chr(10) + s + chr(10) + "```"
        )
    out = chr(10) * 2 + chr(10).join(parts)
    if len(out) > max_chars:
        out = out[:max_chars]
    return out

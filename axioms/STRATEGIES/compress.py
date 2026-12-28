"""压缩策略插件（可被演化重写，接口契约见 rsi/decompose/strategy_spec.py）。"""


def compress_solution(solution: str, max_chars: int = 400) -> str:
    """骨架摘要：保留签名/docstring/return 行，滤除细节。"""
    if len(solution) <= max_chars:
        return solution
    kept = []
    for line in solution.splitlines():
        stripped = line.strip()
        if (
            stripped.startswith(("def ", "class ", "return", "yield", "@", '"""', "'''", "#"))
            or stripped == ""
        ):
            kept.append(line)
    skeleton = "\n".join(kept).strip()
    if len(skeleton) > max_chars:
        skeleton = skeleton[:max_chars].rsplit("\n", 1)[0]
    return skeleton + "\n# ...（孔径滤除：细节已压缩）\n"

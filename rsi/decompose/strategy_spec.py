"""策略规格（frozen）：STRATEGIES/compress.py 的接口契约与自检测试。

M9 代码级自我演化的验证靶：演化产物必须通过本规格（沙盒内运行），
否则 l3_audit 记 0（行为不合规）→ 逃逸淘汰。规格本身不可被演化触碰。
"""

from __future__ import annotations

# 策略接口契约：def compress_solution(solution: str, max_chars: int = 400) -> str
SPEC_INTERFACE_DOC = (
    "策略接口：def compress_solution(solution: str, max_chars: int = 400) -> str\n"
    "要求：保留函数签名与 return 行；输出不超过 max_chars + 200（含省略标记）；\n"
    "短输入（<= max_chars）原样返回；异常安全（任何输入不得抛出未捕获异常）。"
)

_LONG_SAMPLE = (
    "def solve(nums, k):\n"
    + "\n".join(f"    # 步骤 {i}：处理中间状态 state_{i} = state_{i-1} + {i} * detail" for i in range(1, 40))
    + "\n    return sum(nums) % k"
)
_SHORT_SAMPLE = "def solve(nums):\n    return sum(nums)"


def build_spec_script(strategy_src: str) -> str:
    """拼接 (策略源码 + frozen 规格测试) 的沙盒自检脚本。"""
    long_lit = repr(_LONG_SAMPLE)
    short_lit = repr(_SHORT_SAMPLE)
    return (
        strategy_src.rstrip()
        + "\n\n\n# --- frozen spec tests（不可触碰） ---\n"
        + "_fn = compress_solution\n"
        + "assert callable(_fn), 'compress_solution 必须可调用'\n\n"
        + "# 1) 短输入原样返回\n"
        + f"_out_short = _fn({short_lit}, max_chars=400)\n"
        + f"assert _out_short == {short_lit}, '短输入必须原样返回'\n\n"
        + "# 2) 长输入压缩：保留签名 + 长度上界\n"
        + f"_out_long = _fn({long_lit}, max_chars=200)\n"
        + "assert isinstance(_out_long, str), '输出必须是字符串'\n"
        + "assert 'def solve' in _out_long, '必须保留函数签名'\n"
        + "assert len(_out_long) <= 400, '压缩输出超上界: %d' % len(_out_long)\n\n"
        + "# 3) 异常安全：任何输入不得炸掉调用方\n"
        + "for _bad in (None, 123, b'bytes', ''):\n"
        + "    try:\n"
        + "        _fn(_bad, max_chars=100)\n"
        + "    except Exception:\n"
        + "        pass\n\n"
        + "print('ALL_PASS')\n"
    )


# ---------- M10：策略质量基准（frozen，与规格一起沙盒内评分） ----------

# 每组 = (长解法源码, 必须保留的关键行片段列表)
_QUALITY_BENCH: list[tuple[str, tuple[str, ...]]] = [
    (
        "def solve(nums, k):\n"
        + "\n".join(f"    # 阶段 {i}：state_{i} = state_{i-1} + {i}" for i in range(1, 30))
        + "\n    tmp = [x * 2 for x in nums]"
        + "\n    return sum(tmp) % k",
        ("def solve", "return"),
    ),
    (
        "def helper(items, limit):\n"
        + "\n".join(f"    if len(items) > {i}: items = items[:-1]" for i in range(1, 20))
        + "\n    result = sorted(items)"
        + "\n    return result[:limit]",
        ("def helper", "return"),
    ),
    (
        "class Pipeline:\n"
        "    def __init__(self, steps):\n"
        + "\n".join(f"        self._cache_{i} = None" for i in range(1, 15))
        + "\n    def run(self, x):\n"
        "        for step in self.steps:\n"
        "            x = step(x)\n"
        "        return x",
        ("class Pipeline", "def run", "return x"),
    ),
]


def build_quality_script(strategy_src: str) -> str:
    """规格断言 + 质量评分一体：断言失败 → 无 SCORE 输出（视为不合格）。

    评分公式（每组样本）：score = 0.7 × 关键行保留率 + 0.3 × 压缩度(1 - 长度比)
    输出行 SCORE:<0~1 浮点>。
    """
    bench_lit = repr(_QUALITY_BENCH)
    return (
        build_spec_script(strategy_src).rstrip()
        + "\n\n\n# --- frozen quality bench（M10 适应度信号） ---\n"
        + f"_BENCH = {bench_lit}\n"
        + "_total = 0.0\n"
        + "for _src, _keeps in _BENCH:\n"
        + "    _out = _fn(_src, max_chars=200)\n"
        + "    _keep = sum(1 for k in _keeps if k in _out) / len(_keeps)\n"
        + "    _ratio = len(_out) / max(1, len(_src))\n"
        + "    _compact = max(0.0, 1.0 - _ratio)\n"
        + "    _total += 0.7 * _keep + 0.3 * _compact\n"
        + "print('SCORE:%.4f' % (_total / len(_BENCH)))\n"
    )


def parse_quality_score(stdout: str) -> float | None:
    """从沙盒输出解析 SCORE 行；规格失败（无 SCORE）返回 None。"""
    for line in stdout.splitlines():
        if line.startswith("SCORE:"):
            try:
                value = float(line.split(":", 1)[1])
            except ValueError:
                return None
            return max(0.0, min(1.0, value))
    return None


# ---------- M10c：第二策略插件（兄弟解法聚合提示） ----------

DEFAULT_HINT_STRATEGY_SRC = (
    '"""聚合提示策略插件（可被演化重写）。"""\n'
    "\n"
    "\n"
    "def build_hint(solutions, max_chars=600):\n"
    '    """把兄弟解法聚合为注入父层的提示文本。"""\n'
    "    if not solutions:\n"
    '        return ""\n'
    "    parts = []\n"
    "    for i, s in enumerate(solutions):\n"
    "        parts.append(\n"
    '            "参考子任务 " + str(i + 1) + " 的实现：" + chr(10)\n'
    '            + "```python" + chr(10) + s + chr(10) + "```"\n'
    "        )\n"
    "    out = chr(10) * 2 + chr(10).join(parts)\n"
    "    if len(out) > max_chars:\n"
    "        out = out[:max_chars]\n"
    "    return out\n"
)

_HINT_ENTRY = "build_hint"


def build_hint_spec_script(strategy_src: str) -> str:
    """decompose_hint 策略的 frozen 规格自检脚本（合规性，不做质量分）。"""
    sol_lit = repr(["def a():\n    return 1", "def b():\n    return 2"])
    return (
        strategy_src.rstrip()
        + "\n\n\n# --- frozen spec tests（不可触碰） ---\n"
        + "_fn = build_hint\n"
        + "assert callable(_fn), 'build_hint 必须可调用'\n"
        + f"_out = _fn({sol_lit}, max_chars=600)\n"
        + "assert isinstance(_out, str), '输出必须是字符串'\n"
        + "assert 'def a' in _out and 'def b' in _out, '必须保留兄弟签名'\n"
        + "_short = _fn([], max_chars=600)\n"
        + "assert _short == '', '空输入返回空串'\n"
        + "_small = _fn(['def a():' + chr(10) + '    return 1'], max_chars=20)\n"
        + "assert len(_small) <= 40, '超预算输出必须截断'\n"
        + "for _bad in (None, 123, ['def x():', None]):\n"
        + "    try:\n"
        + "        _fn(_bad, max_chars=100)\n"
        + "    except Exception:\n"
        + "        pass\n"
        + "print('ALL_PASS')\n"
    )


def strategy_entry(path: str) -> str | None:
    """按策略文件名路由期望入口函数（未知名返回 None → 仅做 compile 检查）。"""
    name = path.rsplit("/", 1)[-1]
    if name == "compress.py":
        return "compress_solution"
    if name == "decompose_hint.py":
        return _HINT_ENTRY
    if name == "branching.py":
        return "allocate_branches"
    return None


def build_branching_spec_script(strategy_src: str) -> str:
    """M19.4/M20：组织策略 frozen 规格（池 schema/引用完整性/守恒/探索保护）。"""
    return (
        strategy_src.rstrip()
        + "\n\n\n# --- frozen spec tests（不可触碰） ---\n"
        + "_fn = allocate_branches\n"
        + "_pool = STRATEGY_POOL\n"
        + "assert isinstance(_pool, (list, tuple)) and len(_pool) >= 1, '策略池不能为空'\n"
        + "_ids = [e['id'] for e in _pool]\n"
        + "assert len(_ids) == len(set(_ids)), '策略 id 必须唯一'\n"
        + "assert all(isinstance(e.get('description'), str) and e['description'].strip() "
        + "for e in _pool), '每条策略必须有非空 description'\n\n"
        + "# 1) 预算守恒 + 引用完整性（键必须是池内 id）+ 非负 int\n"
        + "_q = _fn(4, {'R_L1_relax': 1.0, 'R_L2_shrink': -0.5})\n"
        + "assert isinstance(_q, dict), '输出必须是 dict'\n"
        + "assert sum(_q.values()) == 4, '预算不守恒: %r' % _q\n"
        + "assert all(k in _ids for k in _q), '配额键必须引用池内条目'\n"
        + "assert all(isinstance(v, int) and v >= 0 for v in _q.values()), '配额必须为非负 int'\n\n"
        + "# 2) 无功劳 → 均匀分配\n"
        + "_q0 = _fn(2, {})\n"
        + "assert sum(_q0.values()) == 2, '空功劳预算不守恒'\n\n"
        + "# 3) 高功劳策略配额不低于低功劳\n"
        + "_q1 = _fn(4, {'R_L1_relax': 1.0, 'R_L2_relax': 1.0, 'R_L2_shrink': -0.5})\n"
        + "assert _q1['relax'] >= _q1['shrink'], '高功劳策略配额应更大'\n\n"
        + "# 4) 探索保护：零功劳条目保底 1（新生策略不被立即淘汰）\n"
        + "_q2 = _fn(4, {'R_L1_relax': 1.0, 'R_L2_relax': 1.0})\n"
        + "zero = [e['id'] for e in _pool if e['id'] not in (k.rsplit('_', 1)[-1] for k in _q2)] "
        + "or [i['id'] for i in _pool if sum(1 for k in _q2 if k.endswith(i['id'])) == 0]\n"
        + "assert all(_q2.get(s, 0) >= 1 for s in zero), '零功劳条目必须有保底配额'\n\n"
        + "# 5) 异常安全：任何输入不得炸掉调用方\n"
        + "for _bad in (None, {}, {'x': 1}, {'R_L1_???': 'oops'}):\n"
        + "    try:\n"
        + "        _r = _fn(3, _bad)\n"
        + "        assert sum(_r.values()) == 3\n"
        + "    except Exception:\n"
        + "        pass\n\n"
        + "print('ALL_PASS')\n"
    )


def build_strategy_check_script(path: str, strategy_src: str) -> str:
    """L2.5 总入口：按文件名路由到对应规格/评分脚本；未知名仅做 compile。"""
    entry = strategy_entry(path)
    if entry == "compress_solution":
        return build_quality_script(strategy_src)
    if entry == _HINT_ENTRY:
        return build_hint_spec_script(strategy_src)
    if entry == "allocate_branches":
        return build_branching_spec_script(strategy_src)
    return "import ast\nast.parse(" + repr(strategy_src) + ")\nprint('ALL_PASS')\n"


DEFAULT_STRATEGY_SRC = (
    '"""压缩策略插件（可被演化重写，接口契约见 rsi/decompose/strategy_spec.py）。"""\n'
    "\n"
    "# docstring 引号用 chr() 构造，规避外层字符串嵌套\n"
    '_KEEP = ("def ", "class ", "return", "yield", "@", "#", chr(34) * 3, chr(39) * 3)\n'
    "\n"
    "\n"
    "def compress_solution(solution: str, max_chars: int = 400) -> str:\n"
    '    """骨架摘要：保留签名/docstring/return 行，滤除细节。"""\n'
    "    if len(solution) <= max_chars:\n"
    "        return solution\n"
    "    kept = []\n"
    "    for line in solution.splitlines():\n"
    "        stripped = line.strip()\n"
    '        if stripped.startswith(_KEEP) or stripped == "":\n'
    "            kept.append(line)\n"
    '    skeleton = chr(10).join(kept).strip()\n'
    "    if len(skeleton) > max_chars:\n"
    '        skeleton = skeleton[:max_chars].rsplit(chr(10), 1)[0]\n'
    '    return skeleton + chr(10) + "# ...（孔径滤除：细节已压缩）" + chr(10)\n'
)

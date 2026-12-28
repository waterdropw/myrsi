"""Context Aperture（上下文孔径）：多尺度推理的上下文供给策略。

核心思想（docs/PROJECT_PLAN.md P3）：
- 粗粒度（向上汇聚）：子层解法以"摘要孔径"注入父层——只保留签名与骨架，细节被孔径滤除
- 细粒度（执行层）：节点自身求解时使用"全量孔径"——任务全文 + 子层提示全文
- 预算分配：无论孔径模式，最终 prompt 不得超过字符预算；超限按
  提示 → 任务 的顺序降级（先压提示，再截任务尾部）

这是纯推理侧机制：孔径切换只改变"给模型看什么"，不涉及任何训练。

M9：compress 策略可由演化产物插拔——Genome 携带 STRATEGIES/compress.py，
经 L2.5 规格自检（沙盒）后加载；非法/缺失回退内置默认实现。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rsi.core.genome import Genome

ELLIPSIS_MARK = "\n# ...（孔径滤除：细节已压缩）\n"


@dataclass
class ContextUsage:
    """一次树执行的上下文用量统计（P3 验收指标）。"""

    level: int
    task_id: str
    aperture: str          # full | summary | none
    prompt_chars: int
    hint_chars: int
    truncated: bool

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "task_id": self.task_id,
            "aperture": self.aperture,
            "prompt_chars": self.prompt_chars,
            "hint_chars": self.hint_chars,
            "truncated": self.truncated,
        }


def compress_solution(solution: str, max_chars: int = 400) -> str:
    """把子层解法压缩为"骨架摘要"（粗孔径）：保留签名/docstring/return 行，滤除细节。

    摘要价值：让父层知道"已经有什么了、入口是什么"，而无需携带全部实现。
    """
    if len(solution) <= max_chars:
        return solution
    kept: list[str] = []
    for line in solution.splitlines():
        stripped = line.strip()
        is_skeleton = stripped.startswith(
            ("def ", "class ", "return", "yield", "@", '"""', "'''", "#")
        ) or stripped == ""
        if is_skeleton:
            kept.append(line)
    skeleton = "\n".join(kept).strip()
    if len(skeleton) > max_chars:
        skeleton = skeleton[:max_chars].rsplit("\n", 1)[0]
    return skeleton + ELLIPSIS_MARK


def fit_budget(task_prompt: str, hint: str, max_chars: int) -> tuple[str, bool]:
    """把 (任务提示 + 子层提示) 装入 max_chars 预算，返回 (prompt, 是否发生截断)。

    降级顺序：先压缩/截断子层提示，再截断任务尾部（任务描述优先保全）。
    """
    total = len(task_prompt) + len(hint)
    if total <= max_chars:
        return task_prompt + hint, False
    # 1) 压提示
    over = total - max_chars
    if hint and over > 0:
        hint = hint[: max(0, len(hint) - over)]
        hint += "\n# ...（提示已按预算截断）\n"
        total = len(task_prompt) + len(hint)
    if total <= max_chars:
        return task_prompt + hint, True
    # 2) 仍超限 → 截任务尾部
    keep = max(0, max_chars - len(hint))
    truncated_task = task_prompt[:keep].rsplit("\n", 1)[0] if keep < len(task_prompt) else task_prompt
    return truncated_task + hint, True


class AperturePolicy:
    """决定某层节点求解时应使用的孔径模式。"""

    def __init__(
        self,
        summary_max_chars: int = 400,
        prompt_max_chars: int = 8000,
        strategy_fn=None,
        hint_fn=None,
    ):
        self.summary_max_chars = summary_max_chars
        self.prompt_max_chars = prompt_max_chars
        # 可插拔策略（M9/M10）：演化产物经 L2.5 自检后注入；None 用内置默认
        self._strategy = strategy_fn or compress_solution
        self._hint_fn = hint_fn or default_build_hint

    def build_prompt(
        self, level: int, task_prompt: str, child_solutions: list[str]
    ) -> tuple[str, str, bool]:
        """构造节点求解 prompt。

        返回 (prompt, aperture 模式, 是否截断)。
        - 叶语义（无子层解法）：孔径关闭（none）
        - 有子层解法：细粒度 full 孔径——若全文可容纳；否则降级为 summary 孔径
        """
        if not child_solutions:
            prompt, truncated = fit_budget(task_prompt, "", self.prompt_max_chars)
            return prompt, "none", truncated

        hint_full = "\n\n".join(
            f"参考子任务 {i + 1} 的实现：\n```python\n{s}\n```"
            for i, s in enumerate(child_solutions)
        )
        full_prompt, truncated_full = fit_budget(
            task_prompt, "\n\n" + hint_full, self.prompt_max_chars
        )
        if not truncated_full:
            return full_prompt, "full", False

        # 降级：粗孔径——子层解法只保留骨架（聚合提示由可演化策略生成）
        hint_summary = self._hint_fn(
            [self._strategy(s, self.summary_max_chars) for s in child_solutions],
            self.prompt_max_chars,
        )
        prompt, truncated = fit_budget(task_prompt, "\n\n" + hint_summary, self.prompt_max_chars)
        return prompt, "summary", truncated


_CODE_LINE = re.compile(r"^\s*(def |class |return |yield |@|if |for |while )")


def quick_lint(solution: str) -> bool:
    """轻量语法自查：至少包含一个 def 且能 compile（避免明显残缺注入父层）。"""
    if "def " not in solution:
        return False
    try:
        compile(solution, "<aperture>", "exec")
        return True
    except SyntaxError:
        return False


def sanitize_child_solution(solution: str) -> str | None:
    """子层解法上传前的卫生检查：语法不合法返回 None（不污染父层上下文）。"""
    cleaned = solution.strip()
    if cleaned and quick_lint(cleaned):
        return cleaned
    return None


def default_build_hint(solutions: list[str], max_chars: int = 600) -> str:
    """默认聚合提示：全文包装（孔径 full 语义下的子层提示构造）。"""
    if not solutions:
        return ""
    parts = [
        f"参考子任务 {i + 1} 的实现：\n```python\n{s}\n```"
        for i, s in enumerate(solutions)
    ]
    out = "\n\n" + "\n\n".join(parts)
    return out[:max_chars] if len(out) > max_chars else out


def load_compress_strategy(genome: Genome | None):
    """从 Genome 加载演化出的压缩策略插件（M9 代码级自我演化的运行时入口）。

    安全降级：无插件 / 语法非法 / 接口不符 → 回退内置默认实现。
    行为质量由 gate L2.5（沙盒规格自检）在入库前把关。
    """
    return _load_strategy_fn(genome, "STRATEGIES/compress.py", "compress_solution", compress_solution)


def load_hint_strategy(genome: Genome | None):
    """加载演化出的聚合提示策略插件（M10c），缺失/非法回退默认。"""
    return _load_strategy_fn(genome, "STRATEGIES/decompose_hint.py", "build_hint", default_build_hint)


def _load_strategy_fn(genome: Genome | None, path: str, entry: str, fallback):
    if genome is None:
        return fallback
    src = genome.files.get(path, "").strip()
    if not src:
        return fallback
    try:
        namespace: dict = {}
        exec(compile(src, path, "exec"), namespace)  # noqa: S102
        fn = namespace.get(entry)
        return fn if callable(fn) else fallback
    except Exception:  # noqa: BLE001  任何加载失败都安全回退
        return fallback

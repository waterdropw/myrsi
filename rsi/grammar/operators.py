"""变异算子：产生式规则的 RSI 实现（对应 L-系统的 Production Rules）。

五个算子与 L-系统的类比（docs/IMPLEMENTATION_DESIGN.md 2.2）：
- expand        分叉生长 F -> F[+F]F[-F]F：为一个 Skill 追加新子节
- prune         剪枝：压缩最长的符号（防上下文膨胀）
- mutate        局部改写：重写一个符号的内容
- splice        交叉：合并两个 Genome 的互补节（M2 用确定性并集启发式）
- parameterize  参数化扰动：对内容中的数值做有界调整
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Protocol

from rsi.core.genome import Genome
from rsi.grammar.symbols import Symbol, extract_code_block, split_symbols

_MUTATOR_SYSTEM = (
    "你是 LLM 能力演化引擎的变异器。你重写 Agent 的 Prompt/Skill 文档片段，"
    "使其在编程任务评测中获得更高通过率。只输出要求的内容，不要输出解释。"
)


class MutatorProvider(Protocol):
    """变异器依赖的最小 Provider 接口（便于离线测试注入 Fake）。"""

    def complete(self, role: str, prompt: str, system: str | None = None, **kw: Any) -> str: ...

    def complete_json(
        self, role: str, prompt: str, system: str | None = None, **kw: Any
    ) -> Any: ...


@dataclass(frozen=True)
class ProductionRule:
    """一条产生式规则：触发条件 + 变异提示模板 + 抽取权重（IFS 加权随机）。"""

    name: str
    operator: str                      # expand / prune / mutate / parameterize
    prompt_template: str
    weight: float = 0.25
    max_rewrites: int = 2              # 单次重写调用内该规则最多触发次数


RULES: dict[str, ProductionRule] = {
    "mutate": ProductionRule(
        name="mutate",
        operator="mutate",
        weight=0.4,
        prompt_template=(
            "重写下面这个 Agent 能力文档片段，使其指令更精确、更利于在编程评测中"
            "产出正确代码。保持标题行与整体结构，长度变化不超过 ±30%。\n\n"
            "[符号 {name} @ {path}]\n{content}"
        ),
    ),
    "expand": ProductionRule(
        name="expand",
        operator="expand",
        weight=0.2,
        prompt_template=(
            "以下是一个 Agent 能力文档（Skill）。为其补充一个全新的二级子节（以 '## ' 开头），"
            "主题自选但必须与提升编程任务正确率直接相关，不超过 120 字。\n\n"
            "[现有内容 @ {path}]\n{content}"
        ),
    ),
    "prune": ProductionRule(
        name="prune",
        operator="prune",
        weight=0.15,
        max_rewrites=1,
        prompt_template=(
            "压缩下面这个文档片段：只保留对编程任务正确率最有价值的指令，"
            "删除冗余与空话，目标长度不超过原文的 60%。保持标题行。\n\n"
            "[符号 {name} @ {path}]\n{content}"
        ),
    ),
    "parameterize": ProductionRule(
        name="parameterize",
        operator="parameterize",
        weight=0.1,
        max_rewrites=1,
        prompt_template=(
            "下面文档片段中包含一些数值型参数（比例、上限等）。请分析每个数值的作用，"
            "返回 JSON：{{\"changes\": {{\"原值\": \"新值\", ...}}}}，每个新值必须在原值的 "
            "±30% 内且保留同等格式。若无值得调整的数值，返回 {{\"changes\": {{}}}}。\n\n"
            "[符号 {name} @ {path}]\n{content}"
        ),
    ),
    "rewrite_code": ProductionRule(
        name="rewrite_code",
        operator="rewrite_code",
        weight=0.15,
        max_rewrites=1,
        prompt_template=(
            "下面是一个可演化策略插件的完整源码（接口：def compress_solution(solution: str, "
            "max_chars: int = 400) -> str）。规格要求：短输入（<= max_chars）原样返回；"
            "长输入压缩后保留函数签名与 return 行，输出长度不超过 max_chars + 200；"
            "异常安全（任何输入不得抛出未捕获异常）。请重写此策略，使其在满足规格的前提下"
            "压缩得更智能（例如保留关键控制流行、丢弃纯赋值细节）。只返回完整 Python 源码，"
            "不要任何解释。\n\n"
            "[策略文件 {path}]\n{content}"
        ),
    ),
}


@dataclass
class RewriteTrace:
    """一次重写的操作记录（回填 genome.meta）。"""

    rule: str
    target: str
    status: str                        # applied | skipped | error
    detail: str = ""


_NUM_TOKEN = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")


def _pick_symbol(genome: Genome, rng: random.Random, prefer: str | None = None) -> Symbol | None:
    symbols = split_symbols(genome.files)
    if not symbols:
        return None
    if prefer:
        pool = [s for s in symbols if s.kind == prefer] or symbols
    else:
        pool = symbols
    return rng.choice(pool)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 3)


# ---------- 各算子实现（返回 (新 Genome, trace, token 消耗)） ----------


def op_mutate(genome: Genome, provider: MutatorProvider, rng: random.Random,
              rule: ProductionRule) -> tuple[Genome, RewriteTrace, int]:
    symbol = _pick_symbol(genome, rng)
    if symbol is None:
        return genome, RewriteTrace(rule.name, "", "skipped", "no symbols"), 0
    prompt = rule.prompt_template.format(name=symbol.name, path=symbol.path, content=symbol.content)
    out = provider.complete("mutator", prompt, system=_MUTATOR_SYSTEM, cache=False)
    new_content = extract_code_block(out) if "```" in out else out.strip()
    if not new_content or new_content == symbol.content:
        return genome, RewriteTrace(rule.name, symbol.name, "skipped", "no change"), _estimate_tokens(prompt)
    new_files = {p: c for p, c in genome.files.items()}
    from rsi.grammar.symbols import replace_symbol

    new_files = replace_symbol(new_files, symbol, new_content)
    child = Genome(
        files=new_files,
        generation=genome.generation + 1,
        parent_ids=[genome.id],
        meta={**genome.meta},
    )
    return child, RewriteTrace(rule.name, symbol.name, "applied"), _estimate_tokens(prompt + out)


def op_expand(genome: Genome, provider: MutatorProvider, rng: random.Random,
              rule: ProductionRule) -> tuple[Genome, RewriteTrace, int]:
    skill_paths = [p for p in genome.files if p.startswith("SKILLS/")] or list(genome.files)
    if not skill_paths:
        return genome, RewriteTrace(rule.name, "", "skipped", "no files"), 0
    path = rng.choice(sorted(skill_paths))
    content = genome.files[path]
    prompt = rule.prompt_template.format(path=path, content=content)
    out = provider.complete("mutator", prompt, system=_MUTATOR_SYSTEM, cache=False)
    section = out.strip()
    if not section.startswith("## "):  # 分叉产物必须是新二级节
        fenced = extract_code_block(out)
        section = fenced if fenced.startswith("## ") else ""
    if not section:
        return genome, RewriteTrace(rule.name, path, "skipped", "bad format"), _estimate_tokens(prompt)
    child = Genome(
        files={**genome.files, path: content.rstrip() + "\n\n" + section + "\n"},
        generation=genome.generation + 1,
        parent_ids=[genome.id],
        meta={**genome.meta},
    )
    return child, RewriteTrace(rule.name, f"{path}+{section.splitlines()[0][3:]}", "applied"), \
        _estimate_tokens(prompt + out)


def op_prune(genome: Genome, provider: MutatorProvider, rng: random.Random,
             rule: ProductionRule) -> tuple[Genome, RewriteTrace, int]:
    symbols = split_symbols(genome.files)
    if not symbols:
        return genome, RewriteTrace(rule.name, "", "skipped", "no symbols"), 0
    symbol = max(symbols, key=lambda s: len(s.content))
    if len(symbol.content) < 200:  # 太短不值得剪枝
        return genome, RewriteTrace(rule.name, symbol.name, "skipped", "too short"), 0
    prompt = rule.prompt_template.format(name=symbol.name, path=symbol.path, content=symbol.content)
    out = provider.complete("mutator", prompt, system=_MUTATOR_SYSTEM, cache=False)
    new_content = out.strip()
    if not new_content or len(new_content) >= len(symbol.content):
        return genome, RewriteTrace(rule.name, symbol.name, "skipped", "no shrink"), \
            _estimate_tokens(prompt)
    from rsi.grammar.symbols import replace_symbol

    new_files = replace_symbol({p: c for p, c in genome.files.items()}, symbol, new_content)
    child = Genome(
        files=new_files,
        generation=genome.generation + 1,
        parent_ids=[genome.id],
        meta={**genome.meta},
    )
    return child, RewriteTrace(rule.name, symbol.name, "applied"), _estimate_tokens(prompt + out)


def op_parameterize(genome: Genome, provider: MutatorProvider, rng: random.Random,
                    rule: ProductionRule) -> tuple[Genome, RewriteTrace, int]:
    symbol = _pick_symbol(genome, rng)
    if symbol is None:
        return genome, RewriteTrace(rule.name, "", "skipped", "no symbols"), 0
    numbers = _NUM_TOKEN.findall(symbol.content)
    if not numbers:
        return genome, RewriteTrace(rule.name, symbol.name, "skipped", "no numbers"), 0
    prompt = rule.prompt_template.format(name=symbol.name, path=symbol.path, content=symbol.content)
    result = provider.complete_json("mutator", prompt, system=_MUTATOR_SYSTEM, cache=False)
    changes: dict[str, str] = {}
    if isinstance(result, dict):
        raw = result.get("changes", {})
        if isinstance(raw, dict):
            changes = {str(k): str(v) for k, v in raw.items()}
    # 安全约束：新值必须在原值 ±30% 内
    applied: dict[str, str] = {}
    for old, new in changes.items():
        try:
            ratio = float(new) / float(old)
        except (ValueError, ZeroDivisionError):
            continue
        if 0.7 <= ratio <= 1.3 and old in symbol.content:
            applied[old] = new
    if not applied:
        return genome, RewriteTrace(rule.name, symbol.name, "skipped", "no valid change"), \
            _estimate_tokens(prompt)
    new_content = symbol.content
    for old, new in applied.items():
        new_content = new_content.replace(old, new, 1)
    from rsi.grammar.symbols import replace_symbol

    new_files = replace_symbol({p: c for p, c in genome.files.items()}, symbol, new_content)
    child = Genome(
        files=new_files,
        generation=genome.generation + 1,
        parent_ids=[genome.id],
        meta={**genome.meta},
    )
    return child, RewriteTrace(rule.name, symbol.name, "applied", f"changes={applied}"), \
        _estimate_tokens(prompt)


def op_rewrite_code(genome: Genome, provider: MutatorProvider, rng: random.Random,
                    rule: ProductionRule) -> tuple[Genome, RewriteTrace, int]:
    """M9 代码级演化：文件级重写 STRATEGIES/*.py 策略插件。

    安全边界：只触碰白名单内的策略文件（gate L0 拦截越界），
    产物必须通过 L2.5 frozen 规格自检（沙盒）才能入库。
    """
    strategy_paths = sorted(
        p for p in genome.files if p.startswith("STRATEGIES/") and p.endswith(".py")
    )
    if not strategy_paths:
        return genome, RewriteTrace(rule.name, "", "skipped", "no strategy files"), 0
    path = rng.choice(strategy_paths)
    content = genome.files[path]
    prompt = rule.prompt_template.format(path=path, content=content)
    out = provider.complete("mutator", prompt, system=_MUTATOR_SYSTEM, cache=False)
    new_src = extract_code_block(out) if "```" in out else out.strip()
    if not new_src or new_src == content:
        return genome, RewriteTrace(rule.name, path, "skipped", "no change"), _estimate_tokens(prompt)
    # 基本卫生：必须能 compile 且定义对应入口（进一步规格验证由 L2.5 沙盒把关）
    from rsi.decompose.strategy_spec import build_strategy_check_script, strategy_entry
    from rsi.verify.sandbox import run_script

    try:
        compile(new_src, path, "exec")
    except SyntaxError as exc:
        return genome, RewriteTrace(rule.name, path, "skipped", f"syntax error: {exc.msg}"), \
            _estimate_tokens(prompt)
    entry = strategy_entry(path)
    if entry and f"def {entry}" not in new_src:
        return genome, RewriteTrace(rule.name, path, "skipped", f"entry fn missing: {entry}"), \
            _estimate_tokens(prompt)

    # M11 提交前自检 + 错误反馈修复循环：规格失败时把断言错误喂回 LLM 重试一次
    # （论文 "small steps need fresh evidence"——规格错误信息就是新证据）
    tokens = _estimate_tokens(prompt + out)
    check = run_script(build_strategy_check_script(path, new_src), timeout=30)
    spec_ok = check.exit_code == 0 and "ALL_PASS" in check.stdout
    if not spec_ok:
        err_tail = (check.stderr.strip() or check.stdout.strip())[-400:]
        repair_prompt = (
            prompt
            + "\n\n你上一次给出的实现未通过规格自检，失败信息（截取）：\n"
            + err_tail
            + "\n\n请修复问题后重新给出完整源码（仍然只返回完整 Python 源码）。"
        )
        out2 = provider.complete("mutator", repair_prompt, system=_MUTATOR_SYSTEM, cache=False)
        new_src2 = extract_code_block(out2) if "```" in out2 else out2.strip()
        tokens += _estimate_tokens(repair_prompt + out2)
        if new_src2 and new_src2 != new_src and "def" in new_src2:
            try:
                compile(new_src2, path, "exec")
            except SyntaxError:
                new_src2 = ""
            if new_src2:
                check2 = run_script(build_strategy_check_script(path, new_src2), timeout=30)
                if check2.exit_code == 0 and "ALL_PASS" in check2.stdout:
                    new_src, spec_ok = new_src2, True
    if not spec_ok:
        return genome, RewriteTrace(rule.name, path, "skipped", "spec check failed (1 repair)"), tokens

    child = Genome(
        files={**genome.files, path: new_src + "\n"},
        generation=genome.generation + 1,
        parent_ids=[genome.id],
        meta={**genome.meta},
    )
    return child, RewriteTrace(rule.name, path, "applied", detail="spec-checked"), tokens


_OPERATORS = {
    "mutate": op_mutate,
    "expand": op_expand,
    "prune": op_prune,
    "parameterize": op_parameterize,
    "rewrite_code": op_rewrite_code,
}


def op_splice(a: Genome, b: Genome, rng: random.Random | None = None) -> Genome:
    """交叉：M2 采用确定性"按节并集"启发式（LLM 智能合并留到 M3）。

    对共同路径：a 的全部节保留，追加 b 中独有的节（按节名去重）；
    对独有路径：直接并入。
    """
    from rsi.grammar.symbols import _md_sections

    merged: dict[str, str] = {**b.files}
    for path, a_content in a.files.items():
        if path not in b.files:
            merged[path] = a_content
            continue
        b_content = b.files[path]
        a_names = {name for name, _, _ in _md_sections(a_content) if name}
        extra: list[str] = []
        for name, start, end in _md_sections(b_content):
            if name and name not in a_names:
                seg = "\n".join(b_content.splitlines()[start : end + 1]).strip()
                if seg:
                    extra.append(seg)
        if extra:
            merged[path] = a_content.rstrip() + "\n\n" + "\n\n".join(extra) + "\n"
        else:
            merged[path] = a_content
    return Genome(
        files=merged,
        generation=max(a.generation, b.generation) + 1,
        parent_ids=[a.id, b.id],
        meta={"operator": "splice"},
    )

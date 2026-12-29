"""M21：genome → Claude Code 部署器——"运行时解耦"承诺的落地验证。

映射:
  AGENT_PROMPT.md   → CLAUDE.md 追加块（幂等，标记包裹）
  SKILLS/*.md       → .claude/skills/<name>/SKILL.md（YAML frontmatter: name/description）
  STRATEGIES/*.py   → .claude/skills/strategies/scripts/<name>.py（Claude 经 Bash 调用）

幂等性：重复部署覆盖自身生成的块（按标记识别），不污染用户手写内容。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

BEGIN_MARK = "<!-- rsi:genome:begin -->"
END_MARK = "<!-- rsi:genome:end -->"


@dataclass(frozen=True)
class DeployReport:
    skills_written: list[str]
    strategies_written: list[str]
    claude_md_updated: bool


def _frontmatter(name: str, description: str) -> str:
    return f"---\nname: {name}\ndescription: {description}\n---\n"


def _default_description(text: str, skill_name: str) -> str:
    """从 skill 正文首段提取 description（触发依据），缺省回退。"""
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:120]
    return f"{skill_name} 演化技能（rsi genome 产出）"


class ClaudeCodeDeployer:
    """把 genome 部署为 Claude Code 的原生格式（skills + CLAUDE.md）。"""

    def __init__(self, genome: Any, project_root: str | Path = "."):
        self._genome = genome
        self._root = Path(project_root)

    def deploy(self) -> DeployReport:
        skills: list[str] = []
        strategies: list[str] = []

        # SKILLS/*.md → .claude/skills/<name>/SKILL.md
        for rel_path, content in sorted(self._genome.files.items()):
            if not rel_path.startswith("SKILLS/") or not rel_path.endswith(".md"):
                continue
            name = Path(rel_path).stem.lower()
            skill_dir = self._root / ".claude" / "skills" / name
            skill_dir.mkdir(parents=True, exist_ok=True)
            desc = _default_description(content, name)
            (skill_dir / "SKILL.md").write_text(
                _frontmatter(name, desc) + content, encoding="utf-8"
            )
            skills.append(name)

        # STRATEGIES/*.py → .claude/skills/strategies/scripts/（Claude 经 Bash 调用）
        for rel_path, content in sorted(self._genome.files.items()):
            if not rel_path.startswith("STRATEGIES/") or not rel_path.endswith(".py"):
                continue
            scripts_dir = self._root / ".claude" / "skills" / "strategies" / "scripts"
            scripts_dir.mkdir(parents=True, exist_ok=True)
            (scripts_dir / Path(rel_path).name).write_text(content, encoding="utf-8")
            strategies.append(Path(rel_path).name)

        # STRATEGIES 说明 SKILL.md（引用脚本，Claude 知道如何调用）
        if strategies:
            script_names = ", ".join(f"`scripts/{s}`" for s in strategies)
            skill_dir = self._root / ".claude" / "skills" / "strategies"
            usage = (
                "---\nname: strategies\ndescription: "
                "rsi 演化产出的可执行策略代码——需要方案压缩/分解提示等操作时按脚本注释调用\n---\n"
                f"# 演化策略脚本\n\n可用脚本: {script_names}\n"
                "用法: 用 Bash 工具执行 `python .claude/skills/strategies/scripts/<脚本> <输入文件>`，"
                "各脚本头注释说明输入输出约定。\n"
            )
            (skill_dir / "SKILL.md").write_text(usage, encoding="utf-8")

        # AGENT_PROMPT.md → CLAUDE.md 追加块（幂等）
        claude_md_updated = False
        prompt = self._genome.files.get("AGENT_PROMPT.md")
        if prompt:
            claude_md_updated = self._upsert_claude_md(prompt)

        return DeployReport(skills, strategies, claude_md_updated)

    def _upsert_claude_md(self, prompt: str) -> bool:
        claude_md = self._root / "CLAUDE.md"
        existing = claude_md.read_text(encoding="utf-8") if claude_md.exists() else ""
        block = f"{BEGIN_MARK}\n{prompt.strip()}\n{END_MARK}"
        # 幂等：替换旧块（保留用户手写内容）
        pattern = re.compile(re.escape(BEGIN_MARK) + r".*?" + re.escape(END_MARK), re.DOTALL)
        if pattern.search(existing):
            new_text = pattern.sub(block, existing)
        elif existing.strip():
            new_text = existing.rstrip() + "\n\n" + block + "\n"
        else:
            new_text = block + "\n"
        if new_text != existing:
            claude_md.write_text(new_text, encoding="utf-8")
            return True
        return False

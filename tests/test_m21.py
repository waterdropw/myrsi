"""M21 单测：Claude Code 部署器 + 观测飞轮分桶（回流桥）。"""

from __future__ import annotations

import json
from pathlib import Path

from rsi.core.genome import Genome
from rsi.deploy.claude_code import BEGIN_MARK, END_MARK, ClaudeCodeDeployer
from rsi.verify.observed import ObservedFlywheel, TranscriptImporter


def _genome() -> Genome:
    return Genome(
        files={
            "AGENT_PROMPT.md": "# 角色\n你是 rsi 演化产出的编码助手。",
            "SKILLS/CODING.md": "# 编码策略\n优先分解后实现，方案先压缩再输出。",
            "SKILLS/PYTHON.md": "# Python 规范\n类型注解齐全。",
            "STRATEGIES/compress.py": "def compress_solution(s, m=400):\n    return s[:m]\n",
        },
        generation=3,
        meta={"source": "test"},
    )


# ---------- 部署器 ----------


def test_deploy_writes_claude_code_format(tmp_path: Path) -> None:
    report = ClaudeCodeDeployer(_genome(), project_root=tmp_path).deploy()
    assert sorted(report.skills_written) == ["coding", "python"]
    assert report.strategies_written == ["compress.py"]
    assert report.claude_md_updated

    # SKILL.md 带 frontmatter，正文保留
    skill = (tmp_path / ".claude/skills/coding/SKILL.md").read_text(encoding="utf-8")
    assert skill.startswith("---\nname: coding\ndescription:")
    assert "编码策略" in skill

    # 策略脚本落位 + 说明 SKILL.md
    script = tmp_path / ".claude/skills/strategies/scripts/compress.py"
    assert script.exists()
    usage = (tmp_path / ".claude/skills/strategies/SKILL.md").read_text(encoding="utf-8")
    assert "scripts/compress.py" in usage

    # CLAUDE.md 含标记块
    claude_md = (tmp_path / "CLAUDE.md").read_text(encoding="utf-8")
    assert BEGIN_MARK in claude_md and END_MARK in claude_md
    assert "rsi 演化产出" in claude_md


def test_deploy_idempotent_preserves_user_content(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "CLAUDE.md").write_text("# 用户手写规则\n不要删除我。\n", encoding="utf-8")
    deployer = ClaudeCodeDeployer(_genome(), project_root=root)
    deployer.deploy()
    deployer.deploy()  # 二次部署幂等
    claude_md = (root / "CLAUDE.md").read_text(encoding="utf-8")
    assert "不要删除我。" in claude_md  # 用户内容保留
    assert claude_md.count(BEGIN_MARK) == 1  # 块不重复


# ---------- 观测飞轮 ----------


def test_observed_forced_unverified(tmp_path: Path) -> None:
    """防污染核心：观测样本强制 verified=False + bucket=observed。"""
    fw = ObservedFlywheel(output_dir=tmp_path)
    fw.add_observed([{"source": "claude_code", "prompt": "p", "solution": "s", "verified": True}])
    sample = fw.load()[0]
    assert sample["verified"] is False  # 强制改写
    assert sample["bucket"] == "observed"


def test_observed_separate_from_main_flywheel(tmp_path: Path) -> None:
    """物理隔离：观测分桶文件与主轨迹库文件名不同（observed_* vs trajectories_*）。"""
    fw = ObservedFlywheel(output_dir=tmp_path)
    fw.add_observed([{"source": "claude_code", "prompt": "p", "solution": "s"}])
    files = [f.name for f in tmp_path.iterdir()]
    assert any(f.startswith("observed_") for f in files)
    assert not any(f.startswith("trajectories_") for f in files)


def test_transcript_importer_parses_pairs(tmp_path: Path) -> None:
    transcript = tmp_path / "session.jsonl"
    records = [
        {"type": "user", "message": {"content": "写一个加法函数"}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "def add(a, b):\n    return a + b"}]}},
        {"type": "user", "message": {"content": "再写一个乘法"}},
        {"type": "assistant", "message": {"content": "def mul(a, b):\n    return a * b"}},
        {"type": "summary", "message": {"content": "非会话行跳过"}},
        "坏行不崩",
    ]
    transcript.write_text("\n".join(json.dumps(r) if isinstance(r, dict) else r for r in records), encoding="utf-8")
    samples = TranscriptImporter().parse(transcript)
    assert len(samples) == 2  # 两组 user/assistant 对
    assert samples[0]["prompt"] == "写一个加法函数"
    assert "add" in samples[0]["solution"]
    assert samples[0]["source"] == "claude_code"
    assert samples[1]["solution"].startswith("def mul")

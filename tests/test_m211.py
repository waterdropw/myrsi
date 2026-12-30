"""M21.1 单测：observed 轨迹经验蒸馏。"""

from __future__ import annotations

import json

from rsi.verify.transcript_distill import (
    build_skill_markdown,
    cluster_by_project,
    dedup_candidates,
    distill_project,
    distill_transcripts,
    load_observed_samples,
)


def _fake_provider(response: dict):
    class _P:
        def complete_json(self, role, prompt, system=None, **kw):
            return response

    return _P()


def _samples(project: str, n: int) -> list[dict]:
    return [
        {
            "source": "claude_code",
            "project": project,
            "prompt": f"修复项目 {project} 的任务 {i}",
            "solution": "修改了模块 x 的逻辑，通过测试。",
        }
        for i in range(n)
    ]


def test_cluster_by_project() -> None:
    groups = cluster_by_project(_samples("proj_a", 3) + _samples("proj_b", 2))
    assert set(groups) == {"proj_a", "proj_b"}
    assert len(groups["proj_a"]) == 3


def test_distill_project_with_fake_provider() -> None:
    fake = _fake_provider(
        {
            "success_patterns": [
                {"topic": "定位 bug", "insight": "先读测试失败输出再改代码"}
            ],
            "antipatterns": ["不要在未运行测试时声称修复完成"],
        }
    )
    r = distill_project(fake, "proj_a", _samples("proj_a", 6))
    assert r is not None
    assert r.project == "proj_a"
    assert r.sample_count == 6
    assert len(r.success_patterns) == 1
    assert len(r.antipatterns) == 1


def test_distill_project_empty_returns_none() -> None:
    assert distill_project(_fake_provider({}), "p", []) is None


def test_dedup_filters_similar_to_existing() -> None:
    r = distill_project(
        _fake_provider(
            {
                "success_patterns": [
                    {"topic": "已有经验", "insight": "压缩策略保留函数签名与 return 行"},
                ],
                "antipatterns": ["新增反模式，与现有不重复"],
            }
        ),
        "proj",
        _samples("proj", 5),
    )
    existing = {"compress.md": "压缩策略的核心是保留函数签名与 return 行，滤除细节。"}
    kept = dedup_candidates([r], existing, threshold=0.5)
    assert kept[0].success_patterns == []  # 与现有 SKILLS 高度重叠 → 丢弃
    assert kept[0].antipatterns  # 反模式不受 SKILLS 去重影响


def test_distill_transcripts_pipeline(tmp_path) -> None:
    """端到端：observed 目录 → 聚类 → 蒸馏 → 去重。"""
    d = tmp_path / "observed_20261230.jsonl"
    rows = _samples("proj_x", 6) + _samples("proj_y", 2)  # proj_y 样本不足 → 跳过
    d.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    fake = _fake_provider({"success_patterns": [{"topic": "t", "insight": "i"}], "antipatterns": []})
    results = distill_transcripts(fake, tmp_path, existing_skills={}, min_group=5)
    assert len(results) == 1  # proj_y 被最小样本数过滤
    assert results[0].project == "proj_x"


def test_build_skill_markdown_has_both_sections() -> None:
    from rsi.verify.transcript_distill import DistillResult

    md = build_skill_markdown(
        DistillResult(
            project="p",
            success_patterns=[{"topic": "t", "insight": "i"}],
            antipatterns=["a"],
            sample_count=6,
        )
    )
    assert "成功模式" in md and "反模式" in md
    assert "未经验门" in md  # 诚实标注弱标签来源


def test_load_observed_samples(tmp_path) -> None:
    d = tmp_path / "observed_1.jsonl"
    d.write_text(json.dumps(_samples("p", 2)[0]) + "\n{bad json}\n", encoding="utf-8")
    samples = load_observed_samples(tmp_path)
    assert len(samples) == 1  # 坏行跳过

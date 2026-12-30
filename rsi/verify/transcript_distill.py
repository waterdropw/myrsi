"""M21.1: transcript 经验蒸馏——observed 轨迹 → SKILLS/CLAUDE.md 增量候选。

回流闭环的外层收口：CC 真实使用轨迹（observed 弱标签）→ 经验提炼 →
SKILLS 成功模式 + CLAUDE.md 反模式候选 → 演化循环适应度检验兜底（不回退才留）。

诚实约束: observed 是统计经验非验证事实——蒸馏产物的质量由演化循环检验，
蒸馏过程本身只做去噪（聚类/去重/LLM 自评）。
"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_DISTILL_SYSTEM = (
    "你是经验蒸馏器。输入是某项目中 Claude Code 真实使用轨迹的 (任务, 响应) 对，"
    "请提炼可复用的工程经验。只输出 JSON。"
)

_DISTILL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "success_patterns": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "经验主题（短短语）"},
                    "insight": {"type": "string", "description": "可复用的具体经验（含如何做的细节）"},
                },
                "required": ["topic", "insight"],
            },
        },
        "antipatterns": {
            "type": "array",
            "items": {"type": "string", "description": "应该避免的做法/常见坑（具体可执行）"},
        },
    },
    "required": ["success_patterns", "antipatterns"],
}


@dataclass
class DistillResult:
    """单个项目的蒸馏产出。"""

    project: str
    success_patterns: list[dict[str, str]] = field(default_factory=list)
    antipatterns: list[str] = field(default_factory=list)
    sample_count: int = 0


def cluster_by_project(samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """按来源项目聚类观测样本。"""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        groups[s.get("project") or "unknown"].append(s)
    return dict(groups)


def _normalize_distill(out: dict) -> tuple[list[dict[str, str]], list[str]]:
    """宽容解析蒸馏输出——不同模型字段名不同（tools 约束未必生效）。"""
    patterns = out.get("success_patterns") or out.get("experiences") or []
    norm: list[dict[str, str]] = []
    for p in patterns:
        if isinstance(p, dict):
            norm.append(
                {
                    "topic": str(p.get("topic") or p.get("title") or ""),
                    "insight": str(p.get("insight") or p.get("detail") or ""),
                }
            )
        else:
            norm.append({"topic": "", "insight": str(p)})
    antis = out.get("antipatterns") or out.get("anti_patterns") or []
    return norm, [str(a) for a in antis]


def distill_project(
    provider: Any,
    project: str,
    samples: list[dict[str, Any]],
    max_pairs: int = 8,
    pair_chars: int = 250,
    model: str | None = None,
) -> DistillResult | None:
    """对单项目样本做 LLM 经验提炼（样本不足返回 None）。"""
    if len(samples) < 1:
        return None
    pairs = []
    for s in samples[:max_pairs]:
        p = str(s.get("prompt", ""))[:pair_chars]
        a = str(s.get("solution", ""))[:pair_chars]
        if p and a:
            pairs.append(f"任务: {p}\n响应: {a}")
    if not pairs:
        return None
    prompt = (
        f"以下是项目 {project} 的 {len(pairs)} 条真实使用轨迹（截取）：\n\n"
        + "\n\n".join(pairs)
        + "\n\n请提炼：1) 可复用的成功经验（具体到怎么做）；2) 应避免的反模式。"
        "宁缺毋滥——只提炼轨迹中有明确证据支撑的经验。"
        "输出务必精简：经验条目总计不超过 300 字，无需长篇分析。"
    )
    raw = provider.complete_json(
        "mutator", prompt, system=_DISTILL_SYSTEM, json_schema=_DISTILL_SCHEMA, cache=False, model=model
    )
    patterns, antipatterns = _normalize_distill(raw if isinstance(raw, dict) else {})
    return DistillResult(
        project=project,
        success_patterns=patterns[:6],
        antipatterns=antipatterns[:6],
        sample_count=len(samples),
    )


def _token_overlap(a: str, b: str) -> float:
    r"""粗粒度 token 重叠率（jaccard），用于候选与现有 SKILLS 的相似度过滤。

    中文无空格分隔 → CJK 字符单独成 token；拉丁词按 \w+ 切分。
    """
    def _tokens(text: str) -> set[str]:
        tokens = set()
        for word in re.findall(r"[A-Za-z0-9]+|[\u4e00-\u9fff]", text.lower()):
            tokens.add(word)
        return tokens

    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def dedup_candidates(
    results: list[DistillResult],
    existing_skills: dict[str, str],
    threshold: float = 0.55,
) -> list[DistillResult]:
    """过滤与现有 SKILLS 高度重叠的经验（jaccard > threshold 丢弃）。"""
    kept = []
    for r in results:
        patterns = []
        for p in r.success_patterns:
            text = f"{p.get('topic', '')} {p.get('insight', '')}"
            dup = any(
                _token_overlap(text, existing) > threshold
                for existing in existing_skills.values()
            )
            if not dup:
                patterns.append(p)
        kept.append(DistillResult(r.project, patterns, r.antipatterns, r.sample_count))
    return kept


def build_skill_markdown(r: DistillResult) -> str:
    """蒸馏结果 → SKILLS 增量 markdown（deploy-claude-code 会打包进 .claude/skills）。"""
    lines = [f"# 经验蒸馏：{r.project}", "", f"> 来源: {r.sample_count} 条真实使用轨迹（M21.1 观测回流，未经验门）", ""]
    if r.success_patterns:
        lines.append("## 成功模式")
        for p in r.success_patterns:
            lines.append(f"- **{p.get('topic', '')}**: {p.get('insight', '')}")
        lines.append("")
    if r.antipatterns:
        lines.append("## 反模式（CLAUDE.md guidance 候选）")
        for a in r.antipatterns:
            lines.append(f"- 避免重复踩坑：{a}")
        lines.append("")
    return "\n".join(lines)


def load_observed_samples(samples_dir: str | Path) -> list[dict[str, Any]]:
    """读取全部 observed 分桶文件。"""
    samples = []
    for p in sorted(Path(samples_dir).glob("observed_*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return samples


def distill_transcripts(
    provider: Any,
    samples_dir: str | Path,
    existing_skills: dict[str, str] | None = None,
    min_group: int = 5,
    max_groups: int = 8,
    concurrent: bool = True,
) -> list[DistillResult]:
    """完整蒸馏管线：加载 → 聚类 → 过滤小样本 → 多模型并行提炼 → 去重。

    M21.1: concurrent=True 时各项目分配队列中不同模型并行调用——
    单模型 RPM 限流不再成为瓶颈（每模型仅 1 请求）。
    """
    samples = load_observed_samples(samples_dir)
    groups = cluster_by_project(samples)
    big = sorted(
        ((proj, ss) for proj, ss in groups.items() if len(ss) >= min_group),
        key=lambda kv: -len(kv[1]),
    )[:max_groups]
    existing = existing_skills or {}
    results = []
    queue = []
    cfg = getattr(provider, "config", None)
    if cfg is not None:
        queue = list(getattr(cfg, "model_queue", []) or [])

    def _run(proj: str, ss: list[dict[str, Any]], model: str | None) -> DistillResult | None:
        print(f"[distill] {proj}: {len(ss)} 样本 → 模型 {model or 'role默认'} 并行提炼中...", flush=True)
        try:
            return distill_project(provider, proj, ss, model=model)
        except Exception as exc:  # noqa: BLE001
            print(f"[distill] {proj}: 失败跳过 ({str(exc)[:100]})", flush=True)
            return None

    if concurrent and len(big) > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # M21.1 实测: 网关限并发 ~3（6 并发全败 unreachable）——分批 3 并发 +
        # 批间间隔；失败项目冷却 60s 后重试一轮
        pending = [(proj, ss, queue[i % len(queue)] if queue else None) for i, (proj, ss) in enumerate(big)]
        done: list[DistillResult] = []
        for round_no in range(2):
            batch_size = 3
            for b in range(0, len(pending), batch_size):
                chunk = pending[b : b + batch_size]
                with ThreadPoolExecutor(max_workers=batch_size) as ex:
                    futs = {ex.submit(_run, *item): item[0] for item in chunk}
                    for fut in as_completed(futs):
                        r = fut.result()
                        if r and (r.success_patterns or r.antipatterns):
                            done.append(r)
                if b + batch_size < len(pending):
                    time.sleep(30)
            if done or round_no == 1:
                break
            # 全部失败：冷却后重试一轮
            print("[distill] 首轮全部失败，60s 后重试一轮", flush=True)
            time.sleep(60)
        results = done
    else:
        for proj, ss in big:
            r = _run(proj, ss, None)
            if r and (r.success_patterns or r.antipatterns):
                results.append(r)
    return dedup_candidates(results, existing)

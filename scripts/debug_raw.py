"""抓蒸馏真实 LLM 响应内容（一次性）。"""

from rsi.llm.provider import LLMProvider, load_config
import json
from rsi.verify.transcript_distill import (
    _DISTILL_SYSTEM,
    cluster_by_project,
    load_observed_samples,
)

cfg = load_config()
provider = LLMProvider(cfg, timeout=300.0)
samples = load_observed_samples("runs/trajectories")
groups = cluster_by_project(samples)
proj, ss = sorted(groups.items(), key=lambda kv: -len(kv[1]))[0]
pairs = []
for s in ss[:8]:
    p = str(s.get("prompt", ""))[:250]
    a = str(s.get("solution", ""))[:250]
    if p and a:
        pairs.append(f"任务: {p}\n响应: {a}")
prompt = (
    f"以下是项目 {proj} 的 {len(pairs)} 条真实使用轨迹（截取）：\n\n"
    + "\n\n".join(pairs)
    + "\n\n请提炼：1) 可复用的成功经验（具体到怎么做）；2) 应避免的反模式。"
    "宁缺毋滥——只提炼轨迹中有明确证据支撑的经验。"
    "输出务必精简：经验条目总计不超过 300 字，无需长篇分析。"
)
raw = provider.complete_json("mutator", prompt, system=_DISTILL_SYSTEM, cache=False)
print("=== raw 输出 ===")
print(json.dumps(raw, ensure_ascii=False)[:800] if not isinstance(raw, str) else raw[:800])

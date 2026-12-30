"""模拟真实蒸馏请求定位 400（system + 长样本对）。"""

import httpx

from rsi.llm.provider import load_config
from rsi.verify.mbpp import load_mbpp_tasks  # noqa: F401 占位避免误删
from rsi.verify.observed import ObservedFlywheel  # noqa: F401
from rsi.verify.transcript_distill import (
    _DISTILL_SCHEMA,
    _DISTILL_SYSTEM,
    cluster_by_project,
    load_observed_samples,
)

cfg = load_config()
samples = load_observed_samples("runs/trajectories")
groups = cluster_by_project(samples)
big = sorted(((p, ss) for p, ss in groups.items() if len(ss) >= 20), key=lambda kv: -len(kv[1]))[:1]
print("选定项目:", big[0][0], "样本:", len(big[0][1]))

proj, ss = big[0]
pairs = []
for s in ss[:12]:
    p = str(s.get("prompt", ""))[:400]
    a = str(s.get("solution", ""))[:400]
    if p and a:
        pairs.append(f"任务: {p}\n响应: {a}")
prompt = (
    f"以下是项目 {proj} 的 {len(pairs)} 条真实使用轨迹（截取）：\n\n"
    + "\n\n".join(pairs)
    + "\n\n请提炼：1) 可复用的成功经验（具体到怎么做）；2) 应避免的反模式。"
    "宁缺毋滥——只提炼轨迹中有明确证据支撑的经验。"
)
print("prompt 长度:", len(prompt))

payload = {
    "model": cfg.role_models["mutator"],
    "max_tokens": cfg.max_output_tokens,
    "temperature": cfg.temperature,
    "system": _DISTILL_SYSTEM,
    "messages": [{"role": "user", "content": prompt}],
    "tools": [{"name": "emit", "input_schema": _DISTILL_SCHEMA}],
    "tool_choice": {"type": "tool", "name": "emit"},
}
headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    **cfg.extra_headers,
}
resp = httpx.post(f"{cfg.base_url}/{cfg.messages_path}", json=payload, headers=headers, timeout=120)
print("status:", resp.status_code)
print("body:", resp.text[:300])

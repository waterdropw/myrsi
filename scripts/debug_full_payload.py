"""完整蒸馏 payload 响应时间测试（tools + max_tokens + 真实样本）。"""

import json
import time

import httpx

from rsi.llm.provider import load_config
from rsi.verify.transcript_distill import (
    _DISTILL_SCHEMA,
    _DISTILL_SYSTEM,
    cluster_by_project,
    load_observed_samples,
)

cfg = load_config()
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
    + "\n\n请提炼：1) 可复用的成功经验；2) 应避免的反模式。输出务必精简：经验条目总计不超过 300 字。"
)
headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    **cfg.extra_headers,
}
url = f"{cfg.base_url}/{cfg.messages_path}"

for label, extra in (
    ("小 max_tokens 无 tools", {"max_tokens": 1024}),
    ("16384 无 tools", {"max_tokens": 16384}),
    ("16384 + tools", {"max_tokens": 16384, "tools": [{"name": "emit", "input_schema": _DISTILL_SCHEMA}], "tool_choice": {"type": "tool", "name": "emit"}}),
):
    t0 = time.time()
    try:
        r = httpx.post(
            url,
            headers=headers,
            timeout=90,
            json={
                "model": cfg.role_models["mutator"],
                "max_tokens": extra.get("max_tokens", cfg.max_output_tokens),
                "system": _DISTILL_SYSTEM,
                "messages": [{"role": "user", "content": prompt}],
                **{k: v for k, v in extra.items() if k != "max_tokens"},
            },
        )
        print(f"{label}: {r.status_code} 耗时 {time.time()-t0:.1f}s")
        if r.status_code != 200:
            print("  body:", r.text[:150])
    except Exception as exc:  # noqa: BLE001
        print(f"{label}: 异常 {time.time()-t0:.1f}s {str(exc)[:80]}")

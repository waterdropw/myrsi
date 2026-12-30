"""验证 x-api-key 头是否触发网关 400（一次性）。"""

import json
from pathlib import Path

import httpx

captured = None
for line in Path("runs/trajectories/observed_20261230.jsonl").read_text(encoding="utf-8").splitlines()[:1]:
    captured = json.loads(line)
    break

cfg_path = None
from rsi.llm.provider import load_config

cfg = load_config()
# 从上次捕获的 payload 重建（简化：用最小请求 + x-api-key 对照）
base_headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    **cfg.extra_headers,
}
payload = {
    "model": cfg.role_models["mutator"],
    "max_tokens": 100,
    "messages": [{"role": "user", "content": "say ok"}],
}
url = f"{cfg.base_url}/{cfg.messages_path}"
c = httpx.Client()
r1 = c.post(url, json=payload, headers=base_headers, timeout=60)
print("无 x-api-key:", r1.status_code)
r2 = c.post(url, json=payload, headers={**base_headers, "x-api-key": cfg.auth_token}, timeout=60)
print("带 x-api-key:", r2.status_code)
if r2.status_code != 200:
    print("body:", r2.text[:200])

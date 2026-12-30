"""诊断 complete_json 400：直接重放请求抓响应体（一次性）。"""

import httpx

from rsi.llm.provider import load_config
from rsi.verify.transcript_distill import _DISTILL_SCHEMA

cfg = load_config()
headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    **cfg.extra_headers,
}
payload = {
    "model": cfg.role_models["mutator"],
    "max_tokens": cfg.max_output_tokens,
    "temperature": cfg.temperature,
    "messages": [{"role": "user", "content": "test"}],
    "tools": [
        {
            "name": "emit",
            "input_schema": _DISTILL_SCHEMA,
        }
    ],
    "tool_choice": {"type": "tool", "name": "emit"},
}
url = f"{cfg.base_url}/{cfg.messages_path}"
resp = httpx.post(url, json=payload, headers=headers, timeout=60)
print("status:", resp.status_code)
print("body:", resp.text[:500])

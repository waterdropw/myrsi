"""决定性实验：新 key（genesis 同款）小请求是否响应（一次性）。"""

import time

import httpx

from rsi.llm.provider import load_config

cfg = load_config()
print("auth_token 尾4位:", str(cfg.auth_token)[-4:])
headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    **cfg.extra_headers,
}
t0 = time.time()
try:
    r = httpx.post(
        f"{cfg.base_url}/{cfg.messages_path}",
        headers=headers,
        json={
            "model": cfg.role_models["mutator"],
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "reply ok"}],
        },
        timeout=45,
    )
    print(f"状态: {r.status_code} 耗时 {time.time()-t0:.1f}s")
    if r.status_code != 200:
        print("body:", r.text[:200])
except Exception as exc:  # noqa: BLE001
    print(f"异常 耗时 {time.time()-t0:.1f}s: {str(exc)[:100]}")

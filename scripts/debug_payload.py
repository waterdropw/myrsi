"""捕获 distill_project 的真实 payload 并手动重放（一次性）。"""

import httpx

import rsi.llm.provider as prov
from rsi.llm.provider import LLMProvider, load_config
from rsi.verify.transcript_distill import (
    cluster_by_project,
    distill_project,
    load_observed_samples,
)

captured: dict = {}
orig_post = httpx.Client.post


def patched(self, url, json=None, **kw):
    if "messages" in url and json and "emit" in str(json.get("tools", "")):
        captured["payload"] = json
        captured["url"] = str(self.base_url) + url
        # 返回一个假 200 防止继续走网络（足够捕获）
        raise RuntimeError("CAPTURED")
    return orig_post(self, url, json=json, **kw)


httpx.Client.post = patched  # type: ignore[method-assign]

cfg = load_config()
provider = LLMProvider(cfg)
samples = load_observed_samples("runs/trajectories")
groups = cluster_by_project(samples)
proj, ss = sorted(groups.items(), key=lambda kv: -len(kv[1]))[0]
print("项目:", proj)
try:
    distill_project(provider, proj, ss[:12])
except RuntimeError as exc:
    print("捕获:", str(exc)[:40])
except Exception as exc:  # noqa: BLE001
    print("其它异常:", str(exc)[:120])

if "payload" in captured:
    p = captured["payload"]
    print("payload keys:", sorted(p.keys()))
    print("temperature:", p.get("temperature"), "max_tokens:", p.get("max_tokens"))
    print("model:", p.get("model"))
    print("system 长度:", len(str(p.get("system", ""))))
    # 逐项重放定位：先原样
    headers = {
        "anthropic-version": "2023-06-01",
        "Authorization": f"Bearer {cfg.auth_token}",
        **cfg.extra_headers,
    }
    r = orig_post(httpx.Client(), captured["url"], json=p, headers=headers, timeout=120)
    print("原样重放:", r.status_code)
    if r.status_code != 200:
        print("body:", r.text[:200])
        # 去掉 temperature 再试
        p2 = {k: v for k, v in p.items() if k != "temperature"}
        r2 = orig_post(httpx.Client(), captured["url"], json=p2, headers=headers, timeout=120)
        print("无 temperature 重放:", r2.status_code)

"""M21.1 离线蒸馏：独立 httpx 连接（绕开 provider 连接池），串行逐项目。

背景: provider 的长连接池在网关限流时段被半关闭连接污染，程序内调用
挂死/失败；而每次新建连接的手动请求始终 200。本脚本用干净连接方式
完成蒸馏产出，结果写 runs/distill/（与 provider 版相同的解析/去重逻辑）。
"""

import httpx

from rsi.llm.provider import load_config
from rsi.verify.transcript_distill import (
    _DISTILL_SCHEMA,
    _DISTILL_SYSTEM,
    _normalize_distill,
    build_skill_markdown,
    cluster_by_project,
    dedup_candidates,
    load_observed_samples,
)
from rsi.verify.transcript_distill import DistillResult

cfg = load_config()
headers = {
    "anthropic-version": "2023-06-01",
    "Authorization": f"Bearer {cfg.auth_token}",
    "x-api-key": cfg.auth_token,
    **cfg.extra_headers,
}
url = f"{cfg.base_url}/{cfg.messages_path}"

samples = load_observed_samples("runs/trajectories")
groups = cluster_by_project(samples)
big = sorted(((p, ss) for p, ss in groups.items() if len(ss) >= 20), key=lambda kv: -len(kv[1]))[:6]
print(f"待蒸馏项目: {[p for p, _ in big]}")

results: list[DistillResult] = []
for proj, ss in big:
    pairs = []
    for s in ss[:8]:
        p = str(s.get("prompt", ""))[:250]
        a = str(s.get("solution", ""))[:250]
        if p and a:
            pairs.append(f"任务: {p}\n响应: {a}")
    if not pairs:
        continue
    prompt = (
        f"以下是项目 {proj} 的 {len(pairs)} 条真实使用轨迹（截取）：\n\n"
        + "\n\n".join(pairs)
        + "\n\n请提炼：1) 可复用的成功经验（具体到怎么做）；2) 应避免的反模式。"
        "宁缺毋滥——只提炼轨迹中有明确证据支撑的经验。"
        "输出务必精简：经验条目总计不超过 300 字，无需长篇分析。"
    )
    ok = False
    for attempt in range(3):  # ×2 退避重试: 5s→10s→20s
        try:
            t0 = __import__("time").time()
            r = httpx.post(
                url,
                headers=headers,
                timeout=180,
                json={
                    "model": cfg.role_models["mutator"],
                    "max_tokens": 8192,
                    "system": _DISTILL_SYSTEM,
                    "messages": [{"role": "user", "content": prompt}],
                    "tools": [{"name": "emit", "input_schema": _DISTILL_SCHEMA}],
                    "tool_choice": {"type": "tool", "name": "emit"},
                },
            )
            dt = __import__("time").time() - t0
            if r.status_code == 200:
                data = r.json()
                # tool_use 块或文本中的 JSON
                raw = {}
                for blk in data.get("content", []):
                    if blk.get("type") == "tool_use":
                        raw = blk.get("input", {})
                        break
                    if blk.get("type") == "text" and "{" in blk.get("text", ""):
                        from rsi.llm.provider import _loads_json_strict

                        try:
                            raw = _loads_json_strict(blk["text"])
                            break
                        except Exception:  # noqa: BLE001
                            pass
                patterns, antis = _normalize_distill(raw)
                if patterns or antis:
                    results.append(DistillResult(proj, patterns, antis, len(ss)))
                print(f"[offline] {proj}: 200 {dt:.1f}s → 模式 {len(patterns)} 反模式 {len(antis)}")
                ok = True
                break
            print(f"[offline] {proj}: {r.status_code} {dt:.1f}s attempt={attempt}")
        except Exception as exc:  # noqa: BLE001
            print(f"[offline] {proj}: 异常 {str(exc)[:80]} attempt={attempt}")
        __import__("time").sleep(min(60.0, 5.0 * (2**attempt)))
    if not ok:
        print(f"[offline] {proj}: 3 次尝试均失败")

# 去重（与现有 SKILLS）
existing = {}
from pathlib import Path

for p in Path("axioms/SKILLS").glob("*.md"):
    existing[p.name] = p.read_text(encoding="utf-8")
kept = dedup_candidates(results, existing)

out_dir = Path("runs/distill")
out_dir.mkdir(parents=True, exist_ok=True)
out = out_dir / f"candidates_{__import__('time').strftime('%Y%m%d')}.md"
body = "\n\n---\n\n".join(build_skill_markdown(r) for r in kept)
out.write_text(body, encoding="utf-8")
print(f"== 离线蒸馏完成 ==  项目 {len(kept)} 个，候选写入 {out}")

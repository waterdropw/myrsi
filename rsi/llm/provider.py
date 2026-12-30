"""LLM Provider 抽象层。

迁移自 ~/.claude/settings.json 的配置：
- 网关：内部 LLM 网关（Anthropic 协议兼容端点）
- 模型：deepseek-v4.1-flash[1m]
- 凭据与自定义头统一从 .env / config/llm.yaml 读取

设计要点（见 docs/IMPLEMENTATION_DESIGN.md 3.4 节）：
- 按"角色"取模型：mutator / reviewer / executor / small_fast
- complete(): 纯文本补全
- complete_json(): 带 JSON Schema 约束的补全（变异器产出的标准接口）
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import httpx
import yaml
from dotenv import load_dotenv

from rsi.llm.cache import DiskCache, request_key

_ROLES = ("mutator", "reviewer", "executor", "small_fast")


@dataclass(frozen=True)
class ProviderConfig:
    protocol: str
    base_url: str
    auth_token: str
    extra_headers: dict[str, str]
    messages_path: str
    max_output_tokens: int
    temperature: float
    role_models: dict[str, str]
    model_queue: tuple[str, ...] = ()            # 多模型队列（M11+，failover 轮转）
    model_rpm: dict[str, int] | None = None      # 每模型独立 RPM 上限
    model_tiers: dict[str, tuple[str, ...]] | None = None  # M19.3: 档位 → 模型池（并发轮转分摊）


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _resolve_env(value: str) -> str:
    """解析配置值中的 ${VAR} 引用。"""
    def _sub(m: re.Match[str]) -> str:
        var = m.group(1)
        resolved = os.environ.get(var)
        if resolved is None:
            raise KeyError(f"配置引用的环境变量未设置: {var}（检查 .env 文件）")
        return resolved

    return _ENV_PATTERN.sub(_sub, value)


def _resolve_tiers(raw: dict, roles: dict[str, str]) -> dict[str, tuple[str, ...]]:
    """M19.3: 解析档位 → 模型池（值可为 str 或 list，统一归一化为 tuple）。

    缺失档位从 role/queue 推导（开箱可用）；池内多模型由 complete 的
    round-robin 分摊并发负载，限流时仍有 failover 兜底。
    """
    tiers: dict[str, tuple[str, ...]] = {}
    for key, value in raw.items():
        pool = (value,) if isinstance(value, str) else tuple(str(v) for v in value)
        if pool:
            tiers[str(key)] = pool
    main = tiers.get("main") or (roles.get("executor", ""),)
    tiers.setdefault("main", main)
    tiers.setdefault("light", tiers["main"])
    tiers.setdefault("heavy", tiers["main"])
    return tiers


def load_config(config_path: str | Path = "config/llm.yaml") -> ProviderConfig:
    """加载 .env + llm.yaml 并解析为 ProviderConfig。"""
    # .env 位于项目根（config/ 的上一级）
    env_path = Path(config_path).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path, override=False)

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    prov = raw["provider"]
    headers = {
        key: _resolve_env(str(value)) for key, value in prov.get("extra_headers", {}).items()
    }
    roles = {
        role: str(spec["model"]) for role, spec in raw.get("roles", {}).items() if role in _ROLES
    }
    missing = [r for r in _ROLES if r not in roles]
    if missing:
        raise ValueError(f"config/llm.yaml 缺少角色模型配置: {missing}")

    return ProviderConfig(
        protocol=str(prov.get("protocol", "anthropic")),
        base_url=_resolve_env(str(prov["base_url"])).rstrip("/"),
        auth_token=_resolve_env(str(prov["auth_token"])),
        extra_headers=headers,
        messages_path=str(prov.get("messages_path", "v1/messages")).lstrip("/"),
        max_output_tokens=int(prov.get("max_output_tokens", 8192)),
        temperature=float(prov.get("temperature", 1.0)),
        role_models=roles,
        model_queue=tuple(prov.get("model_queue", []) or []),
        model_rpm={str(k): int(v) for k, v in (prov.get("model_rpm", {}) or {}).items()},
        # M19.3: 档位 → 模型池（round-robin 分摊并发负载；限流时 failover 兑底）
        model_tiers=_resolve_tiers(prov.get("model_tiers", {}) or {}, roles),
    )


class LLMProvider:
    """统一的 LLM 调用入口。

    首期支持 Anthropic 协议（POST {base_url}/{messages_path}）；
    openai 协议路径预留，切换时只需新增分支，上层接口不变。
    """

    def __init__(self, config: ProviderConfig, timeout: float = 60.0):
        if config.protocol != "anthropic":
            raise NotImplementedError(f"暂不支持协议: {config.protocol}（预留 openai 分支）")
        self._config = config
        self._cache = DiskCache()
        self._tier_rr: dict[str, int] = {}          # M19.3: 档位 → round-robin 游标
        self._rr_lock = threading.Lock()
        from rsi.llm.scheduler import ModelScheduler

        self._scheduler = (
            ModelScheduler(
                list(config.model_queue),
                config.model_rpm,
            )
            if config.model_queue
            else None
        )
        self._client = httpx.Client(
            base_url=config.base_url,
            headers={
                "Authorization": f"Bearer {config.auth_token}",
                "x-api-key": config.auth_token,
                "anthropic-version": "2023-06-01",
                **config.extra_headers,
            },
            timeout=timeout,
            # M21.1: keepalive 30s 过期——限流时段网关半关闭的陈旧连接
            # 会残留池中，后续请求复用坏连接挂满 timeout（连坐 unreachable）
            limits=httpx.Limits(max_keepalive_connections=10, keepalive_expiry=30.0),
        )

    @property
    def config(self) -> ProviderConfig:
        return self._config

    RETRYABLE_STATUS: ClassVar[set[int]] = {429, 500, 502, 503, 529}
    MAX_RETRIES: ClassVar[int] = 10
    MAX_BACKOFF_SECONDS: ClassVar[float] = 600.0
    RETRIES_PER_MODEL: ClassVar[int] = 3          # 单模型内短退避重试次数，仍限流则 failover
    FAILOVER_WAIT: ClassVar[float] = 30.0         # 全队列耗尽后的全局等待（秒）

    def _next_rr(self, tier: str, pool_size: int) -> int:
        """M19.3: 档位内 round-robin 游标（线程安全，并发下均匀分摊到池内各模型）。"""
        with self._rr_lock:
            idx = self._tier_rr.get(tier, 0)
            self._tier_rr[tier] = (idx + 1) % pool_size
        return idx

    def _post_messages(
        self, model: str, messages: list[dict[str, str]], cache: bool = True, **overrides: Any
    ) -> dict:
        # 多模型队列（M11+）：按调度器序列 failover 轮转，每模型独立 RPM 限速
        models = self._scheduler.order(model) if self._scheduler else [model]
        last_resp: httpx.Response | None = None
        for round_no in range(3):  # 全队列耗尽后的全局重试轮数
            for m in models:
                payload: dict[str, Any] = {
                    "model": m,
                    "max_tokens": self._config.max_output_tokens,
                    "temperature": self._config.temperature,
                    "messages": messages,
                    **overrides,
                }
                key = request_key(payload)
                if cache and (hit := self._cache.get(key)) is not None:
                    return hit
                for attempt in range(self.RETRIES_PER_MODEL):
                    try:
                        _t0 = time.time()
                        if os.environ.get("RSI_LLM_DEBUG"):
                            print(
                                f"[llm] -> {m} attempt={attempt} chars={sum(len(str(x)) for x in messages)}",
                                file=sys.stderr,
                                flush=True,
                            )
                        resp = self._client.post(self._config.messages_path, json=payload)
                        if os.environ.get("RSI_LLM_DEBUG"):
                            print(
                                f"[llm] <- {m}: {resp.status_code} {time.time() - _t0:.1f}s",
                                file=sys.stderr,
                                flush=True,
                            )
                    except httpx.TimeoutException as exc:
                        # M18：网关挂起（思考模型/网关排队对长 prompt 挂连接）——
                        # 挂起非瞬态，不重试，立即 failover 换下一个模型
                        if os.environ.get("RSI_LLM_DEBUG"):
                            print(
                                f"[llm] TIMEOUT {m} {time.time() - _t0:.0f}s: {str(exc)[:80]}",
                                file=sys.stderr,
                                flush=True,
                            )
                        if self._scheduler:
                            self._scheduler.throttled(m)
                        break
                    last_resp = resp
                    if resp.status_code >= 400 and resp.status_code not in self.RETRYABLE_STATUS:
                        # 诊断输出：网关 4xx 的响应体（拒绝原因）与请求规模
                        print(
                            f"[llm] {resp.status_code} for {m} "
                            f"(msg_chars={sum(len(str(m_)) for m_ in messages)}, "
                            f"tools={len(payload.get('tools', []))}): "
                            f"{resp.text[:200]}",
                            file=sys.stderr,
                        )
                        # M21.1: thinking 模型不兼容 tools 强约束（tool_choice/整个
                        # tools 都拒绝）→ 降级纯文本模式（complete_json 的
                        # _loads_json_strict 解析兜底），同模型重试
                        body = resp.text
                        if "tool_choice" in body or "thinking" in body:
                            payload.pop("tools", None)
                            payload.pop("tool_choice", None)
                            continue
                        # M21.1: "不支持的模型类型" 等 4xx 是模型级问题——
                        # 摘除该模型并 failover 到队列次位（不在本模型重试）
                        if self._scheduler:
                            self._scheduler.throttled(m)
                        break
                    if resp.status_code == 429:
                        # 本模型限流：冷却对齐 TPM/RPM 窗口（分钟级）——
                        # 旧的 max 20s 冷却太短，重试本身把窗口持续打满 → 连坐 429
                        if self._scheduler:
                            self._scheduler.throttled(m)
                        wait = float(resp.headers.get("retry-after", 0) or 0)
                        # 封顶 120s：retry-after 可能返回小时级大值（拖死进程），
                        # TPM 窗口分钟级——120s 冷却足够
                        time.sleep(min(120.0, max(65.0, wait)))
                        break  # 冷却后重排队列（长冷却在本模型内重试无意义）
                    if resp.status_code in self.RETRYABLE_STATUS and attempt < self.RETRIES_PER_MODEL - 1:
                        time.sleep(min(20.0, 3.0 * (2**attempt)))
                        continue
                    resp.raise_for_status()
                    if self._scheduler:
                        self._scheduler.record(m)
                    result = resp.json()
                    # M15：思考模型防护——text 为空（预算被 thinking 吃满）视为该模型
                    # 不胜任本任务，直接 failover 换下一个模型（能力问题非瞬态，不重试）
                    if self._extract_text(result).strip():
                        if cache:
                            self._cache.put(key, result)
                        return result
                    if self._scheduler:
                        self._scheduler.throttled(m)
                    break
            if round_no < 2:
                time.sleep(self.FAILOVER_WAIT)  # 全队列被限流：全局等待后重排
        (last_resp or httpx.Response(500)).raise_for_status()  # pragma: no cover
        raise AssertionError("unreachable")

    @staticmethod
    def _extract_text(response: dict) -> str:
        blocks = response.get("content") or []
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")

    def complete(
        self,
        role: str,
        prompt: str,
        system: str | None = None,
        cache: bool = True,
        **overrides: Any,
    ) -> str:
        """按角色发起一次文本补全。

        cache=True 时相同请求直接复用磁盘缓存（评估类调用）；
        变异类调用应传 cache=False 以保持多样性。
        """
        # M19.3: 档位覆盖优先（tier → 模型池 round-robin 分摊），其次显式 model
        tier = overrides.pop("tier", None)
        explicit_model = overrides.pop("model", None)
        if tier:
            pool = (self._config.model_tiers or {}).get(str(tier))
            if pool:
                model = pool[self._next_rr(str(tier), len(pool))]
            else:
                model = self._config.role_models[role]
        elif explicit_model:
            model = str(explicit_model)
        else:
            model = self._config.role_models[role]
        messages: list[dict[str, str]] = []
        if system:
            # Anthropic 协议中 system 为顶层字段
            overrides.setdefault("system", system)
        messages.append({"role": "user", "content": prompt})
        return self._extract_text(self._post_messages(model, messages, cache=cache, **overrides))

    def complete_json(
        self,
        role: str,
        prompt: str,
        system: str | None = None,
        cache: bool = True,
        model: str | None = None,
        **overrides: Any,
    ) -> Any:
        """带 JSON 约束的补全：变异器产出统一走此接口。

        model: 显式指定模型（M21.1 多模型并行蒸馏——绕开单模型 RPM）。
        优先使用 Anthropic tools 的 input_schema 强约束；模型输出经
        strict JSON 解析，失败时抛出 ValueError（由上层重试）。
        """
        if model:
            overrides["model"] = model
        schema = overrides.pop("json_schema", None)
        if schema:
            tool = {
                "name": "emit",
                "description": "Emit the structured result.",
                "input_schema": schema,
            }
            overrides.setdefault("tools", [tool])
            overrides.setdefault("tool_choice", {"type": "tool", "name": "emit"})
        raw = self.complete(role, prompt, system=system, cache=cache, **overrides)
        if not raw:
            raise ValueError("模型返回空内容")
        return _loads_json_strict(raw)


_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def _loads_json_strict(text: str) -> Any:
    """解析模型输出中的 JSON（容忍 markdown 围栏与前后噪声）。"""
    candidates = [text.strip()]
    candidates += [m.group(1) for m in _JSON_FENCE.finditer(text)]
    # 从首个 { 或 [ 开始截取（容忍前导说明文字）
    for start_char in ("{", "["):
        idx = text.find(start_char)
        if idx >= 0:
            candidates.append(text[idx:])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"无法从模型输出中解析 JSON: {text[:200]!r}")

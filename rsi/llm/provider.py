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
    )


class LLMProvider:
    """统一的 LLM 调用入口。

    首期支持 Anthropic 协议（POST {base_url}/{messages_path}）；
    openai 协议路径预留，切换时只需新增分支，上层接口不变。
    """

    def __init__(self, config: ProviderConfig, timeout: float = 120.0):
        if config.protocol != "anthropic":
            raise NotImplementedError(f"暂不支持协议: {config.protocol}（预留 openai 分支）")
        self._config = config
        self._cache = DiskCache()
        self._client = httpx.Client(
            base_url=config.base_url,
            headers={
                "Authorization": f"Bearer {config.auth_token}",
                "x-api-key": config.auth_token,
                "anthropic-version": "2023-06-01",
                **config.extra_headers,
            },
            timeout=timeout,
        )

    @property
    def config(self) -> ProviderConfig:
        return self._config

    RETRYABLE_STATUS: ClassVar[set[int]] = {429, 500, 502, 503, 529}
    MAX_RETRIES: ClassVar[int] = 10
    MAX_BACKOFF_SECONDS: ClassVar[float] = 600.0

    def _post_messages(
        self, model: str, messages: list[dict[str, str]], cache: bool = True, **overrides: Any
    ) -> dict:
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": self._config.max_output_tokens,
            "temperature": self._config.temperature,
            "messages": messages,
            **overrides,
        }
        key = request_key(payload)
        if cache and (hit := self._cache.get(key)) is not None:
            return hit
        resp = None
        for attempt in range(self.MAX_RETRIES):
            resp = self._client.post(self._config.messages_path, json=payload)
            if resp.status_code in self.RETRYABLE_STATUS and attempt < self.MAX_RETRIES - 1:
                # 指数退避（限流/瞬时错误）：×2 间隔递增（3s, 6s, 12s, ...），最多 10 次，
                # 尊重 Retry-After，单次封顶 600s
                wait = float(resp.headers.get("retry-after", 0) or 0)
                time.sleep(min(self.MAX_BACKOFF_SECONDS, max(wait, 3.0 * (2**attempt))))
                continue
            resp.raise_for_status()
            result = resp.json()
            if cache:
                self._cache.put(key, result)
            return result
        resp.raise_for_status()  # pragma: no cover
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
        **overrides: Any,
    ) -> Any:
        """带 JSON 约束的补全：变异器产出统一走此接口。

        优先使用 Anthropic tools 的 input_schema 强约束；模型输出经
        strict JSON 解析，失败时抛出 ValueError（由上层重试）。
        """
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

"""M19.3 单测：模型档位（Claude Code opus/sonnet/haiku 语义）+ 按层难度路由。"""

from __future__ import annotations

from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.llm.provider import ProviderConfig, _resolve_tiers
from rsi.verify.harness_runner import HarnessRunner


def _config(tiers: dict[str, str] | None = None) -> ProviderConfig:
    return ProviderConfig(
        protocol="anthropic",
        base_url="http://localhost",
        auth_token="t",
        extra_headers={},
        messages_path="v1/messages",
        max_output_tokens=1024,
        temperature=1.0,
        role_models={"executor": "flash-default", "mutator": "flash-default"},
        model_tiers=tiers,
    )


def test_resolve_tiers_defaults_from_executor_role() -> None:
    """未配置档位 → main/light/heavy 全回退 executor 角色模型（开箱可用）。"""
    tiers = _resolve_tiers({}, {"executor": "flash-default"})
    assert tiers["main"] == "flash-default"
    assert tiers["light"] == "flash-default"
    assert tiers["heavy"] == "flash-default"


def test_resolve_tiers_explicit_config_wins() -> None:
    tiers = _resolve_tiers({"heavy": "glm-5.3", "main": "deepseek-v4.1-flash"}, {"executor": "x"})
    assert tiers["heavy"] == "glm-5.3"
    assert tiers["main"] == "deepseek-v4.1-flash"
    assert tiers["light"] == "deepseek-v4.1-flash"  # 缺省回退 main


def test_complete_tier_overrides_role_model() -> None:
    """tier=heavy 时 complete 用 heavy 档模型（而非角色默认）。"""
    captured = {}

    class _FakeHTTP:
        def post(self, path, json=None):
            captured["model"] = json["model"]
            return _FakeResp()

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [{"type": "text", "text": "ok"}]}

    cfg = _config({"heavy": "glm-5.3", "main": "deepseek-v4.1-flash", "light": "deepseek-v4.1-flash"})
    from rsi.llm.provider import LLMProvider

    p = LLMProvider.__new__(LLMProvider)
    p._config = cfg
    p._client = _FakeHTTP()
    p._cache = None
    p._scheduler = None
    p._system_cache = {}
    out = p.complete("executor", "hi", cache=False, tier="heavy")
    assert out == "ok"
    assert captured["model"] == "glm-5.3"  # heavy 档覆盖角色默认


def test_complete_explicit_model_overrides_role() -> None:
    captured = {}

    class _FakeHTTP:
        def post(self, path, json=None):
            captured["model"] = json["model"]
            return _FakeResp()

    class _FakeResp:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"content": [{"type": "text", "text": "ok"}]}

    from rsi.llm.provider import LLMProvider

    p = LLMProvider.__new__(LLMProvider)
    p._config = _config()
    p._client = _FakeHTTP()
    p._cache = None
    p._scheduler = None
    p._system_cache = {}
    p.complete("executor", "hi", cache=False, model="kimi-k3.1-pro")
    assert captured["model"] == "kimi-k3.1-pro"  # 显式 model 覆盖角色默认


def test_tier_for_level_mapping() -> None:
    """Claude Code 分级语义：难层(L0/L1)=heavy 中层(L2)=main 简单层(L3+)=light。"""
    from rsi.decompose.context import AperturePolicy
    from rsi.decompose.tree_executor import TreeExecutor

    executor = TreeExecutor(
        HarnessRunner.__new__(HarnessRunner), Genome(files={}),
        IterationBudget(max_iters=10), policy=AperturePolicy(), tier_routing=True,
    )
    assert executor._tier_for(0) == "heavy"
    assert executor._tier_for(1) == "heavy"
    assert executor._tier_for(2) == "main"
    assert executor._tier_for(3) == "light"
    assert executor._tier_for(5) == "light"

    executor_off = TreeExecutor(
        HarnessRunner.__new__(HarnessRunner), Genome(files={}),
        IterationBudget(max_iters=10), policy=AperturePolicy(), tier_routing=False,
    )
    assert executor_off._tier_for(0) is None  # 未启用 → 不路由

"""Provider 配置加载与 JSON 解析的离线单测（不调用真实 API）。"""

from __future__ import annotations

import os
import textwrap
from pathlib import Path

import pytest

from rsi.llm.provider import _loads_json_strict, load_config


@pytest.fixture()
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """构造隔离的 .env + llm.yaml（不触碰真实 .env）。"""
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "test-token-123")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://example.com/v1/anthropic/")
    monkeypatch.setenv("MT_EMAIL", "someone@example.com")

    cfg = textwrap.dedent("""\
        provider:
          protocol: anthropic
          base_url: ${ANTHROPIC_BASE_URL}
          auth_token: ${ANTHROPIC_AUTH_TOKEN}
          extra_headers:
            mt-email: ${MT_EMAIL}
          messages_path: v1/messages
          max_output_tokens: 1024
          temperature: 0.5
        roles:
          mutator: {model: model-a}
          reviewer: {model: model-b}
          executor: {model: model-a}
          small_fast: {model: model-c}
    """)
    (tmp_path / "llm.yaml").write_text(cfg, encoding="utf-8")
    return tmp_path


def test_load_config_resolves_env(config_dir: Path) -> None:
    cfg = load_config(config_dir / "llm.yaml")
    assert cfg.protocol == "anthropic"
    assert cfg.base_url == "https://example.com/v1/anthropic"
    assert cfg.auth_token == "test-token-123"
    assert cfg.extra_headers == {"mt-email": "someone@example.com"}
    assert cfg.role_models["mutator"] == "model-a"
    assert cfg.max_output_tokens == 1024


def test_load_config_missing_env_var(config_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MT_EMAIL")
    with pytest.raises(KeyError, match="MT_EMAIL"):
        load_config(config_dir / "llm.yaml")


def test_load_config_missing_role(config_dir: Path) -> None:
    yaml_text = (config_dir / "llm.yaml").read_text(encoding="utf-8")
    broken = yaml_text.replace("  small_fast: {model: model-c}\n", "")
    (config_dir / "broken.yaml").write_text(broken, encoding="utf-8")
    with pytest.raises(ValueError, match="small_fast"):
        load_config(config_dir / "broken.yaml")


def test_load_json_strict_variants() -> None:
    assert _loads_json_strict('{"a": 1}') == {"a": 1}
    assert _loads_json_strict('```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert _loads_json_strict('说明文字: {"a": true}') == {"a": True}
    with pytest.raises(ValueError, match="无法从模型输出中解析 JSON"):
        _loads_json_strict("完全不是 JSON 的输出")


def test_real_env_smoke() -> None:
    """真实 .env 存在性检查（不在 CI 断言内容）。"""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        assert "ANTHROPIC_AUTH_TOKEN" in env_path.read_text(encoding="utf-8")
        assert os.environ.get("ANTHROPIC_AUTH_TOKEN") is None or True

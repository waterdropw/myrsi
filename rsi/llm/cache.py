"""LLM 磁盘缓存：相同请求（模型+消息+参数）直接复用响应。

设计（docs/IMPLEMENTATION_DESIGN.md 3.4 成本优化）：
- executor / reviewer 等评估类调用默认开启缓存 → 断点续跑、重复评估零成本
- mutator 变异调用默认跳过缓存（变异需要多样性；同 prompt 缓存会退化成无变异）
- 可用环境变量 RSI_NO_CACHE=1 全局禁用
- 缓存位于项目 `.cache/llm/`，已被 .gitignore 排除需确认
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / ".cache" / "llm"

def is_cache_enabled() -> bool:
    return os.environ.get("RSI_NO_CACHE", "") != "1"


def request_key(payload: dict) -> str:
    """请求指纹：模型 + 消息 + 采样参数的稳定哈希。"""
    digest = hashlib.sha256()
    digest.update(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    return digest.hexdigest()


class DiskCache:
    """极简 JSON 文件缓存（写同 key 并发覆盖无害，读失败视为 miss）。"""

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR):
        self._dir = Path(cache_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def _path(self, key: str) -> Path:
        return self._dir / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not is_cache_enabled():
            return None
        try:
            value = json.loads(self._path(key).read_text(encoding="utf-8"))
            self.hits += 1
            return value
        except (OSError, json.JSONDecodeError):
            self.misses += 1
            return None

    def put(self, key: str, value: dict) -> None:
        if not is_cache_enabled():
            return
        path = self._path(key)
        try:
            # 原子写：避免并发读读到半截 JSON
            fd = tempfile.NamedTemporaryFile(  # noqa: SIM115  需要先命名再 os.replace
                "w", encoding="utf-8", dir=self._dir, delete=False, suffix=".tmp"
            )
            with fd:
                json.dump(value, fd, ensure_ascii=False)
            os.replace(fd.name, path)
        except OSError:
            pass  # 缓存失败不影响主流程

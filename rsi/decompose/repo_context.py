"""M17.2：仓库上下文管理器——真实项目目录探索的缓存层。

- 文件摘要缓存：键 = (相对路径, 内容哈希)——文件未改永不重算（增量编译语义）
- 目录树骨架：递归探索注入"目录结构 + 文件摘要"，超预算自动截断
  （AperturePolicy 孔径机制的仓库级翻版：full=文件全文 / summary=摘要）
- 与 DiskCache 的关系：DiskCache 按"请求"缓存，本模块按"文件状态"缓存——互补

跳过目录：.git / __pycache__ / .venv / node_modules / .cache / runs / axioms
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IGNORED_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", ".cache", ".pytest_cache"}
SUMMARY_MAX_INPUT = 6000  # 单文件摘要的输入截断（字符）


@dataclass(frozen=True)
class FileEntry:
    rel_path: str
    content_hash: str
    size_chars: int


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class RepoContextManager:
    """仓库文件摘要缓存 + 目录骨架生成。"""

    def __init__(
        self,
        provider: Any,
        cache_dir: str | Path = ".cache/repo_context",
        max_chars: int = 4000,
    ):
        self._provider = provider
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._max_chars = max_chars
        self.summarize_calls = 0  # 观测：实际发生的 LLM 摘要调用数

    # ---------- 扫描 ----------

    def scan(self, repo_root: str | Path) -> list[FileEntry]:
        """遍历仓库（跳过忽略目录），返回文本文件清单（相对路径 + 内容哈希）。"""
        root = Path(repo_root)
        entries: list[FileEntry] = []
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in IGNORED_DIRS for part in rel.parts):
                continue
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue  # 二进制/不可读文件跳过
            entries.append(
                FileEntry(rel_path=str(rel), content_hash=content_hash(text), size_chars=len(text))
            )
        return entries

    # ---------- 摘要缓存 ----------

    def _cache_path(self, repo_root: str | Path) -> Path:
        root_hash = content_hash(str(Path(repo_root).resolve()))
        return self._cache_dir / f"{root_hash}.json"

    def _load_cache(self, repo_root: str | Path) -> dict[str, Any]:
        path = self._cache_path(repo_root)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _save_cache(self, repo_root: str | Path, cache: dict[str, Any]) -> None:
        self._cache_path(repo_root).write_text(
            json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def summaries(self, repo_root: str | Path, limit: int | None = None) -> dict[str, str]:
        """获取文件摘要：内容哈希命中缓存复用；未命中 LLM 生成并落盘。

        返回 rel_path -> 摘要。limit 限制处理的文件数（按路径排序取前 N）。
        """
        root = Path(repo_root)
        cache = self._load_cache(repo_root)
        entries = self.scan(repo_root)
        if limit:
            entries = entries[:limit]
        out: dict[str, str] = {}
        dirty = False
        for entry in entries:
            cached = cache.get(entry.rel_path)
            if cached and cached.get("hash") == entry.content_hash and cached.get("summary"):
                out[entry.rel_path] = cached["summary"]  # 文件未改 → 复用
                continue
            # 未命中：读文件 → 截断 → LLM 摘要
            try:
                text = (root / entry.rel_path).read_text(encoding="utf-8")[:SUMMARY_MAX_INPUT]
            except OSError:
                continue
            summary = self._provider.complete(
                "small_fast",
                f"用不超过 3 句话概括以下文件的作用与关键接口（输出纯文本摘要）：\n"
                f"文件: {entry.rel_path}\n```\n{text}\n```",
            ).strip()
            self.summarize_calls += 1
            out[entry.rel_path] = summary
            cache[entry.rel_path] = {"hash": entry.content_hash, "summary": summary, "ts": int(time.time())}
            dirty = True
        if dirty:
            self._save_cache(repo_root, cache)
        return out

    # ---------- 骨架与全文 ----------

    def skeleton(self, repo_root: str | Path, limit: int | None = None) -> str:
        """目录树骨架 + 文件摘要（超预算截断）——递归探索的注入物。"""
        root = Path(repo_root)
        entries = self.scan(repo_root)
        if limit:
            entries = entries[:limit]
        sums = self.summaries(repo_root, limit=limit)
        lines = [f"仓库结构（{root.name}/）:"]
        budget = self._max_chars
        for entry in entries:
            line = f"- {entry.rel_path} ({entry.size_chars}c): {sums.get(entry.rel_path, '')}"
            if len(line) > budget:
                line = line[:budget] + "…(截断)"
            lines.append(line)
            budget -= len(line) + 1
            if budget <= 0:
                lines.append("…(骨架超出上下文预算，已截断)")
                break
        return "\n".join(lines)

    def file_full(self, repo_root: str | Path, rel_path: str) -> str:
        """单文件全文（full 孔径：聚焦探索时用）。"""
        return (Path(repo_root) / rel_path).read_text(encoding="utf-8")

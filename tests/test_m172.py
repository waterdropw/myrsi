"""M17.2 单测：仓库上下文管理器（文件摘要缓存 + 目录骨架 + 增量失效）。"""

from __future__ import annotations

from pathlib import Path

from rsi.decompose.repo_context import IGNORED_DIRS, RepoContextManager


class _CountingProvider:
    """记录摘要调用次数的 fake。"""

    def __init__(self):
        self.calls = 0

    def complete(self, role, prompt, system=None, cache=True, **kw):
        if role == "small_fast":
            self.calls += 1
            return f"摘要#{self.calls}: " + prompt.splitlines()[1][:60]
        return "ok"


def _make_repo(tmp_path: Path) -> Path:
    """构造测试仓库：两个 Python 文件 + 一个忽略目录。"""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("def main():\n    return 42\n", encoding="utf-8")
    (tmp_path / "src" / "util.py").write_text("def helper(x):\n    return x * 2\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("git internal\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "main.cpython.pyc").write_bytes(b"\x00\x01")
    return tmp_path


def test_scan_skips_ignored_dirs(tmp_path: Path) -> None:
    mgr = RepoContextManager(_CountingProvider(), cache_dir=tmp_path / ".cache")
    entries = mgr.scan(_make_repo(tmp_path))
    rels = [e.rel_path for e in entries]
    assert "src/main.py" in rels and "src/util.py" in rels
    assert not any(".git" in r or "__pycache__" in r for r in rels)


def test_second_round_zero_llm_calls(tmp_path: Path) -> None:
    """验收核心：连续两轮探索，第二轮摘要全部命中（零 LLM 调用）。"""
    repo = _make_repo(tmp_path)
    provider = _CountingProvider()
    mgr = RepoContextManager(provider, cache_dir=tmp_path / ".cache")

    first = mgr.summaries(repo)
    assert provider.calls == 2  # 两个文件各一次摘要
    assert "src/main.py" in first

    second = mgr.summaries(repo)
    assert provider.calls == 2  # 第二轮零新增调用
    assert second == first  # 内容一致


def test_modification_recomputes_only_that_file(tmp_path: Path) -> None:
    """增量失效：修改一个文件 → 仅该文件摘要重算。"""
    repo = _make_repo(tmp_path)
    provider = _CountingProvider()
    mgr = RepoContextManager(provider, cache_dir=tmp_path / ".cache")
    mgr.summaries(repo)
    assert provider.calls == 2

    (repo / "src" / "util.py").write_text("def helper(x):\n    return x * 3\n", encoding="utf-8")
    mgr.summaries(repo)
    assert provider.calls == 3  # 仅 util.py 重算（+1）


def test_skeleton_budget_truncation(tmp_path: Path) -> None:
    """骨架超预算自动截断。"""
    repo = _make_repo(tmp_path)
    mgr = RepoContextManager(_CountingProvider(), cache_dir=tmp_path / ".cache", max_chars=80)
    skeleton = mgr.skeleton(repo)
    assert len(skeleton) <= 400  # 预算 80 字符 + 2 行 → 截断发生
    assert "截断" in skeleton


def test_file_full_reads_text(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    mgr = RepoContextManager(_CountingProvider(), cache_dir=tmp_path / ".cache")
    assert "helper" in mgr.file_full(repo, "src/util.py")


def test_ignored_dirs_complete() -> None:
    assert ".git" in IGNORED_DIRS and "__pycache__" in IGNORED_DIRS

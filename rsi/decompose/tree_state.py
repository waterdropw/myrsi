"""M17.1：任务树状态持久化——断点续跑的基础设施。

树 ID = 根任务 prompt 哈希（同一任务的重跑天然续接）。
每个节点验证成功后立即落盘；execute 启动时加载已有状态，
verified=True 的节点跳过重跑——中途中断后恢复只补未完成部分。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_TREES_DIR = Path("runs") / "trees"


def tree_id_for(root_prompt: str) -> str:
    """树 ID：根任务 prompt 的稳定哈希（同任务重跑天然续接）。"""
    return hashlib.sha256(root_prompt.encode("utf-8")).hexdigest()[:16]


class TreeStateStore:
    """分解树节点状态的磁盘存储（JSON，按树 ID 一文件）。"""

    def __init__(self, trees_dir: str | Path = DEFAULT_TREES_DIR):
        self._dir = Path(trees_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    def _path(self, tree_id: str) -> Path:
        return self._dir / f"{tree_id}.json"

    def load(self, tree_id: str) -> dict[str, dict[str, Any]]:
        """加载树的已验证节点状态：task_id -> {solution, verified}。缺失返回空。"""
        path = self._path(tree_id)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}  # 损坏文件视为无状态（宁可重跑不可用脏数据）
        return data.get("nodes", {})

    def save_node(self, tree_id: str, task_id: str, solution: str) -> None:
        """单节点验证成功后立即落盘（断点续跑的粒度单位）。"""
        state = self.load(tree_id)
        state[task_id] = {"solution": solution, "verified": True}
        self._path(tree_id).write_text(
            json.dumps({"nodes": state}, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def verified_count(self, tree_id: str) -> int:
        return sum(1 for v in self.load(tree_id).values() if v.get("verified"))

"""GRPO 数据飞轮：把验证过的成功轨迹沉淀为训练数据（JSONL，frozen 追加）。

数据污染防线：只有 `verified=True`（沙盒实际通过 frozen tests）的样本才允许写入；
解法文本与验证状态同源同批记录，训练侧可按 task_id/level 回溯。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from rsi.decompose.ladder import LadderTree, SubProblem

DEFAULT_TRAJECTORY_DIR = Path("runs") / "trajectories"


class TrajectoryCollector:
    """JSONL 追加式轨迹库（每行一个样本）。"""

    def __init__(self, output_dir: str | Path = DEFAULT_TRAJECTORY_DIR):
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)

    @property
    def latest_path(self) -> Path | None:
        files = sorted(self._dir.glob("*.jsonl"))
        return files[-1] if files else None

    def _path_for_today(self) -> Path:
        return self._dir / f"trajectories_{time.strftime('%Y%m%d')}.jsonl"

    def add_from_tree(
        self,
        tree: LadderTree,
        genome_id: str,
        root_task_id: str,
        path: str | Path | None = None,
    ) -> int:
        """把分解树中全部已验证节点写入轨迹库，返回写入条数。

        M12：附带组级结果标签（root_verified / tree_quality）——论文 7.3：
        组级结果训练优于个体轮次，供外部 GRPO 管线使用组级 reward。
        """
        root = tree.nodes.get(tree.root_id)
        root_verified = bool(root and root.verified)
        total = len(tree.nodes)
        verified_n = sum(1 for n in tree.nodes.values() if n.verified)
        tree_quality = verified_n / total if total else 0.0
        written = 0
        for node in tree.verified_chain():
            sample = self._sample(
                node,
                genome_id=genome_id,
                root_task_id=root_task_id,
                root_verified=root_verified,
                tree_quality=tree_quality,
            )
            self._append(sample, path)
            written += 1
        return written

    def add_sample(self, sample: dict[str, Any], path: str | Path | None = None) -> None:
        if not sample.get("verified"):
            raise ValueError("拒绝写入未验证轨迹（防数据污染）")
        self._append(sample, path)

    def load(self, path: str | Path | None = None) -> list[dict[str, Any]]:
        target = Path(path) if path else self._path_for_today()
        if not target.exists():
            return []
        samples = []
        for line in target.read_text(encoding="utf-8").splitlines():
            if line.strip():
                samples.append(json.loads(line))
        return samples

    # ---------- 内部 ----------

    def _sample(
        self,
        node: SubProblem,
        genome_id: str,
        root_task_id: str,
        root_verified: bool = False,
        tree_quality: float = 0.0,
    ) -> dict[str, Any]:
        return {
            "task_id": node.task_id,
            "root_task_id": root_task_id,
            "level": node.level,
            "prompt": node.task.prompt,
            "test": node.task.test,
            "solution": node.solution,
            "verified": node.verified,
            "genome_id": genome_id,
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "root_verified": root_verified,
            "tree_quality": round(tree_quality, 4),
        }

    def _append(self, sample: dict[str, Any], path: str | Path | None) -> None:
        target = Path(path) if path else self._path_for_today()
        with target.open("a", encoding="utf-8") as f:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")


def distill_skill_text(tree: LadderTree, root_task_id: str) -> str:
    """把成功的分解路径蒸馏为 SKILL 节点文本（用于回流公理库）。"""
    chain = tree.verified_chain()
    if not chain:
        raise ValueError("无可蒸馏的已验证轨迹")
    lines = [f"## 递归分解策略（{root_task_id}）", "", "自底向上求解的难度阶梯：", ""]
    for node in chain:
        preview = node.task.prompt.strip().splitlines()[0][:80] if node.task.prompt.strip() else ""
        lines.append(f"- L{node.level}（{'✅' if node.verified else '❌'}）：{preview}")
    lines += [
        "",
        "经验：先构造难度递减的同构变体，在最简层获得可工作解法，",
        "再把解法作为提示逐层上传验证。复杂任务优先尝试缩小问题规模/放宽约束。",
    ]
    return "\n".join(lines) + "\n"

"""M16：HumanEval hard subset 筛选——解决"L2 回归层恒 1.0 无区分度"问题。

对全量题逐题跑 N 次求解（flash 基线），通过率 < 100% 的题构成 hard subset——
它们才有区分度（能测出退化与改进）。产出 runs/hard_subset.json，
evolve --hard-subset 直接加载该任务集。
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

DEFAULT_SUBSET_PATH = Path("runs") / "hard_subset.json"


def build_hard_subset(
    runner: Any,
    genome: Any,
    tasks: list[Any],
    attempts: int = 2,
    concurrency: int = 4,
    out_path: str | Path = DEFAULT_SUBSET_PATH,
) -> dict[str, Any]:
    """逐题 attempts 次求解，通过率 < 100% 的题入选 hard subset。

    返回报告（含逐题通过率）并落盘，供 evolve --hard-subset 加载。
    """
    # (题, 尝试) 对并行评估
    jobs = [(task, i) for task in tasks for i in range(attempts)]
    pass_counts: dict[str, int] = {t.id: 0 for t in tasks}
    prompts: dict[str, str] = {t.id: t.prompt[:80] for t in tasks}

    def _run(job: tuple[Any, int]) -> tuple[str, bool]:
        task, _ = job
        result = runner.run_task(genome, task)
        return task.id, result.passed

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(_run, job): job for job in jobs}
        for future in as_completed(futures):
            task_id, passed = future.result()
            if passed:
                pass_counts[task_id] += 1

    hard_ids = sorted(tid for tid, n in pass_counts.items() if n < attempts)
    report = {
        "criteria": f"attempts={attempts}, 入选条件: 通过率 < 100%",
        "attempts": attempts,
        "total_tasks": len(tasks),
        "hard_count": len(hard_ids),
        "hard_ids": hard_ids,
        "pass_rates": {tid: pass_counts[tid] / attempts for tid in sorted(pass_counts)},
        "prompts_excerpt": prompts,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    Path(out_path).parent.mkdir(exist_ok=True)
    Path(out_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_hard_subset(path: str | Path = DEFAULT_SUBSET_PATH) -> list[str]:
    """加载 hard subset 的题号列表（文件缺失返回空）。"""
    path = Path(path)
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("hard_ids", [])
    except (json.JSONDecodeError, OSError):
        return []

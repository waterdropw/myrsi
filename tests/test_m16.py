"""M16 单测：hard subset 筛选与加载。"""

from __future__ import annotations

import json

from rsi.verify.hard_subset import build_hard_subset, load_hard_subset
from rsi.verify.tasks import Task


class _FlakyRunner:
    """fail_ids 中的题恒失败，其余恒通过（确定性语义）。"""

    def __init__(self, fail_ids: set[str], fail_rate: float = 1.0):
        self._fail_ids = fail_ids
        self._fail_rate = fail_rate

    def run_task(self, genome, task):
        passed = task.id not in self._fail_ids or self._fail_rate < 1.0
        return type("R", (), {"passed": passed})()


class _EmptyGenome:
    id = "test-genome"


def test_build_hard_subset_selects_flaky_tasks(tmp_path) -> None:
    tasks = [Task(id=f"H{i}", prompt=f"题目 {i}", test="print('ALL_PASS')") for i in range(4)]
    runner = _FlakyRunner(fail_ids={"H1", "H3"})  # H1/H3 恒失败
    out = tmp_path / "subset.json"
    report = build_hard_subset(runner, _EmptyGenome(), tasks, attempts=2, concurrency=2, out_path=out)
    assert report["hard_count"] == 2
    assert sorted(report["hard_ids"]) == ["H1", "H3"]
    assert report["pass_rates"]["H0"] == 1.0
    assert report["pass_rates"]["H1"] == 0.0
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["hard_ids"] == report["hard_ids"]


def test_load_hard_subset_missing_safe(tmp_path) -> None:
    assert load_hard_subset(tmp_path / "nope.json") == []


def test_load_hard_subset_roundtrip(tmp_path) -> None:
    p = tmp_path / "subset.json"
    p.write_text(json.dumps({"hard_ids": ["H1", "H2"]}), encoding="utf-8")
    assert load_hard_subset(p) == ["H1", "H2"]

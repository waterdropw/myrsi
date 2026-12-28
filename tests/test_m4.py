"""M4 单测：HumanEval 适配器 / LLM 磁盘缓存 / 并行评估。"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from rsi.llm.cache import DiskCache, is_cache_enabled, request_key
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.humaneval import load_humaneval_tasks
from rsi.verify.sandbox import run_script

# ---------- HumanEval 适配器 ----------


@pytest.fixture()
def humaneval_jsonl(tmp_path: Path) -> Path:
    raw = [
        {
            "task_id": "HumanEval/0",
            "prompt": "from typing import List\n\n\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n    \"\"\" Check\"\"\"\n",
            "entry_point": "has_close_elements",
            "test": "\n\ndef check(candidate):\n    assert candidate([1.0, 2.0, 3.9, 4.0], 0.3) == True\n",
        },
        {
            "task_id": "HumanEval/1",
            "prompt": "def add(a: int, b: int) -> int:\n    \"\"\" sum \"\"\"\n",
            "entry_point": "add",
            "test": "\n\ndef check(candidate):\n    assert candidate(1, 2) == 3\n",
        },
    ]
    path = tmp_path / "HumanEval.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in raw), encoding="utf-8")
    gz = tmp_path / "HumanEval.jsonl.gz"
    with open(path, "rb") as f_in, gzip.open(gz, "wb") as f_out:
        f_out.write(f_in.read())
    return path


def test_load_humaneval_tasks(humaneval_jsonl: Path) -> None:
    tasks = load_humaneval_tasks(humaneval_jsonl, limit=2)
    assert [t.id for t in tasks] == ["HumanEval/0", "HumanEval/1"]
    # 测试拼接：check(candidate) 注入入口函数
    assert "check(has_close_elements)" in tasks[0].test
    assert "print('ALL_PASS')" in tasks[0].test
    # prompt 包含原始签名并要求补全
    assert "def has_close_elements" in tasks[0].prompt


def test_load_humaneval_limit_offset(humaneval_jsonl: Path) -> None:
    tasks = load_humaneval_tasks(humaneval_jsonl, limit=1, offset=1)
    assert [t.id for t in tasks] == ["HumanEval/1"]


def test_real_humaneval_data_available() -> None:
    """项目内 frozen 数据存在且可加载（跳过友好）。"""
    data = Path(__file__).resolve().parent.parent / "evals" / "humaneval" / "HumanEval.jsonl"
    if not data.exists():
        pytest.skip("HumanEval 数据未下载")
    tasks = load_humaneval_tasks(data, limit=5)
    assert len(tasks) == 5
    assert tasks[0].id == "HumanEval/0"


def test_humaneval_solution_passes_sandbox(humaneval_jsonl: Path) -> None:
    """用 canonical 风格解法验证沙盒协议端到端可用。"""
    tasks = load_humaneval_tasks(humaneval_jsonl, limit=2)
    solutions = {
        "HumanEval/0": (
            "from typing import List\n"
            "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
            "    for i, a in enumerate(numbers):\n"
            "        for j, b in enumerate(numbers):\n"
            "            if i != j and abs(a - b) < threshold:\n"
            "                return True\n"
            "    return False"
        ),
        "HumanEval/1": "def add(a: int, b: int) -> int:\n    return a + b",
    }
    for task in tasks:
        script = f"{solutions[task.id]}\n\n{task.test}\n"
        result = run_script(script, timeout=15)
        assert result.exit_code == 0 and "ALL_PASS" in result.stdout, task.id


# ---------- LLM 磁盘缓存 ----------


def test_request_key_stable_and_sensitive() -> None:
    p1 = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    p2 = {"messages": [{"role": "user", "content": "hi"}], "model": "m"}  # 键序不同
    assert request_key(p1) == request_key(p2)
    assert request_key(p1) != request_key({**p1, "temperature": 0.5})


def test_disk_cache_roundtrip_and_disable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cache = DiskCache(tmp_path)
    cache.put("k1", {"text": "cached"})
    assert cache.get("k1") == {"text": "cached"}
    assert cache.get("missing") is None

    monkeypatch.setenv("RSI_NO_CACHE", "1")
    assert not is_cache_enabled()
    assert cache.get("k1") is None  # 禁用后视为 miss
    cache.put("k2", {"x": 1})
    assert cache.get("k2") is None  # 禁用时也不写

    monkeypatch.delenv("RSI_NO_CACHE")
    assert is_cache_enabled()
    assert cache.get("k1") == {"text": "cached"}  # k1 仍在磁盘


def test_disk_cache_corrupt_file_is_miss(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    (tmp_path / "bad.json").write_text("not json{", encoding="utf-8")
    assert cache.get("bad") is None


# ---------- 并行评估 ----------


class SlowScriptedProvider:
    """带小延迟的脚本化 Provider，用于验证并行真的在并发。"""

    def __init__(self, delay: float = 0.05):
        import time

        self._time = time
        self._delay = delay

    def complete(self, role, prompt, system=None, **kw):
        self._time.sleep(self._delay)
        if "add(" in prompt:
            return "```python\ndef add(a, b):\n    return a + b\n```"
        if "count_vowels" in prompt:
            return "```python\ndef count_vowels(s):\n    return sum(1 for c in s.lower() if c in 'aeiou')\n```"
        raise AssertionError(prompt[:60])


def test_parallel_tasks_preserve_order_and_correctness() -> None:
    from rsi.core.genome import Genome
    from rsi.verify.tasks import Task

    runner = HarnessRunner(SlowScriptedProvider())
    genome = Genome(files={"AGENT_PROMPT.md": "# Agent\n"})
    tasks = [
        Task(id="add", prompt="实现 add(a, b)。", test="assert add(1, 2) == 3"),
        Task(id="count_vowels", prompt="实现 count_vowels(s)。", test="assert count_vowels('a') == 1"),
        Task(id="add2", prompt="实现 add(a, b) again。", test="assert add(2, 2) == 4"),
    ]
    results, score = runner.run_tasks(genome, tasks, concurrency=3)
    assert score == 1.0
    assert [r.task_id for r in results] == ["add", "count_vowels", "add2"]  # 顺序保持
    assert all(r.passed for r in results)


def test_parallel_faster_than_serial() -> None:
    import time as _time

    from rsi.core.genome import Genome
    from rsi.verify.tasks import Task

    runner = HarnessRunner(SlowScriptedProvider(delay=0.1))
    genome = Genome(files={"AGENT_PROMPT.md": "# Agent\n"})
    tasks = [Task(id=f"add{i}", prompt=f"实现 add(a, b) 第{i}题。", test="assert add(1, 2) == 3") for i in range(4)]
    start = _time.monotonic()
    runner.run_tasks(genome, tasks, concurrency=4)
    parallel = _time.monotonic() - start
    start = _time.monotonic()
    runner.run_tasks(genome, tasks, concurrency=1)
    serial = _time.monotonic() - start
    assert parallel < serial * 0.75, f"parallel={parallel:.2f} serial={serial:.2f}"

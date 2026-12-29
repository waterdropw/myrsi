"""多数据集接入单测：MBPP+ / LiveCodeBench / SWE-bench（fixture 驱动，不依赖网络）。"""

from __future__ import annotations

import json

from rsi.verify.livecodebench import load_lcb_tasks
from rsi.verify.mbpp import load_mbpp_tasks
from rsi.verify.swebench import PENDING_TEST, load_swebench_tasks

# ---------- MBPP+ ----------

def _mbpp_fixture(tmp_path) -> str:
    recs = [
        {
            "task_id": 1,
            "text": "写一个函数求两数之和。",
            "code": "def add(a, b):\n    return a + b",
            "test_list": ["assert add(1, 2) == 3", "assert add(-1, 1) == 0"],
        },
        {
            "task_id": 2,
            "text": "写一个函数判断偶数。",
            "code": "def is_even(n):\n    return n % 2 == 0",
            "test_list": ["assert is_even(2) is True", "assert is_even(3) is False"],
        },
    ]
    p = tmp_path / "mbpp.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return str(p)


def test_mbpp_tasks_converted(tmp_path) -> None:
    tasks = load_mbpp_tasks(source_path=_mbpp_fixture(tmp_path))
    assert len(tasks) == 2
    assert tasks[0].id == "MBPP/1"
    # test 含 assert 列表 + ALL_PASS 尾
    assert "assert add(1, 2) == 3" in tasks[0].test
    assert tasks[0].test.rstrip().endswith("print('ALL_PASS')")
    # 沙盒可执行（转换正确性端到端）
    from rsi.verify.sandbox import run_script

    script = f"def add(a, b):\n    return a + b\n\n{tasks[0].test}"
    result = run_script(script, timeout=10)
    assert result.exit_code == 0 and "ALL_PASS" in result.stdout


def test_mbpp_limit_offset(tmp_path) -> None:
    tasks = load_mbpp_tasks(limit=1, offset=1, source_path=_mbpp_fixture(tmp_path))
    assert len(tasks) == 1 and tasks[0].id == "MBPP/2"


# ---------- LiveCodeBench ----------

def _lcb_fixture(tmp_path) -> str:
    recs = [
        {
            "question_id": "q1",
            "question_content": "读入两个整数，输出它们的和。",
            "starter_code": "",
            "test": json.dumps(
                [{"input": "1 2\n", "output": "3"}, {"input": "5 7\n", "output": "12"}]
            ),
        },
        {
            "question_id": "q2",
            "question_content": "实现函数 double(x) 返回两倍值。",
            "starter_code": "def double(x):\n    pass",
            "test": json.dumps([{"input": "", "output": ""}]),
        },
    ]
    p = tmp_path / "lcb.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in recs), encoding="utf-8")
    return str(p)


def test_lcb_bare_script_io_driver(tmp_path) -> None:
    """无签名题：stdin/stdout 驱动脚本端到端（转换正确性）。"""
    tasks = load_lcb_tasks(source_path=_lcb_fixture(tmp_path))
    assert len(tasks) == 2
    assert tasks[0].id == "LCB/q1"
    assert "_run_program" in tasks[0].test

    # 裸脚本端到端需要拼接协议支持 exec(_USER_CODE)，此处验证转换结构
    assert "assert _run_program('1 2\\n') == '3'" in tasks[0].test


def test_lcb_function_mode_end_to_end(tmp_path) -> None:
    """带签名题：函数模式驱动脚本端到端跑通沙盒。"""
    recs = [
        {
            "question_id": "qf",
            "question_content": "实现 double(x)。",
            "starter_code": "def double(x):\n    pass",
            "test": json.dumps([{"input": "2", "output": "4"}]),
        }
    ]
    p = tmp_path / "lcbf.jsonl"
    p.write_text(json.dumps(recs[0]), encoding="utf-8")
    tasks = load_lcb_tasks(source_path=str(p))
    assert tasks[0].id == "LCB/qf"
    from rsi.verify.sandbox import run_script

    solution = "def double(x):\n    return x * 2\n"
    script = f"{solution}\n{tasks[0].test}"
    result = run_script(script, timeout=10)
    assert result.exit_code == 0 and "ALL_PASS" in result.stdout


# ---------- SWE-bench ----------

def _swe_fixture(tmp_path) -> str:
    recs = [
        {
            "instance_id": "django__django-11099",
            "repo": "django/django",
            "problem_statement": "QuerySet.values() 与 values_list() 语义不一致……",
        }
    ]
    p = tmp_path / "swe.jsonl"
    p.write_text(json.dumps(recs[0]), encoding="utf-8")
    return str(p)


def test_swebench_loader_with_pending_placeholder(tmp_path) -> None:
    tasks = load_swebench_tasks(source_path=_swe_fixture(tmp_path))
    assert len(tasks) == 1
    assert tasks[0].id == "SWEBENCH/django__django-11099"
    assert tasks[0].test == PENDING_TEST  # 占位标记——M23 执行器替换
    assert "django/django" in tasks[0].prompt

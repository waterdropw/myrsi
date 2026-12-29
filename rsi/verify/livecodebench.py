"""LiveCodeBench 数据集接入：竞赛级算法题（持续更新、防基准污染）。

- 原始数据: HuggingFace `livecodebench/code_generation`
- 与 HumanEval/MBPP 的关键差异: 测试是 **stdin/stdout 对**（非 assert）——
  需要把 {input, output} 对包装为驱动脚本（多组输入循环喂给程序）
- 转换: Task(prompt=题面, test=驱动脚本)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rsi.verify.tasks import Task


def load_lcb_tasks(
    limit: int | None = None,
    offset: int = 0,
    source_path: str | Path | None = None,
) -> list[Task]:
    """加载 LiveCodeBench 任务（本地 JSONL/JSON 优先，否则 datasets 拉取）。"""
    records = _load_records(source_path)
    tasks: list[Task] = []
    for rec in records[offset:]:
        question = str(rec.get("question_content", "")).strip()
        raw_tests = rec.get("test") or rec.get("input_output") or ""
        pairs = _parse_io_pairs(raw_tests)
        entry = _extract_entry(rec.get("starter_code", ""))
        if not question or not pairs:
            continue
        task_id = f"LCB/{rec.get('question_id', rec.get('id', len(tasks) + offset + 1))}"
        prompt = question
        if entry:
            prompt += f"\n\n函数签名：\n```python\n{entry}\n```"
        test = _build_io_driver(pairs, entry)
        tasks.append(Task(id=task_id, prompt=prompt, test=test))
        if limit and len(tasks) >= limit:
            break
    return tasks


def _parse_io_pairs(raw: Any) -> list[tuple[str, str]]:
    """解析测试对：LCB 的 test 字段是 JSON 字符串 [{'input': .., 'output': ..}]。"""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return []
    pairs = []
    for item in raw if isinstance(raw, list) else []:
        if isinstance(item, dict) and "input" in item and "output" in item:
            pairs.append((str(item["input"]), str(item["output"]).strip()))
    return pairs


def _extract_entry(starter: str) -> str:
    """从 starter_code 提取函数签名（LCB 多数题目带签名）。"""
    for line in starter.splitlines():
        if line.strip().startswith("def "):
            return line.strip()
    return ""


def _arg_literal(line: str) -> str:
    """M22 数据接入: 测试输入行 → Python 字面量参数（int/float/list 优先，失败回退字符串）。"""
    import ast

    try:
        return repr(ast.literal_eval(line))
    except (ValueError, SyntaxError):
        return repr(line)


def _build_io_driver(pairs: list[tuple[str, str]], entry: str) -> str:
    """生成 stdin/stdout 驱动脚本。

    有函数签名 → 程序定义函数，驱动调用并打印返回值；
    无签名 → 程序自身读 stdin（裸脚本），驱动直接对比 stdout。
    """
    if entry:
        func_name = entry.split("(")[0].replace("def ", "").strip()
        calls = []
        for inp, out in pairs:
            args = ", ".join(
                _arg_literal(line) for line in inp.strip().splitlines() if line.strip()
            )
            calls.append(f"assert _run({args}) == {out!r}")
        return (
            "import io, sys\n"
            + "def _run(*args):\n"
            + "    buf = io.StringIO()\n"
            + "    old = sys.stdout\n"
            + "    sys.stdout = buf\n"
            + f"    print({func_name}(*args))\n"
            + "    sys.stdout = old\n"
            + "    return buf.getvalue().strip()\n"
            + "\n"
            + "\n".join(calls)
            + "\nprint('ALL_PASS')\n"
        )
    # 裸脚本模式：把用户程序包进函数，逐输入运行对比 stdout
    cases = []
    for inp, out in pairs:
        cases.append(
            f"assert _run_program({inp!r}) == {out!r}, 'IO 不匹配: {inp!r}'"
        )
    return (
        "import io, sys\n"
        + "def _run_program(stdin_data):\n"
        + "    buf = io.StringIO()\n"
        + "    old_in, old_out = sys.stdin, sys.stdout\n"
        + "    sys.stdin, sys.stdout = io.StringIO(stdin_data), buf\n"
        + "    try:\n"
        + "        exec(_USER_CODE, {})\n"
        + "    finally:\n"
        + "        sys.stdin, sys.stdout = old_in, old_out\n"
        + "    return buf.getvalue().strip()\n"
        + "\n"
        + "\n".join(cases)
        + "\nprint('ALL_PASS')\n"
    )


def _load_records(source_path: str | Path | None) -> list[dict[str, Any]]:
    if source_path:
        path = Path(source_path)
        text = path.read_text(encoding="utf-8")
        if path.suffix == ".jsonl":
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("data", [data])
    try:
        from datasets import load_dataset  # 延迟导入
    except ImportError as exc:
        raise RuntimeError("未安装 datasets 库，且未提供本地 source_path") from exc
    ds = load_dataset("livecodebench/code_generation")["test"]
    return [dict(r) for r in ds]


def _user_code_placeholder() -> str:  # pragma: no cover - 文档用途
    """裸脚本模式下，用户解法需赋值给 _USER_CODE（由 prompt 约定）。

    注意：当前沙盒拼接协议是 solution + test 同模块——裸脚本题目要求
    解法最后一行是 `_USER_CODE = <程序字符串>`，或直接写顶层执行代码。
    prompt 中已包含函数签名约定（LCB 多数带签名，走函数模式）。
    """
    return ""

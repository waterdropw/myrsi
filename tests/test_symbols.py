"""符号切分器单测。"""

from __future__ import annotations

from rsi.grammar.symbols import Symbol, extract_code_block, replace_symbol, split_symbols

MD_DOC = """# 主标题

导语部分。

## 审题

先列三要素。

## 实现策略

简单正确优先。
"""


def test_split_markdown_sections() -> None:
    symbols = split_symbols({"AGENT_PROMPT.md": MD_DOC})
    names = [s.name for s in symbols]
    assert names == ["主标题", "审题", "实现策略"]
    assert all(s.kind == "section" for s in symbols)
    assert "先列三要素" in symbols[1].content
    assert "导语部分" in symbols[0].content  # 标题后的导语归入一级节


def test_split_markdown_without_heading() -> None:
    symbols = split_symbols({"note.md": "没有任何标题的文本"})
    assert len(symbols) == 1 and symbols[0].kind == "file"


def test_split_python_nodes() -> None:
    code = "import math\n\n\ndef solve(x):\n    return x * 2\n\n\nclass Helper:\n    pass\n"
    symbols = split_symbols({"harness.py": code})
    assert [(s.kind, s.name) for s in symbols] == [("node", "solve"), ("node", "Helper")]


def test_replace_markdown_symbol() -> None:
    files = {"AGENT_PROMPT.md": MD_DOC}
    target = split_symbols(files)[1]  # 审题
    new_files = replace_symbol(files, target, "## 审题\n重读三遍任务描述。")
    assert "重读三遍任务描述" in new_files["AGENT_PROMPT.md"]
    assert "先列三要素" not in new_files["AGENT_PROMPT.md"]
    # 其他节不受影响
    assert "简单正确优先" in new_files["AGENT_PROMPT.md"]
    assert "导语部分" in new_files["AGENT_PROMPT.md"]


def test_replace_symbol_identity_roundtrip() -> None:
    files = {"AGENT_PROMPT.md": MD_DOC}
    for symbol in split_symbols(files):
        assert replace_symbol(files, symbol, symbol.content)["AGENT_PROMPT.md"] == MD_DOC


def test_replace_symbol_missing_raises() -> None:
    files = {"AGENT_PROMPT.md": MD_DOC}
    ghost = Symbol("AGENT_PROMPT.md", "section", "不存在", "x")
    try:
        replace_symbol(files, ghost, "y")
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_replace_python_node() -> None:
    code = "def solve(x):\n    return x * 2\n\n\ndef helper():\n    return 1\n"
    files = {"h.py": code}
    solve = split_symbols(files)[0]
    new_files = replace_symbol(files, solve, "def solve(x):\n    return x * 3")
    assert "x * 3" in new_files["h.py"]
    assert "return 1" in new_files["h.py"]  # helper 未受影响


def test_extract_code_block() -> None:
    text = "说明\n```python\ndef f():\n    return 1\n```\n尾注"
    assert extract_code_block(text) == "def f():\n    return 1"
    assert extract_code_block("def g(): pass") == "def g(): pass"

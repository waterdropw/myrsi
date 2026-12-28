"""符号切分器：把 Genome 的文件切分为可演化的"符号"（L-系统的符号串）。

层级（由粗到细，对应多尺度推理，见 docs/IMPLEMENTATION_DESIGN.md 3.1）：
- file    : 无结构可切的整个文件
- section : markdown 标题节（# / ##）
- node    : Python 顶层函数 / 类（基于 AST）

replace_symbol 负责把重写后的符号内容回写到原文件。
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Symbol:
    """一个可演化的符号单元。"""

    path: str          # 所属文件（Genome files 的 key）
    kind: str          # file | section | node
    name: str          # 标题文本 / 函数名 / 文件名
    content: str       # 符号全文（回写时整体替换）


_MD_HEADING = re.compile(r"^(#{1,2})\s+(.+?)\s*$")
_MD_FENCE = re.compile(r"```.*?\n(.*)```", re.DOTALL)


# ---------- markdown ----------


def _md_sections(content: str) -> list[tuple[str | None, int, int]]:
    """扫描 markdown，返回 [(节名, 起始行, 结束行), ...]（闭区间，节名 None 表示导语）。"""
    lines = content.splitlines()
    marks: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = _MD_HEADING.match(line)
        if m:
            marks.append((i, m.group(2).strip()))

    sections: list[tuple[str | None, int, int]] = []
    if not marks:
        if content.strip():
            sections.append((None, 0, len(lines) - 1))
        return sections
    if marks[0][0] > 0:
        sections.append((None, 0, marks[0][0] - 1))
    for j, (start, name) in enumerate(marks):
        end = marks[j + 1][0] - 1 if j + 1 < len(marks) else len(lines) - 1
        sections.append((name, start, end))
    return sections


# ---------- python（AST）----------


def _py_nodes(content: str) -> list[tuple[str, int, int]]:
    """返回顶层函数/类 [(name, 起始行, 结束行), ...]（闭区间，1-based）。"""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return []
    nodes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            nodes.append((node.name, node.lineno, node.end_lineno or node.lineno))
    return nodes


# ---------- 对外接口 ----------


def split_symbols(files: dict[str, str]) -> list[Symbol]:
    """把 Genome 的全部文件切分为符号列表。

    符号内容保留原始文本（含内部空行），保证 replace_symbol 幂等回写；
    仅纯空白片段被跳过。
    """
    symbols: list[Symbol] = []
    for path in sorted(files):
        content = files[path]
        if Path(path).suffix == ".md":
            for name, start, end in _md_sections(content):
                text = "\n".join(content.splitlines()[start : end + 1])
                if not text.strip():
                    continue
                kind = "file" if name is None else "section"
                symbols.append(Symbol(path, kind, name or "preamble", text))
        elif Path(path).suffix == ".py":
            nodes = _py_nodes(content)
            if not nodes:
                if content.strip():
                    symbols.append(Symbol(path, "file", Path(path).name, content))
                continue
            lines = content.splitlines()
            for name, start, end in nodes:
                text = "\n".join(lines[start - 1 : end])
                if text.strip():
                    symbols.append(Symbol(path, "node", name, text))
        else:
            if content.strip():
                symbols.append(Symbol(path, "file", Path(path).name, content))
    return symbols


def replace_symbol(files: dict[str, str], symbol: Symbol, new_content: str) -> dict[str, str]:
    """把符号的新内容回写到 files，返回新的 files dict（原 dict 不变）。"""
    content = files[symbol.path]
    lines = content.splitlines()
    new_files = dict(files)
    keep_trailing_nl = content.endswith("\n")

    def _finish(raw: str) -> str:
        if keep_trailing_nl and not raw.endswith("\n"):
            raw += "\n"
        return raw

    if symbol.kind == "node":
        for name, start, end in _py_nodes(content):
            if name == symbol.name:
                new_lines = lines[: start - 1] + new_content.split("\n") + lines[end:]
                new_files[symbol.path] = _finish("\n".join(new_lines))
                return new_files
        raise ValueError(f"未找到节点符号: {symbol.path}::{symbol.name}")

    # markdown / file：按节名或全文替换
    if symbol.kind == "file" and symbol.name == Path(symbol.path).name:
        new_files[symbol.path] = _finish(new_content)
        return new_files

    for name, start, end in _md_sections(content):
        if name == symbol.name or (name is None and symbol.name == "preamble"):
            new_lines = lines[:start] + new_content.split("\n") + lines[end + 1 :]
            new_files[symbol.path] = _finish("\n".join(new_lines))
            return new_files
    raise ValueError(f"未找到节符号: {symbol.path}::{symbol.name}")


def extract_code_block(text: str) -> str:
    """从模型输出提取代码（优先 ```python 围栏，否则原样返回 stripped 文本）。"""
    m = _MD_FENCE.search(text)
    return (m.group(1) if m else text).strip()

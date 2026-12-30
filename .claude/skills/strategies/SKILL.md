---
name: strategies
description: rsi 演化产出的可执行策略代码——需要方案压缩/分解提示等操作时按脚本注释调用
---
# 演化策略脚本

可用脚本: `scripts/branching.py`, `scripts/compress.py`, `scripts/decompose_hint.py`
用法: 用 Bash 工具执行 `python .claude/skills/strategies/scripts/<脚本> <输入文件>`，各脚本头注释说明输入输出约定。

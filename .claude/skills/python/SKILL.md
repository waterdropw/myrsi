---
name: python
description: - 用列表推导与 f-string 提升可读性，但不要牺牲清晰度
---
# Python 技能

## 习惯用法

- 用列表推导与 f-string 提升可读性，但不要牺牲清晰度
- 字符串处理优先使用 str.strip() / str.split()，避免手写下标循环
- 聚合统计可用 dict 计数或 collections.Counter（标准库允许）

## 常见陷阱

- 整数除法用 //，注意负数取整方向与题意是否一致
- 可变默认参数（def f(x=[])）是 bug 来源，禁止使用
- 比较浮点数用容差，不要直接用 ==

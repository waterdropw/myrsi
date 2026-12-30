"""探测 LCB 数据集结构并导出（一次性）。"""

import json

from datasets import load_dataset

try:
    ds = load_dataset("livecodebench/code_generation")
    print("splits:", list(ds.keys()))
    split = list(ds.keys())[0]
    rows = list(ds[split])
    print("行数:", len(rows))
    if rows:
        print("字段:", list(rows[0].keys()))
        with open("data/lcb.jsonl", "w", encoding="utf-8") as f:
            for r in rows[:40]:
                f.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
        print("LCB 导出: 40 题")
except Exception as exc:  # noqa: BLE001
    print("LCB 失败:", str(exc)[:300])
    # 回退：尝试 MBPP 官方 sanitized（扩大 MBPP 题量代替 LCB）
    try:
        ds = load_dataset("mbpp", "sanitized")["test"]
        rows = list(ds)
        print("MBPP sanitized 行数:", len(rows), "字段:", list(rows[0].keys()))
        with open("data/mbpp_sanitized.jsonl", "w", encoding="utf-8") as f:
            for r in rows[:100]:
                f.write(json.dumps(dict(r), ensure_ascii=False, default=str) + "\n")
        print("MBPP sanitized 导出: 100 题")
    except Exception as exc2:  # noqa: BLE001
        print("MBPP sanitized 也失败:", str(exc2)[:300])

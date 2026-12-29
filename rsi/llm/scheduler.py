"""多模型队列调度器（M11+，夜间批量实验的基础设施）。

调度策略（"最佳调度"）：
1. 本地 RPM 窗口主动限速——限流发生前就把请求分散到其它模型（每个模型 RPM 独立）
2. 主模型可用则最优先；其余按"最久未用优先"轮转（负载均衡）
3. 网关 429 时的 failover：单模型内短退避重试，仍限流则立即切换下一可用模型
4. 全部模型耗尽 → 全局退避后重来（由 Provider 的重试外层处理）
"""

from __future__ import annotations

import time


class ModelScheduler:
    """维护每模型独立 RPM 滑动窗口，输出本次请求的模型尝试序列。"""

    WINDOW_SECONDS: float = 60.0

    def __init__(self, queue: list[str], rpm: dict[str, int] | None = None):
        self._queue = list(queue)
        self._rpm = {m: int((rpm or {}).get(m, 60)) for m in self._queue}
        self._hits: dict[str, list[float]] = {m: [] for m in self._queue}
        self._last_used: dict[str, float] = {m: 0.0 for m in self._queue}

    @property
    def queue(self) -> list[str]:
        return list(self._queue)

    def _window_ok(self, model: str, now: float) -> bool:
        hits = [t for t in self._hits.get(model, []) if now - t < self.WINDOW_SECONDS]
        self._hits[model] = hits
        return len(hits) < self._rpm[model]

    def order(self, primary: str) -> list[str]:
        """返回模型尝试序列：可用者按最久未用轮转，不可用者垫底（等待窗口）。"""
        now = time.monotonic()
        available = [m for m in self._queue if self._window_ok(m, now)]
        unavailable = [m for m in self._queue if m not in available]
        # 轮转：可用者中"最久未用"优先；主模型若可用则提到最前
        ordered = sorted(available, key=lambda m: self._last_used.get(m, 0.0))
        if primary in ordered:
            ordered.remove(primary)
            ordered.insert(0, primary)
        elif primary not in self._queue:
            ordered.insert(0, primary)
        return ordered + unavailable

    def record(self, model: str) -> None:
        """请求发出后打点（成功或已发出即计入窗口）。"""
        now = time.monotonic()
        self._hits.setdefault(model, []).append(now)
        self._last_used[model] = now

    def throttled(self, model: str) -> None:
        """收到 429 时强制把该模型移出当前窗口（立即 failover 到其它模型）。"""
        now = time.monotonic()
        self._hits.setdefault(model, []).extend([now] * max(1, self._rpm.get(model, 60) - len(self._hits.get(model, []))))

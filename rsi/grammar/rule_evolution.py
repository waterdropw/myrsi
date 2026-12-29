"""产生式规则权重元演化：按"哪类变异最易通过验证门"自适应调整抽取权重。

对应随机 L-系统的概率更新思想（docs/PROJECT_PLAN.md 7.3 跨代际三重传导）：
- 奖励信号 reward ∈ [-1, 1]：子代适应度相对父代的提升幅度（放大归一化）
- 乘性更新：multiplier *= (1 + lr * reward)，夹在 [0.2, 5.0] 防止单次剧变
- 有效权重 = 基础权重 × multiplier（归一化后供 IFS 加权抽取）
"""

from __future__ import annotations

from dataclasses import dataclass

MULTIPLIER_FLOOR = 0.2
MULTIPLIER_CEIL = 5.0


@dataclass
class RuleStat:
    name: str
    updates: int = 0
    reward_sum: float = 0.0

    @property
    def avg_reward(self) -> float:
        return self.reward_sum / self.updates if self.updates else 0.0


class RuleWeightEvolver:
    """维护各产生式规则的乘性因子，并输出归一化有效权重。"""

    def __init__(
        self,
        rule_names: list[str],
        learning_rate: float = 0.25,
        base_weights: dict[str, float] | None = None,
    ):
        self.multipliers: dict[str, float] = {n: 1.0 for n in rule_names}
        self.stats: dict[str, RuleStat] = {n: RuleStat(name=n) for n in rule_names}
        self.learning_rate = learning_rate
        self._base = dict(base_weights or {})

    def update(self, rule_name: str, reward: float) -> None:
        """以单条奖励信号更新规则乘性因子（rule_name 未知时忽略）。"""
        if rule_name not in self.multipliers:
            return
        reward = max(-1.0, min(1.0, reward))
        m = self.multipliers[rule_name] * (1.0 + self.learning_rate * reward)
        self.multipliers[rule_name] = max(MULTIPLIER_FLOOR, min(MULTIPLIER_CEIL, m))
        stat = self.stats[rule_name]
        stat.updates += 1
        stat.reward_sum += reward

    def update_from_credits(
        self, credits: dict[str, float], rule: str = "expand"
    ) -> float:
        """M14：分支级 Shapley 功劳 → 规则奖励（论文 §4.3）。

        将 leave-one-out 边际贡献的均值作为该规则的奖励信号（归因于生成
        兄弟分支的算子，默认 expand）。返回实际施加的均值奖励。
        """
        if not credits:
            return 0.0
        mean = sum(credits.values()) / len(credits)
        self.update(rule, mean)
        return mean

    def effective_weights(self) -> dict[str, float]:
        """归一化后的有效权重（基础权重 × 乘性因子，和为 1）。"""
        raw = {
            n: self._base.get(n, 1.0) * self.multipliers[n]
            for n in self.multipliers
        }
        total = sum(raw.values()) or 1.0
        return {n: v / total for n, v in raw.items()}

    def summary(self) -> dict[str, dict[str, float]]:
        """供 CLI/轨迹展示的统计摘要。"""
        return {
            n: {
                "multiplier": round(self.multipliers[n], 3),
                "weight": round(self.effective_weights()[n], 3),
                "updates": self.stats[n].updates,
                "avg_reward": round(self.stats[n].avg_reward, 3),
            }
            for n in self.multipliers
        }

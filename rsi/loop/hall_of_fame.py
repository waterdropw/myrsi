"""Hall of Fame：历史全局最优的永久保留（防崩溃三件套之一）。

见 docs/IMPLEMENTATION_DESIGN.md 3.3 节。每代种群保底包含 HOF 最优，
从机制上保证记录的最优适应度单调不回退。
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from rsi.core.genome import Fitness, Genome


@dataclass
class HOFEntry:
    genome: Genome
    fitness: Fitness
    generation: int


class HallOfFame:
    """只保留全局最优个体（M3 单冠军；后续可扩 Top-K）。"""

    def __init__(self) -> None:
        self.entry: HOFEntry | None = None
        self.updates = 0

    @property
    def best(self) -> Genome | None:
        return copy.deepcopy(self.entry.genome) if self.entry else None

    @property
    def best_fitness(self) -> Fitness | None:
        return copy.deepcopy(self.entry.fitness) if self.entry else None

    def update(self, genome: Genome, fitness: Fitness | None, generation: int = -1) -> bool:
        """尝试更新冠军；仅在严格更优时替换。返回是否更新。"""
        if fitness is None:
            return False
        if self.entry is None or fitness.total > self.entry.fitness.total:
            self.entry = HOFEntry(
                genome=copy.deepcopy(genome), fitness=copy.deepcopy(fitness), generation=generation
            )
            self.updates += 1
            return True
        return False

    @property
    def best_total(self) -> float:
        return self.entry.fitness.total if self.entry else 0.0

"""Genome / AxiomStore / Budget 的离线单测。"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from rsi.core.axiom_store import AxiomStore
from rsi.core.budget import IterationBudget
from rsi.core.genome import Fitness, Genome

# ---------- Genome ----------


def test_genome_content_hash_is_order_stable() -> None:
    a = Genome(files={"b.md": "2", "a.md": "1"})
    b = Genome(files={"a.md": "1", "b.md": "2"})
    assert a.content_hash == b.content_hash

    c = Genome(files={"a.md": "1-changed", "b.md": "2"})
    assert c.content_hash != a.content_hash


def test_genome_diff_summary() -> None:
    parent = Genome(files={"a.md": "1", "b.md": "2"})
    child = Genome(files={"a.md": "1-changed", "c.md": "3"})
    diff = child.diff_summary(parent)
    assert diff == {"a.md": "modified", "b.md": "removed", "c.md": "added"}


def test_fitness_total_bounded() -> None:
    assert Fitness().total == 0.0
    full = Fitness(l0_static=1, l1_unit=1, l2_regression=1, l3_audit=1, escape_iters=1)
    assert 0.0 <= full.total <= 1.0
    # 迭代次数越多（逃逸越晚），效率奖励越低
    slow = Fitness(l0_static=1, l1_unit=1, l2_regression=1, l3_audit=1, escape_iters=11)
    assert slow.total < full.total


# ---------- Budget ----------


def test_budget_escape_semantics() -> None:
    budget = IterationBudget(max_iters=3)
    assert not budget.escaped and not budget.exhausted
    budget.charge(iters=3)
    assert budget.escaped and budget.exhausted


def test_budget_token_limit() -> None:
    budget = IterationBudget(max_iters=10, max_tokens=100)
    budget.charge(tokens=100)
    assert budget.exhausted
    assert not budget.escaped  # 只超 token 不算迭代逃逸


# ---------- AxiomStore ----------


@pytest.fixture()
def store(tmp_path: Path) -> AxiomStore:
    return AxiomStore(tmp_path / "store")


def _git_available() -> bool:
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


@pytest.mark.skipif(not _git_available(), reason="git 不可用")
def test_axiom_store_roundtrip(store: AxiomStore) -> None:
    genome = Genome(
        files={"SKILL.md": "# Skill v1", "prompt.txt": "你是演化中的 Agent"},
        generation=1,
        parent_ids=["deadbeef"],
        fitness=Fitness(l1_unit=0.8, escape_iters=2),
        meta={"operator": "expand"},
    )
    lineage = store.save(genome)
    assert lineage  # commit hash 已回填

    loaded = store.load(genome.id)
    assert loaded.files == genome.files
    assert loaded.parent_ids == ["deadbeef"]
    assert loaded.fitness is not None and loaded.fitness.l1_unit == 0.8
    assert loaded.meta == {"operator": "expand"}
    assert genome.id in store.list_ids()
    assert store.history(genome.id)


@pytest.mark.skipif(not _git_available(), reason="git 不可用")
def test_axiom_store_rejects_path_traversal(store: AxiomStore) -> None:
    from rsi.core.axiom_store import AxiomStoreError

    evil = Genome(files={"../../escape.txt": "boom"})
    with pytest.raises(AxiomStoreError, match="非法文件路径"):
        store.save(evil)


@pytest.mark.skipif(not _git_available(), reason="git 不可用")
def test_axiom_store_load_missing(store: AxiomStore) -> None:
    from rsi.core.axiom_store import AxiomStoreError

    with pytest.raises(AxiomStoreError, match="不存在"):
        store.load("no-such-id")

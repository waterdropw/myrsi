"""Git 公理库：以 Git 仓库作为 Genome 的版本化存储。

选择 Git 的理由（docs/IMPLEMENTATION_DESIGN.md 第 0 节决策表）：
- 天然具备 lineage（父提交）、diff、回滚能力
- 与 DGM "改自身源码 + git" 模式一致

实现说明：通过 subprocess 调用 git，避免引入 GitPython 依赖。
每个 Genome 存储在 genomes/<id>/ 目录，一次 commit 对应一个版本。
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict
from pathlib import Path

from rsi.core.genome import Fitness, Genome


class AxiomStoreError(RuntimeError):
    pass


class AxiomStore:
    """Git-backed 公理库。"""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._genomes_dir = self.root / "genomes"
        self._genomes_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_repo()

    # ---------- git 基础 ----------

    def _git(self, *args: str, check: bool = True) -> str:
        result = subprocess.run(
            ["git", *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        if check and result.returncode != 0:
            raise AxiomStoreError(f"git {' '.join(args)} 失败: {result.stderr.strip()}")
        return result.stdout.strip()

    def _ensure_repo(self) -> None:
        r = subprocess.run(
            ["git", "rev-parse", "--git-dir"],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=False,
        )
        if r.returncode != 0:
            self._git("init", "-q")

    # ---------- Genome 存取 ----------

    def _genome_dir(self, genome_id: str) -> Path:
        return self._genomes_dir / genome_id

    def save(self, genome: Genome, message: str | None = None) -> str:
        """持久化 Genome 并提交，返回 git commit hash 回填 genome.lineage。"""
        gdir = self._genome_dir(genome.id)
        gdir.mkdir(parents=True, exist_ok=True)

        for rel_path, content in genome.files.items():
            target = gdir / rel_path
            if ".." in Path(rel_path).parts or Path(rel_path).is_absolute():
                raise AxiomStoreError(f"非法文件路径: {rel_path}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        meta = {
            "id": genome.id,
            "generation": genome.generation,
            "parent_ids": genome.parent_ids,
            "fitness": asdict(genome.fitness) if genome.fitness else None,
            "content_hash": genome.content_hash,
            "meta": genome.meta,
        }
        (gdir / "_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        self._git("add", "-A", ".")
        commit_msg = message or f"genome {genome.id} gen{genome.generation}"
        self._git("commit", "-q", "--allow-empty", "-m", commit_msg)
        genome.lineage = self._git("rev-parse", "HEAD")
        return genome.lineage

    def load(self, genome_id: str) -> Genome:
        """按 id 加载最新版本的 Genome。"""
        gdir = self._genome_dir(genome_id)
        meta_path = gdir / "_meta.json"
        if not meta_path.exists():
            raise AxiomStoreError(f"Genome 不存在: {genome_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        files: dict[str, str] = {}
        for path in gdir.rglob("*"):
            if path.is_file() and path.name != "_meta.json":
                rel = path.relative_to(gdir).as_posix()
                files[rel] = path.read_text(encoding="utf-8")

        fitness_raw = meta.get("fitness")
        return Genome(
            files=files,
            id=meta["id"],
            generation=meta.get("generation", 0),
            parent_ids=meta.get("parent_ids", []),
            fitness=Fitness(**fitness_raw) if fitness_raw else None,
            lineage=meta.get("lineage", ""),
            meta=meta.get("meta", {}),
        )

    def list_ids(self) -> list[str]:
        """列出全部 Genome id（按入库时间序——目录 mtime，[-1] 为最新）。

        M10 修正：genome id 是随机 uuid，字母序 ≠ 时间序；此前按名字排序
        导致调用方取 `ids[-1]` 当"最新"时拿到随机旧 genome（曾使演化
        实际运行在不含策略插件的种子上）。
        """
        if not self._genomes_dir.exists():
            return []
        dirs = [p for p in self._genomes_dir.iterdir() if p.is_dir()]
        dirs.sort(key=lambda p: p.stat().st_mtime)
        return [p.name for p in dirs]

    def history(self, genome_id: str, limit: int = 20) -> list[str]:
        """返回某个 Genome 目录的提交历史（血统追溯）。"""
        out = self._git(
            "log", "--format=%H %s", f"-n{limit}", "--", f"genomes/{genome_id}"
        )
        return [line for line in out.splitlines() if line]

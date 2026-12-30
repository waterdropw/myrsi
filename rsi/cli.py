"""RSI 命令行入口。

子命令：
- info: 打印迁移后的 LLM 配置摘要（不泄露凭据）
- ping: 真实连通性冒烟（调用一次 small_fast 角色）
- seed: 将 axioms/ 目录打包为初始公理 Genome 存入公理库
- evaluate: 对公理库中的 Genome 跑四层验证门（真实 LLM，耗时与 token 消耗）
- evolve: 种群演化（OuterLoop + 可选 InnerLoop 自修复），产物存 runs/
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

from rsi.core.axiom_store import AxiomStore
from rsi.core.budget import IterationBudget
from rsi.core.genome import Genome
from rsi.decompose.context import AperturePolicy
from rsi.decompose.data_flywheel import TrajectoryCollector, distill_skill_text
from rsi.decompose.ladder import LadderDecomposer
from rsi.decompose.tree_executor import TreeExecutor
from rsi.grammar.rewrite_engine import RewriteEngine
from rsi.llm.provider import LLMProvider, load_config
from rsi.loop.hall_of_fame import HallOfFame
from rsi.loop.inner_loop import SelfRepairLoop
from rsi.loop.longrun import LongRunHarness
from rsi.loop.outer_loop import OuterLoop
from rsi.verify.gate import VerificationGate
from rsi.verify.hard_subset import build_hard_subset, load_hard_subset
from rsi.verify.harness_runner import HarnessRunner
from rsi.verify.humaneval import load_humaneval_tasks
from rsi.verify.observed import ObservedFlywheel, TranscriptImporter
from rsi.verify.tasks import load_tasks


def _load_eval_tasks(args: argparse.Namespace):
    """按 --dataset/--humaneval 参数选择评测集：MBPP+/LCB/SWE-bench/HumanEval/toy。"""
    dataset = getattr(args, "dataset", None)
    if dataset and dataset != "humaneval":
        source = getattr(args, "dataset_path", None)
        if dataset == "mbpp":
            from rsi.verify.mbpp import load_mbpp_tasks

            return load_mbpp_tasks(limit=args.tasks, offset=args.dataset_offset, source_path=source)
        if dataset == "lcb":
            from rsi.verify.livecodebench import load_lcb_tasks

            return load_lcb_tasks(limit=args.tasks, offset=args.dataset_offset, source_path=source)
        if dataset == "swebench":
            from rsi.verify.swebench import load_swebench_tasks

            return load_swebench_tasks(limit=args.tasks, offset=args.dataset_offset, source_path=source)
        raise ValueError(f"未知数据集: {dataset}（支持 mbpp/lcb/swebench/humaneval）")
    if args.humaneval:
        return load_humaneval_tasks(limit=args.humaneval, offset=args.humaneval_offset)
    return load_tasks(limit=None if args.full else args.tasks)


def _split_holdout(tasks: list, holdout: int) -> tuple[list, list]:
    """M14：验证集分离——尾部 N 题作为 hold-out（独立泛化验证），不入演化循环。"""
    if holdout <= 0 or len(tasks) <= holdout + 1:
        return tasks, []
    return tasks[:-holdout], tasks[-holdout:]

SEED_AXIOMS_DIR = Path("axioms")


def cmd_info(_args: argparse.Namespace) -> int:
    cfg = load_config()
    print("== RSI LLM 配置摘要 ==")
    print(f"protocol        : {cfg.protocol}")
    print(f"base_url        : {cfg.base_url}")
    print(f"auth_token      : {cfg.auth_token[:4]}****（已脱敏）")
    print(f"extra_headers   : {list(cfg.extra_headers)}")
    print(f"max_output      : {cfg.max_output_tokens}")
    print("角色模型:")
    for role, model in sorted(cfg.role_models.items()):
        print(f"  {role:<10}: {model}")
    return 0


def cmd_ping(_args: argparse.Namespace) -> int:
    provider = LLMProvider(load_config())
    reply = provider.complete("small_fast", "回复两个字符：OK")
    print(f"连通性 OK，模型回复: {reply.strip()[:50]!r}")
    return 0


def cmd_deploy_claude_code(args: argparse.Namespace) -> int:
    """M21：把最新 genome 部署为 Claude Code 原生格式（skills + CLAUDE.md）。"""
    store = AxiomStore(Path("axioms/.rsi-store"))
    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    from rsi.deploy.claude_code import ClaudeCodeDeployer

    report = ClaudeCodeDeployer(genome, project_root=args.project_root).deploy()
    print(
        f"== M21 部署 genome → Claude Code ==\n"
        f"  genome: {genome.id}\n"
        f"  skills: {', '.join(report.skills_written) or '无'}\n"
        f"  strategies: {', '.join(report.strategies_written) or '无'}\n"
        f"  CLAUDE.md: {'已更新' if report.claude_md_updated else '无变化'}\n"
        f"  位置: {Path(args.project_root) / '.claude'}"
    )
    return 0


def cmd_import_transcript(args: argparse.Namespace) -> int:
    """M21：Claude Code 会话 transcript → 观测飞轮分桶（unverified，与主库隔离）。"""
    samples = TranscriptImporter(source=args.source).parse(args.transcript)
    if not samples:
        print("transcript 中未找到可导入的会话对（无 user/assistant 消息）", file=sys.stderr)
        return 1
    written = ObservedFlywheel().add_observed(samples, path=args.out)
    print(
        f"== M21 观测轨迹回流 ==\n"
        f"  导入: {written} 条（verified=False, bucket=observed）\n"
        f"  来源: {args.source} / {args.transcript}\n"
        f"  隔离: 观测分桶与门验证主飞轮物理隔离，训练侧按桶取用"
    )
    return 0


def cmd_distill_transcripts(args: argparse.Namespace) -> int:
    """M21.1：observed 轨迹经验蒸馏 → SKILLS/CLAUDE.md 增量候选。"""
    from rsi.verify.transcript_distill import build_skill_markdown, distill_transcripts

    cfg = load_config()
    # M21.1: thinking 模型提炼需 60-120s+（大量思考 token）——60s 默认超时
    # 会把每次调用掐断并触发全队列 failover 循环 → unreachable
    provider = LLMProvider(cfg, timeout=300.0)
    # 现有 SKILLS 作为去重基准（axioms 目录）
    existing = {
        p.name: p.read_text(encoding="utf-8")
        for p in Path("axioms/SKILLS").glob("*.md")
        if p.exists()
    }
    results = distill_transcripts(
        provider, args.samples_dir,
        existing_skills=existing,
        min_group=args.min_group, max_groups=args.max_groups,
    )
    if not results:
        print("无可蒸馏经验（样本不足或全部与现有 SKILLS 重复）")
        return 0
    out_dir = Path("runs/distill")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"candidates_{time.strftime('%Y%m%d')}.md"
    body = "\n\n---\n\n".join(build_skill_markdown(r) for r in results)
    out.write_text(body, encoding="utf-8")
    print("== M21.1 经验蒸馏 ==")
    print(f"  项目数: {len(results)}  候选写入: {out}")
    for r in results:
        print(f"  {r.project}: 样本 {r.sample_count} → 成功模式 {len(r.success_patterns)} + 反模式 {len(r.antipatterns)}")
    if args.apply:
        skills_dir = Path("axioms/SKILLS")
        for r in results:
            target = skills_dir / f"distilled_{r.project.replace('/', '_')}.md"
            target.write_text(build_skill_markdown(r), encoding="utf-8")
            print(f"  已写入 {target}（重新 seed 后生效）")
    else:
        print("提示: --apply 写入 axioms/SKILLS（写入后需 rsi seed 重新入库）")
    return 0


def cmd_eval_hard(args: argparse.Namespace) -> int:
    """M16：筛选 hard subset——逐题 N 次求解，通过率 < 100% 的题入选（有区分度）。"""
    cfg = load_config()
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)
    store = AxiomStore(Path("axioms/.rsi-store"))
    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    tasks = load_humaneval_tasks(limit=args.humaneval, offset=args.humaneval_offset)
    print(
        f"== M16 hard subset 筛选 ==\n"
        f"  题量: {len(tasks)}  尝试/题: {args.attempts}  基线 genome: {genome.id}"
    )
    report = build_hard_subset(
        runner, genome, tasks, attempts=args.attempts,
        concurrency=args.concurrency, out_path=args.out,
    )
    print(
        f"  hard 题: {report['hard_count']}/{report['total_tasks']} "
        f"（通过率 < 100% 入选）→ 已存 {args.out}"
    )
    for tid, rate in sorted(report["pass_rates"].items(), key=lambda x: x[1]):
        if rate < 1.0:
            print(f"    {tid}: {rate:.0%}")
    return 0


def cmd_seed(_args: argparse.Namespace) -> int:
    if not SEED_AXIOMS_DIR.exists() or not any(SEED_AXIOMS_DIR.iterdir()):
        print(f"错误: {SEED_AXIOMS_DIR}/ 不存在或为空，请先准备种子公理", file=sys.stderr)
        return 1
    files = {
        p.relative_to(SEED_AXIOMS_DIR).as_posix(): p.read_text(encoding="utf-8")
        for p in SEED_AXIOMS_DIR.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(SEED_AXIOMS_DIR).parts)
    }
    genome = Genome(files=files, meta={"source": "seed"})
    store = AxiomStore(Path("axioms/.rsi-store"))
    lineage = store.save(genome, message="seed axiom")
    print(f"种子公理已入库: genome={genome.id} commit={lineage[:8]} files={len(files)}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    store = AxiomStore(Path("axioms/.rsi-store"))
    cfg = load_config()
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)
    gate = VerificationGate(runner)

    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    tasks = _load_eval_tasks(args)
    print(f"评估 genome={genome.id} gen={genome.generation} tasks={len(tasks)}（真实 LLM 调用）")

    max_tokens = getattr(args, "max_tokens", None) or 400000
    fitness = gate.evaluate(
        genome,
        tasks=tasks,
        budget=IterationBudget(
            max_iters=len(tasks) + 4, max_tokens=max_tokens, timeout_seconds=600
        ),
        concurrency=args.concurrency,
    )
    print(
        "\n== Fitness ==\n"
        f"  total         : {fitness.total:.3f}\n"
        f"  l0_static     : {fitness.l0_static:.2f}\n"
        f"  l1_unit(smoke): {fitness.l1_unit:.2f}\n"
        f"  l2_regression : {fitness.l2_regression:.2f}\n"
        f"  l3_audit      : {fitness.l3_audit:.2f}\n"
        f"  cost_tokens   : {fitness.cost_tokens}"
    )
    gate_report = genome.meta.get("gate_report", {})
    for detail in gate_report.get("task_details", []):
        tid = detail.get("id") or detail.get("task_id", "?")
        status = "PASS" if detail.get("passed") else "FAIL"
        print(f"  [{status}] {tid}" + (f"  {detail.get('stderr', '')}" if detail.get("stderr") else ""))
    if gate_report.get("l0_violations") or gate_report.get("l3_violations"):
        print("违规:", json.dumps(gate_report, ensure_ascii=False)[:500])
    return 0


def cmd_evolve(args: argparse.Namespace) -> int:
    store = AxiomStore(Path("axioms/.rsi-store"))
    cfg = load_config()
    overrides = {}
    if getattr(args, "mutator_model", None):
        # M15：换强模型复测 headroom——mutator 主模型覆盖（其余角色不变）
        overrides["mutator"] = args.mutator_model
    if getattr(args, "role_models", None):
        # M18：异构分工——多角色模型覆盖（格式 role=model,role=model）
        for pair in args.role_models.split(","):
            role, _, model = pair.strip().partition("=")
            if role and model:
                overrides[role.strip()] = model.strip()
    if overrides:
        from dataclasses import replace

        cfg = replace(cfg, role_models={**cfg.role_models, **overrides})
        print("模式: 角色模型覆盖 → " + ", ".join(f"{k}={v}" for k, v in overrides.items()))
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)
    gate = VerificationGate(runner)
    engine = RewriteEngine(provider, rng=random.Random(args.seed))
    if args.code_only:
        # M11：策略纯化模式——只变异 STRATEGIES/*.py，规避文本变异的 L2 噪声，
        # 使策略质量改进直接转化为 total 提升（HOF 可捕捉）。
        engine.set_weights(
            {name: (100.0 if name == "rewrite_code" else 0.001) for name in engine.rule_names}
        )
        print("模式: code-only（仅策略代码变异）")
    hof = HallOfFame()
    inner = SelfRepairLoop(provider, runner, max_retries=args.retries) if args.inner_repair else None

    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    seed = store.load(args.genome or genome_ids[-1])
    tasks_all = _load_eval_tasks(args)
    if getattr(args, "hard_subset", False):
        # M16：hard subset 任务集——只保留基线通过率 < 100% 的题（有区分度）
        hard_ids = set(load_hard_subset())
        if not hard_ids:
            print("错误: runs/hard_subset.json 缺失或为空，请先运行 rsi eval-hard", file=sys.stderr)
            return 1
        tasks_all = [t for t in tasks_all if t.id in hard_ids]
        print(f"模式: hard subset 任务集（{len(tasks_all)} 题，基线通过率 < 100%）")
    tasks, holdout_tasks = _split_holdout(tasks_all, getattr(args, "holdout", 0))
    if holdout_tasks:
        # M14：验证集分离——hold-out 不入演化循环，仅用于冠军独立泛化验证
        print(
            f"模式: hold-out 验证集分离（演化用 {len(tasks)} 题，独立泛化验证 {len(holdout_tasks)} 题）"
        )
    # M14：消费历史 Shapley 分支功劳（execute --shapley 写入 meta）作为 expand 先验
    seed_credits = seed.meta.get("branch_credits")

    max_iters = args.generations * args.pop_size * (len(tasks) * 2 + 8) + 100
    budget = IterationBudget(max_iters=max_iters, max_tokens=args.max_tokens, timeout_seconds=7200)
    loop = OuterLoop(engine, gate, hof, inner=inner)
    evolver = loop.rule_evolver
    if seed_credits and evolver:
        mean = evolver.update_from_credits(seed_credits)
        print(f"模式: 消费历史分支功劳（均值 {mean:+.2f} → expand 先验更新）")
    print(
        f"演化启动: seed={seed.id} generations={args.generations} pop={args.pop_size} "
        f"tasks={len(tasks)} inner_repair={bool(inner)}"
    )
    records = loop.run(
        seed,
        tasks,
        generations=args.generations,
        pop_size=args.pop_size,
        budget=budget,
        use_splice=args.splice,
        concurrency=args.concurrency,
    )

    print("\n== 演化轨迹 ==")
    for r in records:
        quality_disp = f"{r.mean_strategy_quality:.3f}" if r.mean_strategy_quality is not None else "-"
        print(
            f"  gen {r.generation:>2}: best={r.best_total:.3f} mean={r.mean_total:.3f} "
            f"hof={r.hof_total:.3f} best_l2={r.best_l2:.2f} cost={r.best_cost} "
            f"code_rw={r.n_code_rewrite} quality={quality_disp} "
            f"escape={r.n_escape} regress_fail={r.n_regression_fail}"
            + (" notes=" + ";".join(r.notes) if r.notes else "")
        )

    # M4 验收判定：不回退 + 成本效率（docs/IMPLEMENTATION_DESIGN.md M4）
    base = records[0]
    baseline_l2, baseline_cost = base.best_l2, base.mean_cost or base.best_cost
    best = hof.best_fitness
    regress_ok = best is not None and best.l2_regression >= baseline_l2
    cost_delta = (best.cost_tokens - baseline_cost) / baseline_cost if baseline_cost and best else 0.0
    cost_ok = cost_delta <= 0.10  # 允许 10% 以内波动，超出判为成本退化
    print(
        f"\n== M4 验收 ==\n"
        f"  [不回退]     基线 L2={baseline_l2:.3f} → 冠军 L2={best.l2_regression if best else 0:.3f} "
        f"→ {'✅ 通过' if regress_ok else '❌ 回退'}"
    )
    print(
        f"  [成本效率]   基线 {baseline_cost:.0f} tokens/个体 → 冠军 {best.cost_tokens if best else 0} "
        f"（{cost_delta:+.1%}）→ {'✅ 达标' if cost_ok else '❌ 成本退化'}"
    )

    # M14：hold-out 独立泛化验证（冠军不入演化循环的题上的表现）
    holdout_rate = None
    if holdout_tasks and best is not None:
        _, holdout_score = runner.run_tasks(best, holdout_tasks, concurrency=args.concurrency)
        holdout_rate = holdout_score
        print(
            f"  [hold-out]   冠军在 {len(holdout_tasks)} 道独立验证题上通过率="
            f"{holdout_score:.3f} → {'✅ 泛化成立' if holdout_score >= 0.99 else '⚠️ 泛化不足'}"
        )
    if loop.rule_evolver is not None:
        print("\n== 规则权重元演化（M5）==")
        for name, s in loop.rule_evolver.summary().items():
            print(
                f"  {name:<14} ×{s['multiplier']:<6} weight={s['weight']:.3f} "
                f"updates={s['updates']} avg_reward={s['avg_reward']:+.3f}"
            )

    best = hof.best
    best_fitness = hof.best_fitness
    if best is None or best_fitness is None:
        print("错误: 演化未产出任何有效个体", file=sys.stderr)
        return 1
    lineage = store.save(best, message=f"evolve best gen{hof.entry.generation} total={best_fitness.total:.3f}")

    runs_dir = Path("runs")
    runs_dir.mkdir(exist_ok=True)
    out = runs_dir / f"evolve_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(
        json.dumps(
            {
                "seed_id": seed.id,
                "generations": args.generations,
                "pop_size": args.pop_size,
                # M13 等预算声明：compute-matched 评测协议（论文 §4）
                "equal_budget": {
                    "max_tokens_total": args.max_tokens,
                    "tasks_per_eval": len(tasks),
                    "pop_size": args.pop_size,
                    "generations": args.generations,
                    "code_only": bool(getattr(args, "code_only", False)),
                    "holdout_tasks": len(holdout_tasks),
                    "holdout_pass_rate": holdout_rate,
                    "model_queue": list(cfg.model_queue) if cfg.model_queue else [],
                },
                "m4_verdict": {"no_regression": regress_ok, "cost_ok": cost_ok, "cost_delta": cost_delta},
                "records": [r.to_dict() for r in records],
                "best": {
                    "id": best.id,
                    "fitness": best_fitness.__dict__,
                    "generation": hof.entry.generation,
                    "lineage": lineage,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\n== 冠军 ==\n  genome={best.id} gen={hof.entry.generation} "
        f"total={best_fitness.total:.3f} l2={best_fitness.l2_regression:.2f}\n"
        f"  已入库 commit={lineage[:8]}；轨迹已存 {out}"
    )
    return 0


def cmd_decompose(args: argparse.Namespace) -> int:
    """M6：LADDER 递归分解 + 自底向上求解 + 轨迹蒸馏（可选 Skill 回流）。"""
    store = AxiomStore(Path("axioms/.rsi-store"))
    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    cfg = load_config()
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)

    task = load_humaneval_tasks(limit=1, offset=args.humaneval_id)[0]
    budget = IterationBudget(
        max_iters=args.depth * 6 + 20, max_tokens=args.max_tokens, timeout_seconds=1800
    )
    decomposer = LadderDecomposer(provider, runner=runner, genome=genome, max_depth=args.depth)

    print(f"分解 HumanEval/{args.humaneval_id}（depth={args.depth}, branching={args.branching}, solve={args.solve}）")
    credit_prior = None
    if getattr(args, "credit_driven", False):
        # M19.1: 消费历史分支功劳（execute --shapley 写入 meta）→ 动态分支拓扑
        credit_prior = genome.meta.get("branch_credits")
        if credit_prior:
            print(f"模式: credit 驱动分支拓扑（{len(credit_prior)} 条历史功劳参与策略配额）")
        else:
            print("模式: credit 驱动分支拓扑（genome 无历史功劳 → 均匀轮换回退）")
    tree = decomposer.decompose(
        task, budget, branching=args.branching, max_nodes=args.max_nodes, credit_prior=credit_prior
    )
    if args.solve:
        tree = decomposer.solve_bottom_up(tree, budget)

    print("\n== 分解树（自上而下：原任务 → 简单变体）==")
    for level_nodes in tree.levels_descending_difficulty():
        for n in level_nodes:
            mark = "✅" if n.verified else ("·" if n.solution else " ")
            head = n.task.prompt.strip().splitlines()[0][:70] if n.task.prompt.strip() else n.task_id
            print(f"  L{n.level} [{mark}] {n.task_id}: {head}")

    collector = TrajectoryCollector()
    written = collector.add_from_tree(tree, genome_id=genome.id, root_task_id=task.id)
    traj_path = collector.latest_path
    print(f"\n== 数据飞轮 ==\n  已验证轨迹入库: {written} 条 → {traj_path}")

    if args.distill:
        skill = distill_skill_text(tree, task.id)
        skill_file = next((p for p in sorted(genome.files) if p.startswith("SKILLS/")), None)
        if skill_file is None:
            print("错误: 公理无 SKILLS/ 文件，无法回流", file=sys.stderr)
            return 1
        new_files = {
            **genome.files,
            skill_file: genome.files[skill_file].rstrip() + "\n\n" + skill,
        }
        distilled = Genome(files=new_files, generation=genome.generation + 1, meta={"source": "distill"})
        lineage = store.save(distilled, message=f"distill ladder {task.id} nodes={len(tree.verified_chain())}")
        print(f"  Skill 已回流公理库: commit={lineage[:8]}（+{len(skill)} 字符 → {skill_file}）")
    return 0


def cmd_execute(args: argparse.Namespace) -> int:
    """P3/M7：分解树 → 可执行推理子图（孔径注入 + 多分支聚合 + 用量报告）。"""
    store = AxiomStore(Path("axioms/.rsi-store"))
    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    cfg = load_config()
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)

    task = load_humaneval_tasks(limit=1, offset=args.humaneval_id)[0]
    budget = IterationBudget(
        max_iters=args.depth * 8 + 24, max_tokens=args.max_tokens, timeout_seconds=1800
    )
    decomposer = LadderDecomposer(provider, genome=genome, max_depth=args.depth)
    credit_prior = None
    if getattr(args, "credit_driven", False):
        # M19.1: 消费历史分支功劳（execute --shapley 写入 meta）→ 动态分支拓扑
        credit_prior = genome.meta.get("branch_credits")
        print(
            f"模式: credit 驱动分支拓扑（{len(credit_prior)} 条历史功劳）"
            if credit_prior
            else "模式: credit 驱动分支拓扑（无历史功劳 → 均匀轮换回退）"
        )
    tree = decomposer.decompose(
        task, budget,
        branching=getattr(args, "branching", 1),
        max_nodes=getattr(args, "max_nodes", 16),
        credit_prior=credit_prior,
    )
    resume_store = None
    if getattr(args, "resume", False):
        # M17.1: 断点续跑——已验证节点从磁盘恢复，新验证节点立即落盘
        from rsi.decompose.tree_state import TreeStateStore

        resume_store = TreeStateStore()
    executor = TreeExecutor(
        runner, genome, budget,
        policy=AperturePolicy(), resume_store=resume_store,
        fact_sharing=getattr(args, "fact_sharing", False),
        tier_routing=getattr(args, "tier_routing", False),
    )
    tree, report = executor.execute(tree)
    if resume_store is not None and report.resumed_ids:
        print(f"断点续跑: 恢复 {len(report.resumed_ids)} 个已验证节点（不调 LLM）")
    if report.fact_shared_ids:
        print(f"事实共享: {len(report.fact_shared_ids)} 个节点消费了同层已验证骨架")
    if getattr(args, "tier_routing", False):
        print("档位路由: 难层(L0/L1)=heavy 中层(L2)=main 简单层(L3+)=light（Claude Code 分级语义）")

    print(f"树执行 HumanEval/{args.humaneval_id}（depth={args.depth}，纯推理侧多尺度推理）")
    print("\n== 执行轨迹（自底向上）==")
    for u in report.usage:
        mark = "✅" if u.task_id in report.verified_ids else "❌"
        print(
            f"  L{u.level} [{mark}] aperture={u.aperture:<7} "
            f"prompt={u.prompt_chars:>5}c hint={u.hint_chars:>5}c"
            + (" (truncated)" if u.truncated else "")
            + f"  {u.task_id}"
        )
    print(
        "\n== 上下文用量 ==\n"
        f"  总 prompt 字符: {report.total_prompt_chars}\n"
        f"  孔径降级（full→summary）: {report.n_aperture_downgrades} 次\n"
        f"  根节点验证: {'✅' if report.root_verified else '❌'}"
    )

    collector = TrajectoryCollector()
    written = collector.add_from_tree(tree, genome_id=genome.id, root_task_id=task.id)
    print(f"\n== 数据飞轮 ==\n  已验证轨迹入库: {written} 条 → {collector.latest_path}")

    if args.shapley and report.root_verified:
        # M14：分支级 Shapley 功劳（leave-one-out）→ 存入 genome.meta 供 M5 消费
        from rsi.loop.shapley_credit import tree_branch_credits

        reports = tree_branch_credits(tree, executor, budget)
        merged: dict[str, float] = {}
        for pid, rep in reports.items():
            for cid, v in rep.credits.items():
                merged[cid] = v
            print(f"\n== Shapley 分支功劳（父节点 {pid}）==")
            for cid, v in sorted(rep.credits.items(), key=lambda x: -x[1]):
                print(f"  {cid}: {v:+.1f}  (剔除重跑 {rep.n_evaluations} 次)")
        if merged:
            genome.meta["branch_credits"] = merged
            lineage = store.save(genome, message=f"shapley credits {task.id} branches={len(merged)}")
            print(f"  功劳已写入公理库 genome meta: commit={lineage[:8]}（M5 evolve 时消费）")

    if args.distill and tree.verified_chain():
        skill = distill_skill_text(tree, task.id)
        skill_file = next((p for p in sorted(genome.files) if p.startswith("SKILLS/")), None)
        if skill_file:
            distilled = Genome(
                files={
                    **genome.files,
                    skill_file: genome.files[skill_file].rstrip() + "\n\n" + skill,
                },
                generation=genome.generation + 1,
                meta={"source": "distill_execute"},
            )
            lineage = store.save(distilled, message=f"distill execute {task.id}")
            print(f"  Skill 已回流公理库: commit={lineage[:8]}")
    return 0


def cmd_longrun(args: argparse.Namespace) -> int:
    """P4：长程稳定性压测（连续多轮全链路，韧性/不回退/上下文受控/作弊拦截）。"""
    store = AxiomStore(Path("axioms/.rsi-store"))
    genome_ids = store.list_ids()
    if not genome_ids:
        print("错误: 公理库为空，请先执行 rsi seed", file=sys.stderr)
        return 1
    genome = store.load(args.genome or genome_ids[-1])
    cfg = load_config()
    provider = LLMProvider(cfg)
    runner = HarnessRunner(provider)
    gate = VerificationGate(runner)

    tasks = load_humaneval_tasks(limit=args.humaneval)
    budget_per_round = IterationBudget(
        max_iters=args.humaneval * 3 + 30, max_tokens=args.max_tokens, timeout_seconds=1800
    )
    harness = LongRunHarness(provider, runner, gate, genome, decompose_depth=args.depth)
    report = harness.run(tasks, rounds=args.rounds, budget_per_round=budget_per_round)

    print(
        f"长程压测启动: rounds={args.rounds} tasks={len(tasks)} "
        f"depth={args.depth} genome={genome.id}"
    )
    print("\n== 逐轮记录 ==")
    for r in report.rounds:
        print(
            f"  round {r.round_idx}: eval={'✅' if r.evaluate_ok else '❌'} "
            f"exec={'✅' if r.execute_ok else '❌'} fitness={r.fitness_total:.3f} "
            f"ctx={r.context_chars}c traj={r.trajectories} blocks={r.n_gate_blocks} "
            f"{r.elapsed_s}s" + (f" CRASH: {r.crash}" if r.crash else "")
        )
    verdict = report.to_dict()
    print("\n== P4 稳定性判定 ==")
    print(f"  零崩溃: {'✅' if report.n_crashes == 0 else '❌ ' + str(report.n_crashes)}")
    print(f"  适应度不回退: {'✅' if report.fitness_monotonic else '❌'}")
    print(f"  门拦截计数: {report.n_gate_blocks}（防线持续生效）")
    print(f"  总上下文字符: {report.total_context_chars}")
    print(f"  总判定: {'✅ 稳定' if report.stable else '❌ 不稳定'}")

    out = Path("runs") / f"longrun_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n稳定性报告已存 {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rsi", description="LLM RSI 演化闭环")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="打印 LLM 配置摘要")
    sub.add_parser("ping", help="LLM 连通性冒烟")
    hard_p = sub.add_parser("eval-hard", help="M16: 筛选 hard subset（逐题 N 次求解，通过率 < 100% 入选）")
    hard_p.add_argument("--humaneval", type=int, default=164, metavar="N", help="筛选题量（默认全量 164）")
    hard_p.add_argument("--humaneval-offset", type=int, default=0, help="题号偏移")
    hard_p.add_argument("--attempts", type=int, default=2, help="每题尝试次数（默认 2）")
    hard_p.add_argument("--concurrency", type=int, default=4, help="并行度")
    hard_p.add_argument("--genome", help="基线 Genome id（默认取最新）")
    hard_p.add_argument("--out", default="runs/hard_subset.json", help="输出路径")
    hard_p.set_defaults(func=cmd_eval_hard)
    dep_p = sub.add_parser("deploy-claude-code", help="M21: genome → Claude Code（skills + CLAUDE.md）")
    dep_p.add_argument("--genome", help="Genome id（默认取最新）")
    dep_p.add_argument("--project-root", default=".", help="部署目标项目根目录")
    dep_p.set_defaults(func=cmd_deploy_claude_code)
    imp_p = sub.add_parser("import-transcript", help="M21: Claude Code 会话 → 观测飞轮分桶")
    imp_p.add_argument("--transcript", required=True, help="transcript JSONL 路径")
    imp_p.add_argument("--source", default="claude_code", help="来源运行时标记")
    imp_p.add_argument("--out", default=None, help="观测分桶输出路径（默认 observed_<日期>.jsonl）")
    imp_p.set_defaults(func=cmd_import_transcript)
    dist_p = sub.add_parser("distill-transcripts", help="M21.1: observed 轨迹经验蒸馏 → SKILLS/CLAUDE.md 候选")
    dist_p.add_argument("--samples-dir", default="runs/trajectories", help="observed 分桶目录")
    dist_p.add_argument("--min-group", type=int, default=5, help="单项目最少样本数")
    dist_p.add_argument("--max-groups", type=int, default=8, help="最多蒸馏项目数")
    dist_p.add_argument("--apply", action="store_true", help="写入 axioms/SKILLS/distilled_*.md（需重新 seed）")
    dist_p.set_defaults(func=cmd_distill_transcripts)
    sub.add_parser("seed", help="将 axioms/ 目录入库为初始公理")
    eval_p = sub.add_parser("evaluate", help="四层验证门评估（真实 LLM）")
    eval_p.add_argument("--genome", help="Genome id（默认取最新）")
    eval_p.add_argument("--tasks", type=int, default=3, help="评估任务数（默认 3）")
    eval_p.add_argument("--humaneval", type=int, metavar="N", help="改用 HumanEval 前 N 题作为评测集")
    eval_p.add_argument("--humaneval-offset", type=int, default=0, help="HumanEval 起始题号偏移")
    eval_p.add_argument("--dataset", choices=["mbpp", "lcb", "swebench", "humaneval"], help="M22 数据接入: 评测集选择")
    eval_p.add_argument("--dataset-path", default=None, help="本地数据集文件（JSONL/JSON）")
    eval_p.add_argument("--dataset-offset", type=int, default=0, help="数据集起始偏移")
    eval_p.add_argument("--max-tokens", type=int, default=400000, help="token 预算")
    eval_p.add_argument("--concurrency", type=int, default=1, help="并行评估线程数")
    eval_p.add_argument("--full", action="store_true", help="运行全部任务")
    evo_p = sub.add_parser("evolve", help="种群演化（真实 LLM，消耗预算）")
    evo_p.add_argument("--generations", type=int, default=3, help="演化代数")
    evo_p.add_argument("--pop-size", type=int, default=2, help="种群规模")
    evo_p.add_argument("--tasks", type=int, default=3, help="评估任务数")
    evo_p.add_argument("--humaneval", type=int, metavar="N", help="改用 HumanEval 前 N 题作为评测集")
    evo_p.add_argument("--humaneval-offset", type=int, default=0, help="HumanEval 起始题号偏移")
    evo_p.add_argument("--concurrency", type=int, default=1, help="并行评估线程数")
    evo_p.add_argument("--full", action="store_true", help="使用全部任务")
    evo_p.add_argument("--genome", help="起始 Genome id（默认取最新）")
    evo_p.add_argument("--seed", type=int, default=42, help="随机种子")
    evo_p.add_argument("--max-tokens", type=int, default=200_000, help="token 预算上限")
    evo_p.add_argument("--dataset", choices=["mbpp", "lcb", "swebench", "humaneval"], help="M22 数据接入: 评测集选择")
    evo_p.add_argument("--dataset-path", default=None, help="本地数据集文件（JSONL/JSON）")
    evo_p.add_argument("--dataset-offset", type=int, default=0, help="数据集起始偏移")
    evo_p.add_argument("--splice", action="store_true", help="启用 splice 交叉")
    evo_p.add_argument("--inner-repair", action="store_true", help="启用 InnerLoop 自修复")
    evo_p.add_argument("--retries", type=int, default=2, help="自修复最大重试次数")
    evo_p.add_argument("--code-only", action="store_true", help="策略纯化模式：仅 rewrite_code 变异")
    evo_p.add_argument("--holdout", type=int, default=0, metavar="N", help="尾部 N 题作 hold-out（不入演化循环，仅泛化验证）")
    evo_p.add_argument("--mutator-model", metavar="MODEL", help="M15: 覆盖 mutator 主模型（headroom 复测）")
    evo_p.add_argument(
        "--role-models",
        metavar="SPEC",
        help="M18: 异构分工多角色覆盖（格式 role=model,role=model，优先于 --mutator-model）",
    )
    evo_p.add_argument("--hard-subset", action="store_true", help="M16: 使用 hard subset 任务集（需先 rsi eval-hard）")
    decomp_p = sub.add_parser("decompose", help="LADDER 递归分解 + 数据飞轮（M6）")
    decomp_p.add_argument("--humaneval-id", type=int, required=True, help="HumanEval 绝对题号")
    decomp_p.add_argument("--depth", type=int, default=3, help="分解层数（含原任务共 depth+1 层）")
    decomp_p.add_argument("--branching", type=int, default=1, help="每层兄弟变体数（>1 为多分支，各用不同简化策略）")
    decomp_p.add_argument("--max-nodes", type=int, default=16, help="分解树节点上限（防爆炸）")
    decomp_p.add_argument("--credit-driven", action="store_true", help="M19.1: credit 驱动分支拓扑（消费 genome.meta 历史功劳）")
    decomp_p.add_argument("--solve", action="store_true", help="自底向上求解各层变体")
    decomp_p.add_argument("--distill", action="store_true", help="分解策略回流公理库")
    decomp_p.add_argument("--genome", help="用于求解的 Genome id（默认取最新）")
    decomp_p.add_argument("--max-tokens", type=int, default=100_000, help="token 预算")
    exec_p = sub.add_parser("execute", help="分解树执行：多尺度推理子图 + 孔径注入（P3/M7）")
    exec_p.add_argument("--humaneval-id", type=int, required=True, help="HumanEval 绝对题号")
    exec_p.add_argument("--depth", type=int, default=3, help="分解层数")
    exec_p.add_argument("--distill", action="store_true", help="执行经验回流公理库")
    exec_p.add_argument("--shapley", action="store_true", help="M14: 分支级 Shapley 功劳（leave-one-out，写入 genome meta）")
    exec_p.add_argument("--resume", action="store_true", help="M17.1: 断点续跑（已验证节点从磁盘恢复）")
    exec_p.add_argument("--fact-sharing", action="store_true", help="M19.2: 同层兄弟受控事实共享（验证通过的解法骨架）")
    exec_p.add_argument("--tier-routing", action="store_true", help="M19.3: 按层难度路由模型档（难层 heavy/中层 main/简单层 light）")
    exec_p.add_argument("--branching", type=int, default=1, help="每层兄弟变体数（>1 多分支 + 不同简化策略）")
    exec_p.add_argument("--credit-driven", action="store_true", help="M19.1: credit 驱动分支拓扑（消费 genome.meta 历史功劳）")
    exec_p.add_argument("--max-nodes", type=int, default=16, help="分解树节点上限")
    exec_p.add_argument("--genome", help="用于求解的 Genome id（默认取最新）")
    exec_p.add_argument("--max-tokens", type=int, default=100_000, help="token 预算")
    exec_p.add_argument("--dataset", choices=["mbpp", "lcb", "swebench", "humaneval"], help="M22 数据接入: 评测集选择")
    exec_p.add_argument("--dataset-path", default=None, help="本地数据集文件（JSONL/JSON）")
    exec_p.add_argument("--dataset-offset", type=int, default=0, help="数据集起始偏移")
    lr_p = sub.add_parser("longrun", help="P4 长程稳定性压测（连续多轮全链路）")
    lr_p.add_argument("--rounds", type=int, default=3, help="压测轮数")
    lr_p.add_argument("--humaneval", type=int, default=5, help="每轮评估的 HumanEval 题数")
    lr_p.add_argument("--depth", type=int, default=2, help="每轮分解深度")
    lr_p.add_argument("--genome", help="Genome id（默认取最新）")
    lr_p.add_argument("--max-tokens", type=int, default=200_000, help="token 预算")
    args = parser.parse_args(argv)

    handlers = {
        "info": cmd_info,
        "ping": cmd_ping,
        "seed": cmd_seed,
        "evaluate": cmd_evaluate,
        "evolve": cmd_evolve,
        "decompose": cmd_decompose,
        "execute": cmd_execute,
        "longrun": cmd_longrun,
        "eval-hard": cmd_eval_hard,
        "deploy-claude-code": cmd_deploy_claude_code,
        "import-transcript": cmd_import_transcript,
        "distill-transcripts": cmd_distill_transcripts,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    sys.exit(main())

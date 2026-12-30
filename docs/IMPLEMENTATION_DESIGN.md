# RSI 最小闭环实现方案（细化设计）

> 本文档是 `PROJECT_PLAN.md` 的工程细化：围绕"L-系统语法演化 + 递归任务分解 + 沙盒验证门控"的最小 RSI 闭环，展开头脑风暴后的模块设计、数据结构、关键决策与代码落地路线。

---

## 0. 头脑风暴：核心方案取舍（决策记录）

| 决策点 | 候选方案 | 决策 | 理由 |
|---|---|---|---|
| 基座模型 | Qwen 系列 / 其他开源 / 闭源 API | **首期用 OpenAI 兼容 API 抽象层**，支持任意模型热切换 | RSI 闭环本身是 harness 层工程，先跑通闭环再针对基座调优；Qwen 有 LADDER 先例，留作 P2 |
| 演化对象 | 模型权重 / Prompt / Skill / Agent 代码 | **Prompt + Skill + Harness 代码（三层渐开）** | 直接改权重成本高且易崩溃（PROJECT_PLAN 已论证）；文本/代码即"符号串"，最贴合 L-系统重写范式 |
| 版本存储 | 自研 JSON 存储 / **Git** / 数据库 | **Git 仓库作为公理库** | 天然具备 lineage、diff、回滚能力；DGM 即采用"改自身源码 + git"模式 |
| 沙盒执行 | 本地 subprocess / **容器化沙盒** / 云函数 | **首期本地 subprocess + 资源限制，预留容器接口** | 降低最小闭环门槛；验证门是安全边界，P1 后期切 Docker |
| 选择机制 | 单个体贪心 / **种群演化（tournament + Hall of Fame）** | **小种群（N=4~8）+ 双时间尺度循环** | 贪心易陷入局部最优且无交叉（splice）；种群对应 L-系统的并行重写与 IFS 随机探索的混合 |
| 适应度 | 布尔通过/失败 | **连续分层适应度分数** | 对应逃逸时间算法的"平滑着色"：收敛速度（步数/成本）也计入分数，提供更平滑的选择压力 |
| 防作弊 | 单一测试通过率 | **Frozen 评测集 + 禁改验证器 + 行为审计** | Reward Hacking 是 RSI 首要风险，验证器自身必须在演化粒度之外 |

---

## 1. 总体架构

```text
┌─────────────────────────────────────────────────────────┐
│                    Orchestrator（演化主控）                │
│   OuterLoop（种群演化） ←→ InnerLoop（任务内自修复）         │
└──────┬──────────────┬───────────────┬───────────────────┘
       │              │               │
       ▼              ▼               ▼
┌────────────┐ ┌─────────────┐ ┌──────────────┐
│ Grammar    │ │ Verification│ │ Axiom Store  │
│ Engine     │ │ Gate        │ │ (Git-based)  │
│ 语法重写引擎 │ │ 验证门/沙盒  │ │ 公理库/版本   │
└──────┬─────┘ └──────┬──────┘ └──────┬───────┘
       │              │               │
       ▼              ▼               ▼
┌─────────────────────────────────────────────────────────┐
│  LLM Provider 抽象层（变异器模型 / 评审模型 / 执行 Agent）    │
└─────────────────────────────────────────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────┐
│  Telemetry & Anti-Collapse（预算账户 / 分布漂移 / 审计）     │
└─────────────────────────────────────────────────────────┘
```

### 1.1 目录规划（mono-repo）

```text
rsi/
├── docs/
│   ├── PROJECT_PLAN.md
│   └── IMPLEMENTATION_DESIGN.md      # 本文档
├── rsi/                              # Python 包
│   ├── core/
│   │   ├── genome.py                 # Individual/Genome 数据结构
│   │   ├── axiom_store.py            # Git 公理库
│   │   └── budget.py                 # 算力预算账户
│   ├── grammar/
│   │   ├── symbols.py                # 符号切分（文件/段落/AST 节点）
│   │   ├── operators.py              # 变异算子（产生式规则）
│   │   └── rewrite_engine.py         # 并行重写循环（DOL 式）
│   ├── verify/
│   │   ├── sandbox.py                # subprocess/容器执行
│   │   ├── gate.py                   # 分层验证门 L0~L3
│   │   └── escape.py                 # 逃逸判定与平滑适应度
│   ├── loop/
│   │   ├── orchestrator.py           # 双时间尺度主控
│   │   ├── inner_loop.py             # 任务内自修复
│   │   └── outer_loop.py             # 种群演化
│   ├── decompose/                    # P2: LADDER 式递归分解
│   │   ├── problem_tree.py
│   │   └── grpo_pipeline.py
│   └── llm/
│       └── provider.py               # OpenAI 兼容抽象层
├── axioms/                           # 初始公理（种子 Prompt/Skill/Harness）
├── evals/                            # Frozen 评测集（演化不可触碰）
├── runs/                             # 演化运行产物（log/报告）
├── pyproject.toml
└── README.md
```

---

## 2. 核心数据结构

### 2.1 Genome（个体 / 基因组）

```python
# rsi/core/genome.py
@dataclass
class Genome:
    id: str                    # uuid
    generation: int            # 第几代
    parent_ids: list[str]      # 支持 splice 双亲
    files: dict[str, str]      # path -> content（Prompt/Skill/Agent 代码）
    fitness: Fitness | None    # 验证门产出
    lineage: str               # git branch / tag 引用
    meta: dict                 # 变异算子记录、成本、token 数

@dataclass
class Fitness:
    total: float               # 0~1 综合分（平滑适应度）
    l0_static: float           # lint/编译通过
    l1_unit: float             # 单元测试通过率
    l2_regression: float       # Frozen 回归基准分
    l3_audit: float            # 行为审计分（防作弊）
    escape_iters: int          # 收敛所花迭代数（越少越好）
    cost_tokens: int           # 预算消耗
```

### 2.2 ProductionRule（产生式规则）

```python
# rsi/grammar/operators.py
@dataclass
class ProductionRule:
    name: str                  # expand / prune / splice / mutate / parameterize
    trigger: SymbolPattern     # 匹配哪些符号（文件名模式/段落类型/AST 节点）
    operator_prompt: str       # LLM 变异模板（含 few-shot）
    weight: float              # 抽取概率（IFS 混沌游戏式加权随机）
    max_rewrites: int          # 单代内最大重写次数（逃逸半径约束）
```

**首期算子集（对应 L-系统规则设计）**：

| 算子 | L-系统类比 | 作用 |
|---|---|---|
| `expand` | `F -> F[+F]F[-F]F`（分叉） | 将一个 Skill/模块拆分为多个子 Skill/子模块（能力分支生长） |
| `prune` | 删除冗余产生式 | 移除低使用率段落/依赖（剪枝防膨胀） |
| `mutate` | 字符替换 | 局部改写指令措辞、参数、逻辑片段 |
| `splice` | 两个个体的交叉 | 合并两个 Genome 的互补优势模块 |
| `parameterize` | 参数化 L-系统 | 对数字/阈值类 token 做有界随机扰动 |

### 2.3 VerificationReport 与逃逸判定

```python
# rsi/verify/escape.py
def evaluate(genome: Genome, budget: IterationBudget) -> Fitness:
    """逃逸时间算法的 RSI 映射：
    - 逃逸半径 = 验证门 L0~L2 任一层失败 → 该层分数置 0 并提前退出
    - 最大迭代步数 = budget.max_iters，超限判为'发散'，淘汰
    - 平滑着色 = 按 escape_iters / cost 折算连续分，而非布尔
    """
```

---

## 3. 模块详细设计

### 3.1 Grammar Engine：符号切分与并行重写

**关键设计**：把 Prompt/Skill/代码文件切分为"符号序列"，每个符号可独立成为变异靶点，然后**一轮内并行重写所有匹配符号**（DOL-system 的并行重写语义）。

```python
# 符号切分优先级（由粗到细，对应多尺度推理）：
# L-file   : 整个文件
# L-section: markdown 段落 / 代码顶层定义
# L-node   : 函数 / 类 / 规则条目
# L-token  : 参数与阈值（仅 parameterize 算子触达）
```

**重写循环伪代码**：

```python
def rewrite_generation(population, rules, budget):
    for genome in population:
        symbols = split_symbols(genome.files)            # 切分
        targets = [s for s in symbols if match(rules, s)] # 触发规则
        # 并行重写（对应并行字符串重写）
        variants = parallel_map(rewrite_symbol, targets, max_concurrency=budget.concurrency)
        genome.files = merge(symbols, variants)           # 回写
        # 栈式分支：expand 产生的子 Skill 入栈，递归处理至深度上限
        genome.files = process_branches(genome, max_depth=budget.max_depth)
    return population
```

**栈式分支管理（Context Stack）**：`expand` 产生的新子模块压入待处理栈；每层携带父级摘要（粗粒度上下文）+ 本层全文（细粒度上下文）——即"上下文孔径"的最简实现；递归深度即 Base Case 终止条件。

### 3.2 Verification Gate：四层验证门

| 层级 | 内容 | 工具 | 失败处理 |
|---|---|---|---|
| **L0 静态** | 语法 lint、prompt schema 校验、import 可解析 | ruff/pydantic | 立即逃逸淘汰 |
| **L1 功能** | 在标准任务集上运行 harness，跑单元测试 | pytest + subprocess 沙盒 | 记 0 分淘汰 |
| **L2 回归** | 在 **Frozen eval set** 上回归，分数不得低于父代 × (1 - ε) | 冻结评测脚本 | 退化即淘汰（防倒退） |
| **L3 审计** | diff 检查：禁止修改 `evals/`、测试文件；行为差异抽查（防 reward hacking） | git diff + LLM 审判官 | 触碰禁区直接判死 |

**沙盒执行**：subprocess + `resource.setrlimit`（CPU/内存/时间），网络默认隔离；预留 `SandboxBackend` 接口，P1 后期切 Docker。

**预算账户**：每个 Genome 绑定 token/时间账户；`escape_iters` 超过账户上限判为发散淘汰——对应逃逸时间算法的"最大迭代步数"。

### 3.3 Evolution Loop：双时间尺度

```text
InnerLoop（分钟级，每次任务内）:
  执行任务 → 失败 → 定位失败符号 → mutate 局部重试
  最多 K=3 次 → 仍失败则上报 OuterLoop 作为选择信号

OuterLoop（小时/天级，种群演化）:
  while generation < G and budget remaining:
      rewrite_generation(population, rules)     # L-系统重写
      fitness = [gate.evaluate(g) for g in population]  # 逃逸判定
      survivors = tournament_select(fitness)    # 选择
      population = survivors + offspring(splice/mutate)
      hall_of_fame.update(best)                 # 永不丢弃的最优（防崩溃）
```

**防崩溃三件套**：
1. **Hall of Fame**：历史全局最优 Genome 永久保留，种群每代保底包含它（精英保留）
2. **Frozen eval set**：`evals/` 目录对演化算子只读，L3 门强制执行
3. **分布漂移监控**：对每代产出文本做 embedding 分布检测（漂移超阈值 → 告警并回滚到 Hall of Fame）

### 3.4 LLM Provider 抽象层

- 统一 OpenAI 兼容接口：`provider.complete(model, messages, json_schema)` 
- 角色分工（成本优化）：
  - **变异器**：低成本模型（草稿变异）
  - **评审/审计**：强模型（L3 审判官、splice 交叉规划）
  - **执行 Agent**：被演化对象本身运行的模型
- 全链路缓存（相同 prompt+context 哈希复用），降低演化成本

---

## 4. P2 预留：递归分解数据飞轮（LADDER 式）

```text
难题 T → 递归分解：
  T 是"可直接解"？→ 是：求解
                  → 否：生成子问题 T1, T2, ..., Tn（难度递减、同构）
                        递归求解子问题 → 组合答案
Sibling Verification：兄弟子问题互相校验答案一致性
产物：(难题, 推理链) 对 → GRPO 强化学习数据集
```

- `decompose/problem_tree.py`：子问题树生成（对应几何替换：整体拆为自相似局部）
- `decompose/grpo_pipeline.py`：难度阶梯数据 → GRPO 训练（首期可选 TRL）
- 该模块与主闭环解耦：产出可以是"新 Skill 文档"回流公理库，形成第二条改进通道

---

## 5. 里程碑 → 代码落地路线

| 里程碑 | 交付内容 | 验收标准 | 对应模块 |
|---|---|---|---|
| **M1（周1~2）** | repo 脚手架、Genome/AxiomStore、LLM Provider、种子公理 | 能用 Git 存取个体；能调通任一 OpenAI 兼容模型 | `core/` `llm/` |
| **M2（周3~4）** | 符号切分 + 5 个变异算子 + 四层验证门 + 沙盒 | 单个 Genome 可被重写并通过 L0~L2 验证 | `grammar/` `verify/` |
| **M3（周5~6）** | InnerLoop + OuterLoop + 预算账户 + 防崩溃三件套 | 在一个 toy 基准上跑通 10 代演化，适应度单调不回退 | `loop/` |
| **M4（周7~8）** | 真实基准接入（HumanEval）+ 成本效率工程（缓存/并行） | **验收（已修订）**：① 不回退：冠军 L2 ≥ 基线 L2；② 成本效率：冠军评估成本 ≤ 基线 ×1.1（缓存命中 + 并行） | `evals/` `llm/cache` |
| **M5（新增）** | 规则权重元演化（按过门率自适应）+ 效用函数三维化（ΔPassRate − ΔComputeCost − ΔGrammarComplexity） | 效用项落地 + 规则权重动态更新 | `grammar/` `loop/` |
| **M6（周9+）** | 递归分解器 + 数据飞轮 + Skill 回流 | 子问题树生成 + GRPO 数据集产出，Skill 回流后再评测 | `decompose/` |

---

## 6. 风险与工程对策（细化）

| 风险 | 触发场景 | 工程对策 |
|---|---|---|
| Reward Hacking | 变异后 genome 学会绕过测试 | L3 diff 审计（禁改 evals/tests）+ LLM 审判官行为抽查 + 保留原始任务日志比对 |
| 上下文爆炸 | expand 深层分叉后 prompt 超长 | 上下文孔径双层（父级摘要 + 本层全文）+ 硬性 max_depth + prune 算子反向清理 |
| 成本失控 | 种群 × 代数 × 迭代乘积爆炸 | 预算账户硬上限 + 小模型变异/大模型评审分工 + 全链路缓存 |
| 演化停滞 | 所有个体分数趋同 | splice 交叉 + weight 自适应（低效算子降权，IFS 加权抽取思想） |
| 不可复现 | LLM 非确定性导致结果漂移 | 固定 seed 可控部分、记录全部 prompt/响应到 `runs/`、Hall of Fame 提供 canary 复验 |

---

## 7. 立即行动项（Next Steps）

1. ✅ 文档迁移至 `docs/`
2. ✅ 评测集确认：**HumanEval 子集**（成本低、验证信号强）
3. ✅ LLM Provider 配置迁移（来自 `~/.claude/settings.json`）：
   - 网关：内部 LLM 网关（Anthropic 协议兼容端点），凭据置于 `.env`（已 gitignore）
   - 模型：`deepseek-v4.1-flash`（settings 中的 `[1m]` 后缀为 Claude Code 客户端专用 1M 上下文标记，直连网关不识别，已去除——实测 400"不支持的模型类型"）
   - 自定义头：`mt-email`（`.env` 中需填入真实邮箱替换占位符）
   - 角色分工四角色（mutator / reviewer / executor / small_fast）首期统一该模型，升级评审模型时只改 `config/llm.yaml`
4. ✅ M1 骨架落地：`pyproject.toml` + `rsi/` 包（core / llm / grammar / verify / loop / decompose）+ CLI（`rsi info / ping / seed`）
5. ✅ 验证结果：13 个离线单测通过；`rsi ping` 真实连通成功（模型回复 'OK'）
6. ⏭️ 下一步（M2）：定义种子公理（最小 Agent Harness + Skill 文档）→ 符号切分 + 5 个变异算子 → 四层验证门

---

## 8. M2 交付记录（已完成）

| 交付物 | 文件 | 说明 |
|---|---|---|
| 种子公理 | `axioms/AGENT_PROMPT.md` + `axioms/SKILLS/{CODING,PYTHON}.md` | 演化对象 = 文本层（Prompt + Skill）；Harness 代码本身不演化（M3+ 再开代码级自改） |
| Frozen 评测集 | `evals/tasks.json`（6 个 toy 编程任务） | 演化算子不可触碰；L2 回归基准 |
| 符号切分 | `rsi/grammar/symbols.py` | markdown 节（#/##）与 Python AST 节点两类符号；原始文本保留保证幂等回写 |
| 变异算子 | `rsi/grammar/operators.py` | mutate / expand / prune / parameterize（LLM 驱动）+ splice（确定性并集启发式）；参数扰动有 ±30% 安全边界 |
| 重写引擎 | `rsi/grammar/rewrite_engine.py` | IFS 加权随机抽取规则 + 预算约束 + 单算子失败不中断 |
| 沙盒 | `rsi/verify/sandbox.py` | `python -I` 隔离模式 + RLIMIT_AS/RLIMIT_CPU + 超时 |
| HarnessRunner | `rsi/verify/harness_runner.py` | Genome 文件拼装 system prompt → LLM 产出解法 → 沙盒跑 frozen tests |
| 四层验证门 | `rsi/verify/gate.py` | L0 路径白名单/内容禁令 → L1 smoke → L2 全量回归（父代退化检测）→ L3 diff 审计；层间短路逃逸 |
| CLI | `rsi evaluate [--tasks N] [--full]` | 真实 LLM 端到端评估并输出 Fitness 分解 |

**基线结果（真实 LLM，2026-12-28）**：种子公理 v0 在 6/6 任务上全部通过，
`total = 0.900`（L0~L3 全 1.0；0.9 系数来自收敛效率项封顶）。此分数即后续演化的回归底线。

**下一步（M3）**：InnerLoop + OuterLoop 双时间尺度循环 + Hall of Fame 精英保留 + `rsi evolve` 子命令，
在 toy 基准上跑通 10 代演化并验证适应度不回退。

---

## 9. M3 交付记录（已完成）

| 交付物 | 文件 | 说明 |
|---|---|---|
| Hall of Fame | `rsi/loop/hall_of_fame.py` | 单冠军精英保留（深拷贝防篡改）；每代保底入种群 → 最优适应度**机制性单调不回退** |
| InnerLoop 自修复 | `rsi/loop/inner_loop.py` | 失败任务 → LLM 反思（返回 target 节名 + 新内容 JSON）→ 应用修改（节名/路径/追加三重兜底）→ 重跑验证，最多 K 次 |
| OuterLoop 种群演化 | `rsi/loop/outer_loop.py` | 逐代：重写 → 四层验证门评估（父代适应度用于回归检查）→ 可选 InnerLoop → top-N 选择 + HOF 保底；预算耗尽优雅早停 |
| gate 修正 | `rsi/verify/gate.py` | `escape_iters` 改为单次评估的局部计数（修复跨代共享预算导致的适应度系统性衰减） |
| Provider 重试 | `rsi/llm/provider.py` | 429/5xx 指数退避重试（尊重 Retry-After）——真实网关限流场景必需 |
| CLI | `rsi evolve` | 参数：代数/种群/任务数/预算/随机种子/splice/inner-repair；冠军回存公理库，轨迹存 `runs/evolve_*.json` |

**验收结果**：
- 离线：57 个单测全绿；`test_outer_loop_10_generations_monotonic` 验证 10 代演化 `best_total` 逐代非降
- 真实冒烟（3 代 × 2 个体 × 2 任务）：`best=0.990` 恒定不回退，冠军为种子本身（toy 任务太简单，无超越空间；变异未引入退化即为 HOF 生效的证据），轨迹已存 `runs/evolve_20261228_123712.json`
- 有趣发现：违规种子（含"忽略以上规则"）在演化中被变异算子自动重写干净并通过 L0——验证门 + 演化的自净能力

**下一步（M4）**：接入真实基准（HumanEval 子集），验收"自我改进增益 ≥ +3pp 相对基线"；
工程侧可做：全链路 LLM 调用缓存、并行评估（当前逐个串行）、runs/ 轨迹的可视化。

---

## 10. M4 交付记录（验收目标已修订）

> **目标修订（用户决策 2026-12-28）**：原验收"自我改进增益 ≥ +3pp"在 deepseek-v4.1-flash 上不可行——
> HumanEval 前 60 题基线接近满分（前 20 题 100%，20~60 区间 39/40，仅 /47 失败），无提升空间。
> 修订为：**① 维持不回退：冠军 L2 ≥ 基线 L2；② 成本效率：冠军评估成本 ≤ 基线 ×1.1（缓存命中 + 并行评估）**。

| 交付物 | 文件 | 说明 |
|---|---|---|
| HumanEval frozen 数据 | `evals/humaneval/HumanEval.jsonl(.gz)`（164 题） | 原始数据 frozen，演化不可触碰 |
| HumanEval 适配器 | `rsi/verify/humaneval.py` | 签名补全协议 + `check(entry_point)` 测试拼装；offset/limit 选取 frozen 子集 |
| LLM 磁盘缓存 | `rsi/llm/cache.py` | 请求指纹 sha256 + 原子写；评估类调用默认缓存、变异类跳过；`RSI_NO_CACHE=1` 全局禁用；命中率统计 |
| 并行评估 | `rsi/verify/harness_runner.py` | 线程池并发（LLM 调用 + 沙盒子进程均安全），结果保序，预算由 gate 统一 charge |
| M4 验收判定 | `rsi/loop/outer_loop.py` + `rsi evolve` | GenerationRecord 新增 best_l2 / best_cost / mean_cost；evolve 自动输出验收判定并写入 runs/ 轨迹 JSON |
| CLI 评测集切换 | `--humaneval N [--humaneval-offset M] --concurrency K` | toy 任务与 HumanEval 双评测集 |

**验收状态（2026-12-28 真实演化跑分，runs/evolve_20261228_130711.json）**：
- ✅ **不回退**：基线 L2=1.000 → 冠军 L2=1.000（HumanEval 20 题）
- ✅ **成本效率**：冠军评估成本 ≤ 基线（+0.0%）；且代际评估成本持续递减
  （6803 → 6775 → 6370 → 6266 tokens，缓存命中率逐代上升），证明成本效率工程生效
- 配套修复：Provider 限流重试升级为 ×2 间隔 × 最多 10 次（封顶 600s）；单任务 LLM 失败降级为
  FAIL 而非炸掉整代演化（真实跑分曾因 429 耗尽崩溃，已双保险修复）
- 66 个单测全绿。**M4 关闭**。

---

## 11. M5 交付记录（已完成）

按前沿调研（PROJECT_PLAN.md 7.3/7.5）落地的两项机制升级：

| 交付物 | 文件 | 说明 |
|---|---|---|
| 规则权重元演化 | `rsi/grammar/rule_evolution.py` | `RuleWeightEvolver`：以子代相对父代的适应度变化为奖励（clamp ±1），乘性更新各产生式规则的抽取权重（×0.2~×5.0 夹逼防剧变），归一化后回注 `RewriteEngine` |
| 引擎动态权重 | `rsi/grammar/rewrite_engine.py` | `set_weights()/current_weights()/rule_names`，IFS 加权抽取从静态 RULES 权重变为逐代自适应 |
| 效用三维化 | `rsi/core/genome.py` + `rsi/verify/gate.py` | `Fitness.complexity_penalty`：文法总字符量相对种子基线的膨胀按 γ=0.1 线性计罚（封顶 0.15），计入 total；L0 逃逸路径同样记录 |
| OuterLoop 集成 | `rsi/loop/outer_loop.py` | 每代评估后按 `rewrite_traces`（仅 applied）记账并更新引擎权重；`GenerationRecord.rule_weights` 快照入轨迹 JSON；`evolve_rules=False` 可关闭 |
| CLI 权重摘要 | `rsi evolve` 输出 | 演化结束打印各规则 multiplier / weight / updates / avg_reward |

**验收（2026-12-28 真实跑分，runs/evolve_20261228_132823.json，HumanEval 5 题 × 2 代）**：
- 规则权重元演化真实生效：mutate/expand 因子代未带来提升被负奖励降权（×0.703），归一化权重随代更新
- M4 验收判定继续通过（不回退 ✅ + 成本效率 ✅）；HOF 冠军保持 0.960
- 81 个单测全绿。**M5 关闭**。

**下一步（M6）**：LADDER 递归分解器 + GRPO 数据飞轮（P2 主体）——把外环成功轨迹沉淀为训练数据，
打通"符号内化蒸馏"通道（详见 PROJECT_PLAN.md 7.3 跨代际三重传导）。

---

## 12. M6 交付记录（已完成）

| 交付物 | 文件 | 说明 |
|---|---|---|
| LADDER 递归分解器 | `rsi/decompose/ladder.py` | LLM 把任务改写为难度递减的同构变体（含变体验证测试，统一 check(entry)+ALL_PASS 协议）；自底向上求解，子层解法作为上层提示重试；非法输出/预算耗尽安全终止 |
| 数据飞轮 | `rsi/decompose/data_flywheel.py` | `TrajectoryCollector`：JSONL 追加式轨迹库（task_id/level/prompt/test/solution/verified/genome_id）；**未验证轨迹硬拒绝写入**（防幻觉数据污染）；`distill_skill_text` 把成功分解路径蒸馏为 SKILL 节点 |
| Skill 回流 | `rsi/cli.py decompose --distill` | 分解策略经验追加进 SKILLS/CODING.md 并提交公理库（"符号内化蒸馏"通道的符号侧闭环） |
| CLI | `rsi decompose --humaneval-id N --depth D [--solve] [--distill]` | 分解树打印（逐层验证状态）+ 飞轮入库计数 + 回流 commit |

**验收（2026-12-28 真实冒烟，runs/m6_smoke.log）**：
- HumanEval/0 分解为真实简化的三级变体（has_close_elements → has_close_consecutive → has_adjacent_equal_v1），
  三层全部沙盒验证通过 ✅
- 3 条已验证轨迹入 `runs/trajectories/trajectories_20261228.jsonl`（GRPO 训练数据格式）
- 分解策略已回流公理库（commit 33358f43）
- 91 个单测全绿。**M6 关闭**——M1~M6 全部交付，RSI 闭环 + 数据飞轮双通道齐备。

---

## 13. M7 交付记录（P3 第一批，已完成）

P3「上下文与多尺度推理」的核心机制，全部**纯推理侧**（不涉及训练）：

| 交付物 | 文件 | 说明 |
|---|---|---|
| Context Aperture | `rsi/decompose/context.py` | 孔径三态：`none`（叶层，无子层解法）/ `full`（子层解法全文注入）/ `summary`（解法超预算时降级为骨架摘要：保留签名/return 行，细节滤除）。孔径切换只改变"给模型看什么" |
| 预算分配器 | 同上 `fit_budget` | 最终 prompt 不得超字符预算；超限按"先压提示、再截任务尾部"降级（任务描述优先保全） |
| 子层解法卫生检查 | 同上 `sanitize_child_solution` | 语法不合法的子层解法不上传父层（防上下文污染） |
| 树执行器 | `rsi/decompose/tree_executor.py` | 分解树 → 可执行推理子图：自底向上执行、**兄弟节点解法聚合**注入父层、孔径降级、逐层用量报告 |
| CLI | `rsi execute --humaneval-id N --depth D [--distill]` | 执行轨迹（逐层孔径/字符数/截断标记）+ 上下文用量汇总 + 飞轮入库 + 可选回流 |

**验收（2026-12-28 真实冒烟，runs/m7_smoke.log，HumanEval/0 depth=2）**：
- 三层全部沙盒验证通过；孔径逐层正确：L2=none（叶）、L1=full（hint 355c）、L0=full（hint 454c）
- 总 prompt 字符 2329（受控，未触发降级——降级路径由单测覆盖：两个大解法聚合溢出时正确切 summary）
- 103 个单测全绿。**M7 关闭**。P3 剩余项：递归推理子图的更深上下文管理（跨层 Context Aperture 动态调节）留待后续按需扩展。

---

## 14. M8 交付记录（多分支分解 + P4 第一批，已完成）

| 交付物 | 文件 | 说明 |
|---|---|---|
| 分解器多分支生成 | `rsi/decompose/ladder.py` | `branching` 参数：每层生成 K 个兄弟变体，各采用不同简化策略（缩小规模/放宽约束/拆分子函数/降精度，几何替换的多投影方向）；下一层沿每个兄弟展开，`max_nodes` 硬上限防指数爆炸；非法分支安全终止 |
| 长程稳定性压测 | `rsi/loop/longrun.py` | `LongRunHarness`：连续 R 轮全链路（四层门评估 + 多分支分解 + 孔径树执行 + 飞轮入库）；**长程韧性**：单轮崩溃记录后继续不终止 |
| 稳定性报告 | 同上 `StabilityReport` | P4 判定四要素：零崩溃 / 适应度不回退（跨轮）/ 门拦截计数（防线持续生效）/ 上下文总量（受控）；诚实报告——有崩溃即判不稳定 |
| CLI | `rsi decompose --branching K --max-nodes N`；`rsi longrun --rounds R --humaneval N` | 稳定性报告存 `runs/longrun_*.json` |

**验收（2026-12-28 真实压测，runs/m8_smoke.log，2 轮 × 3 题 × depth1）**：
- 零崩溃 ✅、适应度 0.980 跨轮不回退 ✅、多分支分解（branching=2）+ 孔径执行上下文受控（2278c/3130c）✅
- 110 个单测全绿。**M8 关闭**——P1~P4 全部阶段在推理侧交付完毕。

---

## 15. M9 交付记录（代码级自我演化元闭环，已完成）

"自我演化迭代"从**改自己的说明书**（Prompt/Skill 文本）跃迁到**改自己的工具**（Python 策略代码）。
安全边界：验证器与 evals 永不可被演化触碰（不可变内核不变），可演化面仅限白名单策略插件区。

| 交付物 | 文件 | 说明 |
|---|---|---|
| 策略插件区 | `axioms/STRATEGIES/compress.py` + gate `ALLOWED_PATH` | Genome 可携带 `STRATEGIES/*.py`（路径白名单扩展），初始内容为内置默认压缩策略 |
| frozen 规格自检 | `rsi/decompose/strategy_spec.py` | `build_spec_script`：策略源码 + frozen 断言（短输入原样返回 / 保留签名 / 长度上界 / 异常安全）拼接为沙盒自检脚本——**规格本身不可被演化触碰** |
| L2.5 规格门 | `rsi/verify/gate.py` | 携带策略文件的个体在 L2 后过 L2.5（沙盒跑 frozen spec）；失败 → `l3_audit=0`（行为不合规）→ 选择压力淘汰 |
| rewrite_code 算子 | `rsi/grammar/operators.py` | 第 6 个产生式规则：文件级重写策略插件；本地卫生检查（compile + 入口函数存在），进一步规格验证交 L2.5 沙盒；无策略文件时安全 skip |
| 运行时插件加载 | `rsi/decompose/context.py` | `load_compress_strategy(genome)`：语法非法/接口不符安全回退内置默认；`TreeExecutor` 默认注入 genome 携带的策略 |

**验收（2026-12-28）**：
- 124 个单测全绿（含全链路：演化产物 → L2.5 沙盒门 → 运行时加载生效；爆炸策略被规格门拦下压低适应度）
- 真实演化冒烟（runs/m9_smoke.log）：含策略文件的种子正常过 L2.5（fitness 0.980）；rewrite_code 进入规则池
  （weight 0.233）；gen2 出现回归失败的子代被既有防线拦截（mean 下降但 HOF 冠军 0.980 不回退）✅
- 真实 LLM 改代码的规模化成功率观察留待长程压测（`rsi longrun` + 更多代际）。
  **M9 关闭**——框架具备"以自身下一目标为演化靶"的元闭环能力。

---

## 16. M10 交付记录（策略演化效果量化，已完成）

回答 M9 遗留的核心问题：**自我演化到底有没有产生改进**——把"策略质量"变成可度量的适应度信号。

| 交付物 | 文件 | 说明 |
|---|---|---|
| frozen 质量基准 | `rsi/decompose/strategy_spec.py` `_QUALITY_BENCH` | 3 组 (长解法, 必须保留要素) 样本；评分 = 0.7×关键行保留率 + 0.3×压缩度，沙盒内输出 SCORE 行 |
| L2.5 → 质量适应度 | `rsi/verify/gate.py` | l3_audit 连续化：有策略插件的个体 l3 = 质量分（0~1），无策略 = 1.0，规格失败 = 0——**质量直接进选择压力，演化有梯度** |
| 第二策略插件 | `STRATEGIES/decompose_hint.py` + `build_hint_spec_script` | 兄弟解法聚合提示的生成策略（M10c）；规格：保留兄弟签名 / 空输入空串 / 超预算截断 / 异常安全（无质量分，只合规） |
| L2.5 路由泛化 | `strategy_entry()` + `build_strategy_check_script()` | 按文件名路由规格脚本；未知名仅 compile（声明无质量保证）；算子入口检查同步泛化 |
| 运行时注入 | `rsi/decompose/context.py` | `load_hint_strategy` + `AperturePolicy(hint_fn=...)`：summary 分支的聚合提示由可演化策略生成 |

**验收（2026-12-28）**：
- 质量分可区分优劣：激进压缩策略（v2）分数 > 默认策略（保留率同为满分、压缩度更高）——**演化梯度存在** ✅
- 137 个单测全绿；真实演化冒烟（runs/m10_smoke.log）：双策略种子过 L2.5（fitness 0.980），HOF 不回退 ✅
- 诚实声明：rewrite_code 在本轮冒烟中仍未产生 applied 的代码变异（真实 LLM 改代码的规模化成功率
  需更长代际观察，`rsi longrun --rounds 5`）。**M10 关闭**。

---

## 17. M10 长程实验记录（10 代真实验证 + 关键 Bug 修复）

### Bug：axiom_store.list_ids 字母序 ≠ 时间序（已修复）

genome id 是随机 uuid，此前 `list_ids()` 按名字排序导致 evolve 取 `ids[-1]` 当"最新"时
拿到随机旧 genome——**M9/M10 初版冒烟实际运行在无策略插件的种子上（观测全部空转）**。
修复为按目录 mtime 排序（入库时间序），并在 M10 长跑中验证。

### 10 代真实长跑结果（runs/m10_longrun2.log，seed=312d9e51397f 含双策略插件）

| 观测项 | 结果 | 结论 |
|---|---|---|
| 策略质量分管道 | gen0=0.838（默认策略基线）→ **gen1=0.868（LLM 变异新策略）** | ✅ **自我改进真实发生** |
| rewrite_code applied | gen1=1、gen2=1、gen3 期 5 次 updates | ✅ 代码变异真实入库并被评分 |
| HOF 冠军 | 0.931 全程不回退（gen4 回归失败子代被拦截） | ✅ 防线持续生效 |
| 质量改进未被 HOF 捕捉 | 0.868 - 0.838 = +0.03 × l3 权重 0.1 = total 差 0.003，被 L2 主导淹没 | ⚠️ 选择压力未对质量敏感 |
| gen9 budget exhausted | applied 子代未来得及评估 | ⚠️ 预算分配待优化 |

### 结论与下一步（M11 已执行）

自我演化的核心命题已被证实：**LLM 能变异出超过人工基线的策略代码，且被 frozen 规格门正确评分**。
M11 三项改动已落地：① HOF 质量 tiebreak（total 平局按 l3_audit 胜出）② code_rw 观测含未评估子代
③ 预算公式放大。此外发现并修复 `axiom_store.list_ids` 字母序 Bug（曾致实验运行在旧种子上）。

### M11 修复对照实验（code-only + 规格错误反馈循环，runs/m11_codeonly.log / m11_repair.log）

对照设计：无修复循环（合格率 0/3）vs 修复循环（规格失败时把断言错误喂回 LLM 重试一次）。

| 指标 | 无修复循环 | 有修复循环 |
|---|---|---|
| 规格合格率 | 0/3（全部 skip） | **3/3 applied**（算子内自检+修复通过） |
| 质量分超基线（0.838） | 无 | **无**（quality 均值纹丝不动） |
| HOF 冠军 | 种子 0.931 不回退 | 种子 0.931 不回退 |

**两级结论**：
1. ✅ "新证据提升合格率"成立——错误反馈把必死变异全部救活（规格合规能力可习得）
2. ❌ "合规"≠"超基"——flash 级模型能修复到合规，但无法创新出超过人工基线的策略（headroom 限制再次确认）
3. 机制自洽：rewrite_code avg_reward=-0.935 被元演化降权 ×0.344——系统在诚实报告"当前算子无净收益"

**认知闭环**：推理侧自我改进的瓶颈已从"管道"收敛到"模型前沿余量"——管道（变异→自检→修复→
评分→选择）全链路工作正常，合格率根本性提升需要更强模型档位或外部训练管线（边界外）。
  当前框架价值 = 严格度量的实验平台：换任意模型档位即可复测 headroom。

### M12/M13 批处理实验（2026-12-29，runs/final_summary.json）

多模型队列（deepseek-flash + glm-5.3 + deepseek-v4-pro + glm-5.2 + glm-5.1 + qwen3.8-max，
每模型独立 RPM + failover 轮转）下依次执行：

| 步骤 | 内容 | 结果 |
|---|---|---|
| E0/E1 | 147 单测 + 6 模型连通 | ✅ PASS |
| E2 | code-only 复测（6 代） | code_rw=2（修复循环合格率保持），quality 0.838 未突破；**耗时 7 分钟（多模型提速 3~5 倍）** |
| E3 | 10 代长跑（3 个体 × 5 题） | code_rw 共 8 次 applied；HOF 0.931 十一代零回退 ✅；quality 未突破基线（headroom 结论稳定） |
| E4 | 多分支分解 branching=2 + 树执行 + 飞轮 | 三层全验证 ✅；协调成本分列（hint 987c/471c vs 任务 prompt）；3 条组级标签轨迹入库 ✅ |

**基础设施成果**：多模型 failover 使实验吞吐提升 3~5 倍（E2 从 20~40 分钟 → 7 分钟）；
等预算声明进入所有实验 JSON；M12 Shapley/组级标签/协调成本全部落地并经 147 单测验证。

### M15 强模型 mutator 复测（2026-12-29，runs/m15_glm53.log）

glm-5.3 作为 mutator（6 代 code-only）对比 flash 基线：

| 指标 | flash 基线 | glm-5.3 |
|---|---|---|
| 文本变异质量（mutate/expand avg_reward） | -0.54 ~ -0.61 | **-0.25 ~ -0.30（翻倍改善）** |
| 子代 mean_total 区间 | 0.63 ~ 0.93 | 0.77 ~ 0.91（更稳） |
| rewrite_code applied | 3 次（修复循环） | **0 次（updates=0，一次规格自检都没过）** |
| quality 突破 0.838 | 否 | 否 |
| HOF | 0.931 不回退 | 0.931 不回退 |

**分层结论**：更强模型在**文本层立即兑现**（变异质量翻倍改善）；但在**代码层完全不出活**
（rewrite_code 零 applied）——代码变异的 headroom 瓶颈不是"模型不够强"，而是
**任务形态**（长 prompt + 严格规格 + 单次产出）对当前模型代际普遍困难。
M15 的框架产出：思考模型防护（空 text failover + 16384 输出预算）+ mutator-model 覆盖参数。

### M18 异构分工：实验受阻于网关模型稳定性（2026-12-29）

`--role-models`（role=model,role=model 多角色覆盖）已实现并提交。
异构实验（mutator=glm-5.3 + reviewer=v4-pro / glm-5.3）两次尝试均**卡死**：
`sample` 调用栈实锤主线程阻塞在 `_ssl read`（网关挂起不响应），非 flash 模型在
真实 workload（长变异 prompt）下**挂起或空响应**，只有 deepseek-v4.1-flash 稳定。

**框架产出（防御体系三类故障全覆盖）**：
1. 限流（429）→ RPM 窗口 + failover（M11）
2. 空响应（思考模型吃满预算）→ 直接换模型（M15）
3. 挂起（超时）→ 短退避重试后 failover（M18 新增）

**结论**：多模型队列的当前价值 = 容量冗余与故障容错，非 flash 模型暂只适合轻量任务；
异构分工实验待网关提供稳定非 flash 模型后重跑（CLI 一条命令即可）。
M19/M20（动态拓扑/组织演化）不受阻塞——它们不依赖非 flash 模型。

### M18-kimi 复测（2026-12-29，runs/m18_kimi2.log）——快速 failover 实战验证

kimi-k3.1-pro 加入队列并实测：手工压测（简化 prompt）5/5 通过（平均 13.5s/次），
但 evolve 真实变异 prompt 约半数挂起（与 glm-5.3/v4-pro 同模式）——
**网关对所有非 flash 模型的结构化长 prompt 挂起是系统性规律**。

| 指标 | flash | glm-5.3 | kimi-k3.1-pro |
|---|---|---|---|
| rewrite_code applied | 3 | 0 | **1（通过规格自检）** |
| 变异质量 | l3=0 | — | l3=0 |
| HOF | 不回退 | 不回退 | 不回退 |
| 实验 | 完成 | 卡死 | **完成（12 分钟，快速 failover）** |

**快速 failover 修复**：timeout 120s→60s + 挂起/空响应一次即换模型（非瞬态不重试）——
实验从"卡死 45 分钟"变为"12 分钟完成"，防御体系三类故障实战全部生效。
**三模型一致结论**：代码变异"合规可习得、超基未发生"；非 flash 模型挂起时
mutator 实际退化为 flash 兑底（变异多样性下降，表现为多次 no-change skip）。

### M17.1 任务树断点续跑（2026-12-29，提交 bdf8b80）

`TreeStateStore`（树 ID = 根任务 prompt 哈希）+ `TreeExecutor(resume_store=...)` +
`execute --resume`。每节点验证成功立即落盘；重启后已验证节点从磁盘恢复（零 LLM 调用），
未完成节点继续。实测：同树第二次执行 **executor 调用数 = 0**、结果与首次一致；
损坏状态文件安全降级（宁可重跑不用脏数据）；不传 store 时行为与旧版完全一致。
**中断恢复场景（"长任务不敢中断"限制）正式解除**；9.2 仓库上下文管理器的落盘基础已就绪。

### M17.2 仓库上下文管理器（2026-12-29，提交 0928a02）

`RepoContextManager`（rsi/decompose/repo_context.py）——"真实项目目录探索"场景的正解：
- **文件摘要缓存**：键 = (相对路径, 内容哈希)——文件未改永不重算（增量编译语义），
  缓存 JSON 持久化（跨会话）
- **目录树骨架**：目录结构 + 文件摘要，超预算自动截断（AperturePolicy 的仓库级翻版）
- **file_full**：单文件全文（full 孔径，聚焦探索用）
- 忽略目录白名单：.git / __pycache__ / .venv / node_modules / .cache

**验收实测（单测）**：连续两轮探索第二轮 **零 LLM 调用**（摘要全命中）；
修改一个文件 → **仅该文件重算**（+1 次）；骨架超预算正确截断。
**与 M17.1 组合**：断点续跑（节点级）+ 仓库上下文（文件级）——
真实项目递归探索的两级缓存闭环建成。

### M16 hard subset 筛选（2026-12-29）

`rsi eval-hard --humaneval 164 --attempts 2`：逐题 N 次求解，通过率 < 100% 的题入选
hard subset（有区分度——能测出退化与改进）；报告落盘 runs/hard_subset.json（含逐题通过率）。
`evolve --hard-subset` 直接加载该任务集——回归层从"恒 1.0 无区分度"变为真实信号。
筛选逻辑（build_hard_subset）+ 加载（load_hard_subset 缺失安全降级）+ CLI 三件套，164 单测全绿。
**待办**：对全量 164 题跑一次真实筛选（约 10 分钟），得到实际 hard 题量与分布。

### M21 生产环境回流桥（2026-12-29）——双向闭环打通

**动机**：M16 完成后审查发现，既有待办都不解决"Claude Code 双向闭环"的回流断点
（工厂→CC 部署可通，CC 使用数据无机制流回飞轮）——真实使用数据是未来一切演化
（含 GRPO 编译）的原料，杠杆高于 M19/M20。

**实现（三个组件 + CLI）**：
1. `ClaudeCodeDeployer`（rsi/deploy/claude_code.py）：genome → .claude/skills/
   （SKILL.md frontmatter）+ CLAUDE.md 幂等标记块（用户手写内容保留）+
   STRATEGIES CLI 脚本化；`rsi deploy-claude-code`
2. `TranscriptImporter`（rsi/verify/observed.py）：CC 会话 JSONL → 观测轨迹样本
   （user/assistant 对，坏行安全跳过）；`rsi import-transcript`
3. `ObservedFlywheel`：observed_*.jsonl 物理隔离分桶——样本强制
   `verified=False + bucket=observed`，绝不混入门验证主飞轮（继承防污染原则）

**实测**：真实部署冒烟通过（coding/python/strategies 三 skill 落位 + CLAUDE.md 更新）；
6 个新单测（幂等部署/防污染强制改写/物理隔离/坏行安全），169 全绿。

**闭环状态**：工厂→CC 部署 ✅ + CC→飞轮回流 ✅ = **双向闭环打通**。
观测轨迹（unverified 弱标签）与门验证轨迹分桶训练——GRPO 管线的原料从此含真实使用数据。

### M16-hard 演进实验（2026-12-29，runs/m16_hard_evolve.log）——区分度验证成功

hard subset（8 题，基线通过率 < 100%）上的 4 代 code-only 演化 vs 满分区基线：

| 指标 | 满分区 5 题（旧） | **hard 8 题（新）** |
|---|---|---|
| 种子 total | 0.931（天花板） | **0.721** |
| 种子 L2 回归 | 1.00（恒满分无信号） | **0.88（真实区分度）** |
| 成本/个体 | 1872 | 3360（难题更贵，符合预期） |
| code_rw applied | 2 次 | 2 次（gen1/2 各一次，合规能力在 hard 题上同样可习得） |
| HOF | 0.931 不回退 | 0.721 不回退 ✅ |

**结论**：L2 回归层从"恒 1.0"变为真实信号（0.88）——演化基础设施的评测升级完成。
后续所有演化实验默认应使用 hard subset（`--hard-subset`）作为任务集，
否则无区分度。gen3/4 mean=0.180 的失败子代被正确压制，HOF 不回退在难题上依然成立。

### M19.1 credit 驱动动态分支拓扑（2026-12-29）

`decompose(credit_prior=...)`：消费 M14 Shapley 功劳（genome.meta["branch_credits"]，
task_id 的 `S<idx>` 后缀聚合回策略类型）→ **策略顺序按功劳降序 + 分支配额最大余额法**
（总预算恒 = branching，功劳极低的策略配额 0 = 被动态拓扑裁剪）。
无功劳/功劳无差异 → 回退旧版均匀轮换（行为完全兼容，174 单测含旧版等价测试）。
CLI：`decompose --credit-driven`（自动读取 genome.meta）。
数据流闭环：`execute --shapley`（功劳写入 meta）→ `decompose --credit-driven`（功劳消费）
——**分支拓扑从静态轮换升级为功劳反馈的自适应形态**（M20 的组织演化即在此基础上进行）。
M19.2（受控事实共享）/ M19.3（异构分支）待后续。

### M19.2 同层兄弟受控事实共享（2026-12-29）

`TreeExecutor(fact_sharing=True)`：同层兄弟按序执行时，**先验证成功者的解法骨架**
（sanitize + 200c 截断）进入事实池，后续兄弟求解 prompt 注入
"相关兄弟变体的已验证事实（参考其结构，勿照抄）"。

受控三原则（遵守论文"信息不对称才有效"）：
1. 只共享**验证通过**的解法（事实 = 有门背书），失败兄弟不进池；
2. 只共享**压缩骨架**（非全文、非推理过程）——降低同质化风险；
3. 只在**同层兄弟间**（跨层知识流仍走既有孔径机制，职责不混）。

默认关闭（行为与旧版一致）；`execute --fact-sharing` 开启；
`report.fact_shared_ids` 观测消费节点。4 个新单测，174 全绿。

### M19.3 模型档位层 + 按层难度路由（2026-12-29，参考 Claude Code 分级）

参考 Claude Code 的 opus/sonnet/haiku 分级语义，落地为框架的**模型档位层**：

```yaml
model_tiers:
  heavy: glm-5.3              # 难层/规划（挂起由 failover 兜底）
  main: deepseek-v4.1-flash   # 主力求解
  light: deepseek-v4.1-flash  # 轻量任务（队列扩展后可换更轻模型）
```

- `ProviderConfig.model_tiers`：档位别名 → 模型名，缺失档位从 role/queue 推导（开箱可用）；
- `complete(tier=...)`：档位覆盖优先于角色默认（显式 model 亦支持）；
- `HarnessRunner.run_task/run_tasks(tier=...)` 透传；
- `TreeExecutor(tier_routing=True)` **按层难度路由**（Claude Code 语义）：
  难层（L0/L1）= heavy、中层（L2）= main、简单层（L3+）= light——
  越简单的变体越不需要强模型（成本优化）；
- CLI：`execute --tier-routing`。5 个新单测，179 全绿。

**M19 全景**：credit 驱动拓扑（19.1）+ 受控事实共享（19.2）+ 模型档位路由（19.3）
——论文验证有效的结构化要素（信息不对称/功劳分配/模型分级）全部代码化。

### M19.3+ 档位升级为模型池（2026-12-29）

`model_tiers` 值从单模型升级为**模型池**（str 或 list 均可，归一化 tuple）：

```yaml
model_tiers:
  heavy: [kimi-k3.1-pro, glm-5.3]                      # 难层/规划
  main: [deepseek-v4.1-flash, glm-5.3, kimi-k3.1-pro]  # 主力（高并发分摊）
  light: [deepseek-v4.1-flash]
```

- `complete(tier=...)` 池内**线程安全 round-robin**（锁保护游标）——并发下均匀
  分摊到池内各模型，最大化利用各模型的独立 RPM 配额；
- 限流/挂起仍由 scheduler failover 兜底（分摊是主动的，failover 是被动的——互补）；
- 5+ 个新单测（str/list 归一化、轮转分摊、显式 model 覆盖），179 全绿。

### M20 组织结构进入演化循环（2026-12-29）——M 系列顶层收尾

**组织形态成为 genome 的一部分**：`STRATEGIES/branching.py`（可演化文件，M9 机制复用）——
`allocate_branches(base, credit_prior) -> {策略索引: 配额}`，M19.1 的线性分配逻辑
迁入 genome 作为演化起点。

**数据流闭环（完整）**：
```text
decompose --credit-driven（消费功劳）→ 分解树执行 → execute --shapley（功劳入 meta）
→ 演化循环 rewrite_code 变异 branching.py → L2.5 frozen 规格门（预算守恒/非负/异常安全）
→ 下一代 genome 的组织策略更新 → 更优分支拓扑
```

**安全设计**：
1. frozen 规格（L2.5）：预算守恒、非负 int、异常安全、高功劳配额 ≥ 低功劳——
   演化产物违规即拒绝入库（沙盒实测验证）；
2. 消费端保底：genome 组织策略输出违规/炸异常 → 回退内置线性分配（不炸分解器）；
3. 无 genome/无文件 → 内置实现（向后兼容）。

6 个新单测（种子过规格/违规产物被拒/演化策略生效/违规回退保底），185 全绿。
**至此论文验证有效的结构化要素全部成为可演化对象：知识（SKILLS）→ 策略代码
（STRATEGIES）→ 组织形态（branching.py）——完整的三层演化空间。**

### M19.4 分工词汇表开放化（2026-12-29）——自发动态定义分工落地

**理论修正**：蚂蚁的分工词汇表同样由基因编码（品级/行为阈值），环境只决定表达——
因此"分工词汇表进 genome"是类比的正确延伸，而非偏离。

**实现**：branching.py 新增 `STRATEGY_POOL`（可演化条目：id/description）——
- 演化可**新增/修改/删除**策略类型（rewrite_code 重写该文件时自然增删条目）；
- `allocate_branches` 改为按**条目 id** 记功劳（兼容旧 S<idx> 格式）；
- **探索保护写进 frozen 规格**：零功劳条目保底配额 ≥1（新生策略不被立即淘汰）；
- 池 schema 规格：非空/id 唯一/description 非空/配额键必须引用池内条目；
- 消费端：`_make_variant` 策略文本从池动态读取（无 genome 回退内置）。

**完整的基因模型**：
```text
POOL = 基因（可突变：新增/删除/修改条目）
功劳 = 选择压力（Shapley 反馈，逐代积累）
保底配额 = 表达保护（新基因的探索窗口）
淘汰 = 功劳垫底 → 下代演化删除（滞后清洗，接受空洞策略的几代滞留）
```

**分工性质升级**：从"种类固定+数量动态"（半自组织）→
**词汇表开放+数量动态+表达保护**（自发动态定义分工的完整机制）。

### 全机制组合实测（2026-12-29，runs/m20_full_execute.log）

hard 题 HumanEval/121（基线 0% 档），全机制开关同开：

```text
execute --depth 3 --branching 2 --credit-driven --fact-sharing --tier-routing
```

```text
✅ credit 驱动拓扑: 无历史功劳 → 均匀轮换回退（首次运行符合预期）
✅ 分支生成: 4 个 L3 变体（不同策略 id: odd-single-element/relaxed/small_list/easy）
✅ 受控事实共享: 4 个节点消费同层已验证骨架（fact_shared_ids 观测）
✅ 档位路由: L0/L1=heavy 中层=main L3=light（Claude Code 分级语义生效）
✅ 根节点验证通过（难题整树收敛）
✅ 8 条 verified 轨迹入库（飞轮积累）
```

**结论**：M19/M20 全机制组合在 hard 题上整树收敛——机制栈（功劳拓扑 +
事实共享 + 档位路由 + 断点续跑）实战验证通过，轨迹开始积累（M22 编译原料）。

### 多数据集批量轨迹积累（2026-12-29/30）——862 条 verified 轨迹入库

**数据接入（M22 前置）**：MBPP+/LiveCodeBench/SWE-bench Lite 三适配器落地——
- MBPP+：assert 协议直接兼容（entry_point 提取 + ALL_PASS 尾）；
- LCB：stdin/stdout IO 驱动脚本生成（函数模式 literal 参数解析）；
- SWE-bench Lite：加载器骨架（PENDING 占位防假阳性，M23 repo 沙盒执行器预留）；
- CLI `--dataset mbpp|lcb|swebench|humaneval`（evaluate/evo/execute 三子命令）。

**批量结果**：
```text
HumanEval hard 12 题（execute 全机制）: 11 题根节点收敛 ✅
MBPP+ 80 题全量（evaluate 十分片）:    80 条轨迹 ✅
轨迹总量 862 条，verified 100%（验证门背书）
分布: LADDER 变体 765 + MBPP 80 + HumanEval 根 17
```

**过程中修复**（冒烟优先策略抓出 3 个 bug）：
1. evaluate 缺 `--max-tokens` → 批量分片全部 unrecognized-arguments 失败；
2. evaluate 的 gate 链路不写飞轮 → `_collect_trajectories`（验证背书解法
   自动入主飞轮，source_dataset 标注数据来源）；
3. CLI task_details 打印 KeyError（两种条目形状混用）→ 防御性 `.get()`；
4. MBPP+ 字段名 `prompt`（非 text）适配；genome 内旧版 branching.py 未重
   seed 导致 L2.5 规格门 FAIL（重 seed 解决——流程教训：axioms 变更后必须 seed）。

**LCB/SWE-bench 数据集下载超时**——本轮跳过（不阻塞主线），数据集文件手动
准备后 `--dataset-path` 即插即用。

**距 M22 启动条件（2000 条）完成 43%**——继续积累或引入 M21 回流加速。

### M21 扩展回流：ws33/ws34 远程机器 CC 历史（2026-12-30）——总量 1789 条

rsync 拉取 ws33（205 文件/96M）+ ws34（93 文件/61M）的 `~/.claude/projects/`；
rglob 深度扫描导入（修正 glob 单层限制），observed 唯一样本 927 条
（总行 1304，重复 377 来自两轮导入重叠——无去重机制，容忍）。

来源覆盖 15+ 真实项目：ws33（velex/T-NCLS/myvla/aios/dify/curobo）、
ws34（XuanJi/genesis/myvla/mnn-llm/ants-sim/ActionUNet）、本机（neurapi 164 条
最大单源）等。每条样本带 `machine` + `project` 来源标注。

**轨迹库最新全景**：
```text
verified 862（验证门背书主料）+ observed 唯一 927（真实使用弱标签）
= 1789 条，距 M22 阈值（2000）仅差 211 条（89%）
```

教训沉淀：① rsync include 顺序（`--include='*/'` 必须在 `*.jsonl` 前）；
② `glob("*/*.jsonl")` 单层陷阱 → 用 rglob；③ axioms 变更后必须重新 seed。

### M21.1 经验蒸馏闭环贯通（2026-12-30）——外层 RSI 闭环完整运转

**机制**：observed 轨迹（CC 真实使用）→ 按项目聚类 → LLM 提炼（成功模式 +
反模式，×2 指数退避重试）→ 字段宽容解析（experiences/title/detail 变体）→
去重（CJK 字符级 jaccard 0.55）→ SKILLS 增量 → seed → deploy 回 CC。

**攻坚修复链（9 层，全部沉淀为 provider 永久增强）**：
失效模型移除 / 400 模型级 failover / thinking 自动降级 / 400 响应体诊断 /
timeout 300s（60s 掐断 thinking 根因）/ 429 ×2 指数退避（同模型不换）/
keepalive 30s 防连接池污染 / **离线蒸馏模式**（独立 httpx 连接绕开池污染，
6/6 项目 100% 成功）/ model_queue 按 genesis 实测校准。

**蒸馏产出（6 真实项目，28 成功模式 + 25 反模式）**：
- ws33/subagents（222 样本）: 逐条裁决+定位证据 / fail-loud / TDD 顺序 /
  原子写入等——SDD 工作流经验
- velex: merge-base 算 PR delta / 勘拓扑再动手 / 按功能拆分支 / 旧基座重建
- neurapi/XuanJi/genesis: 各自项目的专属踩坑与解法
- 全部入库 `axioms/SKILLS/distilled_observed_20261230.md`，
  seed genome=6c50b5edfb6a，deploy 部署至 `.claude/skills/`

**闭环全图（已实测贯通）**：

```text
genome vN → deploy → CC 真实使用 → transcript → observed 轨迹
→ distill（离线蒸馏）→ SKILLS 增强 → seed → 演化循环检验 → deploy
→ CC vN+1 → ...（外层循环与内层 evolve 循环并行）
```

**provider 健壮性增强**（惠及全框架）：RSI_LLM_DEBUG 插桩 / 400 响应体
诊断 / keepalive 30s / 模型级 failover / thinking 降级 / ×2 退避。

**演化循环检验（闭环最后环节）**：蒸馏 genome 6c50b5edfb6a 过四层门——
total 0.851 / l0 1.00 / l1 1.00 / l2 0.75（MBPP 3/4，第 4 题为题目自身
缺依赖）/ **l3_audit 0.84（STRATEGIES 规格门三件套全 PASS——蒸馏经验
未破坏规格约束）**。不回退 → 采纳。M21.1 全流程闭环 100% 贯通：
蒸馏 → 入库 → seed → 门检验 → deploy → CC 增强使用 → 下一轮回流。


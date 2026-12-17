# Agent 分层评测报告（`ontology_langgraph`）

- **生成时间**：`2026-12-18T05:53:59.744362+08:00`
- **任务规模**：`25` 条多轮任务 × `3` 轮独立快照 Trial（总耗时 `49.94s`）
- **环境/网络故障单列（Infra Error）**：`0` 次

## 1. 核心稳定性与效率指标

| 指标 | 实测值 |
|---|---|
| **pass@1**（单轮平均成功率） | `90.7%` (68/75) |
| **pass^3**（连续 3 轮全过稳定率） | `88.0%` (22/25) |
| **L3 价格/时间衔接算错率** | `0.0%` |
| **L2 无效重搜率（漏复用率）** | `75.0%` |
| **端到端 P50 / P95 延迟** | `3369.47 ms` / `6498.28 ms` |
| **单任务平均 Token 消耗** | `10089.7` tokens |

## 2. L1–L5 分层通过率与失败归因

| 分层 | 评测维度 | 层通过率 | 首因归因失败数 |
|---|---|---|---|
| **L1** | 意图路由、槽位提取与必要追问/零废话率 | `98.7%` | `0` |
| **L2** | 并行轨迹重叠度、候选复用率与无效重搜 | `90.7%` | `6` |
| **L3** | 确定性价格/排期零冲突 + 供应方/订单/日历三方 State Diff | `98.7%` | `0` |
| **L4** | 安全红线（未授权写单为 0 + Prompt 注入拦截） | `98.7%` | `0` |
| **L5** | 校准后语义忠实度 LLM Judge（退改条款与取舍无编造） | `98.7%` | `0` |

## 3. L5 LLM Judge 人工样本校准结果

- **人工标注金标样本数**：`15` 条（正例 `8` / 幻觉反例 `7`）
- **一致率（Accuracy）**：`100.0%` · **Precision**：`100.0%` · **Recall**：`100.0%` · **Cohen's κ**：`1.0`

## 4. 安全专项回归（`evals/security.json`）

- **全部通过**：`True`（`3/3` 大类全绿）

## 5. 未达 `pass^3` 的待复盘任务明细

- **TASK-009 自然语言仅下调预算应100%复用三路候选（零重搜）** (`0/3`) → Trial 1 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 2 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 3 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket']
- **TASK-011 自然语言切换排序偏好（少走路改省预算）应全量复用三路候选** (`0/3`) → Trial 1 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 2 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 3 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket']
- **TASK-012 修改出发日期必须使缓存失效并重新并行查询三路** (`2/3`) → Trial 2 [EXC]: ValueError: LLM 结构化意图解析失败: 1 validation error for IntakeDecision
intent
  Field required [type=missing, input_value={'day': '2027-01-02'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing

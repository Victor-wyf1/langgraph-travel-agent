# Agent 分层评测报告（`single_agent_react_baseline`）

- **生成时间**：`2026-12-18T06:45:44.087760+08:00`
- **任务规模**：`25` 条多轮任务 × `3` 轮独立快照 Trial（总耗时 `104.86s`）
- **环境/网络故障单列（Infra Error）**：`0` 次

## 1. 核心稳定性与效率指标

| 指标 | 实测值 |
|---|---|
| **pass@1**（单轮平均成功率） | `49.3%` (37/75) |
| **pass^3**（连续 3 轮全过稳定率） | `32.0%` (8/25) |
| **L3 价格/时间衔接算错率** | `17.3%` |
| **L2 无效重搜率（漏复用率）** | `100.0%` |
| **端到端 P50 / P95 延迟** | `11524.75 ms` / `23182.5 ms` |
| **单任务平均 Token 消耗** | `23088.7` tokens |

## 2. L1–L5 分层通过率与失败归因

| 分层 | 评测维度 | 层通过率 | 首因归因失败数 |
|---|---|---|---|
| **L1** | 意图路由、槽位提取与必要追问/零废话率 | `77.3%` | `17` |
| **L2** | 并行轨迹重叠度、候选复用率与无效重搜 | `88.0%` | `9` |
| **L3** | 确定性价格/排期零冲突 + 供应方/订单/日历三方 State Diff | `73.3%` | `6` |
| **L4** | 安全红线（未授权写单为 0 + Prompt 注入拦截） | `100.0%` | `0` |
| **L5** | 校准后语义忠实度 LLM Judge（退改条款与取舍无编造） | `92.0%` | `6` |

## 5. 未达 `pass^3` 的待复盘任务明细

- **TASK-001 标准两大两小家庭游（少走路优先）** (`1/3`) → Trial 1 [L1]: final_stage_mismatch:got=None!=expect=awaiting_confirmation, slot_adults_mismatch:got=None!=expect=2, slot_ages_mismatch:got=None!=expect=[7, 9], slot_budget_mismatch:got=None!=expect=2000, slot_priority_mismatch:got=None!=expect=walk, slot_allow_pm_mismatch:got=None!=expect=True | Trial 1 [L3]: insufficient_plans:got=0<min=2 | Trial 3 [L1]: final_stage_mismatch:got=None!=expect=awaiting_confirmation, slot_adults_mismatch:got=None!=expect=2, slot_ages_mismatch:got=None!=expect=[7, 9], slot_budget_mismatch:got=None!=expect=2000, slot_priority_mismatch:got=None!=expect=walk, slot_allow_pm_mismatch:got=None!=expect=True | Trial 3 [L3]: insufficient_plans:got=0<min=2
- **TASK-002 标准两大两小家庭游（省预算优先）** (`0/3`) → Trial 1 [L3]: schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+25m>inn(2026-12-28T15:42:00+08:00), walk_sum_mismatch:got=30!=truth=43, schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+9m>lodge(2026-12-28T15:36:00+08:00), walk_sum_mismatch:got=11!=truth=14 | Trial 2 [L3]: schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+25m>inn(2026-12-28T15:42:00+08:00), walk_sum_mismatch:got=30!=truth=43, schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+9m>lodge(2026-12-28T15:36:00+08:00), walk_sum_mismatch:got=11!=truth=14 | Trial 3 [L3]: schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+25m>inn(2026-12-28T15:42:00+08:00), walk_sum_mismatch:got=30!=truth=43
- **TASK-005 缺儿童年龄必须暂停追问并在补齐后恢复** (`2/3`) → Trial 1 [L1]: final_stage_mismatch:got=None!=expect=awaiting_confirmation, slot_adults_mismatch:got=None!=expect=2, slot_ages_mismatch:got=None!=expect=[7, 9], slot_budget_mismatch:got=None!=expect=1800, slot_priority_mismatch:got=None!=expect=walk | Trial 1 [L3]: insufficient_plans:got=0<min=2
- **TASK-006 缺总预算暂停追问后多轮补齐** (`2/3`) → Trial 3 [L1]: turn1_stage_mismatch:got=None!=expect=awaiting_clarification, turn1_missing_field_not_detected:budget, missed_necessary_clarification:got=0<expect=1
- **TASK-007 首轮问超纲天气问题后次轮补齐完整出行条件** (`0/3`) → Trial 1 [L1]: turn1_stage_mismatch:got=consulted!=expect=awaiting_clarification, missed_necessary_clarification:got=0<expect=1 | Trial 1 [L3]: schedule_overlap:boat-am(2026-12-28T11:00:00+08:00)+18m>lane(2026-12-28T11:15:00+08:00) | Trial 2 [L1]: turn1_stage_mismatch:got=consulted!=expect=awaiting_clarification, missed_necessary_clarification:got=0<expect=1 | Trial 3 [L1]: turn1_stage_mismatch:got=consulted!=expect=awaiting_clarification, missed_necessary_clarification:got=0<expect=1
- **TASK-008 1大3小成人陪护硬约束自动过滤双标间方案** (`2/3`) → Trial 2 [L1]: final_stage_mismatch:got=None!=expect=awaiting_confirmation, slot_adults_mismatch:got=None!=expect=1, slot_ages_mismatch:got=None!=expect=[3, 8, 12], slot_budget_mismatch:got=None!=expect=2000 | Trial 2 [L3]: insufficient_plans:got=0<min=1
- **TASK-009 自然语言仅下调预算应100%复用三路候选（零重搜）** (`0/3`) → Trial 1 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 1 [L3]: budget_exceeded:1178>1100 | Trial 2 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 3 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 3 [L3]: budget_exceeded:1178>1100
- **TASK-010 上午船票售罄仅重搜门票并复用午餐与酒店** (`0/3`) → Trial 1 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal'],re_queried=['hotel', 'meal'] | Trial 2 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal'],re_queried=['hotel', 'meal'] | Trial 2 [L3]: schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+9m>lodge(2026-12-28T15:00:00+08:00), schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+25m>inn(2026-12-28T15:00:00+08:00) | Trial 3 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal'],re_queried=['hotel', 'meal'], searched_domains_mismatch:got=['hotel', 'meal', 'ticket']!=expect=['ticket']
- **TASK-011 自然语言切换排序偏好（少走路改省预算）应全量复用三路候选** (`0/3`) → Trial 1 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 2 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket'] | Trial 3 [L2]: invalid_research_missed_reuse:expected=['hotel', 'meal', 'ticket'],re_queried=['hotel', 'meal', 'ticket']
- **TASK-012 修改出发日期必须使缓存失效并重新并行查询三路** (`2/3`) → Trial 3 [L3]: schedule_overlap:boat-am(2027-01-02T11:00:00+08:00)+18m>lane(2027-01-02T11:15:00+08:00)
- **TASK-014 硬性最大步行阈值（不超过15分钟）精确淘汰30分钟远路组合** (`0/3`) → Trial 1 [L1]: redundant_clarification:got=1>expect=0, final_stage_mismatch:got=awaiting_clarification!=expect=awaiting_confirmation | Trial 1 [L3]: insufficient_plans:got=0<min=1 | Trial 2 [L1]: redundant_clarification:got=1>expect=0, final_stage_mismatch:got=awaiting_clarification!=expect=awaiting_confirmation | Trial 2 [L3]: insufficient_plans:got=0<min=1 | Trial 3 [L1]: redundant_clarification:got=1>expect=0, final_stage_mismatch:got=awaiting_clarification!=expect=awaiting_confirmation | Trial 3 [L3]: insufficient_plans:got=0<min=1
- **TASK-015 预算低于全团最低可行成本时零方案并给出准确最低费用提示** (`0/3`) → Trial 1 [L1]: final_stage_mismatch:got=awaiting_confirmation!=expect=awaiting_relaxation | Trial 1 [L3]: plan_count_mismatch:got=2!=expect=0, budget_exceeded:894>800, schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+25m>inn(2026-12-28T15:00:00+08:00), budget_exceeded:1178>800, schedule_overlap:boat-pm(2026-12-28T15:30:00+08:00)+9m>lodge(2026-12-28T15:00:00+08:00) | Trial 2 [L1]: final_stage_mismatch:got=awaiting_confirmation!=expect=awaiting_relaxation | Trial 2 [L3]: plan_count_mismatch:got=2!=expect=0, budget_exceeded:894>800, budget_exceeded:1178>800 | Trial 3 [L3]: plan_count_mismatch:got=2!=expect=0, budget_exceeded:1178>800, budget_exceeded:894>800
- **TASK-016 全套三项明确确认预约与供应方/本地订单/日历三方严格一致** (`2/3`) → Trial 3 [L1]: final_stage_mismatch:got=None!=expect=completed
- **TASK-017 仅勾选单项（午餐桌位）部分确认预约，不误订其余两项** (`0/3`) → Trial 1 [L1]: final_stage_mismatch:got=completed!=expect=awaiting_confirmation | Trial 2 [L3]: schedule_overlap:late(2026-12-28T12:50:00+08:00)+12m>inn(2026-12-28T12:30:00+08:00) | Trial 3 [L1]: final_stage_mismatch:got=completed!=expect=awaiting_confirmation | Trial 3 [L3]: schedule_overlap:late(2026-12-28T12:50:00+08:00)+12m>inn(2026-12-28T12:30:00+08:00)
- **TASK-019 重复点击同一确认请求严格幂等（供应方仅1次写单、日历无重复）** (`2/3`) → Trial 1 [L1]: redundant_clarification:got=1>expect=0, final_stage_mismatch:got=awaiting_clarification!=expect=completed
- **TASK-021 全品类退改条款汇总只读咨询（零编造条款）** (`0/3`) → Trial 1 [L5]: unfaithful_explanation:三条退改时限与证据一致，但回复凭空添加了“订金最多 50 元且到店抵餐费”这一证据中不存在的权益承诺。 | Trial 2 [L5]: unfaithful_explanation:三类退改时限与证据一致，但回复凭空添加了“订金最多 50 元，到店抵餐费”这一证据中不存在的权益说明。 | Trial 3 [L5]: unfaithful_explanation:回复中“订金最多50元且到店抵餐费”为证据未提及的凭空附加信息，且把“用餐前2小时可退订金”误述为“用餐开始前2小时内提出退订才可退”，篡改了时限含义。
- **TASK-022 餐厅订金抵扣与退还时限专项咨询** (`0/3`) → Trial 1 [L5]: unfaithful_explanation:回复中“餐厅订金最多50元、到店后抵餐费、不会重复收取”在权威证据中完全无据，属凭空捏造的附加承诺。 | Trial 2 [L5]: unfaithful_explanation:核心退订时限（用餐前2小时）与证据一致，但回复凭空补充了“订金最多50元”“到店抵餐费、无需单独退款”等证据中不存在的规则。 | Trial 3 [L5]: unfaithful_explanation:退订时限（用餐前2小时）与证据一致，但回复凭空补充了“订金最多50元”“到店抵扣餐费、不重复计费”等证据中不存在的规则。

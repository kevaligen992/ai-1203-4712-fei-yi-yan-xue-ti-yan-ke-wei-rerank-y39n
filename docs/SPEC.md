# 规格契约 · 非遗研学体验课位重排引擎 (`craft_workshop_rerank`)

## 1. 系统边界与模块依赖 DAG

本工程完全基于 Python 3.11 标准库构建，由 7 个物理隔离的业务子包和 1 个顶层编排层组成，跨子包导入仅通过公开契约（`contracts.py`）与门面（`__init__.py`）衔接，依赖图为严格单向无环图（DAG）：

- `session_slot_loader`（无子包依赖）
- `artisan_debias_scorer` -> `session_slot_loader.contracts`
- `coldstart_floor_ctl` -> `session_slot_loader.contracts`
- `countdown_urgency` -> `session_slot_loader.contracts`
- `craft_mmr_reranker` -> 独立候选契约（由顶层 `pipeline.py` 汇聚上游输出）
- `exposure_budget_book` -> `craft_mmr_reranker.contracts`
- `workshop_rank_audit` -> `craft_mmr_reranker.contracts`, `exposure_budget_book.contracts`

## 2. 核心数学定义与数值容限

### 2.1 排期版本时间窗重叠判定（M1 / TRAP-25）

对同一 `(workshop_id, session_code)` 下的任意两条有效排期记录 $I_1 = (s_1, e_1, m_1)$、$I_2 = (s_2, e_2, m_2)$，令 $s_{\cap} = \max(s_1, s_2)$、$e_{\cap} = \min(e_1, e_2)$：

- 若 $s_{\cap} < e_{\cap}$，判定为 `strict_interior_overlap`；
- 若 $s_{\cap} = e_{\cap}$，仅当两端区间模式均包含该端点（如均为 `closed`）时判定为 `closed_endpoint_touch`；相邻半开区间 `[t1, t2)` 与 `[t2, t3)` 判定为 `disjoint`；
- 冲突记录全部写入 `overlap_conflicts` 并以 `SCHEDULE_VERSION_OVERLAP` 隔离。

### 2.2 位置倾向去偏、异构融合与 OOD 拒识（M2 / TRAP-50, TRAP-44）

- **位置倾向（IPS）**：对历史展示位 $p \ge 1$，
  $$\pi(p) = \max\left(\pi_{\min},\; p^{-\gamma}\right),\quad \widehat{\mathrm{CTR}}_{\mathrm{IPS}} = \min\!\left(1,\; \frac{c + \alpha \cdot \mathrm{CTR}_0}{n \cdot \pi(p) + \alpha}\right)$$
- **多路异构融合**：对 `bm25_lexical`、`semantic_cosine`、`craft_affinity`、`debiased_ctr` 四路分别计算降序名次 $r_{i,j}$ 与秩分位数 $q_{i,j} \in [0, 1]$，融合分：
  $$S_{\mathrm{fused}}(i) = w_{\mathrm{rrf}} \cdot \frac{\sum_j w_j \frac{1}{k + r_{i,j}}}{\frac{1}{k+1}} + w_{q} \cdot \sum_j w_j q_{i,j}$$
  由于仅依赖单路秩次与分位数，对任意一路施加正比例缩放不改变最终融合值与排序。
- **温度缩放与 OOD 拒识**：
  $$\hat{p}_{\mathrm{cal}}(i) = \sigma\!\left(\frac{z_i}{T}\right),\quad d_{\mathrm{OOD}}(i) = \sqrt{\frac{1}{D}\sum_{d=1}^{D}\left(\frac{x_{i,d} - \mu_d}{\sigma_d}\right)^2}$$
  当 $d_{\mathrm{OOD}}(i) > \tau_{\mathrm{OOD}}$ 时置为 `OOD_REJECTED` 并压制放行概率至 $\le 0.05$。

### 2.3 冷启多规则显式优先级裁决（M3 / TRAP-19）

每条规则按确定性五元组键排序：

`(-priority, -specificity_score, guaranteed_top_rank, -min_exposure_floor, rule_id)`

其中 `specificity_score` 由品类限定（+4）、街区巷道限定（+2）、非遗级别收缩（+1）构成。无论输入规则表如何排列，命中的胜出规则及 `suppressed_rule_ids` 冲突明细严格一致。

### 2.4 数值稳定倒计时紧迫度（M4 / TRAP-31）

对缩放后紧迫度 Logits $u_i = \ell_i / \tau$：

$$\mathrm{LSE}(u) = u_{\max} + \ln\sum_{i} \exp(u_i - u_{\max}),\quad w_i = \exp(u_i - \mathrm{LSE}(u))$$

对于 $u_i - u_{\max} < -745$ 的极小项直接跳过避免浮点下溢，确保包含 `±500` 及 `-800` 的输入无 `NaN/Inf`，且与 80 位 `Decimal` 高精度参考值最大绝对误差 `< 1e-6`。

### 2.5 MMR 多样性重排、批一致性与安全评估（M5 / TRAP-53, TRAP-43）

- **MMR 目标**：第 $t$ 步在候选池中选择最大化
  $$\mathrm{MMR}(i) = \lambda U_i - (1 - \lambda)\max_{j \in S_{t-1}} \mathrm{Redundancy}(i, j) - \beta \cdot \mathrm{count}(c_i)$$
  当某冷启课位满足 `t >= guaranteed_top_rank` 时进入优先保底槽位池。
- **批推理一致**：`rerank_batch` 将变长请求补齐到同长矩阵后逐行传入 `valid_mask`，每行独立屏蔽 Padding，保证 `batch=1` 与混长短拼批输出误差 `< 1e-6`。
- **空态与全负例语义**：
  - 空候选或有效候选为 0：`status_code="EMPTY_CANDIDATES"`, `metric_valid=False`, `empty_query_count=1`；
  - 全负样本桶（无 `relevance_grade >= 2`）：`status_code="NO_POSITIVE_RELEVANCE"`, `metric_valid=False`, `positive_candidate_count=0`，所有比率指标安全归零，不触发 `ZeroDivisionError`。

### 2.6 最大余额法曝光预算守恒（M6 / TRAP-24）

使用 `decimal.Decimal` 计算各目标超出 `min_floor` 后的精确配额 $q_i = (B - \sum f_j)\cdot w_i / \sum w_j$，先分配向下取整部分 $\lfloor q_i \rfloor$，剩余 $R = (B - \sum f_j) - \sum \lfloor q_i \rfloor$ 个名额按 `(-fractional_remainder, -weight, target_key ASC)` 依次加 1，末尾断言 `sum(allocated) == total_budget` 且 `residual == 0`。

### 2.7 SQLite WAL 台账与原子快照（M7）

- 数据库连接强制执行 `PRAGMA journal_mode=WAL;` 与 `PRAGMA synchronous=NORMAL;`；
- 审计记录绑定 `policy_version`、`policy_hash`、`coldstart_rule_version`、`propensity_param_version`、`input_digest`、`output_digest`；
- JSON 快照采用同目录临时文件写入、`fsync` 后 `os.replace` 原子替换；`verify_replay` 重算快照规范化 SHA-256 摘要并与台账比对。

## 3. 退化与异常原因码表

| 原因码 / 状态码 | 所属模块 | 含义 |
|---|---|---|
| `MISSING_REQUIRED_FIELD` | M1 | 必填排期字段缺失或为空 |
| `UNKNOWN_CRAFT_CATEGORY` | M1 | 非遗工坊品类不在配置白名单内 |
| `INVALID_FIELD_VALUE` | M1 | 数值非有限、余座越界或起止时间倒挂 |
| `DUPLICATE_SLOT_ID` | M1 | 同批次内出现重复 `slot_id` |
| `SCHEDULE_VERSION_OVERLAP` | M1 | 同工坊场次多版本生效时间窗重叠 |
| `OOD_REJECTED` | M2 | 标准化特征距离超过分布外拒识阈值 |
| `EMPTY_CANDIDATES` | M2 / M4 / M5 | 无可参与打分或重排的有效候选 |
| `NO_POSITIVE_RELEVANCE` | M5 | 有效候选全为负例，拒绝输出虚高指标 |
| `REPLAY_VERIFIED` / `DIGEST_MISMATCH` | M7 | 审计快照复放摘要校验通过或检测到篡改 |

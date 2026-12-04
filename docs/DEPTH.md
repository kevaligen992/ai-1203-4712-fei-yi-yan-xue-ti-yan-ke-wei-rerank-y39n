# 深度登记 · 非遗研学体验课位重排引擎

- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 核心机制：冷启保底配额与位置倾向参数入库，串联生效排期重叠检测、IPS 位置去偏与 RRF/分位数融合、温度缩放校准及 OOD 拒识、数值稳定倒计时紧迫度、批一致 MMR 品类多样性重排、最大余额法曝光预算守恒与 SQLite WAL 审计复放。
- 使用者与场景：文旅街区研学排期管理员在周末高峰前对非遗手作体验课位池执行精排重排，在保障开课倒计时转化与木雕/扎染/制陶/剪纸等品类均衡的同时，为新入驻冷启工坊锁定可核验的保底曝光与位置去偏机会。

## 功能模块

| 模块 | 使用者动作 | 入口 | 核心文件 | 测试 |
|---|---|---|---|---|
| M1 课位排期接入与重叠检测 | 接入周末非遗课位池，按区间开闭声明检出排期版本重叠并隔离脏数据 | `POST /api/slots/load` | `src/craft_workshop_rerank/session_slot_loader/service.py` `src/craft_workshop_rerank/session_slot_loader/contracts.py` | `tests/test_session_slot_loader.py` |
| M2 位置去偏与校准打分 | 对历史点击做 IPS 位置去偏、多路异构 RRF/分位数融合、温度缩放校准与 OOD 拒识 | `POST /api/scoring/debias` | `src/craft_workshop_rerank/artisan_debias_scorer/service.py` `src/craft_workshop_rerank/artisan_debias_scorer/contracts.py` | `tests/test_artisan_debias_scorer.py` |
| M3 冷启工坊保底规则裁决 | 识别新入驻非遗冷启工坊，按显式优先级与特异度确定性裁决多规则冲突 | `POST /api/coldstart/resolve` | `src/craft_workshop_rerank/coldstart_floor_ctl/service.py` `src/craft_workshop_rerank/coldstart_floor_ctl/contracts.py` | `tests/test_coldstart_floor_ctl.py` |
| M4 开课倒计时紧迫度计算 | 基于开课倒计时与余座稀缺度计算紧迫度 Logits 并执行数值稳定 LogSumExp/Softmax | `POST /api/urgency/score` | `src/craft_workshop_rerank/countdown_urgency/service.py` `src/craft_workshop_rerank/countdown_urgency/contracts.py` | `tests/test_countdown_urgency.py` |
| M5 工坊品类 MMR 多样性重排 | 执行品类分散与冷启保底插槽重排，保证动态 Padding 批推理与单条一致并安全处理空/全负例 | `POST /api/rerank/mmr` | `src/craft_workshop_rerank/craft_mmr_reranker/service.py` `src/craft_workshop_rerank/craft_mmr_reranker/contracts.py` | `tests/test_craft_mmr_reranker.py` |
| M6 街区展位曝光预算分摊 | 采用最大余额法分摊街区展位曝光总额并执行零尾差精确守恒断言 | `POST /api/budget/allocate` | `src/craft_workshop_rerank/exposure_budget_book/service.py` `src/craft_workshop_rerank/exposure_budget_book/contracts.py` | `tests/test_exposure_budget_book.py` |
| M7 重排审计台账与快照复放 | 绑定冷启规则与位置倾向参数版本写入 SQLite WAL 台账及原子 JSON 快照并支持复放核验 | `GET /api/audit/replay` | `src/craft_workshop_rerank/workshop_rank_audit/service.py` `src/craft_workshop_rerank/workshop_rank_audit/contracts.py` | `tests/test_workshop_rank_audit.py` |

## 陷阱登记

| 编号 | 陷阱场景 | 朴素实现缺陷 | 本项目工程处理 | 处理位置 | 验证测试 |
|---|---|---|---|---|---|
| TRAP-31 | 指数上溢与下溢（Softmax / LogSumExp） | 极端开课紧迫 Logits（如 `±500`）直接 `exp` 产生 `inf`/`nan` 或全零除零 | `stable_logsumexp` 与 `stable_softmax` 先减局部最大值并做下溢截断，配合 `Decimal` 高精度参考对账 | `src/craft_workshop_rerank/countdown_urgency/service.py:21` | `tests/test_countdown_urgency.py::TestCountdownUrgency::test_trap31_extreme_plus_minus_500_logits_stable_and_matches_decimal_oracle` |
| TRAP-43 | 空候选或全负例下指标假高与 `0/0` 崩溃 | 空候选或全负样本查询直接除零崩溃，或返回虚高准确率 | `evaluate_ranking_quality` 显式区分 `EMPTY_CANDIDATES` 与 `NO_POSITIVE_RELEVANCE`，返回 `metric_valid=False` 与空集计数 | `src/craft_workshop_rerank/craft_mmr_reranker/service.py:39` | `tests/test_craft_mmr_reranker.py::TestCraftMmrReranker::test_trap43_empty_candidate_pool_returns_explicit_status_without_zero_division` `tests/test_craft_mmr_reranker.py::TestCraftMmrReranker::test_trap43_all_negative_relevance_bucket_returns_no_positive_status` |
| TRAP-44 | 未校准置信度盲目放行与 OOD 高置信误判 | 直接把未校准 Logits 当概率放行，且对高价非研学噪音给出高置信 | `fit_temperature_scaling` 降低 ECE，同时用标准化对角特征距离阻断超阈值样本并标记 `OOD_REJECTED` | `src/craft_workshop_rerank/artisan_debias_scorer/service.py:48` | `tests/test_artisan_debias_scorer.py::TestArtisanDebiasScorer::test_trap44_temperature_scaling_reduces_ece_on_overconfident_logits` `tests/test_artisan_debias_scorer.py::TestArtisanDebiasScorer::test_trap44_ood_outlier_slot_is_rejected_not_high_confidence_admitted` |
| TRAP-50 | 多路异构分数直接相加与曝光位置偏置 | BM25 与余弦直接相加导致大尺度一路垄断，忽视历史展示位衰减 | RRF 秩融合 + 分位数归一化消除尺度敏感，并结合 IPS 逆倾向加权与贝叶斯平滑纠偏尾部高质工坊 | `src/craft_workshop_rerank/artisan_debias_scorer/service.py:114` | `tests/test_artisan_debias_scorer.py::TestArtisanDebiasScorer::test_trap50_scaling_bm25_channel_by_100x_preserves_fused_ranking` `tests/test_artisan_debias_scorer.py::TestArtisanDebiasScorer::test_trap50_ips_debiasing_lifts_tail_position_high_quality_workshop` |
| TRAP-53 | 动态 Padding 批推理与单条输出不一致 | 混长短拼批引入跨样本统计或掩码泄露，导致批推理与 `batch=1` 结果漂移 | `rerank_batch` 逐行绑定精确 `valid_mask` 且彻底屏蔽 Padding 占位，保持单条与拼批误差 `<1e-6` | `src/craft_workshop_rerank/craft_mmr_reranker/service.py:249` | `tests/test_craft_mmr_reranker.py::TestCraftMmrReranker::test_trap53_batch_with_variable_length_padding_matches_single_inference` |
| TRAP-19 | 多条冷启保底规则同时命中同一工坊 | 按列表遍历顺序后覆盖前，规则书写顺序改变即改变分配结果 | 按 `(priority DESC, specificity DESC, guaranteed_top_rank ASC, min_exposure_floor DESC, rule_id ASC)` 规范化裁决并输出冲突明细 | `src/craft_workshop_rerank/coldstart_floor_ctl/service.py:14` | `tests/test_coldstart_floor_ctl.py::TestColdStartFloorCtl::test_trap19_rule_order_permutations_produce_identical_decisions_and_conflicts` |
| TRAP-24 | 曝光预算分摊舍入尾差 | 各自四舍五入后合计偏离街区展位曝光总额 | `allocate_largest_remainder` 以 `Decimal` 精算商与余数按最大余额法分配余量并执行 `residual == 0` 守恒断言 | `src/craft_workshop_rerank/exposure_budget_book/service.py:24` | `tests/test_exposure_budget_book.py::TestExposureBudgetBook::test_trap24_largest_remainder_eliminates_rounding_drift_and_conserves_total` |
| TRAP-25 | 排期版本生效时间重叠 | 同工坊两版排期窗口重叠时静默任取其一导致错排 | `check_interval_overlap` 按 `half_open`/`closed`/`open` 声明扫描同组排期，标记全部冲突版本并转入隔离区 | `src/craft_workshop_rerank/session_slot_loader/service.py:80` | `tests/test_session_slot_loader.py::TestSessionSlotLoader::test_trap25_overlapping_schedule_versions_flagged_and_quarantined` `tests/test_session_slot_loader.py::TestSessionSlotLoader::test_trap25_half_open_adjacent_intervals_do_not_conflict_but_closed_touch_does` |

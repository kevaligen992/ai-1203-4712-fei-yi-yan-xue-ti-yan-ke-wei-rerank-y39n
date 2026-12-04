> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 非遗研学体验课位重排引擎 (`craft_workshop_rerank`)

面向文旅街区研学排期管理员的纯 Python 3.11 标准库后端服务与 CLI 工具。输入周末非遗手作体验课位池（木雕、扎染、制陶、剪纸、漆艺、竹编、刺绣、景泰蓝）及冷启保底规则与曝光预算配置，输出兼顾位置去偏、开课倒计时紧迫度、冷启新工坊保底曝光、工坊品类 MMR 多样性及零尾差预算守恒的课位排序表，并写入可复放的 SQLite WAL 审计台账与原子 JSON 快照。

## 核心特性

- **纯 Python 3.11 标准库**：零第三方依赖，无需 `pip`/`uv` 联网安装，直接运行于标准 `python:3.11-slim` 环境（兼容 x86_64 与 Apple Silicon arm64）。
- **8 个物理独立业务子包（严格 DAG）**：
  1. `session_slot_loader`：周末非遗课位接入、区间开闭声明重叠检测与脏数据隔离。
  2. `artisan_debias_scorer`：历史点击位置 IPS 去偏、多路异构 RRF + 分位数融合、温度缩放校准与 OOD 拒识。
  3. `coldstart_floor_ctl`：新入驻冷启工坊识别与多规则显式优先级裁决（规则乱序结果不变）。
  4. `countdown_urgency`：开课倒计时紧迫度打分与数值稳定 LogSumExp / Softmax。
  5. `craft_mmr_reranker`：工坊品类 MMR 多样性重排、冷启保底槽位插入、动态 Padding 批一致与空/全负例安全评估。
  6. `exposure_budget_book`：街区展位曝光预算最大余额法分摊与精确守恒断言。
  7. `workshop_rank_audit`：绑定冷启规则与位置倾向参数版本的 SQLite WAL 审计台账与原子 JSON 快照复放。
  8. `calibration_release_gate`：点击率校准新版发布闸——拟合/验收工坊级隔离、验收结论绑定样本摘要（撤回即失效）、按榜逐片区覆盖裁决与出榜版本钉选。
- **完整规格与陷阱追踪**：详见 `docs/DEPTH.md` 与 `docs/SPEC.md`。

## 目录结构

- `src/craft_workshop_rerank/`：8 个独立业务子包与顶层编排（`config_loader.py`、`pipeline.py`、`http_api.py`、`cli.py`）。
- `configs/`：重排策略配置 `rerank_policy.json`、位置倾向校准参数 `propensity_calibration.json` 与校准发布闸榜-片区注册表 `calibration_gate.json`。
- `sample_data/`：正常课位池、含排期重叠/异常值/OOD 噪音的脏数据池、冷启保底规则集、街区展位预算样例与校准点击样本（拟合/验收隔离）。
- `tests/`：8 个子包独立测试 + 端到端流程测试 + HTTP API/CLI 联调测试。

## 快速运行（CLI）

运行全链路重排（正常周末课位池）：

```bash
PYTHONPATH=src python3 -m craft_workshop_rerank rerank \
  --config-dir configs \
  --data-dir data \
  --rules-file sample_data/coldstart_floor_rules.json \
  --input sample_data/weekend_craft_slots.json \
  --total-exposure 127 \
  --run-id RUN-WEEKEND-01
```

验证脏数据池（检出排期版本重叠、异常负座次、未知品类及 OOD 商业摄影棚噪音）：

```bash
PYTHONPATH=src python3 -m craft_workshop_rerank rerank \
  --config-dir configs \
  --data-dir data \
  --rules-file sample_data/coldstart_floor_rules.json \
  --input sample_data/corrupted_craft_slots.json \
  --total-exposure 40 \
  --run-id RUN-DIRTY-01
```

校验街区展位预算守恒与审计复放：

```bash
PYTHONPATH=src python3 -m craft_workshop_rerank budget --input sample_data/street_booth_budgets.json
PYTHONPATH=src python3 -m craft_workshop_rerank audit --data-dir data --replay RUN-WEEKEND-01
```

## HTTP 服务与容器部署

本地启动标准库 `ThreadingHTTPServer`：

```bash
PYTHONPATH=src python3 -m craft_workshop_rerank serve --host 0.0.0.0 --port 8000
```

或使用 Docker Compose（宿主端口映射 `18331 -> 8000`）：

```bash
docker compose up --build
```

主要端点：
- `GET /healthz`：健康检查与 SQLite WAL 状态（含发布闸激活版本）
- `GET /routes`：列出全部已注册 API 路由
- `POST /api/slots/load`：课位接入与排期重叠检测
- `POST /api/scoring/debias`：IPS 去偏、RRF/分位数融合与 OOD 拒识
- `POST /api/coldstart/resolve`：冷启保底多规则优先级裁决
- `POST /api/urgency/score`：开课倒计时紧迫度与稳定 Softmax
- `POST /api/rerank/mmr`：单条或变长拼批 MMR 多样性重排
- `POST /api/budget/allocate`：街区展位曝光最大余额法分摊
- `POST /api/pipeline/rerank`：端到端全链路重排并落库审计（可带 `board_id` 触发校准钉版）
- `GET /api/audit/runs` / `GET /api/audit/replay?run_id=...`：查询台账与核验快照复放
- `POST /api/calibration/samples/ingest` / `.../withdraw`：校准点击样本接入（拟合/验收工坊隔离）与撤回
- `POST /api/calibration/candidate/fit`：仅在拟合工坊样本上拟合新版温度
- `POST /api/calibration/acceptance/evaluate`：按榜逐片区验收（样本量与 ECE 增益双门槛）
- `POST /api/calibration/publish`：按榜发布，失效结论拦截；回执逐榜写明实际生效版本
- `GET /api/calibration/coverage?board_id=...`：查询某张榜当前实际生效的校准版本与原因码

### 校准发布闸生命周期（CLI）

```bash
# 1) 接入点击样本（拟合群 WS-FIT-* 与验收群 WS-ACC-* 工坊级隔离）
PYTHONPATH=src python3 -m craft_workshop_rerank calibration ingest \
  --config-dir configs --data-dir data \
  --input sample_data/calibration_click_samples.json
# 2) 仅用拟合工坊样本拟合新版温度
PYTHONPATH=src python3 -m craft_workshop_rerank calibration fit \
  --config-dir configs --data-dir data \
  --candidate-version ips-temp-v4.0 \
  --board-ids board_qinghe_weekend,board_qinghe_offpeak
# 3) 逐榜逐片区验收
PYTHONPATH=src python3 -m craft_workshop_rerank calibration acceptance \
  --config-dir configs --data-dir data \
  --candidate-version ips-temp-v4.0 --board-id board_qinghe_weekend
# 4) 发布（热门榜通过则放行；冷门片区样本不足的榜整榜回退基线，回执写明生效版本）
PYTHONPATH=src python3 -m craft_workshop_rerank calibration publish \
  --config-dir configs --data-dir data --candidate-version ips-temp-v4.0
# 5) 出榜重排：同一 run_id 钉住同一版校准，名次/展位/审计记录版本一致
PYTHONPATH=src python3 -m craft_workshop_rerank rerank \
  --config-dir configs --data-dir data \
  --rules-file sample_data/coldstart_floor_rules.json \
  --input sample_data/weekend_craft_slots.json \
  --run-id RUN-WEEKEND-CAL-01 --board-id board_qinghe_weekend
```

## 运行测试

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

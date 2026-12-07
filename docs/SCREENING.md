# Dropout 掩码敏感振动样本筛查 · 训练员操作手册（`/docs`）

上线前，用**同一套权重**对内置振动样本做多次 Dropout 推理：先关闭 Dropout 取基准标签，
再开启 Dropout 逐抽次推理；预测标签与基准不同即记一次偏离。偏离超过允许次数的样本判为
**不稳定**，列入复核清单；剩余抽次即使全部偏离也不超限的样本提前判为**稳定**。

本手册对应实现：`app/screen.py`（无框架依赖的筛查引擎）、`app/screen_routes.py`（HTTP 路由）、
`tests/test_screen.py`（37 项测试）。

---

## 1. 启动

```bash
# 在仓库根目录 /workspace
docker compose up --build          # API 与 /docs 在 http://localhost:8000
docker compose --profile test up --build   # 容器内跑全部 pytest（65 项）
```

启动后用浏览器打开 **http://localhost:8000/docs**（FastAPI Swagger UI），
找到分组 **`Dropout 掩码敏感筛查 · Dropout-mask screening`**。
OpenAPI 描述见 `http://localhost:8000/openapi.json`。

> 若主机没有 Docker（本次交付环境即如此），可用等价方式直跑验证：
> `python3 -m uvicorn app.main:app --host 0.0.0.0 --port 8000`
> （依赖按 `requirements.txt` / `requirements-dev.txt` 固定版本安装）。

## 2. 按编号选内置样本

`GET /screen/samples` 返回 **36 个内置样本**（与原 `GET /samples` 同一批确定性合成数据，
1 kHz、500 点窗口、20 维特征；三类工况 `normal / imbalance / looseness`）：

* `sample_id`：API 选样用的**编号，从 0 开始**（`sample_ids` 只接受 `0..35`，且不可重复）；
* `sample_no`：给人看的 1 起序号（= `sample_id + 1`）；
* `dataset_label(_name)`：该合成信号的真实工况标签（仅作元数据）；
* `features`：标准化后的 20 维特征。

`GET /samples` 的响应里也新增了 `screening.sample_ids = [0..35]` 与端点指针。

编号布局（`X_BATCH` 分层抽样顺序）：`0..11` normal、`12..23` imbalance、`24..35` looseness。
默认示例 `[1, 10, 13, 16, 24, 30]` 每类各取 2 个。

## 3. 统一设置四个参数

每次筛查对所有选中样本使用同一组参数（请求体字段）：

| 字段 | 含义 | 默认 | 约束 |
|---|---|---|---|
| `sample_ids` | 按编号选择的内置样本 | `[1,10,13,16,24,30]` | 1..36 个，取值 0..35，唯一 |
| `runs` | 每个样本的抽样次数 **R** | `20` | 1..500 |
| `max_deviations` | 允许偏离次数 **K**（`d > K` 即不稳定） | `2` | 0..500 |
| `seed` | 权重种子与掩码种子 | `20261207` | 0..2^31-1 |
| `batch_size` | 单批上限 **B**：每批最多打包多少个 `(样本,抽次)` 条目 | `4` | 1..256 |
| `fail_batches` | 仅 `/screen/run`：要模拟失败的批次序号（1 起，按实际发出顺序） | `[]` | ≥1 |

**同一样本的不同抽次各占一条**：工作项是 `(sample_id, run_index)`，报告 `rows` 中每个
`entry_id = "s<样本>-r<抽次>"` 一条。

## 4. 判定、分批与掩码语义（实现要点）

1. **同一套权重**：`params = init_params(seed)` 只构造一次；Dropout 关闭的基准前向与所有
   抽次的 Dropout 前向共用它。同 seed 的两次任务权重逐位相同。
2. **基准标签**：Dropout 层按恒等旁路（eval 模式），对选中样本一次性前向，`argmax` 即
   `samples[].baseline_label`。注意模型权重是随机种子初始化的教学模型，基准标签不一定等于
   合成工况标签；本筛查衡量的是**掩码敏感性**而非准确率。
3. **掩码由三元组 + 层确定**：第 `op` 个 Dropout 层（`op ∈ {2,5,7,12}`，p 分别 0.10/0.10/0.10/0.05）
   的掩码为
   `SeedSequence([seed, 0x5C4E, sample_id, run_index, op])` 派生的 0/1 keep 掩码。
   批推理时逐行生成、再 `np.stack` 成 `(B, width)`，**不使用批次级 RNG**，因此同一
   `(seed, 样本编号, 抽次, 层)` 的掩码与它被放进哪一批、`batch_size` 多大、早判如何切批
   都无关；每条完成记录带 `mask_digests`（四层 SHA-256）可审计。
4. **每批算完即判**（只更新本批触及的样本）：
   * 已观测偏离 `d`、已完成抽次 `c`、总抽次 `R`、允许 `K`；
   * `d > K` → `unstable`（不稳定，超限），记录 `decided_at_batch` 与原因；
   * `d + (R - c) <= K` → `stable`（剩余 `R-c` 抽次即使全部偏离，总数也不超过 K）；
   * 否则 `pending`（未完成/待判）。
5. **已判样本退出后续批次**：每批派发前从队列移除已有结论样本的剩余条目。两条规则都是对
   抽满结果的精确上下界，所以**提前结论与抽满 R 次完全一致**（测试
   `test_early_verdicts_match_full_run` 对 7 组配置、多个种子逐一与“一次性抽满”参考实现比对）。
6. **批次计数**：`batch_counts.batches_dispatched` 是实际发出的派发次数（失败批也算一次
   发出）；`batches_succeeded` / `counted_batches` 是成功计数的批数；`batches_failed` 是
   失败批数。`samples[].completed_runs` 是该样本**实际完成**的抽次（早判后可小于 R）。

## 5. 两种操作方式

### 方式 A：一次性运行（推荐，Swagger 里点 `POST /screen/run` → Try it out → Execute）

```bash
curl -sS -X POST http://localhost:8000/screen/run \
  -H 'Content-Type: application/json' \
  -d @body_early.json        # 内容见下
```

`body_early.json`：

```json
{
  "sample_ids": [1, 10, 13, 16, 24, 30],
  "runs": 20,
  "max_deviations": 2,
  "seed": 20261207,
  "batch_size": 4
}
```

短路径别名 `POST /screen` 与隐藏别名 `/screening/run` 行为相同；请求体留空 `{}` 时使用
上述默认演示参数。

模拟指定批次失败（在请求里加 `"fail_batches": [2]`）：一次性流程在第一个被指定的失败批处
暂停并返回当前状态——失败批不推理、不计数，此前结论保留，受影响样本显示 `pending`。

### 方式 B：逐步任务（适合在 /docs 里像流水线一样操作、复核失败现场）

```bash
# 1) 建任务（不执行），拿到 job_id
curl -sS -X POST http://localhost:8000/screen/jobs -H 'Content-Type: application/json' \
  -d '{"sample_ids":[0,13,30],"runs":10,"max_deviations":10,"seed":20261207,"batch_size":2}'

# 2) 发出下一批；需要模拟该批失败时传 {"simulate_failure": true}
curl -sS -X POST http://localhost:8000/screen/jobs/<JOB_ID>/dispatch \
  -H 'Content-Type: application/json' -d '{"simulate_failure": true}'

# 3) 查看完整状态（批次台账 / 每样本完成次数与结论 / 每行记录）
curl -sS http://localhost:8000/screen/jobs/<JOB_ID>

# 4) 失败后原样重试同一队首批（传 {} 即可；掩码不变），或直接跑完剩余批次
curl -sS -X POST http://localhost:8000/screen/jobs/<JOB_ID>/dispatch \
  -H 'Content-Type: application/json' -d '{}'
curl -sS -X POST http://localhost:8000/screen/jobs/<JOB_ID>/run

# 任务列表 / 删除
curl -sS http://localhost:8000/screen/jobs
curl -sS -X DELETE http://localhost:8000/screen/jobs/<JOB_ID>
```

任务状态保存在 API 进程内存中（单容器、无外部依赖，与原服务“无需卷”一致）；容器重启即清空。

## 6. 实测演练结果（固定依赖、seed=20261207，真实 uvicorn HTTP 调用）

### 6.1 提前判完 —— 配置 `[1,10,13,16,24,30] / R=20 / K=2 / B=4`

* 120 个 `(样本,抽次)` 条目中实际完成 **68** 条；**实际发出 17 个抽样批**（每批 4 条，
  单批推理约 0.9 ms），无失败；
* 结论：**不稳定 `[13, 16, 24, 30]`**（交训练员复核），**稳定 `[1, 10]`**，无待判；

| 样本 | 工况 | 基准标签 | 完成抽次 | 偏离数 | 结论（决定批） | 说明 |
|---:|---|---|---:|---:|---|---|
| 1 | normal | imbalance | 20/20 | 0 | stable（#5） | 抽满仍 0 偏离 |
| 10 | normal | imbalance | 20/20 | 2 | stable（#10） | 恰好等于 K，抽满确认 |
| 13 | imbalance | normal | 8/20 | 3 | **unstable（#12）** | 第 12 批后 d=3>K，剩余 12 抽退出 |
| 16 | imbalance | imbalance | 4/20 | 4 | **unstable（#13）** | 首批 4 抽全部翻转 |
| 24 | looseness | normal | 8/20 | 5 | **unstable（#15）** | 两批累计 5 偏离 |
| 30 | looseness | normal | 8/20 | 5 | **unstable（#17）** | 两批累计 5 偏离 |

* 同样参数把 `batch_size` 改成 **8**：只发 **9 批**，六个样本结论完全相同
  （各样本完成抽次/决定批次随批边界变化，属预期；结论与抽满一致）。
* `trainer_review` 给出 4 个不稳定样本的偏离抽次明细，例如 #30 的偏离发生在 run
  2/5/6/7/8（预测标签多为 `imbalance`），#16 的 run 1..4 全部翻成 `normal`。

### 6.2 指定批次失败 —— 配置 `[0,13,30] / R=10 / K=10 / B=2 / fail_batches=[2]`

* 批 #1 成功（样本 0 的 run 0,1，0 偏离）；因 K=R=10，仅完成 2 抽时
  `0 + (10-2) = 8 <= 10`，样本 0 **提前判稳定并保留结论**（决定批 #1）；
* 批 #2（样本 13 的 run 0,1）按指令**模拟失败**：响应
  `campaign_status=failed_paused`，`batch_counts={dispatched:2, succeeded:1, failed:1, counted:1}`；
  失败批 `deviations=0`、无结果行；
* 样本 13、30 均为 `pending`、`completed_runs=0`；`rows` 中 `(13,run0)`、`(13,run1)`
  标记为 `state=failed_batch`、`batch_ordinal=2`；`failure_injection.triggered_ordinals=[2]`。

### 6.3 交互式“失败 → 重试 → 跑完”

同一参数经 `/screen/jobs` 逐步操作：强制第 1 批失败（计数 0、三样本全 pending）→
原样重试队首批（台账 #2 `ok`，条目与失败批完全相同，掩码不变）→ `/run` 跑完；
最终 `completed`，计数 `dispatched=4 / succeeded=3 / failed=1 / counted=3`，
三样本全部 stable；其每样本 `(verdict, completed_runs, deviation_count)` 与不带失败的
一次性 `/screen/run` 结果**逐项一致**（由
`test_stateful_job_dispatch_failure_retry_and_run_matches_clean_campaign` 断言）。

## 7. 结果导读与复核建议

* `summary`：`unstable_sample_ids` / `stable_sample_ids` / `pending_sample_ids` 与计数；
* `trainer_review`：训练员复核清单（仅不稳定样本），含基准标签、工况标签、偏离数、
  决定批次、每条偏离抽次的预测标签与四层掩码摘要；
* `samples[].run_results` 与顶层 `rows`：全部 `R` 条抽次台账，状态
  `completed` / `failed_batch` / `not_dispatched`；
* `batches[]`：批次台账（序号、状态、条目、偏离数、耗时、批内逐行结果）；
* `batch_counts` / `item_counts`：实际发出批数、成功计数批数、各样本完成抽次汇总。

建议复核优先级：首批即大面积翻转者（如 #16）与累计偏离率高者（#30、#24）优先；
复核时可按 `mask_digests` 复算同一密钥掩码，确认翻转来自掩码而非权重或分批。

## 8. 自动化校验

* `python3 -m pytest`（仓库根目录）：**65 passed**（原留存实验室 28 + 筛查 37）；
  其中包含 7 组配置的“早判 vs 抽满”等价性、掩码跨批不变性、阈值边界、失败记账、
  状态机重试、API 校验/别名/OpenAPI 契约。
* 容器测试命令 `pytest` 依赖 `PYTHONPATH=/app`（已在 `Dockerfile.test` 与 `Dockerfile`
  中设置；否则控制台脚本方式启动的 pytest/uvicorn 可能找不到 `app` 包）。

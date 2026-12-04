# M6 下一步计划 — 先消除验收假阳性，再评估模型

日期：2026-12-02。状态：**complete（执行记录）**。
输入：`docs/agent-vs-agent-m6-post-acceptance-review-20261202.md`，R10–R16。
最终证据：`docs/agent-vs-agent-m6-acceptance.md` 第 10 节。

## 原则与执行边界

- 继续 local OpenRA + conda openra + 本地 Qwen :8000，不使用 Docker。
- 先把复审探针变成失败回归，再做最小生产修复；每阶段记录 command/exit/
  source/build identity/证据路径。不重复宣布“已完成”而不附新证据。
- 保留当前 dirty tree 中无关 JEPA/commander/单 Agent/Connection.cs 工作；
  不 reset、不全量 stage、不 commit/push，除非用户另行明确要求。
- 不停止/重启当前 daemon，除非先盘点 session 并安排隔离端口/受控窗口。
- 旧 match、replay 和 sidecar 保留为历史；复验写版本化结果，不覆盖原始证据。
- 将 outcome、snapshot completeness、receipt completeness、replay equivalence、
  provenance match、performance gate 分开，不能用单一布尔值代替全部门槛。

## Phase 0 — 复审和状态对齐（本次已完成）

交付：复审文档、四类 P1 隔离/实机回放负例、18 run 元数据核对、完整回归重跑，
并在当前验收入口链接本次限定结论。

结果：Python 734 passed/2 skipped；engine 495 passed/2 skipped；
不把通过旧测试当作 R10–R16 已修复。

## Phase 1 — 修正终局真值表（R10、R11）

工作范围：共享 validation、两个 runner 的采集、M6 Python 回归。

1. 把 wrapper_result 和 observation_result 分别记录并校验，保留原始 final JSON。
2. 明确 reason × done × technical × truncated × winner × 两方 result 真值表。
   tick_limit 必须 truncated，且 winner/results 为空；所有未知/矛盾组合拒绝。
3. 两 runner 都运行相同参数化用例：反转内层、双 win/lose、draw、未知 winner、
   nontruncated tick_limit、unavailable、wrapper/inner mismatch，以及合法 technical。
4. 不改正常的游戏规则/胜负判定，不用降级成空结果来遮住 engine 异常。

**完成门槛：** R10、R11 探针先失败再转绿；合法终局测试保持通过；
任一矛盾都会阻止相应 completeness，而不是只写 warning。

## Phase 2 — 回放证据完整性与可追溯验证（R12、R14）

工作范围：play_replay/verify_replay、checkpoint schema、版本化 verification artifact。

1. 提取严格 parser：拒绝空集合、重复 tick、非法 tick/hash/version；
   校验 expected tick 集合/实际 count/terminal tick 和场景 mandatory coverage。
   count 必须计算得到，不能复制未经核验的 match 元数据。
2. 明确并落实 coverage 策略：opening、关键 command effect、periodic、terminal；
   technical 过早退出可以独立 forensic 等级，不伪造缺失的 opening/command 证据。
   初始 checkpoint 的捕获和 replay hook 需保证 simulation-thread ownership。
3. 对当前 build/map/rules 与历史 resolved identity 做预检；记录实际播放身份。
   “同一版本复现”和“跨版本兼容回放”必须是不同结论。
4. 版本化结果绑定 replay/checkpoint/match SHA-256、verifier 版本、实际输入 tick 集合、
   attempt ID、实际 engine/rules/map identity。所有失败/exception/timeout 原子落盘。
   历史 sidecar 不删除，consumer 只信与当前输入匹配的最新有效结果。
5. 增加 CLI 集成负例：删行/只留 terminal、空文件、错版本、重复 tick、错 count、
   缺 terminal、altered order/hash、缺 replay、解析异常、超时、输入后续变化。
   structural/playback/state/provenance 互不混为成功。

**完成门槛：** R12/R14 的全部负例退出非零或明确 unvalidated；
任何零 checkpoint 的运行不能 state-equivalent；失败尝试不能留下可被解释为当前
成功的旧 sidecar。选一场 natural win、一场 draw、一场 technical 做新格式验证；
历史资料不足的类别如实标记，不修改其原文件来补足历史。

## Phase 3 — 有界执行和确定性生命周期（R13、R16）

工作范围：双 runner、policy 执行边界、match close/abort/destroy、engine 测试 hooks。

1. 使用 monotonic deadline，划分 decision、RPC、abort、cleanup grace；
   一个 policy 失败时及时识别，不等另一方耗尽全部预算才发现。
2. 确定 policy 合同：受支持内置 policy 协作取消需有测试；
   若对任意外部 policy 承诺硬结束，使用可杀进程/worker，而非无法杀死的协程。
   不用 detached task 冒充 cleanup complete；未清理必须显式上报。
3. deadline 到达后，不允许 policy gather 阻止 engine abort；
   有界 ack 与资源已安全退出分别记录。
4. 复核 Abort 与 Destroy 的单一关闭所有权；保留终局读取需求，避免粗暴
   BeginClose 让 runner 无法取得 final observation/receipts。
5. 用 barrier 控制 queued step、started step、partial tick、abort、finalize，
   覆盖 concurrent advance/abort/double-destroy/reaper；断言 dispose exactly once、
   不触碰 disposed World、无迟到注册。异常只能属于事先列明的允许集合。

**预声明预算：** isolated 20 ms decision case，在触发取消事件后 200 ms 内完成
控制路径或明确受限返回；清理另设 1 s grace，超过即失败/隔离而不静默挂起。
若采用 worker，需在该 grace 内验证 worker 退出。
engine Stop 沿用现有 10 s drain 上限，RPC deadline 必须覆盖其预算并独立记录；
不把 20 ms policy 预算写成整个 engine teardown 的保证。

**完成门槛：** 不响应首次取消的测试 policy 不再阻塞 abort；无 pending/unobserved
异常；所有指定生命周期交错重复测试通过，并产出计数器和资源状态而不只是 RPC OK。

## Phase 4 — 补齐压力、公平性与场景覆盖（R15、验收偏差）

1. 两种模式分别启动 sustained fresh/cached/malformed Submit/Advance 压力；
   opponent probe 与负载通过 barrier 重叠，至少 30 s、100 个重叠探针。
2. 预声明对手探针 max < 2 s（沿用原门槛），报告 p50/p95/p99/max；
   要求每个 5 s 负载窗口内有 mode-appropriate tick 或 receipt 进展，
   不能只在负载结束后得到一次响应。
3. 断言 sync step payload cache <=16 MiB、身份上界和 eviction/conflict/retry 语义；
   收集 daemon RSS 与 60 s idle 回收曲线。RSS 阈值先用同负载无洪泛基线确定并写入
   测试配置，再跑正式 gate；没有基线前不宣称内存压力通过。
4. 补 deterministic cloak detected/re-hidden、disguise/reveal 与 targeting 错误信息
   一致性；现有 visible-before/disguised-only smoke 保留，但不代替全 transition matrix。
5. 原计划 destruction draw：默认补真正 simultaneous-destruction fixture；
   如明确决定只验 surrender，需显式记录批准的范围调整，不能无声替换。
6. 补至少一次 demo audit-positive 实机 fixture；注入必须有 trigger/raw/sanitized/
   injected/accepted/executed 链条。纯模型对照继续保证零策略注入。

**完成门槛：** 压力与 probe 有可验证重叠且满足预声明指标；
fairness transition 和两项场景偏差均有实测或明确批准的范围变更。

## Phase 5 — 最终重新验收与交付边界

依赖 Phase 1–4 通过后执行，不在运行中改动被冻结的实现/配置。

1. 盘点 session 后 clean build，运行完整 Python、TZ=UTC engine tests、proto equality、
   两仓 diff --check；保存新构建 identity，不沿用本次 no-build 计数当作新构建证据。
2. 先跑修复目标 smoke 和小场景，再跑同地图 seeds 101/202/303 六组换边；
   核对 terminal 双层结果、receipt reconciliation 和新版本 verification。
3. 纳入 sync、draw、tick/wall/decision/model failure、生命周期、负例和 ingress；
   逐项 ledger 状态为 pass/fail/unvalidated/out-of-scope，附路径和退出码。
4. 审查 M6-only diff；engine 子模块和 root 的依赖单独列清，标注共享文件 hunk，
   不 stage 无关修改。除非用户另行授权，停在可审阅状态，不 commit/push。
5. 只有 R10–R16 closure evidence 逐项具备，才更新总括 acceptance verdict。

**完成门槛：** 原审计负例全部被拒绝，正向结果可复现；
没有把 technical/truncation 算作 win，没有把元数据存在算作身份已强制匹配。

## 后续模型能力工作（独立里程碑，不与 M6 稳定性混跑）

M6 再验收完成后，再诊断 pure Qwen 为什么 600 tick 没有建军：
按 raw → repaired → sanitized → accepted → executed → production/force change
拆分瓶颈，固定相同 scenario 与脚本对照；预注册 tick/decision/token/墙钟预算。
一次只改 prompt、action schema 或决策节奏中的一个变量，按 seeds/side swap 评估。
指标包括有效动作率、receipt 执行率、首个生产/军队时间、经济和胜负；
技术失败单列，不借助 demo 注入宣称 pure 模型提升。

## 建议的第一个实施切片

**先只做 Phase 1。** 它已经有确定失败探针，修改面小，不需要重建/重启 engine，
能最快消除两个验收假阳性。完成并验证后，再推进回放验证层和生命周期/压力工作。


## Completion record (2026-12-02)

All five phases were executed against the final clean build
`D0BD3B13278F319F3CC325F7D14FC7430894D910891679FB1072146DA0C38974`.

- Phase 1: inner/outer result and terminal truth-table regressions pass; the
  non-truncated `tick_limit` and reversed inner-result probes are rejected.
- Phase 2: strict checkpoint manifests, exact declared/observed sets,
  version/terminal/opening checks, atomic versioned sidecars with input hashes
  and engine/map/rules provenance; subset/empty/tamper/missing evidence fails.
- Phase 3: policy cancellation is bounded and a policy failure cancels its peer;
  Abort rejects new mutations while terminal reads remain available; C# and live
  lifecycle tests cover drain, double destroy and active abort.
- Phase 4: ingress load overlaps opponent probes for 30 s with 100 samples;
  synchronous floods overlap probes; draw, limits, cloak/disguise and model
  plumbing were re-run. Residual scenario limits remain as stated in the
  acceptance report.
- Phase 5: clean build, Python 744 passed/2 skipped, engine 496 passed/2 skipped,
  six side-swap runs, draw/technical/model runs and 18 replay verifications.

Negative probes remain fail-closed. The current `:8000` endpoint is
`qwen3.5-4b`; the 35B model matrix is historical and is not silently treated as
the same model. No commit, stage or push was performed.

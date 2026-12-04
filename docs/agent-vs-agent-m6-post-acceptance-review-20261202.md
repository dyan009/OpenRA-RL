# M6 验收后复审 — 2026-12-02

## 结论

**Resolved after remediation（2026-12-02）。** 本节的 R10–R16 已按
`docs/agent-vs-agent-m6-remediation-plan-20261202.md` 实现并重新验证；
最终构建、测试、矩阵和负例见 `docs/agent-vs-agent-m6-acceptance.md`
第 10 节。以下保留原始“Request changes”复审记录，作为历史证据，不再是当前
状态。

原始复审判断是：当前校验器仍能接受自相矛盾的终局/不完整的回放证据，且
policy 取消没有硬性结束边界。修复后，这些失败探针均被拒绝，六组换边矩阵
在新构建上全部通过。

## 范围和方法

- 检查双 runner、共享 validation、replay 播放/验证、checkpoint/provenance、
  engine 生命周期入口，以及 ingress/lifecycle smoke 和相关测试。
- 重新执行完整 Python 测试和现有二进制的 engine 测试。
- 读取最终 18 个 run 的 match、checkpoint 和 verification sidecar。
- 对 draw artifact 的隔离副本运行真实 native replay 负例，不改原始比赛文件。
- 使用 isolated client/policy 探针验证终局结果和不响应首次取消的异步任务。
- 未重建 engine、未重启 daemon、未重新跑完整 18 场比赛/回放；不把历史实跑当成本次重跑。
- 未委派 agent，未 stage/commit/push，未修改 JEPA/commander/单 Agent 实现或历史 Connection.cs。

证据目录：`/tmp/opencode/m6-post-acceptance-review-20261202/`。
主要文件为 `review_probes.py`、`probe-results.json`、`probes.log`、
`pytest.log`、`dotnet.log`、`subset-replay.log` 和 `empty-replay.log`。

## 重新核实的正向结果

| 项目 | 本次结果 | 证据 |
|---|---|---|
| Python 全量测试 | 734 passed, 2 skipped；exit 0 | `pytest.log` |
| Engine 测试，TZ=UTC，--no-build | 495 passed, 2 skipped, 0 failed；exit 0 | `dotnet.log` |
| 当前 OpenRA.Mods.Common.dll | SHA-256 与历史最终构建一致 | `probe-results.json:engine_sha256` |
| 原始 18 份 sidecar | 三个 replay 状态均为 true | `probe-results.json:artifact_audit` |
| 六场换边比赛 | checkpoint 数量与 match 记录一致，末 tick 对齐 | 同上 |
| 三场 technical 终止 | artifacts_complete=false，与 unavailable 限制相容 | 同上 |

二进制 SHA-256：
`a1a618a4055e1c87aaf6ff180eb4fff124d6a63184ebf806d5537a878b023f16`。

600-tick 模型 run 各有四个 checkpoint，首个为 tick 152，末个为 tick 600；
三场 technical run 各只有一个 terminal checkpoint。因此不能把所有类别都描述为
已经验证“opening、command effect、intermediate、terminal”覆盖。
这不否定已比较的 tick；它限制了能提出的覆盖结论。

## Findings

编号沿用原复审 R1–R9，新增 R10–R16，避免覆盖历史问题记录。
P1 为建议阻塞总体 sign-off 的正确性问题；P2 为验收证据/可靠性不足。

### R10 / P1 — 双 runner 未校验内外层 result 一致性

位置：`openra_env/multi_agent/runner.py:585-620`、
`openra_env/multi_agent/sync_runner.py:628-660`、
`openra_env/multi_agent/validation.py:88-134`。

采集器保留 wrapper `resp.result`，但未把 `GameObservation.result` 加入共享校验；
内层结果虽然写入 final JSON，却不会决定 snapshots_complete。

**隔离复现：** final state 指定 Multi0 胜；wrapper 为 Multi0=win、Multi1=lose，
内层故意反转为 lose/win。两个 runner 均返回：

```text
snapshots_complete=true
snapshot_errors=[]
```

证据：`probe-results.json:reversed_inner_result` 和对应 `inner-result-*` 副本。
这证明快照完成标志仍存在假阳性，并不证明历史 engine 实际发出了反转快照。

修复门槛：同时保留 wrapper/inner result 并比较，覆盖两 runner；
competitive、draw、technical、tick_limit 的合法和非法组合都要有回归。

### R11 / P1 — 非 truncated 的 tick_limit 可携 winner 和任意结果通过

位置：`openra_env/multi_agent/validation.py:43-64,114-134`。

`tick_limit` 属于已知 reason，但仅在 truncated=true 分支约束 winner/results。
如果 truncated=false，它绕过 competitive/draw 分支，最终没有错误。

**隔离复现：** done=true、reason=tick_limit、truncated=false、winner=Multi0，
且双方 wrapper 都为 win，得到：

```text
state_errors=[]
observation_errors=[]
```

证据：`probe-results.json:invalid_tick_limit`。
应定义完整 reason/flags/winner/results 真值表并 fail closed，而不是只验证正常路径。

### R12 / P1 — 回放验证没有强制 checkpoint 集合、版本和非空覆盖

位置：`scripts/play_replay.py:77-112`、`scripts/verify_replay.py:50-78`。

当前只比较输入 checkpoint 文件里剩下的 tick，不与 match 中声明的 count/ticks
核对；canonical_version 也未参与判断。sidecar 的 count 直接复制 match 字段。

**真实 native 复现，仅修改副本：** 原 draw 有五个 checkpoint；只保留 terminal
一个 checkpoint，并把 canonical_version 改成错误字符串，验证仍 exit 0：

```text
actual_checkpoints=1
sidecar.checkpoint_count=5
replay_state_equivalent=true
```

**第二个真实 native 复现：** 直接调用 play_replay.py，传入空 checkpoint 文件，
仍 exit 0 并打印 `REPLAY_STATE_OK checkpoints=0`。
注意：verify_replay.py 对完全空文件会标为 unvalidated 并返回 2；
这个空集合问题位于直接播放入口，不能混称两个入口均接受空文件。

证据：`probe-results.json:subset_wrong_version,empty_direct_playback`。
已经有 altered-order/hash-tamper 负例，不等于删除覆盖证据也能 fail closed。

修复门槛：非空/schema/version/hash 格式/唯一且合法 tick 校验；
声明 tick 集合、actual count 和 mandatory coverage 一致；
拒绝删行、重复、错版本和缺 terminal；旧 artifact 缺完整证据时标 unvalidated。

### R13 / P1 — policy 超时后的 gather 无界，无法保证整体有界终止

位置：`openra_env/multi_agent/sync_runner.py:505-515`；
实时 runner 同类 cleanup 见 `openra_env/multi_agent/runner.py:401-406,518-524`。

超时后 cancel，再直接 await gather。asyncio cancellation 是协作式行为，
policy 若捕获 CancelledError 后继续等待，runner 会卡在 Abort 请求之前。
既有 _HungPolicy 测试会正常响应 cancel，因此无法覆盖这一边界。

**隔离复现：** 20 ms 决策预算，policy 在收到取消后等待释放事件；
取消已通过事件确认发生，之后再观察 150 ms，_decide_round 仍未返回。
只有探针释放 policy 才返回 wall_timeout。

证据：`probe-results.json:cancellation`。
本次没有让实际 Qwen/vLLM 卡死，也不声称现有 HTTP client 一定忽略取消。

修复门槛：统一决策/RPC/abort/cleanup 预算；先确保 engine 能安全终止，
再处理受限 cleanup；若要对任意 policy 提供硬保证，需要进程隔离/可终止 worker，
不能把多套一层 wait_for 当作强制终止协程。明确支持和不支持的 policy 合同。

### R14 / P2 — sidecar 可保留过期成功，且未绑定当前验证输入/构建

位置：`scripts/verify_replay.py:29-38,61-81`。

成功 sidecar 写好后，若 replay 缺失，函数早退返回 1，不更新旧 sidecar。
结构解析异常和 subprocess 超时也没有统一结果落盘。
当前 sidecar 不含 replay/checkpoint/match 文件哈希或验证器版本，
验证脚本也没有强制校对历史 build/map/rules manifest 与实际播放环境。

**隔离副本复现：** 在副本验证成功后移除其 replay，再验证，exit 1，
但旧 sidecar 仍保留 replay_state_equivalent=true。
证据：`probe-results.json:missing_replay_stale_sidecar`。
CLI 消费者若正确读取退出码会发现失败；只读 sidecar 的消费者则会被误导。

修复门槛：每次尝试都产生原子、带 attempt ID 和验证器版本的结果，绑定输入与
实际执行身份；异常/缺失/timeout 不得让旧 true 代表当前状态。
历史文件保持原样，用新版本 sidecar/索引表达最新状态和 provenance。

### R15 / P2 — ingress smoke 没有测量“洪泛期间”的对手服务

位置：`scripts/smoke_match_ingress.py:55-99,104-123`。

实时 smoke 先 await 完全部 malformed，再 await 完全部 cached retry，
最后才测 opponent observation。得到的 1 ms 是洪泛结束后的延迟。
sync_flood 只是几个串行调用，并未生成并发洪泛。
目前可以说这些请求能拒绝/返回，但不能据此宣布双模式抗洪泛隔离门槛通过。

修复门槛：使用显式 barrier 保证负载与对手探针重叠；分别覆盖 fresh/cached/
malformed Submit 和 Advance，记录重叠数量、p50/p95/p99/max、tick/receipt 进展、
cache bytes 和 RSS。提前固定阈值，而非完成后追认。

### R16 / P2 — lifecycle 实机竞争测试缺少确定性入场和异常断言

位置：`scripts/smoke_match_lifecycle.py:101-126`；
`RLBridgeService.cs:444-457`、`RLSessionManager.cs:307-378`、
`RLMatchCoordinator.cs:1201-1293`。

active advance/destroy 依赖 sleep(0.001) 猜测竞争窗口；gather 的异常仅打印类型，
没有限制允许状态。Destroy RPC 本身 best-effort 吞异常并返回，因此 RPC 返回不能
单独证明 exactly-once disposal 或没有 post-dispose access。

源码另外显示 AbortMatch 不经 active-operation guard，Abort 也不设置 BeginClose，
而 Destroy 会设置 BeginClose 后 finalization。这是需要专项排程测试的生命周期
所有权风险，**本次未复现 use-after-dispose，不将其描述为已确认内存安全故障**。

修复门槛：在进入 step、部分 tick、abort、dispose 等边界增加仅测试用 barrier/
计数器；禁止异常被 smoke 当作通过；验证一个 finalizer、dispose 计数、abort/destroy/
advance 的允许交错、quarantine/reaper 恢复与跨 session 隔离。

## 对原结论的调整

- 保留“实现明显进步、完整测试目前通过、受控六场自然终局有证据”。
- 将“所有 R1–R9 完全关闭/无正确性 blocker”改为历史验收判断，而非当前总门槛。
- 不把 representative checkpoint 等价升级为逐 tick 或所有 mandatory phase 覆盖。
- simultaneous surrender 和 simultaneous destruction 不是同一个 fixture；原计划
  仍写 destruction，最终用了 surrender，需要显式批准范围变更或补测原目标。
- demo 实机 injected=0 加正向 unit test，可说明两种独立证据，但不能替代原计划
  要求的 demo audit-positive 实机 fixture。
- 暂不进入模型能力优劣结论：600 tick 内未建军/未胜只能描述该窗口，不能证明
  长期无能力，也不能将增加游戏长度本身当作基础设施修复。

## 可复现命令

```bash
/home/aaron/miniconda3/envs/openra/bin/python \
  /tmp/opencode/m6-post-acceptance-review-20261202/review_probes.py

/home/aaron/miniconda3/envs/openra/bin/python -m pytest -q
TZ=UTC PATH="$HOME/.dotnet:$PATH" \
  dotnet test OpenRA/OpenRA.Test/OpenRA.Test.csproj --no-build
```

探针仅在自己的 /tmp/opencode 子目录中改副本；原始 18 个比赛目录未改写。
探针脚本是复审时的可复现证据，下一阶段应将这些负例移入正式自动化测试。

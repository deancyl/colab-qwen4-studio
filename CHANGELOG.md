# Changelog — Colab Qwen4 Studio

本文档采用 **「大白话体验说明 + 底层技术细节」** 双轨记录重要版本变更，方便日常使用快速了解变化，也方便开发者查阅工程实现。

---

## v0.2.11 (2026-12-20) — 修复 Strata 回退路径误拉旧版 `0.1.79` Bug，对齐 `v0.2.34 / 0.1.84` 与 `v0.2.35`

### 1. 彻底修好 Strata 引擎回退直下「误选旧版、包还更大」的隐藏 Bug
- **大白话**：平时我们主路径走官方 `install.sh`，新装已经会自动用到最新的 Strata `v0.2.35`（Control `0.1.85`）。但在需要直下 `strata-q4-lite` 引擎的回退路径里，官方下载清单把旧版 **`0.1.79`** 排在了新版 **`0.1.84`** 前面，旧代码拿到第一条就停，导致会**误下旧版**——不仅少了长上下文加速特性，下载包还白白多出约 200~420 MiB。现在改成按版本号严格挑最新，回退路径也能稳稳命中 **`0.1.84`**，下载更快、占用更小。
- **技术细节**：
  - `src/core/remote_qwen4_worker.py` 的 `_resolve_strata_q4_lite_asset_url()` 新增内部 `_ver_key()` 语义版本元组解析（按整数比较，避免 `"0.1.100" < "0.1.84"` 字符串序误判）；
  - 解析官方 `strata-feed.json` 的 `shape_engines.packages` 时改为收集全部匹配项后取最高版本，实连官方清单验证 `cuda12` / `cuda13` 均正确命中 **`v0.2.34 / strata-q4-lite-0.1.84`**；
  - GitHub Releases 回退扫描从 `?per_page=5` 扩展到 `?per_page=10` 并按版本择优，自动跳过不含 Linux CUDA `q4_lite` 资产的 `v0.2.35` 等版本；
  - 离线硬编码 fallback 与相关注释从 `v0.2.32 / 0.1.81` 同步更新为 **`v0.2.34 / 0.1.84`**（二进制换算体积变化：CUDA13 **`743.5 MiB → 536.4 MiB`** / 安装后 **`1.23 GiB → 849 MiB`**；CUDA12 **`1258.6 MiB → 835.1 MiB`** / 安装后 **`2.20 GiB → 1.37 GiB`**；新增 `strata_q4s_tier` 与 `strata_spec_long_ctx` 标记）。

### 2. 对齐 Strata `v0.2.33–v0.2.35` 真实可用收益与 Free T4 边界
- **大白话**：主路径 `install.sh` 拉到最新 **Control `0.1.85`（v0.2.35）** 后，工具调用吞回复、分片模型导入报错、以及旧版 `.strata` 开 DFlash2 暗中退回 MTP 等坑都由上游自动修好了；对于免费 T4 装不下的 `NemoChonk-Nano-95B`（35.53 GiB 起）和只支持 30/40/50 系显卡的加速开关，本版本保持克制**不硬塞进主界面**，避免误选踩坑。
- **技术细节**：
  - 上游自动带入修复（经核验发布说明）：`#10174` / PR `#10195`（reasoning 或 `</think>` 反引号后 tool call 不再变空回复）、`#10203`（兼容缺失 `</parameter>` 闭合）、`min_p=0` 真实透传、`#10225` / `#10226`（分片与 Gemma 4 GGUF 导入校验）、`#10186`（损坏引擎校验替换）、`#10210`（防自定义 GGUF 误回退下载 32 GB 官方底模），以及 `v0.2.33` DFlash2 路径修复与校准专家顺序；
  - 已核查仓库 `src/` 无废弃 `--vram-reserve` 传参；明确未纳入 Free T4 主界面选项：`NemoChonk-Nano-95B-A7B`（`Compact 35.53 GiB` / `Ultra 47.22 GiB`）、`STRATA_KQP_CUDA_FAST=1`（仅 `sm_86/sm_89/sm_120`，不含 T4 `sm_75`）、`STRATA_SM120_PERF`、`STRATA_RTX30_Q4_EXACT`。

### 3. 回归测试与实连验证
- `tests/test_qwen4_studio.py` 更新 `test_01_strata_asset_url_feed_releases_and_v0230_fallback`（红灯先行复现 `0.1.79` 排在 `0.1.84` / `0.1.100` 之前的真实顺序），修复后在线实连 `strata-feed.json` 探针通过，全量 **234/234** 单元测试与语法检查全部通过。

---

## v0.2.10 (2026-12-20) — 接入 Muse Glimmer 1.5 30B 双选项（官方版 + 无审查版）、DFlash-2 块扩散与按模型路由 `b13518`

### 1. 新增 Meta 最强 30B 级编程 Agent 双选项（官方稳态 + 无审查 0% 拒答）
- **大白话**：在「终端编码与 Agent 工具（Codex / OpenCode）」卡片里新增两个实验档选项——**官方版**（写代码、跑终端更强，DeepSWE v1.1 实测 74.1%）和 **AtomicChat 无审查版**（2026-12-19 更新版，实测拒答压到 0% 且智力持平原版）。两档默认都帮免费 T4 选好了 **3-bit 主权重 + 更省显存的 Q4_0 草稿器**，开看图会自动切换到更轻的 2-bit 主权重并借用官方 Q4 视觉模块，避免爆显存。
- **技术细节**：
  - `src/core/model_catalog.py` 新增 `muse_glimmer` 家族识别、`is_compatible_external_mtp()` 跨族防误挂守卫，以及 3 个预设（`unsloth-muse-glimmer-15-30b`、`bartowski-muse-glimmer-15-30b`、`atomicchat-muse-glimmer-15-30b-uncensored`）和 2 个 Codex 目录项；
  - **Free T4 精确二进制显存账**（`15360 MiB = 15.00 GiB`，净预算 `14.25 GiB`）：
    - 官方纯文本：`bartowski IQ3_XXS` (`10.754 GiB`) + `ggml-org dflash Q4_0` (`1.466 GiB`) = **`12.220 GiB`**（净余 **`~2.03 GiB`**）；
    - 官方看图：`unsloth UD-IQ2_XXS` (`10.003 GiB`) + `unsloth mmproj Q4_K_M` (`1.550 GiB`) + `ggml-org dflash Q4_0` (`1.466 GiB`) = **`13.019 GiB`**（净余 **`~1.23 GiB`**）；
    - 无审查纯文本：`AtomicChat IQ3_XXS` (`10.377 GiB`，Top-1 `89.97%`) + `ggml-org dflash Q4_0` (`1.466 GiB`) = **`11.843 GiB`**（净余 **`~2.41 GiB`**）；
    - 无审查看图：`AtomicChat IQ2_M` (`9.169 GiB`) + 跨仓复用 `unsloth mmproj Q4_K_M` (`1.550 GiB`) + `ggml-org dflash Q4_0` (`1.466 GiB`) = **`12.185 GiB`**（净余 **`~2.06 GiB`**）；
    - **Pro L4/A100**：官方 `unsloth UD-Q4_K_XL` (`14.609 GiB`) / 无审查 `AtomicChat IQ4_XS` (`14.173 GiB`，Top-1 `94.91%`, KL `0.0236`) + `unsloth dflash Q4_K_M` (`1.755 GiB`)，`ctx=32768`。

### 2. 按模型自动升级 `llama.cpp b13518`（老模型零影响）
- **大白话**：老版本的推理引擎 `b13171` 比 Muse Glimmer 1.5 早发布了 7 天，直接跑会不识别它的视觉和 DFlash-2。现在只要选到 Muse Glimmer 1.5，后台就会自动改用包含官方支持的 **`b13518`** 预编译包；其他老模型（Gemma 4、Qwen4/3.6/3.5、LFM2.5、Ling-mini）依然走熟悉的 `b13171`，不折腾、不破坏缓存。
- **技术细节**：保留全局默认 `DEFAULT_LLAMA_TAG = "b13171"` 不变，新增 `MUSE_GLIMMER_LLAMA_TAG = "b13518"`（含 PR #35153 `muse-glimmer` 1.5 视觉/视频支持与完整 CUDA 12.8 预编译包）；`RuntimeManager.validate_deploy_request()` 仅在 `model_family == "muse_glimmer"` 且未显式指定自定义 tag 时自动路由至 `b13518`。

### 3. 打通 `draft-dflash2` 块扩散加速与智能回退
- **大白话**：Muse Glimmer 1.5 的杀手锏是并行猜词的 DFlash-2 草稿器。为了防止免费 T4 显卡算力吃紧，默认先用保守的 **`n=7`**（Pro 付费卡默认拉满官方 **`n=15`**），同时下拉框补上了 `n=15` 选项，方便你在实机测速后自由切换对比；如果某个旧构建只认 `draft-dflash`，启动时会自动降级兼容不报错。
- **技术细节**：
  - `runtime_manager.py` 与 `remote_qwen4_worker.py` 白名单新增 `draft-dflash2`（`mtp_max_cap = 15`，`default_p_min = 0.0` 防无 confidence head 误剪枝），Free T4 默认压紧 `-b 512 -ub 256`；
  - `_assemble_llama_cmd()` 动态探测 `help_text`：缺失 `draft-dflash2` 且存在 `draft-dflash` 时自动回退；注入官方推荐采样 `--temp 1.0 --top-p 0.95 --top-k 64`；视觉开启时支持追加 `--image-max-tokens 4096`；严禁开启 `--swa-full`（保留 3:1 局部滑动窗口 `2048`，32K `q8_0` KV 仅约 **`262 MiB`**）。

### 4. 前端 UI、遥测与历史回填全链路闭环
- **大白话**：新增两张选项卡片并明确标出「实验」「预计 25–48 tok/s（待实测）」「b13518」徽章；右侧遥测面板和测速对比表现在能准确区分显示 `DFlash2 n=7` / `DFlash2 n=15`，重启软件也会正确记住上次选的是官方版还是无审查版。
- **技术细节**：`src/static/index.html` 与 `src/static/app.js` 同步补齐 `muse_glimmer_15` / `muse_glimmer_15_uncensored` 单选值、`#deploy-mtp` 的 `n=15` 选项、`deployBody.spec_type = "draft-dflash2"`、遥测与 Benchmark 表格渲染及 `inferredQ35Var` 配置回填（修复 1 处闭合括号并通过 `node --check`）。

### 5. 自动化回归验证
- 新增 `MuseGlimmer15IntegrationTests`（4 项专项用例，红灯先行 TDD），全量 **234/234** 单元测试、`compileall` 与 `node --check` 全部通过。

---

## v0.2.9 (2026-12-18) — 全链路审计加固：退出零残留、Pro 野卡真兜底、竞速热复用与交互打磨

### 1. 退出再也不会偷偷留下一堆后台残余进程
- **大白话**：以前在网页右上角点「退出服务」或顶部新版横幅点「安全退出以重启」，虽然主程序退了，但后台还会漏下几个看不见的 Python 桥接进程占着内存。现在点退出会干干净净一并收掉。
- **技术细节**：在 `src/routers/studio_router.py` 的 `POST /api/system/shutdown` 中，严格按照「先停云端 Pro、再关本地进程池」的顺序，在 `runtime_mgr.shutdown()` 之后补充调用 `adapter.close()`，确保在 `os._exit(0)` 跳过 `atexit` 前主动释放 `_PersistentBridgeWorkerPool` 内的全部 `--serve` 常驻子进程。

### 2. Pro 付费算力「防野卡扣费」保护真正闭环生效
- **大白话**：如果你用 Pro 付费卡，在刚点启动、卡还在申请中的节骨眼突然点了退出，以前可能会漏掉正在申请中的那张卡导致云端空跑扣 CCU；现在无论卡是刚在申请还是已经跑起来，退出或点「释放全部运行时」都会统一停掉并清空登记。万一电脑断电崩了，下次打开也会在日志里提醒你检查残留。
- **技术细节**：
  - `src/core/runtime_manager.py` 的 `RuntimeManager.shutdown()` 汇总当前活跃 Pro `(account, session_name)` 与 `pending_pro_sessions.json` 中记录的全部待建/活跃会话，去重后逐一调用 `adapter.stop_runtime()`，最后调用新增的 `clear_all_pending_pro()` 原子清空落盘文件；
  - `POST /api/runtimes/stop-all` 联动调用 `runtime_mgr.clear_all_pending_pro()`；
  - `__init__()` 启动加载若发现未清空的残留记录，仅写入 `warn` 级日志告警，不阻塞启动流程。

### 3. 遇到 HTTP 412 冲突时「点取消不再误伤」&「开竞速也能无缝复用热卡」
- **大白话**：
  - 以前遇到 412 冲突点「确认接管」后，如果中途反悔点取消，这个“强杀接管”标记会偷偷残留到下一次正常启动，导致下一次误杀浏览器里的 Colab 笔记本；现在取消就彻底作废。
  - 以前开启「2×2 错峰竞速」抢卡时，如果上次退出特意留着一张 Free T4 热复用，竞速模式会直接报 412 拦住你；现在竞速模式也会先安全领养你自己在线的同名热卡，直接秒复用。
- **技术细节**：
  - `src/static/app.js` 在 `#btn-deploy-colab` 点击回调入口立即将 `state._pendingForceTakeover` 读入局部变量 `isForceTakeover` 并清零，消除任何提前 `return` 分支带来的状态泄漏；
  - `src/core/runtime_manager.py` 的 `_acquire_via_race()` 在整批并发 `_racer` 线程全部结束且无新卡胜出后，在主线程单线程顺序对 `too_many_active`（412）或 `already_exists` 账号调用 `_try_reuse_existing_runtime()`，领养成功直接透传 `reused_existing=True`（零并发竞态、绝不误杀已有实例）。

### 4. 抢卡策略记住你的选择 + 主动退出不再误弹红色崩溃提示
- **大白话**：
  - 下拉框切到「2×2 错峰竞速」后，刷新页面或重启软件终于不会悄悄跳回「顺序轮询」了；
  - 主动点「退出服务」或「安全退出以重启」后，窗口会温和显示「已安全退出，可关闭此窗口」，10 秒后不再误报吓人的红色「本地后台已断开」警告；
  - 右键右下角托盘点「退出服务」时，托盘图标会立刻消失给你反馈，同时后台保证只执行一次退出清理并完整写入日志；
  - 后台挂机时减少不必要的磁盘扫描，Strata 启动提示也不再写死旧版本号。
- **技术细节**：
  - `acquire_strategy` 接入 `studio_router.py` 的 `local_override_keys`、`GET /api/studio/config`、`POST /api/runtime/deploy` 与 `app.js` 的 `bootstrap()` 还原和 `change` 即时落盘；
  - `app.js` 新增 `state.intentionalShutdown` 与 `markIntentionalShutdown()`，短路 `pollRuntimeAndLogs()`；删除 `bootstrap()` 中重复的 CLI 版本横幅渲染代码并将 `/api/health` 轮询放宽至每 15 轮（约 52.5 秒）；
  - `studio_router.py` 初始化缓存 `find_ffmpeg_binaries()` 供 `/api/health` 与 `/api/debug/info` 复用；
  - `src/core/desktop_shell.py` 为 `_shutdown_all()` 增加 `_shutdown_lock` + `_shutdown_done` 幂等保护，托盘 `on_exit` 先 `icon.stop()` 再收尾并补齐「已优雅退出」日志；
  - `src/core/remote_qwen4_worker.py` 将装配进度文案去硬编码为 `"正在装配 Strata 统一主引擎与配置..."`。

### 5. 自动化回归验证
- 新增 `V029AuditFixesTests`（5 项专项用例，红灯先行 TDD），全量 **230/230** 单元测试、`compileall` 与 `node --check` 全部通过。

---

## v0.2.8 (2026-12-18) — 统一底座收尾：传输异常淘汰重建与旧版后台提醒横幅
- **大白话**：电脑休眠唤醒或切代理后，后台常驻连接坏掉会自动换新重连，不再卡死报错；更新完本地代码如果忘了重启后台，页面顶部会自动弹出温和横幅提醒并支持一键安全退出重启。
- **技术细节**：`bridge_adapter.py` 新增 `_is_transport_pool_error()` 与 `_PersistentBridgeWorkerPool.release(..., healthy=True)`（传输异常标 `healthy=False` 淘汰重建并自动重试幂等读，HTTP 412 等业务错误继续复用）；前端接入 `/api/health` 的 `buildStale` 字段渲染 `#restartBanner` 与 `#btn-restart-shutdown`；全量 225/225 单测通过。

## v0.2.7 (2026-12-18) — 范式 A 统一底座升级
- **大白话**：账号和算力查询从每次冷启子进程变成常驻热池响应更快；支持 2×2 错峰竞速抢卡、HTTP 412 网页端冲突防误杀接管、缺货排队「立即重问」、网页端解绑账号与一键释放全部运行时，右下角托盘新增「释放云端 GPU」和「打开日志目录」。
- **技术细节**：`bridge_worker_cli.py` 新增 `--serve` 常驻模式（`os.dup(1)` 独占协议输出隔离第三方噪声）与 `remove_account`；`bridge_adapter.py` 新增 4 进程常驻池与零子进程 `detect_colab_cli_version()`；`runtime_manager.py` 新增 `_acquire_via_race`、HTTP 412 保护（`stage="conflict_412"`）、`trigger_retry_now()`、`pending_pro_sessions.json` 与 `pro_session_epochs`；`desktop_shell.py` 新增 `ensure_valid_stdio()` 与 4 项托盘菜单。

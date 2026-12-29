# Iteration Log — `colab-qwen4-gui`

## v0.2.16 (2026-12-29) — 接入 Unsloth Dynamic v3.5 (`UD-IQ2_XS` / `UD-IQ3_S`) 与 Free T4 实机闭环测试
- **上游核实**：`unsloth/Qwen4-35B-A3B-GGUF` 于 `2026-12-28` 推送 11 个 UD3.5 档位（仅替换 `00001-of-00002.gguf`，`00002` Engram 维持 `2026-12-04` 不变；官方基准均外挂 BF16 Engram 测得）；`UD-Q4_K_M` / `UD-IQ4_XS` / `UD-Q5` 暂未更新。
- **Free T4 实机闭环实测**（`Google Colab Free T4` · `Tesla T4 15360 MiB` · `llama.cpp b13721` · `ctx=16384` · `k8v4` · MTP `n=3`）：
  - **实测 A（纯文本 `UD-IQ2_XS`）**：冷启动 `152.72s`（首轮 `--lazy-mode on` 触发 page cache 预读 `166s`），峰值显存 **`12947 MiB`（`12.644 GiB`）**（余量 `1.61 GiB` / `14.25 GiB` 净预算），RAM 推理后 `2.97 / 12.67 GiB`；对话 **`27.15 tok/s`**（MTP `41.1%`），代码 **`32.92 tok/s`**（Prefill `80.44 tok/s`，TTFT `472.4 ms`，MTP `55.9%`）；`tool_calls` **PASS**（`2.42s`，MTP `93.3%`）。
  - **实测 B（看图 `UD-IQ2_XS` + `mmproj-F16.gguf`）**：热启动 `65.67s`，峰值显存 **`13891 MiB`（`13.565 GiB`）**（仅余 `0.685 GiB`），RAM `2.98 / 12.67 GiB`；对话 **`30.12 tok/s`**（MTP `51.0%`），代码 **`31.72 tok/s`**（MTP `53.6%`）；128×128 合成图识别准确（`28.93 tok/s`，MTP `42.4%`）。因高分辨率多图余量偏紧，Free 开看图默认自动回落 `UD-IQ2_XXS`。
  - **实测 C（`UD-IQ2_XS` + 外挂 `engram-Q8_0` `20.266 GiB` `--ple`）**：**0 OOM**，热启动 `71.64s`，峰值显存不变 **`12947 MiB`（`12.644 GiB`）**，RAM 推理后仅 **`2.66 / 12.67 GiB`**；对话 **`26.54 tok/s`**（MTP `45.2%`），代码 **`29.92 tok/s`**（MTP `44.3%`）；`tool_calls` **PASS**（`2.41s`，MTP `87.9%`）。
- **代码改动**（不动无审查版与 Strata 逻辑）：
  - `src/core/model_catalog.py`：`unsloth-qwen4-35b-a3b` 默认升级为 Free `UD-IQ2_XS`（开看图自动回落 `UD-IQ2_XXS`）/ Pro `UD-IQ3_S`，补齐精确 GiB 与 UD3.5 标注（注明 `Q4_K_M` 暂未升 UD3.5）。
  - `src/core/runtime_manager.py`：`ALLOWED_QUANTS` 补充 `UD-IQ2_XS`、`UD-IQ3_S`。
  - `src/static/app.js` / `src/static/index.html`：同步默认档位、看图回落、`UD3.5` 徽章、真实实测速度 `27–33 tok/s` 及 Strata 预打包非 UD3.5 提示。
- **验证**：新增 `test_08_unsloth_qwen4_ud35_quants_and_vision_fallback`（先红后绿）；全量 **263/263** 通过（`21.476s`，0 `ResourceWarning`），`py_compile` 与 `node --check src/static/app.js` 通过。

## v0.2.15 (2026-12-28) — 锁定 Strata `v0.2.41 (0.1.93)` 全链路防漂移
- **问题定位**：例行检查上游 `Niko1221/Strata` 发现 `releases/latest` 已指向 `v0.2.44`（Terminal `0.1.96` 内置 Python 缺失 `pip`，导致默认 `PLE-Q4` 路径在 `setup.py` Step 3 报 `No module named pip` 回退 `llama.cpp`），且 `q4-lite 0.1.94` 存在上游 `#11593` 前缀缓存跳过工具调用缺陷。
- **修复**（`src/core/remote_qwen4_worker.py`）：
  - 新增 `STRATA_PINNED_TAG = "v0.2.41"`、`STRATA_PINNED_ENGINE_VER = "0.1.93"` 与 `STRATA_PINNED_FEED_BASE`；
  - `run_step(cmd, env=None)` 支持透传 `env`；
  - `install.sh` 首选 `{STRATA_PINNED_FEED_BASE}/install.sh`，执行时注入 `STRATA_FEED`；`setup.py` 注入 `STRATA_FEED`、`STRATA_UPDATE_FEED`、`STRATA_PREBUILT_URL`（带尾 `/`）；
  - `_resolve_strata_q4_lite_asset_url()` 优先请求 `{STRATA_PINNED_FEED_BASE}/strata-feed.json`，默认 `base_dl` 与离线兜底均钉死在 `v0.2.41 / 0.1.93`（保留 `/releases?per_page=10` 回退）。
- **验证**：新增 `test_07_strata_v0241_pinned_feed_and_installer`（先红后绿）；全量 **262/262** 通过（0 `ResourceWarning`），`py_compile` 通过；持续追踪 `#12135` / `#11750` / `#11833` / `#12127` / `#12125`。

## v0.2.14 (2026-12-27) — 配置闭环审计修复、WebUI 体验修复与 `llama.cpp b13721`
- **闭环审计**：104 种场景/变体/开关组合 × 34 个 HuggingFace 仓库实测，`MODEL_PRESETS` 28 项中 6 项有问题，确认并修复 `heretic-pro` 的 `mmproj_file` 404、`i1-IQ2_M` 缺失、`heretic-v2-lora` 路径漂移、`Muse Glimmer` Pro 草稿仓错配（新增 `default_mtp_repo_pro`）、`is_compatible_external_mtp()` 缺 `eagle3`/`gpt-oss` 拦截、`_build_custom_strata_run_config()` 缺 `parallel`/`--ple-io mmap`/`--spec`，以及 `ngram-simple` 文案与 Codex 目录上下文漂移。
- **WebUI**：Pro 显卡选择移出专家抽屉、粘性部署栏、`toast()` 去重限 2、`bootstrap()` 补 `gemma4_e4b`/`qwen35_9b`、变体与场景即时落盘、闲置遥测同步、Gateway `<code>` 与动态模型徽章、favicon、三列端点卡。
- **引擎**：Free T4 A-B-B-A 实测 `b13721` 计算缓冲 `-36 MiB (-22.5%)`、代码解码 `+1.30%`、`tool_calls` `4/4`，`DEFAULT_LLAMA_TAG` 与 `MUSE_GLIMMER_LLAMA_TAG` 升至 `b13721`；Strata 保持 `v0.2.41 (0.1.93)`（`v0.2.42` 的 Terminal `0.1.96` 内置 Python 缺 `pip`）。
- **验证**：全量 **261/261** 通过，0 `ResourceWarning`；`py_compile` 与 `node --check` 通过；全部 Colab 账号运行时清零，未触碰 Pro 账号。

## v0.2.13 (2026-12-24) — 对齐 `Strata v0.2.41 (0.1.93)` 与显式 `--ple-io mmap` 修复、升级 `Unbound v2.0`、`MiniCPM5` 默认免预热直答与 `Muse Glimmer 1.5 RCO-10650M` 双仓接入
- **Strata `v0.2.41 (engine 0.1.93)` 实机探针与真实 Bug 修复**（`src/core/remote_qwen4_worker.py`）：
  - Free T4 实测证实 `0.1.93` **忽略环境变量 `STRATA_Q4_PLE_IO=mmap`**，剥离 `--ple-io direct` 后仍回退默认 `direct`（报 `2463 rows/s, ~10 MB/s` 慢速告警，启动 `76.12s`）；
  - 在 `_locate_and_patch_strata_run_config()` 中改为显式注入 `["--ple-io", "mmap"]`（切换 `ram`/`auto` 幂等清理），实测消除告警且启动降至 **`56.05s`（`-26.4%`）**；
  - 同口径 `enable_thinking: False` 实测 `Compact.strata`：对话 **`38.5–48.3`** / 代码 **`51.5–63.5 tok/s`**，显存 **`11891–11969 MiB`**；递增上下文至 **`15675` tok** 零 OOM、`min_avail=5660 MiB`；
  - 离线回退升至 `v0.2.41 / 0.1.93`，`cuda12` 守卫收窄为仅 `V100` (`sm_70`)；`_build_custom_strata_run_config()` 对统一 `strata` 切换 `--native`/`--max-context`（该直启回退路径仍待实机核验，Strata 保持 Beta）。
- **`Unbound v2.0` 与正则/扫描修复**（`model_catalog.py` / `remote_qwen4_worker.py` / `app.js` / `index.html`）：
  - 修复 `_QUANT_EXTRACT_RE` / `_QUANT_DIR_RE` / `parse_gguf_siblings()` 并在 Worker 两处 `os.walk` 中过滤 `comparison/`；升级 `Unbound v2.0`（保留 `id` 兼容，严格区分 `vs Stock` 与 `vs v1.4` 口径），Free 默认维持 `IQ2_M`（`13593 MiB`），新增 `IQ2_M-Paired`（`13899 MiB`）与 `RCO-IQ3_XXS`。
- **`MiniCPM5` 四象限复测与前端修正**：
  - 默认 `default_mtp_draft_max: 0`（对话 `64–68` / 代码 `64–66 tok/s`，首字 `~0.5s`），显式传 `dspark` 文件省略 `n` 时仍默认 `n=2`（代码 `70–79 tok/s`，对话降速 `25–42%`，首字 `64–70s`）；保持 `DEFAULT_LLAMA_TAG = "b13171"`；
  - 修复 `app.js` `L840` 误标`（无草稿）`、纯文本视觉开关禁用、`knownScenarioRepos` 缺 5 个仓库、`DSpark`/`EAGLE-3` 遥测标签、`minicpm5` 兜底识别、`muse_glimmer` 主动显存保护及 `DSpark`/`DFlash-2` `300s` `/health` 超时与预热提示；双仓新增 `Muse Glimmer 1.5 RCO-10650M-IQ3_S_RCO`。
- **验证**：`V0213VerifiedImprovementsTests`（含 `test_06_strata_v0241_explicit_ple_io_mmap` 红→绿），全量 **243/243** 单测通过（**0 `ResourceWarning`**），`py_compile` 与 `node --check` 全部通过；全部 5 个 Colab 账号经双重核验归零。

## v0.2.12 (2026-12-24) — 接入 `MiniCPM5-15B-A2.5B`、`--slot-save-path` 磁盘 KV 快照、Strata `strata` 统一二进制修复与 `Muse Glimmer b13665`
- **MiniCPM5-15B-A2.5B 全闭环实测与接入**（`model_catalog.py` / `runtime_manager.py` / `remote_qwen4_worker.py` / `index.html` / `app.js`）：
  - 新增 `minicpm5` 家族识别、`openbmb-minicpm5-15b-a25b`、`minicpm5-15b-dspark` 与 `qwen_agent_cn` 卡片，修复 `is_compatible_external_mtp()` 对 `minicpm5` 与 `inkling2` 的 DSpark 跨族隔离；
  - 注入强制 `--min-p 0.0 --repeat-penalty 1.05 --top-p 0.95`（`coding`: `temp=0.6`, `chat`: `temp=1.0`），Free 模式强制纯文本、`32K q8_0`、`1024/512`；
  - Free T4 实测（`Q4_K_M 8.490 GiB` + `32K q8_0`，`b13171`）：无 DSpark 对话 `71.12` / 代码 `72.08 tok/s`（`9329 MiB`）；**`DSpark n=2`（已设默认）代码 `80.73 tok/s`（`89.6%` 接受率，`10899 MiB`）**、对话 `54.20 tok/s`；`n=4/7` 均负优化（`n=7` 对话 `27.82 tok/s`）；`--jinja` 原生 `tool_calls` 与 `enable_thinking` 均实测可用。
- **`--slot-save-path` 磁盘 KV 快照**：
  - 新增 `_sanitize_slot_filename()`（正则防穿越）与 `_prune_slot_save_dir()`（2 GiB LRU 上限），默认 `/tmp/llama-kv-slots`（Strata 清空、可传 `""` 关闭）并按 `help_text` 守卫挂载；
  - Free T4 实测 `9368` tok 冷算 TTFT `7206.8 ms` → 保存 `127.4 ms`（`136.97 MB`）→ 恢复 `69.3 ms` + 命中 TTFT `56.9 ms`（净提速 **`57.11×`** / 纯 TTFT **`126.66×`**）。
- **Strata `v0.2.37–v0.2.40` 审计修复 & `b13665`**：
  - 实检 `strata-q4-lite 0.1.89` 与 `strata-engine 0.1.91` cuda13 包均确认 `entrypoint="strata"`（不再有 `strata-q4-lite`），修复 `_find_strata_q4_lite_exe()` 优先查找 `strata` 并保留旧名回退；离线 fallback 升至 `v0.2.37 / 0.1.89`（保留 `A100/H100/H200/V100 -> cuda12` 守卫）；
  - 修复 `remote_qwen4_worker.py` `cfg_spec_type` 白名单遗漏 `"draft-dflash2"`；`MUSE_GLIMMER_LLAMA_TAG` 升至 **`b13665`**（T4 实测确认全部所需 flag 存在）；`Dory 2.0-4B` 因上游 `llama.cpp` PR `#32766`/`#32765` 未合入且仅支持英文暂缓接入。
- **验证**：新增 `MiniCPM5AndSlotSaveTests`，全量 **237/237** 单元测试、`py_compile` 与 `node --check` 全部通过；临时 Free T4 已释放。

## v0.2.11 (2026-12-20) — 修复 Strata 回退选版误拉旧版 `0.1.79` Bug，对齐 `v0.2.34 / 0.1.84` 与 `v0.2.35`
- **根因定位**：在线核验 `Niko1221/Strata` `strata-feed.json` 时发现 `shape_engines.packages` 中旧版 `q4_lite 0.1.79`（v0.2.30）排在 `0.1.84`（v0.2.34）之前，原 `_resolve_strata_q4_lite_asset_url()` 命中首项即返回，导致回退直下路径误拉体积更大的旧版（CUDA13 `743.5 MiB → 536.4 MiB`、安装后 `1.23 GiB → 849 MiB`）。
- **最小修复**（`src/core/remote_qwen4_worker.py`）：
  - 新增 `_ver_key()` 语义版本元组解析，在 `strata-feed.json` 与 GitHub Releases 回退（`per_page=5 → 10`，跳过无 Linux CUDA `q4_lite` 的 `v0.2.35`）中统一择优最高版本；
  - 将离线硬编码 fallback 与注释更新为 `v0.2.34 / strata-q4-lite-0.1.84`。
- **上游核查与边界确认**：
  - 主路径 `install.sh` 已自动跟随 `v0.2.35`（Control `0.1.85`）带入 `#10174` / `#10195` / `#10203` tool call 修复、`min_p=0` 透传、`#10225` / `#10226` 导入修复与 `v0.2.33` DFlash2 修复；
  - 确认本地 `src/` 无废弃 `--vram-reserve` 传参；不将 `NemoChonk-Nano-95B-A7B`（35.53 GiB 起）及非 T4 开关（`STRATA_KQP_CUDA_FAST` 等）塞入 Free T4 主界面。
- **TDD 与实连验证**：
  - 更新 `tests/test_qwen4_studio.py` 复现 `0.1.79` 先于 `0.1.84` / `0.1.100` 的排序问题（先红后绿）；
  - 在线实连 `strata-feed.json` 探针确认 `cuda12` / `cuda13` 均解析至 `v0.2.34 / 0.1.84`；全量 **234/234** 单元测试与 `py_compile` 通过。

## v0.2.10 (2026-12-20) — 接入 Muse Glimmer 1.5 30B 双选项（官方版 + AtomicChat 无审查版）、`draft-dflash2` 与按模型路由 `b13518`
- **模型目录与精确显存账**（`src/core/model_catalog.py`）：
  - 保留 `DEFAULT_LLAMA_TAG = "b13171"` 不动，新增 `MUSE_GLIMMER_LLAMA_TAG = "b13518"`（含 PR #35153 `muse-glimmer` 1.5 视觉/视频支持）；
  - 新增 `muse_glimmer` 家族识别、`is_compatible_external_mtp()` 跨族防误挂守卫、2 项 `EXTERNAL_MTP_PRESETS`（`ggml-org` `dflash Q4_0` 1.466 GiB、`unsloth` `dflash Q4_K_M` 1.755 GiB）、3 项 `MODEL_PRESETS`（`unsloth` / `bartowski` / `AtomicChat`）与 2 项 Codex 目录项；
  - `qwen_agent_cn` 场景新增 `muse_glimmer_15` 与 `muse_glimmer_15_uncensored`：Free 默认 `IQ3_XXS` + `ggml-org dflash Q4_0`（`n=7`, `ctx=16384`, `kv=q8_0`, `512/256`），Free 开视觉自动切换更轻主权重（官方 `UD-IQ2_XXS` / 无审查 `IQ2_M`）+ 跨仓复用 `unsloth mmproj-Q4_K_M`（1.550 GiB），Pro 默认 `UD-Q4_K_XL` / `IQ4_XS` + `unsloth dflash Q4_K_M`（`n=15`, `ctx=32768`）。
- **部署路由与 Worker 参数**（`src/core/runtime_manager.py` / `src/core/remote_qwen4_worker.py`）：
  - 仅在 `model_family == "muse_glimmer"` 且未显式指定自定义 tag 时自动路由至 `b13518`；
  - 打通 `draft-dflash2` 白名单（`mtp_max_cap = 15`, `default_p_min = 0.0`），`_assemble_llama_cmd()` 按 `help_text` 探测缺失时自动回退 `draft-dflash`，注入官方采样 `--temp 1.0 --top-p 0.95 --top-k 64` 及视觉 `--image-max-tokens 4096`，保持 `--swa-full` 关闭。
- **前端双选项与遥测**（`src/static/index.html` / `src/static/app.js`）：
  - 新增 `muse_glimmer_15` 与 `muse_glimmer_15_uncensored` 单选卡片（含能力徽章与 `b13518` 标识）、`#deploy-mtp` 新增 `n=15` 选项，打通摘要、参数联动、`DFlash2` 遥测/Benchmark 显示与配置回填。
- **TDD 验证**：新增 `MuseGlimmer15IntegrationTests`（4 项用例，先红后绿），全量 **234/234** 单元测试、`compileall` 与 `node --check` 全部通过。

## v0.2.9 (2026-12-18) — `/ponytail-audit` 全量审计修复：退出防孤儿进程、Pro 野卡闭环、2×2 竞速领养与交互打磨
- **网页退出孤儿进程根治**（`studio_router.py`）：`POST /api/system/shutdown` 在 `runtime_mgr.shutdown()` 完成 Pro 停卡后顺序调用 `adapter.close()`，彻底回收常驻 `--serve` 桥接池子进程，避免 `os._exit(0)` 遗留无主进程。
- **Pro 崩溃野卡保护闭环**（`runtime_manager.py` / `studio_router.py`）：`RuntimeManager.shutdown()` 合并当前活跃 Pro 会话与 `pending_pro_sessions.json` 登记会话去重停机并清空文件；`POST /api/runtimes/stop-all` 联动调用 `clear_all_pending_pro()`；启动检测到残留记录时写告警日志提示。
- **2×2 错峰竞速 HTTP 412 安全领养**（`runtime_manager.py`）：`_acquire_via_race()` 在整批并发结束且无新卡胜出后，单线程对 `too_many_active`（412）或 `already_exists` 账号执行 `_try_reuse_existing_runtime()` 安全领养并透传 `reused_existing=True`，避免破坏 Free 热复用且零并发竞态。
- **前端交互闭环与托盘体验打磨**（`app.js` / `studio_router.py` / `desktop_shell.py` / `remote_qwen4_worker.py`）：
  - `deployBtn` 入口立即消费并清零 `state._pendingForceTakeover`，杜绝取消/校验失败后强杀标志位泄漏到下一次正常部署；
  - `acquire_strategy` 接入 `local_override_keys`、`GET /api/studio/config`、`POST /api/runtime/deploy` 与前端 `bootstrap()` / `change` 即时落盘；
  - 新增 `intentionalShutdown` 守卫：主动点「退出服务」或「安全退出以重启」后停止轮询并展示温和引导文案，不再 10 秒后误弹红色断连条；
  - 删除 `bootstrap()` 重复的 CLI 版本横幅代码、`/api/health` 缓存静态 `ffmpeg` 探测、健康检查轮询放宽至每 15 轮；
  - 托盘右键「退出服务」先 `icon.stop()` 即时隐藏图标，`_shutdown_all()` 加幂等锁并补齐「已优雅退出」日志；
  - 去除 `remote_qwen4_worker.py` Strata 装配进度文案中的硬编码 `v0.2.32`。
- **TDD 验证**：新增 `V029AuditFixesTests`（5 项专项用例，先红后绿），全量 **230/230** 单元测试、`compileall` 与 `node --check` 全部通过。

## v0.2.8 (2026-12-18) — 统一底座收尾：常驻 Worker 传输异常精准淘汰重建与前端旧版后台提醒横幅
- **常驻 `--serve` Worker 传输层异常淘汰重建**（`bridge_adapter.py`）：
  - 吸收 `_is_transport_pool_error(text, code="")` 覆盖休眠/代理切换引起的 `SSLEOFError`、`ConnectionResetError`、`RemoteDisconnected`、`ProxyError`、`ReadTimeout`、`Broken pipe`、`HTTPSConnectionPool` 等传输错误（保留 `_is_transient_network_ssl` 向后兼容）；
  - `_PersistentBridgeWorkerPool.release()` 增加 `healthy: bool = True` 标志，传输异常立即标 `healthy=False` 淘汰关闭并在幂等读操作上自动以新进程重试，业务错误（如 `HTTP 412`）保持 `healthy=True` 继续复用原 Worker。
- **前端顶部旧版后台提醒横幅 `#restartBanner`**（`index.html` / `app.js`）：
  - 接入后端 `/api/health` 既有 `buildStale` 字段（兼容 `build_stale` / `needs_restart`），在启动加载及定时轮询（每 5 轮约 17.5s）自动检测磁盘代码更新；
  - 顶部渲染 `#restartBanner` 与一键安全退出按钮 `#btn-restart-shutdown`（复用确认弹窗与 `POST /api/system/shutdown`，保留 Free 热复用并自动止费 Pro）。
- **文档与 TDD 验证**：
  - 同步刷新 `README.md` 至 `v0.2.8`（修正二进制 GiB 显存标注、更新 4 场景模型矩阵、范式 A 统一底座与 225 项测试说明）；
  - 新增 `V027TailGapClosureTests`（3 项专项用例），全量 **225 项** 单元测试、`compileall` 与 `node --check` 全部通过。

## v0.2.7 (2026-12-18) — 范式 A 统一底座升级：常驻 `--serve` 桥接池、2×2 错峰竞速、HTTP 412 交互接管与托盘一键止费
- **常驻 `--serve` NDJSON 桥接池与零子进程 CLI 探测**（`bridge_worker_cli.py` / `bridge_adapter.py`）：
  - `bridge_worker_cli.py` 新增 `--serve` 常驻模式（`os.dup(1)` 独占协议输出隔离第三方 `print` 噪声）与 `remove_account` 动作，100% 兼容原有 `--stream-daemon` 与单次调用；
  - `bridge_adapter.py` 新增 `_PersistentBridgeWorkerPool`（最大 4 常驻进程、传输异常自动淘汰重建、`atexit` 对称回收）与 `detect_colab_cli_version()`（零子进程检测 `google-colab-cli >= 0.8.1`）。
- **范式 A 算力抢占与容错增强**（`runtime_manager.py`）：
  - 新增可选 `acquire_strategy="race"` **2×2 错峰 1.5s 竞速抢卡**：首个胜出账号立即唤醒主线程部署，迟到胜出的冗余卡在后台原子调用 `stop_runtime` 归还额度；
  - 新增 **HTTP 412 网页端冲突保护**：遇 412 先安全领养，领养失败不擅自强杀浏览器端实例，进入 `stage="conflict_412"` 等待用户确认接管（`force_takeover=True`）；
  - 新增 `trigger_retry_now()` 毫秒级唤醒缺货排队；新增 Pro `pending_pro_sessions.json` 原子落盘防崩溃野卡及 `pro_session_epochs` 失败轮换。
- **桌面外壳、托盘与轻量前端接线**（`desktop_shell.py` / `main.py` / `studio_router.py` / `index.html` / `app.js`）：
  - 新增 `ensure_valid_stdio()` 防 `pythonw.exe` 无控制台写流崩溃，托盘右键新增「释放云端 GPU」与「打开日志目录」（保留 `SO_EXCLUSIVEADDRUSE` 与退出留 Free 热复用）；
  - 新增 `DELETE /api/accounts/{account}`、`POST /api/runtimes/stop-all`、`POST /api/runtime/retry-now` 及前端 CLI 版本横幅、账号解绑、释放全部、竞速切换、412 接管横幅与「立即重问」按钮。
- **TDD 验证**：新增 `V027UnifiedBaselineTests`（8 项专项用例），全量 222 项单元测试与 `compileall` / `node --check` 全部通过。

## v0.2.6 (2026-12-18) — 建卡错误精准分流、多账号池缺货自动排队与 Pro 忙态防误停
- **建卡失败原因精准分流与账号冷却降权**（`runtime_manager.py`）：
  - 新增 `_classify_create_runtime_error()`，精准区分 `already_exists`、`transient_stock`（`NO_RUNTIMES` / `503` / `RESOURCE_EXHAUSTED` / `429` 等暂时无库存/限流）、`quota_or_auth`（额度耗尽 / 登录失效 / 账号受限）、`too_many_active`（活跃卡达上限 / `412`）与 `other`；
  - 对 `quota_or_auth` 账号自动写入 10 分钟内存冷却（`account_cooldowns`），下次多账号池启动时将其稳定降权至候选队尾（不硬删、成功建卡后自动清除冷却），避免反复先撞已耗尽/失效账号。
- **多账号池条件化缺货自动排队**（`runtime_manager.py`）：
  - 抽取 `_acquire_runtime_from_pool()`：当一轮账号池扫描结束仍未拿到卡时，仅当池内至少仍有 1 个账号属于 `transient_stock` 才进入后台自动排队（默认每 40 秒重扫一轮、最长 20 分钟，支持 `auto_queue_on_stockout` 开关），后续轮次只重扫暂时没货的账号，自动跳过额度耗尽/失效账号；
  - 若全池均为额度耗尽或登录失效则立即快速失败、绝不空等；排队期间通过 `cancel_ev.wait()` 支持点「停止」秒级中断。
- **Pro 闲置自动停机在途任务保护**（`runtime_manager.py`）：
  - 抽取 `_check_pro_idle_stop_once()`，触发 Pro 闲置停机前先核查 `is_relay_busy()`；若当前有在途推理或 Agent 请求，自动顺延活跃时间戳并跳过本次停机，杜绝长任务中途被误停。
- **TDD 验证**：新增 `V026ProvisioningQueueAndGuardTests`（6 个专项用例），全量 214 项单元测试与静态编译检查全部通过。

## v0.2.5 (2026-12-16) — Strata v0.2.32 主引擎统一接入、非对称 K8V4 KV Cache、MoE/MTP 互斥护栏与 Qwen4 Engram 知识表精度一键切换
- **Strata `v0.2.32` 主引擎（`strata-engine-0.1.81`）统一接入与双 P0 修复**（`remote_qwen4_worker.py`）：
  - 第三方 `.strata` 包（如 `Unbound-Compact.strata` / `Compact-v3.strata`，默认 `PLE-Q4`）现通过 `v0.2.32 setup.py --gguf-dir <pack.strata> --mtp-sidecar <mtp.strata>` 优先装配统一主引擎 `strata-engine-0.1.81`，若磁盘/装配失败自动平滑回退至 `strata-q4-lite-0.1.81`，同步补齐 `pkill -x strata` 进程清理与 native IQ pack 必需 `--spec >= 2` 保留保护；
  - `_resolve_strata_q4_lite_asset_url()` 优先解析 `strata-feed.json`（支持基于 `app.version` 补全相对文件名 URL），再回退扫描 `/releases?per_page=5`，硬编码兜底升级至 `v0.2.32/strata-q4-lite-0.1.81`；
  - `_select_strata_cuda_mode(driver_version, gpu_name="")` 新增 GPU 架构识别：检测到 `A100` / `H100` / `H200` / `V100` 时强制选用 `cuda12` 引擎包，规避 `cuda13` 包缺失 `sm_80`/`sm_90` 内核的运行时故障；保持 `DEFAULT_LLAMA_TAG = "b13171"` 且严禁对 Strata 原生包下发 `--spec 0`。
- **非对称 KV Cache 量化 `k8v4`（`K=q8_0 + V=q4_0`）**（`remote_qwen4_worker.py` / `model_catalog.py` / `runtime_manager.py` / `index.html` / `app.js`）：
  - 新增 `_split_kv_cache_types()`，在 `llama.cpp` 下分别输出 `-ctk q8_0 -ctv q4_0` 及草稿 `--cache-type-k-draft q8_0 --cache-type-v-draft q4_0`，并在 Strata 直启配置中透传 `--kv k8v4`；
  - Free T4 混合注意力模型默认 KV 由对称 `q4_0` 升级为 `k8v4`（Free T4 实测 Qwen4 Unbound `IQ2_M · k8v4 · MTP3` 显存 `13887/15360 MiB`，较 `q4_0` 仅增 `112 MiB`，对话 `36.7–38.4 tok/s`、代码飙升至 `47.8–49.6 tok/s`、MTP 接受率 `62.4%`），保留 `q4_0` 为专家手动兜底档。
- **CPU 专家卸载（`-cmoe --moe-cache-mib`）与 MTP 投机解码互斥护栏**（`remote_qwen4_worker.py` / `app.js`）：
  - 当 `moe_cache_mib > 0` 时自动禁用投机解码，避免多草稿并行验证路由至冷专家造成 PCIe/内存总线争抢反降速，并在启动状态与 UI 提示中显性标注。
- **Qwen4 Engram 知识表精度一键切换（`default` / `q8_0` / `bf16`）**（`model_catalog.py` / `remote_qwen4_worker.py` / `runtime_manager.py` / `studio_router.py` / `main.py` / `index.html` / `app.js`）：
  - 共享缓存目录 `{MODEL_DIR}/_shared_qwen4_engram/` 统一从 `unsloth/Qwen4-35B-A3B-GGUF` 拉取 `engram-Q8_0.gguf_file` (20.3G) 或 `engram-BF16.gguf_file` (38.2G) 并建 `.gguf` 软链双保险，已加入 `_prune_old_caches_if_low_disk()` 保护白名单，下载前执行动态磁盘空间预检（`< 所需体积 + 2 GiB` 先清理旧缓存再复检，不足清晰中文报错）；
  - 6 仓安全跳过白名单（`unsloth` / `SC117` / `Unbound` / `AtomicChat` / `Heretic-v2` / `ISTA-DASLab`）在选 `Q8_0`/`BF16` 时自动跳过 `00002-of-00002.gguf` 与仓内 `ngram/*`/`engram/*` 省 10.7 GiB 下载；`bartowski/OpenUncensored` 严格保留 `00002` 并通过 `--ple` 原地覆盖；
  - `native_strata` 选中 `Q8_0`/`BF16` 时跳过原生仓 `PLE-Q4.gguf`，直接复用共享高精度文件并通过直启 `--ple-gguf` 加载（Free T4 保持 `mmap`）；`strata_format == "gguf"` 选中 `Q8_0`/`BF16` 时清晰提示并自动回退至 `llama.cpp` 挂载 `--ple`（规避上游 Issue `#9111`）；
  - Qwen4 高级区新增 `#qwen4-engram-precision` 下拉项，联动 `#scenario-live-summary` 摘要栏，支持 `default_qwen4_engram_precision` 即时持久化与启动还原。
- **TDD 验证**：新增 `V025StrataAndQwen4EngramTests`，全量单元测试与静态语法检查全部通过。

## v0.2.4 (2026-12-13) — 接入 `ngram-mod`、`draft-dflash`、高速多模态 Agent 双模型、速度校准与能力徽章
- **全面校准 Free T4 / Pro 预估与实测 `tok/s` + 17 模型能力徽章**（`model_catalog.py` / `index.html` / `app.js` / `styles.css`）：
  - 基于本机 `benchmarks.json` 实测数据与 Tesla T4（`sm_75` 有效带宽 ~240–265 GB/s）物理核算，更正全部虚高预估（如 `Gemma 4 12B QAT` 修正为 25–35 tok/s、`Gemma 4 26B-A4B` 修正为 35–50 tok/s、`ERNIE-4.5-21B-A3B` 修正为 65–90 tok/s、`Qwen4` 原版/Unbound 对齐实测 35–42 tok/s、Strata Compact 对齐实测 29–39 tok/s）；
  - 为全部 17 个模型选项与底部实时摘要栏补齐直观胶囊能力徽章（`看图/截图`、`Codex 写文件`、`Codex 调工具`、`32K 长文`、`深度思考`、`无审查`、`不写文件` 等）。
- **引擎三大硬核升级**（`remote_qwen4_worker.py` / `runtime_manager.py` / `model_catalog.py`）：
  - **升级零显存 `--spec-type ngram-mod`**：滚动哈希变长自投机全面覆盖 `LFM2.5-24B-A2B`、`Qwen3.5-9B`、`Ling-mini-2.0`、`ERNIE-4.5-21B-A3B`，遥测与 Benchmark 明确标识 `ngram-mod n=64 (零显存)` / `ngramMod64`；
  - **接入 `--spec-type draft-dflash`（块扩散无损投机解码）**：完整支持 `p_min=0.0`、`n_max=7`、`-md` 自动挂载与主权重扫描过滤，内置 Gemma 4 12B/26B 与 Qwen4 官方 DFlash 草稿，并在卡 1 下方新增一键 DFlash A/B 测速开关；
  - **单文件 Qwen4 社区仓自动 `--ple` 回退**：对不含分片词表的单文件 Qwen4 仓（如 Fable-5 蒸馏仓）自动拉取共享 `engram-IQ4_NL` 并挂载 `--ple`。
- **新增 2 款高 tok/s 原生多模态 Agent 模型**（`model_catalog.py` / `index.html` / `app.js`）：
  - 卡 1 新增 **`Gemma 4 E4B QAT`**（`3.93 GiB + 0.92 GiB 看图 + 0.09 GiB 官方 MTP`，32K 上下文，预计 80–120 tok/s）；
  - 卡 2 新增 **`Qwen3.5-9B`**（`UD-Q4_K_XL 5.56 GiB + 0.86 GiB 看图`，4-bit 高精度 + 32K + `ngram-mod`，预计 50–85 tok/s）；
  - 同步写入 Codex Model Catalog（`gemma4-e4b-qat`、`qwen3.5-9b`）。
- **TDD 验证**：新增 `V024FastMultimodalAndSpeculativeTests`（4/4 PASS），全量回归 **197/197 PASS**，`compileall` 与 `node --check` 退出码 `0`。

## v0.2.3 (2026-12-13) — 终端代理工具调用流式清洗、三态配置持久化与 `ngram-simple` 遥测加固
- **Codex `/v1/responses` 网关 `exec_command` 脏参数清洗与流式缓冲**（`src/core/coding_gateway_adapter.py`）：
  - `_sanitize_tool_call_args()` 新增剥离 `exec_command` 上非字符串类型的 `shell` 字段（例如 LFM2.5 等小激活模型高频误传的 `{"shell": true}`，避免触发 Codex 严格 Schema 校验报错 `invalid type: boolean true, expected a string`）；
  - `stream_chat_to_responses_sse()` 针对 `exec_command` 启用 `args_parts` 缓冲（`rec["buffer_args"]`），在流式收束时经清洗后统一发出 `response.function_call_arguments.delta` 与 `done`，彻底杜绝脏参数在增量事件中提前泄漏。
- **三态配置一致性与默认档位对齐**（`src/main.py` / `src/routers/studio_router.py` / `src/core/runtime_manager.py` / `src/static/app.js`）：
  - 对齐后端默认兜底值：`default_gemma_variant = "gemma4_26b"`、`default_qwen35_variant = "qwen36_official"`、`default_long_doc_variant = "ling_mini_20"`；
  - 补齐 `gemma_variant` / `default_gemma_variant` 完整校验、点击与部署时持久化落盘以及启动还原，确保卡 1（Gemma 4 26B / 12B）重启后配置不漂移。
- **Benchmark 与就绪态 `spec_type` 完整透传**（`src/core/runtime_manager.py` / `src/core/benchmark_runner.py`）：
  - `ready` 运行态与持久化测速快照同步写入 `spec_type`（并在 `mtp_mode` 中保底回退 `ngram-simple`），避免前端重连或刷新历史测速表时丢失 `ngram64` 标记。
- **TDD 验证**：新增 `AuditFixesV023Tests`（3/3 PASS），全量回归 **193/193 PASS**，`compileall` 与 `node --check` 零告警。

## v0.2.2 (2026-12-12) — 4 卡按用途重归类、Free T4 实测数据校准与 `ngram-simple` 激活修复
- **修复零显存 `ngram-simple` 未激活 Bug 与遥测展示**（`remote_qwen4_worker.py` / `runtime_manager.py` / `app.js`）：
  - 在 `remote_qwen4_worker.py` 抽取 `_should_enable_speculative()` 并将 `spec_type == "ngram-simple"` 纳入启用条件，修复此前 `Ling-mini-2.0` / `ERNIE-4.5-21B-A3B` 启动时跳过 `--spec-type ngram-simple` 导致按标准解码运行的问题；
  - 同步更新 `runtime_manager.py` 初始状态与 `app.js` 遥测面板/Benchmark 摘要，启用后明确展示 `ngram-simple n=64 (零显存)` 与 `ngram64`。
- **4 卡按实际用途彻底重归类 + 全部实测速度校准**（`model_catalog.py` / `index.html` / `app.js`）：
  - **卡 1「全能默认与看图（Gemma 4）」**：合并 Gemma 4 26B-A4B（默认推荐）与 Gemma 4 12B QAT（32K 超长文档/读图最稳）；
  - **卡 2「终端编码与 Agent 工具（Codex / OpenCode）」**：聚合全部支持自主调工具写文件的模型——LFM2.5-24B-A2B（**Free T4 实测 66–70 tok/s · Prefill 830–955 t/s**）、Qwen3.6 原版/无审查、Inkling-2-Mini（**实测 32–35 tok/s · DSpark 接受率 62%**）、Qwen3.5 原版/Heretic（**实测 60–67 tok/s**）/HauhauCS、GPT-OSS-20B（含 EAGLE-3 A/B 开关）；
  - **卡 3「极速破百 · 纯对话与写作（100+ tok/s）」**：独立聚合 Ling-mini-2.0（**实测 125–135 tok/s**）与 ERNIE-4.5-21B-A3B（预计 100–120 tok/s），明确标注“纯对话/写作 · 非 Agent 写文件”并纠正此前对 ERNIE-4.5 工具调用的误标；
  - **卡 4「无审查与自由创作（Qwen4 35B）」**：去掉过时的“极速”字样，专注低拒答（0.5%）与短剧创作（Unbound v1.2 实测 35–45 tok/s）；
  - 保持老配置与后端 `resolve_scenario_deploy_config` 100% 向后兼容，并在页面启动时自动平滑迁移历史保存的卡片与子项选择。
- **TDD 验证**：新增 2 项回归单测（`test_04_ngram_simple_want_mtp_and_telemetry_activation`、`test_05_four_card_reorg_and_empirical_speed_labels`），全量回归 **190/190 PASS**，`compileall` 与 `node --check` 零告警。

## v0.2.1 (2026-12-12) — 新增 Free T4 100+ tok/s 破百双配置（`ERNIE-4.5-21B-A3B` 与 `Ling-mini-2.0` + 零显存 `ngram-simple` 自投机）
- **新增两款 Free T4 破百低激活 MoE 配置**（`model_catalog.py` / `index.html` / `app.js`）：
  - **🚀 `ERNIE-4.5-21B-A3B`**（`unsloth/ERNIE-4.5-21B-A3B-PT-GGUF`）：Free T4 默认 `IQ4_XS`（实测 `11.01 GiB`）+ `16K q8_0` KV（Pro 升 `UD-Q4_K_XL` `12.51 GiB` + `32K`），原生中文与工具调用稳健，预计 **100–120 tok/s**；
  - **⚡ `Ling-mini-2.0`**（`inclusionAI/Ling-mini-2.0-GGUF`）：仅 1.4B 激活，Free T4 默认 `Q6_K`（实测 `12.45 GiB`，专家模式可选 `Q4_K_M` `9.23 GiB`）+ `16K q8_0` KV（Pro `32K`），预计 **120–160+ tok/s**；
  - 集成于场景卡 2「超长文档与极速破百（32K / 100+ tok/s）」，自动禁用看图开关、支持 `default_long_doc_variant` 持久化，并同步写入 `MODEL_PRESETS` 与 `build_codex_model_catalog()`。
- **支持零显存 N-gram 自投机解码（`--spec-type ngram-simple`）**（`remote_qwen4_worker.py` / `runtime_manager.py` / `index.html` / `app.js`）：
  - `spec_type` 白名单扩展 `"ngram-simple"`，将 `mtp_draft_max` 上限在 `ngram-simple` 下放宽至 `64`（专家面板 `#deploy-mtp` 同步新增 `n=64` 选项）；
  - `_assemble_llama_cmd()` 对 `ngram-simple` 仅下发 `--spec-type ngram-simple --spec-draft-n-max 64`，不传 `--spec-draft-p-min`、`--cache-type-k-draft`、`-md` / `-ngld` 或 `--swa-full`。
- **TDD 验证**：新增 `UltraFast100TpsV021Tests`（3/3 PASS），全量回归 **188/188 PASS**，`compileall` 与 `node --check` 退出码 0。

## v0.2.0 (2026-12-12) — 接入 `Inkling-2-Mini`（3-bit + DSpark 极速投机）与 `LFM2.5-24B-A2B`（32K 极速调工具代理）
- **新增 `unsloth/Inkling-2-Mini-GGUF`（26.4B-A3.4B Looped MoE + 官方 DSpark 草稿）**（`model_catalog.py` / `remote_qwen4_worker.py` / `runtime_manager.py`）：
  - `detect_model_family()` 新增 `"inkling2"`，`is_compatible_external_mtp()` 新增 `dspark`/`inkling` 跨家族防误挂，`EXTERNAL_MTP_PRESETS` 新增 `dspark-Inkling-2-Mini-Q8_0.gguf`，`MODEL_PRESETS` 新增 `unsloth-inkling-2-mini`（`default_spec_type="draft-dspark"`）；
  - **P0 修复**：`remote_qwen4_worker.py` 在 `_assemble_llama_cmd()` 中白名单加入 `"draft-dspark"`，且当 `eff_spec_type == "draft-dspark"` 时设置 `default_p_min = 0.0`（规避 `dspark-Inkling-2-Mini-Q8_0.gguf` 无 confidence head 导致 `p_min > 0` 启动必崩）；采样分支新增 `inkling2`（`--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0`），Free T4（`<= 16500 MiB`）显存保底同步钳位 `-b 512 -ub 256` 且严禁下发 `--swa-full`，预热请求发送 `{"reasoning_effort": "none"}`；
  - `runtime_manager.py` 支持 `"draft-dspark"` 白名单与自动推断（`mtp_model_file` 含 `dspark` 或预设 `default_spec_type == "draft-dspark"`），将 `draft-dspark` 的 `mtp_draft_max` 上限放宽至 `7`，量化防呆扩展拦截 `dspark`/`dspark/`/`dspark-`/`eagle3-`，Free `inkling2` 默认 `-b 512 -ub 256`；
  - 场景卡 3（`qwen_agent_cn`）新增 `inkling2_mini` 选项（Free 纯文本 `UD-Q3_K_XL` 12.70 GiB + `dspark` + `16K q4_0` + `-b 512 -ub 256`；Free 开看图自动降档 `UD-IQ3_XXS` 10.86 GiB + `mmproj-F16.gguf` + `dspark` + `32K q8_0`；Pro `UD-Q4_K_XL` + `dspark` + `32K q8_0`），完整保留原有 Qwen3.6 / Qwen3.5 选项兼容。
- **新增 `unsloth/LFM2.5-24B-A2B-GGUF`（2.45B 极小激活 MoE · 32K 极速调工具）**（`model_catalog.py` / `remote_qwen4_worker.py`）：
  - `detect_model_family()` 新增 `"lfm2"`，`MODEL_PRESETS` 新增 `unsloth-lfm25-24b-a2b`，`remote_qwen4_worker.py` 新增 `lfm2` 采样（`--temp 0.1 --top-k 50 --repeat-penalty 1.05`）且禁传 `--swa-full`；
  - 场景卡 2（`long_code_doc`）新增 `lfm25_24b`（Free `UD-Q3_K_XL` 10.20 GiB + `32K q8_0`，Pro `UD-Q4_K_XL` + `32K q8_0`，纯文本禁用看图、无草稿）。
- **思考控制模板兼容、仓库文件识别与三态配置持久化**（`coding_gateway_adapter.py` / `studio_router.py` / `main.py` / `model_catalog.py`）：
  - `resolve_thinking_params()` 新增 `model_name` 参数并在 `studio_router.py` 传入 `oai_req["model"]`；与 `map_reasoning_effort_to_llama()` 同步支持 `is_inkling`（关闭思考发 `{"reasoning_effort": "none"}`，不发 `enable_thinking` 或 `"off"`）与 `is_lfm2`（仅控 `reasoning_budget_tokens`，不发无效模板键）；
  - `parse_gguf_siblings()` 将 `dspark/`、`dspark-*`、`eagle3-*` 归类至 `mtp_files`；`build_codex_model_catalog()` 补齐 `inkling-2-mini`（`["text","image"]`）与 `lfm2.5-24b-a2b`（`["text"]`, 32K）；
  - `main.py`、`studio_router.py` 与 `app.js` 补齐 `default_long_doc_variant` 配置持久化与启动还原（三态一致）。
- **极简主界面更新**（`index.html` / `app.js`）：
  - 保持一级界面 4 张场景卡与大白话展示；场景卡 3 新增 `Inkling-2-Mini`（与 `Qwen3.6 官方原版` 并列推荐）；场景卡 2 新增 `LFM2.5-24B-A2B`（自动禁用看图并持久化选择）；修正 `app.js` `spec_type` 构造逻辑支持下发 `"draft-dspark"`。
- **复核加固与全量回归验证**：修复 `app.js` 切换 `long-doc-variant` 误调未定义 `api()` 且漏传 `Content-Type` 的前端致命缺陷、补齐 `remote_qwen4_worker.py` 主模型扫描对 `dspark/`/`dspark-`/`eagle3-` 的过滤与 OOM `ubatch` 钳位、补齐 `anthropic_req_to_chat_req()` 对 `inkling2`/`lfm2` 的思考模板隔离，以及 `runtime_manager.py` 强制 `dspark` 文件自动纠偏为 `draft-dspark`；`Inkling2AndLfm25V020Tests` 扩充至 7 项单测，全量回归 **185/185 PASS**，`compileall` 与 `node --check` 零告警。

## v0.1.9 (2026-12-12) — 接入 `Qwen3.6-35B-A3B`（Agent 主力）与 `GPT-OSS-20B`（32K 4-bit 逻辑推理 + EAGLE-3 A/B 开关）
- **新增 `Qwen3.6-35B-A3B` 官方原生 MTP 与 `huihui-ai` 无审查 MTP 版**（`model_catalog.py` / `remote_qwen4_worker.py` / `runtime_manager.py`）：
  - `detect_model_family()` 与 `repo_has_builtin_mtp()` 新增 `"qwen3.6"` 支持；接入 `unsloth/Qwen3.6-35B-A3B-MTP-GGUF`（Free 纯文本 `UD-IQ3_XXS` 13.10 GiB、开看图自动降 `UD-Q2_K_XL` 11.71 GiB + 0.84 GiB 视觉，Pro `UD-IQ4_XS` 32K）与 `huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF`（Free `Q2_K` 12.34 GiB，Pro `Q3_K`）；
  - 严格落实 T4 物理 `15.00 GiB`（净预算 `14.25 GiB`）显存红线：Free T4 上 Qwen3.6 自动锁定 **`--spec-type draft-mtp` + `n_max=2`** 并压紧 **`-b 512 -ub 256`** 防长 Prefill 峰值 OOM；`remote_qwen4_worker.py` 扩展 `_assemble_llama_cmd(batch_size=..., spec_type=...)` 并在 Free T4 `<= 16500 MiB` 节点上做保底钳位。
- **新增 `GPT-OSS-20B`（`ggml-org` 原生 `MXFP4` 32K 稳态 + EAGLE-3 A/B 开关）**（`model_catalog.py` / `coding_gateway_adapter.py` / `remote_qwen4_worker.py`）：
  - 接入 `ggml-org/gpt-oss-20b-GGUF`（`MXFP4` 11.28 GiB，纯文本 32K `q8_0` KV），`model_family="gpt_oss"` 强制保持 `--swa-full` 关闭（32K KV 仅占 `~418 MiB`）；
  - 默认以纯 `MXFP4` 稳态运行（`mtp_draft_max=0`），提供显式 A/B 开关「⚡ 启用 EAGLE-3 草稿加速」（勾选后自动挂载 `eagle3-gpt-oss-20b-Q8_0.gguf` 并下发 `--spec-type draft-eagle3 -md ... -ngld 99`）供 T4 实机测速验证；
  - `coding_gateway_adapter.py` 中 `map_reasoning_effort_to_llama(..., model_name=...)` 针对 `gpt-oss` 将非法 `off/none` 安全钳位为 `"low"`，避免破坏 Harmony 模板。
- **极简主界面与 Codex Catalog 同步**（`index.html` / `app.js` / `model_catalog.py`）：
  - 继续保持 4 张一级卡片：场景卡 3 升级为「中文与 Agent 专精（Qwen3.6 / 3.5）」并默认推荐 Qwen3.6 官方原版；场景卡 2 升级为「超长文档与逻辑推理（32K）」支持 Gemma 4 12B / GPT-OSS-20B 二选一（选 GPT-OSS 时自动禁用看图防呆并展示 EAGLE-3 A/B 开关）；
  - `build_codex_model_catalog()` 补齐 `qwen3.6-35b-a3b`、`qwen3.6-35b-a3b-abliterated`、`gpt-oss-20b`（32K）。
- **全量回归验证**：新增 `Qwen36AndGptOssV019Tests`（6 项单测，红灯先行→全绿），全量回归 **178/178 PASS**，`compileall` 与 `node --check` 零告警。

## v0.1.8 (2026-12-11) — 终端代理能力全面优化（Codex `/v1/responses` + OpenCode `/v1/chat/completions` 双通道）
- **工具调用双向自愈引擎**（`src/core/coding_gateway_adapter.py`）：
  - `extract_fallback_tool_calls(..., allow_unclosed=True)` 新增未闭合/截断 `<tool_call>`（Qwen4 XML 与 JSON 双格式）容错提取，在流式 EOF (`_flush_tag_buffer`) 与非流式 (`patch_openai_chat_response`) 下彻底杜绝 `<tool_call>` 原始 XML 泄漏进正文；
  - 新增 `_repair_apply_patch_text()`，自动修复单行压缩的 `*** Begin Patch *** Update File: ... @@ -... +... *** End Patch` 补丁并补齐缺失的 `*** End Patch` 尾标（纯非补丁文本不误改）；
  - 新增 `_sanitize_tool_call_args()`，当 `exec_command` 幻觉附带 `justification` 但未设置 `sandbox_permissions: "require_escalated"` 时自动剥离，避免无意义沙箱校验报错。
- **上下文护栏与防死循环（KV 前缀友好）**（`src/core/coding_gateway_adapter.py` / `src/routers/gateway_router.py`）：
  - 新增 `compact_old_tool_outputs()`：仅对超过 4800 字符的历史 `tool` 输出（保留最近 2 条完整）执行确定性头尾折叠（头 2000 + 尾 1200 字符），兼顾省上下文与 KV 前缀哈希稳定；
  - 新增 `inject_tool_loop_guard()`：自动识别连续重复（`A, A, A`）与 2-步交替重复（`A, B, A, B`）工具调用循环，仅在末尾最新 `tool` 结果后追加温和 `[Agent Loop Guard]` 提醒破除死循环，不改动前置消息。
- **窗口感知动态思考预算 + 双通道编码采样 + Usage 真实遥测**（`src/core/coding_gateway_adapter.py` / `src/routers/gateway_router.py`）：
  - 扩展 `map_reasoning_effort_to_llama(..., ctx_size=...)`：16K 窗口下 `high/xhigh` 封顶 `2560` tokens、32K 封顶 `4096` tokens、≥48K 放开 `-1`，防止长思考截断工具参数；
  - 新增 `apply_agent_coding_defaults()` 并在 `/v1/responses`（Codex）与 `/v1/chat/completions`（OpenCode）双通道统一接入：带 `tools` 请求自动应用编码代理默认采样（`temperature=0.3`, `top_p=0.9`, `repeat_penalty=1.05`）与 `cache_prompt=True`（兼容 OpenCode `reasoning_effort` 透传）；
  - 升级 `_format_responses_usage()` 并在流式 SSE 中同步捕获 `timings`，完整透传 `input_tokens_details.cached_tokens`（含 `timings.cache_n` 回退）与 `output_tokens_details.reasoning_tokens`。
- **Codex Catalog & OpenCode 配置模板同步升级**（`src/core/model_catalog.py` / `src/static/app.js`）：
  - `_CODEX_COMPACT_INSTRUCTIONS` 新增多行 `apply_patch` 黄金格式约束与防循环/Windows PowerShell 纪律；`build_codex_model_catalog()` 补齐 `qwen4-35b-a3b-ista`；
  - OpenCode `opencode.json` 导出模板按 `curCtx` 自适应 `limit.output`（16K→`4096`，32K+→`8192`）并补充 `timeout: 300000`。
- **全量回归验证 & `/ponytail-audit` 7 项边界加固**：
  - 外部 API 模式（`allow_llama_extras=False`）原样保留 `reasoning` / `reasoning_effort`、不注入 `llama.cpp` 专属参数；
  - `_repair_apply_patch_text` 拆分单行 `-旧行 +新行` 时精准识别 diff 边界，不再误劈含算术 `+` 的代码行；
  - `compact_old_tool_outputs` 升级为上下文压力阈值（`ctx_size * 2.2`）按需批量折叠，杜绝每轮滑动改写破坏 KV Cache 前缀命中；
  - `_format_responses_usage` 对 `cached_tokens` 钳位至 `<= input_tokens`；
  - `gateway_router.py` 抽取 `_resolve_agent_runtime_hints()` 并将 Anthropic `/v1/messages`（Claude Code 通道）统一接入代理增强管线；
  - `remote_qwen4_worker.py` 修正 Strata `ple_mode == "ram"` 不再强设 `STRATA_Q4_PLE_IO=mmap`，并为 Strata 1-token 热身补充 `warmup_warning` 透传；
  - 新增 `TerminalAgentOptimizationV018Tests`（8 项）+ `PonytailAuditFixesV018Tests`（6 项），全量回归 **172/172 全通过**，`compileall` 与 `node --check` 零告警。

## v0.1.7 (2026-12-11) — 极简部署 UI + Unbound v1.2 / Strata v3 + Pro ISTA GSQ-RCO + Strata 热身与 b13171 优化
- **Pro 专享 `ISTA-DASLab GSQ-RCO-IQ3_XXS` 高精度原版 & `llama.cpp --ple` / `ngram/` 兼容**：
  - `model_catalog.py` 新增 `DEFAULT_ISTA_GGUF_REPO` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) 与 `ista-qwen4-gsq-rco` 预设；升级 `parse_gguf_siblings()` 自动识别 `ngram/*.gguf` 共享词表（不再误报为独立量化），并自动把推荐词表附加入量化下载 patterns；`resolve_scenario_deploy_config()` 新增 `qwen4_variant="ista_gsq"`（Pro L4/A100 专享 `GSQ-RCO-IQ3_XXS` 省 ~3 GiB 显存 + 100.2% 基准恢复，Free 模式自动安全回退防 12.7 GB RAM 换页抖动）；
  - `remote_qwen4_worker.py` 新增 `_find_external_ple_file()`，升级 `_resolve_gguf_shards()` 兼容 `ngram/` 共享词表，并在 `_assemble_llama_cmd()` 自动透传 `--ple <path>`（缺失 `--ple` 标志时自动软链 `-00002-of-00002.gguf` 兜底）；
  - `index.html` / `app.js` 在 Pro 模式下展示「🎓 ISTA 高精度原版（Pro 专享）」单选卡（Free 模式自动隐藏并切回无审查推荐）。
- **Strata 1-token 启动热身与 `cache_reuse_active` 遥测口径修正**：
  - `remote_qwen4_worker.py` 在 Strata `/v1/models` 就绪后、标记 `ready` 前执行 1-token 内存热身，提前触发 `PLE-Q4.gguf` `mmap` 缺页与 CUDA workspace 分配，消除首测/首轮冷启动掉速；
  - Strata 模式下 `remote_qwen4_worker.py` 与 `runtime_manager.py` 统一将 `cache_reuse_active` 上报为 `0`，与引擎实际行为 100% 一致。
- **Free T4 Strata 默认关闭 MTP（Pro 保持 `"mtp"`）与装配透传修复**：
  - `src/static/app.js` 与 `src/core/runtime_manager.py` 将 Free T4 上 Strata 默认 `strata_drafting` 收敛为 `"off"`（Pro L4/A100 保持 `"mtp"`），避免 T4 上 MTP 开销拖慢对话速度；
  - `src/core/remote_qwen4_worker.py` 在 `strata_drafting == "off"` 场景传 `mtp_draft_max=0` 且严格保留 `cfg["qwen4_mtp"]`，保证复用节点 `mtp <-> off` 幂等切换不丢失路径；修复 `_detect_strata_active_drafter` 在 `req == "off"` 时的短路判定。
- **升级默认 `llama.cpp b13171` 并统一 `--spec-draft-p-min 0.20`（补齐边界防呆）**：
  - 实测 `b13171` 下 `0.50` 会提前截断多步草稿致吞吐下滑 ~12%，已回调至实测更快的 `0.20`（同时补齐空串/非法值/`NaN` 回退与 `0.004` 四舍五入跳过下发的边界防呆）；
  - 在 `src/core/model_catalog.py` 新增 `DEFAULT_LLAMA_TAG = "b13171"` 供 `src/main.py`、`src/core/runtime_manager.py`、`config/config.json` 与前后端统一复用。
- **主部署界面全面去技术化重构**（`model_catalog.py` / `index.html` / `app.js`）：
  - 4 张一级场景卡片、Qwen3.5 三选一、Qwen4 五选一（Pro）/ 四选一（Free）、极速加速开关与底部生效摘要栏统一去除量化名、KV 类型、MTP 步长、`mmap` 等技术术语，改为直接直观展示 **「配置名称 + 预计质量（星级与核心特点）+ 预计速度（贴合 T4/Pro 实测的 tok/s 区间）」**；
  - 所有底层参数仍完整保留在折叠的「⚙️ 高级专家参数」与右侧遥测卡片中，兼顾极简体验与进阶排查。
- **一键接入 `Unbound v1.2`（`nokeepai` 原生 Strata + GGUF 双模）与 Strata `v2 / v3 QAT` 档位**：
  - `model_catalog.py` 新增 `nokeepai/Qwen4-35B-A3B-Unbound-GGUF`（Free T4 `IQ2_M` + `mmproj-Q8_0.gguf`，Pro `IQ4_XS` + `mmproj-BF16.gguf`）与 Codex Catalog 条目；
  - `runtime_manager.py` 将 `native_strata` 零转换直跑白名单扩展至 `unbound` + `official`，`remote_qwen4_worker.py` 新增 `_resolve_strata_native_spec()`、直接拉取 `strata-q4-lite` 引擎、自动转换 HF tokenizer 及规范 `model_name`；
  - 新增 `strata_pack_tier`（`auto` / `v2` / `v3`）校验与配置持久化（`default_strata_pack_tier`），同节点切换免重下 `10.73 GB` `PLE-Q4.gguf` 与 `Vision.strata`。
- **全量回归验证**：新增 `Qwen4UnboundAndStrataV3V017Tests`、`Qwen4AuditFixesV018Tests`、`Qwen4IstaProAndStrataWarmupV017Tests`，全量回归 **158/158 全通过**（`py_compile` & `node --check` 零告警）。
- **Free T4 实机微基准记录（2026-12-11）**：
  - `qwen4-35b-a3b-unbound`（`Strata Compact 原生 .strata · q4_0 · CUDA13`）：无 MTP 对话 **`34.5–38.7 tok/s`** / 代码 `33.8–38.5` / Prefill `288.8–302.7`；开 MTP spec=2（接受率 **`57.7%`**）对话 **`28.7–29.7`** / 代码 `37.1–38.0` / Prefill `301.9`，显存 `13947/15360 MiB`。**结论：T4 上 Strata 关草稿更稳更快且省 ~822 MiB 显存；Free T4 全场最快仍是 Qwen3.5 Heretic-v2 / 官方原版（llama.cpp + MTP3，60–67 tok/s）。**
  - `qwen3.5-35b-a3b-heretic`（`i1-Q2_K · q4_0 · MTP3 · 纯文本 · llama.cpp b13098`）：热态对话 **`60.3–60.4 tok/s`**、代码 **`65.8–67.3 tok/s`**、Prefill `134.8–141.2 tok/s`、TTFT `3080–3209 ms`、MTP 接受率 **`64.8%`**、前缀命中 `325 tok`。

## v0.1.6 (2026-12-11) — Qwen3.5-35B-A3B 原版内置 MTP + 无审查三版本高速方案（基于深度源码核查）
- **源码级纠偏与架构决策**：
  - 实查 `llama.cpp@b13098` `server-context.cpp`（L1251–1450）及 PR #22673 / Issue #22867（已修复），确认 `--mmproj` 与 `--spec-type draft-mtp` 原生共存（开看图仅关闭 `ctx_shift` 与 `n_cache_reuse`），**未设置虚假硬互斥**；
  - 实查 `Niko1221/Strata` `engine/src/qwen35/q36_engine.cu`，确认 Strata 无 2-bit/IQ3 kernel 且需 32 GB 系统 RAM，Free T4 上彻底锁定 `llama.cpp b13098`；
  - 实查 HF API 确认 `mradermacher/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GGUF` 静态仓自带 `mmproj-Q8_0.gguf`（0.57 GiB），Heretic-v2 开看图直接跨仓挂载同源视觉，严禁偷换模型。
- **三版本高速方案与显存安全垫**（`src/core/model_catalog.py`）：
  - **官方原版 MTP（默认）**：`unsloth/Qwen3.5-35B-A3B-MTP-GGUF`（35.51B 内置 MTP），Free T4 纯文本默认 `UD-Q2_K_XL`（11.71 GiB）、开看图自动切 `UD-IQ2_M`（11.07 GiB）+ `mmproj-F16.gguf`（0.84 GiB），Pro L4 用 `UD-IQ4_XS`（16.93 GiB）；`UD-IQ3_XXS`（13.10 GiB）保留为高级可选档供实机 A/B；
  - **Heretic-v2 无审查（原生 MTP 推荐）**：Free T4 用 `mradermacher/...-heretic-v2-Native-MTP-Preserved-i1-GGUF` `i1-Q2_K`（12.34 GiB，保留全部 785 个原生 MTP 张量）+ 跨仓静态 `mmproj-Q8_0.gguf`（0.57 GiB）；Pro L4 用 `llmfan46/...-GGUF` `Q3_K_M`（16.08 GiB）+ `mmproj-BF16.gguf`；
  - **HauhauCS 零拒答（外挂 MTP-ONLY 实验版）**：`HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive`（`IQ2_M` / `IQ4_XS`）+ 跨仓外挂 `a4lg/Qwen3.5-35B-A3B-MTP-ONLY-GGUF`（`Q4_K_M`, 1.51 GiB）；
  - 新增 `repo_has_builtin_mtp()`、`EXTERNAL_MTP_PRESETS` 外挂项、`parse_gguf_siblings()` 对 `mtp-only` 文件名识别，以及 `CODEX_MODEL_CATALOG` 新条目。
- **解耦 `builtin_mtp` 与修复跨仓外挂 MTP 隐坑**（`runtime_manager.py` / `remote_qwen4_worker.py` / `main.py` / `studio_router.py`）：
  - 全链路以 `builtin_mtp` 解耦原先写死的 `is_qwen4` MTP 判定，同时严守 `--swa-full` / `--lazy-mode on` / `-ot per_layer_token_embd=CPU` 与 Strata 门禁仅限 `is_qwen4`；
  - 修复 `runtime_manager.py` 跨仓外挂 MTP 校验优先读 `preset.get("default_mtp_repo")`，防止 `HauhauCS` 误去自身仓下载 `a4lg` 草案头；
  - 持久化 `default_qwen35_variant` 与前端三态一致。
- **WebUI 三版本选择器**（`src/static/index.html` / `src/static/app.js`）：新增 `#wrap-qwen35-variant` 单选卡片组（仅在 `qwen_agent_cn` 场景可见），同步生效摘要与跨仓外挂 MTP 下拉项。
- 新增 `Qwen35MtpAndUncensoredV016Tests`（4 项红灯先验 TDD），全量回归 **144/144 全通过**（`compileall` & `node --check` 零告警）。

## v0.1.5 (2026-12-10) — Strata T4 实机收口（锁定最优 MTP spec=2 + 进度活性超时 + 清理无效开关）
- **同卡严格 A/B 实测收口（Tesla T4 15G · 100% 专家全显存）**：
  - 实机验证 `MTP spec=2`（冷 28.6~30.1 / 热 34.8~42.1 tok/s · 接受率 71.1~72.6%）全面击败 `MTP spec=3`（24.2~26.8 t/s）、`MTP spec=4`（21.9~25.2 t/s）与 `DFlash2`（21.3~26.7 t/s · 接受率仅 42.1%）；并实测核验 `strata-q4-lite` 二进制符号表不含 `STRATA_BF16_TC`；
  - 彻底移除无效 `STRATA_BF16_TC` 开关/传参及 Free T4 界面上的低效 DFlash2/spec 调节项，Free T4 走 Strata 全自动静默锁定最优 **`MTP spec=2` + `STRATA_Q4_PLE_IO=mmap`**（后端保留 `dflash2` 显式调用能力供 Pro 高带宽卡按需使用）。
- **修复 20 分钟硬超时误杀与换卡计时累计**（`runtime_manager.py`）：
  - 将原写死的 1200s 绝对墙钟超时改为 **进度活性感知超时**（只要远端阶段/字节数/百分比持续推进即自动续期，单阶段停滞 7 分钟才判死止损，总硬上限 40 分钟），杜绝弱网下载 95% 时功亏一篑；
  - Free 池换卡重试时重置 `deploy_started_at`，UI 耗时仅统计当前卡真实进度。
- **测速对比表 Strata 标识增强**（`benchmark_runner.py` / `app.js`）：快照持久化 `engine / strata_build / strata_drafting`，历史对比表直观展示 `Strata Compact · q4_0 · MTP2` 横向对照。
- 更新 `StrataPleModeOptionsV015Tests` / `StrataDFlash2AndTcV015Tests` 并新增进度活性超时单测，全量回归 **140/140 全通过**（`compileall` & `node --check` 零告警）。

## v0.1.4 (2026-12-10) — Strata (Beta) 双路径完整接入（GGUF 自动装配 + 原生 `.strata` 零转换）与同卡无损回退
- **Strata (Beta) 路径 A + 路径 B 双轨完整管线**（`src/core/remote_qwen4_worker.py`）：
  - 根治 `strata: run config needs an args array of strings (code=2)` 与 `NameError: download_hf_with_progress`：移除臆造 `strata_profile.json`，改为定位 `install.sh` 解压的 `~/.local/share/strata/terminal/current` 自带 Python 与 `setup.py`（设置 `STRATA_CONTROL_INSTALL=1` + `STRATA_INSTALL_DIR` 隔离环境，自动拉取签名版 `component:strata-q4-lite` CUDA 引擎并生成含 `exe / tokenizer / args` 的标准 `strata-qwen4-35b-a3b-*.json`，自动补写 `aliases` 与 `api_key` 后由 `strata serve --profile` 前台托管）；
  - **路径 A（自定义/去审查 GGUF：SC117 / OpenUncensored / AtomicChat 等）**：通过 `_resolve_gguf_shards()` 统一兼容双分片与单文件 GGUF，`hf_transfer` 高速拉取后执行磁盘余量前置检查（`>= shard1 + 4GB`），再调用 `setup.py --model GSQ-RCO-IQ2_S --gguf-file shard1=... --gguf-file shard2=...` 完成 `qwen4_split_gguf` + `iq_pack` + 内置 `blk.40` MTP 装配（流式播报进度）；
  - **路径 B（官方原版 Qwen4 原生 `.strata`）**：按 VRAM 自动选 `Compact` (T4 10.7G) / `Balanced` (L4) / `Ultra` (A100+)，用 `hf_transfer` 预下载 `strata-engine/Qwen4-35B-A3B-Strata`（并将 `MTP-ptq-*.strata` 映射为 `Qwen4-35B-A3B-MTP.strata`），再交由 `setup.py --model Compact/Balanced/Ultra --ple q4` 零切片直连 `strata-q4-lite`（对 Free 12.7 GB 内存最友好）；
  - **驱动体检与全阶段同节点无损回退**：保留驱动版本判定（`>=580.65` CUDA 13 / `575.51~580.64` `STRATA_CUDA=12` / `<575.51` 回退）与 `STRATA_SM75_PERF=1`；Strata 任意阶段失败/磁盘不足/超时均清理临时产物与残余进程并**同节点原地回退 `llama.cpp`**（复用已缓存 22.8 GB GGUF，0 秒重下）。
- **后端自动路由、热重启清理与账号池熔断**（`src/core/runtime_manager.py`）：
  - `validate_deploy_request()` 新增 `strata_format`（`auto -> official=native_strata / 其他=gguf`），仅对 `qwen4` 放开 Strata；
  - 复用节点热重启 `launch_code` 补充清理 `strata-q4-lite` 与 `strata` 子进程防显存残留；
  - 新增 `_is_deterministic_remote_error()`：Free 账号池遇到确定性配置/脚本错误（`run config needs` / `code=2` / `NameError` 等）立即熔断止损，不再连续切换多个账号重复下载模型。
- **WebUI 所见即所行同步**（`src/static/index.html` / `src/static/app.js`）：
  - 更新 `#qwen4-strata-toggle`、`#deploy-pro-engine` 文案、实时摘要栏（清晰区分原生 `.strata` 与 GGUF 自动装配路径）及右侧遥测卡（展示 `Strata Beta · 原生 .strata / GGUF 自动装配` 与真实 MTP 状态）。
- 新增/升级 7 项红灯先验 TDD 测试（`StrataT4BetaTests`）并同步旧契约断言，全量回归 **125/125 全通过**（`compileall` & `node --check` 零告警）。
- **实机 Free T4 回归修复（路径 B 端到端跑通后）**：
  - **锁定 Strata 并发槽位**：实机引擎日志显示未指定时自动 `--parallel 12`（MTP 显存预留 `1000 -> 4530 MiB`、状态区 `1336.7 MiB`，专家仅 68.9% 驻留显存，实测解码 18~30 tok/s）；现于 run config 写入 `"parallel": n_parallel`（夹紧 1..4）并给 `strata serve` 显式传 `--parallel`；
  - **会话密钥强制同步**：复用节点时 run config 残留上一轮 `api_key`，现每次部署无条件覆写为本轮会话密钥（叠加既有 `STRATA_API_KEY` 环境变量双保险）；
  - **下载提速**：`_ensure_hf_transfer_deps()` 追加 `HF_XET_HIGH_PERFORMANCE=1`（新版 `huggingface_hub` 已弃用 `HF_HUB_ENABLE_HF_TRANSFER`）；
  - **本地后台断连告警**：`pollRuntimeAndLogs()` 连续 3 次失败即标红顶栏徽章、遥测提示「本地后台服务已断开」并冻结部署计时，恢复后自动解除；
  - **退出原因落盘**：托盘「退出服务」与 `/api/system/shutdown` 均写入 `app.log`，便于定位本地进程何时、因何退出。
  - 新增 `StrataLiveT4FixesV014Tests`（4 项红灯先验），全量回归 **129/129 全通过**。
- **复用节点残留旧 Strata 服务导致的连锁故障**（实机 Free T4：旧 `strata.py serve` PID 占住 8081 → 新 Strata 报 `port 8081 is already in use` → 回退 llama-server 绑定失败 → 就绪探针命中旧服务 `/health` 假阳性 → 预热/测速全部 `401`）：
  - 清理规则 `pkill -f 'strata serve'` 匹配不到 `python3.12 .../strata.py serve`，改为 `strata(.py)? serve`（`runtime_manager.py` 热重启与 worker 双处，已在实机 `pgrep` 验证新规则命中、旧规则为空）；
  - 新增 `_free_listen_port()`：启动 Strata / llama-server 前探测端口并按 `ss -ltnp` 定向释放残留监听者，无法释放则显式报错；
  - llama-server `/health` 就绪判定追加「监听者 PID 必须是本进程」校验，杜绝旧服务假就绪；
  - 官方 `.strata` 回退文案改为如实说明「与 GGUF 格式不通用，需下载对应 GGUF」，且磁盘余量 ≥30 GiB 时保留 23 GB `.strata` 缓存供下次 Strata 直接复用；
  - 新增 2 项回归测试，全量 **131/131 全通过**。

## v0.1.3 (2026-12-10) — `/ponytail-review` + `/ponytail-audit` 全量审计缺陷闭环加固
- **Pro Beta 隧道与 Strata 引擎契约修复**（`remote_qwen4_worker.py` / `pro_ssh_tunnel.py` / `runtime_manager.py`）：
  - 移除错误的 `pip install strata`，改为通过官方 `Niko1221/Strata` `install.sh` 安装预编译二进制，并在启动前探测 `strata serve --help` 生成 `strata_profile.json` 精准启动；重部署清理收窄为 `pkill -f 'strata serve'`；
  - `ProSshTunnelManager` 与 `RuntimeManager.validate_deploy_request()` 双端增加 `session_name` 字符白名单正则（`^[A-Za-z0-9._-]{1,64}$`），彻底阻断 `ProxyCommand` 注入；
  - `ProSshTunnelManager.start()` 将 `stdout` 改 `DEVNULL`、`stderr` 改临时日志文件（停止时对称清理），消除长时运行管道缓冲区死锁，并复用 `storage_utils.safe_decode()`；
  - 心跳探活补齐 `transport == "pro_ssh"` 断线检测，隧道进程意外退出时自动回收并平滑降级回 `kernel_relay`；修复 `stale_ready` 竞态可能残留孤儿 `ssh.exe` 进程。
- **长驻流式守护进程与内核中继空流加固**（`bridge_adapter.py` / `upstream_client.py`）：
  - `ColabBridgeAdapter._ensure_stream_daemon_unlocked()` 将 `--stream-daemon` 的 `stderr` 从无人消费的 `PIPE` 改为临时日志文件并在关闭时清理，杜绝常驻管道死锁；
  - `_stream_via_colab_kernel()` 显式区分 `saw_legacy_sse`，修复远端空流静默退出被误判为正常空回复的问题，确保正确重连或抛出 `UpstreamError(502)`。
- **安全边界、并发锁、有界日志与 WebUI SSE 保活**（`main.py` / `doc_manager.py` / `remote_doc_engine.py` / `gateway_router.py` / `benchmark_runner.py` / `agent_engine.py` / `storage_utils.py` / `desktop_shell.py` / `studio_router.py`）：
  - `main.py` 为内部管理 API 增加统一回环 IP 守卫，保护 `--host 0.0.0.0` 局域网暴露场景；
  - `doc_manager.py` 本地脚本写入加锁并改用 `atomic_write_text`；`remote_doc_engine.py` SQLite 只读连接改用 `Path.as_uri()` 兼容 `#`/`?` 路径；
  - 网关 API Key 鉴权改用 `hmac.compare_digest`；微基准历史读写加模块级互斥锁；清理 `agent_engine.py` 无用变量 `kw`；
  - 新增 `storage_utils.append_bounded_log()`（5 MB 单备份自动轮转）统一接管 `crash.log` / `app.log` / `runtime_deploy.log` / `frontend_errors.log`；为 WebUI 聊天流与 Agent 流补齐 12s `: keepalive\n\n` 心跳。
- 新增 7 项红灯先验 TDD 测试（`AuditFixesV013Tests`），全量回归升级至 **118/118 全通过**（`compileall` & `node --check` 零告警）。

## v0.1.2-dev (2026-12-10) — Colab Pro 实验性能力（Beta）：原生 SSH 隧道 + Strata 推理引擎
- **Pro 原生 SSH 端口转发隧道（Beta）**（`src/core/pro_ssh_tunnel.py` / `src/core/runtime_manager.py`）：
  - 新增 `ProSshTunnelManager`，自动探测 Windows 原生 `ssh.exe`、`google-colab-cli`（`colab ssh --proxy-mode`）及 Ed25519 密钥，建立 `127.0.0.1:<local_port>` 到远端推理端口的直连隧道并探活 `/v1/models`；
  - 若未安装 `google-colab-cli` 或建连失败，自动优雅回退至 Cloudflared / `kernel_relay`，绝不阻断部署；停止运行时与服务关闭时对称回收进程。
- **Pro Strata 推理引擎（Beta · High-RAM 推荐）**（`src/core/remote_qwen4_worker.py` / `src/core/runtime_manager.py`）：
  - 仅在 `mode == "pro"` 放开 `engine="strata"`，远端隔离安装并拉起 Strata OpenAI 兼容服务端（T4 `sm_75` 自动注入 `STRATA_SM75_PERF=1`），统一写入 `status.json`。
- **UI 标注与 Free 模式物理隔离**（`src/static/index.html` / `src/static/styles.css` / `src/static/app.js`）：
  - 仅在 Colab Pro 面板展示带 **`BETA`** 徽章的「🧪 Pro 实验性能力」区块与右侧状态摘要（`Strata (Beta)` / `pro_ssh (Beta)`）；Free 模式强制锁定 `llama.cpp` 且禁用 `pro_ssh`。
- 新增 3 项 Pro Beta 单测，全量回归升级至 **111/111 全通过**（`compileall` & `node --check` 零告警）。

## v0.1.1 (2026-12-10) — `/ponytail-audit` + `/gemini-web-tokensave-goal` 双脑交叉审计全缺陷闭环
- **可断点续传内核中继边界加固**（`upstream_client.py`）：
  - 远端 `tail` 改用 `'rb'` + `tell()/seek()` 回退未带 `\n` 半截行，杜绝并发写丢块与多字节 UTF-8 撕裂；
  - 后台工作进程在 `llama-server` 正常关闭但未发 `data: [DONE]` 时自动补写 `__QWEN4_SSEQ_DONE__`，消除 250s 挂死；
  - 取消 `tail` 退出时立即删除 `/tmp/q4_relay_<req_id>.*` 改由 1800s TTL 回收，且 `since_seq > 0` 绝不重起重复请求（彻底消除断线重连拼接两段回答竞态）；使用 `os.O_CREAT | os.O_EXCL` 原子抢锁；
  - 新增 `__QWEN4_SSEQ_TIMEOUT__` 信号与 `saw_done` 校验，超 250s 未完成自动续传或抛 `UpstreamError(504/502)`，并强化 `_parse_relay_line` 解析容错。
- **网关 SSE 异常与工具缓冲收尾兜底**（`gateway_router.py` / `coding_gateway_adapter.py`）：
  - `_sse_with_keepalive()` 退出时确定性 `close()` 同步迭代器释放连接与锁；为 `_openai_sse`、`_anthropic_sse`、`_cmpl_sse`、`_ollama_chat_ndjson`、`_ollama_gen_ndjson` 全部补齐通用 `Exception` 错误帧兜底；
  - `_flush_tag_buffer()` 对未闭合残缺 `<tool_call>` 补发 `{}` 参数收尾并重置 `pre_emitted`。
- 新增 2 项红灯先验 TDD 测试，全量回归升级至 **108/108 全通过**（`compileall` & `node --check` 零告警）。

## v0.1.0 (2026-12-10) — 可断点续传的 Colab 内核中继（Cursor-based Resumable Kernel Relay）
- **彻底免疫流式长生成中途代理/WebSocket `SSLEOFError` 断流**（`upstream_client.py`）：
  - 新增 `_build_resumable_kernel_relay_code()`：远端首次拉起脱离 Jupyter 生命周期的后台 SSE 缓冲工作进程，按序号 `seq=0,1,2...` 实时追加并 `flush` 至 `/tmp/q4_relay_<req_id>.jsonl`（超 30 分钟残留自动垃圾回收）；
  - 前景 `tail` 循环按 `since_seq` 实时转发，完成即自动清理；
  - `UpstreamInferenceClient._stream_via_colab_kernel()` 维护 `req_id` 与本地已消费 `cursor`：哪怕已经吐出思考链或半截代码（`yielded_any == True`），一旦中途遭遇 `SSLEOFError` / `BRIDGE_STREAM_EOF` / `BRIDGE_STREAM_IO`，自动退避重连（`0.8s / 1.8s / 3.0s`）并携带 `since_seq=cursor` 从远端续吐、严格去重拼接，一字不丢、一字不重。
- 新增 2 项红灯先验 TDD 测试（含本地真实 HTTP SSE 服务端中断续传端到端校验），全量回归升级至 **106/106 全通过**（`compileall` & `node --check` 零告警）。

## v0.0.9 (2026-12-10) — Codex 16K 上下文减负、防截断响应透传与精简 Catalog 一键生成
- **Codex 16K 紧凑 Catalog 生成器与网关一键复制**（`model_catalog.py` / `studio_router.py` / `index.html` / `app.js`）：
  - 新增 `build_codex_model_catalog()` 与只读端点 `GET /api/gateway/codex-catalog`，并在「OpenAI / Ollama 网关」页提供 **「📦 复制精简 Codex Catalog (省 Token)」** 一键复制入口；
  - 在 100% 保留 `apply_patch` / `rg` / 并行工具 / Skills 完整读取 / 非破坏性 Git 纪律与简体中文规范的前提下，将 `base_instructions` 从 `17,811` 字符（~5,100 tokens）精简至 `1,041` 字符（~300 tokens），关闭 `include_plugin_usage_instructions` 与 `include_apps_usage_instructions` 冗余说明注入（不禁用 MCP 工具）；
  - 16K 模型默认收紧 `truncation_policy.limit = 3200`、`auto_compact_token_limit = 13800`、`default_reasoning_level = "medium"`、`max_output_tokens = 6144`，并加入「大文件（>150行）分块补丁防截断」约束；32K 模型（`gemma4-12b-qat`）保留 `32768 / 26000 / 6000 / 8192`。
- **Responses API `finish_reason == "length"` → `incomplete` 状态透传**（`coding_gateway_adapter.py`）：
  - `chat_resp_to_responses_resp()` 与 `stream_chat_to_responses_sse()` 同步追踪 `finish_reason`，当上游因输出上限截断（`"length"`）时正确返回 `status: "incomplete"`、`incomplete_details: {"reason": "max_output_tokens"}` 及 SSE `event: response.incomplete` 事件。
- **SSE 12s 保活心跳与 `<tool_call>` 提前发射 `output_item.added`**（`gateway_router.py` / `coding_gateway_adapter.py`）：
  - 新增共享异步包装器 `_sse_with_keepalive()` 统一接管 `/v1/responses`、`/v1/chat/completions` 与 `/v1/messages` SSE 流式出口，静默超 `12s` 自动下发标准 `: keepalive\n\n` 注释保活并在客户端断开时即时回收；
  - `wrap_openai_stream_with_tool_repair()` 在缓冲 `<tool_call>` 期间一旦嗅探到工具名即提前下发占位 delta，使 `stream_chat_to_responses_sse()` 立刻发出 `response.output_item.added`，闭合时复用同一 `index` 补发参数。
- 新增 5 项红灯先验 TDD 测试，全量回归升级至 **104/104 全通过**（`compileall` & `node --check` 零告警）。

## v0.0.8 (2026-12-10) — 流式中继首连 SSL EOF 自愈、Gemma 4 MTP 实机提速与全预设实证闭环
- **内核流式中继首连瞬态 SSL EOF 自动重连自愈**（`bridge_adapter.py`）：
  - 修复 `exec_code_stream()` 将 `_ensure_stream_daemon_unlocked()` 置于 `try` 块外部导致新建/重连 HTTPS 握手遇 `[SSL: UNEXPECTED_EOF_WHILE_READING]` 时一次即中断对话的缺陷；
  - 移入 `try` 保护内并对未吐字（`not yielded_any`）时的握手/瞬态 TLS/EOF 故障补充 3 次短退避重连（`0.8s / 1.8s / 3.0s`），已吐字或非瞬态业务错误（如认证失败/4xx/5xx）绝不重试。
- **部署期与心跳期网络波动日志语义区分**（`runtime_manager.py`）：
  - `_poll_remote_status_once()` 按 `check_liveness` 区分异常提示文案，部署追踪阶段（`check_liveness=False`）统一提示「部署进度查询遇瞬时网络波动（自动继续追踪）」，不再误打成「心跳轮询出现波动」。
- **包含并汇总本轮已实机验证的全量稳定性与加速升级**：
  - **Qwen4 无审查原位融合升级**（`SC117` / `OpenUncensored` 3 选 1 + `reasoning_effort` 思考双模透传，淘汰降速 ~80% 的动态 MoE LoRA）；
  - **Gemma 4 26B-A4B 同仓 Q8_0 MTP 实机提速兑现**：Free T4 实测去掉 `--lazy-mode on` 与 `--swa-full` 后冷首轮从 `3.3 t/s` 跃升至 **`57.6 t/s`**，稳态代码 Decode **`57.6~57.9 tok/s`（+28%）**、MTP 接受率 **`63.2%~66.9%`**、显存反降至 **`14.2 GiB`**；
  - **全仓 8 项隐患闭环 + Codex Responses 半截 JSON 修复与 `response.failed` SSE 事件**：`AtomicChat` 精确前缀锚定防双倍下载、跨架构外挂 MTP 双端护栏、中立采样收敛、以及全链路瞬态 SSL EOF 退避保卡；
  - 新增红灯先验 TDD 测试，全量回归升级至 **99/99 全通过**（`compileall` & `node --check` 零告警）。

## v0.0.7 (2026-12-10) — SC117 / OpenUncensored 原位融合满速无审查重构、Qwen4 思考透传与全链路 SSL EOF 自愈
- **基于 7,566 次横评与 HuggingFace 实证重构 Qwen4 无审查选型**（`model_catalog.py` / `coding_gateway_adapter.py` / `index.html` / `styles.css` / `app.js` / `main.py` / `studio_router.py`）：
  - **淘汰慢速动态 LoRA 坑**：依据 `SC117` 官方 README 实测（`llama.cpp` 3D MoE 动态 `--lora` 解码暴跌 **-80.4%**），彻底移除场景 4 默认动态挂 Heretic LoRA 开关，高级专家抽屉补充 `SC117 P3 Rank-2 LoRA (65.9 MiB)` 并诚实标红降速警告；
  - **原位融合双主力满速无审查**：新增 **`sc117-qwen4-abliterated`**（`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`，Free T4 `UD-IQ2_XS` `12.06G+10.73G` 小表 / Pro `UD-Q3_K_XL`~`UD-Q4_K_XL`，内置 2026-12-07 官方 MTP 与 `mmproj-BF16.gguf`，零降智且评委总拒答 **9.7%** 最低）与 **`openuncensored-qwen4-bartowski`**（`bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF`，Free T4 `IQ2_XS` `21.97G` 单文件含内置 Q4_0 MTP 与 `mmproj-f16.gguf`，中文关思考拒答 **12%** 最低，短剧推荐）；
  - 修正 `AtomicChat` 预设的 `source_base_repo` 与同仓 `mmproj-Qwen4-35B-A3B-F16.gguf` 归属；修正 `parse_gguf_siblings` 优先真 `f16` 而非 `bf16` 视觉投影（Tesla T4 友好）；
  - 场景 4 下方采用遵循 `modern-web-guidance`（`forms` + `brand-consistent-forms`）的原生 `<fieldset>` + `<legend>` + 3 选 1 单选组（`🏆 SC117` / `🎬 OpenUncensored` / `🛡️ 官方原版`），并持久化 `default_qwen4_variant`；旧 Heretic-v2 迁移横幅一键切换升级为 SC117 / OpenUncensored；
  - **Qwen4 `reasoning_effort` 思考开关双模透传**：`resolve_thinking_params()` 与 `map_reasoning_effort_to_llama()` 同步注入 `enable_thinking` 与 `reasoning_effort`（`"off"` / `"low"` / `"medium"` / `"high"`），确保聊天页「快速直答」真正关闭 Qwen4 思考（发挥 OpenUncensored 12% 最低拒答）、「深度推理」真正激活 SC117 `high` 精修。
- **全链路瞬态 `SSL: UNEXPECTED_EOF_WHILE_READING` 退避重试与保卡自愈**（`bridge_worker_cli.py` / `bridge_adapter.py` / `runtime_manager.py` / `model_catalog.py` / `app.js`）：
  - **Drive 探测重试 + 缓存主号保护**：`_urlopen_json_with_retry` / `_urlopen_bytes_with_retry` 遇瞬态 TLS EOF / 代理断流自动退避重试 3 次（0.8s/1.8s/3.2s）；若已配置缓存主号仅因瞬态 TLS 断流失败，禁止误弹其他小号的「创建免费 GCP 项目」引导；
  - **Colab T4 抢卡后首连保卡重试**：`RuntimeManager._run_with_transient_retry` 包裹分配显卡后的目录初始化、`upload_file(worker.py)` 与 `launch_code`（退避 2s/4s/6s，支持随时取消），彻底杜绝因代理瞬断直接销毁刚抢到的 T4 显卡；
  - `bridge_adapter.py` 将 `prepare_drive_docs` / `drive_list_docs` 纳入幂等列表并支持瞬态 SSL EOF 退避重试；`model_catalog.py` 为 HF 仓库探测增加退避重试；前端部署终态切换自动触发 `refreshAccounts(true)`，清除过期 `1 运行中` 徽章。
- **全预设/全家族实证排查 8 项高危瓶颈一次闭环**（`model_catalog.py` / `remote_qwen4_worker.py` / `runtime_manager.py` / `bridge_adapter.py` / `bridge_worker_cli.py` / `app.js`）：
  - **Gemma 4 26B 双仓同源 MTP 精准配对与显性告警**：非 QAT 开看图仓（`unsloth/gemma-4-26B-A4B-it-GGUF`）改用同仓原配 `MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf`（440.4 MiB，共享主模型 KV Cache），QAT 关看图仓用同仓 `Q4_0`（240.3 MiB），修正 `EXTERNAL_MTP_PRESETS` 仓库映射，前端同仓优先绑定，远端缺失外挂 MTP 时显性上报 `mtp_fallback_warning`；
  - **按家族精准化 `--swa-full` / `--lazy-mode` / 采样参数**：`--swa-full` 与 `--lazy-mode on` 收敛为仅对 `qwen4` 开启（为 Gemma 4 释放 ~1 GB SWA 显存并消除 Gemma 4 / Qwen3.5 首句 `3.3 t/s` 懒加载冷颤）；`presence-penalty=1.5` 与 `preserve_thinking` 收敛为仅对 `qwen4`/`qwen3.5` 生效，`gemma4`/`generic` 保持中性 `0.0`；
  - **消除社区仓重复/误拉文件**：`AtomicChat` 预设与 `parse_gguf_siblings` 根目录分片 pattern 锚定为无前导 `*` 精确前缀（`AD-IQ3_S` 由 57.9G 降至 28.95G、`AD-Q4_K_M` 由 71.9G 降至 35.93G）；`unsloth Q4_K_M` 锁定 `UD-Q4_K_M/*`，主权重 `snapshot_download` 默认加 `ignore_patterns=["MTP/*", "mtp_patch/*", "*LoRA*", "*lora*"]`；
  - **跨架构外挂 MTP 双端护栏 + WebSocket 断流保卡**：高级抽屉切模型预设同步重置 MTP/LoRA，后端 `is_compatible_external_mtp()` 自动拦截跨家族/跨尺寸外挂 MTP；三层重试词表补齐 `Connection was lost.` / `Connection is already closed.`，并修复心跳恢复漏打正常日志的小缺陷。
- 新增 11 项红灯先行 TDD 测试，全量回归升级至 **95/95 全通过**，实时 HF 全仓 9 仓/37 量化/16 场景复验 **`0` 问题**（`compileall` & `node --check` 零告警）。

## v0.0.6 (2026-12-09) — Free T4 多模型黄金引擎（Gemma 4 / Qwen3.5）、2 步傻瓜化部署台、动态模型标识与 5 项实锤 Debug 修复
- **Free T4 多模型黄金引擎与通用家族化 MTP 加速**（`model_catalog.py` / `remote_qwen4_worker.py` / `runtime_manager.py`）：
  - 新增 `detect_model_family()`（精确区分 `qwen4` / `gemma4` / `qwen3.5` / `generic`）与 4 个经 HuggingFace 字节级实证核验的 Free T4 精选预设：**Gemma 4 26B-A4B**（`UD-Q3_K_XL` `12.02G` + `mmproj` `1.11G` + `235MB` 官方 MTP）、**Gemma 4 26B-A4B QAT 4-bit**（Google 官方量化感知 `13.27G` 近无损版）、**Gemma 4 12B QAT**（`6.26G` + `163MB` 统一视觉 + `433MB` MTP 3.1× 提速 + `32K` 长上下文）、**Qwen3.5-35B-A3B**（`UD-IQ3_XXS` `12.18G` 全显存 + 视觉，无 20B N-gram 爆内存表）；
  - 解除 `remote_qwen4_worker.py` 与 `runtime_manager.py` 对 MTP 的 `is_qwen4` 硬编码锁，支持 Gemma 4 同仓自动拉取与按仓库隔离缓存 `_mtp/<repo_slug>/`，启动自动挂载 `-md <mtp> -ngld 99 --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0.20`（并加入 `gemma4-assistant` 降级兜底关键词）；
  - 按模型家族精准注入采样与卸载参数：`gemma4` 自动跳过 Qwen4 专属 `-ot per_layer_token_embd=CPU`、`presence-penalty=1.5` 与 `preserve_thinking`，并改用平滑渐近进度曲线 `_asymptotic_pct()` 消除长耗时卡死 95% 假象。
- **2 步傻瓜化部署台重构（遵循 `modern-web-guidance`）**（`model_catalog.py` / `studio_router.py` / `index.html` / `styles.css` / `app.js`）：
  - 后端建立 `SCENARIO_PRESETS` 单一真相来源（SSOT）与 `resolve_scenario_deploy_config()`，前端「算力与部署」页重构为：**顶部单行紧凑模式栏 + 4 张人话场景卡片（选卡即自动配齐最优底座/量化/MTP/KV/采样）+ 2 个大白话开关（看图/无审查）+ 单行透明生效摘要条 + 一键启动**；
  - 选中「🥇 写代码 + 看图全能 (Gemma 4 26B-A4B)」关闭看图时自动无缝升级为 **官方 QAT 4-bit 无损版**；选中「🔓 Qwen4 极速 / 无审查」勾选无审查自动挂载 **199 MiB Heretic-v2 LoRA**（彻底告别 32.73 GB 大表换页坑，并为已有旧 Heretic-v2 配置提供一键迁移横幅）；
  - 账号池、Google Drive 与全部专家自定义参数收拢进 3 个原生 `<details>`/`<summary>` 无障碍折叠抽屉（默认闭合、异常/未绑定态自动展开，100% 保留极客能力与所有 DOM ID）。
- **基于实机 Debug 日志的 5 项稳定性与性能修复**（`runtime_manager.py` / `remote_qwen4_worker.py` / `main.py` / `chat_store.py` / `studio_router.py`）：
  1. **心跳瞬态 SSL EOF 退避与远端核验自愈**：引入 `[20s, 35s, 50s, 60s]` 退避窗口与 `list_runtimes(sync_remote=True)` 核验，远端 GPU 仍在线时容忍至多 5 次网络抖动（~165s 宽限）并在恢复后自动清零，杜绝 42 秒内误判 `HEARTBEAT_LOST`；
  2. **彻底阻断 T4 极速误跑 32.73 GB 大表仓**：场景卡与旧配置一键迁移横幅强绑定官方小表 + 199MB LoRA 或 Gemma 4；
  3. **Cloudflared 429 零等待秒停 + 默认直走 WebSocket 热通道**：`default_enable_tunnel` 改为 `False`（免每次部署末端空等与 429 告警），高级开启时遇 `429` 即刻终止跳出不再空等 3 轮；
  4. **静音 Windows `ProactorEventLoop` `[WinError 10054]` 刷屏**：`main.py` 通过 FastAPI `lifespan` 注册定向事件循环异常过滤器，仅静音客户端断连触发的良性 `WinError 10054`；
  5. **聊天图片 Base64 原子外置存储**：`ChatStore` 将 >2KB 图片原子落盘至 `data/chat_media/<chat_id>/`，会话 JSON 仅存轻量引用 `/api/chat-media/...`，新增防路径穿越只读媒体路由、多模态历史自动按需水合与删除会话级联清理。
- **交互精修与全链路动态模型标识**（`styles.css` / `app.js` / `index.html` / `chat_store.py` / `agent_engine.py` / `gateway_router.py` / `runtime_manager.py` / `remote_qwen4_worker.py`）：
  - 修复 `.runtime-col` 下 `<details class="fold-card">` 因 `overflow: hidden` 缺 `flex-shrink: 0` 导致的 Flex 压扁裁切无法下翻问题，并为账号抽屉补齐 `accountsLoaded` 门禁防止加载前误自动展开；
  - 彻底清除对话欢迎语、助手气泡名、默认 System Prompt、Agent 提示词、部署日志与 Codex/OpenCode/Claude Code 网关代码片段中的 `Qwen4-35B-A3B` 硬编码，全部实时跟随当前选中/在线模型动态展示，并在 `/v1/models` 同步暴露 `<active_model>-agent`。
- 新增 12 项红灯先验 TDD 回归用例，全量测试升级至 **84/84 全通过**（`compileall` & `node --check` 零告警），通过三层零隐私门禁并发布 GitHub Release **`v0.0.6`**。

## v0.0.4 (2026-12-09) — 极致显存压榨、动态 MoE 专家缓存解锁 4-bit 与一键实机微基准
- **KV & MTP 零浪费闭环**（`remote_qwen4_worker.py` / `runtime_manager.py` / `config.json` / `main.py`）：
  - 默认引擎升级至 **`llama.cpp b13098`**（含 CUDA 融合重叠修复与加载中止修复）；
  - 启用 MTP 时同步注入 `--cache-type-k-draft` / `--cache-type-v-draft` 与主模型 KV 精度一致，堵住 `llama.cpp` 草稿上下文默认回退 `F16` 吃显存的暗坑；
  - 纯文本模式默认开启 `--cache-reuse 256` 降低多轮与编码续聊 TTFT，开启多模态视觉时自动省略防告警；
  - Free 模式（12.67 GB RAM）默认 `--cache-ram` 调整为 `2048 MB`，为 N-gram `mmap` 热点页留出充足系统页缓存。
- **动态 MoE 专家缓存（`-cmoe` / `--moe-cache-mib`）与 4-bit 质量预设**（`remote_qwen4_worker.py` / `model_catalog.py` / `index.html` / `app.js`）：
  - 在默认 Unsloth 目录新增 `UD-Q4_K_XL`，部署页新增「🧠 4-bit 质量优先（动态 MoE 缓存）」一键预设；
  - 按显卡总显存/上下文/KV/视觉/外挂 MTP 自动估算安全 `moe_cache_mib`（T4 ~9.5 GiB、L4 ~15.4 GiB；≥36GB 高显存卡自动跳过 `-cmoe`），遇 CUDA OOM 自动按 70% 收缩预算重试。
- **可选外挂独立 MTP 草案头（`-md` / `-ngld 99`）与 Pro 并发槽位（`-np`）**：
  - `model_catalog.py` 内置官方 `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf`（1.47 GiB）与 `Q8_0.gguf`（1.87 GiB）外挂选项，兼顾第三方无内置 MTP 仓与 Pro 高接受率场景（严格路径穿越拦截）；
  - Free 锁定 `-np 1` 防 OOM，Pro 开放 `1~4` 并发槽位并实时显示单槽可用上下文。
- **一键实机微基准测速（Benchmark）与持久化横向对比**（新增 `benchmark_runner.py` + `studio_router.py` + 响应式对比表）：
  - 新增 `POST /api/runtime/benchmark`、`GET /api/runtime/benchmarks`、`DELETE /api/runtime/benchmarks`，自动执行 3 段确定性探针（短对话 + 代码生成 + 同前缀缓存复用），精确提取 `llama-server` `timings`（`TTFT`、`Prefill`、`Decode tok/s`、`MTP 接受率`、`cache_n` 前缀命中）并原子落盘 `data/benchmarks.json`（兼容无 `timings` 外部端点降级估算）。
- **在线同名会话算力卡沿用与热重启优化**（`runtime_manager.py` / `remote_qwen4_worker.py` / `app.js`）：
  - 遇到 `SESSION_EXISTS` 或客户端内同账号/同会话/同 GPU 规格重新部署时，自动先执行 `list_runtimes(sync_remote=True)` 核验硬件规格与 `nvidia-smi` 真活探活；在线且规格一致则直接沿用现有算力卡（免 `stop_runtime` 重申 GPU、保留 `/content` 已缓存的 `llama.cpp` 与 GGUF 权重），硬件不匹配、内核失联或显式 `reuse_existing=False` 时才自动清理重申。
  - 引入 `deploy_id` 防旧 `status.json` 假就绪竞态，启动新 `worker.py` 前先优雅清理旧 `worker.py`/`llama-server`/`cloudflared` 释放显存；远端 `worker.py` 复用节点已有 `llama.cpp` 与 `huggingface_hub` 依赖免重复 `pip install`，并在 `/content` 可用磁盘低于 `28 GiB` 时自动清理旧版本引擎与其他量化缓存防多档位切换写满磁盘。
- **零静默全链路部署进度可视化**（`remote_qwen4_worker.py` / `runtime_manager.py` / `index.html` / `styles.css` / `app.js`）：
  - 远端 `worker.py` 为引擎 `wget`、首次 `pip install`、主模型/视觉投影/外挂 MTP `snapshot_download`（基于 `HfApi` 预期总字节 + 本地 `.cache/huggingface/download/*.incomplete` 实时增量字节，每 3s 刷新已下 GB/百分比/实时 MB/s/预计剩余时间）、`loading_model`（每 5s 附带显存变化）及 `warming_up`（每 5s 附带 RAM/VRAM 分页增长）全部接入后台守护进度采样线程；
  - `runtime_manager.py` 默认部署轮询间隔由 `10s` 降至 `4s`，修复此前“同阶段内忽略所有进度文案刷新”的静默缺陷（约每 `12s` 增量写入进度日志、无新文案 `24s` 补发在途心跳），并在 `/api/runtime/status` 暴露 `deploy_progress` 与 `deploy_elapsed_sec`；
  - 前端遥测卡新增流动式「部署总进度」进度条、实时速度/ETA 明细、每秒跳动的已用时长计时器及全中文阶段徽标。
- **2-bit 满显存误开 `-cmoe` 防护与内核 WebSocket 实时真流式中继**（`remote_qwen4_worker.py` / `bridge_worker_cli.py` / `bridge_adapter.py` / `upstream_client.py` / `app.js`）：
  - 远端自动估算已下载主模型权重的显存占用（`_estimate_gpu_model_mib`），当 2-bit 档位可完整常驻 GPU 显存且未手动指定预算时自动跳过 `-cmoe`，避免把原本可常驻显存的 2-bit 专家误踢回内存/磁盘导致跌至个位数 tok/s；同步校准 T4/L4 自动 MoE 缓存预留，释放 ~1~1.5 GiB 额外热专家缓存，前端选 2-bit 时同步展示红橙色防误触警示；
  - 彻底重构 `kernel_relay` 流式链路：在 `bridge_worker_cli.py` + `bridge_adapter.py` 新增基于 Colab 原生 Jupyter `iopub` WebSocket 的长驻守护模式（`--stream-daemon` / `exec_code_stream` / `close_stream_daemon`），多轮对话复用单条常驻连接免每轮冷启动（自动断线重连、退出对称回收），即使 Cloudflared 遇 429 限流也能秒出首字逐字流式输出；同时将 `cloudflared` 重试提升至 3 次（含协议切换退避）。
- **199 MiB Heretic-v2 轻量 LoRA 叠加与去双重热身**（`model_catalog.py` / `runtime_manager.py` / `remote_qwen4_worker.py` / `studio_router.py` / `index.html` / `app.js`）：
  - 新增 `LORA_PRESETS`（内置 `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF` 的 `198.8 MiB` `lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf`）与仓库自动发现 `lora_files`，支持官方 `UD-IQ2_XXS`（10.7 GiB 轻表）直接叠加 `--lora` 获无审查能力并防路径穿越；
  - `llama-server` 启动追加 `--no-warmup` 消除引擎内置静默空跑热身，仅保留单次带 `enable_thinking: false` 与实时进度上报的 1-token 热身，冷启动可省 ~3 分钟。
- **单句级智能自适应思考（代码/数学满血）与零旋钮 MTP 置信度早停**（`coding_gateway_adapter.py` / `studio_router.py` / `remote_qwen4_worker.py` / `index.html` / `styles.css` / `app.js`）：
  - 新增 `resolve_thinking_params()` 与对话工具栏单句思考切换器（`🧠 智能自适应` / `🔬 深度推理` / `⚡ 快速直答`，免重部署、本地持久化）：凡涉及代码、数学公式/证明、附件或多行实质问题均自动开启无限深度思考（`enable_thinking=True, reasoning_budget_tokens=-1`），仅对寒暄/短句自动秒回；
  - Codex `/v1/responses` 的 `reasoning.effort`（`none/low/medium/high`）与 Claude Code `/v1/messages` 的 `thinking.budget_tokens` 均自动映射透传至 `llama-server` 单请求参数；
  - 启用 MTP 时后端无感附加 `--spec-draft-p-min 0.20`（零界面旋钮、零输出偏差），高确定性代码/数学拉满 3 词连猜，低置信度闲聊自动毫秒早停。
- 新增 27 项红灯先验 TDD 用例，全量测试升级至 **72/72 全通过**，通过 3 层零隐私门禁并发布 GitHub Release **`v0.0.4`**。

## v0.0.3 (2026-12-09) — 全链路 16 项高危/边界漏洞修复与稳定性加固
- **远端推理与显存自愈加固**（`remote_qwen4_worker.py` / `model_catalog.py` / `runtime_manager.py`）：
  - **MTP 草案头隔离与精确量化匹配**：`model_catalog.py` 与远端下载器强制将 `MTP/` 目录及 `mtp-*` 草案头与主模型量化分片分离，禁止误选为底座模型；支持嵌套目录（如 `recompute-20261205/gguf/`）独立拆解，并用负向后顾边界正则防止 `IQ2_XXS` 误匹配 `UD-IQ2_XXS`。
  - **T4 OOM 主动防御与静默降级探测**：T4 开启视觉且 `ctx >= 16384` 时主动下调 `-ub 512`；检测 CUDA OOM 退出时自动以 `-ub 512 / ctx<=16384 / 关闭 MTP` 无感降级重启并回传 `oom_fallback_warning`；补齐 `llama_server.log` 后置诊断，识别 `llama.cpp b13090` 静默 MTP 创建失败并如实下报 `mtp_enabled=False`。
  - **热身超时扩容与僵尸进程回收**：1-token 预热超时从 `240s` 放宽至 `420s`（兼容 Free T4 首次加载 230s+ 实测窗口）；`cloudflared` 失败回收后清空 `tunnel_pid`；部署遇残余同名会话 `already exists` 自动停止清理并重试；心跳探活新增远端 `127.0.0.1:8081/health` 与 `/proc/{tunnel_pid}` 真活检测（隧道断开自动回退 `kernel_relay`，服务崩退标记 `LLAMA_SERVER_EXITED`，连续 3 次失联标记 `HEARTBEAT_LOST`）。
  - **配置校验与退出清理闭环**：移除默认仓库硬编码 5 项量化白名单（放行全部合法社区/官方分片，仅拒绝 `MTP` 作为主模型）；补全 `llama_tag` 字符白名单与空字符串数值参数容错；注册 `cleanup_fn` 供 `/api/system/shutdown` 释放锁与 PID 文件。
- **编码 Agent 网关协议深化（Qwen4 XML / Codex / Claude Code / Ollama）**（`coding_gateway_adapter.py` / `gateway_router.py` / `agent_engine.py`）：
  - **Qwen4 官方原生 XML `<tool_call>` 解析器**：完整支持 `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` 与畸形 JSON 双模提取，流式修复器改用抗 BPE 切分的后缀缓冲，保留同块 `finish_reason` 并在 EOF 完整冲刷。
  - **Codex `/v1/responses` 全特性补齐**：支持 `custom` 工具（如 `apply_patch` -> `custom_tool_call`）与 `local_shell` 双向闭环、首部 `instructions`+`developer` 合并为单 system 消息、对话中 `developer` 转上下文、连续 assistant+tool_calls 合并、`reasoning` 输出项与 `response.reasoning_summary_text.delta` SSE 事件、`stream_options.include_usage` 及非空工具名就绪后再发 `output_item.added`。
  - **Claude Code `/v1/messages` & Ollama `/api/chat` 加固**：过滤无 `input_schema` 的 Anthropic 服务端工具（如 `web_search_20250305`），保留 `tool_result` 的 `is_error` 与内嵌图片，补齐 `message_delta.usage` 真实 token 统计并延后非空工具名 `content_block_start`；Ollama `/api/chat` 同步接入防双 Agent 抢权护栏、工具清洗与 `<tool_call>` 修复。
- **文档解析、安全边界与多轮体验修复**（`doc_manager.py` / `remote_doc_engine.py` / `chat_store.py` / `studio_router.py` / `app.js`）：
  - 远端引擎上传缓存键引入 `deploy_gen`（重部署自动重传），缺失远端索引时自动从 Drive `ParsedCache` 水合恢复；未连接 Colab 时跳过路径 1 直走本地离线解析，避免遗留孤儿云端文件；Drive 无后缀文件按 MIME 自动推导扩展名。
  - 新增 `_escape_boundary_tags` 转义不可信文档内的 `</document>` / `</attached_documents>` 防边界逃逸；关闭视觉时显式拒绝新传图片（HTTP 400）、过滤历史视觉块并阻止扫描 PDF 视觉渲染；阻塞式文档/Drive/视频解析移入 `asyncio.to_thread` 防卡死事件循环。
  - 会话持久化新增 `active_doc_ids` 与前端固定标签同步，支持多轮追问持续挂载已选文档；部署偏好持久化落盘并在重启/切换模式后完整还原，同步修复 HF 探测后误选索引 0（如 `BF16`）默认量化的问题。
- 新增 9 项红灯先验 TDD 回归用例，全量测试升级至 **45/45 全通过**，通过 3 层零隐私门禁并发布 GitHub Release **`v0.0.3`**。

## v0.0.2 (2026-12-09) — T4 极限提速（b13090 + MTP）、三轨编码 Agent 网关与多文档防注入解析
- **推理引擎极限提速与 T4 显存优化**（`config.json` / `remote_qwen4_worker.py` / `runtime_manager.py`）：
  - `llama.cpp` 默认升级至 **`b13090`**（含 `#33682` 稀疏 Flash Attention `q8_0` KV 解码核、`#33868` Gated DeltaNet 卷积融合核、`#34030` 显存复用）；
  - 为 Qwen4 默认激活内置 **MTP 自投机解码**（`--spec-type draft-mtp --spec-draft-n-max 3`），几乎零额外显存提速 1.3~1.5x，并内置 `--help` 参数能力探测与无 MTP 层模型自动无感降级重启保护；
  - 新增「⚡ 编码 Agent 极速预设」与参数联动（关视觉省 ~1GB VRAM、T4 32K / Pro 64K 上下文、`q4_0`/`q8_0` KV 量化、`--cache-ram` + `--checkpoint-min-step 4096` + `--swa-full` + `-b 2048 -ub 1024` + 编码采样 `temp=0.4, presence_penalty=0.0` + `preserve_thinking: false`）。
- **三轨编码 Agent 协议网关（Codex / OpenCode / Claude Code）**（新增 `coding_gateway_adapter.py` + 更新 `gateway_router.py`）：
  - 新增 OpenAI **`POST /v1/responses`**（同步与完整流式 SSE，兼容 Codex CLI/Desktop）与 Anthropic **`POST /v1/messages`** + **`/v1/messages/count_tokens`**（同步与完整流式 SSE，兼容 Claude Code）；
  - 新增防双 Agent 抢权护栏（携带客户端 `tools`/`functions` 时自动透传底座模型，杜绝误选 `-agent` 被劫持）；
  - 新增非标准工具类型自动过滤（防 `web_search` 等导致 `llama-server` 400）与量化模型 `<tool_call>` 畸形 JSON 兜底修复器（同步 + 零延迟流式）。
- **文档防提示词注入隔离、完整读取与多文档批量解析**（`doc_manager.py` / `remote_doc_engine.py` / `studio_router.py`）：
  - 所有注入文档包裹于 `<attached_documents role="untrusted_reference_data">` 边界标签并附防劫持说明；
  - 段落/换行自然边界切分（绝不截断单词）、动态上下文预算完整读取中小文档、默认 `max_tokens` 提至 `4096`；
  - 对话/Agent/Drive 文件选择器全面开启 `multiple` 多选，单条消息支持 **8 份文档**，新增 `POST /api/docs/ingest-drive-batch` 与 Drive 弹窗多选批量解析。
- **前端与接入向导升级**：部署页新增编码极速预设与 MTP/KV/采样控件，遥测展示引擎与加速状态，API 网关页内置 Codex `config.toml`、OpenCode `opencode.json` 与 Claude Code 环境变量一键复制配置。
- 全量测试升级至 **36/36 全通过**，通过独立暂存区零隐私门禁并发布 GitHub Release **`v0.0.2`**。

## v0.0.1 (2026-12-09) — 首个开源同步与便携发布版
- 补齐开源发布基础设施：新增 `.gitignore`、脱敏便携打包脚本 `export-portable.ps1`、`install.ps1` 独立便携模式（自动为内置 `vendor/colab-bridge` 安装运行依赖），并全面更新 `README.md` 同步多模型探测、Colab+Drive 零显存文档解析、13 工具 Agent 与 OpenAI/Ollama 双网关架构。
- 建立独立开源仓库 `colab-qwen4-studio`，通过全量隐私零泄漏正则门禁（含源码、历史提交与便携压缩包）与脱离工作区独立测试门禁，发布首个 GitHub Release `v0.0.1`（附 `Colab-Qwen4-Studio-Portable.zip`）。

## v1.1.0 (2026-12-09)
- **多模型选择与任意 HuggingFace 仓库探测**：新增 `src/core/model_catalog.py`，内置官方原版、`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`、`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF` 预设，支持粘贴任意 HuggingFace 链接（含 Safetensors 原仓自动推荐一键切换至对应 GGUF 仓）与跨仓复用 `mmproj-F16.gguf`。
- **Colab 端零显存文档解析 + Google Drive 持久化文档库（方案 C）**：
  - `bridge_worker_cli.py` / `bridge_adapter.py` 复用 `colab-bridge` 凭证接入 Google Drive v3（含 GCP `quota_project` 自动检测、前置条款/API 启用引导、`ColabQwen4Studio/Docs` 与 `ParsedCache` 目录及旧版 `.doc/.xls/.ppt` 云端转换）；
  - 新增 `src/core/remote_doc_engine.py` 与 `src/core/doc_manager.py`：Drive 原生导出（Google Docs 直出 Markdown / Sheets 导 xlsx / Slides 导 pptx）+ `pymupdf4llm`（含扫描页自动检测与 PDF 视觉页渲染）+ 微软 `markitdown` + Python 内置 SQLite FTS5 中英文检索 + Excel/CSV 只读 SQL 精算引擎（严格阻断写入/注入）；
  - Agent 新增 6 个文档工具（`doc_list`/`doc_outline`/`doc_search`/`doc_read`/`doc_query_table`/`doc_view_page`），对话工作台支持拖拽/上传文档与 Drive 文档库弹窗选件。
- **实机日志 4 项修复 + Windows 环境加固**：
  - 远端 `worker.py` 新增 1-token 启动热身（消除首次提问 162s 冷启动）、`cloudflared --protocol http2` 重试与 429 限流原因采集；
  - `RuntimeManager` 新增 `relay_busy()` 防护，内核中继推理/文档解析期间自动跳过心跳轮询，消除 35s 超时警告；
  - `storage_utils.py` 新增 `create_safe_httpx_client` 兼容 Windows Tailscale IPv6 `NO_PROXY`；
  - `main.py` 补齐 `pythonw.exe` 全链路异常落盘（`runtime_stdio.log`/`crash.log`/`runtime_deploy.log`/`frontend_errors.log` + `/api/debug/info`）并隔离测试日志目录；前端补齐安全 DOM Markdown 表格/标题/列表/引用渲染。
- 新增 4 大类端到端回归测试，全量测试升级至 **31/31 全通过**。

## v1.0.1 (2026-12-08)
- 安全与抗攻击加固：修复 `web_fetch_text` HTTP 重定向 SSRF 绕过与无界响应内存缓冲；加固 `safe_eval_math`（阻断布尔常量、链式大数乘方 DoS、统一 `ValueError` 边界）；为内部 Studio 管理路由增加非回环 `Origin` 403 拦截（同时保持 `/v1/*` 与 Ollama 网关 CORS 开放）。
- OpenAI/Ollama 协议修复：修复 `temperature`/`max_tokens` 为 `null` 触发 HTTP 500、Ollama `num_predict=-1` 透传、Ollama `/api/chat` 丢弃 `tool_calls`、Ollama `qwen4-35b-a3b:agent` 流式阻塞、`/v1/completions` 忽略 `stream: true` 及多模态 Base64 MIME 误标问题。
- 运行时与远端 Worker 加固：`RuntimeManager` 新增代际取消令牌消除停机后状态复活竞态，补齐 Pro 模式全路径（上传/启动/超时/切直连）自动释放止费与 Free 池阶段级故障转移；`remote_qwen4_worker.py` 补齐验证过的 Qwen4 采样防复读参数、原子 `.part` 下载及 Cloudflared 失败回退 `kernel_relay`。
- 性能、持久化与前端修复：`find_ffmpeg_binaries` 改为深度受限+缓存探测；会话流式推理持久化 `reasoning_content` 且上游异常时不残留孤儿用户消息；`desktop_shell.py` 适配 Windows 端口独占探测、静态资源 `buildStale` 与 PID 文件归属保护；前端增加 `setHTML` 异常降级、全区非破坏性滚底、SSE EOF 冲刷、Agent 停止按钮与 Pro 扣费二次确认。
- 新增 6 项针对性回归测试（含实机 FFmpeg MP4 生成与抽帧端到端测试），总计 21/21 全通过。

## v1.0.0 (2026-12-08)
- 完成 `docs/superpowers/specs/2026-12-08-colab-qwen4-gui-design.md` 完整架构设计文档。
- 新建强隔离工具 `tools/colab-qwen4-gui/`（默认端口 `18795`），提供：
  - OpenAI (`/v1/*`) 与 Ollama (`/api/*`) 双标准 API 网关（含 `qwen4-35b-a3b-agent` 智能体透明路由）；
  - 类 Open-WebUI 多模态流式对话工作台（支持图片与 FFmpeg 短视频抽帧、`<think>` 折叠、安全 DOM Markdown 渲染）；
  - 沙箱化 ReAct Agent 引擎（原生 `tool_calls` + `<tool_call>` 双模解析，7 个安全工具）；
  - Google Colab Free/Pro 强隔离一键部署（`llama.cpp b13075` + `cudart` + Engram CPU 卸载 + Cloudflared 隧道/内核中继兜底）与外部端点直连。
- 补齐 Windows 无黑框桌面启动器（纯 ASCII `run-gui.vbs`、`run.ps1`、`stop.ps1`、`install.ps1`、`create-shortcut.ps1`）及全套 `unittest` 自动化测试。

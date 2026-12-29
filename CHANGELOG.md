# Changelog — Colab Qwen4 Studio

本文档采用 **「大白话体验说明 + 底层技术细节」** 双轨记录重要版本变更，方便日常使用快速了解变化，也方便开发者查阅工程实现。

---

## v0.2.16 (2026-12-29) — 接入 Unsloth Dynamic v3.5 (UD3.5) 黄金档位 (`UD-IQ2_XS` / `UD-IQ3_S`) 并完成 Free T4 实机三项闭环验证

### 1. Qwen4 官方原版升级 Unsloth Dynamic v3.5 黄金档位
- **大白话**：Unsloth 在 12 月 28 日刚刚给 `Qwen4-35B-A3B` 推出了全新的 **Dynamic v3.5 (UD3.5)** 量化版本，重点治好了低比特模型“爱胡思乱想 / 雷霆大思考”的毛病，写代码与做 Agent 任务的准确度恢复率更高。之前我们项目漏掉了最香的两个档位——Free T4 纯文本能稳稳吃下的 **`UD-IQ2_XS`** 和 Pro L4 最均衡的 **`UD-IQ3_S`**。现在已全部补进预设并设为新默认：
  - **Free T4 纯文本**：默认选 **`UD-IQ2_XS`**（比旧版 `UD-IQ2_XXS` 只多占约 `0.56 GiB`，官测综合恢复率 **`93.35%`**、LiveCodeBench v6 打平 FP8）；
  - **Free T4 开看图**：为了给高分辨率多图和长对话留足安全余量，**自动回落 `UD-IQ2_XXS`**（防爆显存）；
  - **Pro L4 / 高配**：默认升级为 **`UD-IQ3_S`**（官测综合恢复率 **`96.08%`**、DeepSWE `65.49` 追平 FP8，思考长度做到与原版 **`1.00x`** 对齐）；同时明确标注 `UD-Q4_K_M` 暂未升 UD3.5，4-bit 建议优先选 `UD-Q4_K_XL`；
  - **重要边界提示**：界面在勾选「启用极速加速引擎（Strata）」时明确提示它走的是独立预打包 `.strata` 引擎（**非 UD3.5 GGUF**），避免误解。无审查版（Unbound v2.0 / SC117 / OpenUncensored）与 Strata 逻辑本次保持不变。
- **技术细节**：
  - 上游核实：`unsloth/Qwen4-35B-A3B-GGUF` 连续推送 11 个 UD3.5 档位（`UD-IQ1_S/M`、`UD-IQ2_XXS/XS`、`UD-Q2_K_XL`、`UD-IQ3_XXS/S`、`UD-Q3_K_XL`、`UD-Q4_K_XL`、`UD-Q6_K`、`UD-Q8_K_XL`），均仅替换 `00001-of-00002.gguf`（`00002` Engram 维持 `2026-12-04` 不变；官方基准均外挂 BF16 Engram 测得）；
  - `src/core/model_catalog.py`：`unsloth-qwen4-35b-a3b` 预设 `default_quant_free = "UD-IQ2_XS"`、`default_quant_pro = "UD-IQ3_S"`，更新 8 个 `quants` 精准 GiB 与 UD3.5 标注；`resolve_scenario_deploy_config()` 在 `qwen4_fast_uncensored` + `official` 下改为 `UD-IQ3_S if is_pro else (UD-IQ2_XXS if vis else UD-IQ2_XS)`；
  - `src/core/runtime_manager.py`：`ALLOWED_QUANTS` 补充 `"UD-IQ2_XS"`、`"UD-IQ3_S"`；
  - `src/static/app.js` / `src/static/index.html`：同步默认档位、看图回落、`UD3.5` 徽章、fallback/推荐优先级列表、摘要条 Strata 非 UD3.5 提示及静态占位 `<option>`。

### 2. Free T4 实机三项闭环实测与速度零虚标校准
- **大白话**：升级默认档之前，我们直接在免费 **Tesla T4 (15.00 GiB)** 上把 `UD-IQ2_XS` 的纯文本、挂载看图、以及外挂 `20.27 GiB` `Q8_0` 知识表三种场景全部真机跑了一遍。结果纯文本和外挂 `Q8_0` 都稳稳落在安全显存线内、工具调用全过、零 OOM；看图小图虽能过，但只剩不到 `0.7 GiB` 余量，证实了“开看图自动回落 `UD-IQ2_XXS`”的必要性。同时把界面上官方原版的老速度文案从 `35–42` 校准为这次真机跑出来的 **`27–33 tok/s`**，绝不虚标。
- **技术细节**（`Tesla T4 15360 MiB` · 净预算 `14.25 GiB` · `llama.cpp b13721` · `ctx=16384` · `k8v4` · MTP `n=3`）：
  | 实测项 | 启动耗时 | 峰值显存 | 余量 (vs `14.25 GiB`) | 推理后 RAM | 对话 decode (MTP) | 代码 decode (MTP) | 验证 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
  | A. 纯文本 `UD-IQ2_XS` | `152.72s`（冷） | `12947 MiB` (`12.644 GiB`) | `1.61 GiB` | `2.97 / 12.67 GiB` | `27.15 tok/s` (`41.1%`) | `32.92 tok/s` (`55.9%` · Prefill `80.44` / TTFT `472.4 ms`) | `tool_calls` PASS (`2.42s`, `93.3%`) |
  | B. 看图 `UD-IQ2_XS` + `mmproj-F16` | `65.67s`（热） | `13891 MiB` (`13.565 GiB`) | `0.685 GiB` | `2.98 / 12.67 GiB` | `30.12 tok/s` (`51.0%`) | `31.72 tok/s` (`53.6%`) | 128×128 合成图准确 (`28.93 tok/s`, `42.4%`) |
  | C. `UD-IQ2_XS` + `engram-Q8_0` (`20.27 GiB`) | `71.64s`（热） | `12947 MiB` (`12.644 GiB`) | `1.61 GiB` | `2.66 / 12.67 GiB` | `26.54 tok/s` (`45.2%`) | `29.92 tok/s` (`44.3%`) | 0 OOM，`tool_calls` PASS (`2.41s`, `87.9%`) |
  - 观测：`--lazy-mode on` 在 Colab overlay 盘冷启动首轮触发 `per_layer_token_embd=CPU` 页面预读（`prompt_ms = 166s`），第 2 轮起即恢复 `472.4 ms`。

### 3. 验证
- 新增 TDD 单测 `test_08_unsloth_qwen4_ud35_quants_and_vision_fallback`（先红后绿）并更新 3 处旧默认断言；全量 `unittest discover` **263/263** 通过（0 失败、0 `ResourceWarning`），`py_compile` 与 `node --check src/static/app.js` 全部通过。

---

## v0.2.15 (2026-12-28) — 锁定 Strata v0.2.41 (engine 0.1.93) 全链路防漂移，根治上游 latest 安装脚本缺 pip 导致的静默回退

### 1. 根治 Strata 默认路径被上游 `latest` 拖进坏包而静默回退的问题
- **大白话**：例行检查上游 `Niko1221/Strata` 时发现，虽然我们代码里的离线兜底写的是 `v0.2.41`，但线上部署默认拉的是 `releases/latest`。而上游最新 `v0.2.44`（Terminal `0.1.96`）自带的 Python 漏打包了 `pip`，导致用户勾选「启用极速加速引擎（Strata）」走默认 `PLE-Q4` 时会在安装第 3 步直接报错 `No module named pip` 并被迫退回 `llama.cpp`；同时 `latest` 里的 `q4-lite 0.1.94` 在上游也有未修复的前缀缓存跳过工具调用缺陷（`#11593`）。本次把安装脚本、签名 feed 和引擎下载全链路统一钉死在实测稳定的 **`v0.2.41`（Terminal `0.1.93` + `q4-lite 0.1.93`）**，等上游发布修复了 `pip` 并合入 Turing `sm_75` 提速（`#12135` / `#11750` / `#11833`）的新版本后再实测升级。
- **技术细节**（`src/core/remote_qwen4_worker.py`）：
  - 新增模块常量 `STRATA_PINNED_TAG = "v0.2.41"`、`STRATA_PINNED_ENGINE_VER = "0.1.93"` 与 `STRATA_PINNED_FEED_BASE = f"https://github.com/Niko1221/Strata/releases/download/{STRATA_PINNED_TAG}"`；
  - `run_step(cmd, env=None)` 支持可选 `env` 并透传给 `subprocess.run`；
  - `install.sh` 下载候选改为首选 `{STRATA_PINNED_FEED_BASE}/install.sh`（次选兜底 `releases/latest/download/install.sh`），执行 `bash inst_script` 时显式注入 `STRATA_FEED=STRATA_PINNED_FEED_BASE` 约束其仅安装并验签 `v0.2.41`；
  - `setup.py` 执行环境同步注入 `STRATA_FEED`、`STRATA_UPDATE_FEED` 与 `STRATA_PREBUILT_URL`（带尾 `/`），防止装配阶段拉取 shape engine 时漂移回 `latest`；
  - `_resolve_strata_q4_lite_asset_url()` 改为优先请求 `{STRATA_PINNED_FEED_BASE}/strata-feed.json`，默认 `base_dl` 与离线兜底均指向 `v0.2.41 / 0.1.93`（保留第 2 步 `/releases?per_page=10` 降级分支兼容既有单测）。

### 2. 上游雷达（持续追踪，待合入发版后实测）
- 追踪 `Niko1221/Strata` 社区针对 Free T4 (`sm_75`) 与 Pro L4 (`sm_89`) 的在途优化：`#12135`（Turing `sm_75` Muse Glimmer 16-row tiles `GLIMMER_TILES_SM75=1`）、`#11750` / `#11833`（Turing `sm_75` Qwen4 SoA128 / INT8 Tensor Core `hc_up`）、`#12127`（Ada `sm_89` DFlash2 GEMM）及 `#12125`（Qwen4 LoRA 支持）。

### 3. 验证
- 新增 TDD 单测 `test_07_strata_v0241_pinned_feed_and_installer`（先红后绿）；全量 `unittest discover` **262/262** 通过（0 失败、0 `ResourceWarning`），`py_compile` 与 `node --check src/static/app.js` 全部通过。

---

## v0.2.14 (2026-12-27) — 修复 Pro 看图 404 / 失效量化与 LoRA 路径、Muse Glimmer Pro 草稿仓错配，WebUI 补齐 Pro 显卡选择与粘性部署栏，并升级 `llama.cpp b13721`

### 1. 配置审计抓出并修好的 7 个真实坑（104 种组合 × 34 个 HuggingFace 仓库实测）
- **大白话**：对每张场景卡、每个变体、每个开关逐一跑完整条部署流水线，并实时去 HuggingFace 核对文件是否真的存在。结果发现：Pro 档 `Qwen3.5 Heretic` 一开看图就会 404、一个量化档和一个 LoRA 路径在上游已经改名、`Muse Glimmer` 的 Pro 草稿头指错了仓库。现在全部修好，并加了回归测试。
- **技术细节**（`src/core/model_catalog.py` / `runtime_manager.py` / `remote_qwen4_worker.py`）：
  - `qwen35-35b-a3b-heretic-pro` 与 `resolve_scenario_deploy_config()` 的 `mmproj_file` 改为 `Qwen3.5-35B-A3B-uncensored-heretic-mmproj-BF16.gguf`（`0.841 GiB`）；
  - 移除上游不存在的 `i1-IQ2_M` 量化；`heretic-v2-lora` 路径改为 `v2/lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf`（`id` 不变）；
  - 4 个 `Muse Glimmer` 预设新增 `default_mtp_repo_pro`（`unsloth/Muse-Glimmer-1.5-30B-GGUF`），`validate_deploy_request()` 在 Pro 模式下优先取它，自选仓库 Pro 部署不再去 `ggml-org` 找不到 `Q4_K_M` 草稿；
  - `is_compatible_external_mtp()` 新增 `eagle3` / `gpt-oss` 跨家族拦截；
  - `_build_custom_strata_run_config()` 独立输出补齐 `parallel`、`--ple-io mmap`（或 `--ple-ram`）与统一 `strata` 的 `--spec`；
  - 文案 `ngram-simple` 统一为 `ngram-mod`，Codex 目录里 `inkling-2-mini=32768`、`muse-glimmer*=16384` 与解析器对齐。

### 2. WebUI 体验修复（Playwright 实测 0 console error / 0 page error）
- **大白话**：Pro 用户现在不用展开「专家设置」就能选 `L4 / A100 / H100`；一键启动按钮固定在底部不会被挤出屏幕；提示条最多叠 2 条且不再重复；重启后 `Gemma 4 E4B` 与 `Qwen3.5-9B` 不会丢选中状态；总结栏不再同时写「看图」和「纯文本」。
- **技术细节**（`src/static/index.html` / `app.js` / `styles.css`）：`#wrap-deploy-gpu` 移入 `#panel-colab-deploy`；新增 `.sticky-deploy-bar`；`toast()` 去重并限 `<=2`；`bootstrap()` 补 `gemma-4-e4b` / `qwen3.5-9b`；`active_scenario` 与变体单选即时落盘；闲置遥测随左侧选择同步；Gateway 提示改用 `<code>`；加内联 SVG favicon；`.endpoint-cards` 三列。

### 3. `llama.cpp` 升级至 `b13721`（Free T4 同机 A-B-B-A 实测）
- **大白话**：同一台免费 T4 上交替测 `b13171` 与 `b13721`：新版少占约 `36 MiB` 显存，代码生成略快，其余持平，工具调用全部通过。
- **技术细节**：`DEFAULT_LLAMA_TAG` 与 `MUSE_GLIMMER_LLAMA_TAG` 均升至 **`b13721`**（含 `#34944` GLU 原地计算与 `#35512` MoE 共享专家重叠）；`MiniCPM5-15B-A2.5B Q4_K_M`、`32K q8_0`、`-b 1024 -ub 512`、`temp=0`：`CUDA0` 计算缓冲 `160.01 → 124.01 MiB`（`-22.5%`），峰值 `9349 → 9313 MiB`；对话 `80.35 → 80.06`、代码 `77.98 → 78.99 tok/s`（`+1.30%`）、预填充 `1335.40 → 1333.29 tok/s`（噪声内）；`tool_calls` `4/4` 通过；`--spec-type`、`draft-dflash2`、`--slot-save-path`、`--image-max-tokens`、`--cache-reuse` 全部保留。
- **Strata 仍固定 `v0.2.41 (0.1.93)`**：`v0.2.42` 的安装脚本拉到的 Terminal `0.1.96` 自带 Python 缺 `pip`，`setup.py` 第 3 步失败，等上游修复后再升。

### 4. 验证
- 全量 `unittest discover` **261/261** 通过（0 失败、0 `ResourceWarning`），`py_compile` 与 `node --check src/static/app.js` 全部通过；新增 `tests/test_v0214_config_fixes.py`（7 项）与 `tests/test_v0214_webui_ux.py`（11 项）。

---

## v0.2.13 (2026-12-24) — 对齐 `Strata v0.2.41 (engine 0.1.93)` 并修复 `--ple-io mmap` 显式透传、升级 `Unbound v2.0`、调整 `MiniCPM5` 默认免预热直答与双仓接入 `Muse Glimmer 1.5 RCO-10650M`

### 1. 抓出并修好 `Strata v0.2.41 (engine 0.1.93)` 暗回退慢速 `--ple-io direct` 的真实大坑
- **大白话**：以前我们只在环境变量里写了 `STRATA_Q4_PLE_IO=mmap` 并把 `setup.py` 生成的 `--ple-io direct` 删掉，以为引擎就会乖乖走 `mmap`。在免费 T4 上跑 **`Strata v0.2.41 (engine 0.1.93)`** 真机日志实锤后发现：**它根本不理那个环境变量，照样回退成慢速 `direct` 模式（随机 4K 读仅 `10 MB/s`，还疯狂报警可能触发看门狗超时！）**。改成在启动参数里明写 `--ple-io mmap` 后，告警彻底消失、**启动时间从 `76.1s` 骤降到 `56.1s`（快 `26.4%`）**；而且在同样关闭思考模式下比 `llama.cpp IQ2_M` 对话快 **`38%–70%`**、代码快 **`14%–36%`**、还省了 **`~1.62–1.70 GiB` 显存**，12.7 GiB 内存机器拉到 `15.7K` 上下文也稳稳剩 `5.5 GiB` 内存不爆。
- **技术细节**：
  - `src/core/remote_qwen4_worker.py` 的 `_locate_and_patch_strata_run_config()` 在 `ple_mode == "mmap"` 时显式追加 `["--ple-io", "mmap"]`（切换 `ram` / `auto` 时幂等剥离并清理 `--ple-ram`）；
  - 离线硬编码回退从 `v0.2.37 / 0.1.89` 升级至 **`v0.2.41 / 0.1.93`**；鉴于 `0.1.93 cuda13` 已包含 `sm_75/80/86/89/90/120`（仅缺 `V100` 的 `sm_70`），`_select_strata_cuda_mode()` 收窄为仅 `V100` 强走 `cuda12`；
  - `_build_custom_strata_run_config()` 适配统一 `strata` 可执行文件的 `--native` / `--max-context` 参数名（注：仅影响 `engram_prec in {"q8_0", "bf16"}` 或 `setup.py` 失败时的直启回退分支，该分支仍待实机进一步核验，Strata 保持 Beta）；
  - **Free T4 同口径实测对比**（`Unbound v2.0 Compact.strata`, `enable_thinking: False`, `16K k8v4`, `STRATA_SM75_PERF=1`）：
    - 仅环境变量 `STRATA_Q4_PLE_IO=mmap`（修复前）：触发 `--ple-io direct measures slow here (2463 rows/s, ~10 MB/s)` 告警，启动 `76.12s`，预填 `34.8s (247 MB/s)`；
    - 显式 `--ple-io mmap`（修复后）：**0 告警**，启动 **`56.05s`**，预填 **`27.9s (307 MB/s)`**，对话 **`38.5–48.3 tok/s`**、代码 **`51.5–63.5 tok/s`**，显存 `11891–11969 MiB`（`11.61–11.69 GiB`）；
    - 多轮递增上下文（Free `12.7 GiB` RAM）：`5360` tok (`pp=566.8`, `tg=52.2`, `min_avail=5889 MiB`) → `10299` tok (`pp=857.2`, `tg=54.0`, `min_avail=5769 MiB`) → `15675` tok (`pp=835.1`, `tg=49.9`, `min_avail=5660 MiB`, `vram=11969 MiB`, 零 OOM)。

### 2. `Qwen4-35B-A3B Unbound` 升级至 **`v2.0`**（GGUF + Strata）并修复新量化名解析正则
- **大白话**：上游 `nokeepai/Unbound` 发布了 `v2.0` 大更新（GGUF 与 Strata 同步），我们保留了旧配置 ID 兼容不让老配置失效，默认继续用免费 T4 更省 `306 MiB` 显存的 `IQ2_M`，同时新增了 **`IQ2_M-Paired`**（Free 可选）和 **`RCO-IQ3_XXS`**（Pro L4 可选）。特别注明官方宣传的 `BFCL +7pp` 等数据是相对 **Stock 原版 Qwen4**，而不是相对 `v1.4`（相对 `v1.4`：`BFCL-100 93→95`、`Benign Helpful 10/24→19/24`，其余基本持平）。
- **技术细节**：
  - `src/core/model_catalog.py` 修复 `_QUANT_EXTRACT_RE` / `_QUANT_DIR_RE` 与 `parse_gguf_siblings()`，完整解析 `IQ2_M-Paired`、`RCO-IQ3_XXS`、`RCO-IQ3_S`、`RCO-10650M-IQ3_S_RCO`、`RCO-9800M-IQ2_XXS_RL` 并过滤 `comparison/`；
  - `src/core/remote_qwen4_worker.py` 两处本地 GGUF 扫描（`_resolve_gguf_shards` 与 `all_ggufs`）同步跳过 `comparison/`；
  - **Free T4 实测**（`b13171`, `k8v4`, `enable_thinking: False`）：`IQ2_M` 峰值 `13593 MiB`，对话 `27.92–28.48` / 代码 `45.04–46.75 tok/s` / `tool_calls` PASS；`IQ2_M-Paired` 峰值 `13899 MiB`（`+306 MiB`），对话 `28.40–29.07` / 代码 `44.05–46.69 tok/s` / `tool_calls` PASS；对比同口径 `cache_n=0` 历史 `v1.2`（`26.58 / 36.62`）不掉速且代码更快。

### 3. `MiniCPM5-15B-A2.5B` 改为默认免预热直答（关 `DSpark`），纠偏速度文案与首字延迟
- **大白话**：四象限真机复测揭开了两个关键事实：① 开 `DSpark n=2` 只加速模板化代码（`+19%–24%`），但会把**中文自由对话拖慢 `25%–42%`**，还平白增加 **`64–70s` 首字专属预热**和首次 `10K` 长文 `8–12s` 卡顿；② 之前 UI 误把开 `DSpark` 的 `80.7` 标成了`（无草稿）`。现在默认改为**关闭 `DSpark`**：开聊首字只要 **`~0.5s`**、对话稳跑 **`64–68 tok/s`**、代码 **`64–66 tok/s`**；想要极限代码补全依然可以一键勾选开启 `DSpark n=2`（调用方显式传 `dspark` 文件且省略 `n` 时仍自动启用 `n=2`）。
- **技术细节**：
  - `src/core/model_catalog.py` 将 `MiniCPM5` 默认 `default_mtp_draft_max` 改为 `0`，纠偏 `首字 <0.5s` → `首字 ~0.5s`（实测 `488.74 ms / 524.69 ms`）；`src/core/runtime_manager.py` 保留显式传入 `dspark` 文件时的 `n=2` 默认；
  - `src/static/app.js` 禁用纯文本 `minicpm5_15b` 的 `#simple-vision-toggle`，纠偏 `L840` 文案，补齐 `renderRuntime()` / `renderBenchmarks()` 对 `DSpark` / `EAGLE-3` 标签展示及 `isInklingDspark` 对 `minicpm5` 的识别；
  - `remote_qwen4_worker.py` 兜底 `model_family` 识别补齐 `minicpm5`，`mtp_tag` 区分 `draft-dflash2`/`draft-dspark`/`draft-eagle3`，`DSpark`/`DFlash-2` `/health` 超时放宽至 **`300s`** 并补齐 `spec_warmup_hint`；
  - **保持 `DEFAULT_LLAMA_TAG = "b13171"`**：四象限反序实测证明共享 T4 单轮顺序抖动达 `±10%–20%`，待上游合入 `#35512`/`#34944` 出包后再做 A-B-B-A 交错复测；`--slot-save-path` 四组全部稳定秒级恢复（净提速 **`46.6×–89.5×`**）。

### 4. 双仓接入 `Muse Glimmer 1.5 RCO-10650M` 实验档 & 工程卫生清理
- **大白话**：不仅无审查版，`AtomicChat` 标准版 `Muse-Glimmer-1.5-30B-GGUF` 也同步上架了更省显存精度更高的 `RCO-10650M-IQ3_S_RCO`（`9.919 GiB`）。两版现在都放进实验区可选档位，免费 T4 峰值仅 `11.571 GiB`（稳进预算）；UI 如实标注“开 `DFlash-2 n=7` 代码提速 `+25%–65%`，但长思考/自由对话可能波动”。
- **技术细节**：
  - `src/core/model_catalog.py` 双仓新增 `RCO-10650M-IQ3_S_RCO`；`src/core/remote_qwen4_worker.py` `<=16500 MiB` 主动显存保护覆盖 `muse_glimmer`（`b=512, ub=256`）；`app.js` `knownScenarioRepos` 补齐 5 个缺失的 Muse Glimmer / ISTA 仓库；
  - `tests/test_qwen4_studio.py` 新增 `V0213VerifiedImprovementsTests`（含 `test_06_strata_v0241_explicit_ple_io_mmap`），清理 2 条既有 `ResourceWarning: unclosed file`，全量 **243/243** 单元测试、`py_compile` 与 `node --check` 全部通过（**0 `ResourceWarning`**）。

---

## v0.2.12 (2026-12-24) — 接入 `MiniCPM5-15B-A2.5B`（Free T4 实测代码 `80.7` / 对话 `71.1 tok/s`）、`--slot-save-path` 磁盘 KV 快照（净提速 `57.1×`）、修复 Strata 统一 `strata` 可执行文件定位与 `Muse Glimmer 1.5` 升至 `b13665`

### 1. 新增 `MiniCPM5-15B-A2.5B`（32K 极速工具调用主力 · 实测敲定 `DSpark n=2`）
- **大白话**：在「终端编码与 Agent 工具（Codex / OpenCode）」卡片里新增了 OpenBMB 开源的 **`MiniCPM5-15B-A2.5B`**（纯文本、原生支持 `tool_calls` 与思考开关）。在免费 T4 上开满 `32K q8_0` 上下文还富余 `4~5.7 GiB` 显存——**不开草稿器对话 `71.12 tok/s`、代码 `72.08 tok/s`；开启官方 `DSpark n=2` 后代码飙到 `80.73 tok/s`（接受率 `89.6%`）**，比之前的 `LFM2.5-24B-A2B`（`66–70 tok/s`）还快。同时实测抓出了官方 README 没说清的大坑：如果盲目开到最大 `n=7`，对话速度会暴跌到 `27.82 tok/s`（慢 2.6 倍！），所以我们已经把默认值稳稳锁死在实测最优的 **`n=2`**，并强制开启 `--min-p 0.0` 防止复读。
- **技术细节**：
  - `src/core/model_catalog.py` 新增 `minicpm5` 家族识别、`openbmb-minicpm5-15b-a25b`（`Q4_K_M 8.490 GiB` / `Q8_0 14.875 GiB`）、`minicpm5-15b-dspark`（`0.803 GiB`）与 Codex 目录项；
  - 修复 `is_compatible_external_mtp()` 原先将所有 `dspark` 锁死给 `inkling2` 的限制，实现 `minicpm5` 与 `inkling2` 跨族 DSpark 严格隔离；
  - `src/core/remote_qwen4_worker.py` 为 `minicpm5` 注入 `--min-p 0.0 --repeat-penalty 1.05 --top-p 0.95`（`coding`: `temp=0.6`, `chat`: `temp=1.0`）；`src/core/runtime_manager.py` 强制纯文本（`enable_vision=False`）并配 `32K q8_0`、`batch=1024/ubatch=512`；
  - **Free T4 实机实测基线**（`15360 MiB` VRAM，`llama.cpp b13171`，`Q4_K_M` + `32K q8_0`）：
    - 无 DSpark：`9329 MiB`，对话 **`71.12 tok/s`**、代码 **`72.08 tok/s`**、Prefill `526.76 tok/s`；
    - `DSpark n=2`（默认）：`10899 MiB`，对话 `54.20 tok/s`（接受率 `39.4%`）、代码 **`80.73 tok/s`**（接受率 **`89.6%`**）、Prefill **`627.19 tok/s`**；
    - `DSpark n=4`：对话 `44.35 tok/s` / 代码 `60.65 tok/s`；`DSpark n=7`：对话 `27.82 tok/s` / 代码 `57.55 tok/s`（负优化）；
    - `--jinja` 原生工具调用返回 `finish_reason="tool_calls"` 与合法 JSON 参数，`enable_thinking: true/false` 开关正常。

### 2. 新增 `--slot-save-path` 磁盘 KV 快照（长上下文恢复净提速 `57.11×`）
- **大白话**：借鉴端侧引擎思路，现在启动 `llama-server` 会默认挂载一个 `2 GiB` 自动清理的 KV 快照目录（`/tmp/llama-kv-slots`）。在免费 T4 实测 **`9368` tokens 长上下文**时，首次冷算要 `7.2` 秒，存盘只需 `0.13` 秒且文件仅 **`137 MB`**，清空后重新读盘恢复 + 命中首字合计只要 `0.126` 秒，**净提速 `57.11×`**（纯首字提速 `126.66×`）。
- **技术细节**：
  - `src/core/remote_qwen4_worker.py` 新增 `_sanitize_slot_filename()`（正则白名单防路径穿越）与 `_prune_slot_save_dir()`（默认 `2 GiB` LRU 淘汰），并在 `_assemble_llama_cmd()` 中按 `help_text` 探针守卫挂载 `--slot-save-path`；
  - `src/core/runtime_manager.py` 默认透传 `slot_save_path="/tmp/llama-kv-slots"`（Strata 模式自动清空，亦支持请求参数 `""` 显式禁用）及 `slot_save_enabled` 遥测字段。

### 3. Strata `v0.2.37`–`v0.2.40` 审计修复 + `Muse Glimmer 1.5` 升至 `b13665`
- **大白话**：检查最新 Strata `v0.2.37`–`v0.2.40` 压缩包时抓到一个隐藏大雷——新版里已经没有叫 `strata-q4-lite` 的旧程序名了，统一都改叫 `strata`，以前走自定义 `.strata` 直下路径会找不到引擎启动。现在已经修复兼容新旧两种名字，并把离线回退更新到 **`v0.2.37 / 0.1.89`**。同时顺手修好了远端脚本遗漏 `draft-dflash2` 白名单的问题，并把 `Muse Glimmer 1.5` 的专用推理引擎升级到 **`llama.cpp b13665`**（老模型继续稳守 `b13171` 不变）；`Dory 2.0-4B` 因上游 `llama.cpp` 尚未合入 PR（`#32766` 仍为草稿）且仅支持英文，本版暂缓接入。
- **技术细节**：
  - 修复 `_find_strata_q4_lite_exe()` 优先匹配统一二进制名 `strata`（兼容旧名 `strata-q4-lite`）；实检 `strata-q4-lite 0.1.89` 与 `strata-engine 0.1.91` cuda13 包均确认 `entrypoint="strata"`；
  - `_resolve_strata_q4_lite_asset_url()` 离线硬编码 fallback 升级至 `v0.2.37 / 0.1.89`（保留 `A100/H100/H200/V100 -> cuda12` 分流守卫，因 `0.1.89 cuda13` 仍缺 `sm_80/sm_90`）；
  - `remote_qwen4_worker.py` `cfg_spec_type` 白名单补齐 `"draft-dflash2"`；
  - `MUSE_GLIMMER_LLAMA_TAG` 由 `"b13518"` 升级至 **`"b13665"`**（合入 `#35283` token-aware parser、`#35371` 移除冗余 DFlash2 拷贝、`#35195` BF16 累加），并已在 Free T4 实测 `--help` 确认所需全部 flag 可用；`DEFAULT_LLAMA_TAG` 维持 `"b13171"`。

### 4. 回归测试
- `tests/test_qwen4_studio.py` 新增 `MiniCPM5AndSlotSaveTests` 并更新 Strata `v0.2.37 / 0.1.89` 与 Muse Glimmer `b13665` 用例，全量 **237/237** 单元测试、`py_compile` 与 `node --check` 全部通过。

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

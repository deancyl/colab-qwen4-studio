# Colab Qwen4 Studio

[![Release](https://img.shields.io/badge/release-v0.2.16-blue)](https://github.com/deancyl/colab-qwen4-studio/releases/tag/v0.2.16)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![Platform](https://img.shields.io/badge/Windows-Desktop%20WebUI-0078D6)](#)

专为 **Google Colab Free T4 (15.00 GiB / 15360 MiB VRAM)** 及 **Colab Pro (L4 / A100 / H100)** 打造的 Windows 独立桌面端 WebUI、多模态对话与 ReAct Agent 工作台、零显存文档分析引擎，以及 **OpenAI (`/v1/chat/completions`, `/v1/responses`) + Anthropic (`/v1/messages`) + Ollama** 多协议统一网关。

> 实机实测（Google Colab Free T4 `15360 MiB = 15.00 GiB`）：
> - **Qwen4-35B-A3B 官方原版 (Unsloth UD3.5)**（`UD-IQ2_XS` + `16K k8v4` + `MTP n=3`）：显存 **`12947 / 15360 MiB`**，对话 **`27.15`**、代码 **`32.92 tok/s`**，`tool_calls` PASS；外挂 `engram-Q8_0` (`20.27 GiB`) 0 OOM、显存不变、RAM 仅 `2.66 GiB`；
> - **Qwen4-35B-A3B Unbound v2.0**（`IQ2_M` + `k8v4` + `MTP n=3`, `enable_thinking=False`）：显存 **`13593 / 15360 MiB`**，对话 **`27.9–28.5`**（热前缀历史 `36.7–38.4`）、代码 **`45.0–46.8 tok/s`**；**`Strata v0.2.41 (engine 0.1.93)` `Compact.strata` + 显式 `--ple-io mmap`**：显存 **`11891–11969 / 15360 MiB`**，对话 **`38.5–48.3`**、代码 **`51.5–63.5 tok/s`**（`15.7K` 上下文稳剩 `5.5 GiB` 内存）；
> - **LFM2.5-24B-A2B**（`UD-Q3_K_XL` + `32K` 上下文）：显存 **`11141 / 15360 MiB`**，对话 **`66.0–67.5 tok/s`**、代码 **`68.3–70.3 tok/s`**；
> - **Ling-mini-2.0**（`Q6_K` 极速纯文本）：对话 **`125–129 tok/s`**、代码 **`128–135 tok/s`**；
> - **MiniCPM5-15B-A2.5B**（`Q4_K_M` + `32K q8_0`）：**默认无草稿**显存 **`9303–9307 / 15360 MiB`**，首字 **`~0.5s`**，对话 **`64.0–67.7`**、代码 **`63.5–66.5 tok/s`**；可选 **`DSpark n=2`** 显存 **`10609–10771 / 15360 MiB`**，代码 **`69.7–78.8 tok/s`**（接受率 **`93.3%`**，但对话降至 `39.2–47.7` 且首字预热 `64–70s`）。

---

## 核心特性

### 1. 类 Open-WebUI / Ollama 多模态流式对话
- 实时 SSE 流式对话（含 Cloudflare 429 限流后的 **Colab 内核长驻 WebSocket 真流式中继**）、自动折叠 `<think>` 推理链、安全纯 DOM Markdown 渲染（表格、标题、列表、引用与代码块一键复制）、实测 `tok/s` 速率与延迟展示。
- **单句级智能自适应思考**（免重部署）：代码、数学公式/证明、附件或多行问题自动开满深度推理，短句寒暄秒回；支持单句随时切换「智能自适应 / 深度推理 / 快速直答」。
- 支持拖拽/粘贴图片、上传短视频 via 本地 `FFmpeg` 自动抽帧进行多模态视觉分析。
- 多会话本地原子持久化（`data/chats/`），支持一键导出 Markdown / JSON。

### 2. Free T4 四大场景化傻瓜预设、能力徽章与任意 HuggingFace 探测
- **按真实用途与硬件边界分类的 4 张场景卡片**（每项均标明能力徽章与实测/物理带宽核算速率）：
  - **🥇 全能默认与看图（Gemma 4）**：`Gemma 4 26B-A4B`（全能看图/编码）与 `Gemma 4 12B QAT`（`32K` 长文读图最稳）两档一键切换。
  - **🛠️ 终端编码与 Agent 工具（Codex / OpenCode）**：全员经 GGUF `chat_template` 与多轮工具调用核验，聚合 **`MiniCPM5-15B-A2.5B`**（`32K` 纯文本，默认免预热直答，可选 `DSpark n=2` 加速代码）、`LFM2.5-24B-A2B`（`32K` 实测 `66–70 tok/s`）、`Qwen3.6-35B-A3B`（官方 / 无审查）、`Qwen3.5-35B-A3B`、`Inkling-2-Mini`（`3-bit + DSpark`）、`GPT-OSS-20B`（原生 `MXFP4` 逻辑推理），以及 **`Muse Glimmer 1.5 30B` 双选项实验档**（含 `AtomicChat` 标准版与无审查版 **`RCO-10650M-IQ3_S_RCO`**，自动路由 `llama.cpp b13721` + `draft-dflash2`）。
  - **⚡ 极速破百 · 纯对话与写作（100+ tok/s）**：`Ling-mini-2.0`（实测 `125–135 tok/s`）与 `ERNIE-4.5-21B-A3B`，开启零显存 `ngram-mod` 加速，显式标注「非 Agent 写文件」边界防误选。
  - **🔓 无审查与自由创作（Qwen4 35B）**：内置 `Unbound v2.0`（`IQ2_M` 默认 / `IQ2_M-Paired` / `RCO-IQ3_XXS`）、`SC117`、`OpenUncensored 短剧版` 与 **官方原版 (UD3.5)**（Free `UD-IQ2_XS` / 看图自动回落 `UD-IQ2_XXS` / Pro `UD-IQ3_S`）一键切换；支持 **`Strata v0.2.41 (0.1.93)`** 统一主引擎（显式 `--ple-io mmap`、全链路锁定 `v0.2.41` 防漂移）与 **Engram 知识表精度一键切换**（默认 `10.7G` / 共享 `Q8_0` / `BF16`）。
- 展开「⚙️ 高级专家参数」支持粘贴任意 HuggingFace 链接或 `owner/repo` 自动探测量化分片、独立 `MTP`、轻量 `LoRA` 与多模态投影文件。

### 3. Colab 端零显存文档解析 + Google Drive 文档库
- 全部解析在 Colab CPU 端完成，不抢占 T4 剩余显存，支持 **PDF / Word (`.docx`/`.doc`) / Excel (`.xlsx`/`.xls`/`.csv`) / PPT (`.pptx`/`.ppt`) / Markdown / TXT / JSON / HTML**：
  - **Google Drive 原生联动**：复用 `colab-bridge` OAuth 凭证，提供前置条款与 `drive.googleapis.com` 启用引导；支持 Google Docs 直出 Markdown、Sheets/Slides 导出、旧版 Office 转换，以及 `ColabQwen4Studio/Docs` 与 `ParsedCache` 跨会话持久化缓存。
  - **混合文档解析引擎**：`pymupdf4llm`（扫描页自动识别与按页渲染高清图交给多模态视觉直读）+ `markitdown` + **SQLite FTS5** 中英文全文检索 + **Excel/CSV 只读 SQL 精算引擎**（仅放行 `SELECT`/`WITH` 查询）。

### 4. 内置 ReAct Agent 工作台（13 个安全沙箱工具）
- 兼容原生 OpenAI `tool_calls` 与量化模型 `<tool_call>` 标签双模解析，支持服务端随时中止运行。
- **7 个基础沙箱工具**：当前时间、AST 安全计算器（禁 `eval`）、SSRF 防护公开网页抓取、沙箱文件读写（锁定 `data/agent_sandbox/`）、实时硬件状态查询。
- **6 个深度文档分析工具**：`doc_list`、`doc_outline`、`doc_search`、`doc_read`、`doc_query_table`（SQL 精算）、`doc_view_page`（PDF 页面视觉直读）。
- 外部客户端直接将模型名设为 **`qwen4-35b-a3b-agent`**（或 `qwen4-35b-a3b:agent` / 请求头 `X-Agent-Mode: true`）即可透传调用内置 Agent。

### 5. 范式 A 统一算力底座、桌面守护与极致推理提速
- **常驻 `--serve` NDJSON 桥接池与传输异常自愈**：内置最大 4 进程常驻池（`os.dup(1)` 独占协议流防第三方噪声），遇到休眠/代理切换导致的 `SSLEOFError`、`ConnectionResetError`、`RemoteDisconnected`、`ProxyError`、`ReadTimeout` 时立即标 `healthy=False` 淘汰重建并对幂等读自动重试，业务错误（如 `HTTP 412`）继续复用原进程；零子进程检测 `google-colab-cli >= 0.8.1` 并在顶部提示升级。
- **多账号池抢卡、缺货排队与 412 冲突保护**：
  - 建卡错误精准分流（`already_exists` / `transient_stock` / `quota_or_auth` / `too_many_active`），额度耗尽/失效账号 10 分钟冷却降权；
  - 支持顺序轮询与可选 **2×2 错峰 1.5s 竞速抢卡**（首个胜出立即部署，迟到冗余卡原子 `stop_runtime` 归还额度）；
  - 仅在存在 `transient_stock` 账号时自动排队，支持「立即重问」毫秒级唤醒；遇 **HTTP 412** 先安全领养，绝不擅自强杀外部浏览器会话，交由用户一键确认接管；
  - **Pro 严格防漏计费**：`pending_pro_sessions.json` 原子预登记防崩溃野卡、失败轮换 Session Epoch、闲置自动停机前先核查在途任务忙态（`is_relay_busy()`）防误停。
- **桌面交互与旧版后台感知**：Win32 `SO_EXCLUSIVEADDRUSE` 单实例锁、`ensure_valid_stdio()` 防 `pythonw.exe` 空流崩溃、托盘右键「打开 / 释放云端 GPU / 打开日志目录 / 退出服务」（退出默认保留 Free 热复用、自动止费 Pro），以及顶部 `#restartBanner` 自动感知 `/api/health` 的 `buildStale` 字段并提供一键安全退出重启。
- **T4 / L4 极致推理提速**：默认 **`llama.cpp b13721`**（Free T4 A-B-B-A 实测计算缓冲 `-22.5%`，`Muse Glimmer 1.5` 同样使用 **`b13721`**）+ **`--slot-save-path` 磁盘 KV 快照**（`2 GiB` LRU，`9368` tok 恢复净提速 **`57.1×`**）+ 非对称 **`k8v4` KV Cache**（`K=q8_0, V=q4_0`）+ 内置/外挂 **MTP / DFlash / DFlash-2 / DSpark / ngram-mod** 投机解码 + CPU 专家卸载（`-cmoe`）与 MTP 互斥护栏 + **一键实机微基准（Benchmark 横向对比）**。

### 6. OpenAI / Codex / OpenCode / Claude Code / Ollama 多协议统一网关（默认 `http://127.0.0.1:18795`）
- **OpenAI & Codex 原生**：`GET /v1/models`、`POST /v1/responses`（同步 + 标准 SSE，流式脏参数先缓冲清洗再发 delta，自动透传 `reasoning.effort`）、`POST /v1/chat/completions`（含非标准工具过滤、防双 Agent 抢权护栏、量化 `<tool_call>` 畸形 JSON 修复与前缀缓存友好上下文折叠）、`POST /v1/completions`、`POST /v1/embeddings`
- **Anthropic & Claude Code 原生**：`POST /v1/messages`（含 `thinking.budget_tokens` / `tool_use` / `tool_result` / 标准 SSE）与 `POST /v1/messages/count_tokens`
- **Ollama 兼容**：`GET /api/version`、`GET /api/tags`、`POST /api/show`、`GET /api/ps`、`POST /api/chat`、`POST /api/generate`
- 内置一键复制配置向导与精简 Codex Catalog，无缝接入 **Codex、OpenCode、Claude Code**、Cherry Studio、Open WebUI、Cline、Roo Code、Continue 与 Python SDK。

---

## 快速开始（Windows）

### 方式一：下载 Release 便携包（推荐）
1. 在 GitHub Releases 下载最新 `Colab-Qwen4-Studio-Portable.zip` 并解压到任意目录。
2. 在解压目录右键打开 PowerShell，运行一键安装脚本（自动创建隔离 `.venv`、安装桌面端与内置 `vendor/colab-bridge` 依赖，并生成无黑框快捷方式）：
   ```powershell
   .\install.ps1 -AlsoDesktop
   ```
3. 双击目录中的 **`启动 Colab Qwen4 Studio.lnk`**（或桌面快捷方式 **`Colab Qwen4 Studio.lnk`**）即可静默启动独立桌面窗口与系统托盘。

### 方式二：源码克隆运行
```powershell
git clone <repository-url>
cd colab-qwen4-studio

# 1. 创建隔离虚拟环境、安装依赖并生成快捷方式
.\install.ps1

# 2. 无黑框桌面端启动（独立窗口 + 系统托盘）
wscript.exe .\run-gui.vbs

# 或控制台调试启动（实时查看标准输出日志）
.\run.ps1

# 3. 优雅停止后台服务
.\stop.ps1
```

---

## 运行自动化测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

当前版本包含 **263 项端到端与单元测试**（新增 Unsloth UD3.5 `UD-IQ2_XS` / `UD-IQ3_S` 预设与 Free T4 看图自动回落 `UD-IQ2_XXS`、`Strata v0.2.41 / 0.1.93` 全链路锁定防漂移、`Strata` 显式 `--ple-io mmap`、`Unbound v2.0` 量化正则与 `comparison/` 过滤、`MiniCPM5` 默认免预热直答与显式 `DSpark` 开关、`Muse Glimmer 1.5 RCO-10650M` 双仓与 `300s` `/health` 超时，覆盖 `MiniCPM5-15B-A2.5B` 与 `DSpark` 跨族隔离、`--slot-save-path` LRU 与防路径穿越、统一 `strata` 可执行文件定位、常驻 `--serve` 桥接池与 `_is_transport_pool_error`、2×2 错峰竞速抢卡与 412 安全领养、Pro `pending_pro_sessions.json` 防野卡、Codex/Claude/Ollama 多协议网关与零显存文档解析）。

---

## 目录结构

```text
colab-qwen4-studio/
├── config/config.json             # 默认无隐私配置模板
├── src/
│   ├── main.py                    # FastAPI 主入口、托盘宿主与异常落盘
│   ├── core/
│   │   ├── agent_engine.py        # 13 工具沙箱 ReAct Agent 引擎
│   │   ├── benchmark_runner.py    # 3 段确定性实机微基准与历史对比引擎
│   │   ├── bridge_adapter.py      # 隔离进程 JSON-RPC 与长驻 WebSocket 热线适配器
│   │   ├── bridge_worker_cli.py   # Colab 运行时、流式守护与 Google Drive v3 桥接执行器
│   │   ├── chat_store.py          # 原子持久化多会话存储（含多轮活跃文档绑定）
│   │   ├── coding_gateway_adapter.py # Codex/Claude/Qwen4 XML 工具调用与流式协议转译
│   │   ├── desktop_shell.py       # Win32 单实例锁、Edge/Chrome --app 窗与托盘
│   │   ├── doc_manager.py         # Colab/Drive 文档索引、解析与上下文注入
│   │   ├── model_catalog.py       # 多模型预设与 HuggingFace GGUF 仓库探测器
│   │   ├── remote_doc_engine.py   # 远端零显存文档解析器（FTS5 + 只读 SQL + 视觉页）
│   │   ├── remote_qwen4_worker.py # 远端 llama.cpp + 1-token 预热 + 隧道编排脚本
│   │   ├── runtime_manager.py     # Free/Pro 算力生命周期与内核中继并发防护
│   │   ├── storage_utils.py       # 原子写盘、Tailscale 安全 httpx 与 FFmpeg 抽帧
│   │   └── upstream_client.py     # 直连 / Cloudflared / 内核中继统一推理客户端
│   ├── routers/
│   │   ├── gateway_router.py      # OpenAI (/v1/*) + Ollama (/api/*) 公共网关
│   │   └── studio_router.py       # Studio 管理、模型、Drive、文档与调试接口
│   └── static/                    # 纯原生 HTML/CSS/JS 前端工作台
├── vendor/colab-bridge/           # 零个人数据的 Google Colab 桥接纯源码骨架
├── tests/test_qwen4_studio.py     # 263 项自动化测试套件
├── install.ps1                    # 一键隔离装机脚本
├── export-portable.ps1            # 一键脱敏便携包打包脚本
├── run-gui.vbs / run.ps1 / stop.ps1
└── ITERATION_LOG.md
```

## 隔离与隐私说明

- 运行时产生的会话记录（`data/chats/`）、Agent 沙箱（`data/agent_sandbox/`）、独立浏览器 Profile（`data/edge-profile/`）与诊断日志（`logs/`）均严格限定在程序自身目录内并被 `.gitignore` 排除。
- 开源仓库与便携发布包不包含任何个人账号 Token、OAuth 凭据、本地路径或历史聊天数据。

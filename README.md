# Colab Qwen4 Studio

[![Release](https://img.shields.io/badge/release-v0.0.3-blue)](#)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB)](#)
[![Platform](https://img.shields.io/badge/Windows-Desktop%20WebUI-0078D6)](#)

专为 **Qwen4-35B-A3B**（及自定义 HuggingFace GGUF 变体模型）打造的 Windows 独立桌面端 WebUI、文档分析与 ReAct Agent 工作台，以及 **OpenAI + Ollama 双标准 API 网关**。支持在 **Google Colab Free T4 (16GB VRAM)** 上零费用稳定运行 35B MoE 多模态模型，也可无缝切换至 **Colab Pro (L4/A100/H100)** 或任意本地/云端 OpenAI 兼容端点。

> 实机实测（Google Colab Free T4 + `UD-IQ2_XXS` + `mmproj-F16.gguf` 视觉多模态开启）：显存占用 **`12.24 / 15.36 GB`**，系统内存仅 **`2.24 / 12.67 GB`**，预热后生成速度 **`~22.8 tok/s`**（Prefill **`~146 tok/s`**）。

---

## 核心特性

### 1. 类 Open-WebUI / Ollama 多模态流式对话
- 实时 SSE 流式对话、自动折叠 `<think>` 推理链、安全纯 DOM Markdown 渲染（支持表格、标题、列表、引用与代码块一键复制）、实测 `tok/s` 速率与延迟展示。
- 支持拖拽/粘贴图片、上传短视频 via 本地 `FFmpeg` 自动抽帧进行多模态视觉分析。
- 多会话本地原子持久化（`data/chats/`），支持一键导出 Markdown / JSON。

### 2. 多模型选择与任意 HuggingFace GGUF 仓库探测
- 内置一键精选模型预设：
  - **官方原版**：`unsloth/Qwen4-35B-A3B-GGUF`
  - **Uncensored 社区版**：`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`、`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF`
- 支持直接粘贴任意 HuggingFace 模型链接或 `owner/repo` 自动在线解析量化分片与多模态投影文件；若粘贴的是 Safetensors 原仓（如 `OpenUncensored/Qwen4-35B-A3B-Uncensored`），自动发现并推荐社区 GGUF 仓一键切换，且支持跨仓复用官方 `mmproj-F16.gguf` 保留视觉能力。

### 3. Colab 端零显存文档解析 + Google Drive 文档库
- 不抢占 T4 宝贵的剩余显存，全部解析在 Colab CPU 端完成，支持 **PDF / Word (`.docx`/`.doc`) / Excel (`.xlsx`/`.xls`/`.csv`) / PPT (`.pptx`/`.ppt`) / Markdown / TXT / JSON / HTML**：
  - **Google Drive 原生联动**：复用 `colab-bridge` OAuth 凭证，提供前置条款与 `drive.googleapis.com` 启用引导；支持 Google Docs 直出 Markdown、Sheets/Slides 导出、旧版 Office 转换，以及 `ColabQwen4Studio/Docs` 与 `ParsedCache` 跨会话持久化缓存。
  - **混合文档解析引擎**：`pymupdf4llm`（支持扫描页自动识别与按页渲染高清图交给 Qwen4 视觉直读）+ 微软 `markitdown` + Python 内置 **SQLite FTS5** 中英文全文检索 + **Excel/CSV 只读 SQL 精算引擎**（严格仅放行 `SELECT`/`WITH` 查询，防注入与篡改）。
- 对话区支持直接上传/拖拽文档或从「Drive 文档库」一键勾选关联，长文档自动注入摘要目录与上下文。

### 4. 内置 ReAct Agent 工作台（13 个安全沙箱工具）
- 同时兼容原生 OpenAI `tool_calls` 与量化模型 `<tool_call>` 标签双模解析，支持服务端随时中止运行。
- **7 个基础沙箱工具**：当前时间、AST 安全计算器（禁 `eval`）、SSRF 防护公开网页抓取、沙箱文件读写（锁定 `data/agent_sandbox/`）、实时硬件状态查询。
- **6 个深度文档分析工具**：`doc_list`、`doc_outline`、`doc_search`、`doc_read`、`doc_query_table`（SQL 精算）、`doc_view_page`（PDF 页面视觉直读，自动将渲染页注入多模态上下文）。
- 外部客户端直接将模型名设为 **`qwen4-35b-a3b-agent`**（或 `qwen4-35b-a3b:agent` / 请求头 `X-Agent-Mode: true`）即可透传调用内置 Agent。

### 5. Google Colab Free / Pro 强隔离编排 + 推理极限提速
- **Free 模式**：仅调用 Free 账号、锁定 T4 GPU 与低显存量化，零费用防误扣 CCU；支持多账号阶段级自动切换。
- **Pro 模式**：仅调用 Pro 账号、支持 L4/A100/H100 + High-RAM，内置闲置自动停机止费倒计时与全路径异常释放保护。
- **直连模式**：支持直连运行 `llama-server` 的远程/本地服务器、本地 Ollama 或任意 OpenAI 兼容服务。
- **T4 / 编码提速特性**：默认 `llama.cpp b13090`（含 Qwen4 稀疏 FA `q8_0` KV 核与 Gated DeltaNet 融合核）+ 内置 **MTP 自投机解码**（`--spec-type draft-mtp --spec-draft-n-max 3`，几乎零额外显存提速 1.3~1.5x，并支持无 MTP 层的自动无感降级）+ 「⚡ 编码 Agent 极速预设」（关视觉省显存、32K/64K 上下文、`q4_0/q8_0` KV 量化、`--cache-ram`/`--swa-full` 缓存与 `presence_penalty=0` 编码采样）。

### 6. OpenAI / Codex / Claude Code / Ollama 多协议统一网关（默认 `http://127.0.0.1:18795`）
- **OpenAI & Codex 原生**：`GET /v1/models`、`POST /v1/responses`（同步 + 标准 SSE，适配 Codex CLI/Desktop）、`POST /v1/chat/completions`（含非标准工具过滤、防双 Agent 抢权护栏与量化 `<tool_call>` 畸形 JSON 修复）、`POST /v1/completions`、`POST /v1/embeddings`
- **Anthropic & Claude Code 原生**：`POST /v1/messages`（含 `thinking` / `tool_use` / `tool_result` / 标准 SSE）与 `POST /v1/messages/count_tokens`
- **Ollama 兼容**：`GET /api/version`、`GET /api/tags`、`POST /api/show`、`GET /api/ps`、`POST /api/chat`、`POST /api/generate`
- 内置一键复制配置向导，无缝接入 **Codex、OpenCode、Claude Code**、Cherry Studio、Open WebUI、Cline、Roo Code、Continue 与 Python SDK。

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

当前版本包含 **45 项端到端与单元测试**（覆盖 OpenAI `/v1/responses` + `/v1/chat/completions` + Anthropic `/v1/messages` + Ollama 多协议网关、Qwen4 原生 XML `<tool_call>` 与流式抗切分修复、Codex `custom`/`reasoning` 双向闭环、防双 Agent 抢权护栏、`b13090` + MTP 静默降级诊断与 T4 OOM 自愈、心跳真活检测、ReAct Agent、多模型 HF 探测、多文档防边界逃逸/多轮挂载与 `ParsedCache` 水合恢复及 FFmpeg 真实 MP4 抽帧）。

---

## 目录结构

```text
colab-qwen4-studio/
├── config/config.json             # 默认无隐私配置模板
├── src/
│   ├── main.py                    # FastAPI 主入口、托盘宿主与异常落盘
│   ├── core/
│   │   ├── agent_engine.py        # 13 工具沙箱 ReAct Agent 引擎
│   │   ├── bridge_adapter.py      # 隔离进程 JSON-RPC 桥接适配器
│   │   ├── bridge_worker_cli.py   # Colab 运行时与 Google Drive v3 桥接执行器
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
├── tests/test_qwen4_studio.py     # 45 项自动化测试套件
├── install.ps1                    # 一键隔离装机脚本
├── export-portable.ps1            # 一键脱敏便携包打包脚本
├── run-gui.vbs / run.ps1 / stop.ps1
└── ITERATION_LOG.md
```

## 隔离与隐私说明

- 运行时产生的会话记录（`data/chats/`）、Agent 沙箱（`data/agent_sandbox/`）、独立浏览器 Profile（`data/edge-profile/`）与诊断日志（`logs/`）均严格限定在程序自身目录内并被 `.gitignore` 排除。
- 开源仓库与便携发布包不包含任何个人账号 Token、OAuth 凭据、本地路径或历史聊天数据。

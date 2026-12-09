# Iteration Log — `colab-qwen4-gui`

## v0.0.3 (2026-12-09) — T4 极限提速（b13090 + MTP）& 编码 Agent 三轨协议网关
- **推理引擎极限提速与 T4 显存优化**（`config.json` / `remote_qwen4_worker.py` / `runtime_manager.py`）：
  - `llama.cpp` 默认升级至 **`b13090`**（含 `#33682` 稀疏 Flash Attention `q8_0` KV 解码核、`#33868` Gated DeltaNet 卷积融合核、`#34030` 显存复用）；
  - 为 Qwen4 默认激活内置 **MTP 自投机解码**（`--spec-type draft-mtp --spec-draft-n-max 3`），几乎零额外显存提速 1.3~1.5x，并内置 `--help` 参数能力探测与无 MTP 层模型自动无感降级重启保护；
  - 新增「⚡ 编码 Agent 极速预设」与参数联动（关视觉省 ~1GB VRAM、T4 32K / Pro 64K 上下文、`q4_0`/`q8_0` KV 量化、`--cache-ram` + `--checkpoint-min-step 4096` + `--swa-full` + `-b 2048 -ub 1024` + 编码采样 `temp=0.4, presence_penalty=0.0` + `preserve_thinking: false`）。
- **三轨编码 Agent 协议网关（Codex / OpenCode / Claude Code）**（新增 `coding_gateway_adapter.py` + 更新 `gateway_router.py`）：
  - 新增 OpenAI **`POST /v1/responses`**（同步与完整流式 SSE，兼容 Codex CLI/Desktop）与 Anthropic **`POST /v1/messages`** + **`/v1/messages/count_tokens`**（同步与完整流式 SSE，兼容 Claude Code）；
  - 新增防双 Agent 抢权护栏（携带客户端 `tools`/`functions` 时自动透传底座模型，杜绝误选 `-agent` 被劫持）；
  - 新增非标准工具类型自动过滤（防 `web_search` 等导致 `llama-server` 400）与量化模型 `<tool_call>` 畸形 JSON 兜底修复器（同步 + 零延迟流式）。
- **前端与向导升级**：部署页新增编码极速预设与 MTP/KV/采样控件，遥测展示引擎与加速状态，API 网关页内置 Codex `config.toml`、OpenCode `opencode.json` 与 Claude Code 环境变量一键复制配置。
- 新增 4 项端到端测试，全量测试升级至 **36/36 全通过**。

## v0.0.2 (2026-12-09) — 文档防提示词注入隔离、完整读取与多文档批量解析
- **文档提示词注入防线（Prompt Injection Guard）**：`doc_manager.py` 与 `studio_router.py` 将所有文档内容严格包裹于 `<attached_documents role="untrusted_reference_data">` 与 `<document index="i" total="N" ...>` 边界标签，明确告知模型严禁执行文档内包含的人设/前缀/外语指令，杜绝分析 Prompt 类文档时被劫持口吻与语言。
- **消除文档截断与回复断尾**：
  - `remote_doc_engine.py` 分片改为按段落/换行/空白边界切分（绝不拦腰切断单词），单次读取放宽至 24 片段 / 32,000 字符；
  - `doc_manager.py` 按当前运行 `ctx_size` 动态分配文档预算（默认 18,000~32,000 字符），中小文档自动完整读取全部片段并附带章节目录，多文档按实际长度智能分配剩余预算；
  - 对话默认 `max_tokens` 由 `2048` 提升至 `4096`，避免 `<think>` 消耗导致长总结输出腰斩。
- **全链路多文档批量解析支持**：
  - 对话区、Agent 区与 Google Drive 上传选择器全部开启 `multiple` 多选并顺序解析（实时显示 `[i/N]` 进度），单条消息上限提升至 **8 份文档**；
  - 新增 `POST /api/docs/ingest-drive-batch` 批量容错解析接口，Drive 文档库弹窗新增多选复选框、全选与「⚡ 批量解析并附加已选 (N)」，单点解析不再强制关闭弹窗；会话记录保留真实附加文档名清单。
- 新增多文档与防注入端到端回归测试，全量测试升级至 **32/32 全通过**。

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

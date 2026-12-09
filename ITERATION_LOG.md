# Iteration Log — `colab-qwen4-gui`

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

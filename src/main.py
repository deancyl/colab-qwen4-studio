#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Colab Qwen4 Studio — Standalone Desktop WebUI, Multimodal Chat, ReAct Agent & OpenAI/Ollama API Gateway.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
import time
import traceback
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

SRC_DIR = Path(__file__).resolve().parent
BASE_DIR = SRC_DIR.parent
CONFIG_DIR = BASE_DIR / "config"
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
STATIC_DIR = SRC_DIR / "static"
CONFIG_FILE = CONFIG_DIR / "config.json"

for _d in (CONFIG_DIR, DATA_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

def _append_crash_log(title: str, tb_text: str) -> None:
    with contextlib.suppress(Exception):
        from core.storage_utils import append_bounded_log

        append_bounded_log(
            LOGS_DIR / "crash.log",
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {title}\n{tb_text}\n",
        )


if sys.stdout is None or sys.stderr is None:
    _stdio_fp = open(LOGS_DIR / "runtime_stdio.log", "a", encoding="utf-8", buffering=1)
    if sys.stdout is None:
        sys.stdout = _stdio_fp
    if sys.stderr is None:
        sys.stderr = _stdio_fp


def _sys_excepthook(exc_type, exc_val, exc_tb) -> None:
    tb_text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
    _append_crash_log("UNCAUGHT_EXCEPTION", tb_text)
    with contextlib.suppress(Exception):
        sys.__excepthook__(exc_type, exc_val, exc_tb)


def _thread_excepthook(args: Any) -> None:
    tb_text = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
    tname = getattr(getattr(args, "thread", None), "name", "unknown")
    _append_crash_log(f"THREAD_EXCEPTION ({tname})", tb_text)


sys.excepthook = _sys_excepthook
threading.excepthook = _thread_excepthook

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from core.agent_engine import AgentEngine  # noqa: E402
from core.bridge_adapter import ColabBridgeAdapter  # noqa: E402
from core.chat_store import ChatStore  # noqa: E402
from core.desktop_shell import (  # noqa: E402
    AppShellConfig,
    compute_disk_build_id,
    ensure_valid_stdio,
    launch_edge_app,
    load_shell_config,
    run_desktop_main,
)
from core.doc_manager import DocManager  # noqa: E402
from core.model_catalog import DEFAULT_LLAMA_TAG, DEFAULT_MODEL_REPO, DEFAULT_SCENARIO_ID  # noqa: E402
from core.runtime_manager import RuntimeManager  # noqa: E402
from core.upstream_client import UpstreamInferenceClient  # noqa: E402
from routers.gateway_router import create_gateway_router  # noqa: E402
from routers.studio_router import create_studio_router  # noqa: E402

SHELL_CFG = AppShellConfig(
    app_id="colab-qwen4-gui",
    app_title="Colab Qwen4 Studio",
    app_subtitle="Qwen4-35B-A3B 多模态对话 · Agent · OpenAI/Ollama 网关",
    mutex_name="Local\\ColabQwen4StudioSingleInstanceMutex",
    default_port=18795,
    tray_icon_name="ColabQwen4Studio",
)

DEFAULT_CONFIG: Dict[str, Any] = {
    "port": 18795,
    "colab_bridge_dir": "",
    "default_session_name": "qwen4-studio",
    "http_proxy": "",
    "gateway_api_key": "",
    "preferred_mode": "free",
    "active_scenario": DEFAULT_SCENARIO_ID,
    "default_gemma_variant": "gemma4_26b",
    "default_qwen4_variant": "sc117",
    "default_qwen35_variant": "qwen36_official",
    "default_long_doc_variant": "ling_mini_20",
    "default_strata_pack_tier": "auto",
    "default_qwen4_engram_precision": "default",
    "default_model_repo": DEFAULT_MODEL_REPO,
    "default_quant_free": "UD-IQ2_XXS",
    "default_quant_pro": "UD-IQ3_XXS",
    "default_ctx_free": 8192,
    "default_ctx_pro": 16384,
    "default_enable_vision_free": False,
    "default_enable_vision_pro": True,
    "default_enable_tunnel": False,
    "llama_tag": DEFAULT_LLAMA_TAG,
    "default_mtp_draft_max": 3,
    "default_mtp_model_repo": "",
    "default_mtp_model_file": "",
    "default_lora_repo": "",
    "default_lora_file": "",
    "default_kv_cache_type": "q8_0",
    "default_sampling_profile": "chat",
    "default_cache_reuse": 256,
    "default_moe_cache_enabled": False,
    "default_moe_cache_mib": 0,
    "default_moe_cache_cpu_share": 0.0,
    "default_n_parallel": 1,
    "llama_port": 8081,
    "heartbeat_interval_sec": 120,
    "pro_idle_stop_minutes": 30,
    "direct_base_url": "http://127.0.0.1:8081",
    "direct_api_key": "",
    "direct_model": "qwen4-35b-a3b",
    "drive_enabled": True,
    "drive_account": "auto",
    "drive_root_folder": "ColabQwen4Studio",
    "drive_quota_projects": {},
    "max_upload_mb": 128,
}

STARTUP_BUILD_ID = compute_disk_build_id(SRC_DIR)


_PUBLIC_GATEWAY_PATHS = frozenset({
    "/api/version",
    "/api/tags",
    "/api/show",
    "/api/ps",
    "/api/chat",
    "/api/generate",
})


def _is_public_gateway_path(path: str) -> bool:
    return path.startswith("/v1/") or path in _PUBLIC_GATEWAY_PATHS


def _make_proactor_noise_handler(orig_handler: Optional[Callable[[Any, Dict[str, Any]], None]] = None):
    """Filter benign Windows ProactorEventLoop WinError 10054 reset noise on closed client sockets."""

    def _handler(loop: Any, context: Dict[str, Any]) -> None:
        exc = context.get("exception")
        winerr = getattr(exc, "winerror", None)
        if isinstance(exc, ConnectionResetError) and winerr == 10054:
            msg = str(context.get("message") or "")
            h_repr = repr(context.get("handle") or "")
            if "_ProactorBasePipeTransport._call_connection_lost" in msg or "_ProactorBasePipeTransport._call_connection_lost" in h_repr:
                return
        if callable(orig_handler):
            orig_handler(loop, context)
        elif loop is not None and hasattr(loop, "default_exception_handler"):
            loop.default_exception_handler(context)

    return _handler


def _is_loopback_origin(origin: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(origin.strip())
    except Exception:
        return False
    host = (parsed.hostname or "").strip().lower()
    return parsed.scheme in {"http", "https"} and host in {"127.0.0.1", "localhost", "::1"}


def _is_loopback_client(request: Request) -> bool:
    client = getattr(request, "client", None)
    host = (getattr(client, "host", "") or "").strip().lower()
    return host in {"127.0.0.1", "::1", "localhost", "testclient"}


def create_app(
    *,
    config_override: Optional[Dict[str, Any]] = None,
    adapter_override: Any = None,
    upstream_override: Any = None,
    data_dir_override: Optional[Path] = None,
    config_file: Optional[Path] = None,
    runtime_state_override: Optional[Dict[str, Any]] = None,
    log_fn: Optional[Callable[[str], None]] = None,
) -> FastAPI:
    active_data_dir = Path(data_dir_override).resolve() if data_dir_override is not None else DATA_DIR
    active_data_dir.mkdir(parents=True, exist_ok=True)
    active_logs_dir = (active_data_dir / "logs") if data_dir_override is not None else LOGS_DIR
    active_logs_dir.mkdir(parents=True, exist_ok=True)
    active_cfg_file = Path(config_file) if config_file is not None else CONFIG_FILE

    cfg = load_shell_config(active_cfg_file, active_data_dir, DEFAULT_CONFIG)
    if config_override:
        cfg.update(config_override)

    adapter = adapter_override or ColabBridgeAdapter(
        base_dir=BASE_DIR,
        bridge_dir_override=str(cfg.get("colab_bridge_dir") or ""),
        http_proxy=str(cfg.get("http_proxy") or ""),
    )

    runtime_mgr = RuntimeManager(
        adapter=adapter,
        data_dir=active_data_dir,
        cfg=cfg,
        logs_dir=active_logs_dir,
    )
    upstream = upstream_override or UpstreamInferenceClient(
        runtime_mgr=runtime_mgr,
        http_proxy=str(cfg.get("http_proxy") or ""),
    )
    runtime_mgr._probe_fn = upstream.probe_http_endpoint

    doc_mgr = DocManager(
        adapter=adapter,
        runtime_mgr=runtime_mgr,
        data_dir=active_data_dir,
        cfg=cfg,
    )
    chat_store = ChatStore(active_data_dir / "chats")
    agent_engine = AgentEngine(
        upstream=upstream,
        runtime_mgr=runtime_mgr,
        sandbox_dir=active_data_dir / "agent_sandbox",
        http_proxy=str(cfg.get("http_proxy") or ""),
        doc_mgr=doc_mgr,
    )

    rt_state = runtime_state_override if runtime_state_override is not None else {
        "port": int(cfg.get("port", SHELL_CFG.default_port)),
        "url": f"http://127.0.0.1:{int(cfg.get('port', SHELL_CFG.default_port))}",
    }
    logger = log_fn or (lambda msg: print(msg, flush=True))

    @contextlib.asynccontextmanager
    async def _app_lifespan(_app: FastAPI):
        if sys.platform == "win32":
            with contextlib.suppress(RuntimeError):
                loop = asyncio.get_running_loop()
                orig = loop.get_exception_handler()
                loop.set_exception_handler(_make_proactor_noise_handler(orig))
        yield

    app = FastAPI(title=SHELL_CFG.app_title, version="1.0.0", lifespan=_app_lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def guard_internal_studio_origins(request: Request, call_next):
        path = request.url.path
        origin = (request.headers.get("origin") or "").strip()
        is_internal_api = (
            not _is_public_gateway_path(path)
            and path not in {"/", "/api/health"}
            and not path.startswith("/static/")
        )
        if is_internal_api and not _is_loopback_client(request):
            return JSONResponse(
                status_code=403,
                content={"detail": "Internal Studio management API is restricted to loopback clients."},
            )
        if origin and not _is_public_gateway_path(path) and not _is_loopback_origin(origin):
            return JSONResponse(
                status_code=403,
                content={"detail": "Cross-origin access to internal Studio management API is forbidden."},
            )
        try:
            response = await call_next(request)
        except Exception:
            _append_crash_log(
                f"HTTP_500 {request.method} {path}",
                traceback.format_exc(),
            )
            raise
        if not _is_public_gateway_path(path):
            if origin and _is_loopback_origin(origin):
                response.headers["access-control-allow-origin"] = origin
            elif "access-control-allow-origin" in response.headers:
                del response.headers["access-control-allow-origin"]
        return response

    app.state.config = cfg
    app.state.adapter = adapter
    app.state.runtime_mgr = runtime_mgr
    app.state.upstream = upstream
    app.state.chat_store = chat_store
    app.state.agent_engine = agent_engine
    app.state.doc_mgr = doc_mgr

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse, include_in_schema=False)
    def index_page():
        index_file = STATIC_DIR / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=500, detail="Frontend index.html missing")
        return HTMLResponse(
            index_file.read_text(encoding="utf-8"),
            headers={"Cache-Control": "no-store, max-age=0"},
        )

    app.include_router(
        create_gateway_router(
            runtime_mgr=runtime_mgr,
            upstream=upstream,
            agent_engine=agent_engine,
            cfg=cfg,
        )
    )
    app.include_router(
        create_studio_router(
            app_id=SHELL_CFG.app_id,
            app_title=SHELL_CFG.app_title,
            src_dir=SRC_DIR,
            data_dir=active_data_dir,
            logs_dir=active_logs_dir,
            startup_build_id=STARTUP_BUILD_ID,
            adapter=adapter,
            runtime_mgr=runtime_mgr,
            upstream=upstream,
            chat_store=chat_store,
            agent_engine=agent_engine,
            doc_mgr=doc_mgr,
            cfg=cfg,
            runtime_state=rt_state,
            on_open_gui=lambda url: launch_edge_app(
                url, app_title=SHELL_CFG.app_title, data_dir=active_data_dir, log_fn=logger
            ),
        )
    )
    return app


def main(argv: Optional[List[str]] = None) -> int:
    ensure_valid_stdio()
    return run_desktop_main(
        SHELL_CFG,
        argv=argv,
        data_dir=DATA_DIR,
        logs_dir=LOGS_DIR,
        config_file=CONFIG_FILE,
        default_config=DEFAULT_CONFIG,
        app_factory=lambda cfg, rt_state, log_fn: create_app(
            config_override=cfg,
            config_file=CONFIG_FILE,
            runtime_state_override=rt_state,
            log_fn=log_fn,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())

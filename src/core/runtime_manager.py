"""Runtime manager for Qwen4-35B-A3B across Colab Free T4, Colab Pro L4+, and Direct HTTP endpoints."""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

try:
    from .model_catalog import (
        DEFAULT_LLAMA_TAG,
        DEFAULT_LORA_REPO,
        DEFAULT_MMPROJ_FILE,
        DEFAULT_MMPROJ_REPO,
        DEFAULT_MODEL_REPO,
        DEFAULT_MTP_REPO,
        DEFAULT_UNBOUND_GGUF_REPO,
        MUSE_GLIMMER_LLAMA_TAG,
        derive_model_alias,
        detect_model_family,
        get_preset_by_repo,
        is_compatible_external_mtp,
        normalize_hf_repo_id,
        repo_has_builtin_mtp,
        resolve_quant_patterns,
    )
    from .pro_ssh_tunnel import ProSshTunnelManager
    from .remote_qwen4_worker import build_remote_worker_script
    from .storage_utils import append_bounded_log, atomic_write_json, safe_read_json
    from .upstream_client import normalize_base_url
except (ImportError, ValueError):
    from core.model_catalog import (  # type: ignore
        DEFAULT_LLAMA_TAG,
        DEFAULT_LORA_REPO,
        DEFAULT_MMPROJ_FILE,
        DEFAULT_MMPROJ_REPO,
        DEFAULT_MODEL_REPO,
        DEFAULT_MTP_REPO,
        DEFAULT_UNBOUND_GGUF_REPO,
        MUSE_GLIMMER_LLAMA_TAG,
        derive_model_alias,
        detect_model_family,
        get_preset_by_repo,
        is_compatible_external_mtp,
        normalize_hf_repo_id,
        repo_has_builtin_mtp,
        resolve_quant_patterns,
    )
    from core.pro_ssh_tunnel import ProSshTunnelManager  # type: ignore
    from core.remote_qwen4_worker import build_remote_worker_script  # type: ignore
    from core.storage_utils import append_bounded_log, atomic_write_json, safe_read_json  # type: ignore
    from core.upstream_client import normalize_base_url  # type: ignore

PRO_ALLOWED_GPUS = ("L4", "T4", "A100", "G4", "H100")
FREE_ALLOWED_GPUS = ("T4",)
ALLOWED_QUANTS = ("UD-IQ2_XS", "UD-IQ2_XXS", "UD-IQ3_S", "UD-IQ3_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "UD-Q4_K_XL", "Q4_K_M")
_LLAMA_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")
_MTP_FILE_RE = re.compile(r"^[A-Za-z0-9._/-]{1,180}\.gguf$", re.IGNORECASE)
_TRANSIENT_SSL_TOKENS = (
    "unexpected_eof_while_reading",
    "eof occurred in violation of protocol",
    "ssleoferror",
    "sslerror",
    "ssl handshake",
    "remotedisconnected",
    "connectionreseterror",
    "connection aborted",
    "connection broken",
    "connection was lost",
    "connection is already closed",
    "max retries exceeded",
    "winerror 10054",
    "read timed out",
    "connect timed out",
)


def _is_transient_ssl_error(exc_or_text: Any) -> bool:
    """Detect transient TLS EOF / proxy drop / socket reset errors safe to retry on an allocated GPU."""
    low = f"{type(exc_or_text).__name__}: {exc_or_text}".lower() if isinstance(exc_or_text, BaseException) else str(exc_or_text or "").lower()
    return any(tok in low for tok in _TRANSIENT_SSL_TOKENS)


_DETERMINISTIC_REMOTE_ERR_TOKENS = (
    "run config needs",
    "nameerror",
    "is not defined",
    "syntaxerror",
    "indentationerror",
    "typeerror",
    "attributeerror",
    "code=2",
    "exit 2",
    "unrecognized arguments",
    "invalid choice",
    "未找到匹配的 gguf",
    "不支持的",
    "非法",
)


def _is_deterministic_remote_error(err_text: Any) -> bool:
    """Identify deterministic config/script/CLI errors that should fail fast instead of burning all Free accounts."""
    low = str(err_text or "").strip().lower()
    if not low:
        return False
    if _is_transient_ssl_error(low):
        return False
    if any(tok in low for tok in ("deploy_timeout", "no_gpu", "connection", "timeout", "timed out", "quota", "429", "503", "502")):
        return False
    return any(tok in low for tok in _DETERMINISTIC_REMOTE_ERR_TOKENS)


def _classify_create_runtime_error(err_text: Any) -> tuple[str, str]:
    """Classify Colab runtime provisioning errors for smart multi-account routing & stockout queueing."""
    low = str(err_text or "").strip().lower()
    if not low:
        return "other", "申请失败（未知错误）"
    if "already exists" in low or "同名会话" in low:
        return "already_exists", "存在同名在线会话"
    if any(tok in low for tok in (
        "too_many_active_runtimes", "too many active", "too many sessions",
        "活跃运行时", "会话数已达上限", "http 412", "status 412", "412 ",
    )):
        return "too_many_active", "活跃运行时已达上限（请释放闲置会话或换号）"
    if any(tok in low for tok in (
        "unauthenticated", "invalid_grant", "token expired", "unauthorized",
        "access_token_scope_insufficient", "service_disabled", "401", "登录状态失效", "授权失效",
    )):
        return "quota_or_auth", "账号登录/授权已失效（请重新绑定登录）"
    if any(tok in low for tok in ("denylisted", "permission_denied", "403", "被限制使用")):
        return "quota_or_auth", "账号权限受限或被风控限制"
    if any(tok in low for tok in (
        "quota_exceeded", "usage_time", "usage limit", "usage limits",
        "cannot currently connect to a gpu due to usage", "compute units", "额度已用完", "额度不足", "配额",
    )):
        return "quota_or_auth", "该账号 GPU 使用额度已耗尽"
    if any(tok in low for tok in (
        "no_runtimes", "resource_exhausted", "no backend", "no gpu", "no_gpu",
        "out of stock", "temporarily unavailable", "unavailable", "failed_precondition",
        "capacity", "503", "502", "504", "429", "too many requests",
        "deadline_exceeded", "timed out", "timeout", "没货", "无可用",
    )):
        return "transient_stock", "当前显卡暂时无空闲库存或触发限流"
    return "other", "申请失败（请查看日志详情）"


_STAGE_PLAIN_MAP = {
    "idle": "待机中（尚未连接推理引擎）",
    "provisioning": "正在向 Google Colab 申请 GPU 算力节点...",
    "uploading": "正在上传远端部署器到云端容器...",
    "booting": "正在启动远端部署器...",
    "downloading_engine": "正在下载免编译 llama.cpp (CUDA 12.8) 推理引擎...",
    "downloading_model": "正在拉取量化模型权重（首次约需 2~5 分钟）...",
    "starting_server": "正在启动 llama-server 并启用 Engram CPU 卸载...",
    "loading_model": "正在将骨干参数载入显存、Engram 表映射至内存/磁盘...",
    "warming_up": "正在执行 1-token 内存热身（加速首轮对话）...",
    "starting_tunnel": "正在建立加密流式隧道以连接本地网关...",
    "ready": "推理服务在线就绪（可对话 / Agent / 外部 API 接入）",
    "conflict_412": "检测到外部 Colab 运行时占用（HTTP 412，等待确认接管）",
    "stopping": "正在释放云端算力节点...",
    "failed": "部署或连接失败（请展开日志排查）",
}


_STAGE_OVERALL_PROGRESS = {
    "provisioning": (4.0, "申请云端算力"),
    "uploading": (8.0, "上传部署脚本"),
    "booting": (10.0, "启动远端部署器"),
    "downloading_engine": (13.0, "准备推理引擎"),
    "downloading_model": (20.0, "下载模型权重"),
    "starting_server": (62.0, "启动推理服务"),
    "loading_model": (72.0, "装载显存与 mmap"),
    "warming_up": (86.0, "内存热身"),
    "starting_tunnel": (95.0, "建立流式隧道"),
    "ready": (100.0, "服务就绪"),
}


class RuntimeManager:
    """Manages Colab Free/Pro deployment, keep-alive heartbeats, Pro idle auto-stop, and Direct endpoints."""

    def __init__(
        self,
        *,
        adapter: Any,
        data_dir: Path,
        cfg: Dict[str, Any],
        probe_fn: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        logs_dir: Optional[Path] = None,
    ) -> None:
        self.adapter = adapter
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir = Path(logs_dir).resolve() if logs_dir is not None else (self.data_dir / "logs")
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.deploy_log_file = self.logs_dir / "runtime_deploy.log"
        self.state_file = self.data_dir / "runtime_state.json"
        self.pending_pro_file = self.data_dir / "pending_pro_sessions.json"
        self.cfg = cfg
        self._probe_fn = probe_fn

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._deploy_cancel_event = threading.Event()
        self._retry_now_event = threading.Event()
        self._deploy_gen = 0
        self._deploy_thread: Optional[threading.Thread] = None
        self._allocated_runtime: Optional[tuple[str, str]] = None
        self._reusing_runtime: Optional[tuple[str, str]] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._hb_consecutive_failures = 0
        self._hb_next_retry_at = 0.0
        self._relay_inflight = 0
        self._account_cooldowns: Dict[str, Dict[str, Any]] = {}
        self._pro_session_epochs: Dict[str, int] = {}
        self._touched_pro_sessions: List[Dict[str, Any]] = self._load_pending_pro_sessions()
        self._queue_waiting = False
        self._logs: List[Dict[str, Any]] = []
        self._log_seq = 0

        self._state: Dict[str, Any] = {
            "mode": str(cfg.get("preferred_mode") or "free"),  # free | pro | direct
            "stage": "idle",
            "ready": False,
            "message": "尚未启动或连接模型服务",
            "account": "",
            "tier": "",
            "session_name": str(cfg.get("default_session_name") or "qwen4-studio"),
            "gpu": "T4",
            "high_mem": False,
            "quant": str(cfg.get("default_quant_free") or "UD-IQ2_XXS"),
            "ctx_size": int(cfg.get("default_ctx_free") or 8192),
            "enable_vision": False,
            "enable_tunnel": bool(cfg.get("default_enable_tunnel", False)),
            "scenario_id": str(cfg.get("active_scenario") or ""),
            "model_family": detect_model_family(str(cfg.get("default_model_repo") or DEFAULT_MODEL_REPO)),
            "llama_tag": str(cfg.get("llama_tag") or DEFAULT_LLAMA_TAG),
            "mtp_enabled": False,
            "mtp_mode": "off",
            "mtp_draft_max": int(cfg.get("default_mtp_draft_max") if cfg.get("default_mtp_draft_max") is not None else 3),
            "mtp_model_repo": str(cfg.get("default_mtp_model_repo") or ""),
            "mtp_model_file": str(cfg.get("default_mtp_model_file") or ""),
            "lora_repo": str(cfg.get("default_lora_repo") or ""),
            "lora_file": str(cfg.get("default_lora_file") or ""),
            "lora_scale": 1.0,
            "kv_cache_type": str(cfg.get("default_kv_cache_type") or "q8_0"),
            "sampling_profile": str(cfg.get("default_sampling_profile") or "chat"),
            "cache_ram_mb": 2048,
            "cache_reuse": int(cfg.get("default_cache_reuse") if cfg.get("default_cache_reuse") is not None else 256),
            "cache_reuse_active": 0,
            "moe_cache_enabled": bool(cfg.get("default_moe_cache_enabled", False)),
            "moe_cache_mib": int(cfg.get("default_moe_cache_mib") or 0),
            "moe_cache_cpu_share": float(cfg.get("default_moe_cache_cpu_share") or 0.0),
            "moe_cache_note": "",
            "n_parallel": int(cfg.get("default_n_parallel") or 1),
            "coding_mode": False,
            "engine": "llama.cpp",
            "strata_format": "auto",
            "strata_ple_mode": "mmap",
            "strata_drafting": "off",
            "strata_mtp_spec": 2,
            "strata_mode": "",
            "strata_build": "",
            "strata_fallback_warning": "",
            "enable_pro_ssh_tunnel": False,
            "transport": "",  # direct | tunnel | pro_ssh | kernel_relay
            "base_url": "",
            "api_key": "",
            "model_repo": str(cfg.get("default_model_repo") or DEFAULT_MODEL_REPO),
            "model": "qwen4-35b-a3b",
            "upstream_model_override": "",
            "llama_port": int(cfg.get("llama_port") or 8081),
            "gpu_name": "",
            "vram_used_mb": 0,
            "vram_total_mb": 0,
            "ram_used_gb": 0.0,
            "ram_total_gb": 0.0,
            "pro_idle_stop_minutes": int(cfg.get("pro_idle_stop_minutes") or 30),
            "last_activity_at": time.time(),
            "last_heartbeat_at": 0.0,
            "deploy_started_at": 0.0,
            "deploy_progress": {},
            "acquire_strategy": str(cfg.get("acquire_strategy") or "sequential"),
            "conflict_412_accounts": [],
            "queue_waiting": False,
            "error": "",
        }
        self._restore_persisted_direct()
        self._pro_ssh_tunnel = ProSshTunnelManager()
        if self._touched_pro_sessions:
            rem_desc = ", ".join(
                f"{s.get('account')}/{s.get('session_name')}"
                for s in self._touched_pro_sessions
                if isinstance(s, dict) and s.get("account")
            )
            if rem_desc:
                self.append_log(
                    f"检测到上次异常退出残留的 Pro 会话记录（{rem_desc}），如仍在线请点击「释放全部运行时」避免 CCU 空耗。",
                    f"RESIDUAL_PENDING_PRO_SESSIONS: {rem_desc}",
                    level="warn",
                )

    def _restore_persisted_direct(self) -> None:
        saved = safe_read_json(self.state_file)
        if not isinstance(saved, dict):
            return
        if saved.get("mode") == "direct" and saved.get("base_url"):
            self._state.update({
                "mode": "direct",
                "base_url": str(saved.get("base_url") or ""),
                "api_key": str(saved.get("api_key") or ""),
                "model": str(saved.get("model") or "qwen4-35b-a3b"),
                "enable_vision": bool(saved.get("enable_vision", True)),
            })

    def _persist_state(self) -> None:
        with self._lock:
            snapshot = {
                "mode": self._state["mode"],
                "base_url": self._state["base_url"],
                "api_key": self._state["api_key"] if self._state["mode"] == "direct" else "",
                "model": self._state["model"],
                "enable_vision": self._state["enable_vision"],
                "updated_at": time.time(),
            }
        with contextlib.suppress(Exception):
            atomic_write_json(self.state_file, snapshot)

    def append_log(self, plain_msg: str, raw_msg: str = "", level: str = "info") -> None:
        ts_short = time.strftime("%H:%M:%S")
        ts_full = time.strftime("%Y-%m-%d %H:%M:%S")
        raw_text = raw_msg or plain_msg
        with self._lock:
            self._log_seq += 1
            self._logs.append({
                "seq": self._log_seq,
                "ts": ts_short,
                "level": level,
                "plain": plain_msg,
                "raw": raw_text,
            })
            if len(self._logs) > 400:
                self._logs = self._logs[-400:]
            with contextlib.suppress(OSError):
                entry_line = f"[{ts_full}] [{level.upper()}] {plain_msg}"
                if raw_text != plain_msg:
                    entry_line += f" | RAW: {raw_text}"
                append_bounded_log(self.deploy_log_file, entry_line + "\n")

    def get_logs(self, since_seq: int = 0) -> Dict[str, Any]:
        with self._lock:
            items = [entry for entry in self._logs if entry["seq"] > since_seq]
            return {"ok": True, "last_seq": self._log_seq, "logs": items}

    def mark_activity(self) -> None:
        with self._lock:
            self._state["last_activity_at"] = time.time()

    @contextlib.contextmanager
    def relay_busy(self):
        with self._lock:
            self._relay_inflight += 1
            self._state["last_activity_at"] = time.time()
        try:
            yield
        finally:
            with self._lock:
                self._relay_inflight = max(0, self._relay_inflight - 1)
                self._state["last_activity_at"] = time.time()
                self._state["last_heartbeat_at"] = time.time()

    def is_relay_busy(self) -> bool:
        with self._lock:
            return self._relay_inflight > 0

    def _mark_account_cooldown(self, account: str, category: str, reason: str, ttl_sec: float = 600.0) -> None:
        if not account or ttl_sec <= 0:
            return
        with self._lock:
            self._account_cooldowns[account] = {
                "category": category,
                "reason": reason,
                "until": time.time() + float(ttl_sec),
            }

    def _clear_account_cooldown(self, account: str) -> None:
        if not account:
            return
        with self._lock:
            self._account_cooldowns.pop(account, None)

    def _get_active_cooldowns(self) -> Dict[str, Dict[str, Any]]:
        now_ts = time.time()
        active: Dict[str, Dict[str, Any]] = {}
        with self._lock:
            expired = [k for k, v in self._account_cooldowns.items() if float(v.get("until") or 0.0) <= now_ts]
            for k in expired:
                self._account_cooldowns.pop(k, None)
            for k, v in self._account_cooldowns.items():
                active[k] = {
                    "category": str(v.get("category") or ""),
                    "reason": str(v.get("reason") or ""),
                    "remaining_sec": max(1, int(float(v.get("until") or 0.0) - now_ts)),
                }
        return active

    def _sort_accounts_by_cooldown(self, accounts: List[str]) -> List[str]:
        active = self._get_active_cooldowns()
        if not active or len(accounts) <= 1:
            return list(accounts)
        healthy = [a for a in accounts if a not in active]
        cooled = [a for a in accounts if a in active]
        return healthy + cooled if healthy else list(accounts)

    def _load_pending_pro_sessions(self) -> List[Dict[str, Any]]:
        data = safe_read_json(self.pending_pro_file)
        items = data.get("sessions") if isinstance(data, dict) else []
        return items if isinstance(items, list) else []

    def _persist_pending_pro_sessions(self) -> None:
        with self._lock:
            snapshot = list(self._touched_pro_sessions)
        with contextlib.suppress(Exception):
            atomic_write_json(self.pending_pro_file, {"sessions": snapshot, "ts": time.time()})

    def _register_pending_pro(self, account: str, session_name: str, gpu: str) -> None:
        if not account:
            return
        with self._lock:
            self._touched_pro_sessions = [
                s for s in self._touched_pro_sessions
                if not (s.get("account") == account and s.get("session_name") == session_name)
            ]
            self._touched_pro_sessions.append({
                "account": account,
                "session_name": session_name,
                "gpu": gpu,
                "pending": True,
                "ts": time.time(),
            })
        self._persist_pending_pro_sessions()

    def _mark_pro_active(self, account: str, session_name: str) -> None:
        if not account:
            return
        with self._lock:
            for s in self._touched_pro_sessions:
                if s.get("account") == account and s.get("session_name") == session_name:
                    s["pending"] = False
        self._persist_pending_pro_sessions()

    def _clear_pending_pro(self, account: str, session_name: str = "") -> None:
        if not account:
            return
        with self._lock:
            self._touched_pro_sessions = [
                s for s in self._touched_pro_sessions
                if not (s.get("account") == account and (not session_name or s.get("session_name") == session_name))
            ]
        self._persist_pending_pro_sessions()

    def clear_all_pending_pro(self) -> None:
        with self._lock:
            self._touched_pro_sessions = []
        self._persist_pending_pro_sessions()

    def _effective_session_name(self, account: str, base_session: str, is_pro: bool) -> str:
        if not is_pro:
            return base_session
        with self._lock:
            ep = int(self._pro_session_epochs.get(account, 0))
        return base_session if ep <= 0 else f"{base_session}-e{ep}"

    def _bump_pro_session_epoch(self, account: str) -> None:
        if not account:
            return
        with self._lock:
            self._pro_session_epochs[account] = int(self._pro_session_epochs.get(account, 0)) + 1

    def trigger_retry_now(self) -> bool:
        """Immediately wake up a stockout queue wait loop."""
        with self._lock:
            waiting = bool(self._queue_waiting)
        if waiting:
            self._retry_now_event.set()
            self.append_log("收到手动「立即重问」指令，马上发起下一轮 GPU 申请...")
            return True
        return False

    def get_public_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        # Never leak secret upstream bearer key in general status responses
        st["has_api_key"] = bool(st.pop("api_key", ""))
        st["account_cooldowns"] = self._get_active_cooldowns()
        st["plain_stage"] = _STAGE_PLAIN_MAP.get(st["stage"], st["stage"])
        idle_sec = max(0.0, time.time() - float(st.get("last_activity_at") or time.time()))
        st["idle_seconds"] = int(idle_sec)
        deploy_started = float(st.get("deploy_started_at") or 0.0)
        is_deploying = st["stage"] in _STAGE_OVERALL_PROGRESS and st["stage"] != "ready"
        st["deploy_elapsed_sec"] = max(0, int(time.time() - deploy_started)) if (is_deploying and deploy_started > 0.0) else 0
        raw_prog = st.get("deploy_progress") if isinstance(st.get("deploy_progress"), dict) else {}
        if is_deploying and not raw_prog:
            ov, lbl = _STAGE_OVERALL_PROGRESS.get(st["stage"], (0.0, st["plain_stage"]))
            st["deploy_progress"] = {"phase": st["stage"], "phase_label": lbl, "overall_percent": ov}
        else:
            st["deploy_progress"] = dict(raw_prog)
        if st["mode"] == "pro" and st["ready"] and int(st.get("pro_idle_stop_minutes") or 0) > 0:
            limit_sec = int(st["pro_idle_stop_minutes"]) * 60
            st["pro_auto_stop_remaining_sec"] = max(0, int(limit_sec - idle_sec))
        else:
            st["pro_auto_stop_remaining_sec"] = None
        return st

    def get_active_upstream(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "ready": bool(self._state["ready"]),
                "mode": self._state["mode"],
                "transport": self._state["transport"],
                "base_url": self._state["base_url"],
                "api_key": self._state["api_key"],
                "model": self._state["model"],
                "upstream_model_override": self._state["upstream_model_override"],
                "account": self._state["account"],
                "session_name": self._state["session_name"],
                "llama_port": self._state["llama_port"],
                "enable_vision": self._state["enable_vision"],
                "ctx_size": self._state["ctx_size"],
                "quant": self._state["quant"],
                "deploy_gen": self._deploy_gen,
            }

    def connect_direct(
        self,
        *,
        base_url: str,
        api_key: str = "",
        model: str = "qwen4-35b-a3b",
        enable_vision: bool = True,
        skip_probe: bool = False,
    ) -> Dict[str, Any]:
        root = normalize_base_url(base_url)
        if not root or not (root.startswith("http://") or root.startswith("https://")):
            raise ValueError("直连地址必须以 http:// 或 https:// 开头")

        probe_info: Dict[str, Any] = {"ok": True, "models": [model]}
        if not skip_probe and callable(self._probe_fn):
            probe_info = self._probe_fn(root, api_key)
            if not probe_info.get("ok"):
                err = str(probe_info.get("error") or "无法连接到目标端点")
                self.append_log(f"直连端点检测失败: {err}", f"DIRECT PROBE FAILED {root}: {err}", level="error")
                raise RuntimeError(err)

        detected_models = probe_info.get("models") or []
        chosen_model = (model or "").strip() or (detected_models[0] if detected_models else "qwen4-35b-a3b")

        # Release any previously active Colab runtime so switching to Direct never leaks a Pro/Free GPU
        prev_colab_mode = ""
        prev_account = ""
        prev_session = ""
        with self._lock:
            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            if self._state["mode"] in {"free", "pro"} and self._state["account"] and (
                self._state["ready"] or self._state["stage"] not in {"idle", "failed"}
            ):
                prev_colab_mode = self._state["mode"]
                prev_account = self._state["account"]
                prev_session = self._state["session_name"]
            self._allocated_runtime = None
        if prev_account:
            self.append_log(
                f"切换至直连模式，自动释放原 {prev_colab_mode.upper()} 节点 [{prev_account}]...",
                level="warn",
            )
            if callable(getattr(self.adapter, "close_stream_daemon", None)):
                with contextlib.suppress(Exception):
                    self.adapter.close_stream_daemon()
            with contextlib.suppress(Exception):
                self.adapter.stop_runtime(account=prev_account, session_name=prev_session, stop_all_for_account=False)

        with self._lock:
            self._state.update({
                "mode": "direct",
                "stage": "ready",
                "ready": True,
                "message": f"已直连外部推理服务：{root}",
                "account": "",
                "tier": "direct",
                "transport": "direct",
                "base_url": root,
                "api_key": (api_key or "").strip(),
                "model": chosen_model,
                "upstream_model_override": chosen_model,
                "enable_vision": bool(enable_vision),
                "mtp_enabled": False,
                "mtp_mode": "external_endpoint",
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_note": "",
                "cache_reuse_active": 0,
                "n_parallel": 1,
                "gpu_name": "External / Local Endpoint",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "deploy_started_at": 0.0,
                "deploy_progress": {},
                "last_activity_at": time.time(),
                "error": "",
            })
        self._persist_state()
        self.append_log(f"已连接外部/本地推理端点 {root}（模型: {chosen_model}）", f"DIRECT CONNECTED {root} models={detected_models}")
        return {"ok": True, "status": self.get_public_status(), "detected_models": detected_models}

    def validate_deploy_request(self, payload: Dict[str, Any], accounts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        mode = str(payload.get("mode") or "free").strip().lower()
        if mode not in {"free", "pro"}:
            raise ValueError("Colab 部署模式仅支持 'free' 或 'pro'")

        requested_accounts = payload.get("accounts")
        if isinstance(requested_accounts, str):
            requested_accounts = [requested_accounts]
        selected_names = [str(a).strip() for a in (requested_accounts or []) if str(a).strip()]
        if not selected_names and payload.get("account"):
            selected_names = [str(payload["account"]).strip()]

        tier_map: Dict[str, str] = {}
        for acc in (accounts or []):
            if isinstance(acc, dict):
                nm = str(acc.get("account") or acc.get("name") or "").strip()
                if nm:
                    tier_map[nm] = str(acc.get("tier") or "free").lower()

        if tier_map:
            if not selected_names:
                selected_names = [nm for nm, t in tier_map.items() if t == mode]
            for nm in selected_names:
                acc_tier = tier_map.get(nm)
                if acc_tier is None:
                    raise ValueError(f"账号 '{nm}' 不在当前已绑定列表中")
                if mode == "free" and acc_tier != "free":
                    raise ValueError(f"免费模式严禁使用 Pro 账号 '{nm}'（防误扣 CCU）")
                if mode == "pro" and acc_tier != "pro":
                    raise ValueError(f"Pro 付费模式请选择 Pro 账号，'{nm}' 为 Free 账号")

        if not selected_names:
            raise ValueError(f"请至少选择一个 {'Free' if mode == 'free' else 'Pro'} 账号再部署")

        raw_repo = str(payload.get("model_repo") or self.cfg.get("default_model_repo") or DEFAULT_MODEL_REPO).strip()
        model_repo = normalize_hf_repo_id(raw_repo)
        preset = get_preset_by_repo(model_repo)
        model_alias = str(payload.get("model_alias") or "").strip() or derive_model_alias(model_repo)

        coding_mode = bool(payload.get("coding_mode", False))
        model_family = str(payload.get("model_family") or "").strip().lower() or detect_model_family(model_repo)
        is_qwen4 = bool(payload.get("is_qwen4", model_family == "qwen4"))
        if is_qwen4 and model_family != "qwen4":
            model_family = "qwen4"
        default_builtin_mtp = bool(
            preset.get("builtin_mtp")
            if (preset and preset.get("builtin_mtp") is not None)
            else (is_qwen4 or repo_has_builtin_mtp(model_repo))
        )
        builtin_mtp = bool(payload.get("builtin_mtp", default_builtin_mtp))
        scenario_id = str(payload.get("scenario_id") or "").strip().lower()
        gemma_variant = str(payload.get("gemma_variant") or "").strip().lower()
        qwen35_variant = str(payload.get("qwen35_variant") or "").strip().lower()
        long_doc_variant = str(payload.get("long_doc_variant") or "").strip().lower()
        enable_eagle3 = bool(payload.get("enable_eagle3", False))
        enable_dflash = bool(payload.get("enable_dflash", False))
        raw_spec_type = str(payload.get("spec_type") or "").strip().lower()
        raw_mtp_file_hint = str(payload.get("mtp_model_file") or "").strip().lower()
        if raw_spec_type in {"draft-mtp", "draft-eagle3", "draft-dspark", "draft-dflash", "draft-dflash2", "ngram-simple", "ngram-mod"}:
            spec_type = raw_spec_type
        elif enable_dflash or "dflash" in raw_mtp_file_hint:
            spec_type = "draft-dflash2" if model_family == "muse_glimmer" else "draft-dflash"
        elif enable_eagle3:
            spec_type = "draft-eagle3"
        elif "dspark" in raw_mtp_file_hint or (preset and str(preset.get("default_spec_type") or "").strip().lower() == "draft-dspark"):
            spec_type = "draft-dspark"
        elif preset and str(preset.get("default_spec_type") or "").strip().lower() in {"ngram-simple", "ngram-mod"}:
            spec_type = str(preset.get("default_spec_type") or "").strip().lower()
        else:
            spec_type = "draft-mtp"

        def _opt_int(raw_val: Any, default_val: int) -> int:
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                return int(default_val)
            return int(raw_val)

        def _opt_float(raw_val: Any, default_val: float) -> float:
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                return float(default_val)
            return float(raw_val)

        if mode == "free":
            gpu = "T4"
            high_mem = False
            default_q = (preset["default_quant_free"] if preset else str(self.cfg.get("default_quant_free") or "UD-IQ2_XXS"))
            quant = str(payload.get("quant") or default_q).strip()
            default_ctx = 32768 if (coding_mode or model_family == "minicpm5") else int(self.cfg.get("default_ctx_free") or 8192)
            ctx_size = _opt_int(payload.get("ctx_size"), default_ctx)
            def_vis = False if (coding_mode or model_family == "minicpm5") else bool(self.cfg.get("default_enable_vision_free", False))
            enable_vision = False if model_family == "minicpm5" else bool(payload.get("enable_vision", def_vis))
            default_kv = "q8_0" if model_family == "minicpm5" else ("k8v4" if coding_mode else str(self.cfg.get("default_kv_cache_type") or "q8_0"))
            default_cache_ram = 2048
        else:
            gpu = str(payload.get("gpu") or "L4").strip().upper()
            if gpu not in PRO_ALLOWED_GPUS:
                raise ValueError(f"不支持的 Pro GPU 类型: {gpu}")
            high_mem = bool(payload.get("high_mem", True))
            default_q = (preset["default_quant_pro"] if preset else str(self.cfg.get("default_quant_pro") or "UD-IQ3_XXS"))
            quant = str(payload.get("quant") or default_q).strip()
            default_ctx = 65536 if coding_mode else int(self.cfg.get("default_ctx_pro") or 16384)
            ctx_size = _opt_int(payload.get("ctx_size"), default_ctx)
            def_vis = False if coding_mode else bool(self.cfg.get("default_enable_vision_pro", True))
            enable_vision = bool(payload.get("enable_vision", def_vis))
            default_kv = str(self.cfg.get("default_kv_cache_type") or "q8_0")
            default_cache_ram = 12288 if high_mem else 4096

        if not quant or len(quant) > 120 or any(ch in quant for ch in ("\n", "\r", "..", ";", "|", "&")):
            raise ValueError(f"不支持的量化档位: {quant}")
        q_low = quant.lower()
        if q_low in {"mtp", "dspark", "dflash"} or q_low.startswith(("mtp/", "mtp-", "dspark/", "dspark-", "dflash/", "dflash-", "eagle3-")) or "-dflash-" in q_low:
            raise ValueError("MTP/DSpark/DFlash/EAGLE-3 为独立投机预测草稿头，不能直接作为主模型权重部署，请选择正式量化档位（如 UD-IQ2_XXS / UD-Q3_K_XL）")
        ctx_size = max(2048, min(ctx_size, 131072))

        kv_cache_type = str(payload.get("kv_cache_type") or default_kv).strip().lower()
        if kv_cache_type not in {"q8_0", "k8v4", "q4_0", "f16"}:
            raise ValueError(f"不支持的 KV Cache 量化类型: {kv_cache_type}")

        default_sampling = "coding" if coding_mode else str(self.cfg.get("default_sampling_profile") or "chat")
        sampling_profile = str(payload.get("sampling_profile") or default_sampling).strip().lower()
        if sampling_profile not in {"chat", "coding"}:
            raise ValueError(f"不支持的采样模式: {sampling_profile}")

        if preset and preset.get("default_mtp_draft_max") is not None:
            default_mtp = int(preset["default_mtp_draft_max"])
        elif builtin_mtp:
            default_mtp = int(self.cfg.get("default_mtp_draft_max") if self.cfg.get("default_mtp_draft_max") is not None else 3)
        elif model_family == "gemma4":
            default_mtp = 4
        else:
            default_mtp = 0
        mtp_max_cap = 64 if spec_type in {"ngram-simple", "ngram-mod"} else (15 if spec_type == "draft-dflash2" else (8 if spec_type in {"draft-dspark", "draft-dflash"} else 4))
        mtp_draft_max = max(0, min(_opt_int(payload.get("mtp_draft_max"), default_mtp), mtp_max_cap))

        raw_mtp_file = payload.get("mtp_model_file")
        mtp_auto_corrected = False
        if raw_mtp_file is None or (isinstance(raw_mtp_file, str) and not raw_mtp_file.strip()):
            auto_mtp_file = ""
            if mtp_draft_max > 0 and preset and (not builtin_mtp):
                auto_mtp_file = str(
                    preset.get("default_mtp_file_pro" if mode == "pro" else "default_mtp_file_free") or ""
                ).strip()
            mtp_model_file = auto_mtp_file
        else:
            mtp_model_file = str(raw_mtp_file).strip().replace("\\", "/")
            if mtp_model_file and not is_compatible_external_mtp(model_repo, model_family, mtp_model_file):
                if mtp_draft_max > 0 and preset and (not builtin_mtp):
                    mtp_model_file = str(
                        preset.get("default_mtp_file_pro" if mode == "pro" else "default_mtp_file_free") or ""
                    ).strip()
                    mtp_auto_corrected = True
                else:
                    mtp_model_file = ""
        if mtp_model_file and ("dspark" in mtp_model_file.lower()):
            spec_type = "draft-dspark"
            dspark_default_n = default_mtp if default_mtp > 0 else (2 if payload.get("mtp_draft_max") is None else 0)
            mtp_draft_max = max(0, min(_opt_int(payload.get("mtp_draft_max"), dspark_default_n), 7))
        elif mtp_model_file and ("dflash" in mtp_model_file.lower()):
            if model_family == "muse_glimmer":
                spec_type = "draft-dflash2"
                mtp_draft_max = max(0, min(_opt_int(payload.get("mtp_draft_max"), default_mtp or (15 if mode == "pro" else 7)), 15))
            else:
                spec_type = "draft-dflash"
                mtp_draft_max = max(0, min(_opt_int(payload.get("mtp_draft_max"), default_mtp or 7), 8))
        mtp_model_repo = ""
        if mtp_model_file:
            if ".." in mtp_model_file or mtp_model_file.startswith("/") or not _MTP_FILE_RE.fullmatch(mtp_model_file):
                raise ValueError(f"非法的外挂 MTP 模型文件路径: {mtp_model_file}")
            default_mtp_repo_for_model = (
                str(preset.get("default_mtp_repo_pro") or preset.get("default_mtp_repo") or "").strip()
                if (mode == "pro" and preset and (preset.get("default_mtp_repo_pro") or preset.get("default_mtp_repo")))
                else (
                    str(preset.get("default_mtp_repo") or "").strip()
                    if (preset and preset.get("default_mtp_repo"))
                    else (model_repo if (not is_qwen4) else DEFAULT_MTP_REPO)
                )
            )
            raw_mtp_repo = (
                default_mtp_repo_for_model
                if mtp_auto_corrected
                else str(payload.get("mtp_model_repo") or default_mtp_repo_for_model).strip()
            )
            mtp_model_repo = normalize_hf_repo_id(raw_mtp_repo)

        lora_file = str(payload.get("lora_file") or "").strip().replace("\\", "/")
        if lora_file and (not is_qwen4) and ("qwen4" in lora_file.lower() or "heretic" in lora_file.lower()):
            lora_file = ""
        lora_repo = ""
        lora_scale = max(0.1, min(_opt_float(payload.get("lora_scale"), 1.0), 2.0))
        if lora_file:
            if ".." in lora_file or lora_file.startswith("/") or not _MTP_FILE_RE.fullmatch(lora_file):
                raise ValueError(f"非法的 LoRA 补丁文件路径: {lora_file}")
            raw_lora_repo = str(payload.get("lora_repo") or DEFAULT_LORA_REPO).strip()
            lora_repo = normalize_hf_repo_id(raw_lora_repo)

        cache_ram_mb = max(0, min(_opt_int(payload.get("cache_ram_mb"), default_cache_ram), 4096 if mode == "free" else 24576))
        default_cache_reuse = int(self.cfg.get("default_cache_reuse") if self.cfg.get("default_cache_reuse") is not None else 256)
        cache_reuse = max(0, min(_opt_int(payload.get("cache_reuse"), default_cache_reuse), 2048))

        n_parallel = _opt_int(payload.get("n_parallel"), 1)
        if mode == "free" and n_parallel > 1:
            raise ValueError("Free T4 16GB 仅支持单并发槽位 (-np 1)，如需多并发请切换 Pro 模式")
        if n_parallel < 1 or n_parallel > 4:
            raise ValueError("并发槽位 (-np) 仅支持 1 ~ 4")

        moe_cache_enabled = bool(payload.get("moe_cache_enabled", False))
        moe_cache_mib = _opt_int(payload.get("moe_cache_mib"), 0)
        if moe_cache_mib < 0 or (0 < moe_cache_mib < 1024) or moe_cache_mib > 65536:
            raise ValueError("动态 MoE 专家缓存预算 (--moe-cache-mib) 须为 0（自动）或 1024 ~ 65536 MiB")
        moe_cache_cpu_share = max(0.0, min(_opt_float(payload.get("moe_cache_cpu_share"), 0.0), 1.0))

        raw_llama_tag = str(payload.get("llama_tag") or "").strip()
        cfg_llama_tag = str(self.cfg.get("llama_tag") or DEFAULT_LLAMA_TAG).strip()
        if model_family == "muse_glimmer" and raw_llama_tag in {"", DEFAULT_LLAMA_TAG}:
            llama_tag = MUSE_GLIMMER_LLAMA_TAG
        else:
            llama_tag = raw_llama_tag or cfg_llama_tag or DEFAULT_LLAMA_TAG
        if not _LLAMA_TAG_RE.fullmatch(llama_tag):
            raise ValueError(f"非法的 llama.cpp 版本标签: {llama_tag}")

        raw_engine = str(payload.get("engine") or "llama.cpp").strip().lower()
        if raw_engine not in {"llama.cpp", "strata"}:
            raise ValueError(f"不支持的推理引擎: {raw_engine}")
        # Strata 官方仅支持 Qwen4 家族（不支持 Gemma 4）；Free T4 与 Pro 均按模型家族硬门禁放行
        engine = "strata" if (raw_engine == "strata" and model_family == "qwen4") else "llama.cpp"
        qwen4_variant = str(payload.get("qwen4_variant") or "").strip().lower()
        raw_strata_format = str(payload.get("strata_format") or "auto").strip().lower()
        if raw_strata_format not in {"auto", "native_strata", "gguf"}:
            raise ValueError(f"不支持的 Strata 权重格式模式: {raw_strata_format}")
        if engine == "strata":
            if raw_strata_format in {"native_strata", "gguf"}:
                strata_format = raw_strata_format
            else:
                is_native_strata_qwen4 = (
                    qwen4_variant in {"official", "unbound"}
                    or model_repo.lower() in {DEFAULT_MODEL_REPO.lower(), DEFAULT_UNBOUND_GGUF_REPO.lower()}
                )
                strata_format = "native_strata" if (is_native_strata_qwen4 and not lora_file) else "gguf"
        else:
            strata_format = "gguf"
        raw_strata_pack_tier = str(
            payload.get("strata_pack_tier") or self.cfg.get("default_strata_pack_tier") or "auto"
        ).strip().lower()
        if raw_strata_pack_tier not in {"auto", "v2", "v3"}:
            raise ValueError(f"不支持的 Strata 权重包代际: {raw_strata_pack_tier}")
        strata_pack_tier = raw_strata_pack_tier if engine == "strata" else "auto"
        raw_engram_precision = str(
            payload.get("qwen4_engram_precision") or self.cfg.get("default_qwen4_engram_precision") or "default"
        ).strip().lower()
        if raw_engram_precision not in {"default", "q8_0", "bf16"}:
            raise ValueError(f"不支持的 Qwen4 Engram 知识表精度: {raw_engram_precision}")
        qwen4_engram_precision = raw_engram_precision if is_qwen4 else "default"
        default_drafting = "mtp" if mode == "pro" else "off"
        raw_strata_drafting = str(
            payload.get("strata_drafting") or self.cfg.get("default_strata_drafting") or default_drafting
        ).strip().lower()
        if raw_strata_drafting not in {"dflash2", "mtp", "off"}:
            raise ValueError(f"不支持的 Strata 草稿器模式: {raw_strata_drafting}")
        strata_drafting = raw_strata_drafting if engine == "strata" else ""
        raw_strata_spec = payload.get("strata_mtp_spec")
        if raw_strata_spec is None or str(raw_strata_spec).strip() == "":
            strata_mtp_spec = int(self.cfg.get("default_strata_mtp_spec") or 2)
        else:
            try:
                strata_mtp_spec = int(raw_strata_spec)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"非法的 Strata MTP 步长: {raw_strata_spec}") from exc
        if strata_mtp_spec < 2 or strata_mtp_spec > 5:
            raise ValueError(f"Strata MTP 步长仅支持 2~5，当前值: {strata_mtp_spec}")
        raw_strata_ple = str(
            payload.get("strata_ple_mode") or self.cfg.get("default_strata_ple_mode") or "mmap"
        ).strip().lower()
        if raw_strata_ple not in {"mmap", "ram", "auto"}:
            raise ValueError(f"不支持的 Strata N-gram (PLE) 内存策略: {raw_strata_ple}")
        strata_ple_mode = raw_strata_ple if engine == "strata" else "auto"
        enable_pro_ssh_tunnel = bool(payload.get("enable_pro_ssh_tunnel", False)) if mode == "pro" else False

        session_name = str(payload.get("session_name") or self.cfg.get("default_session_name") or "qwen4-studio").strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", session_name):
            raise ValueError(f"非法的 Colab 会话名（仅允许字母、数字、._-）: {session_name}")

        raw_patterns = payload.get("download_patterns")
        explicit_patterns = [str(x).strip() for x in raw_patterns if str(x).strip()] if isinstance(raw_patterns, list) else None
        download_patterns = resolve_quant_patterns(model_repo, quant, explicit_patterns)

        default_mm_repo = (
            str(preset["mmproj_repo"])
            if preset
            else (DEFAULT_MMPROJ_REPO if (is_qwen4 and "35b" in model_repo.lower()) else model_repo)
        )
        default_mm_file = str(preset["mmproj_file"]) if preset else (DEFAULT_MMPROJ_FILE if is_qwen4 else "")
        mmproj_repo_raw = str(payload.get("mmproj_repo") or default_mm_repo).strip()
        mmproj_repo = normalize_hf_repo_id(mmproj_repo_raw) if mmproj_repo_raw else ""
        mmproj_file = str(payload.get("mmproj_file") if payload.get("mmproj_file") is not None else default_mm_file).strip()

        return {
            "mode": mode,
            "accounts": selected_names,
            "gpu": gpu,
            "high_mem": high_mem,
            "model_repo": model_repo,
            "model_alias": model_alias,
            "quant": quant,
            "download_patterns": download_patterns,
            "mmproj_repo": mmproj_repo,
            "mmproj_file": mmproj_file,
            "model_family": model_family,
            "is_qwen4": is_qwen4,
            "builtin_mtp": builtin_mtp,
            "scenario_id": scenario_id,
            "gemma_variant": gemma_variant,
            "qwen4_variant": qwen4_variant,
            "qwen35_variant": qwen35_variant,
            "long_doc_variant": long_doc_variant,
            "enable_eagle3": enable_eagle3,
            "spec_type": spec_type,
            "batch_size": max(128, min(_opt_int(payload.get("batch_size"), 1024 if (mode == "free" and model_family == "minicpm5") else (512 if (mode == "free" and model_family in {"qwen3.6", "inkling2", "muse_glimmer"}) else 2048)), 4096)),
            "ubatch": max(128, min(_opt_int(payload.get("ubatch"), 512 if (mode == "free" and model_family == "minicpm5") else (256 if (mode == "free" and model_family in {"qwen3.6", "inkling2", "muse_glimmer"}) else 1024)), 4096)),
            "ctx_size": ctx_size,
            "enable_vision": enable_vision,
            "enable_tunnel": bool(payload.get("enable_tunnel", self.cfg.get("default_enable_tunnel", False))),
            "coding_mode": coding_mode,
            "mtp_draft_max": mtp_draft_max,
            "mtp_model_repo": mtp_model_repo,
            "mtp_model_file": mtp_model_file,
            "lora_repo": lora_repo,
            "lora_file": lora_file,
            "lora_scale": lora_scale,
            "kv_cache_type": kv_cache_type,
            "sampling_profile": sampling_profile,
            "cache_ram_mb": cache_ram_mb,
            "cache_reuse": cache_reuse,
            "slot_save_path": (
                ""
                if engine == "strata"
                else (
                    str(payload.get("slot_save_path")).strip()
                    if payload.get("slot_save_path") is not None
                    else str(self.cfg.get("default_slot_save_path") if self.cfg.get("default_slot_save_path") is not None else "/tmp/llama-kv-slots").strip()
                )
            ),
            "moe_cache_enabled": moe_cache_enabled,
            "moe_cache_mib": moe_cache_mib,
            "moe_cache_cpu_share": moe_cache_cpu_share,
            "n_parallel": n_parallel,
            "llama_tag": llama_tag,
            "engine": engine,
            "strata_format": strata_format,
            "strata_pack_tier": strata_pack_tier,
            "qwen4_engram_precision": qwen4_engram_precision,
            "strata_ple_mode": strata_ple_mode,
            "strata_drafting": strata_drafting,
            "strata_mtp_spec": strata_mtp_spec,
            "enable_pro_ssh_tunnel": enable_pro_ssh_tunnel,
            "reuse_existing": bool(payload.get("reuse_existing", True)),
            "auto_queue_on_stockout": bool(payload.get("auto_queue_on_stockout", self.cfg.get("auto_queue_on_stockout", True))),
            "acquire_strategy": (
                "race"
                if str(payload.get("acquire_strategy") or self.cfg.get("acquire_strategy") or "sequential").strip().lower() == "race"
                else "sequential"
            ),
            "force_takeover": bool(payload.get("force_takeover", False)),
            "session_name": session_name,
            "pro_idle_stop_minutes": max(5, min(_opt_int(payload.get("pro_idle_stop_minutes"), int(self.cfg.get("pro_idle_stop_minutes") or 30)), 240)),
        }

    def start_colab_deploy(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        force_replace = bool((payload or {}).get("force_replace", False))
        with self._lock:
            if self._deploy_thread is not None and self._deploy_thread.is_alive() and not force_replace:
                raise RuntimeError("已有部署任务正在进行中，请等待完成或先停止当前任务。")

        acc_resp = self.adapter.list_accounts(refresh_usage=False)
        accounts = acc_resp.get("accounts") if isinstance(acc_resp, dict) else []
        plan = self.validate_deploy_request(payload, accounts=accounts)
        session_secret = f"q4-{secrets.token_urlsafe(24)}"

        prev_thread: Optional[threading.Thread] = None
        prev_was_alive = False
        prev_mode = ""
        prev_account = ""
        prev_session = ""
        prev_gpu = ""
        prev_high_mem = False
        prev_needs_release = False
        can_reuse_prev = False

        with self._lock:
            prev_thread = self._deploy_thread
            prev_was_alive = bool(prev_thread is not None and prev_thread.is_alive())
            if prev_was_alive and not force_replace:
                raise RuntimeError("已有部署任务正在进行中，请等待完成或先停止当前任务。")

            prev_mode = str(self._state.get("mode") or "")
            prev_account = str(self._state.get("account") or "")
            prev_session = str(self._state.get("session_name") or "")
            prev_gpu = str(self._state.get("gpu") or "").strip().upper()
            prev_high_mem = bool(self._state.get("high_mem", False))
            prev_ready = bool(self._state.get("ready"))
            prev_stage = str(self._state.get("stage") or "idle")
            prev_needs_release = bool(
                prev_mode in {"free", "pro"}
                and prev_account
                and (prev_ready or prev_stage not in {"idle", "failed"})
            )
            can_reuse_prev = bool(
                plan["reuse_existing"]
                and prev_needs_release
                and prev_mode == plan["mode"]
                and prev_account in plan["accounts"]
                and prev_session == plan["session_name"]
                and prev_gpu == plan["gpu"]
                and prev_high_mem == bool(plan["high_mem"])
            )
            if can_reuse_prev and prev_account != plan["accounts"][0]:
                plan["accounts"] = [prev_account] + [a for a in plan["accounts"] if a != prev_account]
            elif len(plan["accounts"]) > 1:
                plan["accounts"] = self._sort_accounts_by_cooldown(plan["accounts"])

            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            deploy_gen = self._deploy_gen
            self._reusing_runtime = (prev_account, prev_session) if can_reuse_prev else None
            if prev_was_alive or (prev_needs_release and not can_reuse_prev):
                self._state["stage"] = "stopping"
                self._state["ready"] = False
            elif can_reuse_prev:
                self._state["ready"] = False

        if prev_was_alive and prev_thread is not None:
            if can_reuse_prev:
                self.append_log(
                    f"检测到同账号 [{prev_account}] 重新部署，正在中止旧部署流程并保留现有算力卡...",
                    level="warn",
                )
            else:
                self.append_log("检测到重新部署请求，正在取消旧部署任务并释放已占用的云端算力...", level="warn")
            prev_thread.join(timeout=5.0)
            leftover: Optional[tuple[str, str]] = None
            with self._lock:
                if self._allocated_runtime is not None:
                    leftover = self._allocated_runtime
                    if not (can_reuse_prev and leftover == (prev_account, prev_session)):
                        self._allocated_runtime = None
            if leftover is not None and not (can_reuse_prev and leftover == (prev_account, prev_session)):
                self._safe_release_runtime(
                    leftover[0],
                    leftover[1],
                    f"旧部署替换清理，释放原 Colab 节点 [{leftover[0]}]...",
                )
        elif prev_needs_release and not can_reuse_prev:
            with self._lock:
                self._allocated_runtime = None
            self._safe_release_runtime(
                prev_account,
                prev_session,
                f"重新部署前自动释放原 {prev_mode.upper()} 节点 [{prev_account}] 以防算力/CCU 泄漏...",
            )
        elif can_reuse_prev:
            self.append_log(
                f"目标账号 [{prev_account}] 同名会话 '{prev_session}' ({prev_gpu}) 未释放且规格一致，尝试直接沿用算力卡与本地缓存热重启...",
                f"HOT REDEPLOY REUSE HINT: account={prev_account} session={prev_session} gpu={prev_gpu}",
            )

        reuse_hint: Optional[tuple[str, str]] = (prev_account, prev_session) if can_reuse_prev else None

        with self._lock:
            if self._stop_event.is_set() or self._deploy_gen != deploy_gen:
                self._reusing_runtime = None
                raise RuntimeError("部署请求已被新的操作取消，请重试。")
            cancel_ev = threading.Event()
            self._deploy_cancel_event = cancel_ev
            self._state.update({
                "mode": plan["mode"],
                "stage": "provisioning",
                "ready": False,
                "acquire_strategy": plan["acquire_strategy"],
                "conflict_412_accounts": [],
                "queue_waiting": False,
                "message": f"正在准备在 {'Free' if plan['mode'] == 'free' else 'Pro'} 节点部署 {plan['model_alias']} ({plan['quant']})...",
                "account": plan["accounts"][0],
                "tier": plan["mode"],
                "session_name": plan["session_name"],
                "gpu": plan["gpu"],
                "high_mem": plan["high_mem"],
                "model_repo": plan["model_repo"],
                "quant": plan["quant"],
                "ctx_size": plan["ctx_size"],
                "enable_vision": plan["enable_vision"],
                "enable_tunnel": plan["enable_tunnel"],
                "engine": plan["engine"],
                "strata_format": plan.get("strata_format") or "auto",
                "strata_pack_tier": plan.get("strata_pack_tier") or "auto",
                "qwen4_engram_precision": plan.get("qwen4_engram_precision") or "default",
                "strata_ple_mode": plan.get("strata_ple_mode") or "mmap",
                "strata_drafting": plan.get("strata_drafting") or "",
                "strata_mtp_spec": int(plan.get("strata_mtp_spec") or 2),
                "strata_mode": "",
                "strata_build": "",
                "strata_fallback_warning": "",
                "enable_pro_ssh_tunnel": plan["enable_pro_ssh_tunnel"],
                "model_family": plan["model_family"],
                "scenario_id": plan["scenario_id"],
                "gemma_variant": plan.get("gemma_variant") or "",
                "qwen4_variant": plan.get("qwen4_variant") or "",
                "qwen35_variant": plan.get("qwen35_variant") or "",
                "llama_tag": plan["llama_tag"],
                "mtp_enabled": (
                    (plan.get("strata_drafting") in {"dflash2", "mtp"})
                    if plan["engine"] == "strata"
                    else bool(
                        plan["mtp_draft_max"] > 0
                        and (
                            plan.get("builtin_mtp", plan["is_qwen4"])
                            or bool(plan["mtp_model_file"])
                            or plan.get("spec_type") in {"ngram-simple", "ngram-mod"}
                        )
                    )
                ),
                "mtp_mode": (
                    ("dflash2" if plan.get("strata_drafting") == "dflash2" else ("builtin" if plan.get("strata_drafting") == "mtp" else "off"))
                    if plan["engine"] == "strata"
                    else (
                        plan.get("spec_type")
                        if (plan["mtp_draft_max"] > 0 and plan.get("spec_type") in {"ngram-simple", "ngram-mod"})
                        else (
                            ("external" if plan["mtp_model_file"] else "builtin")
                            if (plan["mtp_draft_max"] > 0 and (plan.get("builtin_mtp", plan["is_qwen4"]) or bool(plan["mtp_model_file"])))
                            else "off"
                        )
                    )
                ),
                "mtp_draft_max": plan["mtp_draft_max"],
                "spec_type": plan.get("spec_type") or "draft-mtp",
                "long_doc_variant": plan.get("long_doc_variant") or "",
                "enable_eagle3": bool(plan.get("enable_eagle3", False)),
                "mtp_model_repo": plan["mtp_model_repo"],
                "mtp_model_file": plan["mtp_model_file"],
                "lora_repo": plan["lora_repo"],
                "lora_file": plan["lora_file"],
                "lora_scale": plan["lora_scale"],
                "kv_cache_type": plan["kv_cache_type"],
                "sampling_profile": plan["sampling_profile"],
                "cache_ram_mb": plan["cache_ram_mb"],
                "cache_reuse": plan["cache_reuse"],
                "cache_reuse_active": 0 if (plan["enable_vision"] or plan["engine"] == "strata") else plan["cache_reuse"],
                "slot_save_path": str(plan.get("slot_save_path") or ""),
                "slot_save_enabled": bool(plan.get("slot_save_path")),
                "moe_cache_enabled": plan["moe_cache_enabled"],
                "moe_cache_mib": plan["moe_cache_mib"],
                "moe_cache_cpu_share": plan["moe_cache_cpu_share"],
                "moe_cache_note": "",
                "n_parallel": plan["n_parallel"],
                "coding_mode": plan["coding_mode"],
                "transport": "",
                "base_url": "",
                "api_key": session_secret,
                "model": plan["model_alias"],
                "upstream_model_override": plan["model_alias"],
                "gpu_name": "",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "pro_idle_stop_minutes": plan["pro_idle_stop_minutes"],
                "deploy_started_at": time.time(),
                "deploy_progress": {"phase": "provisioning", "phase_label": "申请云端算力", "overall_percent": 4.0},
                "last_activity_at": time.time(),
                "error": "",
            })

            self.append_log(
                f"开始部署 {plan['model_alias']}：模式={plan['mode'].upper()}，显卡={plan['gpu']}，量化={plan['quant']}，上下文={plan['ctx_size']}",
                f"DEPLOY PLAN: {json.dumps({**plan, 'accounts': plan['accounts']}, ensure_ascii=False)}",
            )
            t = threading.Thread(
                target=self._deploy_worker_loop,
                args=(plan, session_secret, deploy_gen, cancel_ev, reuse_hint),
                name="qwen4-deploy",
                daemon=True,
            )
            self._deploy_thread = t
            t.start()
        return {"ok": True, "status": self.get_public_status()}

    def _is_deploy_cancelled(self, deploy_gen: int, cancel_ev: threading.Event) -> bool:
        if self._stop_event.is_set() or cancel_ev.is_set():
            return True
        with self._lock:
            return self._deploy_gen != deploy_gen

    def _run_with_transient_retry(
        self,
        *,
        acc: str,
        label: str,
        fn: Callable[[], Any],
        cancel_ev: threading.Event,
        delays: tuple[float, ...] = (2.0, 4.0, 6.0),
    ) -> Any:
        """Retry transient TLS EOF / proxy glitches on a newly allocated GPU before ever releasing it."""
        total = len(delays)
        for attempt in range(total + 1):
            try:
                return fn()
            except Exception as exc:
                if (not _is_transient_ssl_error(exc)) or attempt >= total:
                    raise
                delay = float(delays[attempt])
                self.append_log(
                    f"账号 [{acc}] {label}遇到代理/TLS 瞬断，{delay:.0f} 秒后第 {attempt + 1}/{total} 次自动重试（保留当前已分配算力卡）...",
                    f"Transient SSL retry {attempt + 1}/{total} on {acc} ({label}): {exc}",
                    level="warn",
                )
                if cancel_ev.wait(delay) or self._stop_event.is_set():
                    raise RuntimeError("部署已取消") from exc
        return fn()

    def _safe_release_runtime(
        self,
        account: str,
        session_name: str,
        reason: str,
        *,
        owner_deploy_gen: Optional[int] = None,
    ) -> None:
        with self._lock:
            if owner_deploy_gen is not None and self._deploy_gen > owner_deploy_gen:
                if self._reusing_runtime == (account, session_name):
                    return
                cur_stage = str(self._state.get("stage") or "idle")
                if (
                    self._state.get("mode") in {"free", "pro"}
                    and self._state.get("account") == account
                    and self._state.get("session_name") == session_name
                    and cur_stage not in {"idle", "failed", "stopping"}
                ):
                    return
            if self._allocated_runtime == (account, session_name):
                self._allocated_runtime = None
        self.append_log(reason, level="warn")
        with contextlib.suppress(Exception):
            self._pro_ssh_tunnel.stop()
        with contextlib.suppress(Exception):
            self.adapter.stop_runtime(account=account, session_name=session_name, stop_all_for_account=False)

    def _try_reuse_existing_runtime(
        self,
        account: str,
        plan: Dict[str, Any],
        deploy_gen: int,
        cancel_ev: threading.Event,
    ) -> tuple[bool, str]:
        if self._is_deploy_cancelled(deploy_gen, cancel_ev):
            return False, "部署已取消"
        try:
            rt_resp = self.adapter.list_runtimes(account=account, sync_remote=True)
        except Exception as exc:
            return False, f"同步远端会话状态失败: {exc}"
        runtimes = rt_resp.get("runtimes") if isinstance(rt_resp, dict) else []
        matched: Optional[Dict[str, Any]] = None
        for item in (runtimes or []):
            if not isinstance(item, dict):
                continue
            if str(item.get("account") or "").strip() != account:
                continue
            if str(item.get("session_name") or "").strip() != plan["session_name"]:
                continue
            if item.get("managed") is False:
                continue
            matched = item
            break
        if matched is None:
            return False, "远端算力卡已释放或已失联"
        if str(matched.get("sync_status") or "").strip().lower() == "cached_offline":
            return False, "远端状态同步离线，无法确认算力卡在线"
        existing_hw = str(matched.get("hardware") or "").strip().upper()
        target_gpu = str(plan.get("gpu") or "").strip().upper()
        if existing_hw != target_gpu:
            return False, f"硬件规格不匹配（现有={existing_hw or '未知'}，目标={target_gpu}）"
        shape = str(matched.get("machine_shape") or "").strip()
        if shape:
            existing_high_mem = "high" in shape.lower()
            target_high_mem = bool(plan.get("high_mem", False))
            if target_high_mem and not existing_high_mem:
                return False, f"内存规格不足（现有={shape}，目标=High-RAM）"
            if target_gpu == "T4" and (not target_high_mem) and existing_high_mem:
                return False, f"内存规格不一致（现有={shape}，目标=Standard）"
        if self._is_deploy_cancelled(deploy_gen, cancel_ev):
            return False, "部署已取消"
        probe_code = (
            "import subprocess\n"
            "out = subprocess.check_output(\n"
            "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],\n"
            "    text=True, timeout=6,\n"
            ").strip().splitlines()[0]\n"
            "print('__Q4_ALIVE__' + out)\n"
        )
        try:
            probe_res = self.adapter.exec_code(
                code=probe_code,
                account=account,
                session_name=plan["session_name"],
                timeout_sec=20.0,
                auto_create=False,
            )
            alive_line = ""
            for ln in str((probe_res or {}).get("stdout") or "").splitlines():
                if ln.startswith("__Q4_ALIVE__"):
                    alive_line = ln[len("__Q4_ALIVE__"):].strip()
                    break
            if not alive_line:
                return False, "现有内核未检测到可用 GPU"
            return True, alive_line
        except Exception as exc:
            return False, f"现有内核探活失败: {exc}"

    def _acquire_via_race(
        self,
        *,
        accounts: List[str],
        plan: Dict[str, Any],
        deploy_gen: int,
        cancel_ev: threading.Event,
        is_pro: bool,
        force_takeover: bool,
        reuse_allowed: bool = True,
    ) -> tuple[Optional[str], bool, List[str], List[str], str, str]:
        """2-by-2 staggered race: wake immediately on first winner and atomically release excess late wins."""
        stagger_sec = max(0.0, float(self.cfg.get("race_stagger_sec") if self.cfg.get("race_stagger_sec") is not None else 1.5))
        gpu = plan["gpu"]
        high_mem = plan["high_mem"]
        self.append_log(
            f"启动 2×2 错峰竞速抢卡（{len(accounts)} 个候选账号，组内错峰 {stagger_sec:.1f}s，首个胜出即刻开跑、多余卡原子归还）...",
            f"RACE_2X2 start accounts={accounts} gpu={gpu} stagger={stagger_sec}s",
        )
        stockout_accs: List[str] = []
        conflict_412_accs: List[str] = []
        last_err = ""
        last_reason = ""

        for batch_start in range(0, len(accounts), 2):
            if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                return None, False, [], [], "", ""
            batch = accounts[batch_start: batch_start + 2]
            win_lock = threading.Lock()
            win_ev = threading.Event()
            winner_holder: List[str] = []
            done_count = [0]
            all_done_ev = threading.Event()
            batch_errs: List[tuple[str, str, str, str]] = []

            def _racer(acc_name: str, delay_s: float) -> None:
                if delay_s > 0.0:
                    deadline = time.monotonic() + delay_s
                    while time.monotonic() < deadline:
                        if win_ev.is_set() or self._is_deploy_cancelled(deploy_gen, cancel_ev):
                            with win_lock:
                                done_count[0] += 1
                                if done_count[0] >= len(batch):
                                    all_done_ev.set()
                            return
                        time.sleep(min(0.05, max(0.01, deadline - time.monotonic())))
                if win_ev.is_set() or self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    with win_lock:
                        done_count[0] += 1
                        if done_count[0] >= len(batch):
                            all_done_ev.set()
                    return

                sess = self._effective_session_name(acc_name, plan["session_name"], is_pro)
                if is_pro:
                    self._register_pending_pro(acc_name, sess, gpu)
                try:
                    if force_takeover:
                        with contextlib.suppress(Exception):
                            self.adapter.stop_runtime(account=acc_name, stop_all_for_account=True)
                    self.adapter.create_runtime(
                        account=acc_name,
                        session_name=sess,
                        gpu=gpu,
                        high_mem=high_mem,
                        auto_failover=False,
                    )
                    won = False
                    with win_lock:
                        if not winner_holder and not self._is_deploy_cancelled(deploy_gen, cancel_ev):
                            winner_holder.append(acc_name)
                            won = True
                            win_ev.set()
                    if won:
                        if is_pro:
                            self._mark_pro_active(acc_name, sess)
                        self._clear_account_cooldown(acc_name)
                        self.append_log(f"竞速胜出：账号 [{acc_name}] 抢到 {gpu} 算力节点，立即进入部署！")
                    else:
                        if is_pro:
                            self._clear_pending_pro(acc_name, sess)
                        with contextlib.suppress(Exception):
                            self.adapter.stop_runtime(account=acc_name, session_name=sess, stop_all_for_account=False)
                        self.append_log(
                            f"竞速冗余保护：账号 [{acc_name}] 迟到分配成功，已原子释放归还额度。",
                            f"RACE_EXCESS_RELEASED account={acc_name} session={sess}",
                        )
                except Exception as exc:
                    err_txt = str(exc)
                    cat, zh = _classify_create_runtime_error(err_txt)
                    if is_pro:
                        self._clear_pending_pro(acc_name, sess)
                        self._bump_pro_session_epoch(acc_name)
                    if cat == "quota_or_auth":
                        self._mark_account_cooldown(acc_name, cat, zh)
                    with win_lock:
                        batch_errs.append((acc_name, cat, zh, err_txt))
                finally:
                    with win_lock:
                        done_count[0] += 1
                        if done_count[0] >= len(batch):
                            all_done_ev.set()

            threads: List[threading.Thread] = []
            for idx_b, acc_b in enumerate(batch):
                t = threading.Thread(target=_racer, args=(acc_b, stagger_sec * idx_b), daemon=True)
                threads.append(t)
                t.start()

            while not win_ev.is_set() and not all_done_ev.is_set():
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    break
                win_ev.wait(0.05)

            if winner_holder:
                return winner_holder[0], False, stockout_accs, conflict_412_accs, "", ""

            adopt_candidates: List[tuple[str, str]] = []
            for acc_e, cat_e, zh_e, txt_e in batch_errs:
                if (not force_takeover) and (
                    cat_e == "too_many_active" or (cat_e == "already_exists" and reuse_allowed)
                ):
                    adopt_candidates.append((acc_e, cat_e))

            for acc_c, cat_c in adopt_candidates:
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    return None, False, [], [], "", ""
                ok_adopt, adopt_info = self._try_reuse_existing_runtime(acc_c, plan, deploy_gen, cancel_ev)
                if ok_adopt:
                    if is_pro:
                        self._register_pending_pro(acc_c, plan["session_name"], gpu)
                        self._mark_pro_active(acc_c, plan["session_name"])
                    self._clear_account_cooldown(acc_c)
                    self.append_log(
                        f"竞速安全领养：账号 [{acc_c}] 复用在线同名会话（{adopt_info}），免强杀直连成功！",
                        f"RACE_ADOPTED account={acc_c} cat={cat_c} gpu={adopt_info}",
                    )
                    return acc_c, True, stockout_accs, [], "", ""

            for acc_e, cat_e, zh_e, txt_e in batch_errs:
                last_err = txt_e
                last_reason = zh_e
                if cat_e == "transient_stock":
                    stockout_accs.append(acc_e)
                elif cat_e == "too_many_active":
                    conflict_412_accs.append(acc_e)
                self.append_log(f"竞速账号 [{acc_e}] 申请未成功（{zh_e}）", f"RACE fail {acc_e} [{cat_e}]: {txt_e}", level="warn")

        return None, False, stockout_accs, conflict_412_accs, last_err, last_reason

    def _acquire_runtime_from_pool(
        self,
        *,
        candidate_accounts: List[str],
        plan: Dict[str, Any],
        deploy_gen: int,
        cancel_ev: threading.Event,
        reuse_hint: Optional[tuple[str, str]],
        reuse_allowed: bool,
        queue_deadline: float,
    ) -> tuple[Optional[str], bool, List[str], str, str, List[str]]:
        """Try to reuse or provision a runtime across candidate accounts with error classification,
        optional 2x2 race, HTTP 412 conflict protection, Pro pending tracking & stockout queue.

        Returns (account_or_none, reused_existing, remaining_accounts, last_err, last_fail_reason, conflict_412_accounts).
        """
        auto_queue = bool(plan.get("auto_queue_on_stockout", True))
        is_pro = plan.get("mode") == "pro"
        force_takeover = bool(plan.get("force_takeover", False))
        acquire_strategy = str(plan.get("acquire_strategy") or "sequential")
        queue_retry_wait_sec = max(0.05, float(self.cfg.get("queue_retry_wait_sec") or 40.0))
        queue_max_wait_sec = max(
            0.0,
            float(self.cfg.get("queue_max_wait_sec") if self.cfg.get("queue_max_wait_sec") is not None else 1200.0),
        )
        accounts_to_try = list(candidate_accounts)
        queue_round = 0
        last_err = ""
        last_fail_reason = ""
        conflict_412_accounts: List[str] = []

        while accounts_to_try:
            next_round_stockout: List[str] = []
            conflict_412_accounts = []

            if (
                acquire_strategy == "race"
                and len(accounts_to_try) > 1
                and not (queue_round == 0 and reuse_allowed and reuse_hint is not None)
            ):
                winner, r_reused, r_stockout, r_412, r_err, r_reason = self._acquire_via_race(
                    accounts=accounts_to_try,
                    plan=plan,
                    deploy_gen=deploy_gen,
                    cancel_ev=cancel_ev,
                    is_pro=is_pro,
                    force_takeover=force_takeover,
                    reuse_allowed=reuse_allowed,
                )
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    return None, False, [], "", "", []
                if winner:
                    if not r_reused:
                        plan["session_name"] = self._effective_session_name(winner, plan["session_name"], is_pro)
                    rem = [a for a in accounts_to_try if a != winner]
                    return winner, r_reused, rem, "", "", []
                next_round_stockout.extend(r_stockout)
                conflict_412_accounts.extend(r_412)
                if r_err:
                    last_err = r_err
                if r_reason:
                    last_fail_reason = r_reason
            else:
                for acc_idx, acc in enumerate(accounts_to_try):
                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                        return None, False, [], "", "", []
                    if acc_idx > 0 or queue_round > 0:
                        with self._lock:
                            if self._deploy_gen == deploy_gen:
                                self._state["deploy_started_at"] = time.time()
                    eff_session = self._effective_session_name(acc, plan["session_name"], is_pro)
                    reused_existing = False
                    if queue_round == 0 and reuse_allowed and reuse_hint == (acc, plan["session_name"]):
                        ok_reuse, reuse_info = self._try_reuse_existing_runtime(acc, plan, deploy_gen, cancel_ev)
                        if ok_reuse:
                            reused_existing = True
                            self.append_log(
                                f"已沿用账号 [{acc}] 在线同名会话 '{plan['session_name']}'（GPU: {reuse_info}），免重申算力卡并保留本地引擎/模型缓存...",
                                f"REUSED EXISTING RUNTIME: account={acc} session={plan['session_name']} gpu={reuse_info}",
                            )
                        else:
                            self.append_log(
                                f"账号 [{acc}] 原会话无法直接沿用（{reuse_info}），转为重新申请 {plan['gpu']} 运行时...",
                                f"REUSE HINT MISS on {acc}: {reuse_info}",
                                level="warn",
                            )

                    if not reused_existing:
                        self.append_log(
                            f"正在向账号 [{acc}] 申请 {plan['gpu']} 运行时...",
                            f"create_runtime(account={acc}, session={eff_session}, gpu={plan['gpu']}, high_mem={plan['high_mem']})",
                        )
                        if is_pro:
                            self._register_pending_pro(acc, eff_session, plan["gpu"])
                        try:
                            if force_takeover:
                                with contextlib.suppress(Exception):
                                    self.adapter.stop_runtime(account=acc, stop_all_for_account=True)
                            self.adapter.create_runtime(
                                account=acc,
                                session_name=eff_session,
                                gpu=plan["gpu"],
                                high_mem=plan["high_mem"],
                                auto_failover=False,
                            )
                            if is_pro:
                                self._mark_pro_active(acc, eff_session)
                        except Exception as exc:
                            err_txt = str(exc)
                            err_cat, err_zh = _classify_create_runtime_error(err_txt)
                            if is_pro and err_cat != "already_exists":
                                self._clear_pending_pro(acc, eff_session)
                                self._bump_pro_session_epoch(acc)
                            if err_cat == "already_exists" and not self._is_deploy_cancelled(deploy_gen, cancel_ev):
                                reuse_reason = "已强制重新申请"
                                if reuse_allowed:
                                    ok_reuse, reuse_info = self._try_reuse_existing_runtime(acc, plan, deploy_gen, cancel_ev)
                                    if ok_reuse:
                                        reused_existing = True
                                        if is_pro:
                                            self._mark_pro_active(acc, eff_session)
                                        self.append_log(
                                            f"检测到账号 [{acc}] 同名会话 '{plan['session_name']}' 算力卡未释放且规格匹配（{reuse_info}），直接沿用该节点（免重申 GPU、保留已缓存引擎与模型）！",
                                            f"REUSED ON SESSION_EXISTS: account={acc} session={plan['session_name']} gpu={reuse_info}",
                                        )
                                    else:
                                        reuse_reason = reuse_info
                                if not reused_existing:
                                    self.append_log(
                                        f"检测到账号 [{acc}] 存在同名会话 '{eff_session}'（无法沿用：{reuse_reason}），自动清理后重新申请...",
                                        f"Cleaning stale/mismatched session on {acc} ({reuse_reason}): {err_txt}",
                                        level="warn",
                                    )
                                    with contextlib.suppress(Exception):
                                        self.adapter.stop_runtime(
                                            account=acc,
                                            session_name=eff_session,
                                            stop_all_for_account=False,
                                        )
                                    cancel_ev.wait(0.15)
                                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                                        return None, False, [], "", "", []
                                    try:
                                        self.adapter.create_runtime(
                                            account=acc,
                                            session_name=eff_session,
                                            gpu=plan["gpu"],
                                            high_mem=plan["high_mem"],
                                            auto_failover=False,
                                        )
                                        if is_pro:
                                            self._mark_pro_active(acc, eff_session)
                                    except Exception as retry_exc:
                                        last_err = str(retry_exc)
                                        r_cat, r_zh = _classify_create_runtime_error(last_err)
                                        last_fail_reason = r_zh
                                        if is_pro:
                                            self._clear_pending_pro(acc, eff_session)
                                            self._bump_pro_session_epoch(acc)
                                        if r_cat == "transient_stock":
                                            next_round_stockout.append(acc)
                                        elif r_cat == "quota_or_auth":
                                            self._mark_account_cooldown(acc, r_cat, r_zh)
                                        elif r_cat == "too_many_active":
                                            conflict_412_accounts.append(acc)
                                        self.append_log(
                                            f"账号 [{acc}] 清理重试后仍申请失败（{r_zh}），尝试池内下一个账号...",
                                            f"create_runtime retry failed on {acc} [{r_cat}]: {retry_exc}",
                                            level="warn",
                                        )
                                        continue
                            elif err_cat == "too_many_active" and not force_takeover:
                                ok_adopt, adopt_info = self._try_reuse_existing_runtime(acc, plan, deploy_gen, cancel_ev)
                                if ok_adopt:
                                    reused_existing = True
                                    if is_pro:
                                        self._register_pending_pro(acc, plan["session_name"], plan["gpu"])
                                        self._mark_pro_active(acc, plan["session_name"])
                                    self.append_log(
                                        f"账号 [{acc}] 返回 412，已安全领养在线同名会话（{adopt_info}），免强杀复用成功！",
                                        f"ADOPTED ON 412: account={acc} gpu={adopt_info}",
                                    )
                                else:
                                    last_err = err_txt
                                    last_fail_reason = err_zh
                                    conflict_412_accounts.append(acc)
                                    self.append_log(
                                        f"账号 [{acc}] 返回 HTTP 412（疑似浏览器网页端占用了运行时，已保护不擅自强杀）",
                                        f"HTTP 412 conflict on {acc}: {exc}",
                                        level="warn",
                                    )
                                    continue
                            else:
                                last_err = err_txt
                                last_fail_reason = err_zh
                                if err_cat == "transient_stock":
                                    next_round_stockout.append(acc)
                                    self.append_log(
                                        f"账号 [{acc}] 暂时拿不到 {plan['gpu']}（{err_zh}），继续尝试池内下一个账号...",
                                        f"create_runtime stockout on {acc} [{err_cat}]: {exc}",
                                        level="warn",
                                    )
                                elif err_cat == "quota_or_auth":
                                    self._mark_account_cooldown(acc, err_cat, err_zh)
                                    self.append_log(
                                        f"账号 [{acc}] {err_zh}，已移出本轮排队并尝试下一个账号...",
                                        f"create_runtime skipped on {acc} [{err_cat}]: {exc}",
                                        level="warn",
                                    )
                                else:
                                    self.append_log(
                                        f"账号 [{acc}] {err_zh}，尝试池内下一个账号...",
                                        f"create_runtime failed on {acc} [{err_cat}]: {exc}",
                                        level="warn",
                                    )
                                continue

                    self._clear_account_cooldown(acc)
                    if not reused_existing:
                        plan["session_name"] = eff_session
                    remaining = accounts_to_try[acc_idx + 1:] + [a for a in next_round_stockout if a != acc]
                    return acc, reused_existing, remaining, "", "", []

            if (
                auto_queue
                and next_round_stockout
                and queue_max_wait_sec > 0.0
                and not self._is_deploy_cancelled(deploy_gen, cancel_ev)
                and (time.time() + queue_retry_wait_sec) <= queue_deadline
            ):
                queue_round += 1
                wait_label = f"{int(round(queue_retry_wait_sec))}秒" if queue_retry_wait_sec >= 1.0 else f"{queue_retry_wait_sec:.2f}秒"
                q_msg = (
                    f"{plan['gpu']} 暂时无空闲库存，排队自动重试中（第 {queue_round} 轮 · "
                    f"候选 {len(next_round_stockout)} 个账号 · {wait_label}后重试，可点「立即重问」或停止）"
                )
                self._retry_now_event.clear()
                with self._lock:
                    self._queue_waiting = True
                    if self._deploy_gen == deploy_gen:
                        self._state.update({
                            "stage": "provisioning",
                            "queue_waiting": True,
                            "message": q_msg,
                            "deploy_progress": {
                                "phase": "provisioning",
                                "phase_label": f"缺货排队中 (第{queue_round}轮)",
                                "overall_percent": 4.0,
                            },
                        })
                self.append_log(q_msg, f"STOCKOUT QUEUE round={queue_round} accounts={next_round_stockout} wait={queue_retry_wait_sec}s", level="warn")
                wait_end = time.monotonic() + queue_retry_wait_sec
                while time.monotonic() < wait_end:
                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                        break
                    if self._retry_now_event.is_set():
                        self._retry_now_event.clear()
                        break
                    step = min(0.2, max(0.01, wait_end - time.monotonic()))
                    cancel_ev.wait(step)
                with self._lock:
                    self._queue_waiting = False
                    if self._deploy_gen == deploy_gen:
                        self._state["queue_waiting"] = False
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    return None, False, [], "", "", []
                accounts_to_try = next_round_stockout
                continue
            break

        return None, False, [], last_err, last_fail_reason, conflict_412_accounts

    def _deploy_worker_loop(
        self,
        plan: Dict[str, Any],
        session_secret: str,
        deploy_gen: int,
        cancel_ev: threading.Event,
        reuse_hint: Optional[tuple[str, str]] = None,
    ) -> None:
        deploy_id = f"d{deploy_gen}-{secrets.token_hex(4)}"
        worker_cfg = {
            "deploy_id": deploy_id,
            "llama_tag": str(plan.get("llama_tag") or self.cfg.get("llama_tag") or DEFAULT_LLAMA_TAG),
            "llama_port": int(self.cfg.get("llama_port") or 8081),
            "model_repo": plan["model_repo"],
            "quant": plan["quant"],
            "download_patterns": plan["download_patterns"],
            "mmproj_repo": plan["mmproj_repo"],
            "mmproj_file": plan["mmproj_file"],
            "model_family": plan["model_family"],
            "is_qwen4": plan["is_qwen4"],
            "builtin_mtp": bool(plan.get("builtin_mtp", plan["is_qwen4"])),
            "ctx_size": plan["ctx_size"],
            "batch_size": plan.get("batch_size", 2048),
            "ubatch": plan.get("ubatch", 1024),
            "spec_type": plan.get("spec_type", "draft-mtp"),
            "enable_vision": plan["enable_vision"],
            "enable_tunnel": plan["enable_tunnel"],
            "mtp_draft_max": plan["mtp_draft_max"],
            "mtp_model_repo": plan["mtp_model_repo"],
            "mtp_model_file": plan["mtp_model_file"],
            "lora_repo": plan["lora_repo"],
            "lora_file": plan["lora_file"],
            "lora_scale": plan["lora_scale"],
            "kv_cache_type": plan["kv_cache_type"],
            "sampling_profile": plan["sampling_profile"],
            "cache_ram_mb": plan["cache_ram_mb"],
            "cache_reuse": plan["cache_reuse"],
            "slot_save_path": str(plan.get("slot_save_path") or ""),
            "moe_cache_enabled": plan["moe_cache_enabled"],
            "moe_cache_mib": plan["moe_cache_mib"],
            "moe_cache_cpu_share": plan["moe_cache_cpu_share"],
            "n_parallel": plan["n_parallel"],
            "engine": plan["engine"],
            "qwen4_variant": str(plan.get("qwen4_variant") or ""),
            "strata_format": str(plan.get("strata_format") or "auto"),
            "strata_pack_tier": str(plan.get("strata_pack_tier") or "auto"),
            "qwen4_engram_precision": str(plan.get("qwen4_engram_precision") or "default"),
            "strata_ple_mode": str(plan.get("strata_ple_mode") or "mmap"),
            "strata_drafting": str(plan.get("strata_drafting") or ("mtp" if plan.get("mode") == "pro" else "off")),
            "strata_mtp_spec": int(plan.get("strata_mtp_spec") or 2),
            "api_key": session_secret,
            "model_alias": plan["model_alias"],
        }
        script_text = build_remote_worker_script(worker_cfg)
        last_err = ""
        raw_cfg_timeout = self.cfg.get("deploy_timeout_sec")
        poll_timeout_sec = max(10.0, float(raw_cfg_timeout or 1200.0))
        if self.cfg.get("deploy_stall_timeout_sec") is not None:
            stall_timeout_sec = max(5.0, float(self.cfg.get("deploy_stall_timeout_sec")))
        else:
            stall_timeout_sec = min(poll_timeout_sec, 420.0)
        if self.cfg.get("deploy_hard_max_timeout_sec") is not None:
            hard_max_timeout_sec = max(poll_timeout_sec, float(self.cfg.get("deploy_hard_max_timeout_sec")))
        elif raw_cfg_timeout is not None and float(raw_cfg_timeout) < 1200.0:
            hard_max_timeout_sec = poll_timeout_sec
        else:
            hard_max_timeout_sec = max(poll_timeout_sec, 2400.0)
        poll_interval_sec = max(0.05, float(self.cfg.get("deploy_poll_interval_sec") or 4.0))
        progress_log_interval_sec = max(0.0, float(self.cfg.get("deploy_progress_log_interval_sec") if self.cfg.get("deploy_progress_log_interval_sec") is not None else 12.0))
        reuse_allowed = bool(plan.get("reuse_existing", True))
        queue_max_wait_sec = max(
            0.0,
            float(self.cfg.get("queue_max_wait_sec") if self.cfg.get("queue_max_wait_sec") is not None else 1200.0),
        )
        queue_deadline = time.time() + queue_max_wait_sec
        remaining_accounts = list(plan["accounts"])
        last_fail_reason = ""
        conflict_412_accounts: List[str] = []
        first_attempt = True

        try:
            while remaining_accounts:
                acc, reused_existing, next_remaining, acq_err, acq_reason, acq_412 = self._acquire_runtime_from_pool(
                    candidate_accounts=remaining_accounts,
                    plan=plan,
                    deploy_gen=deploy_gen,
                    cancel_ev=cancel_ev,
                    reuse_hint=reuse_hint if first_attempt else None,
                    reuse_allowed=reuse_allowed,
                    queue_deadline=queue_deadline,
                )
                first_attempt = False
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    if acc:
                        self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放刚分配的 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                    return
                if not acc:
                    if acq_err:
                        last_err = acq_err
                    if acq_reason:
                        last_fail_reason = acq_reason
                    if acq_412:
                        conflict_412_accounts = list(acq_412)
                    break
                remaining_accounts = next_remaining
                with self._lock:
                    if self._deploy_gen == deploy_gen:
                        self._state["session_name"] = plan["session_name"]

                stale_gen = False
                with self._lock:
                    if self._deploy_gen != deploy_gen:
                        stale_gen = True
                    else:
                        self._reusing_runtime = None
                        self._allocated_runtime = (acc, plan["session_name"])
                        self._state.update({
                            "account": acc,
                            "stage": "uploading",
                            "message": (
                                f"已沿用 [{acc}] 在线算力节点，正在更新部署配置并热重启..."
                                if reused_existing
                                else f"已获得 [{acc}] 算力，正在上传部署脚本..."
                            ),
                        })
                if stale_gen:
                    self._safe_release_runtime(acc, plan["session_name"], f"部署代际已过期，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                    return

                try:
                    with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
                        tf.write(script_text)
                        local_tmp = Path(tf.name)
                    try:
                        self._run_with_transient_retry(
                            acc=acc,
                            label="连接新节点初始化目录",
                            fn=lambda: self.adapter.exec_code(
                                code="import os; os.makedirs('/content/qwen4_studio', exist_ok=True)",
                                account=acc,
                                session_name=plan["session_name"],
                                timeout_sec=30.0,
                            ),
                            cancel_ev=cancel_ev,
                        )
                        self._run_with_transient_retry(
                            acc=acc,
                            label="上传远端部署脚本",
                            fn=lambda: self.adapter.upload_file(
                                local_path=str(local_tmp),
                                remote_path="content/qwen4_studio/worker.py",
                                account=acc,
                                session_name=plan["session_name"],
                            ),
                            cancel_ev=cancel_ev,
                        )
                    finally:
                        with contextlib.suppress(OSError):
                            local_tmp.unlink()

                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                        self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                        return

                    boot_msg = "正在沿用节点热重启远端部署器..." if reused_existing else "正在启动远端部署器..."
                    launch_code = (
                        "import json, os, signal, subprocess, time\n"
                        "work_dir = '/content/qwen4_studio'\n"
                        "os.makedirs(work_dir, exist_ok=True)\n"
                        "pid_file = work_dir + '/worker.pid'\n"
                        "kill_pids = set()\n"
                        "try:\n"
                        "    if os.path.isfile(pid_file):\n"
                        "        old_p = int(open(pid_file, encoding='utf-8').read().strip() or 0)\n"
                        "        if old_p > 1 and old_p != os.getpid():\n"
                        "            kill_pids.add(old_p)\n"
                        "except Exception:\n"
                        "    pass\n"
                        "try:\n"
                        "    for ent in os.listdir('/proc'):\n"
                        "        if not ent.isdigit():\n"
                        "            continue\n"
                        "        ep = int(ent)\n"
                        "        if ep <= 1 or ep == os.getpid():\n"
                        "            continue\n"
                        "        try:\n"
                        "            cmd = open(f'/proc/{ep}/cmdline', 'rb').read().decode('utf-8', 'ignore')\n"
                        "            if '/content/qwen4_studio/worker.py' in cmd:\n"
                        "                kill_pids.add(ep)\n"
                        "        except Exception:\n"
                        "            pass\n"
                        "except Exception:\n"
                        "    pass\n"
                        "for kp in kill_pids:\n"
                        "    try:\n"
                        "        os.kill(kp, signal.SIGTERM)\n"
                        "    except Exception:\n"
                        "        pass\n"
                        "subprocess.run(['pkill', '-x', 'llama-server'], stderr=subprocess.DEVNULL)\n"
                        "subprocess.run(['pkill', '-f', 'strata(.py)? serve'], stderr=subprocess.DEVNULL)\n"
                        "subprocess.run(['pkill', '-x', 'strata-q4-lite'], stderr=subprocess.DEVNULL)\n"
                        "subprocess.run(['pkill', '-x', 'strata'], stderr=subprocess.DEVNULL)\n"
                        "subprocess.run(['pkill', '-x', 'cloudflared'], stderr=subprocess.DEVNULL)\n"
                        "if kill_pids or subprocess.run(['pgrep', '-x', 'llama-server'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:\n"
                        "    for _ in range(20):\n"
                        "        if subprocess.run(['pgrep', '-x', 'llama-server'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:\n"
                        "            break\n"
                        "        time.sleep(0.25)\n"
                        "    if subprocess.run(['pgrep', '-x', 'llama-server'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:\n"
                        "        subprocess.run(['pkill', '-9', '-x', 'llama-server'], stderr=subprocess.DEVNULL)\n"
                        "        time.sleep(0.5)\n"
                        "    for kp in kill_pids:\n"
                        "        try:\n"
                        "            os.kill(kp, signal.SIGKILL)\n"
                        "        except Exception:\n"
                        "            pass\n"
                        f"init_st = {{'stage': 'booting', 'deploy_id': {deploy_id!r}, 'message': {boot_msg!r}, 'updated_at': time.time()}}\n"
                        "st_tmp = work_dir + '/status.json.tmp'\n"
                        "with open(st_tmp, 'w', encoding='utf-8') as sf:\n"
                        "    json.dump(init_st, sf, ensure_ascii=False)\n"
                        "os.replace(st_tmp, work_dir + '/status.json')\n"
                        "with open(work_dir + '/worker_boot.log', 'w', encoding='utf-8') as fp:\n"
                        "    p = subprocess.Popen(\n"
                        "        ['python3', work_dir + '/worker.py'],\n"
                        "        stdin=subprocess.DEVNULL,\n"
                        "        stdout=fp,\n"
                        "        stderr=subprocess.STDOUT,\n"
                        "        start_new_session=True,\n"
                        "    )\n"
                        "with open(pid_file, 'w', encoding='utf-8') as pf:\n"
                        "    pf.write(str(p.pid))\n"
                        "print('WORKER_PID=' + str(p.pid))\n"
                    )
                    self._run_with_transient_retry(
                        acc=acc,
                        label="启动远端部署器",
                        fn=lambda: self.adapter.exec_code(
                            code=launch_code,
                            account=acc,
                            session_name=plan["session_name"],
                            timeout_sec=35.0,
                        ),
                        cancel_ev=cancel_ev,
                    )
                    self.append_log(
                        "远端部署器已在后台启动，正在实时追踪下载与显存装载进度...",
                        f"Started /content/qwen4_studio/worker.py on {acc} (reused={reused_existing}, deploy_id={deploy_id})",
                    )
                except Exception as exc:
                    last_err = str(exc)
                    self.append_log(f"账号 [{acc}] 上传/启动远端脚本失败: {exc}", level="error")
                    self._safe_release_runtime(acc, plan["session_name"], f"部署异常，自动释放 [{acc}] 运行时...", owner_deploy_gen=deploy_gen)
                    if plan["mode"] == "free" and remaining_accounts:
                        self.append_log("Free 池自动切换下一个候选账号重试...", level="warn")
                        continue
                    with self._lock:
                        if self._deploy_gen == deploy_gen:
                            self._state.update({"stage": "failed", "ready": False, "message": f"上传/启动远端脚本失败: {exc}", "error": last_err})
                    return

                # Poll remote status.json until ready, failed, cancelled, or progress-stalled / hard-capped
                hard_deadline = time.monotonic() + hard_max_timeout_sec
                last_progress_ts = time.monotonic()
                last_progress_sig = ("", "", 0, 0.0)
                timed_out_reason = ""
                last_stage = ""
                last_logged_msg = ""
                last_msg_prefix = ""
                last_log_ts = 0.0
                stage_entered_ts = time.monotonic()
                last_boot_diag = ""
                account_failed = False
                deterministic_fail = False
                while not self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    loop_now = time.monotonic()
                    if loop_now >= hard_deadline:
                        timed_out_reason = "hard"
                        break
                    if (loop_now - last_progress_ts) >= stall_timeout_sec:
                        timed_out_reason = "stall"
                        break
                    st = self._poll_remote_status_once(
                        acc,
                        plan["session_name"],
                        expected_deploy_gen=deploy_gen,
                        expected_deploy_id=deploy_id,
                    )
                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                        self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                        return
                    if st:
                        stage = str(st.get("stage") or "")
                        msg = str(st.get("message") or "")
                        now_mono = time.monotonic()
                        prog_obj = st.get("progress") if isinstance(st.get("progress"), dict) else {}
                        prog_sig = (
                            stage,
                            msg,
                            int(prog_obj.get("done_bytes") or 0),
                            round(float(prog_obj.get("percent") or 0.0), 1),
                        )
                        if stage and prog_sig != last_progress_sig:
                            last_progress_sig = prog_sig
                            last_progress_ts = now_mono
                        if not stage and isinstance(st.get("remote_logs"), dict):
                            diag_str = json.dumps(st["remote_logs"], ensure_ascii=False)
                            if diag_str != last_boot_diag:
                                self.append_log("远端启动器尚未写入 status.json，已采集启动日志供排查", f"REMOTE BOOT LOGS: {diag_str}", level="warn")
                                last_boot_diag = diag_str
                        if stage:
                            eff_msg = msg or _STAGE_PLAIN_MAP.get(stage, stage)
                            cur_prefix = eff_msg.split("：", 1)[0].split("（", 1)[0].strip()
                            if stage != last_stage:
                                self.append_log(eff_msg, f"REMOTE STAGE={stage} {json.dumps(st, ensure_ascii=False)}")
                                last_stage = stage
                                last_logged_msg = eff_msg
                                last_msg_prefix = cur_prefix
                                last_log_ts = now_mono
                                stage_entered_ts = now_mono
                            elif stage not in {"ready", "failed"}:
                                prefix_changed = bool(cur_prefix and cur_prefix != last_msg_prefix)
                                if eff_msg != last_logged_msg and (prefix_changed or (now_mono - last_log_ts) >= progress_log_interval_sec):
                                    self.append_log(eff_msg, f"REMOTE PROGRESS={stage} {json.dumps(st, ensure_ascii=False)}")
                                    last_logged_msg = eff_msg
                                    last_msg_prefix = cur_prefix
                                    last_log_ts = now_mono
                                elif (now_mono - last_log_ts) >= max(24.0, progress_log_interval_sec * 2.0):
                                    el_stage = int(now_mono - stage_entered_ts)
                                    self.append_log(
                                        f"{eff_msg}（仍在执行，当前阶段已耗时 {el_stage}s）",
                                        f"REMOTE HEARTBEAT={stage} elapsed={el_stage}s",
                                    )
                                    last_log_ts = now_mono
                        if stage == "ready":
                            tunnel_url = str(st.get("tunnel_url") or "")
                            transport = str(st.get("transport") or ("tunnel" if tunnel_url else "kernel_relay"))
                            started_pro_ssh = False
                            if (
                                plan["mode"] == "pro"
                                and plan.get("enable_pro_ssh_tunnel")
                                and not self._is_deploy_cancelled(deploy_gen, cancel_ev)
                            ):
                                ssh_ok, ssh_url, ssh_msg = self._pro_ssh_tunnel.start(
                                    session_name=plan["session_name"],
                                    remote_port=int(self.cfg.get("llama_port") or 8081),
                                    api_key=session_secret,
                                )
                                if ssh_ok and ssh_url:
                                    transport = "pro_ssh"
                                    tunnel_url = ssh_url
                                    started_pro_ssh = True
                                    self.append_log(ssh_msg, f"PRO_SSH_READY: {ssh_url}")
                                else:
                                    self.append_log(
                                        f"{ssh_msg}，已自动回退至 {transport} 通道",
                                        f"PRO_SSH_FALLBACK({transport}): {ssh_msg}",
                                        level="warn",
                                    )
                            stale_ready = False
                            with self._lock:
                                if self._deploy_gen != deploy_gen:
                                    stale_ready = True
                                else:
                                    self._hb_consecutive_failures = 0
                                    ready_prog = st.get("progress") if isinstance(st.get("progress"), dict) else {}
                                    if not ready_prog:
                                        ready_prog = {"phase": "ready", "phase_label": "服务就绪", "percent": 100.0, "overall_percent": 100.0}
                                    self._state.update({
                                        "stage": "ready",
                                        "ready": True,
                                        "message": msg or f"{plan['model_alias']} 推理服务已就绪",
                                        "deploy_progress": dict(ready_prog),
                                        "transport": transport,
                                        "base_url": tunnel_url,
                                        "engine": str(st.get("engine") or plan.get("engine") or "llama.cpp"),
                                        "strata_format": str(plan.get("strata_format") or "auto"),
                                        "strata_mode": str(st.get("strata_mode") or ""),
                                        "strata_build": str(st.get("strata_build") or ""),
                                        "strata_drafting": str(st.get("strata_drafting") or plan.get("strata_drafting") or ""),
                                        "strata_mtp_spec": int(st.get("strata_mtp_spec") if st.get("strata_mtp_spec") is not None else plan.get("strata_mtp_spec", 2)),
                                        "strata_fallback_warning": str(st.get("strata_fallback_warning") or ""),
                                        "llama_tag": str(st.get("llama_tag") or plan.get("llama_tag") or DEFAULT_LLAMA_TAG),
                                        "ctx_size": int(st.get("ctx_size") or plan.get("ctx_size") or 8192),
                                        "mtp_enabled": bool(st.get("mtp_enabled", plan.get("mtp_draft_max", 0) > 0)),
                                        "spec_type": str(st.get("spec_type") or plan.get("spec_type") or "draft-mtp"),
                                        "mtp_mode": str(
                                            st.get("mtp_mode")
                                            or (
                                                plan.get("spec_type")
                                                if (plan.get("spec_type") in {"ngram-simple", "ngram-mod"} and st.get("mtp_enabled", plan.get("mtp_draft_max", 0) > 0))
                                                else (("external" if plan.get("mtp_model_file") else "builtin") if st.get("mtp_enabled", plan.get("mtp_draft_max", 0) > 0) else "off")
                                            )
                                        ),
                                        "mtp_draft_max": int(st.get("mtp_draft_max") if st.get("mtp_draft_max") is not None else plan.get("mtp_draft_max", 0)),
                                        "mtp_model_file": str(st.get("mtp_model_file") if st.get("mtp_model_file") is not None else plan.get("mtp_model_file", "")),
                                        "lora_file": str(st.get("lora_file") if st.get("lora_file") is not None else plan.get("lora_file", "")),
                                        "lora_repo": str(plan.get("lora_repo") or ""),
                                        "lora_scale": float(plan.get("lora_scale") or 1.0),
                                        "mtp_fallback_warning": str(st.get("mtp_fallback_warning") or ""),
                                        "oom_fallback_warning": str(st.get("oom_fallback_warning") or ""),
                                        "kv_cache_type": str(st.get("kv_cache_type") or plan.get("kv_cache_type") or "q8_0"),
                                        "sampling_profile": str(st.get("sampling_profile") or plan.get("sampling_profile") or "chat"),
                                        "cache_ram_mb": int(st.get("cache_ram_mb") if st.get("cache_ram_mb") is not None else plan.get("cache_ram_mb", 2048)),
                                        "cache_reuse": int(plan.get("cache_reuse", 256)),
                                        "cache_reuse_active": int(
                                            st.get("cache_reuse_active")
                                            if st.get("cache_reuse_active") is not None
                                            else (0 if (plan.get("enable_vision") or str(st.get("engine") or plan.get("engine") or "") == "strata") else plan.get("cache_reuse", 256))
                                        ),
                                        "moe_cache_enabled": bool(st.get("moe_cache_enabled", plan.get("moe_cache_enabled", False))),
                                        "moe_cache_mib": int(st.get("moe_cache_mib") if st.get("moe_cache_mib") is not None else plan.get("moe_cache_mib", 0)),
                                        "moe_cache_cpu_share": float(st.get("moe_cache_cpu_share") if st.get("moe_cache_cpu_share") is not None else plan.get("moe_cache_cpu_share", 0.0)),
                                        "moe_cache_note": str(st.get("moe_cache_note") or ""),
                                        "n_parallel": int(st.get("n_parallel") if st.get("n_parallel") is not None else plan.get("n_parallel", 1)),
                                        "coding_mode": bool(plan.get("coding_mode", False)),
                                        "gpu_name": str(st.get("gpu_name") or plan["gpu"]),
                                        "vram_used_mb": int(st.get("vram_used_mb") or 0),
                                        "vram_total_mb": int(st.get("vram_total_mb") or 0),
                                        "ram_used_gb": float(st.get("ram_used_gb") or 0.0),
                                        "ram_total_gb": float(st.get("ram_total_gb") or 0.0),
                                        "last_activity_at": time.time(),
                                        "last_heartbeat_at": time.time(),
                                    })
                            if stale_ready:
                                if started_pro_ssh:
                                    with contextlib.suppress(Exception):
                                        self._pro_ssh_tunnel.stop()
                                self._safe_release_runtime(acc, plan["session_name"], f"部署代际已过期，释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                                return
                            if st.get("mtp_fallback_warning"):
                                self.append_log(str(st["mtp_fallback_warning"]), level="warn")
                            if st.get("oom_fallback_warning"):
                                self.append_log(str(st["oom_fallback_warning"]), level="warn")
                            if st.get("strata_fallback_warning"):
                                self.append_log(str(st["strata_fallback_warning"]), level="warn")
                            if st.get("moe_cache_note"):
                                self.append_log(f"动态 MoE 专家缓存：{st['moe_cache_note']}", level="info")
                            if st.get("warmup_warning"):
                                self.append_log(str(st["warmup_warning"]), level="warn")
                            self._ensure_heartbeat_thread()
                            return
                        if stage == "failed":
                            last_err = str(st.get("error") or msg or "远端部署失败")
                            self.append_log(f"账号 [{acc}] 远端部署失败：{last_err}", level="error")
                            self._safe_release_runtime(acc, plan["session_name"], f"远端部署失败，自动释放 [{acc}] 运行时以防资源泄漏...", owner_deploy_gen=deploy_gen)
                            account_failed = True
                            deterministic_fail = _is_deterministic_remote_error(last_err)
                            break
                    cancel_ev.wait(poll_interval_sec)

                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                    return

                if not account_failed:
                    # Timed out waiting for ready (progress stalled or hard wall-clock ceiling reached)
                    last_err = "DEPLOY_TIMEOUT"
                    if timed_out_reason == "stall":
                        to_note = f"等待 [{acc}] 远端部署连续 {max(1, int(round(stall_timeout_sec / 60.0)))} 分钟无进度停滞，自动释放运行时以止损..."
                    else:
                        to_note = f"等待 [{acc}] 远端部署超过总时长上限（{max(1, int(round(hard_max_timeout_sec / 60.0)))} 分钟），自动释放运行时以止损..."
                    self._safe_release_runtime(acc, plan["session_name"], to_note, owner_deploy_gen=deploy_gen)

                if deterministic_fail:
                    self.append_log(
                        "检测到确定性引擎/配置错误，已熔断停止切换其余 Free 账号（避免重复下载模型浪费额度）",
                        f"FAIL_FAST deterministic remote error: {last_err}",
                        level="warn",
                    )
                elif plan["mode"] == "free" and remaining_accounts:
                    self.append_log("Free 池自动切换下一个候选账号重试...", level="warn")
                    continue

                with self._lock:
                    if self._deploy_gen == deploy_gen:
                        if last_err == "DEPLOY_TIMEOUT":
                            fail_msg = (
                                f"远端部署连续 {max(1, int(round(stall_timeout_sec / 60.0)))} 分钟无进度停滞"
                                if timed_out_reason == "stall"
                                else f"等待远端部署就绪超过总时长上限（{max(1, int(round(hard_max_timeout_sec / 60.0)))} 分钟）"
                            )
                        else:
                            fail_msg = f"部署失败：{last_err}"
                        self._state.update({"stage": "failed", "ready": False, "message": fail_msg, "error": last_err})
                return

            with self._lock:
                if self._deploy_gen == deploy_gen:
                    if conflict_412_accounts:
                        self._state.update({
                            "stage": "conflict_412",
                            "ready": False,
                            "conflict_412_accounts": conflict_412_accounts,
                            "queue_waiting": False,
                            "message": f"HTTP 412 冲突：账号 {', '.join(conflict_412_accounts)} 已有外部运行中实例，请在界面确认是否接管",
                            "error": last_err,
                        })
                    else:
                        reason_prefix = f"（{last_fail_reason}）" if last_fail_reason else ""
                        self._state.update({
                            "stage": "failed",
                            "ready": False,
                            "queue_waiting": False,
                            "message": f"未能申请到可用 GPU 运行时{reason_prefix}：{last_err}",
                            "error": last_err,
                        })
            self.append_log(f"所有候选账号均未能完成部署：{last_err}", level="error")
        finally:
            with self._lock:
                if self._deploy_gen == deploy_gen:
                    self._reusing_runtime = None

    def _poll_remote_status_once(
        self,
        account: str,
        session_name: str,
        *,
        expected_deploy_gen: Optional[int] = None,
        expected_deploy_id: Optional[str] = None,
        check_liveness: bool = False,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            llama_port = int(self._state.get("llama_port") or 8081)
            api_key = str(self._state.get("api_key") or "")
        liveness_snippet = ""
        if check_liveness:
            liveness_snippet = (
                "import urllib.request\n"
                "def _pid_alive(pid):\n"
                "    try:\n"
                "        p = int(pid or 0)\n"
                "        if p <= 0 or not os.path.exists(f'/proc/{p}'):\n"
                "            return False\n"
                "        st_txt = open(f'/proc/{p}/status', encoding='utf-8', errors='replace').read()\n"
                "        return 'State:\\tZ' not in st_txt\n"
                "    except Exception:\n"
                "        return False\n"
                "llama_alive = False\n"
                "try:\n"
                f"    _req = urllib.request.Request('http://127.0.0.1:{llama_port}/health')\n"
                + (f"    _req.add_header('Authorization', 'Bearer ' + {api_key!r})\n" if api_key else "")
                + "    with urllib.request.urlopen(_req, timeout=3) as _hr:\n"
                "        llama_alive = (_hr.status == 200)\n"
                "except Exception:\n"
                "    llama_alive = False\n"
                "data['llama_alive'] = llama_alive\n"
                "if data.get('tunnel_pid'):\n"
                "    data['tunnel_alive'] = _pid_alive(data.get('tunnel_pid'))\n"
            )
        code = (
            "import json, os, subprocess\n"
            "p = '/content/qwen4_studio/status.json'\n"
            "data = json.load(open(p, encoding='utf-8')) if os.path.isfile(p) else {}\n"
            "def _tail(fp, n=1200):\n"
            "    try:\n"
            "        if os.path.isfile(fp):\n"
            "            return open(fp, encoding='utf-8', errors='replace').read()[-n:]\n"
            "    except Exception:\n"
            "        pass\n"
            "    return ''\n"
            "if (not data) or data.get('stage') == 'failed':\n"
            "    diag = {}\n"
            "    for k, fp in [\n"
            "        ('worker_boot', '/content/qwen4_studio/worker_boot.log'),\n"
            "        ('llama_server', '/content/qwen4_studio/llama_server.log'),\n"
            "        ('cloudflared', '/content/qwen4_studio/cloudflared.log'),\n"
            "    ]:\n"
            "        t = _tail(fp)\n"
            "        if t:\n"
            "            diag[k] = t\n"
            "    if diag:\n"
            "        data['remote_logs'] = diag\n"
            + liveness_snippet
            + "try:\n"
            "    out = subprocess.check_output(\n"
            "        ['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv,noheader,nounits'],\n"
            "        text=True, timeout=4,\n"
            "    ).strip().splitlines()[0]\n"
            "    parts = [x.strip() for x in out.split(',')]\n"
            "    if len(parts) >= 3:\n"
            "        data['gpu_name'] = parts[0]\n"
            "        data['vram_used_mb'] = int(float(parts[1]))\n"
            "        data['vram_total_mb'] = int(float(parts[2]))\n"
            "except Exception:\n"
            "    pass\n"
            "print('__Q4_ST__' + json.dumps(data, ensure_ascii=False))\n"
        )
        try:
            res = self.adapter.exec_code(code=code, account=account, session_name=session_name, timeout_sec=35.0, auto_create=False)
            for ln in str(res.get("stdout") or "").splitlines():
                if ln.startswith("__Q4_ST__"):
                    parsed = json.loads(ln[len("__Q4_ST__"):].strip())
                    if isinstance(parsed, dict) and parsed:
                        if expected_deploy_id and parsed.get("deploy_id") and str(parsed.get("deploy_id")) != expected_deploy_id:
                            return None
                        liveness_log: Optional[tuple[str, str]] = None
                        with self._lock:
                            if expected_deploy_gen is not None and self._deploy_gen != expected_deploy_gen:
                                return None
                            if self._state["stage"] in {"idle", "stopping"}:
                                return None
                            if check_liveness and parsed.get("llama_alive") is False:
                                self._hb_consecutive_failures = 0
                                self._state.update({
                                    "stage": "failed",
                                    "ready": False,
                                    "error": "LLAMA_SERVER_EXITED",
                                    "message": "远端 llama-server 推理进程已意外退出（可能显存溢出或实例被回收），请重新部署。",
                                })
                                liveness_log = ("error", "心跳探活发现远端 llama-server 已退出，已自动将状态切换为离线失败。")
                            else:
                                if not check_liveness:
                                    if parsed.get("stage"):
                                        self._state["stage"] = str(parsed["stage"])
                                    if parsed.get("message"):
                                        self._state["message"] = str(parsed["message"])
                                    if isinstance(parsed.get("progress"), dict) and parsed["progress"]:
                                        self._state["deploy_progress"] = dict(parsed["progress"])
                                    elif parsed.get("stage") in _STAGE_OVERALL_PROGRESS:
                                        ov, lbl = _STAGE_OVERALL_PROGRESS[str(parsed["stage"])]
                                        self._state["deploy_progress"] = {"phase": str(parsed["stage"]), "phase_label": lbl, "overall_percent": ov}
                                if check_liveness and self._state.get("transport") == "tunnel" and parsed.get("tunnel_alive") is False:
                                    self._state["transport"] = "kernel_relay"
                                    self._state["base_url"] = ""
                                    self._state["message"] = "Cloudflared 隧道已断开，已自动切换至内核中继模式兜底"
                                    liveness_log = ("warn", "心跳探活发现 Cloudflared 隧道进程已退出，已自动切换至内核中继模式兜底。")
                                elif check_liveness and self._state.get("transport") == "pro_ssh" and not self._pro_ssh_tunnel.is_running():
                                    with contextlib.suppress(Exception):
                                        self._pro_ssh_tunnel.stop()
                                    self._state["transport"] = "kernel_relay"
                                    self._state["base_url"] = ""
                                    self._state["message"] = "Pro SSH 隧道已断开，已自动切换至内核中继模式兜底"
                                    liveness_log = ("warn", "心跳探活发现 Pro SSH 隧道进程已退出，已自动切换至内核中继模式兜底。")
                                if parsed.get("gpu_name"):
                                    self._state["gpu_name"] = str(parsed["gpu_name"])
                                if parsed.get("vram_total_mb"):
                                    self._state["vram_used_mb"] = int(parsed.get("vram_used_mb") or 0)
                                    self._state["vram_total_mb"] = int(parsed.get("vram_total_mb") or 0)
                                if parsed.get("ram_total_gb"):
                                    self._state["ram_used_gb"] = float(parsed.get("ram_used_gb") or 0.0)
                                    self._state["ram_total_gb"] = float(parsed.get("ram_total_gb") or 0.0)
                                prev_hb_fails = self._hb_consecutive_failures
                                self._hb_consecutive_failures = 0
                                self._hb_next_retry_at = 0.0
                                self._state["last_heartbeat_at"] = time.time()
                                if prev_hb_fails > 0 and liveness_log is None:
                                    liveness_log = ("info", "Colab 节点心跳已恢复正常。")
                        if liveness_log is not None:
                            self.append_log(liveness_log[1], level=liveness_log[0])
                        return parsed
        except Exception as exc:
            if check_liveness:
                self.append_log(f"心跳轮询出现波动：{exc}", level="warn")
            else:
                self.append_log(f"部署进度查询遇瞬时网络波动（自动继续追踪）：{exc}", level="warn")
            if check_liveness:
                lost_now = False
                sync_alive_note = ""
                with self._lock:
                    can_track = (expected_deploy_gen is None or self._deploy_gen == expected_deploy_gen) and bool(self._state.get("ready"))
                    if can_track:
                        self._hb_consecutive_failures += 1
                        fails = self._hb_consecutive_failures
                        backoff_seq = (20.0, 35.0, 50.0, 60.0)
                        delay = backoff_seq[min(fails - 1, len(backoff_seq) - 1)]
                        self._hb_next_retry_at = time.time() + delay
                    else:
                        fails = 0
                        delay = 20.0
                if fails >= 2:
                    remote_confirmed_gone = False
                    remote_confirmed_alive = False
                    try:
                        rt_res = self.adapter.list_runtimes(sync_remote=True)
                        rt_list = rt_res.get("runtimes") if isinstance(rt_res, dict) else []
                        matched = any(
                            isinstance(r, dict)
                            and str(r.get("account") or "") == str(account)
                            and str(r.get("session_name") or "") == str(session_name)
                            for r in (rt_list or [])
                        )
                        if matched:
                            remote_confirmed_alive = True
                            sync_alive_note = f"检测到本地网络/SSL 瞬时波动（第 {fails} 次），远端 GPU 节点仍在线，将在 {int(delay)} 秒后自动重试..."
                        else:
                            remote_confirmed_gone = True
                    except Exception:
                        sync_alive_note = f"网络瞬时波动（第 {fails} 次），将在 {int(delay)} 秒后继续重试探活..."

                    threshold = 3 if remote_confirmed_gone else 5
                    if fails >= threshold:
                        with self._lock:
                            if (expected_deploy_gen is None or self._deploy_gen == expected_deploy_gen) and self._state.get("ready"):
                                self._state.update({
                                    "stage": "failed",
                                    "ready": False,
                                    "error": "HEARTBEAT_LOST",
                                    "message": f"Colab 运行时心跳连续 {fails} 次失联（可能已被回收或断网），请重新部署。",
                                })
                                lost_now = True
                    elif sync_alive_note:
                        self.append_log(sync_alive_note, level="warn")
                if lost_now:
                    self.append_log(f"Colab 心跳连续 {fails} 次失联，已将服务标记为离线失败以防假绿灯。", level="error")
        return None

    def _ensure_heartbeat_thread(self) -> None:
        with self._lock:
            if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
                return
            t = threading.Thread(target=self._heartbeat_loop, name="qwen4-heartbeat", daemon=True)
            self._heartbeat_thread = t
            t.start()

    def _check_pro_idle_stop_once(self) -> bool:
        with self._lock:
            mode = self._state["mode"]
            ready = self._state["ready"]
            account = self._state["account"]
            last_act = float(self._state["last_activity_at"] or time.time())
            pro_limit = int(self._state["pro_idle_stop_minutes"] or 30) * 60

        if not ready or mode != "pro" or not account or pro_limit <= 0:
            return False
        if (time.time() - last_act) < pro_limit:
            return False
        if self.is_relay_busy():
            self.mark_activity()
            return False
        self.append_log("Pro 节点闲置已达设定时长，自动停机释放以节约 CCU...", level="warn")
        with contextlib.suppress(Exception):
            self.stop_active_runtime(release_colab=True)
        return True

    def _heartbeat_loop(self) -> None:
        interval = max(30.0, float(self.cfg.get("heartbeat_interval_sec") or 120.0))
        while not self._stop_event.wait(min(15.0, interval)):
            with self._lock:
                mode = self._state["mode"]
                ready = self._state["ready"]
                account = self._state["account"]
                session_name = self._state["session_name"]
                last_hb = float(self._state["last_heartbeat_at"] or 0.0)
                hb_gen = self._deploy_gen

            if not ready or mode not in {"free", "pro"} or not account:
                continue

            if self._check_pro_idle_stop_once():
                continue

            now_ts = time.time()
            if (now_ts - last_hb) >= interval and now_ts >= self._hb_next_retry_at:
                if self.is_relay_busy():
                    continue
                self._poll_remote_status_once(account, session_name, expected_deploy_gen=hb_gen, check_liveness=True)

    def stop_active_runtime(self, *, release_colab: bool = True) -> Dict[str, Any]:
        with self._lock:
            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            mode = self._state["mode"]
            account = self._state["account"]
            session_name = self._state["session_name"]
            self._allocated_runtime = None
            self._reusing_runtime = None
            self._state["stage"] = "stopping"
            self._state["ready"] = False

        with contextlib.suppress(Exception):
            self._pro_ssh_tunnel.stop()
        if callable(getattr(self.adapter, "close_stream_daemon", None)):
            with contextlib.suppress(Exception):
                self.adapter.close_stream_daemon()

        if release_colab and mode in {"free", "pro"} and account:
            try:
                self.adapter.stop_runtime(account=account, session_name=session_name, stop_all_for_account=False)
                self.append_log(f"已释放 Colab 节点（账号: {account}, 会话: {session_name}）")
            except Exception as exc:
                self.append_log(f"释放 Colab 节点时提示：{exc}", level="warn")
            if mode == "pro":
                self._clear_pending_pro(account, session_name)

        with self._lock:
            self._queue_waiting = False
            self._retry_now_event.set()
            self._state.update({
                "stage": "idle",
                "ready": False,
                "queue_waiting": False,
                "conflict_412_accounts": [],
                "message": "已断开/停止推理服务",
                "transport": "",
                "base_url": "",
                "api_key": "",
                "gpu_name": "",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "deploy_started_at": 0.0,
                "deploy_progress": {},
                "error": "",
            })
        return {"ok": True, "status": self.get_public_status()}

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            self._allocated_runtime = None
            self._reusing_runtime = None
            mode = self._state["mode"]
            stage = self._state["stage"]
            ready = self._state["ready"]
            account = self._state["account"]
            session_name = self._state["session_name"]
        with contextlib.suppress(Exception):
            self._pro_ssh_tunnel.stop()
        if callable(getattr(self.adapter, "close_stream_daemon", None)):
            with contextlib.suppress(Exception):
                self.adapter.close_stream_daemon()
        # Pro mode: always auto-release on exit if ready, mid-deploy, or tracked in pending_pro_sessions
        pro_targets: List[tuple[str, str]] = []
        seen_pro: set[tuple[str, str]] = set()
        if mode == "pro" and account and (ready or stage not in {"idle", "failed"}):
            pair = (account, session_name)
            seen_pro.add(pair)
            pro_targets.append(pair)
        with self._lock:
            pending_snapshot = list(self._touched_pro_sessions)
        for item in pending_snapshot:
            if not isinstance(item, dict):
                continue
            p_acc = str(item.get("account") or "").strip()
            p_sess = str(item.get("session_name") or "").strip()
            if p_acc and (p_acc, p_sess) not in seen_pro:
                seen_pro.add((p_acc, p_sess))
                pro_targets.append((p_acc, p_sess))
        for p_acc, p_sess in pro_targets:
            with contextlib.suppress(Exception):
                self.adapter.stop_runtime(account=p_acc, session_name=p_sess or None)
        if pending_snapshot:
            self.clear_all_pending_pro()

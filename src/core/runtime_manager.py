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
        DEFAULT_MMPROJ_FILE,
        DEFAULT_MMPROJ_REPO,
        DEFAULT_MODEL_REPO,
        derive_model_alias,
        get_preset_by_repo,
        normalize_hf_repo_id,
        resolve_quant_patterns,
    )
    from .remote_qwen4_worker import build_remote_worker_script
    from .storage_utils import atomic_write_json, safe_read_json
    from .upstream_client import normalize_base_url
except (ImportError, ValueError):
    from core.model_catalog import (  # type: ignore
        DEFAULT_MMPROJ_FILE,
        DEFAULT_MMPROJ_REPO,
        DEFAULT_MODEL_REPO,
        derive_model_alias,
        get_preset_by_repo,
        normalize_hf_repo_id,
        resolve_quant_patterns,
    )
    from core.remote_qwen4_worker import build_remote_worker_script  # type: ignore
    from core.storage_utils import atomic_write_json, safe_read_json  # type: ignore
    from core.upstream_client import normalize_base_url  # type: ignore

PRO_ALLOWED_GPUS = ("L4", "T4", "A100", "G4", "H100")
FREE_ALLOWED_GPUS = ("T4",)
ALLOWED_QUANTS = ("UD-IQ2_XXS", "UD-IQ3_XXS", "UD-Q2_K_XL", "UD-Q3_K_XL", "Q4_K_M")
_LLAMA_TAG_RE = re.compile(r"^[A-Za-z0-9._-]{1,40}$")

_STAGE_PLAIN_MAP = {
    "idle": "待机中（尚未连接推理引擎）",
    "provisioning": "正在向 Google Colab 申请 GPU 算力节点...",
    "uploading": "正在上传 Qwen4 远端启动器到云端容器...",
    "downloading_engine": "正在下载免编译 llama.cpp (CUDA 12.8) 推理引擎...",
    "downloading_model": "正在拉取 Qwen4-35B-A3B 量化模型权重（首次约需 2~5 分钟）...",
    "starting_server": "正在启动 llama-server 并启用 Engram CPU 卸载...",
    "loading_model": "正在将骨干参数载入显存、Engram 表映射至内存/磁盘...",
    "warming_up": "正在执行 1-token 内存热身（加速首轮对话）...",
    "starting_tunnel": "正在建立加密流式隧道以连接本地网关...",
    "ready": "推理服务在线就绪（可对话 / Agent / 外部 API 接入）",
    "stopping": "正在释放云端算力节点...",
    "failed": "部署或连接失败（请展开日志排查）",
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
        self.cfg = cfg
        self._probe_fn = probe_fn

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._deploy_cancel_event = threading.Event()
        self._deploy_gen = 0
        self._deploy_thread: Optional[threading.Thread] = None
        self._allocated_runtime: Optional[tuple[str, str]] = None
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._hb_consecutive_failures = 0
        self._relay_inflight = 0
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
            "enable_tunnel": True,
            "llama_tag": str(cfg.get("llama_tag") or "b13090"),
            "mtp_enabled": False,
            "mtp_draft_max": int(cfg.get("default_mtp_draft_max") if cfg.get("default_mtp_draft_max") is not None else 3),
            "kv_cache_type": str(cfg.get("default_kv_cache_type") or "q8_0"),
            "sampling_profile": str(cfg.get("default_sampling_profile") or "chat"),
            "cache_ram_mb": 4096,
            "coding_mode": False,
            "transport": "",  # direct | tunnel | kernel_relay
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
            "error": "",
        }
        self._restore_persisted_direct()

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
                with open(self.deploy_log_file, "a", encoding="utf-8") as fh:
                    fh.write(f"[{ts_full}] [{level.upper()}] {plain_msg}")
                    if raw_text != plain_msg:
                        fh.write(f" | RAW: {raw_text}")
                    fh.write("\n")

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

    def get_public_status(self) -> Dict[str, Any]:
        with self._lock:
            st = dict(self._state)
        # Never leak secret upstream bearer key in general status responses
        st["has_api_key"] = bool(st.pop("api_key", ""))
        st["plain_stage"] = _STAGE_PLAIN_MAP.get(st["stage"], st["stage"])
        idle_sec = max(0.0, time.time() - float(st.get("last_activity_at") or time.time()))
        st["idle_seconds"] = int(idle_sec)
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
                "gpu_name": "External / Local Endpoint",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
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
        is_qwen4 = bool(payload.get("is_qwen4", "qwen4" in model_repo.lower()))

        def _opt_int(raw_val: Any, default_val: int) -> int:
            if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
                return int(default_val)
            return int(raw_val)

        if mode == "free":
            gpu = "T4"
            high_mem = False
            default_q = (preset["default_quant_free"] if preset else str(self.cfg.get("default_quant_free") or "UD-IQ2_XXS"))
            quant = str(payload.get("quant") or default_q).strip()
            default_ctx = 32768 if coding_mode else int(self.cfg.get("default_ctx_free") or 8192)
            ctx_size = _opt_int(payload.get("ctx_size"), default_ctx)
            def_vis = False if coding_mode else bool(self.cfg.get("default_enable_vision_free", False))
            enable_vision = bool(payload.get("enable_vision", def_vis))
            default_kv = "q4_0" if coding_mode else str(self.cfg.get("default_kv_cache_type") or "q8_0")
            default_cache_ram = 4096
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
        if quant.lower() == "mtp" or quant.lower().startswith("mtp/") or quant.lower().startswith("mtp-"):
            raise ValueError("MTP 为独立投机预测草稿头，不能直接作为主模型权重部署，请选择正式量化档位（如 UD-IQ2_XXS / UD-IQ2_XS）")
        ctx_size = max(2048, min(ctx_size, 131072))

        kv_cache_type = str(payload.get("kv_cache_type") or default_kv).strip().lower()
        if kv_cache_type not in {"q8_0", "q4_0", "f16"}:
            raise ValueError(f"不支持的 KV Cache 量化类型: {kv_cache_type}")

        default_sampling = "coding" if coding_mode else str(self.cfg.get("default_sampling_profile") or "chat")
        sampling_profile = str(payload.get("sampling_profile") or default_sampling).strip().lower()
        if sampling_profile not in {"chat", "coding"}:
            raise ValueError(f"不支持的采样模式: {sampling_profile}")

        default_mtp = int(self.cfg.get("default_mtp_draft_max") if self.cfg.get("default_mtp_draft_max") is not None else 3)
        if not is_qwen4:
            default_mtp = 0
        mtp_draft_max = max(0, min(_opt_int(payload.get("mtp_draft_max"), default_mtp), 4))

        cache_ram_mb = max(0, min(_opt_int(payload.get("cache_ram_mb"), default_cache_ram), 6144 if mode == "free" else 24576))

        llama_tag = str(payload.get("llama_tag") or self.cfg.get("llama_tag") or "b13090").strip()
        if not _LLAMA_TAG_RE.fullmatch(llama_tag):
            raise ValueError(f"非法的 llama.cpp 版本标签: {llama_tag}")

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
            "is_qwen4": is_qwen4,
            "ctx_size": ctx_size,
            "enable_vision": enable_vision,
            "enable_tunnel": bool(payload.get("enable_tunnel", True)),
            "coding_mode": coding_mode,
            "mtp_draft_max": mtp_draft_max,
            "kv_cache_type": kv_cache_type,
            "sampling_profile": sampling_profile,
            "cache_ram_mb": cache_ram_mb,
            "llama_tag": llama_tag,
            "session_name": str(payload.get("session_name") or self.cfg.get("default_session_name") or "qwen4-studio").strip(),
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
        prev_needs_release = False

        with self._lock:
            prev_thread = self._deploy_thread
            prev_was_alive = bool(prev_thread is not None and prev_thread.is_alive())
            if prev_was_alive and not force_replace:
                raise RuntimeError("已有部署任务正在进行中，请等待完成或先停止当前任务。")

            prev_mode = str(self._state.get("mode") or "")
            prev_account = str(self._state.get("account") or "")
            prev_session = str(self._state.get("session_name") or "")
            prev_ready = bool(self._state.get("ready"))
            prev_stage = str(self._state.get("stage") or "idle")
            prev_needs_release = bool(
                prev_mode in {"free", "pro"}
                and prev_account
                and (prev_ready or prev_stage not in {"idle", "failed"})
            )

            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            deploy_gen = self._deploy_gen
            if prev_was_alive or prev_needs_release:
                self._state["stage"] = "stopping"
                self._state["ready"] = False

        if prev_was_alive and prev_thread is not None:
            self.append_log("检测到重新部署请求，正在取消旧部署任务并释放已占用的云端算力...", level="warn")
            prev_thread.join(timeout=5.0)
            leftover: Optional[tuple[str, str]] = None
            with self._lock:
                if self._allocated_runtime is not None:
                    leftover = self._allocated_runtime
                    self._allocated_runtime = None
            if leftover is not None:
                self._safe_release_runtime(
                    leftover[0],
                    leftover[1],
                    f"旧部署替换清理，释放原 Colab 节点 [{leftover[0]}]...",
                )
        elif prev_needs_release:
            with self._lock:
                self._allocated_runtime = None
            self._safe_release_runtime(
                prev_account,
                prev_session,
                f"重新部署前自动释放原 {prev_mode.upper()} 节点 [{prev_account}] 以防算力/CCU 泄漏...",
            )

        with self._lock:
            if self._stop_event.is_set() or self._deploy_gen != deploy_gen:
                raise RuntimeError("部署请求已被新的操作取消，请重试。")
            cancel_ev = threading.Event()
            self._deploy_cancel_event = cancel_ev
            self._state.update({
                "mode": plan["mode"],
                "stage": "provisioning",
                "ready": False,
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
                "llama_tag": plan["llama_tag"],
                "mtp_enabled": bool(plan["mtp_draft_max"] > 0 and plan["is_qwen4"]),
                "mtp_draft_max": plan["mtp_draft_max"],
                "kv_cache_type": plan["kv_cache_type"],
                "sampling_profile": plan["sampling_profile"],
                "cache_ram_mb": plan["cache_ram_mb"],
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
                "last_activity_at": time.time(),
                "error": "",
            })

            self.append_log(
                f"开始部署 Qwen4-35B-A3B：模式={plan['mode'].upper()}，显卡={plan['gpu']}，量化={plan['quant']}，上下文={plan['ctx_size']}",
                f"DEPLOY PLAN: {json.dumps({**plan, 'accounts': plan['accounts']}, ensure_ascii=False)}",
            )
            t = threading.Thread(
                target=self._deploy_worker_loop,
                args=(plan, session_secret, deploy_gen, cancel_ev),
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
            self.adapter.stop_runtime(account=account, session_name=session_name, stop_all_for_account=False)

    def _deploy_worker_loop(
        self,
        plan: Dict[str, Any],
        session_secret: str,
        deploy_gen: int,
        cancel_ev: threading.Event,
    ) -> None:
        worker_cfg = {
            "llama_tag": str(plan.get("llama_tag") or self.cfg.get("llama_tag") or "b13090"),
            "llama_port": int(self.cfg.get("llama_port") or 8081),
            "model_repo": plan["model_repo"],
            "quant": plan["quant"],
            "download_patterns": plan["download_patterns"],
            "mmproj_repo": plan["mmproj_repo"],
            "mmproj_file": plan["mmproj_file"],
            "is_qwen4": plan["is_qwen4"],
            "ctx_size": plan["ctx_size"],
            "enable_vision": plan["enable_vision"],
            "enable_tunnel": plan["enable_tunnel"],
            "mtp_draft_max": plan["mtp_draft_max"],
            "kv_cache_type": plan["kv_cache_type"],
            "sampling_profile": plan["sampling_profile"],
            "cache_ram_mb": plan["cache_ram_mb"],
            "api_key": session_secret,
            "model_alias": plan["model_alias"],
        }
        script_text = build_remote_worker_script(worker_cfg)
        last_err = ""
        poll_timeout_sec = max(10.0, float(self.cfg.get("deploy_timeout_sec") or 1200.0))
        poll_interval_sec = max(0.05, float(self.cfg.get("deploy_poll_interval_sec") or 10.0))

        for acc_idx, acc in enumerate(plan["accounts"]):
            if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                return
            self.append_log(
                f"正在向账号 [{acc}] 申请 {plan['gpu']} 运行时...",
                f"create_runtime(account={acc}, gpu={plan['gpu']}, high_mem={plan['high_mem']})",
            )
            try:
                self.adapter.create_runtime(
                    account=acc,
                    session_name=plan["session_name"],
                    gpu=plan["gpu"],
                    high_mem=plan["high_mem"],
                    auto_failover=False,
                )
            except Exception as exc:
                err_txt = str(exc)
                if "already exists" in err_txt.lower() and not self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    self.append_log(
                        f"检测到账号 [{acc}] 存在上次残留的同名会话 '{plan['session_name']}'，自动清理后重新申请...",
                        f"Cleaning stale session on {acc}: {err_txt}",
                        level="warn",
                    )
                    with contextlib.suppress(Exception):
                        self.adapter.stop_runtime(
                            account=acc,
                            session_name=plan["session_name"],
                            stop_all_for_account=False,
                        )
                    cancel_ev.wait(0.15)
                    if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                        return
                    try:
                        self.adapter.create_runtime(
                            account=acc,
                            session_name=plan["session_name"],
                            gpu=plan["gpu"],
                            high_mem=plan["high_mem"],
                            auto_failover=False,
                        )
                    except Exception as retry_exc:
                        last_err = str(retry_exc)
                        self.append_log(
                            f"账号 [{acc}] 清理重试后仍申请失败，尝试池内下一个账号...",
                            f"create_runtime retry failed on {acc}: {retry_exc}",
                            level="warn",
                        )
                        continue
                else:
                    last_err = err_txt
                    self.append_log(f"账号 [{acc}] 申请失败，尝试池内下一个账号...", f"create_runtime failed on {acc}: {exc}", level="warn")
                    continue

            if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放刚分配的 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                return

            stale_gen = False
            with self._lock:
                if self._deploy_gen != deploy_gen:
                    stale_gen = True
                else:
                    self._allocated_runtime = (acc, plan["session_name"])
                    self._state.update({
                        "account": acc,
                        "stage": "uploading",
                        "message": f"已获得 [{acc}] 算力，正在上传部署脚本...",
                    })
            if stale_gen:
                self._safe_release_runtime(acc, plan["session_name"], f"部署代际已过期，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                return

            try:
                with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
                    tf.write(script_text)
                    local_tmp = Path(tf.name)
                try:
                    self.adapter.exec_code(
                        code="import os; os.makedirs('/content/qwen4_studio', exist_ok=True)",
                        account=acc,
                        session_name=plan["session_name"],
                        timeout_sec=30.0,
                    )
                    self.adapter.upload_file(
                        local_path=str(local_tmp),
                        remote_path="content/qwen4_studio/worker.py",
                        account=acc,
                        session_name=plan["session_name"],
                    )
                finally:
                    with contextlib.suppress(OSError):
                        local_tmp.unlink()

                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                    return

                launch_code = (
                    "import subprocess\n"
                    "with open('/content/qwen4_studio/worker_boot.log', 'w', encoding='utf-8') as fp:\n"
                    "    p = subprocess.Popen(\n"
                    "        ['python3', '/content/qwen4_studio/worker.py'],\n"
                    "        stdin=subprocess.DEVNULL,\n"
                    "        stdout=fp,\n"
                    "        stderr=subprocess.STDOUT,\n"
                    "        start_new_session=True,\n"
                    "    )\n"
                    "print('WORKER_PID=' + str(p.pid))\n"
                )
                self.adapter.exec_code(
                    code=launch_code,
                    account=acc,
                    session_name=plan["session_name"],
                    timeout_sec=30.0,
                )
                self.append_log(
                    "远端部署器已在后台启动，正在实时追踪下载与显存装载进度...",
                    f"Started /content/qwen4_studio/worker.py on {acc}",
                )
            except Exception as exc:
                last_err = str(exc)
                self.append_log(f"账号 [{acc}] 上传/启动远端脚本失败: {exc}", level="error")
                self._safe_release_runtime(acc, plan["session_name"], f"部署异常，自动释放 [{acc}] 运行时...", owner_deploy_gen=deploy_gen)
                if plan["mode"] == "free" and acc_idx < len(plan["accounts"]) - 1:
                    self.append_log("Free 池自动切换下一个候选账号重试...", level="warn")
                    continue
                with self._lock:
                    if self._deploy_gen == deploy_gen:
                        self._state.update({"stage": "failed", "ready": False, "message": f"上传/启动远端脚本失败: {exc}", "error": last_err})
                return

            # Poll remote status.json until ready, failed, cancelled, or timed out
            deadline = time.monotonic() + poll_timeout_sec
            last_stage = ""
            last_boot_diag = ""
            account_failed = False
            while time.monotonic() < deadline and not self._is_deploy_cancelled(deploy_gen, cancel_ev):
                st = self._poll_remote_status_once(acc, plan["session_name"], expected_deploy_gen=deploy_gen)
                if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                    self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                    return
                if st:
                    stage = str(st.get("stage") or "")
                    msg = str(st.get("message") or "")
                    if not stage and isinstance(st.get("remote_logs"), dict):
                        diag_str = json.dumps(st["remote_logs"], ensure_ascii=False)
                        if diag_str != last_boot_diag:
                            self.append_log("远端启动器尚未写入 status.json，已采集启动日志供排查", f"REMOTE BOOT LOGS: {diag_str}", level="warn")
                            last_boot_diag = diag_str
                    if stage and stage != last_stage:
                        self.append_log(msg or _STAGE_PLAIN_MAP.get(stage, stage), f"REMOTE STAGE={stage} {json.dumps(st, ensure_ascii=False)}")
                        last_stage = stage
                    if stage == "ready":
                        tunnel_url = str(st.get("tunnel_url") or "")
                        transport = str(st.get("transport") or ("tunnel" if tunnel_url else "kernel_relay"))
                        stale_ready = False
                        with self._lock:
                            if self._deploy_gen != deploy_gen:
                                stale_ready = True
                            else:
                                self._hb_consecutive_failures = 0
                                self._state.update({
                                    "stage": "ready",
                                    "ready": True,
                                    "message": msg or "Qwen4-35B-A3B 推理服务已就绪",
                                    "transport": transport,
                                    "base_url": tunnel_url,
                                    "llama_tag": str(st.get("llama_tag") or plan.get("llama_tag") or "b13090"),
                                    "ctx_size": int(st.get("ctx_size") or plan.get("ctx_size") or 8192),
                                    "mtp_enabled": bool(st.get("mtp_enabled", plan.get("mtp_draft_max", 0) > 0)),
                                    "mtp_draft_max": int(st.get("mtp_draft_max") if st.get("mtp_draft_max") is not None else plan.get("mtp_draft_max", 0)),
                                    "mtp_fallback_warning": str(st.get("mtp_fallback_warning") or ""),
                                    "oom_fallback_warning": str(st.get("oom_fallback_warning") or ""),
                                    "kv_cache_type": str(st.get("kv_cache_type") or plan.get("kv_cache_type") or "q8_0"),
                                    "sampling_profile": str(st.get("sampling_profile") or plan.get("sampling_profile") or "chat"),
                                    "cache_ram_mb": int(st.get("cache_ram_mb") if st.get("cache_ram_mb") is not None else plan.get("cache_ram_mb", 4096)),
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
                            self._safe_release_runtime(acc, plan["session_name"], f"部署代际已过期，释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                            return
                        if st.get("mtp_fallback_warning"):
                            self.append_log(str(st["mtp_fallback_warning"]), level="warn")
                        if st.get("oom_fallback_warning"):
                            self.append_log(str(st["oom_fallback_warning"]), level="warn")
                        if st.get("warmup_warning"):
                            self.append_log(str(st["warmup_warning"]), level="warn")
                        self._ensure_heartbeat_thread()
                        return
                    if stage == "failed":
                        last_err = str(st.get("error") or msg or "远端部署失败")
                        self.append_log(f"账号 [{acc}] 远端部署失败：{last_err}", level="error")
                        self._safe_release_runtime(acc, plan["session_name"], f"远端部署失败，自动释放 [{acc}] 运行时以防资源泄漏...", owner_deploy_gen=deploy_gen)
                        account_failed = True
                        break
                cancel_ev.wait(poll_interval_sec)

            if self._is_deploy_cancelled(deploy_gen, cancel_ev):
                self._safe_release_runtime(acc, plan["session_name"], f"部署已取消，自动释放 [{acc}] 节点...", owner_deploy_gen=deploy_gen)
                return

            if not account_failed:
                # Timed out waiting for ready
                last_err = "DEPLOY_TIMEOUT"
                self._safe_release_runtime(acc, plan["session_name"], f"等待 [{acc}] 远端部署超时，自动释放运行时以止损...", owner_deploy_gen=deploy_gen)

            if plan["mode"] == "free" and acc_idx < len(plan["accounts"]) - 1:
                self.append_log("Free 池自动切换下一个候选账号重试...", level="warn")
                continue

            with self._lock:
                if self._deploy_gen == deploy_gen:
                    fail_msg = "等待远端部署就绪超时（20分钟）" if last_err == "DEPLOY_TIMEOUT" else f"部署失败：{last_err}"
                    self._state.update({"stage": "failed", "ready": False, "message": fail_msg, "error": last_err})
            return

        with self._lock:
            if self._deploy_gen == deploy_gen:
                self._state.update({
                    "stage": "failed",
                    "ready": False,
                    "message": f"未能申请到可用 GPU 运行时：{last_err}",
                    "error": last_err,
                })
        self.append_log(f"所有候选账号均未能完成部署：{last_err}", level="error")

    def _poll_remote_status_once(
        self,
        account: str,
        session_name: str,
        *,
        expected_deploy_gen: Optional[int] = None,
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
                        liveness_log: Optional[tuple[str, str]] = None
                        with self._lock:
                            if expected_deploy_gen is not None and self._deploy_gen != expected_deploy_gen:
                                return None
                            if self._state["stage"] in {"idle", "stopping"}:
                                return None
                            self._hb_consecutive_failures = 0
                            if check_liveness and parsed.get("llama_alive") is False:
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
                                if check_liveness and self._state.get("transport") == "tunnel" and parsed.get("tunnel_alive") is False:
                                    self._state["transport"] = "kernel_relay"
                                    self._state["base_url"] = ""
                                    self._state["message"] = "Cloudflared 隧道已断开，已自动切换至内核中继模式兜底"
                                    liveness_log = ("warn", "心跳探活发现 Cloudflared 隧道进程已退出，已自动切换至内核中继模式兜底。")
                                if parsed.get("gpu_name"):
                                    self._state["gpu_name"] = str(parsed["gpu_name"])
                                if parsed.get("vram_total_mb"):
                                    self._state["vram_used_mb"] = int(parsed.get("vram_used_mb") or 0)
                                    self._state["vram_total_mb"] = int(parsed.get("vram_total_mb") or 0)
                                if parsed.get("ram_total_gb"):
                                    self._state["ram_used_gb"] = float(parsed.get("ram_used_gb") or 0.0)
                                    self._state["ram_total_gb"] = float(parsed.get("ram_total_gb") or 0.0)
                                self._state["last_heartbeat_at"] = time.time()
                        if liveness_log is not None:
                            self.append_log(liveness_log[1], level=liveness_log[0])
                        return parsed
        except Exception as exc:
            self.append_log(f"心跳轮询出现波动：{exc}", level="warn")
            if check_liveness:
                lost_now = False
                with self._lock:
                    if expected_deploy_gen is None or self._deploy_gen == expected_deploy_gen:
                        if self._state.get("ready"):
                            self._hb_consecutive_failures += 1
                            if self._hb_consecutive_failures >= 3:
                                self._state.update({
                                    "stage": "failed",
                                    "ready": False,
                                    "error": "HEARTBEAT_LOST",
                                    "message": "Colab 运行时心跳连续 3 次失联（可能已被回收或断网），请重新部署。",
                                })
                                lost_now = True
                if lost_now:
                    self.append_log("Colab 心跳连续 3 次失联，已将服务标记为离线失败以防假绿灯。", level="error")
        return None

    def _ensure_heartbeat_thread(self) -> None:
        with self._lock:
            if self._heartbeat_thread is not None and self._heartbeat_thread.is_alive():
                return
            t = threading.Thread(target=self._heartbeat_loop, name="qwen4-heartbeat", daemon=True)
            self._heartbeat_thread = t
            t.start()

    def _heartbeat_loop(self) -> None:
        interval = max(30.0, float(self.cfg.get("heartbeat_interval_sec") or 120.0))
        while not self._stop_event.wait(min(15.0, interval)):
            with self._lock:
                mode = self._state["mode"]
                ready = self._state["ready"]
                account = self._state["account"]
                session_name = self._state["session_name"]
                last_hb = float(self._state["last_heartbeat_at"] or 0.0)
                last_act = float(self._state["last_activity_at"] or time.time())
                pro_limit = int(self._state["pro_idle_stop_minutes"] or 30) * 60
                hb_gen = self._deploy_gen

            if not ready or mode not in {"free", "pro"} or not account:
                continue

            if mode == "pro" and pro_limit > 0 and (time.time() - last_act) >= pro_limit:
                self.append_log("Pro 节点闲置已达设定时长，自动停机释放以节约 CCU...", level="warn")
                with contextlib.suppress(Exception):
                    self.stop_active_runtime(release_colab=True)
                continue

            if (time.time() - last_hb) >= interval:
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
            self._state["stage"] = "stopping"
            self._state["ready"] = False

        if release_colab and mode in {"free", "pro"} and account:
            try:
                self.adapter.stop_runtime(account=account, session_name=session_name, stop_all_for_account=False)
                self.append_log(f"已释放 Colab 节点（账号: {account}, 会话: {session_name}）")
            except Exception as exc:
                self.append_log(f"释放 Colab 节点时提示：{exc}", level="warn")

        with self._lock:
            self._state.update({
                "stage": "idle",
                "ready": False,
                "message": "已断开/停止推理服务",
                "transport": "",
                "base_url": "",
                "api_key": "",
                "gpu_name": "",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "ram_used_gb": 0.0,
                "ram_total_gb": 0.0,
                "error": "",
            })
        return {"ok": True, "status": self.get_public_status()}

    def shutdown(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._deploy_cancel_event.set()
            self._deploy_gen += 1
            self._allocated_runtime = None
            mode = self._state["mode"]
            stage = self._state["stage"]
            ready = self._state["ready"]
            account = self._state["account"]
            session_name = self._state["session_name"]
        # Pro mode: always auto-release on exit if ready or mid-deploy to protect CCU
        if mode == "pro" and account and (ready or stage not in {"idle", "failed"}):
            with contextlib.suppress(Exception):
                self.adapter.stop_runtime(account=account, session_name=session_name)

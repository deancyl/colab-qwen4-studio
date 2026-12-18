"""Isolated subprocess JSON-RPC adapter communicating with sibling `colab-bridge`."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import weakref
from collections import deque
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

try:
    from .storage_utils import CREATE_NO_WINDOW, safe_decode
except (ImportError, ValueError):
    from core.storage_utils import CREATE_NO_WINDOW, safe_decode  # type: ignore

_WIN_ACCESS_RETRY_DELAYS: tuple[float, ...] = (0.15, 0.35, 0.75)
_SSL_RETRY_DELAYS: tuple[float, ...] = (1.5, 3.0, 5.0)
_IDEMPOTENT_ACTIONS = frozenset({
    "list_accounts",
    "list_runtimes",
    "stop_runtime",
    "upload_file",
    "download_file",
    "prepare_drive_docs",
    "drive_list_docs",
})


class BridgeAdapterError(RuntimeError):
    def __init__(self, message: str, code: str = "BRIDGE_ERROR", details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.details = details


def _venv_python(root: Path) -> Optional[Path]:
    for cand in (
        root / ".venv" / "Scripts" / "python.exe",
        root / ".venv" / "bin" / "python",
    ):
        if cand.is_file():
            return cand
    return None


def _is_transient_win_lock(text: str) -> bool:
    low = (text or "").lower()
    return any(tok in low for tok in ("winerror 5", "winerror 32", "permissionerror", "拒绝访问"))


def _is_transient_network_ssl(text: str) -> bool:
    low = (text or "").lower()
    return any(
        tok in low
        for tok in (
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
            "timed out",
        )
    )


def _is_transport_pool_error(text: str, code: str = "") -> bool:
    """Detect broken keep-alive / SSL / proxy transport errors that warrant evicting a persistent worker."""
    low = f"{code} {text}".lower()
    if _is_transient_network_ssl(low):
        return True
    return any(
        tok in low
        for tok in (
            "connection reset",
            "broken pipe",
            "chunkedencodingerror",
            "protocolerror",
            "incompleteread",
            "proxyerror",
            "proxy error",
            "cannot connect to proxy",
            "read timed out",
            "connecttimeout",
            "readtimeout",
            "httpsconnectionpool",
        )
    )


def detect_colab_cli_version(py_exe: Optional[Path]) -> Dict[str, Any]:
    """Zero-subprocess inspection of installed google-colab-cli version in colab-bridge's venv."""
    ver_str = ""
    if py_exe is not None:
        site_pkgs = py_exe.parent.parent / "Lib" / "site-packages"
        if not site_pkgs.is_dir():
            site_pkgs = py_exe.parent.parent / "lib"
        if site_pkgs.is_dir():
            for dist in site_pkgs.glob("google_colab_cli-*.dist-info"):
                name = dist.name
                if name.startswith("google_colab_cli-") and name.endswith(".dist-info"):
                    ver_str = name[len("google_colab_cli-") : -len(".dist-info")]
                    break
    outdated = False
    if ver_str:
        try:
            parts = tuple(int(p) for p in ver_str.split(".")[:3] if p.isdigit())
            outdated = bool(parts) and parts < (0, 8, 1)
        except Exception:
            outdated = False
    return {"version": ver_str or "unknown", "outdated": outdated, "min_required": "0.8.1"}


class _PersistentBridgeWorker:
    """Single long-lived `bridge_worker_cli.py --serve` subprocess communicating via NDJSON."""

    def __init__(
        self,
        python_exe: str,
        worker_cli: str,
        env: Dict[str, str],
        config_key: Tuple[str, ...],
        cwd: Optional[str] = None,
    ) -> None:
        self.config_key = config_key
        self.last_used_mono = time.monotonic()
        self._closed = False
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.DEVNULL,
            "env": env,
        }
        if cwd:
            kwargs["cwd"] = cwd
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["creationflags"] = CREATE_NO_WINDOW
            kwargs["startupinfo"] = si
        self._proc = subprocess.Popen([python_exe, worker_cli, "--serve"], **kwargs)
        self._resp_q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, daemon=True)
        self._reader.start()

    def _read_loop(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._resp_q.put(None)
            return
        try:
            for raw in stdout:
                line = safe_decode(raw).strip()
                if line:
                    self._resp_q.put(line)
        except Exception:
            pass
        finally:
            self._resp_q.put(None)

    def is_alive(self) -> bool:
        return (not self._closed) and (self._proc.poll() is None)

    def call(self, action: str, params: Dict[str, Any], timeout_sec: float) -> Dict[str, Any]:
        if not self.is_alive() or self._proc.stdin is None:
            raise BridgeAdapterError("常驻 bridge worker 已退出", code="RPC_PROCESS_ERROR")
        req_id = uuid.uuid4().hex[:12]
        line = json.dumps({"id": req_id, "action": action, "params": params}, ensure_ascii=False) + "\n"
        try:
            self._proc.stdin.write(line.encode("utf-8"))
            self._proc.stdin.flush()
        except OSError as exc:
            self.kill()
            raise BridgeAdapterError(f"写入常驻 bridge worker 失败: {exc}", code="RPC_PROCESS_ERROR") from exc

        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                raise BridgeAdapterError(f"Colab Bridge 操作超时 ({action}, {timeout_sec:.0f}s)", code="BRIDGE_TIMEOUT")
            try:
                raw_resp = self._resp_q.get(timeout=rem)
            except queue.Empty as exc:
                self.kill()
                raise BridgeAdapterError(f"Colab Bridge 操作超时 ({action}, {timeout_sec:.0f}s)", code="BRIDGE_TIMEOUT") from exc
            if raw_resp is None:
                rc = self._proc.poll()
                self.kill()
                raise BridgeAdapterError(f"常驻 bridge worker 意外退出 (rc={rc})", code="RPC_PROCESS_ERROR")
            try:
                parsed = json.loads(raw_resp)
            except json.JSONDecodeError:
                continue
            if not isinstance(parsed, dict):
                continue
            resp_id = parsed.get("id")
            if resp_id is not None and resp_id != req_id:
                continue
            self.last_used_mono = time.monotonic()
            return parsed

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"id": "bye", "action": "__shutdown__", "params": {}}).encode("utf-8") + b"\n")
                self._proc.stdin.flush()
                self._proc.stdin.close()
        with contextlib.suppress(Exception):
            self._proc.wait(timeout=1.5)
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        with contextlib.suppress(Exception):
            if self._proc.stdout is not None:
                self._proc.stdout.close()

    def kill(self) -> None:
        self._closed = True
        with contextlib.suppress(Exception):
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        if self._proc.poll() is None:
            with contextlib.suppress(Exception):
                self._proc.kill()
                self._proc.wait(timeout=1.0)
        with contextlib.suppress(Exception):
            if self._proc.stdout is not None:
                self._proc.stdout.close()


class _PersistentBridgeWorkerPool:
    """Thread-safe pool of warm `--serve` workers with automatic eviction on transport/process errors."""

    def __init__(self, max_workers: int = 4, idle_ttl_sec: float = 300.0) -> None:
        self.max_workers = max(1, int(max_workers))
        self.idle_ttl_sec = max(30.0, float(idle_ttl_sec))
        self._lock = threading.Lock()
        self._idle: deque[_PersistentBridgeWorker] = deque()

    def acquire(
        self,
        python_exe: str,
        worker_cli: str,
        env: Dict[str, str],
        config_key: Tuple[str, ...],
        cwd: str,
    ) -> _PersistentBridgeWorker:
        now = time.monotonic()
        with self._lock:
            while self._idle:
                w = self._idle.pop()
                if (
                    w.is_alive()
                    and w.config_key == config_key
                    and (now - w.last_used_mono) <= self.idle_ttl_sec
                ):
                    return w
                w.close()
        return _PersistentBridgeWorker(python_exe, worker_cli, env, config_key, cwd=cwd)

    def release(self, worker: _PersistentBridgeWorker, *, healthy: bool = True) -> None:
        if not healthy or not worker.is_alive():
            worker.close()
            return
        with self._lock:
            if len(self._idle) >= self.max_workers:
                worker.close()
                return
            self._idle.append(worker)

    def close_all(self) -> None:
        with self._lock:
            workers = list(self._idle)
            self._idle.clear()
        for w in workers:
            with contextlib.suppress(Exception):
                w.close()


class ColabBridgeAdapter:
    """Invokes sibling `tools/colab-bridge` via isolated JSON-RPC subprocess."""

    def __init__(
        self,
        base_dir: Path,
        bridge_dir_override: str = "",
        http_proxy: str = "",
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.bridge_dir_override = (bridge_dir_override or "").strip()
        self.http_proxy = (http_proxy or "").strip()
        self.worker_cli = Path(__file__).resolve().parent / "bridge_worker_cli.py"
        self._stream_lock = threading.Lock()
        self._stream_proc: Optional[subprocess.Popen] = None
        self._stream_key: Optional[Tuple[str, str]] = None
        self._stream_stderr_fp: Any = None
        self._stream_stderr_path: Optional[Path] = None
        self._worker_pool = _PersistentBridgeWorkerPool(max_workers=4, idle_ttl_sec=300.0)
        self._use_persistent_pool = True
        self._finalizer = weakref.finalize(self, self._worker_pool.close_all)
        atexit.register(self._worker_pool.close_all)

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.close_stream_daemon()
        with contextlib.suppress(Exception):
            self._worker_pool.close_all()

    def get_cli_version(self) -> Dict[str, Any]:
        try:
            _home, _src_dir, py_exe = self._resolve_runtime()
            return detect_colab_cli_version(py_exe)
        except Exception:
            return {"version": "unknown", "outdated": False, "min_required": "0.8.1"}

    def _resolve_runtime(self) -> Tuple[Path, Path, Path]:
        candidates: List[Path] = []
        if self.bridge_dir_override:
            candidates.append(Path(self.bridge_dir_override).expanduser().resolve())
        candidates.append((self.base_dir.parent / "colab-bridge").resolve())
        candidates.append((self.base_dir / "vendor" / "colab-bridge").resolve())

        for cand in candidates:
            src_dir = cand / "src"
            py_exe = _venv_python(cand)
            if src_dir.is_dir() and py_exe is not None:
                return cand, src_dir, py_exe

        # Fallback: sibling src exists, try current python if google-colab-cli installed
        for cand in candidates:
            src_dir = cand / "src"
            if src_dir.is_dir():
                return cand, src_dir, Path(sys.executable)

        raise BridgeAdapterError(
            "未检测到可用的 colab-bridge 环境。请在工作区安装 tools/colab-bridge，或切换到「外部/本地直连」模式。",
            code="BRIDGE_NOT_FOUND",
        )

    def health_check(self) -> Dict[str, Any]:
        try:
            home, src_dir, py_exe = self._resolve_runtime()
            return {
                "ok": True,
                "bridge_home": str(home),
                "bridge_src": str(src_dir),
                "python": str(py_exe),
            }
        except BridgeAdapterError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}

    def _call(self, action: str, params: Optional[Dict[str, Any]] = None, timeout_sec: float = 90.0) -> Any:
        bridge_home, bridge_src, py_exe = self._resolve_runtime()
        env = os.environ.copy()
        env["COLAB_BRIDGE_HOME"] = str(bridge_home)
        env["COLAB_BRIDGE_SRC"] = str(bridge_src)
        env["PYTHONUTF8"] = "1"
        if self.http_proxy:
            env["HTTP_PROXY"] = self.http_proxy
            env["HTTPS_PROXY"] = self.http_proxy

        payload_bytes = json.dumps({"action": action, "params": params or {}}, ensure_ascii=False).encode("utf-8")
        cmd = [str(py_exe), str(self.worker_cli)]

        kwargs: Dict[str, Any] = {
            "input": payload_bytes,
            "capture_output": True,
            "timeout": max(15.0, float(timeout_sec)),
            "env": env,
            "cwd": str(bridge_home),
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["creationflags"] = CREATE_NO_WINDOW
            kwargs["startupinfo"] = si

        can_retry = action in _IDEMPOTENT_ACTIONS
        max_retries = max(len(_WIN_ACCESS_RETRY_DELAYS), len(_SSL_RETRY_DELAYS)) if can_retry else 0
        config_key = (str(py_exe), str(self.worker_cli), str(bridge_home), str(bridge_src), self.http_proxy)
        last_err: Optional[BridgeAdapterError] = None
        for attempt in range(max_retries + 1):
            if self._use_persistent_pool:
                worker: Optional[_PersistentBridgeWorker] = None
                healthy = False
                is_transport_err = False
                try:
                    worker = self._worker_pool.acquire(str(py_exe), str(self.worker_cli), env, config_key, str(bridge_home))
                    parsed = worker.call(action, params or {}, timeout_sec=max(15.0, float(timeout_sec)))
                    if parsed.get("ok") is True:
                        healthy = True
                        return parsed.get("data")
                    msg = str(parsed.get("error") or "Unknown bridge error").strip()
                    code = str(parsed.get("code") or "BRIDGE_ERROR")
                    details = parsed.get("details")
                    is_transport_err = _is_transport_pool_error(msg, code)
                    healthy = not is_transport_err
                    last_err = BridgeAdapterError(msg, code=code, details=details)
                except BridgeAdapterError as exc:
                    healthy = False
                    last_err = exc
                    if exc.code == "RPC_PROCESS_ERROR" and can_retry and attempt == 0:
                        time.sleep(0.1)
                        continue
                except OSError as exc:
                    healthy = False
                    raise BridgeAdapterError(f"无法启动 Colab Bridge 子进程: {exc}", code="BRIDGE_SPAWN_ERROR") from exc
                finally:
                    if worker is not None:
                        self._worker_pool.release(worker, healthy=healthy)

                if can_retry and attempt < len(_WIN_ACCESS_RETRY_DELAYS) and _is_transient_win_lock(str(last_err)):
                    time.sleep(_WIN_ACCESS_RETRY_DELAYS[attempt])
                    continue
                if can_retry and is_transport_err and attempt < len(_SSL_RETRY_DELAYS):
                    time.sleep(_SSL_RETRY_DELAYS[attempt])
                    continue
                raise last_err

            try:
                proc = subprocess.run(cmd, **kwargs)
            except subprocess.TimeoutExpired as exc:
                raise BridgeAdapterError(f"Colab Bridge 操作超时 ({action}, {timeout_sec:.0f}s)", code="BRIDGE_TIMEOUT") from exc
            except OSError as exc:
                raise BridgeAdapterError(f"无法启动 Colab Bridge 子进程: {exc}", code="BRIDGE_SPAWN_ERROR") from exc

            out = safe_decode(proc.stdout).strip()
            err = safe_decode(proc.stderr).strip()
            parsed: Optional[Dict[str, Any]] = None
            if out:
                with_lines = [ln for ln in out.splitlines() if ln.strip()]
                for candidate in (out, with_lines[-1] if with_lines else ""):
                    try:
                        obj = json.loads(candidate)
                        if isinstance(obj, dict):
                            parsed = obj
                            break
                    except Exception:
                        continue

            if proc.returncode == 0 and isinstance(parsed, dict) and parsed.get("ok") is True:
                return parsed.get("data")

            msg = (
                str(parsed.get("error") or "").strip()
                if isinstance(parsed, dict)
                else (err or out or f"exit_code={proc.returncode}")
            )
            code = str(parsed.get("code") or "BRIDGE_ERROR") if isinstance(parsed, dict) else "BRIDGE_ERROR"
            details = parsed.get("details") if isinstance(parsed, dict) else None
            last_err = BridgeAdapterError(msg, code=code, details=details)
            if can_retry and attempt < len(_WIN_ACCESS_RETRY_DELAYS) and _is_transient_win_lock(msg):
                time.sleep(_WIN_ACCESS_RETRY_DELAYS[attempt])
                continue
            if can_retry and attempt < len(_SSL_RETRY_DELAYS) and _is_transport_pool_error(msg, code):
                time.sleep(_SSL_RETRY_DELAYS[attempt])
                continue
            raise last_err

        raise last_err or BridgeAdapterError("Unknown bridge error")

    def list_accounts(self, refresh_usage: bool = False) -> Dict[str, Any]:
        res = self._call("list_accounts", {"refresh_usage": bool(refresh_usage)}, timeout_sec=60.0)
        return res if isinstance(res, dict) else {"accounts": []}

    def list_runtimes(self, account: Optional[str] = None, sync_remote: bool = True) -> Dict[str, Any]:
        res = self._call(
            "list_runtimes",
            {"account": account, "sync_remote": bool(sync_remote)},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {"runtimes": []}

    def create_runtime(
        self,
        *,
        account: Optional[str] = None,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        high_mem: bool = False,
        auto_failover: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "create_runtime",
            {
                "account": account,
                "session_name": session_name,
                "gpu": gpu,
                "high_mem": bool(high_mem),
                "auto_failover": bool(auto_failover),
                "assign_retries": 1,
            },
            timeout_sec=120.0,
        )
        return res if isinstance(res, dict) else {}

    def stop_runtime(
        self,
        *,
        account: str,
        session_name: Optional[str] = None,
        endpoint: Optional[str] = None,
        stop_all_for_account: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "stop_runtime",
            {
                "account": account,
                "session_name": session_name,
                "endpoint": endpoint,
                "stop_all_for_account": bool(stop_all_for_account),
            },
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}

    def upload_file(self, *, local_path: str, remote_path: str, account: str, session_name: Optional[str] = None) -> Dict[str, Any]:
        res = self._call(
            "upload_file",
            {
                "local_path": str(Path(local_path).resolve()),
                "remote_path": remote_path,
                "account": account,
                "session_name": session_name,
            },
            timeout_sec=120.0,
        )
        return res if isinstance(res, dict) else {}

    def exec_code(
        self,
        *,
        code: str,
        account: str,
        session_name: Optional[str] = None,
        timeout_sec: float = 120.0,
        auto_create: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "exec_code",
            {
                "code": code,
                "account": account,
                "session_name": session_name,
                "auto_create": bool(auto_create),
                "timeout_sec": float(timeout_sec),
            },
            timeout_sec=max(30.0, float(timeout_sec) + 25.0),
        )
        return res if isinstance(res, dict) else {}

    def _close_stream_daemon_unlocked(self) -> None:
        proc = self._stream_proc
        self._stream_proc = None
        self._stream_key = None
        stderr_fp = self._stream_stderr_fp
        stderr_path = self._stream_stderr_path
        self._stream_stderr_fp = None
        self._stream_stderr_path = None
        if proc is not None:
            try:
                if proc.stdin is not None and proc.poll() is None:
                    proc.stdin.write(b'{"cmd": "close"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            for stream_attr in ("stdout", "stderr"):
                try:
                    st = getattr(proc, stream_attr, None)
                    if st is not None:
                        st.close()
                except Exception:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=2)
                except Exception:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
        if stderr_fp is not None:
            with contextlib.suppress(Exception):
                stderr_fp.close()
        if stderr_path is not None:
            with contextlib.suppress(OSError):
                if stderr_path.exists():
                    stderr_path.unlink()

    def close_stream_daemon(self) -> None:
        """Gracefully shut down the persistent kernel_relay WebSocket hot-line subprocess."""
        with self._stream_lock:
            self._close_stream_daemon_unlocked()

    def _ensure_stream_daemon_unlocked(self, account: str, session_name: Optional[str]) -> subprocess.Popen:
        key = (str(account or ""), str(session_name or ""))
        if self._stream_proc is not None and self._stream_proc.poll() is None and self._stream_key == key:
            return self._stream_proc
        self._close_stream_daemon_unlocked()

        bridge_home, bridge_src, py_exe = self._resolve_runtime()
        env = os.environ.copy()
        env["COLAB_BRIDGE_HOME"] = str(bridge_home)
        env["COLAB_BRIDGE_SRC"] = str(bridge_src)
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        if self.http_proxy:
            env["HTTP_PROXY"] = self.http_proxy
            env["HTTPS_PROXY"] = self.http_proxy

        stderr_fp = None
        stderr_path: Optional[Path] = None
        try:
            tmp_err = tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="q4_bridge_stream_",
                suffix=".log",
                delete=False,
            )
            stderr_fp = tmp_err
            stderr_path = Path(tmp_err.name)
        except Exception:
            stderr_fp = None
            stderr_path = None

        cmd = [str(py_exe), str(self.worker_cli), "--stream-daemon"]
        kwargs: Dict[str, Any] = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": stderr_fp if stderr_fp is not None else subprocess.DEVNULL,
            "env": env,
            "cwd": str(bridge_home),
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["creationflags"] = CREATE_NO_WINDOW
            kwargs["startupinfo"] = si

        try:
            proc = subprocess.Popen(cmd, **kwargs)
        except OSError as exc:
            if stderr_fp is not None:
                with contextlib.suppress(Exception):
                    stderr_fp.close()
            if stderr_path is not None:
                with contextlib.suppress(OSError):
                    stderr_path.unlink()
            raise BridgeAdapterError(f"无法启动 Colab Bridge 长驻流式守护进程: {exc}", code="BRIDGE_SPAWN_ERROR") from exc

        handshake = json.dumps(
            {"action": "stream_daemon", "params": {"account": account, "session_name": session_name}},
            ensure_ascii=False,
        ).encode("utf-8") + b"\n"
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(handshake)
            proc.stdin.flush()
            while True:
                raw_line = proc.stdout.readline()
                if not raw_line:
                    err_txt = ""
                    if stderr_path is not None:
                        with contextlib.suppress(Exception):
                            if stderr_fp is not None:
                                stderr_fp.flush()
                            err_txt = safe_decode(stderr_path.read_bytes()).strip()[-300:]
                    raise BridgeAdapterError(f"长驻流式守护进程意外退出: {err_txt or 'EOF'}", code="BRIDGE_STREAM_EOF")
                line = safe_decode(raw_line).strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                if ev.get("event") == "ready":
                    self._stream_proc = proc
                    self._stream_key = key
                    self._stream_stderr_fp = stderr_fp
                    self._stream_stderr_path = stderr_path
                    return proc
                if ev.get("event") == "error":
                    raise BridgeAdapterError(
                        str(ev.get("error") or "无法建立 Colab 长驻流式连接"),
                        code=str(ev.get("code") or "BRIDGE_STREAM_INIT_ERROR"),
                    )
        except Exception:
            self._stream_proc = proc
            self._stream_key = key
            self._stream_stderr_fp = stderr_fp
            self._stream_stderr_path = stderr_path
            self._close_stream_daemon_unlocked()
            raise

    def exec_code_stream(
        self,
        *,
        code: str,
        account: str,
        session_name: Optional[str] = None,
        timeout_sec: float = 260.0,
    ) -> Iterator[str]:
        """Execute Python on Colab and yield stdout fragments in real time via a persistent iopub WebSocket hot-line."""
        stream_retry_delays = (0.8, 1.8, 3.0)
        with self._stream_lock:
            for attempt in range(len(stream_retry_delays) + 1):
                req_id = uuid.uuid4().hex[:10]
                req_bytes = (
                    json.dumps(
                        {"req_id": req_id, "code": code, "timeout_sec": float(timeout_sec)},
                        ensure_ascii=False,
                    )
                    + "\n"
                ).encode("utf-8")
                yielded_any = False
                completed_cleanly = False
                try:
                    proc = self._ensure_stream_daemon_unlocked(account, session_name)
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(req_bytes)
                    proc.stdin.flush()
                    while True:
                        raw_line = proc.stdout.readline()
                        if not raw_line:
                            raise BridgeAdapterError("Colab 长驻流式连接中断 (EOF)", code="BRIDGE_STREAM_EOF")
                        line = safe_decode(raw_line).strip()
                        if not line:
                            continue
                        try:
                            ev = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        if ev.get("req_id") and str(ev.get("req_id")) != req_id:
                            continue
                        etype = str(ev.get("event") or "")
                        if etype == "stdout":
                            txt = str(ev.get("text") or "")
                            if txt:
                                yielded_any = True
                                yield txt
                        elif etype == "error":
                            if ev.get("fatal"):
                                self._close_stream_daemon_unlocked()
                            raise BridgeAdapterError(
                                str(ev.get("error") or "Colab 内核流式执行失败"),
                                code=str(ev.get("code") or "BRIDGE_STREAM_ERROR"),
                            )
                        elif etype == "done":
                            completed_cleanly = True
                            return
                except BridgeAdapterError as exc:
                    retryable = (
                        not yielded_any
                        and attempt < len(stream_retry_delays)
                        and (
                            exc.code in {"BRIDGE_STREAM_EOF", "BRIDGE_STREAM_INIT_ERROR"}
                            or _is_transient_network_ssl(str(exc))
                        )
                    )
                    if retryable:
                        self._close_stream_daemon_unlocked()
                        time.sleep(stream_retry_delays[attempt])
                        continue
                    raise
                except OSError as exc:
                    self._close_stream_daemon_unlocked()
                    if not yielded_any and attempt < len(stream_retry_delays):
                        time.sleep(stream_retry_delays[attempt])
                        continue
                    raise BridgeAdapterError(f"Colab 长驻流式管道异常: {exc}", code="BRIDGE_STREAM_IO") from exc
                finally:
                    if not completed_cleanly:
                        # Caller cancelled/aborted mid-stream or fatal error: reset daemon so next turn has clean stream
                        self._close_stream_daemon_unlocked()

    def login_start(self, *, account_hint: Optional[str] = None, label: Optional[str] = None) -> Dict[str, Any]:
        res = self._call(
            "login_start",
            {"account_hint": account_hint, "label": label, "open_browser": True},
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {}

    def remove_account(self, account: str) -> Dict[str, Any]:
        res = self._call("remove_account", {"account": str(account or "").strip()}, timeout_sec=30.0)
        return res if isinstance(res, dict) else {"ok": True, "removed": account}

    def login_finish(
        self,
        *,
        flow_id: str,
        code: str,
        account: Optional[str] = None,
        label: Optional[str] = None,
    ) -> Dict[str, Any]:
        res = self._call(
            "login_finish",
            {"flow_id": flow_id, "code": code, "account": account, "label": label},
            timeout_sec=60.0,
        )
        return res if isinstance(res, dict) else {}

    def prepare_drive_docs(
        self,
        *,
        account: str = "auto",
        preferred_account: str = "",
        cached_quota_projects: Optional[Dict[str, str]] = None,
        include_token: bool = False,
        auto_enable: bool = True,
        root_folder: str = "ColabQwen4Studio",
    ) -> Dict[str, Any]:
        res = self._call(
            "prepare_drive_docs",
            {
                "account": account,
                "preferred_account": preferred_account,
                "cached_quota_projects": cached_quota_projects or {},
                "include_token": bool(include_token),
                "auto_enable": bool(auto_enable),
                "root_folder": root_folder,
            },
            timeout_sec=75.0,
        )
        return res if isinstance(res, dict) else {"ok": False, "enabled": False}

    def drive_list_docs(
        self,
        *,
        account: str,
        quota_project_id: str = "",
        docs_folder_id: str = "",
        include_my_drive: bool = False,
        query: str = "",
    ) -> Dict[str, Any]:
        res = self._call(
            "drive_list_docs",
            {
                "account": account,
                "quota_project_id": quota_project_id,
                "docs_folder_id": docs_folder_id,
                "include_my_drive": bool(include_my_drive),
                "query": query,
            },
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {"ok": True, "files": []}

    def drive_upload_doc(
        self,
        *,
        account: str,
        quota_project_id: str = "",
        docs_folder_id: str,
        local_path: str,
        name: str = "",
        convert_legacy_office: bool = False,
    ) -> Dict[str, Any]:
        res = self._call(
            "drive_upload_doc",
            {
                "account": account,
                "quota_project_id": quota_project_id,
                "docs_folder_id": docs_folder_id,
                "local_path": str(Path(local_path).resolve()),
                "name": name,
                "convert_legacy_office": bool(convert_legacy_office),
            },
            timeout_sec=180.0,
        )
        return res if isinstance(res, dict) else {}

    def drive_delete_doc(
        self,
        *,
        account: str,
        quota_project_id: str = "",
        file_id: str,
    ) -> Dict[str, Any]:
        res = self._call(
            "drive_delete_doc",
            {
                "account": account,
                "quota_project_id": quota_project_id,
                "file_id": file_id,
            },
            timeout_sec=45.0,
        )
        return res if isinstance(res, dict) else {}

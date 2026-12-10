"""Colab Pro native SSH port-forwarding tunnel manager (Beta)."""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

try:
    from .storage_utils import safe_decode
except (ImportError, ValueError):
    from core.storage_utils import safe_decode  # type: ignore


_WIN_OPENSSH_FALLBACK = Path(r"C:\Windows\System32\OpenSSH\ssh.exe")
_WIN_KEYGEN_FALLBACK = Path(r"C:\Windows\System32\OpenSSH\ssh-keygen.exe")
_SESSION_NAME_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _find_exe(name: str, win_fallback: Optional[Path] = None) -> str:
    found = shutil.which(name)
    if found:
        return found
    if sys.platform == "win32" and win_fallback and win_fallback.exists():
        return str(win_fallback)
    return ""


def _pick_free_local_port() -> int:
    with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _probe_http_models(base_url: str, api_key: str = "", timeout_sec: float = 2.5) -> bool:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models", method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return 200 <= int(getattr(resp, "status", 0) or 0) < 300
    except urllib.error.HTTPError as exc:
        # 401/403 still proves tunnel reached remote HTTP server, though auth header should match.
        return int(exc.code or 0) in (200, 401, 403)
    except Exception:
        return False


class ProSshTunnelManager:
    """Manage a background `ssh -N -L` tunnel via `colab ssh --proxy-mode` for Colab Pro."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._local_port: int = 0
        self._session_name: str = ""
        self._stderr_fp: Any = None
        self._stderr_path: Optional[Path] = None

    @staticmethod
    def check_prerequisites(*, auto_generate_key: bool = False) -> Dict[str, Any]:
        """Inspect local OpenSSH, `google-colab-cli`, and Ed25519 key readiness."""
        ssh_exe = _find_exe("ssh", _WIN_OPENSSH_FALLBACK)
        colab_cli = _find_exe("colab")
        ssh_dir = Path.home() / ".ssh"
        ed25519_key = ssh_dir / "id_ed25519"
        ed25519_pub = ssh_dir / "id_ed25519.pub"
        has_key = ed25519_key.exists() and ed25519_pub.exists()
        key_note = ""

        if (not has_key) and auto_generate_key:
            keygen_exe = _find_exe("ssh-keygen", _WIN_KEYGEN_FALLBACK)
            if keygen_exe:
                try:
                    ssh_dir.mkdir(parents=True, exist_ok=True)
                    kw: Dict[str, Any] = {
                        "capture_output": True,
                        "timeout": 10,
                        "stdin": subprocess.DEVNULL,
                    }
                    if sys.platform == "win32":
                        kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
                    proc = subprocess.run(
                        [keygen_exe, "-t", "ed25519", "-N", "", "-f", str(ed25519_key)],
                        **kw,
                    )
                    if proc.returncode == 0 and ed25519_key.exists() and ed25519_pub.exists():
                        has_key = True
                        key_note = f"已自动生成 Ed25519 密钥: {ed25519_key}"
                    else:
                        key_note = f"自动生成 Ed25519 密钥失败: {safe_decode(proc.stderr).strip()}"
                except Exception as exc:
                    key_note = f"自动生成 Ed25519 密钥异常: {exc}"

        missing: List[str] = []
        if not ssh_exe:
            missing.append("OpenSSH 客户端 (ssh.exe)")
        if not colab_cli:
            missing.append("google-colab-cli (colab 命令)")
        if not has_key:
            missing.append("Ed25519 SSH 密钥 (~/.ssh/id_ed25519)")

        return {
            "ready": len(missing) == 0,
            "ssh_exe": ssh_exe,
            "colab_cli": colab_cli,
            "has_key": has_key,
            "key_path": str(ed25519_key),
            "key_note": key_note,
            "missing": missing,
            "install_hint": "uv tool install google-colab-cli && colab login",
        }

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def get_local_url(self) -> str:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None and self._local_port > 0:
                return f"http://127.0.0.1:{self._local_port}"
            return ""

    def start(
        self,
        *,
        session_name: str,
        remote_port: int,
        api_key: str = "",
        timeout_sec: float = 25.0,
    ) -> Tuple[bool, str, str]:
        """Start `ssh -N -L` tunnel and verify `/v1/models` reachability.

        Returns `(ok, local_base_url, diagnostic_message)`.
        """
        self.stop()
        sess = str(session_name or "").strip()
        if not sess:
            return False, "", "缺少有效的 Colab 会话名，无法建立 Pro SSH 隧道"
        if not _SESSION_NAME_RE.fullmatch(sess):
            return False, "", f"非法的 Colab 会话名（仅允许字母、数字、._-）: {sess}"

        prereq = self.check_prerequisites(auto_generate_key=True)
        if not prereq["ready"]:
            missing_str = "、".join(prereq["missing"])
            return (
                False,
                "",
                f"Pro SSH 隧道前置未就绪（缺少：{missing_str}）。可安装: {prereq['install_hint']}",
            )

        local_port = _pick_free_local_port()
        ssh_exe = str(prereq["ssh_exe"])
        colab_cli = str(prereq["colab_cli"])
        null_hosts = "nul" if sys.platform == "win32" else "/dev/null"
        proxy_cmd = f'"{colab_cli}" ssh --proxy-mode -s "{sess}"' if " " in colab_cli else f'{colab_cli} ssh --proxy-mode -s {sess}'

        cmd = [
            ssh_exe,
            "-N",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:{int(remote_port)}",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={null_hosts}",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "root@colab-runtime",
        ]

        stderr_fp = None
        stderr_path: Optional[Path] = None
        try:
            tmp_log = tempfile.NamedTemporaryFile(
                mode="wb",
                prefix="q4_pro_ssh_",
                suffix=".log",
                delete=False,
            )
            stderr_fp = tmp_log
            stderr_path = Path(tmp_log.name)
        except Exception:
            stderr_fp = None
            stderr_path = None

        popen_kw: Dict[str, Any] = {
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": stderr_fp if stderr_fp is not None else subprocess.DEVNULL,
        }
        if sys.platform == "win32":
            popen_kw["creationflags"] = 0x08000000  # CREATE_NO_WINDOW

        try:
            proc = subprocess.Popen(cmd, **popen_kw)
        except Exception as exc:
            if stderr_fp is not None:
                with contextlib.suppress(Exception):
                    stderr_fp.close()
            if stderr_path is not None:
                with contextlib.suppress(OSError):
                    stderr_path.unlink()
            return False, "", f"启动 ssh.exe 隧道进程失败: {exc}"

        with self._lock:
            self._proc = proc
            self._local_port = local_port
            self._session_name = sess
            self._stderr_fp = stderr_fp
            self._stderr_path = stderr_path

        base_url = f"http://127.0.0.1:{local_port}"
        deadline = time.monotonic() + max(5.0, float(timeout_sec))
        while time.monotonic() < deadline:
            rc = proc.poll()
            if rc is not None:
                err_txt = ""
                if stderr_path is not None:
                    with contextlib.suppress(Exception):
                        if stderr_fp is not None:
                            stderr_fp.flush()
                        err_txt = safe_decode(stderr_path.read_bytes()).strip()
                self.stop()
                detail = err_txt[-300:] if err_txt else f"exit_code={rc}"
                return False, "", f"Pro SSH 隧道连接提前退出（{detail}）"

            if _probe_http_models(base_url, api_key=api_key, timeout_sec=2.0):
                return True, base_url, f"Pro SSH 隧道已建立（127.0.0.1:{local_port} -> 远端:{remote_port}）"
            time.sleep(0.5)

        self.stop()
        return False, "", f"Pro SSH 隧道端口转发在 {timeout_sec:.0f}s 内未通过 /v1/models 探活"

    def stop(self) -> None:
        """Symmetrically terminate the background SSH tunnel process."""
        with self._lock:
            proc = self._proc
            self._proc = None
            self._local_port = 0
            self._session_name = ""
            stderr_fp = self._stderr_fp
            stderr_path = self._stderr_path
            self._stderr_fp = None
            self._stderr_path = None
        if proc is not None:
            with contextlib.suppress(Exception):
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                        with contextlib.suppress(Exception):
                            proc.wait(timeout=2.0)
        if stderr_fp is not None:
            with contextlib.suppress(Exception):
                stderr_fp.close()
        if stderr_path is not None:
            with contextlib.suppress(OSError):
                if stderr_path.exists():
                    stderr_path.unlink()

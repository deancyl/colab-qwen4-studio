"""Windows Desktop Shell: Edge/Chrome --app launcher, Win32 single-instance mutex, pystray tray, port fallback."""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import uvicorn
from fastapi import FastAPI

try:
    from .storage_utils import append_bounded_log, safe_read_json
except (ImportError, ValueError):
    from core.storage_utils import append_bounded_log, safe_read_json  # type: ignore


@dataclass
class AppShellConfig:
    app_id: str
    app_title: str
    app_subtitle: str
    mutex_name: str
    default_port: int = 18795
    tray_icon_name: str = "ColabQwen4Studio"


def compute_disk_build_id(src_dir: Path) -> str:
    h = hashlib.sha256()
    watched_exts = {".py", ".html", ".js", ".css"}
    for p in sorted(Path(src_dir).rglob("*")):
        if p.suffix.lower() not in watched_exts or not p.is_file():
            continue
        try:
            st = p.stat()
            h.update(f"{p.name}:{st.st_mtime_ns}:{st.st_size};".encode("utf-8"))
        except OSError:
            continue
    return h.hexdigest()[:12]


def load_shell_config(config_file: Path, data_dir: Path, defaults: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(defaults)
    loaded = safe_read_json(config_file)
    if isinstance(loaded, dict):
        cfg.update(loaded)
    local_override = safe_read_json(data_dir / "local_config.json")
    if isinstance(local_override, dict):
        cfg.update(local_override)
    return cfg


def _local_urlopen(url_or_req: Any, timeout: float = 2.0):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(url_or_req, timeout=timeout)


def _force_window_foreground(hwnd: int) -> None:
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    user32.ShowWindow(hwnd, 9 if user32.IsIconic(hwnd) else 5)
    fg_hwnd = user32.GetForegroundWindow()
    cur_tid = kernel32.GetCurrentThreadId()
    fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
    attached = bool(fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, True))
    try:
        user32.AllowSetForegroundWindow(0xFFFFFFFF)
        user32.BringWindowToTop(hwnd)
        user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0, 0x0043)
        user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0, 0x0043)
        user32.SetForegroundWindow(hwnd)
        with contextlib.suppress(Exception):
            user32.SwitchToThisWindow(hwnd, True)
    finally:
        if attached:
            user32.AttachThreadInput(cur_tid, fg_tid, False)


def focus_existing_gui_window(app_title: str) -> bool:
    if os.name != "nt":
        return False
    try:
        import ctypes.wintypes as wt

        user32 = ctypes.windll.user32
        found: List[tuple] = []
        EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

        def callback(hwnd, _lparam):
            if user32.IsWindowVisible(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length > 0:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    if buf.value.startswith(app_title):
                        if not user32.IsIconic(hwnd):
                            rect = wt.RECT()
                            user32.GetWindowRect(hwnd, ctypes.byref(rect))
                            if (rect.right - rect.left) < 200 or (rect.bottom - rect.top) < 150:
                                return True
                        found.append((hwnd, buf.value))
                        return False
            return True

        user32.EnumWindows(EnumWindowsProc(callback), 0)
        if found:
            _force_window_foreground(found[0][0])
            return True
    except Exception:
        pass
    return False


def _find_chromium_browsers(data_dir: Path) -> List[tuple]:
    edge_p = str(data_dir / "edge-profile")
    chrome_p = str(data_dir / "chrome-profile")
    candidates = [
        ("edge", r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", edge_p),
        ("edge", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe", edge_p),
        ("edge", os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\Edge\Application\msedge.exe"), edge_p),
        ("chrome", r"C:\Program Files\Google\Chrome\Application\chrome.exe", chrome_p),
        ("chrome", r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe", chrome_p),
        ("chrome", os.path.expandvars(r"%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe"), chrome_p),
    ]
    found, seen = [], set()
    for name, exe_path, profile_dir in candidates:
        if name not in seen and exe_path and os.path.isfile(exe_path):
            found.append((name, exe_path, profile_dir))
            seen.add(name)
    return found


def launch_edge_app(url: str, *, app_title: str, data_dir: Path, log_fn: Callable[[str], None]) -> bool:
    if focus_existing_gui_window(app_title):
        return True
    for name, exe_path, profile_dir in _find_chromium_browsers(data_dir):
        try:
            os.makedirs(profile_dir, exist_ok=True)
            cmd = [
                exe_path,
                f"--app={url}",
                f"--user-data-dir={profile_dir}",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-background-mode",
                "--new-window",
                "--window-size=1440,940",
            ]
            startupinfo = None
            if os.name == "nt":
                with contextlib.suppress(Exception):
                    ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 1
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                startupinfo=startupinfo,
                close_fds=True,
            )
            time.sleep(0.8)
            if proc.poll() in (None, 0):
                for _ in range(8):
                    time.sleep(0.25)
                    if focus_existing_gui_window(app_title):
                        break
                log_fn(f"已通过 {name} 拉起桌面应用窗口: {url}")
                return True
        except Exception as exc:
            log_fn(f"拉起 {name} 失败: {exc}")
    with contextlib.suppress(Exception):
        webbrowser.open(url)
        return True
    return False


def acquire_single_instance_mutex(mutex_name: str, runtime_state: Dict[str, Any]) -> bool:
    if os.name != "nt":
        return True
    kernel32 = ctypes.windll.kernel32
    handle = kernel32.CreateMutexW(None, False, mutex_name)
    runtime_state["mutex_handle"] = handle
    return kernel32.GetLastError() != 183


def wake_existing_instance(shell_cfg: AppShellConfig, data_dir: Path, log_fn: Callable[[str], None]) -> None:
    if os.name == "nt":
        with contextlib.suppress(Exception):
            ctypes.windll.user32.AllowSetForegroundWindow(0xFFFFFFFF)
    if focus_existing_gui_window(shell_cfg.app_title):
        return
    port_file = data_dir / "active_port.txt"
    if port_file.is_file():
        port_s = port_file.read_text(encoding="utf-8-sig").strip()
        if port_s.isdigit():
            url = f"http://127.0.0.1:{port_s}"
            with contextlib.suppress(Exception):
                with _local_urlopen(f"{url}/api/health", timeout=2.5) as resp:
                    if resp.status == 200:
                        launch_edge_app(url, app_title=shell_cfg.app_title, data_dir=data_dir, log_fn=log_fn)
                        return


def find_available_port(start_port: int = 18795, max_tries: int = 25) -> int:
    for offset in range(max_tries):
        port = start_port + offset
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if os.name == "nt":
                if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"无法绑定端口范围 {start_port}..{start_port + max_tries - 1}")


def wait_for_server_ready(port: int, app_id: str, timeout_sec: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    url = f"http://127.0.0.1:{port}/api/health"
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            with _local_urlopen(url, timeout=1.5) as resp:
                if resp.status == 200 and json.loads(resp.read().decode("utf-8")).get("app") == app_id:
                    return True
        time.sleep(0.25)
    return False


def ensure_valid_stdio() -> None:
    """Redirect None stdout/stderr under pythonw.exe to os.devnull so third-party writes never crash."""
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")


def run_tray_main_loop(
    shell_cfg: AppShellConfig,
    *,
    url: str,
    data_dir: Path,
    logs_dir: Optional[Path] = None,
    stop_event: threading.Event,
    on_release_gpu: Optional[Callable[[], None]] = None,
    on_shutdown: Callable[[], None],
    log_fn: Callable[[str], None],
) -> None:
    try:
        import pystray
        from PIL import Image, ImageDraw

        img = Image.new("RGBA", (64, 64), (15, 23, 42, 255))
        draw = ImageDraw.Draw(img)
        draw.rounded_rectangle((6, 6, 58, 58), radius=14, fill=(79, 70, 229, 255))
        draw.ellipse((18, 16, 46, 44), outline=(255, 255, 255, 255), width=5)
        draw.line((38, 36, 50, 48), fill=(165, 180, 252, 255), width=5)

        def on_open(_icon, _item):
            threading.Thread(
                target=launch_edge_app,
                args=(url,),
                kwargs={"app_title": shell_cfg.app_title, "data_dir": data_dir, "log_fn": log_fn},
                daemon=True,
            ).start()

        def on_release(_icon, _item):
            if callable(on_release_gpu):
                log_fn("收到托盘菜单「释放云端 GPU」，正在后台停止活跃云端节点...")
                threading.Thread(target=on_release_gpu, daemon=True).start()

        def on_open_logs(_icon, _item):
            target_dir = logs_dir if logs_dir is not None else (data_dir / "logs")
            if os.name == "nt" and target_dir.exists():
                subprocess.Popen(
                    ["explorer.exe", str(target_dir)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )

        def on_exit(icon, _item):
            with contextlib.suppress(Exception):
                log_fn("收到托盘菜单「退出服务」，本地后台即将退出（Free 远端算力保留，Pro 远端自动止费）。")
            stop_event.set()
            with contextlib.suppress(Exception):
                icon.stop()
            on_shutdown()
            with contextlib.suppress(Exception):
                log_fn(f"{shell_cfg.app_title} 已优雅退出")
            os._exit(0)

        items = [pystray.MenuItem(f"打开 {shell_cfg.app_title}", on_open, default=True)]
        if callable(on_release_gpu):
            items.append(pystray.MenuItem("释放云端 GPU", on_release))
        if logs_dir is not None:
            items.append(pystray.MenuItem("打开日志目录", on_open_logs))
        items.append(pystray.MenuItem("退出服务", on_exit))
        menu = pystray.Menu(*items)
        icon = pystray.Icon(shell_cfg.tray_icon_name, img, f"{shell_cfg.app_title} ({shell_cfg.app_subtitle})", menu)

        def _watch():
            stop_event.wait()
            with contextlib.suppress(Exception):
                icon.stop()

        threading.Thread(target=_watch, daemon=True).start()
        icon.run()
    except Exception as exc:
        log_fn(f"系统托盘不可用 ({exc})，转入后台常驻。")
        while not stop_event.is_set():
            time.sleep(0.5)


def run_desktop_main(
    shell_cfg: AppShellConfig,
    *,
    argv: Optional[List[str]],
    data_dir: Path,
    logs_dir: Path,
    config_file: Path,
    default_config: Dict[str, Any],
    app_factory: Callable[[Dict[str, Any], Dict[str, Any], Callable[[str], None]], FastAPI],
) -> int:
    parser = argparse.ArgumentParser(description=shell_cfg.app_title)
    parser.add_argument("--port", type=int, default=0, help="Override listen port")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Listen host (default 127.0.0.1)")
    parser.add_argument("--no-browser", action="store_true", help="Run server without opening desktop GUI window")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray loop")
    args = parser.parse_args(argv)

    def log_line(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n"
        with contextlib.suppress(Exception):
            append_bounded_log(logs_dir / "app.log", line)
        with contextlib.suppress(Exception):
            print(msg, flush=True)

    runtime_state: Dict[str, Any] = {
        "port": shell_cfg.default_port,
        "url": f"http://127.0.0.1:{shell_cfg.default_port}",
        "stop_event": threading.Event(),
        "mutex_handle": None,
    }

    owns_pid_files = not args.no_browser
    if owns_pid_files and not acquire_single_instance_mutex(shell_cfg.mutex_name, runtime_state):
        wake_existing_instance(shell_cfg, data_dir, log_line)
        return 0

    cfg = load_shell_config(config_file, data_dir, default_config)
    preferred_port = args.port if args.port > 0 else int(cfg.get("port", shell_cfg.default_port))
    port = find_available_port(preferred_port)
    app_url = f"http://127.0.0.1:{port}"
    runtime_state["port"] = port
    runtime_state["url"] = app_url
    stop_event = runtime_state["stop_event"]

    pid_file = data_dir / "app.pid"
    port_file = data_dir / "active_port.txt"
    my_pid_str = str(os.getpid())
    if owns_pid_files:
        pid_file.write_text(my_pid_str, encoding="utf-8")
        port_file.write_text(str(port), encoding="utf-8")

    def cleanup_runtime_files() -> None:
        if not owns_pid_files:
            return
        with contextlib.suppress(OSError):
            if pid_file.is_file() and pid_file.read_text(encoding="utf-8-sig").strip() != my_pid_str:
                return
        for p in (pid_file, port_file):
            with contextlib.suppress(OSError):
                if p.is_file():
                    p.unlink()

    runtime_state["cleanup_fn"] = cleanup_runtime_files
    runtime_state["log_fn"] = log_line

    app = app_factory(cfg, runtime_state, log_line)
    log_line(f"{shell_cfg.app_title} 启动 (PID={os.getpid()}, URL={app_url})")

    threading.Thread(
        target=lambda: uvicorn.run(app, host=args.host, port=port, log_level="warning"),
        daemon=True,
    ).start()

    if not args.no_browser:
        def _open_when_ready():
            wait_for_server_ready(port, shell_cfg.app_id, timeout_sec=10.0)
            launch_edge_app(app_url, app_title=shell_cfg.app_title, data_dir=data_dir, log_fn=log_line)

        threading.Thread(target=_open_when_ready, daemon=True).start()

    _shutdown_lock = threading.Lock()
    _shutdown_done = False

    def _shutdown_all():
        nonlocal _shutdown_done
        with _shutdown_lock:
            if _shutdown_done:
                return
            _shutdown_done = True
        with contextlib.suppress(Exception):
            app.state.runtime_mgr.shutdown()
        if hasattr(app.state, "adapter") and callable(getattr(app.state.adapter, "close", None)):
            with contextlib.suppress(Exception):
                app.state.adapter.close()
        cleanup_runtime_files()

    def _release_gpu():
        if hasattr(app.state, "runtime_mgr"):
            with contextlib.suppress(Exception):
                app.state.runtime_mgr.stop_active_runtime(release_colab=True)

    try:
        if args.no_tray:
            while not stop_event.is_set():
                time.sleep(0.4)
        else:
            run_tray_main_loop(
                shell_cfg,
                url=app_url,
                data_dir=data_dir,
                logs_dir=logs_dir,
                stop_event=stop_event,
                on_release_gpu=_release_gpu,
                on_shutdown=_shutdown_all,
                log_fn=log_line,
            )
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        _shutdown_all()
        log_line(f"{shell_cfg.app_title} 已优雅退出")

    return 0

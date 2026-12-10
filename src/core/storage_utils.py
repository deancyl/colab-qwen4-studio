"""Atomic persistence, filename safety, FFmpeg discovery, and video keyframe extraction."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

_WIN_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0


def safe_decode(raw: bytes) -> str:
    """Decode subprocess byte stream safely across UTF-8 and Windows GBK/CP936 locales."""
    if not raw:
        return ""
    for enc in ("utf-8-sig", "utf-8", "gbk", "cp936"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def sanitize_filename(name: str, fallback: str = "file.bin") -> str:
    """Strip unsafe path chars and guard Windows reserved device names."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", (name or "").strip()).strip(". ")
    if not cleaned:
        cleaned = fallback
    if Path(cleaned).stem.upper() in _WIN_RESERVED_NAMES:
        cleaned = f"_{cleaned}"
    return cleaned


def safe_resolve_under(base_dir: Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside base_dir, neutralizing traversal and Windows device names."""
    root = Path(base_dir).resolve()
    raw = (rel_path or "").replace("\\", "/").strip()
    if not raw or raw in {".", "/"}:
        return root
    parts = [p for p in raw.split("/") if p and p != "."]
    if any(p == ".." for p in parts):
        raise ValueError(f"非法路径穿越: {rel_path}")
    safe_parts = [sanitize_filename(p, fallback="item") for p in parts]
    candidate = (root.joinpath(*safe_parts)).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"路径越界被拦截: {rel_path}")
    return candidate


def atomic_replace_with_retry(src: Path, dst: Path, retries: int = 8, base_delay: float = 0.04) -> None:
    """Replace dst with src atomically, retrying transient WinError 5/32 locks."""
    delay = max(0.01, float(base_delay))
    for attempt in range(max(1, int(retries))):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= retries - 1:
                raise
            time.sleep(delay)
            delay = min(0.5, delay * 1.5)


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())
        atomic_replace_with_retry(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            if tmp.exists():
                tmp.unlink()


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    """Persist JSON atomically via temp file + fsync + os.replace."""
    atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def safe_read_json(path: Path) -> Optional[Dict[str, Any]]:
    """Read UTF-8 (BOM-safe) JSON dict; preserve corrupted files as .corrupted backups."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        backup = path.with_name(f"{path.name}.corrupted.{int(time.time())}")
        with contextlib.suppress(OSError):
            if not backup.exists():
                shutil.copy2(path, backup)
        return None


_LOG_ROTATE_LOCK = threading.Lock()


def append_bounded_log(path: Path, text: str, *, max_bytes: int = 5 * 1024 * 1024) -> None:
    """Append UTF-8 log text with automatic single-backup size rotation."""
    if not text:
        return
    p = Path(path)
    limit = max(256, int(max_bytes))
    with _LOG_ROTATE_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            if p.is_file() and p.stat().st_size >= limit:
                backup = p.with_name(f"{p.name}.1")
                atomic_replace_with_retry(p, backup, retries=4, base_delay=0.02)
        with open(p, "a", encoding="utf-8") as fh:
            fh.write(text)


_FFMPEG_CACHE: Optional[Dict[str, Any]] = None
_FFMPEG_CACHE_AT: float = 0.0
_FFMPEG_CACHE_TTL_SEC: float = 60.0


def _bounded_find_exe(root: Path, exe_name: str, max_depth: int = 3) -> Optional[str]:
    """Search for exe_name under root with a strict directory depth limit (never full-disk scan)."""
    if not root.is_dir():
        return None
    direct = root / exe_name
    if direct.is_file():
        return str(direct.resolve())
    queue: List[tuple[Path, int]] = [(root, 0)]
    visited = 0
    while queue and visited < 300:
        cur, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    visited += 1
                    if visited >= 300:
                        break
                    if entry.is_file() and entry.name.lower() == exe_name.lower():
                        return str(Path(entry.path).resolve())
                    if entry.is_dir(follow_symlinks=False):
                        low = entry.name.lower()
                        if depth == 0 and ("ffmpeg" not in low and "gyan" not in low and "bin" not in low):
                            continue
                        queue.append((Path(entry.path), depth + 1))
        except OSError:
            continue
    return None


def find_ffmpeg_binaries(force_refresh: bool = False) -> Dict[str, Any]:
    """Locate ffmpeg and ffprobe across env vars, PATH, and standard Windows install dirs (cached & bounded)."""
    global _FFMPEG_CACHE, _FFMPEG_CACHE_AT
    now = time.monotonic()
    if not force_refresh and _FFMPEG_CACHE is not None and (now - _FFMPEG_CACHE_AT) < _FFMPEG_CACHE_TTL_SEC:
        return dict(_FFMPEG_CACHE)

    env_ff = (os.environ.get("FFMPEG_BIN") or "").strip()
    env_fp = (os.environ.get("FFPROBE_BIN") or "").strip()

    ff_path = str(Path(env_ff).resolve()) if env_ff and Path(env_ff).is_file() else shutil.which("ffmpeg")
    fp_path = str(Path(env_fp).resolve()) if env_fp and Path(env_fp).is_file() else shutil.which("ffprobe")

    if not ff_path or not fp_path:
        local_app = os.environ.get("LOCALAPPDATA", "")
        roots = [
            Path(local_app) / "Microsoft" / "WinGet" / "Links" if local_app else Path(),
            Path(local_app) / "Microsoft" / "WinGet" / "Packages" if local_app else Path(),
            Path(r"C:\ffmpeg\bin"),
            Path(r"C:\tools\ffmpeg\bin"),
            Path(r"C:\Program Files\ffmpeg\bin"),
            Path(r"C:\Program Files"),
        ]
        for root in roots:
            if not str(root) or str(root) == "." or not root.exists():
                continue
            if not ff_path:
                ff_path = _bounded_find_exe(root, "ffmpeg.exe", max_depth=4)
            if not fp_path:
                fp_path = _bounded_find_exe(root, "ffprobe.exe", max_depth=4)
            if ff_path and fp_path:
                break

    ok = bool(ff_path and Path(ff_path).is_file() and fp_path and Path(fp_path).is_file())
    result = {
        "ok": ok,
        "ffmpeg": ff_path or "",
        "ffprobe": fp_path or "",
    }
    _FFMPEG_CACHE = dict(result)
    _FFMPEG_CACHE_AT = now
    return result


def create_safe_httpx_client(*, http_proxy: str = "", **kwargs: Any) -> Any:
    """Create an httpx.Client resilient to malformed Windows/Tailscale IPv6 NO_PROXY entries."""
    import httpx

    kw = dict(kwargs)
    explicit_proxy = (http_proxy or "").strip()
    if explicit_proxy:
        kw["proxy"] = explicit_proxy
    try:
        return httpx.Client(**kw)
    except httpx.InvalidURL:
        env_proxy = explicit_proxy or (
            os.environ.get("HTTPS_PROXY")
            or os.environ.get("https_proxy")
            or os.environ.get("HTTP_PROXY")
            or os.environ.get("http_proxy")
            or ""
        ).strip()
        kw["trust_env"] = False
        if env_proxy:
            kw["proxy"] = env_proxy
        return httpx.Client(**kw)


def _subprocess_hidden_kwargs() -> Dict[str, Any]:
    if os.name != "nt":
        return {}
    si = subprocess.STARTUPINFO()
    si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    si.wShowWindow = 0
    return {"creationflags": CREATE_NO_WINDOW, "startupinfo": si}


def extract_video_keyframes(
    video_bytes: bytes,
    filename: str = "clip.mp4",
    max_frames: int = 4,
    max_width: int = 768,
) -> List[Dict[str, Any]]:
    """Extract evenly spaced JPEG keyframes from a short video for Qwen4 multimodal input."""
    bins = find_ffmpeg_binaries()
    if not bins["ok"]:
        raise RuntimeError("未检测到本机 FFmpeg/FFprobe，无法自动抽取视频关键帧。请安装 FFmpeg 或改为上传图片。")

    max_frames = max(1, min(int(max_frames), 8))
    ext = Path(sanitize_filename(filename, "clip.mp4")).suffix or ".mp4"
    with tempfile.TemporaryDirectory(prefix="qwen4_vid_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        vid_path = tmp_root / f"input{ext}"
        vid_path.write_bytes(video_bytes)

        duration = 0.0
        probe_cmd = [
            bins["ffprobe"],
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(vid_path),
        ]
        probe_res = subprocess.run(
            probe_cmd,
            capture_output=True,
            timeout=15,
            **_subprocess_hidden_kwargs(),
        )
        if probe_res.returncode == 0:
            raw_dur = safe_decode(probe_res.stdout).strip()
            with contextlib.suppress(ValueError):
                duration = max(0.0, float(raw_dur))

        frames_out: List[Dict[str, Any]] = []
        if duration > 0.2:
            step = duration / (max_frames + 1)
            timestamps = [round(step * (i + 1), 3) for i in range(max_frames)]
        else:
            timestamps = [0.0]

        for idx, ts in enumerate(timestamps, start=1):
            out_jpg = tmp_root / f"frame_{idx:02d}.jpg"
            cmd = [
                bins["ffmpeg"],
                "-y",
                "-ss", f"{ts:.3f}",
                "-i", str(vid_path),
                "-frames:v", "1",
                "-vf", f"scale='min({max_width},iw)':-2",
                "-q:v", "4",
                str(out_jpg),
            ]
            res = subprocess.run(
                cmd,
                capture_output=True,
                timeout=20,
                **_subprocess_hidden_kwargs(),
            )
            if res.returncode == 0 and out_jpg.is_file() and out_jpg.stat().st_size > 0:
                b64 = base64.b64encode(out_jpg.read_bytes()).decode("ascii")
                frames_out.append({
                    "index": idx,
                    "timestamp_sec": ts,
                    "mime": "image/jpeg",
                    "data_url": f"data:image/jpeg;base64,{b64}",
                })

        if not frames_out:
            raise RuntimeError("视频抽帧失败：文件可能损坏或编码不受支持。")
        return frames_out

"""Persistent multi-conversation Chat Store with atomic JSON storage and export."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .storage_utils import atomic_write_json, safe_read_json, sanitize_filename
except (ImportError, ValueError):
    from core.storage_utils import atomic_write_json, safe_read_json, sanitize_filename  # type: ignore


DEFAULT_SYSTEM_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "general",
        "name": "通用全能助手",
        "prompt": "你是运行在云端 GPU 上的全能智能助手，回答清晰、准确、结构化，默认使用中文交流。",
    },
    {
        "id": "coder",
        "name": "代码与架构专家",
        "prompt": "你是资深软件架构师，善于编写可维护、带边界检查与单元测试的高质量代码。优先给出直接可运行的方案。",
    },
    {
        "id": "vision",
        "name": "多模态视觉分析师",
        "prompt": "你是专业的多模态图像与视频关键帧分析专家，擅长从画面细节、文字 OCR、图表趋势和时序变化中提炼精准结论。",
    },
    {
        "id": "translator",
        "name": "专业中英互译",
        "prompt": "你是信达雅双语翻译专家。直接输出高质量译文，保留术语与格式，不添加多余寒暄。",
    },
]


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(p for p in parts if p)
    return str(content or "")


_DATA_IMG_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.S)
_MEDIA_URL_RE = re.compile(r"^/api/chat-media/([^/]+)/([^/?#]+)$")
_MIME_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
_EXT_TO_MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


class ChatStore:
    """Thread-safe JSON persistence for WebUI conversations with externalized media storage."""

    def __init__(self, chats_dir: Path, media_dir: Optional[Path] = None) -> None:
        self.chats_dir = Path(chats_dir).resolve()
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        self.media_dir = Path(media_dir).resolve() if media_dir is not None else (self.chats_dir.parent / "chat_media").resolve()
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _chat_media_dir(self, chat_id: str) -> Path:
        safe_id = sanitize_filename(chat_id, fallback="chat")
        target = (self.media_dir / safe_id).resolve()
        if not target.is_relative_to(self.media_dir):
            raise ValueError(f"非法会话 ID: {chat_id}")
        return target

    def resolve_media_path(self, chat_id: str, filename: str) -> Tuple[Path, str]:
        if not filename or ".." in filename or "/" in filename or "\\" in filename:
            raise ValueError("非法媒体文件名")
        cdir = self._chat_media_dir(chat_id)
        safe_fn = sanitize_filename(filename, fallback="img.bin")
        if safe_fn != filename:
            raise ValueError("非法媒体文件名")
        target = (cdir / safe_fn).resolve()
        if not target.is_relative_to(cdir) or not target.is_file():
            raise FileNotFoundError(f"媒体文件不存在: {filename}")
        mime = _EXT_TO_MIME.get(target.suffix.lower(), "application/octet-stream")
        return target, mime

    def externalize_content(self, chat_id: str, content: Any) -> Any:
        """Persist large inline data:image/* base64 strings to chat_media/<chat_id>/ and store lightweight URL refs."""
        if not isinstance(content, list):
            return content
        safe_id = sanitize_filename(chat_id, fallback="chat")
        out: List[Any] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                out.append(part)
                continue
            img_obj = part.get("image_url")
            url = str(img_obj.get("url") or "") if isinstance(img_obj, dict) else ""
            if len(url) <= 2048 or not url.startswith("data:image/"):
                out.append(part)
                continue
            m = _DATA_IMG_RE.match(url)
            if not m:
                out.append(part)
                continue
            mime = m.group(1).lower()
            b64_data = m.group(2)
            try:
                raw_bytes = base64.b64decode(b64_data, validate=False)
            except Exception:
                out.append(part)
                continue
            if not raw_bytes:
                out.append(part)
                continue
            ext = _MIME_TO_EXT.get(mime, ".bin")
            digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
            fname = f"{digest}{ext}"
            cdir = self._chat_media_dir(safe_id)
            cdir.mkdir(parents=True, exist_ok=True)
            dst = (cdir / fname).resolve()
            if dst.is_relative_to(cdir) and not dst.is_file():
                tmp = dst.with_suffix(dst.suffix + f".{uuid.uuid4().hex[:6]}.tmp")
                with open(tmp, "wb") as fh:
                    fh.write(raw_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp, dst)
            out.append({"type": "image_url", "image_url": {"url": f"/api/chat-media/{safe_id}/{fname}"}})
        return out

    def hydrate_content_for_upstream(self, content: Any) -> Any:
        """Hydrate /api/chat-media/... references back into data:image/*;base64,... for upstream vision inference."""
        if not isinstance(content, list):
            return content
        out: List[Any] = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "image_url":
                out.append(part)
                continue
            img_obj = part.get("image_url")
            url = str(img_obj.get("url") or "") if isinstance(img_obj, dict) else ""
            m = _MEDIA_URL_RE.match(url)
            if not m:
                out.append(part)
                continue
            try:
                fp, mime = self.resolve_media_path(m.group(1), m.group(2))
                raw = fp.read_bytes()
                data_url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
                out.append({"type": "image_url", "image_url": {"url": data_url}})
            except Exception:
                out.append(part)
        return out

    def _chat_path(self, chat_id: str) -> Path:
        safe_id = sanitize_filename(chat_id, fallback="chat")
        target = (self.chats_dir / f"{safe_id}.json").resolve()
        if not target.is_relative_to(self.chats_dir):
            raise ValueError(f"非法会话 ID: {chat_id}")
        return target

    def create_chat(self, title: str = "新对话", system_prompt: str = "", model: str = "qwen4-35b-a3b") -> Dict[str, Any]:
        cid = f"chat_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        now = time.time()
        chat: Dict[str, Any] = {
            "id": cid,
            "title": (title or "新对话").strip()[:80],
            "model": (model or "qwen4-35b-a3b").strip(),
            "system_prompt": system_prompt or DEFAULT_SYSTEM_PROMPTS[0]["prompt"],
            "created_at": now,
            "updated_at": now,
            "active_doc_ids": [],
            "messages": [],
        }
        with self._lock:
            atomic_write_json(self._chat_path(cid), chat)
        return chat

    def list_chats(self, limit: int = 100) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        with self._lock:
            for fp in self.chats_dir.glob("*.json"):
                data = safe_read_json(fp)
                if not isinstance(data, dict) or not data.get("id"):
                    continue
                msgs = data.get("messages") if isinstance(data.get("messages"), list) else []
                preview = ""
                if msgs:
                    preview = _extract_plain_text(msgs[-1].get("content")).strip()[:64]
                items.append({
                    "id": str(data["id"]),
                    "title": str(data.get("title") or "未命名对话"),
                    "model": str(data.get("model") or "qwen4-35b-a3b"),
                    "message_count": len(msgs),
                    "preview": preview,
                    "created_at": float(data.get("created_at") or 0.0),
                    "updated_at": float(data.get("updated_at") or 0.0),
                })
        items.sort(key=lambda x: x["updated_at"], reverse=True)
        return items[: max(1, int(limit))]

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return safe_read_json(self._chat_path(chat_id))

    def update_chat(
        self,
        chat_id: str,
        *,
        title: Optional[str] = None,
        system_prompt: Optional[str] = None,
        active_doc_ids: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            chat = self.get_chat(chat_id)
            if not chat:
                raise KeyError(f"会话不存在: {chat_id}")
            if title is not None:
                chat["title"] = title.strip()[:80] or "未命名对话"
            if system_prompt is not None:
                chat["system_prompt"] = system_prompt
            if active_doc_ids is not None:
                seen: set[str] = set()
                cleaned_ids: List[str] = []
                for did in active_doc_ids:
                    s = str(did or "").strip()
                    if s and s not in seen:
                        seen.add(s)
                        cleaned_ids.append(s)
                chat["active_doc_ids"] = cleaned_ids[:8]
            chat["updated_at"] = time.time()
            atomic_write_json(self._chat_path(chat_id), chat)
            return chat

    def append_message(
        self,
        chat_id: str,
        *,
        role: str,
        content: Any,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            chat = self.get_chat(chat_id)
            if not chat:
                raise KeyError(f"会话不存在: {chat_id}")
            msgs = chat.get("messages") if isinstance(chat.get("messages"), list) else []
            stored_content = self.externalize_content(chat_id, content)
            entry: Dict[str, Any] = {
                "id": uuid.uuid4().hex[:10],
                "role": role,
                "content": stored_content,
                "ts": time.time(),
            }
            if meta:
                entry["meta"] = meta
            msgs.append(entry)
            chat["messages"] = msgs
            if role == "user" and chat.get("title") in {"新对话", "未命名对话"}:
                first_txt = _extract_plain_text(content).strip().replace("\n", " ")
                if first_txt:
                    chat["title"] = first_txt[:28] + ("..." if len(first_txt) > 28 else "")
            chat["updated_at"] = time.time()
            atomic_write_json(self._chat_path(chat_id), chat)
            return entry

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            fp = self._chat_path(chat_id)
            if not fp.is_file():
                return False
            with contextlib.suppress(OSError):
                fp.unlink()
            with contextlib.suppress(Exception):
                mdir = self._chat_media_dir(chat_id)
                if mdir.is_dir():
                    shutil.rmtree(mdir, ignore_errors=True)
            return True

    def export_markdown(self, chat_id: str) -> str:
        chat = self.get_chat(chat_id)
        if not chat:
            raise KeyError(f"会话不存在: {chat_id}")
        lines = [f"# {chat.get('title', '对话记录')}", ""]
        if chat.get("system_prompt"):
            lines.extend(["> **System Prompt**: " + str(chat["system_prompt"]), ""])
        model_lbl = str(chat.get("model") or "Assistant")
        for m in chat.get("messages") or []:
            role = str(m.get("role") or "user")
            label = "👤 用户" if role == "user" else (f"🤖 {model_lbl}" if role == "assistant" else f"🛠️ {role}")
            lines.append(f"## {label}")
            lines.append("")
            lines.append(_extract_plain_text(m.get("content")))
            lines.append("")
        return "\n".join(lines)

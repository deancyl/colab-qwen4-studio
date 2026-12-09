"""Persistent multi-conversation Chat Store with atomic JSON storage and export."""

from __future__ import annotations

import contextlib
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .storage_utils import atomic_write_json, safe_read_json, sanitize_filename
except (ImportError, ValueError):
    from core.storage_utils import atomic_write_json, safe_read_json, sanitize_filename  # type: ignore


DEFAULT_SYSTEM_PROMPTS: List[Dict[str, str]] = [
    {
        "id": "general",
        "name": "通用全能助手",
        "prompt": "你是运行在 Qwen4-35B-A3B 上的智能助手，回答清晰、准确、结构化，默认使用中文交流。",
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


class ChatStore:
    """Thread-safe JSON persistence for WebUI conversations."""

    def __init__(self, chats_dir: Path) -> None:
        self.chats_dir = Path(chats_dir).resolve()
        self.chats_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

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
            entry: Dict[str, Any] = {
                "id": uuid.uuid4().hex[:10],
                "role": role,
                "content": content,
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
            return True

    def export_markdown(self, chat_id: str) -> str:
        chat = self.get_chat(chat_id)
        if not chat:
            raise KeyError(f"会话不存在: {chat_id}")
        lines = [f"# {chat.get('title', '对话记录')}", ""]
        if chat.get("system_prompt"):
            lines.extend(["> **System Prompt**: " + str(chat["system_prompt"]), ""])
        for m in chat.get("messages") or []:
            role = str(m.get("role") or "user")
            label = "👤 用户" if role == "user" else ("🤖 Qwen4" if role == "assistant" else f"🛠️ {role}")
            lines.append(f"## {label}")
            lines.append("")
            lines.append(_extract_plain_text(m.get("content")))
            lines.append("")
        return "\n".join(lines)

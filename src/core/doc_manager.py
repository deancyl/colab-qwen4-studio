"""Document & Google Drive manager bridging local WebUI/Agent with Colab-side doc_engine.py."""

from __future__ import annotations

import base64
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    from .remote_doc_engine import build_remote_doc_engine_script, remote_doc_engine_sha
    from .storage_utils import (
        CREATE_NO_WINDOW,
        atomic_write_json,
        safe_decode,
        safe_read_json,
        sanitize_filename,
    )
except (ImportError, ValueError):
    from core.remote_doc_engine import build_remote_doc_engine_script, remote_doc_engine_sha  # type: ignore
    from core.storage_utils import (  # type: ignore
        CREATE_NO_WINDOW,
        atomic_write_json,
        safe_decode,
        safe_read_json,
        sanitize_filename,
    )

SUPPORTED_DOC_EXTS = frozenset({
    ".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".csv",
    ".doc", ".xls", ".ppt",
    ".txt", ".md", ".json", ".yaml", ".yml", ".xml", ".html", ".htm",
    ".py", ".js", ".ts", ".log", ".ini", ".toml",
})


class DocManager:
    """Coordinates Google Drive document library + Colab-side zero-VRAM doc_engine (with local fallback)."""

    def __init__(
        self,
        *,
        adapter: Any,
        runtime_mgr: Any,
        data_dir: Path,
        cfg: Dict[str, Any],
    ) -> None:
        self.adapter = adapter
        self.runtime_mgr = runtime_mgr
        self.data_dir = Path(data_dir).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg

        self.index_file = self.data_dir / "docs_index.json"
        self.local_docs_dir = self.data_dir / "local_docs"
        self.local_raw_dir = self.local_docs_dir / "raw"
        self.local_parsed_dir = self.local_docs_dir / "parsed"
        self.local_engine_script = self.local_docs_dir / "doc_engine.py"
        self.local_raw_dir.mkdir(parents=True, exist_ok=True)
        self.local_parsed_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._uploaded_engine_sessions: Dict[Tuple[str, str], str] = {}
        self._drive_cache: Dict[str, Any] = {}
        self._docs: Dict[str, Dict[str, Any]] = {}
        self._load_index()

    def _load_index(self) -> None:
        saved = safe_read_json(self.index_file)
        if isinstance(saved, dict) and isinstance(saved.get("docs"), dict):
            self._docs = {
                str(k): v for k, v in saved["docs"].items() if isinstance(v, dict)
            }

    def _save_index(self) -> None:
        with self._lock:
            payload = {"docs": dict(self._docs)}
        with contextlib.suppress(Exception):
            atomic_write_json(self.index_file, payload)

    def _active_colab_session(self) -> Optional[Tuple[str, str]]:
        st = self.runtime_mgr.get_active_upstream()
        if st.get("ready") and st.get("mode") in {"free", "pro"} and st.get("account"):
            return str(st["account"]), str(st.get("session_name") or "qwen4-studio")
        return None

    # ========================= Google Drive Document Library =========================

    def get_drive_status(self, *, auto_enable: bool = False, include_token: bool = False) -> Dict[str, Any]:
        pref_acc = str(self.cfg.get("drive_account") or "auto").strip() or "auto"
        cached_qp = self.cfg.get("drive_quota_projects") if isinstance(self.cfg.get("drive_quota_projects"), dict) else {}
        root_folder = str(self.cfg.get("drive_root_folder") or "ColabQwen4Studio").strip() or "ColabQwen4Studio"
        if not bool(self.cfg.get("drive_enabled", True)):
            return {
                "ok": True,
                "enabled": False,
                "drive_enabled_setting": False,
                "preferred_account": pref_acc,
                "root_folder": root_folder,
                "reason": "已在设置中暂停 Google Drive 联动（仍可直接上传文件到当前 Colab 解析）",
            }
        try:
            res = self.adapter.prepare_drive_docs(
                account=pref_acc,
                preferred_account="" if pref_acc == "auto" else pref_acc,
                cached_quota_projects=cached_qp,
                include_token=include_token,
                auto_enable=auto_enable,
                root_folder=root_folder,
            )
        except Exception as exc:
            return {
                "ok": False,
                "enabled": False,
                "drive_enabled_setting": True,
                "preferred_account": pref_acc,
                "root_folder": root_folder,
                "reason": str(exc),
            }

        if isinstance(res.get("quota_map_updates"), dict) and res["quota_map_updates"]:
            merged = dict(cached_qp)
            merged.update(res["quota_map_updates"])
            self.cfg["drive_quota_projects"] = merged

        if res.get("enabled"):
            with self._lock:
                self._drive_cache = {k: v for k, v in res.items() if k != "access_token"}

        public = dict(res)
        if not include_token:
            public.pop("access_token", None)
        public["drive_enabled_setting"] = True
        public["preferred_account"] = pref_acc
        public["root_folder"] = root_folder
        return public

    def _require_drive_ctx(self, *, include_token: bool = False) -> Dict[str, Any]:
        st = self.get_drive_status(auto_enable=True, include_token=include_token)
        if not st.get("enabled"):
            raise RuntimeError(str(st.get("reason") or "Google Drive 尚未就绪，请先在「算力与部署」页检查 Drive 授权"))
        return st

    def list_drive_files(self, *, include_my_drive: bool = False, query: str = "") -> Dict[str, Any]:
        ctx = self._require_drive_ctx(include_token=False)
        res = self.adapter.drive_list_docs(
            account=str(ctx["account"]),
            quota_project_id=str(ctx.get("quota_project_id") or ""),
            docs_folder_id=str(ctx.get("docs_folder_id") or ""),
            include_my_drive=include_my_drive,
            query=query,
        )
        return {
            "ok": True,
            "account": ctx["account"],
            "email": ctx.get("email", ""),
            "docs_folder_id": ctx.get("docs_folder_id", ""),
            "files": res.get("files") or [],
        }

    def upload_file_to_drive(self, raw_bytes: bytes, filename: str) -> Dict[str, Any]:
        ctx = self._require_drive_ctx(include_token=False)
        safe_name = sanitize_filename(filename, fallback="document.txt")
        ext = Path(safe_name).suffix.lower()
        convert_legacy = ext in {".doc", ".xls", ".ppt"}
        with tempfile.NamedTemporaryFile(suffix=ext or ".bin", delete=False) as tf:
            tf.write(raw_bytes)
            tmp_p = Path(tf.name)
        try:
            res = self.adapter.drive_upload_doc(
                account=str(ctx["account"]),
                quota_project_id=str(ctx.get("quota_project_id") or ""),
                docs_folder_id=str(ctx["docs_folder_id"]),
                local_path=str(tmp_p),
                name=safe_name,
                convert_legacy_office=convert_legacy,
            )
            return {"ok": True, "account": ctx["account"], "file": res.get("file") or {}}
        finally:
            with contextlib.suppress(OSError):
                tmp_p.unlink()

    def delete_drive_file(self, file_id: str) -> Dict[str, Any]:
        ctx = self._require_drive_ctx(include_token=False)
        return self.adapter.drive_delete_doc(
            account=str(ctx["account"]),
            quota_project_id=str(ctx.get("quota_project_id") or ""),
            file_id=file_id,
        )

    # ========================= Engine Invocation (Colab Primary + Local Fallback) =========================

    def _ensure_remote_engine(self, account: str, session_name: str) -> None:
        sha = remote_doc_engine_sha()
        key = (account, session_name)
        with self._lock:
            if self._uploaded_engine_sessions.get(key) == sha:
                return
        script_txt = build_remote_doc_engine_script()
        with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as tf:
            tf.write(script_txt)
            tmp_p = Path(tf.name)
        try:
            busy_ctx = getattr(self.runtime_mgr, "relay_busy", contextlib.nullcontext)
            with busy_ctx():
                self.adapter.exec_code(
                    code="import os; os.makedirs('/content/qwen4_studio/docs', exist_ok=True); os.makedirs('/content/qwen4_studio/parsed_docs', exist_ok=True)",
                    account=account,
                    session_name=session_name,
                    timeout_sec=30.0,
                )
                self.adapter.upload_file(
                    local_path=str(tmp_p),
                    remote_path="content/qwen4_studio/doc_engine.py",
                    account=account,
                    session_name=session_name,
                )
            with self._lock:
                self._uploaded_engine_sessions[key] = sha
        finally:
            with contextlib.suppress(OSError):
                tmp_p.unlink()

    def _run_remote_doc_engine(
        self,
        account: str,
        session_name: str,
        action: str,
        params: Dict[str, Any],
        timeout_sec: float = 180.0,
    ) -> Dict[str, Any]:
        self._ensure_remote_engine(account, session_name)
        req_b64 = base64.b64encode(
            json.dumps({"action": action, "params": params}, ensure_ascii=False).encode("utf-8")
        ).decode("ascii")
        code = (
            "import base64, subprocess, sys\n"
            f"_req = base64.b64decode({req_b64!r})\n"
            "_p = subprocess.run([sys.executable, '/content/qwen4_studio/doc_engine.py'], "
            "input=_req, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=160)\n"
            "print(_p.stdout.decode('utf-8', errors='replace'))\n"
            "if _p.stderr:\n"
            "    print('__Q4_DOC_STDERR__' + _p.stderr.decode('utf-8', errors='replace')[-600:])\n"
        )
        busy_ctx = getattr(self.runtime_mgr, "relay_busy", contextlib.nullcontext)
        with busy_ctx():
            res = self.adapter.exec_code(
                code=code,
                account=account,
                session_name=session_name,
                timeout_sec=timeout_sec,
                auto_create=False,
            )
        stdout = str(res.get("stdout") or "")
        for ln in reversed(stdout.splitlines()):
            if ln.startswith("__Q4_DOC__"):
                parsed = json.loads(ln[len("__Q4_DOC__"):].strip())
                if not parsed.get("ok"):
                    raise RuntimeError(str(parsed.get("error") or "Colab 文档引擎执行失败"))
                return parsed
        raise RuntimeError(f"Colab 文档引擎未返回有效结果: {stdout[-400:]}")

    def _run_local_doc_engine(self, action: str, params: Dict[str, Any], timeout_sec: float = 60.0) -> Dict[str, Any]:
        script_txt = build_remote_doc_engine_script()
        if not self.local_engine_script.is_file() or self.local_engine_script.read_text(encoding="utf-8") != script_txt:
            self.local_engine_script.write_text(script_txt, encoding="utf-8")
        env = os.environ.copy()
        env["QWEN4_DOC_BASE"] = str(self.local_parsed_dir)
        env["QWEN4_DOC_RAW"] = str(self.local_raw_dir)
        env["PYTHONUTF8"] = "1"
        payload_bytes = json.dumps({"action": action, "params": params}, ensure_ascii=False).encode("utf-8")
        kwargs: Dict[str, Any] = {
            "input": payload_bytes,
            "capture_output": True,
            "timeout": timeout_sec,
            "env": env,
        }
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kwargs["creationflags"] = CREATE_NO_WINDOW
            kwargs["startupinfo"] = si
        proc = subprocess.run([sys.executable, str(self.local_engine_script)], **kwargs)
        stdout = safe_decode(proc.stdout)
        for ln in reversed(stdout.splitlines()):
            if ln.startswith("__Q4_DOC__"):
                parsed = json.loads(ln[len("__Q4_DOC__"):].strip())
                if not parsed.get("ok"):
                    raise RuntimeError(str(parsed.get("error") or "本地文档解析失败"))
                return parsed
        err = safe_decode(proc.stderr).strip()
        raise RuntimeError(f"本地文档解析未返回有效输出: {(err or stdout)[-400:]}")

    def _dispatch_doc_engine(self, doc_id: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            rec = self._docs.get(doc_id)
        engine_target = str((rec or {}).get("engine_location") or "")
        colab = self._active_colab_session()
        if engine_target == "local" or colab is None:
            return self._run_local_doc_engine(action, params)
        return self._run_remote_doc_engine(colab[0], colab[1], action, params)

    # ========================= High-Level Document Operations =========================

    def ingest_local_upload(self, raw_bytes: bytes, filename: str, *, save_to_drive: bool = True) -> Dict[str, Any]:
        safe_name = sanitize_filename(filename, fallback="document.txt")
        ext = Path(safe_name).suffix.lower()
        if ext not in SUPPORTED_DOC_EXTS:
            raise ValueError(f"暂不支持该文档格式 ({ext or '无后缀'})；支持 PDF/Word/Excel/PPT/CSV/文本/代码")

        colab = self._active_colab_session()

        # Path 1: Drive enabled + Colab ready -> upload once to Drive, then Colab parses via Google backbone & caches!
        if save_to_drive and bool(self.cfg.get("drive_enabled", True)):
            drv_status = self.get_drive_status(auto_enable=False, include_token=False)
            if drv_status.get("enabled"):
                up = self.upload_file_to_drive(raw_bytes, safe_name)
                finfo = up.get("file") or {}
                if finfo.get("id"):
                    return self.ingest_drive_file(
                        file_id=str(finfo["id"]),
                        name=str(finfo.get("name") or safe_name),
                        mime_type=str(finfo.get("mimeType") or ""),
                        md5=str(finfo.get("md5Checksum") or ""),
                    )

        # Path 2: Colab ready (without Drive) -> upload directly to Colab /content/qwen4_studio/docs/ & parse
        if colab is not None:
            account, session_name = colab
            with tempfile.NamedTemporaryFile(suffix=ext or ".bin", delete=False) as tf:
                tf.write(raw_bytes)
                tmp_p = Path(tf.name)
            try:
                remote_rel = f"content/qwen4_studio/docs/{safe_name}"
                self._ensure_remote_engine(account, session_name)
                busy_ctx = getattr(self.runtime_mgr, "relay_busy", contextlib.nullcontext)
                with busy_ctx():
                    self.adapter.upload_file(
                        local_path=str(tmp_p),
                        remote_path=remote_rel,
                        account=account,
                        session_name=session_name,
                    )
                res = self._run_remote_doc_engine(
                    account,
                    session_name,
                    "ingest",
                    {"file_path": f"/{remote_rel}", "name": safe_name},
                )
                doc = dict(res.get("doc") or {})
                doc["engine_location"] = "colab"
                doc["colab_account"] = account
                with self._lock:
                    self._docs[str(doc["doc_id"])] = doc
                self._save_index()
                return {"ok": True, "doc": doc, "engine": "colab"}
            finally:
                with contextlib.suppress(OSError):
                    tmp_p.unlink()

        # Path 3: Direct/Offline fallback -> parse locally for lightweight text/CSV/Markdown (or guide user to start Colab)
        if ext in {".pdf", ".docx", ".xlsx", ".xlsm", ".pptx", ".doc", ".xls", ".ppt"}:
            raise RuntimeError(
                f"解析 {ext.upper()} 办公文档需连接 Colab 运行时（或先启用 Google Drive）。"
                "请先在「☁️ 算力与部署」启动 Colab T4/L4 后再上传该文档。"
            )
        local_src = self.local_raw_dir / safe_name
        local_src.write_bytes(raw_bytes)
        res = self._run_local_doc_engine("ingest", {"file_path": str(local_src), "name": safe_name})
        doc = dict(res.get("doc") or {})
        doc["engine_location"] = "local"
        with self._lock:
            self._docs[str(doc["doc_id"])] = doc
        self._save_index()
        return {"ok": True, "doc": doc, "engine": "local"}

    def ingest_drive_file(
        self,
        *,
        file_id: str,
        name: str,
        mime_type: str = "",
        md5: str = "",
    ) -> Dict[str, Any]:
        colab = self._active_colab_session()
        if colab is None:
            raise RuntimeError("解析 Google Drive 文档需要先启动 Colab 运行时（将在 Colab 端零显存高速拉取并解析）。")
        ctx = self._require_drive_ctx(include_token=True)
        account, session_name = colab
        res = self._run_remote_doc_engine(
            account,
            session_name,
            "ingest",
            {
                "drive_file_id": file_id,
                "drive_mime": mime_type,
                "name": name,
                "md5": md5,
                "drive_token": str(ctx.get("access_token") or ""),
                "quota_project_id": str(ctx.get("quota_project_id") or ""),
                "cache_folder_id": str(ctx.get("cache_folder_id") or ""),
            },
            timeout_sec=210.0,
        )
        doc = dict(res.get("doc") or {})
        doc["engine_location"] = "colab"
        doc["colab_account"] = account
        doc["drive_account"] = ctx.get("account", "")
        with self._lock:
            self._docs[str(doc["doc_id"])] = doc
        self._save_index()
        return {"ok": True, "doc": doc, "cache_hit": bool(res.get("cache_hit")), "engine": "colab+drive"}

    def list_parsed_docs(self) -> List[Dict[str, Any]]:
        with self._lock:
            docs = list(self._docs.values())
        docs.sort(key=lambda d: float(d.get("updated_at") or 0), reverse=True)
        return docs

    def get_doc_outline(self, doc_id: str) -> Dict[str, Any]:
        with self._lock:
            cached = self._docs.get(doc_id)
        try:
            res = self._dispatch_doc_engine(doc_id, "outline", {"doc_id": doc_id})
            return res
        except Exception:
            if cached:
                return {"ok": True, "doc": cached}
            raise

    def search_doc(self, doc_id: str, query: str, limit: int = 6) -> Dict[str, Any]:
        return self._dispatch_doc_engine(doc_id, "search", {"doc_id": doc_id, "query": query, "limit": limit})

    def read_doc_section(self, doc_id: str, section_index: int = 1, count: int = 2, max_chars: int = 9000) -> Dict[str, Any]:
        return self._dispatch_doc_engine(
            doc_id,
            "read",
            {"doc_id": doc_id, "section_index": section_index, "count": count, "max_chars": max_chars},
        )

    def query_doc_table(self, doc_id: str, sql: str) -> Dict[str, Any]:
        return self._dispatch_doc_engine(doc_id, "query_table", {"doc_id": doc_id, "sql": sql})

    def render_doc_page(self, doc_id: str, page: int = 1, max_width: int = 1120) -> Dict[str, Any]:
        params: Dict[str, Any] = {"doc_id": doc_id, "page": page, "max_width": max_width}
        with self._lock:
            rec = self._docs.get(doc_id) or {}
        if rec.get("drive_file_id"):
            with contextlib.suppress(Exception):
                ctx = self.get_drive_status(auto_enable=False, include_token=True)
                if ctx.get("enabled") and ctx.get("access_token"):
                    params["drive_token"] = str(ctx["access_token"])
                    params["quota_project_id"] = str(ctx.get("quota_project_id") or "")
        return self._dispatch_doc_engine(doc_id, "render_page", params)

    def delete_parsed_doc(self, doc_id: str) -> Dict[str, Any]:
        with contextlib.suppress(Exception):
            self._dispatch_doc_engine(doc_id, "delete", {"doc_id": doc_id})
        with self._lock:
            self._docs.pop(doc_id, None)
        self._save_index()
        return {"ok": True, "doc_id": doc_id}

    def build_chat_doc_context(self, doc_ids: List[str], user_query: str = "", max_total_chars: int = 9000) -> Tuple[str, List[str]]:
        """Build concise structured document context (and optional scanned PDF page images) for Chat Studio."""
        if not doc_ids:
            return "", []
        blocks: List[str] = []
        extra_images: List[str] = []
        per_doc_budget = max(1500, max_total_chars // max(1, len(doc_ids)))

        for did in doc_ids[:4]:
            with self._lock:
                meta = self._docs.get(did)
            if not meta:
                continue
            name = str(meta.get("name") or did)
            kind = str(meta.get("kind") or "doc")
            header = f"### 附件文档：{name} (`{did}`, 类型={kind}, 页/片段数={meta.get('page_count', 0)})"
            body_parts = [header]

            # If user asked a specific question on a multi-section doc, search first!
            used_sections: List[Dict[str, Any]] = []
            if user_query.strip() and int(meta.get("section_count") or 0) > 2:
                with contextlib.suppress(Exception):
                    sres = self.search_doc(did, user_query.strip()[:80], limit=3)
                    for h in (sres.get("hits") or [])[:3]:
                        rres = self.read_doc_section(did, section_index=int(h["section_index"]), count=1, max_chars=per_doc_budget // 2)
                        used_sections.extend(rres.get("sections") or [])
            if not used_sections:
                with contextlib.suppress(Exception):
                    rres = self.read_doc_section(did, section_index=1, count=3, max_chars=per_doc_budget)
                    used_sections.extend(rres.get("sections") or [])

            if used_sections:
                for sec in used_sections:
                    body_parts.append(f"#### [{sec.get('title', '')}]\n{sec.get('content', '')}")
            elif meta.get("summary_preview"):
                body_parts.append(str(meta["summary_preview"])[:per_doc_budget])

            # If PDF has scanned pages and vision is enabled, auto-render first up to 2 scanned pages for Qwen4 vision!
            scanned = meta.get("scanned_pages") if isinstance(meta.get("scanned_pages"), list) else []
            if scanned and len(extra_images) < 4:
                for pg in scanned[:2]:
                    with contextlib.suppress(Exception):
                        rendered = self.render_doc_page(did, page=int(pg))
                        if rendered.get("data_url"):
                            extra_images.append(str(rendered["data_url"]))
                            body_parts.append(f"> [已自动渲染第 {pg} 页扫描图像供多模态视觉分析]")

            blocks.append("\n".join(body_parts)[:per_doc_budget + 400])

        return "\n\n---\n\n".join(blocks), extra_images

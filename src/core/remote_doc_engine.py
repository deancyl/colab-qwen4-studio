"""Generator for the self-contained Colab-side zero-VRAM document engine (`/content/qwen4_studio/doc_engine.py`).

Implements Scheme C:
- Google Drive API v3 native export (Docs -> text/markdown, Sheets -> xlsx, Slides -> pptx) + ParsedCache sync
- Born-digital PDF -> pymupdf4llm (fallback fitz) with automatic scanned/low-text page detection
- PDF page-to-image rendering for Qwen4's resident multimodal vision encoder (0 extra OCR VRAM)
- Office (.docx/.pptx/.html) -> Microsoft MarkItDown (with python-docx/python-pptx fallbacks)
- Excel/CSV (.xlsx/.xlsm/.csv) -> schema/stats + per-doc SQLite read-only SELECT query engine
- Built-in SQLite FTS5 + CJK substring search index (0 vector DB / 0 embedding model)
"""

from __future__ import annotations

import hashlib

_REMOTE_DOC_ENGINE_SCRIPT = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zero-VRAM Document Triage Parser, SQLite FTS5 Search & Read-Only Excel SQL Engine."""

import base64
import csv
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_DIR = Path(os.environ.get("QWEN4_DOC_BASE", "/content/qwen4_studio/parsed_docs")).resolve()
RAW_DIR = Path(os.environ.get("QWEN4_DOC_RAW", "/content/qwen4_studio/docs")).resolve()
BASE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)

_SAFE_SQL_FORBIDDEN_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|load_extension)\b",
    re.IGNORECASE,
)


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gbk", "cp936"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _safe_table_name(raw: str, idx: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", (raw or "").strip()).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"sheet_{idx}_{cleaned}" if cleaned else f"sheet_{idx}"
    return cleaned[:48]


def _safe_col_name(raw, idx: int, seen: set) -> str:
    txt = str(raw if raw is not None else "").strip()
    cleaned = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fff]+", "_", txt).strip("_") or f"col_{idx}"
    if cleaned[0].isdigit():
        cleaned = f"c_{cleaned}"
    base = cleaned[:40]
    cand = base
    n = 2
    while cand.lower() in seen:
        cand = f"{base}_{n}"
        n += 1
    seen.add(cand.lower())
    return cand


def _coerce_cell(val):
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return val
    s = str(val).strip()
    if not s:
        return ""
    num_s = s.replace(",", "").replace("¥", "").replace("$", "").replace("￥", "")
    if re.fullmatch(r"[+-]?\d+", num_s):
        try:
            return int(num_s)
        except ValueError:
            pass
    if re.fullmatch(r"[+-]?\d+\.\d+", num_s):
        try:
            return float(num_s)
        except ValueError:
            pass
    return s


def _ensure_deps(need_pdf: bool = False, need_office: bool = False, need_excel: bool = False) -> None:
    to_install = []
    if need_pdf:
        try:
            import fitz  # noqa: F401
        except ImportError:
            to_install.append("pymupdf")
        try:
            import pymupdf4llm  # noqa: F401
        except ImportError:
            to_install.append("pymupdf4llm")
    if need_office:
        try:
            import markitdown  # noqa: F401
        except ImportError:
            to_install.append("markitdown[docx,pptx,xlsx]")
    if need_excel:
        try:
            import openpyxl  # noqa: F401
        except ImportError:
            to_install.append("openpyxl")
    if to_install:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", *to_install],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )


def _drive_headers(token: str, qp: str) -> dict:
    h = {"Authorization": f"Bearer {token}"}
    if qp:
        h["X-Goog-User-Project"] = qp
    return h


def _drive_find_cache(token: str, qp: str, cache_fid: str, cache_name: str):
    if not token or not cache_fid:
        return None
    esc = cache_name.replace("\\", "\\\\").replace("'", "\\'")
    q = urllib.parse.quote(f"name = '{esc}' and '{cache_fid}' in parents and trashed = false")
    req = urllib.request.Request(
        f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name)&pageSize=1",
        headers=_drive_headers(token, qp),
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            files = json.loads(r.read().decode("utf-8", errors="replace")).get("files") or []
            if not files:
                return None
            fid = files[0]["id"]
        dl = urllib.request.Request(
            f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(fid)}?alt=media",
            headers=_drive_headers(token, qp),
        )
        with urllib.request.urlopen(dl, timeout=30) as r2:
            return json.loads(r2.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def _drive_save_cache(token: str, qp: str, cache_fid: str, cache_name: str, bundle: dict) -> bool:
    if not token or not cache_fid:
        return False
    try:
        raw_json = json.dumps(bundle, ensure_ascii=False).encode("utf-8")
        if len(raw_json) > 8 * 1024 * 1024:
            return False
        boundary = f"----Qwen4Cache{int(time.time() * 1000)}"
        meta = json.dumps({"name": cache_name, "parents": [cache_fid]}, ensure_ascii=False).encode("utf-8")
        body = (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8")
            + meta
            + f"\r\n--{boundary}\r\nContent-Type: application/json\r\n\r\n".encode("utf-8")
            + raw_json
            + f"\r\n--{boundary}--\r\n".encode("utf-8")
        )
        hdrs = _drive_headers(token, qp)
        hdrs["Content-Type"] = f"multipart/related; boundary={boundary}"
        hdrs["Content-Length"] = str(len(body))
        req = urllib.request.Request(
            "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id",
            data=body,
            headers=hdrs,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=45) as r:
            r.read()
        return True
    except Exception:
        return False


_DRIVE_MIME_TO_EXT = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation": ".pptx",
    "application/msword": ".doc",
    "application/vnd.ms-excel": ".xls",
    "application/vnd.ms-powerpoint": ".ppt",
    "text/csv": ".csv",
    "text/markdown": ".md",
    "text/html": ".html",
    "text/plain": ".txt",
    "application/json": ".json",
}


def _download_from_drive(file_id: str, mime: str, orig_name: str, token: str, qp: str, dest_dir: Path):
    dest_dir.mkdir(parents=True, exist_ok=True)
    hdrs = _drive_headers(token, qp)
    safe_base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", orig_name or file_id).strip(". ") or "doc"
    if mime == "application/vnd.google-apps.document":
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}/export?mimeType=text%2Fmarkdown"
        out_p = dest_dir / f"{safe_base}.md"
        parser_hint = "google_doc_md"
    elif mime == "application/vnd.google-apps.spreadsheet":
        exp = urllib.parse.quote("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", safe="")
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}/export?mimeType={exp}"
        out_p = dest_dir / f"{safe_base}.xlsx"
        parser_hint = "google_sheet_xlsx"
    elif mime == "application/vnd.google-apps.presentation":
        exp = urllib.parse.quote("application/vnd.openxmlformats-officedocument.presentationml.presentation", safe="")
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}/export?mimeType={exp}"
        out_p = dest_dir / f"{safe_base}.pptx"
        parser_hint = "google_slide_pptx"
    else:
        url = f"https://www.googleapis.com/drive/v3/files/{urllib.parse.quote(file_id)}?alt=media"
        inferred_ext = _DRIVE_MIME_TO_EXT.get((mime or "").strip().lower(), "")
        if inferred_ext and not Path(safe_base).suffix:
            safe_base = f"{safe_base}{inferred_ext}"
        out_p = dest_dir / safe_base
        parser_hint = ""
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=120) as resp:
        with open(out_p, "wb") as fh:
            shutil.copyfileobj(resp, fh)
    return out_p, parser_hint


def _split_markdown_sections(md_text: str, default_title: str = "正文", max_chars: int = 3600):
    lines = (md_text or "").splitlines()
    sections = []
    cur_title = default_title
    cur_buf = []

    def _flush():
        nonlocal cur_buf
        txt = "\n".join(cur_buf).strip()
        if not txt:
            cur_buf = []
            return
        if len(txt) <= max_chars:
            sections.append({"title": cur_title, "page": 0, "content": txt})
        else:
            part = 1
            pos = 0
            n_txt = len(txt)
            while pos < n_txt:
                end = min(n_txt, pos + max_chars)
                if end < n_txt:
                    # Prefer paragraph -> newline -> whitespace boundary to avoid cutting mid-word
                    min_split = pos + max(200, int(max_chars * 0.6))
                    cut = txt.rfind("\n\n", min_split, end)
                    if cut == -1:
                        cut = txt.rfind("\n", min_split, end)
                    if cut == -1:
                        cut = txt.rfind(" ", min_split, end)
                    if cut > pos:
                        end = cut
                chunk = txt[pos:end].strip()
                if chunk:
                    sections.append({
                        "title": f"{cur_title} (片段 {part})",
                        "page": 0,
                        "content": chunk,
                    })
                    part += 1
                pos = end
                while pos < n_txt and txt[pos] in "\r\n \t":
                    pos += 1
        cur_buf = []

    for ln in lines:
        m = re.match(r"^(#{1,3})\s+(.+)$", ln.strip())
        if m and cur_buf:
            _flush()
            cur_title = m.group(2).strip()[:80]
            cur_buf.append(ln)
        else:
            if m and not cur_buf:
                cur_title = m.group(2).strip()[:80]
            cur_buf.append(ln)
    _flush()
    if not sections:
        sections.append({"title": default_title, "page": 0, "content": (md_text or "").strip()})
    return sections


def _parse_pdf(path: Path):
    _ensure_deps(need_pdf=True)
    import fitz

    doc = fitz.open(str(path))
    page_count = len(doc)
    scanned_pages = []
    sections = []
    use_4llm = False
    try:
        import pymupdf4llm
        use_4llm = True
    except ImportError:
        pymupdf4llm = None

    for idx in range(page_count):
        page_num = idx + 1
        page = doc[idx]
        txt = ""
        if use_4llm:
            try:
                txt = str(pymupdf4llm.to_markdown(doc, pages=[idx]) or "").strip()
            except Exception:
                txt = ""
        if not txt:
            txt = (page.get_text("text") or "").strip()
        has_visual = bool(page.get_images(full=False) or len(page.get_drawings()) > 10)
        if len(txt) < 40 and has_visual:
            scanned_pages.append(page_num)
            if not txt:
                txt = f"[第 {page_num} 页疑似扫描件或纯图表页，可调用 doc_view_page 渲染为图片由多模态视觉读取]"
        sections.append({
            "title": f"第 {page_num} 页",
            "page": page_num,
            "content": txt,
        })
    doc.close()
    return {
        "kind": "pdf",
        "parser": "pymupdf4llm" if use_4llm else "pymupdf",
        "page_count": page_count,
        "scanned_pages": scanned_pages,
        "sections": sections,
        "sheets": [],
    }


def _populate_sqlite_table(conn: sqlite3.Connection, table_name: str, headers: list, rows: list):
    col_defs = ", ".join(f'"{c}"' for c in headers)
    conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    conn.execute(f'CREATE TABLE "{table_name}" ({col_defs})')
    placeholders = ", ".join(["?"] * len(headers))
    batch = []
    for r in rows:
        padded = [_coerce_cell(r[i]) if i < len(r) else None for i in range(len(headers))]
        batch.append(padded)
        if len(batch) >= 500:
            conn.executemany(f'INSERT INTO "{table_name}" VALUES ({placeholders})', batch)
            batch.clear()
    if batch:
        conn.executemany(f'INSERT INTO "{table_name}" VALUES ({placeholders})', batch)
    conn.commit()


def _format_table_preview(table_name: str, orig_name: str, headers: list, rows: list, total_rows: int) -> str:
    lines = [
        f"### 工作表 `{orig_name}` (SQL 表名: `{table_name}`, 共 {total_rows} 行, {len(headers)} 列)",
        f"- 列名: {', '.join(headers)}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for r in rows[:15]:
        cells = [str(r[i] if i < len(r) and r[i] is not None else "").replace("|", "\\|").replace("\n", " ")[:80] for i in range(len(headers))]
        lines.append("| " + " | ".join(cells) + " |")
    if total_rows > 15:
        lines.append(f"\n> 提示：全表共 {total_rows} 行已载入只读 SQLite 表 `{table_name}`，可用 `doc_query_table` 执行精确 SQL 统计/筛选/排名。")
    return "\n".join(lines)


def _parse_tabular(path: Path, tables_db: Path):
    ext = path.suffix.lower()
    sheets_meta = []
    sections = []
    conn = sqlite3.connect(str(tables_db))
    try:
        if ext == ".csv":
            txt = _decode_bytes(path.read_bytes())
            reader = list(csv.reader(io.StringIO(txt)))
            if reader:
                seen = set()
                headers = [_safe_col_name(c, i + 1, seen) for i, c in enumerate(reader[0])]
                data_rows = [r for r in reader[1:] if any(str(x).strip() for x in r)]
                tname = _safe_table_name(path.stem, 1)
                _populate_sqlite_table(conn, tname, headers, data_rows)
                sheets_meta.append({"sheet": path.stem, "table": tname, "rows": len(data_rows), "columns": headers})
                sections.append({
                    "title": f"表格 {path.stem} ({len(data_rows)}行)",
                    "page": 1,
                    "content": _format_table_preview(tname, path.stem, headers, data_rows, len(data_rows)),
                })
        else:
            _ensure_deps(need_excel=True)
            import openpyxl

            wb = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
            try:
                for s_idx, sname in enumerate(wb.sheetnames, start=1):
                    ws = wb[sname]
                    raw_rows = []
                    for row in ws.iter_rows(values_only=True):
                        if any(v is not None and str(v).strip() != "" for v in row):
                            raw_rows.append(list(row))
                    if not raw_rows:
                        continue
                    seen = set()
                    max_cols = max(len(r) for r in raw_rows[:50])
                    hdr_raw = raw_rows[0]
                    headers = [_safe_col_name(hdr_raw[i] if i < len(hdr_raw) else "", i + 1, seen) for i in range(max_cols)]
                    data_rows = raw_rows[1:]
                    tname = _safe_table_name(sname, s_idx)
                    _populate_sqlite_table(conn, tname, headers, data_rows)
                    sheets_meta.append({"sheet": sname, "table": tname, "rows": len(data_rows), "columns": headers})
                    sections.append({
                        "title": f"Sheet: {sname} ({len(data_rows)}行)",
                        "page": s_idx,
                        "content": _format_table_preview(tname, sname, headers, data_rows, len(data_rows)),
                    })
            finally:
                wb.close()
    finally:
        conn.close()
    return {
        "kind": "spreadsheet",
        "parser": "csv+sqlite" if ext == ".csv" else "openpyxl+sqlite",
        "page_count": len(sections),
        "scanned_pages": [],
        "sections": sections or [{"title": path.name, "page": 1, "content": "(空表格)"}],
        "sheets": sheets_meta,
    }


def _parse_office_or_text(path: Path, parser_hint: str = ""):
    ext = path.suffix.lower()
    if ext in {".docx", ".pptx", ".html", ".htm", ".epub", ".rtf"}:
        _ensure_deps(need_office=True)
        md_text = ""
        used_parser = "markitdown"
        try:
            from markitdown import MarkItDown
            res = MarkItDown().convert(str(path))
            md_text = str(getattr(res, "text_content", "") or "").strip()
        except Exception:
            md_text = ""
        if not md_text and ext == ".docx":
            try:
                import docx
                d = docx.Document(str(path))
                md_text = "\n\n".join(p.text for p in d.paragraphs if p.text.strip())
                used_parser = "python-docx"
            except Exception:
                pass
        if not md_text and ext == ".pptx":
            try:
                from pptx import Presentation
                prs = Presentation(str(path))
                slides = []
                for idx, sl in enumerate(prs.slides, start=1):
                    txts = [sh.text.strip() for sh in sl.shapes if hasattr(sh, "text") and sh.text.strip()]
                    slides.append(f"## Slide {idx}\n\n" + "\n".join(txts))
                md_text = "\n\n".join(slides)
                used_parser = "python-pptx"
            except Exception:
                pass
        sections = _split_markdown_sections(md_text, default_title=path.stem)
        return {
            "kind": ext.lstrip("."),
            "parser": parser_hint or used_parser,
            "page_count": len(sections),
            "scanned_pages": [],
            "sections": sections,
            "sheets": [],
        }

    raw_text = _decode_bytes(path.read_bytes())
    sections = _split_markdown_sections(raw_text, default_title=path.stem)
    return {
        "kind": "markdown" if ext == ".md" else "text",
        "parser": parser_hint or "text",
        "page_count": len(sections),
        "scanned_pages": [],
        "sections": sections,
        "sheets": [],
    }


def _build_fts_index(index_db: Path, sections: list):
    conn = sqlite3.connect(str(index_db))
    try:
        conn.execute("DROP TABLE IF EXISTS sections")
        conn.execute("DROP TABLE IF EXISTS sections_fts")
        conn.execute(
            "CREATE TABLE sections (sec_idx INTEGER PRIMARY KEY, title TEXT, page INTEGER, content TEXT)"
        )
        fts_ok = True
        try:
            conn.execute(
                "CREATE VIRTUAL TABLE sections_fts USING fts5(title, content, content='sections', content_rowid='sec_idx')"
            )
        except sqlite3.OperationalError:
            fts_ok = False
        for idx, sec in enumerate(sections, start=1):
            t = str(sec.get("title") or f"片段 {idx}")
            p = int(sec.get("page") or 0)
            c = str(sec.get("content") or "")
            conn.execute("INSERT INTO sections (sec_idx, title, page, content) VALUES (?, ?, ?, ?)", (idx, t, p, c))
            if fts_ok:
                conn.execute("INSERT INTO sections_fts (rowid, title, content) VALUES (?, ?, ?)", (idx, t, c))
        conn.commit()
    finally:
        conn.close()


def _save_doc_dir(doc_id: str, meta: dict, sections: list, source_file: Path = None):
    ddir = BASE_DIR / doc_id
    ddir.mkdir(parents=True, exist_ok=True)
    if source_file and source_file.is_file():
        dst_src = ddir / f"source{source_file.suffix.lower() or '.bin'}"
        if source_file.resolve() != dst_src.resolve():
            shutil.copy2(source_file, dst_src)
        meta["source_file"] = str(dst_src)
    _build_fts_index(ddir / "index.sqlite", sections)
    outline = [
        {"section_index": i + 1, "title": s.get("title", ""), "page": int(s.get("page") or 0), "chars": len(s.get("content", ""))}
        for i, s in enumerate(sections)
    ]
    total_chars = sum(x["chars"] for x in outline)
    preview = "\n\n".join(str(s.get("content") or "") for s in sections[:2])[:1800]
    meta.update({
        "doc_id": doc_id,
        "section_count": len(sections),
        "total_chars": total_chars,
        "outline": outline[:120],
        "summary_preview": preview,
        "updated_at": time.time(),
    })
    (ddir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def action_ingest(params: dict):
    drive_file_id = str(params.get("drive_file_id") or "").strip()
    drive_mime = str(params.get("drive_mime") or "").strip()
    drive_token = str(params.get("drive_token") or "").strip()
    quota_project = str(params.get("quota_project_id") or "").strip()
    cache_fid = str(params.get("cache_folder_id") or "").strip()
    orig_name = str(params.get("name") or "").strip()
    file_path_str = str(params.get("file_path") or "").strip()

    parser_hint = ""
    cache_hit = False
    src_path = None
    doc_hash = str(params.get("md5") or "").strip()

    if drive_file_id:
        if not doc_hash:
            doc_hash = hashlib.sha1(f"{drive_file_id}:{orig_name}".encode("utf-8")).hexdigest()[:16]
        doc_id = f"doc_{doc_hash[:12]}"
        ddir = BASE_DIR / doc_id
        ddir.mkdir(parents=True, exist_ok=True)
        cache_name = f"{doc_id}_bundle.json"

        # Fast-path: check Drive ParsedCache for text/office/pdf documents (spreadsheets still need local tables.sqlite)
        is_spreadsheet = (
            drive_mime == "application/vnd.google-apps.spreadsheet"
            or orig_name.lower().endswith((".xlsx", ".xlsm", ".csv"))
        )
        if not is_spreadsheet and drive_token and cache_fid:
            cached = _drive_find_cache(drive_token, quota_project, cache_fid, cache_name)
            if isinstance(cached, dict) and isinstance(cached.get("sections"), list):
                meta = dict(cached.get("meta") or {})
                meta["cache_hit"] = True
                meta["drive_file_id"] = drive_file_id
                saved = _save_doc_dir(doc_id, meta, cached["sections"])
                # Also download PDF binary lazily only if needed by render_page
                return {"ok": True, "doc": saved, "cache_hit": True}

        src_path, parser_hint = _download_from_drive(
            drive_file_id, drive_mime, orig_name, drive_token, quota_project, RAW_DIR / doc_id
        )
    else:
        src_path = Path(file_path_str).resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"待解析文件不存在: {src_path}")
        if not orig_name:
            orig_name = src_path.name
        if not doc_hash:
            h = hashlib.md5()
            with open(src_path, "rb") as fh:
                for blk in iter(lambda: fh.read(262144), b""):
                    h.update(blk)
            doc_hash = h.hexdigest()
        doc_id = f"doc_{doc_hash[:12]}"
        ddir = BASE_DIR / doc_id
        ddir.mkdir(parents=True, exist_ok=True)

    ext = src_path.suffix.lower()
    tables_db = ddir / "tables.sqlite"
    if ext == ".pdf":
        parsed = _parse_pdf(src_path)
    elif ext in {".xlsx", ".xlsm", ".csv"}:
        parsed = _parse_tabular(src_path, tables_db)
    elif ext in {".doc", ".xls", ".ppt"}:
        raise RuntimeError(
            f"旧版二进制 Office 格式 ({ext}) 建议开启 Google Drive 文档库由云端自动转换，或另存为 .docx/.xlsx/.pptx 后上传。"
        )
    else:
        parsed = _parse_office_or_text(src_path, parser_hint=parser_hint)

    meta = {
        "name": orig_name or src_path.name,
        "kind": parsed["kind"],
        "parser": parsed["parser"],
        "page_count": parsed["page_count"],
        "scanned_pages": parsed["scanned_pages"],
        "sheets": parsed["sheets"],
        "has_tables_db": tables_db.is_file() and bool(parsed["sheets"]),
        "drive_file_id": drive_file_id,
        "source_mode": "drive" if drive_file_id else "upload",
        "cache_hit": cache_hit,
    }
    saved = _save_doc_dir(doc_id, meta, parsed["sections"], source_file=src_path)

    if drive_token and cache_fid and parsed["kind"] != "spreadsheet":
        _drive_save_cache(
            drive_token,
            quota_project,
            cache_fid,
            f"{doc_id}_bundle.json",
            {"meta": saved, "sections": parsed["sections"]},
        )

    return {"ok": True, "doc": saved, "cache_hit": cache_hit}


def _load_meta(doc_id: str) -> dict:
    clean_id = re.sub(r"[^a-zA-Z0-9_-]", "", doc_id or "")
    mp = BASE_DIR / clean_id / "meta.json"
    if not mp.is_file():
        raise FileNotFoundError(f"未找到已解析文档: {doc_id}")
    return json.loads(mp.read_text(encoding="utf-8"))


def action_list():
    docs = []
    for mp in sorted(BASE_DIR.glob("*/meta.json")):
        try:
            docs.append(json.loads(mp.read_text(encoding="utf-8")))
        except Exception:
            continue
    docs.sort(key=lambda x: float(x.get("updated_at") or 0), reverse=True)
    return {"ok": True, "docs": docs}


def action_outline(params: dict):
    meta = _load_meta(str(params.get("doc_id") or ""))
    return {"ok": True, "doc": meta}


def action_search(params: dict):
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(params.get("doc_id") or ""))
    query = str(params.get("query") or "").strip()
    limit = max(1, min(int(params.get("limit") or 6), 20))
    if not query:
        raise ValueError("检索关键词不能为空")
    db = BASE_DIR / doc_id / "index.sqlite"
    if not db.is_file():
        raise FileNotFoundError(f"文档索引不存在: {doc_id}")

    hits = []
    seen = set()
    conn = sqlite3.connect(str(db))
    try:
        # 1. Try FTS5 match first
        safe_tokens = [re.sub(r'["\'*():^]', "", tok) for tok in query.split() if tok.strip()]
        if safe_tokens:
            fts_q = " ".join(f'"{t}"' for t in safe_tokens if t)
            try:
                cur = conn.execute(
                    "SELECT s.sec_idx, s.title, s.page, s.content FROM sections_fts f "
                    "JOIN sections s ON s.sec_idx = f.rowid WHERE sections_fts MATCH ? LIMIT ?",
                    (fts_q, limit),
                )
                for sec_idx, title, page, content in cur.fetchall():
                    seen.add(sec_idx)
                    hits.append({
                        "section_index": sec_idx,
                        "title": title,
                        "page": page,
                        "snippet": str(content)[:420],
                    })
            except sqlite3.OperationalError:
                pass
        # 2. Substring LIKE fallback (essential for Chinese/CJK phrases)
        if len(hits) < limit:
            like_terms = [t for t in re.split(r"\s+", query) if t] or [query]
            where = " AND ".join(["(content LIKE ? OR title LIKE ?)"] * len(like_terms))
            sql_args = []
            for t in like_terms:
                pat = f"%{t}%"
                sql_args.extend([pat, pat])
            sql_args.append(limit * 2)
            cur = conn.execute(
                f"SELECT sec_idx, title, page, content FROM sections WHERE {where} LIMIT ?",
                sql_args,
            )
            for sec_idx, title, page, content in cur.fetchall():
                if sec_idx in seen:
                    continue
                seen.add(sec_idx)
                pos = content.lower().find(like_terms[0].lower())
                start = max(0, pos - 120) if pos >= 0 else 0
                hits.append({
                    "section_index": sec_idx,
                    "title": title,
                    "page": page,
                    "snippet": content[start:start + 420],
                })
                if len(hits) >= limit:
                    break
    finally:
        conn.close()
    return {"ok": True, "doc_id": doc_id, "query": query, "hits": hits}


def action_read(params: dict):
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(params.get("doc_id") or ""))
    start_sec = max(1, int(params.get("section_index") or params.get("page") or 1))
    count = max(1, min(int(params.get("count") or 2), 24))
    max_chars = max(500, min(int(params.get("max_chars") or 12000), 32000))
    db = BASE_DIR / doc_id / "index.sqlite"
    if not db.is_file():
        raise FileNotFoundError(f"文档索引不存在: {doc_id}")
    conn = sqlite3.connect(str(db))
    try:
        cur = conn.execute(
            "SELECT sec_idx, title, page, content FROM sections WHERE sec_idx >= ? ORDER BY sec_idx ASC LIMIT ?",
            (start_sec, count),
        )
        rows = cur.fetchall()
    finally:
        conn.close()
    out_sections = []
    used = 0
    for sec_idx, title, page, content in rows:
        remain = max_chars - used
        if remain <= 0:
            break
        raw_s = str(content)
        if len(raw_s) <= remain:
            piece = raw_s
        else:
            min_cut = max(80, int(remain * 0.65))
            cut = raw_s.rfind("\n\n", min_cut, remain)
            if cut == -1:
                cut = raw_s.rfind("\n", min_cut, remain)
            if cut == -1:
                cut = raw_s.rfind(" ", min_cut, remain)
            piece = raw_s[:cut if cut > 0 else remain].rstrip()
        out_sections.append({
            "section_index": sec_idx,
            "title": title,
            "page": page,
            "content": piece,
            "truncated": len(raw_s) > len(piece),
        })
        used += len(piece)
    return {"ok": True, "doc_id": doc_id, "sections": out_sections}


def action_query_table(params: dict):
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(params.get("doc_id") or ""))
    sql = str(params.get("sql") or "").strip().rstrip(";").strip()
    if not sql:
        raise ValueError("SQL 查询语句不能为空")
    if ";" in sql:
        raise ValueError("仅允许单条只读 SELECT 查询（禁止分号拼接多条语句）")
    low = sql.lstrip().lower()
    if not (low.startswith("select ") or low.startswith("with ")):
        raise ValueError("安全策略仅允许只读 SELECT / WITH 查询")
    if _SAFE_SQL_FORBIDDEN_RE.search(sql):
        raise ValueError("检测到被禁止的 SQL 关键字，仅允许只读查询")

    tdb = BASE_DIR / doc_id / "tables.sqlite"
    if not tdb.is_file():
        raise FileNotFoundError(f"该文档不是结构化表格或未生成 SQLite 视图: {doc_id}")

    conn = sqlite3.connect(f"{tdb.resolve().as_uri()}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only = ON")
        cur = conn.execute(sql)
        cols = [d[0] for d in (cur.description or [])]
        rows = [list(r) for r in cur.fetchmany(100)]
    finally:
        conn.close()
    return {"ok": True, "doc_id": doc_id, "columns": cols, "row_count": len(rows), "rows": rows}


def action_render_page(params: dict):
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(params.get("doc_id") or ""))
    page_num = max(1, int(params.get("page") or 1))
    max_width = max(480, min(int(params.get("max_width") or 1120), 1600))
    meta = _load_meta(doc_id)
    src_file = Path(str(meta.get("source_file") or ""))
    if (not src_file.is_file()) and meta.get("drive_file_id") and params.get("drive_token"):
        src_file, _ = _download_from_drive(
            str(meta["drive_file_id"]),
            "application/pdf",
            str(meta.get("name") or f"{doc_id}.pdf"),
            str(params["drive_token"]),
            str(params.get("quota_project_id") or ""),
            BASE_DIR / doc_id,
        )
    if not src_file.is_file() or src_file.suffix.lower() != ".pdf":
        raise FileNotFoundError(f"未找到可渲染的 PDF 源文件: {doc_id}")

    _ensure_deps(need_pdf=True)
    import fitz

    doc = fitz.open(str(src_file))
    try:
        if page_num > len(doc):
            raise ValueError(f"页码超出范围 (1..{len(doc)})")
        page = doc[page_num - 1]
        zoom = min(2.0, max_width / max(1.0, page.rect.width))
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        img_bytes = pix.tobytes("jpeg")
        b64 = base64.b64encode(img_bytes).decode("ascii")
        return {
            "ok": True,
            "doc_id": doc_id,
            "page": page_num,
            "width": pix.width,
            "height": pix.height,
            "mime": "image/jpeg",
            "data_url": f"data:image/jpeg;base64,{b64}",
        }
    finally:
        doc.close()


def action_delete(params: dict):
    doc_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(params.get("doc_id") or ""))
    ddir = BASE_DIR / doc_id
    if ddir.is_dir():
        shutil.rmtree(ddir, ignore_errors=True)
    return {"ok": True, "doc_id": doc_id}


def main():
    raw = sys.stdin.read().strip()
    if not raw:
        print("__Q4_DOC__" + json.dumps({"ok": False, "error": "Empty doc_engine request"}))
        return 1
    try:
        req = json.loads(raw)
        act = str(req.get("action") or "").strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        if act == "ingest":
            res = action_ingest(params)
        elif act == "list":
            res = action_list()
        elif act == "outline":
            res = action_outline(params)
        elif act == "search":
            res = action_search(params)
        elif act == "read":
            res = action_read(params)
        elif act == "query_table":
            res = action_query_table(params)
        elif act == "render_page":
            res = action_render_page(params)
        elif act == "delete":
            res = action_delete(params)
        else:
            res = {"ok": False, "error": f"Unknown doc_engine action: {act}"}
        print("__Q4_DOC__" + json.dumps(res, ensure_ascii=False))
        return 0 if res.get("ok") else 1
    except Exception as exc:
        print("__Q4_DOC__" + json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_remote_doc_engine_script() -> str:
    """Return the standalone Colab/local Python document engine script."""
    return _REMOTE_DOC_ENGINE_SCRIPT


def remote_doc_engine_sha() -> str:
    return hashlib.sha256(_REMOTE_DOC_ENGINE_SCRIPT.encode("utf-8")).hexdigest()[:16]

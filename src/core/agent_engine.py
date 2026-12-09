"""Sandboxed ReAct / OpenAI Tool-Calling Agent Engine for Qwen4-35B-A3B.

Supports:
- Native OpenAI `tool_calls` AND fallback `<tool_call>{"name":..., "arguments":...}</tool_call>` parsing
- Safe AST math calculator (no eval/exec)
- SSRF-guarded public HTTP text fetcher
- Path-jailed sandbox workspace file listing/reading/writing (`data/agent_sandbox/`)
- Live runtime telemetry inspection
"""

from __future__ import annotations

import ast
import datetime as _dt
import html
import ipaddress
import json
import math
import operator as _op
import re
import socket
import time
import urllib.parse
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import httpx

try:
    from .coding_gateway_adapter import extract_fallback_tool_calls
    from .storage_utils import atomic_write_text, create_safe_httpx_client, safe_resolve_under
except (ImportError, ValueError):
    from core.coding_gateway_adapter import extract_fallback_tool_calls  # type: ignore
    from core.storage_utils import atomic_write_text, create_safe_httpx_client, safe_resolve_under  # type: ignore

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*.*?\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_HTML_SCRIPT_RE = re.compile(r"<(script|style|noscript)[^>]*>.*?</\1>", re.DOTALL | re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

_BIN_OPS: Dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: _op.add,
    ast.Sub: _op.sub,
    ast.Mult: _op.mul,
    ast.Div: _op.truediv,
    ast.FloorDiv: _op.floordiv,
    ast.Mod: _op.mod,
    ast.Pow: _op.pow,
}
_UNARY_OPS: Dict[type, Callable[[Any], Any]] = {
    ast.UAdd: _op.pos,
    ast.USub: _op.neg,
}
_SAFE_MATH_FUNCS: Dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}
_SAFE_MATH_CONSTS: Dict[str, float] = {"pi": math.pi, "e": math.e}


def safe_eval_math(expression: str) -> float:
    """Safely evaluate an arithmetic expression via Python AST allowlist (no eval/exec, bounded magnitude)."""
    expr = (expression or "").strip()
    if not expr or len(expr) > 256:
        raise ValueError("数学表达式为空或过长（上限 256 字符）")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"数学表达式语法错误: {exc.msg}") from exc

    def _check_num(val: Any) -> float:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError("表达式仅允许数值运算")
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError("数值超出安全浮点范围，已拦截") from exc
        if not math.isfinite(fval):
            raise ValueError("计算结果超出有限数值范围（Inf/NaN）")
        return fval

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"不允许的常量类型: {type(node.value).__name__}")
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id in _SAFE_MATH_CONSTS:
                return _SAFE_MATH_CONSTS[node.id]
            raise ValueError(f"不允许的标识符: {node.id}")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _check_num(_UNARY_OPS[type(node.op)](_check_num(_eval(node.operand))))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _check_num(_eval(node.left))
            right = _check_num(_eval(node.right))
            if isinstance(node.op, ast.Pow):
                if abs(right) > 1000:
                    raise ValueError("幂指数过大，已安全拦截")
                if left == 0 and right < 0:
                    raise ValueError("0 不能进行负次幂运算")
                if left < 0 and not float(right).is_integer():
                    raise ValueError("负数不支持非整数次幂（暂不返回复数）")
                if abs(left) > 1.0 and right > 0 and right * math.log10(abs(left)) > 300.0:
                    raise ValueError("幂运算结果超出安全范围，已拦截")
            try:
                return _check_num(_BIN_OPS[type(node.op)](left, right))
            except ZeroDivisionError as exc:
                raise ValueError("除数不能为零") from exc
            except OverflowError as exc:
                raise ValueError("运算结果溢出，已安全拦截") from exc
        if isinstance(node, ast.List):
            return [_eval(elt) for elt in node.elts]
        if isinstance(node, ast.Tuple):
            return tuple(_eval(elt) for elt in node.elts)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_MATH_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f"不允许调用函数: {node.func.id}")
            try:
                return _check_num(fn(*[_eval(a) for a in node.args]))
            except (ValueError, TypeError, OverflowError, ZeroDivisionError) as exc:
                raise ValueError(f"函数 {node.func.id} 计算失败: {exc}") from exc
        raise ValueError(f"不允许的表达式节点: {type(node).__name__}")

    return _check_num(_eval(tree))


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        if _is_forbidden_ip(str(ip.ipv4_mapped)):
            return True
    return bool(
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_http_url(url: str) -> str:
    """Validate URL is public http/https and does not resolve to loopback/private networks (SSRF guard)."""
    raw = (url or "").strip()
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("仅支持有效的公开 http:// 或 https:// 网址")
    host = parsed.hostname.strip().lower()
    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValueError("安全策略禁止 Agent 访问本机或内网域名")
    try:
        ipaddress.ip_address(host)
        if _is_forbidden_ip(host):
            raise ValueError("安全策略禁止 Agent 访问私有/回环 IP 地址")
    except ValueError as exc:
        if "安全策略" in str(exc):
            raise
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except OSError as dns_exc:
            raise ValueError(f"域名解析失败: {dns_exc}") from dns_exc
        for info in infos:
            addr = info[4][0]
            if _is_forbidden_ip(addr):
                raise ValueError(f"目标域名解析到了受限内网地址 ({addr})，已拦截")
    return raw


def parse_xml_tool_calls(text: str) -> List[Dict[str, Any]]:
    """Extract fallback `<tool_call>` payloads (Qwen4 native XML `<function=...>` and JSON) emitted by GGUF models."""
    _, extracted = extract_fallback_tool_calls(text or "")
    calls: List[Dict[str, Any]] = []
    for idx, tc in enumerate(extracted, start=1):
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        calls.append({
            "id": str(tc.get("id") or f"call_tag_{idx}"),
            "name": name,
            "arguments": args if isinstance(args, dict) else {},
        })
    return calls


class AgentEngine:
    """Executes multi-step tool-augmented Agent runs against the active Qwen4 upstream."""

    def __init__(
        self,
        *,
        upstream: Any,
        runtime_mgr: Any,
        sandbox_dir: Path,
        http_proxy: str = "",
        doc_mgr: Any = None,
    ) -> None:
        self.upstream = upstream
        self.runtime_mgr = runtime_mgr
        self.sandbox_dir = Path(sandbox_dir).resolve()
        self.sandbox_dir.mkdir(parents=True, exist_ok=True)
        self.http_proxy = (http_proxy or "").strip()
        self.doc_mgr = doc_mgr

    def list_tools_catalog(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "get_current_time",
                "label": "当前时间",
                "description": "获取本机当前日期、时间与星期。",
                "default_enabled": True,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "python_calculator",
                "label": "安全计算器",
                "description": "使用安全数学引擎精确计算四则运算、乘方、开方、三角函数与统计汇总。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string", "description": "数学表达式，如 (12500 - 9800) / 9800 * 100"}},
                    "required": ["expression"],
                },
            },
            {
                "name": "workspace_list_files",
                "label": "沙箱文件列表",
                "description": "列出 Agent 专属安全沙箱目录中的文件。",
                "default_enabled": True,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "workspace_read_file",
                "label": "读取沙箱文件",
                "description": "读取 Agent 沙箱目录中的指定文本文件内容（最多 12000 字符）。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {"filename": {"type": "string", "description": "相对沙箱目录的文件名，如 notes.md"}},
                    "required": ["filename"],
                },
            },
            {
                "name": "workspace_write_note",
                "label": "写入沙箱笔记",
                "description": "将分析报告、代码或笔记安全保存到 Agent 沙箱目录中。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "保存的文件名，如 summary.md"},
                        "content": {"type": "string", "description": "UTF-8 文本内容"},
                    },
                    "required": ["filename", "content"],
                },
            },
            {
                "name": "inspect_runtime_status",
                "label": "算力与显存状态",
                "description": "查询当前 Qwen4-35B-A3B 运行时模式、显卡型号、显存/内存占用与量化档位。",
                "default_enabled": True,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "web_fetch_text",
                "label": "公开网页抓取",
                "description": "抓取指定公开 http/https 网页的纯文本正文（含 SSRF 内网防护）。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string", "description": "公开网页 URL"}},
                    "required": ["url"],
                },
            },
            {
                "name": "doc_list",
                "label": "已解析文档列表",
                "description": "列出当前已在 Colab/Drive 解析的 PDF、Word、Excel、PPT 等文档及其 ID、页数、工作表和扫描页。",
                "default_enabled": True,
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
            {
                "name": "doc_outline",
                "label": "文档目录与表结构",
                "description": "查看指定文档的目录、页码结构、Excel 工作表列头、总字数及扫描页清单。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {"doc_id": {"type": "string", "description": "文档 ID（如 doc_xxxx）"}},
                    "required": ["doc_id"],
                },
            },
            {
                "name": "doc_search",
                "label": "文档全文检索",
                "description": "使用 SQLite FTS5 在已解析的长文档中高速搜索关键词，返回命中页码与片段。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "文档 ID"},
                        "query": {"type": "string", "description": "搜索关键词或短语"},
                        "limit": {"type": "integer", "description": "返回命中条数（默认 6）"},
                    },
                    "required": ["doc_id", "query"],
                },
            },
            {
                "name": "doc_read",
                "label": "按页精读文档",
                "description": "按页码或片段序号精准读取文档正文（避免撑爆上下文）。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "文档 ID"},
                        "section_index": {"type": "integer", "description": "起始页码/片段号（从 1 开始）"},
                        "count": {"type": "integer", "description": "连续读取片段数（默认 2，最多 6）"},
                    },
                    "required": ["doc_id"],
                },
            },
            {
                "name": "doc_query_table",
                "label": "表格只读 SQL 统计",
                "description": "对已解析的 Excel/CSV 大表执行精确只读 SELECT SQL 查询（支持分组、求和、排名、筛选，避免心算误差）。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "表格文档 ID"},
                        "sql": {"type": "string", "description": "只读 SELECT 查询，如 SELECT region, SUM(sales) FROM sheet_1 GROUP BY region"},
                    },
                    "required": ["doc_id", "sql"],
                },
            },
            {
                "name": "doc_view_page",
                "label": "PDF 视觉看图读页",
                "description": "在 Colab 端将 PDF 扫描页或复杂图表页渲染成高清图片，交给多模态视觉直接查看。",
                "default_enabled": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "doc_id": {"type": "string", "description": "PDF 文档 ID"},
                        "page": {"type": "integer", "description": "1-based 页码"},
                    },
                    "required": ["doc_id", "page"],
                },
            },
        ]

    def _openai_tool_schemas(self, enabled_names: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
        allow = set(enabled_names) if enabled_names is not None else None
        out: List[Dict[str, Any]] = []
        for item in self.list_tools_catalog():
            if allow is not None and item["name"] not in allow:
                continue
            out.append({
                "type": "function",
                "function": {
                    "name": item["name"],
                    "description": item["description"],
                    "parameters": item["parameters"],
                },
            })
        return out

    def execute_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        *,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        if callable(cancel_check) and cancel_check():
            return {"ok": False, "error": "用户已取消 Agent 执行", "cancelled": True}
        args = arguments if isinstance(arguments, dict) else {}
        try:
            if name == "get_current_time":
                now = _dt.datetime.now()
                return {
                    "ok": True,
                    "result": {
                        "local_iso": now.isoformat(timespec="seconds"),
                        "weekday": now.strftime("%A"),
                        "utc_iso": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                    },
                }

            if name == "python_calculator":
                val = safe_eval_math(str(args.get("expression") or ""))
                formatted = str(int(round(val))) if abs(val - round(val)) < 1e-9 else f"{val:.6f}".rstrip("0").rstrip(".")
                return {"ok": True, "result": {"expression": str(args.get("expression") or ""), "value": val, "formatted": formatted}}

            if name == "workspace_list_files":
                files = []
                for fp in sorted(self.sandbox_dir.rglob("*")):
                    if fp.is_file():
                        rel = fp.relative_to(self.sandbox_dir).as_posix()
                        files.append({"path": rel, "size_bytes": fp.stat().st_size})
                return {"ok": True, "result": {"sandbox": str(self.sandbox_dir), "files": files[:100]}}

            if name == "workspace_read_file":
                target = safe_resolve_under(self.sandbox_dir, str(args.get("filename") or ""))
                if not target.is_file():
                    return {"ok": False, "error": f"沙箱中未找到文件: {args.get('filename')}"}
                text = target.read_text(encoding="utf-8-sig", errors="replace")
                return {
                    "ok": True,
                    "result": {
                        "path": target.relative_to(self.sandbox_dir).as_posix(),
                        "content": text[:12000],
                        "truncated": len(text) > 12000,
                    },
                }

            if name == "workspace_write_note":
                fname = str(args.get("filename") or "").strip()
                if not fname:
                    return {"ok": False, "error": "filename 不能为空"}
                target = safe_resolve_under(self.sandbox_dir, fname)
                content = str(args.get("content") or "")
                atomic_write_text(target, content)
                return {
                    "ok": True,
                    "result": {
                        "saved_path": target.relative_to(self.sandbox_dir).as_posix(),
                        "bytes": len(content.encode("utf-8")),
                    },
                }

            if name == "inspect_runtime_status":
                return {"ok": True, "result": self.runtime_mgr.get_public_status()}

            if name == "web_fetch_text":
                current_url = validate_public_http_url(str(args.get("url") or ""))
                kw: Dict[str, Any] = {"timeout": 15.0, "follow_redirects": False}
                if self.http_proxy:
                    kw["proxy"] = self.http_proxy
                max_hops = 5
                max_bytes = 256 * 1024
                status_code = 0
                raw_chunks: List[bytes] = []
                total_read = 0
                encoding = "utf-8"
                with create_safe_httpx_client(http_proxy=self.http_proxy, timeout=15.0, follow_redirects=False) as cli:
                    for hop in range(max_hops + 1):
                        if callable(cancel_check) and cancel_check():
                            return {"ok": False, "error": "用户已取消 Agent 执行", "cancelled": True}
                        with cli.stream("GET", current_url, headers={"User-Agent": "ColabQwen4Studio/1.0"}) as r:
                            status_code = r.status_code
                            if status_code in {301, 302, 303, 307, 308} and r.headers.get("location"):
                                if hop >= max_hops:
                                    raise ValueError("重定向次数过多，已安全中止")
                                next_url = urllib.parse.urljoin(current_url, r.headers["location"])
                                current_url = validate_public_http_url(next_url)
                                continue
                            r.raise_for_status()
                            encoding = r.encoding or "utf-8"
                            for chunk in r.iter_bytes(chunk_size=16384):
                                if callable(cancel_check) and cancel_check():
                                    return {"ok": False, "error": "用户已取消 Agent 执行", "cancelled": True}
                                if not chunk:
                                    continue
                                remain = max_bytes - total_read
                                if remain <= 0:
                                    break
                                raw_chunks.append(chunk[:remain])
                                total_read += min(len(chunk), remain)
                            break
                raw_html = b"".join(raw_chunks).decode(encoding, errors="replace")
                cleaned = _HTML_SCRIPT_RE.sub(" ", raw_html)
                cleaned = _HTML_TAG_RE.sub(" ", cleaned)
                cleaned = re.sub(r"\s+", " ", html.unescape(cleaned)).strip()
                return {"ok": True, "result": {"url": current_url, "status": status_code, "text": cleaned[:6000]}}

            if name == "doc_list":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                docs = self.doc_mgr.list_parsed_docs()
                brief = [
                    {
                        "doc_id": d.get("doc_id"),
                        "name": d.get("name"),
                        "kind": d.get("kind"),
                        "page_count": d.get("page_count"),
                        "scanned_pages": d.get("scanned_pages") or [],
                        "sheets": d.get("sheets") or [],
                        "total_chars": d.get("total_chars"),
                    }
                    for d in docs
                ]
                return {"ok": True, "result": {"docs": brief}}

            if name == "doc_outline":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                return {"ok": True, "result": self.doc_mgr.get_doc_outline(str(args.get("doc_id") or ""))}

            if name == "doc_search":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                return {
                    "ok": True,
                    "result": self.doc_mgr.search_doc(
                        str(args.get("doc_id") or ""),
                        str(args.get("query") or ""),
                        limit=int(args.get("limit") or 6),
                    ),
                }

            if name == "doc_read":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                return {
                    "ok": True,
                    "result": self.doc_mgr.read_doc_section(
                        str(args.get("doc_id") or ""),
                        section_index=int(args.get("section_index") or args.get("page") or 1),
                        count=int(args.get("count") or 2),
                    ),
                }

            if name == "doc_query_table":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                return {
                    "ok": True,
                    "result": self.doc_mgr.query_doc_table(
                        str(args.get("doc_id") or ""),
                        str(args.get("sql") or ""),
                    ),
                }

            if name == "doc_view_page":
                if self.doc_mgr is None:
                    return {"ok": False, "error": "文档引擎未初始化"}
                if not bool(self.runtime_mgr.get_public_status().get("enable_vision", False)):
                    return {
                        "ok": False,
                        "error": "当前运行时未启用多模态视觉投影（mmproj），无法看图读页；请在「算力与部署」页勾选视觉投影并重新部署后再试。",
                    }
                rendered = self.doc_mgr.render_doc_page(
                    str(args.get("doc_id") or ""),
                    page=int(args.get("page") or 1),
                )
                return {
                    "ok": True,
                    "result": {
                        "doc_id": rendered.get("doc_id"),
                        "page": rendered.get("page"),
                        "width": rendered.get("width"),
                        "height": rendered.get("height"),
                        "note": "该页图像已附加到后续视觉上下文中，请结合画面内容作答。",
                    },
                    "_vision_data_url": str(rendered.get("data_url") or ""),
                }

            return {"ok": False, "error": f"未知工具: {name}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _build_agent_system_prompt(self, tool_schemas: List[Dict[str, Any]], custom_system: str = "") -> str:
        tool_lines = []
        for t in tool_schemas:
            fn = t["function"]
            tool_lines.append(f"- {fn['name']}: {fn['description']} 参数: {json.dumps(fn['parameters'], ensure_ascii=False)}")
        base = custom_system.strip() or "你是 Qwen4-35B-A3B 智能体（Agent），擅长先规划再调用工具完成任务，最终给出准确、有依据的中文结论。"
        if not tool_lines:
            return base
        return (
            f"{base}\n\n"
            "你可以使用以下工具（优先使用标准 function/tool calling；若需以文本形式调用，可输出 "
            '<tool_call>{"name": "工具名", "arguments": {...}}</tool_call>）：\n'
            + "\n".join(tool_lines)
            + "\n当不需要调用工具或已拿到足够信息时，请直接给出最终回答。"
        )

    def run_stream(
        self,
        *,
        messages: List[Dict[str, Any]],
        enabled_tools: Optional[Sequence[str]] = None,
        max_steps: int = 6,
        temperature: float = 0.4,
        max_tokens: int = 1536,
        system_prompt: str = "",
        model: str = "qwen4-35b-a3b",
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Run a multi-step ReAct loop and yield structured step events."""
        max_steps = max(1, min(int(max_steps), 10))
        tool_schemas = self._openai_tool_schemas(enabled_tools)
        allowed_tool_names = {t["function"]["name"] for t in tool_schemas}

        working_msgs: List[Dict[str, Any]] = [
            {"role": "system", "content": self._build_agent_system_prompt(tool_schemas, system_prompt)}
        ]
        for m in messages:
            if isinstance(m, dict) and m.get("role") != "system":
                working_msgs.append(dict(m))

        yield {
            "type": "agent_start",
            "max_steps": max_steps,
            "tools": sorted(allowed_tool_names),
        }

        final_answer = ""
        for step in range(1, max_steps + 1):
            if callable(cancel_check) and cancel_check():
                yield {"type": "cancelled", "step": step, "message": "用户已取消 Agent 执行"}
                return
            req_payload: Dict[str, Any] = {
                "model": model,
                "messages": working_msgs,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "stream": False,
            }
            if tool_schemas:
                req_payload["tools"] = tool_schemas
                req_payload["tool_choice"] = "auto"

            resp = self.upstream.chat_completion(req_payload)
            if callable(cancel_check) and cancel_check():
                yield {"type": "cancelled", "step": step, "message": "用户已取消 Agent 执行"}
                return
            choice = (resp.get("choices") or [{}])[0]
            msg = choice.get("message") if isinstance(choice, dict) else {}
            content = str((msg or {}).get("content") or "")
            raw_tool_calls = (msg or {}).get("tool_calls") or []

            parsed_calls: List[Dict[str, Any]] = []
            for idx, tc in enumerate(raw_tool_calls, start=1):
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                fname = str(fn.get("name") or "").strip()
                if not fname:
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                parsed_calls.append({
                    "id": str(tc.get("id") or f"call_{step}_{idx}"),
                    "name": fname,
                    "arguments": parsed_args,
                })

            if not parsed_calls and content:
                parsed_calls = parse_xml_tool_calls(content)

            if not parsed_calls:
                final_answer = content
                yield {
                    "type": "final_answer",
                    "step": step,
                    "content": final_answer,
                    "usage": resp.get("usage"),
                    "timings": resp.get("timings"),
                }
                return

            thought_text = _TOOL_CALL_TAG_RE.sub("", content).strip()
            if thought_text:
                yield {"type": "thought", "step": step, "content": thought_text}

            assistant_record: Dict[str, Any] = {
                "role": "assistant",
                "content": thought_text or "",
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {
                            "name": c["name"],
                            "arguments": json.dumps(c["arguments"], ensure_ascii=False),
                        },
                    }
                    for c in parsed_calls
                ],
            }
            working_msgs.append(assistant_record)

            for call in parsed_calls:
                if callable(cancel_check) and cancel_check():
                    yield {"type": "cancelled", "step": step, "message": "用户已取消 Agent 执行"}
                    return
                cname = call["name"]
                cargs = call["arguments"]
                yield {"type": "tool_call", "step": step, "id": call["id"], "name": cname, "arguments": cargs}
                if callable(cancel_check) and cancel_check():
                    yield {"type": "cancelled", "step": step, "message": "用户已取消 Agent 执行"}
                    return
                if cname not in allowed_tool_names:
                    tool_out = {"ok": False, "error": f"工具 '{cname}' 未启用或不在白名单内"}
                else:
                    tool_out = self.execute_tool(cname, cargs, cancel_check=cancel_check)
                if callable(cancel_check) and cancel_check():
                    yield {"type": "cancelled", "step": step, "message": "用户已取消 Agent 执行"}
                    return
                vision_url = ""
                if isinstance(tool_out, dict) and tool_out.get("_vision_data_url"):
                    vision_url = str(tool_out.pop("_vision_data_url"))
                yield {"type": "tool_result", "step": step, "id": call["id"], "name": cname, "output": tool_out}
                working_msgs.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "name": cname,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                })
                if vision_url:
                    working_msgs.append({
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"这是工具 {cname} 渲染出的文档页面图像，请结合图像细节继续分析："},
                            {"type": "image_url", "image_url": {"url": vision_url}},
                        ],
                    })

        # Max steps reached -> ask model for final synthesis without tools
        if callable(cancel_check) and cancel_check():
            yield {"type": "cancelled", "step": max_steps, "message": "用户已取消 Agent 执行"}
            return
        working_msgs.append({
            "role": "user",
            "content": "已达到最大工具调用步数，请根据以上全部工具结果直接给出清晰完整的最终回答。",
        })
        resp = self.upstream.chat_completion({
            "model": model,
            "messages": working_msgs,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": False,
        })
        if callable(cancel_check) and cancel_check():
            yield {"type": "cancelled", "step": max_steps, "message": "用户已取消 Agent 执行"}
            return
        choice = (resp.get("choices") or [{}])[0]
        final_answer = str(((choice.get("message") if isinstance(choice, dict) else {}) or {}).get("content") or "")
        yield {
            "type": "final_answer",
            "step": max_steps,
            "content": final_answer,
            "usage": resp.get("usage"),
            "timings": resp.get("timings"),
            "max_steps_reached": True,
        }

    def run_sync(self, **kwargs: Any) -> Dict[str, Any]:
        steps: List[Dict[str, Any]] = []
        answer = ""
        usage = None
        timings = None
        for ev in self.run_stream(**kwargs):
            steps.append(ev)
            if ev.get("type") == "final_answer":
                answer = str(ev.get("content") or "")
                usage = ev.get("usage")
                timings = ev.get("timings")
        return {
            "answer": answer,
            "steps": steps,
            "usage": usage,
            "timings": timings,
            "completed_at": time.time(),
        }

"""Protocol adapters, tool-call repair, and anti-hijack helpers for coding agents.

Supports:
- OpenAI Responses API (/v1/responses) for Codex CLI / Desktop
- Anthropic Messages API (/v1/messages & /v1/messages/count_tokens) for Claude Code
- OpenAI Chat Completions (/v1/chat/completions) tool sanitization & <tool_call> repair for OpenCode / Cline / SDKs
"""

from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, Iterator, List, Optional, Tuple

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_TOOL_CALL_RE = re.compile(r"<tool_call>\s*([\s\S]+)$", re.IGNORECASE)
_QWEN4_FUNC_RE = re.compile(r"<function\s*=\s*([^>\s]+)\s*>(.*?)(?:</function>|$)", re.DOTALL | re.IGNORECASE)
_QWEN4_PARAM_RE = re.compile(r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)
_QWEN4_PARAM_LOOSE_RE = re.compile(
    r"<parameter\s*=\s*([^>\s]+)\s*>(.*?)(?:</parameter>|(?=<parameter\s*=)|(?=</function>)|(?=</tool_call>)|$)",
    re.DOTALL | re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_OPEN_TAG_LIT = "<tool_call"
_UNSUPPORTED_TOOL_TYPES = frozenset({
    "web_search",
    "web_search_preview",
    "web_search_preview_2025_03_11",
    "image_generation",
    "file_search",
    "code_interpreter",
    "computer_use",
    "computer_use_preview",
    "mcp",
})
_ANTHROPIC_SERVER_TOOL_PREFIXES = (
    "web_search",
    "computer_",
    "code_execution",
    "mcp",
)


def has_client_tools(payload: Dict[str, Any]) -> bool:
    """Return True if the external caller supplied its own tools/functions schema."""
    if not isinstance(payload, dict):
        return False
    tools = payload.get("tools")
    if isinstance(tools, list) and len(tools) > 0:
        return True
    funcs = payload.get("functions")
    if isinstance(funcs, list) and len(funcs) > 0:
        return True
    return False


def extract_custom_tool_names(raw_tools: Any) -> set[str]:
    """Return tool names declared with Responses API `type='custom'` (e.g. Codex `apply_patch`)."""
    names: set[str] = set()
    if not isinstance(raw_tools, list):
        return names
    for t in raw_tools:
        if isinstance(t, dict) and str(t.get("type") or "").strip().lower() == "custom":
            nm = str(t.get("name") or "").strip()
            if nm:
                names.add(nm)
    return names


def _normalize_single_tool(tool: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(tool, dict):
        return None
    ttype = str(tool.get("type") or "function").strip().lower()
    if ttype in _UNSUPPORTED_TOOL_TYPES or any(ttype.startswith(p) for p in _ANTHROPIC_SERVER_TOOL_PREFIXES):
        return None
    if ttype == "local_shell":
        return {
            "type": "function",
            "function": {
                "name": str(tool.get("name") or "local_shell").strip() or "local_shell",
                "description": str(tool.get("description") or "Execute a shell command in the local workspace."),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "array", "items": {"type": "string"}, "description": "Command argv array"},
                        "working_directory": {"type": "string", "description": "Optional working directory"},
                        "timeout_ms": {"type": "integer", "description": "Optional timeout in milliseconds"},
                    },
                    "required": ["command"],
                },
            },
        }
    if ttype == "custom":
        cname = str(tool.get("name") or "").strip()
        if not cname:
            return None
        params = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else (
            tool.get("input_schema") if isinstance(tool.get("input_schema"), dict) else {
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "Raw text or grammar-formatted payload for this custom tool."},
                },
                "required": ["input"],
            }
        )
        return {
            "type": "function",
            "function": {
                "name": cname,
                "description": str(tool.get("description") or f"Custom tool {cname}"),
                "parameters": params,
            },
        }
    if ttype != "function":
        # Some coding clients pass other custom tools with name + parameters/input_schema
        if tool.get("name") and (isinstance(tool.get("parameters"), dict) or isinstance(tool.get("input_schema"), dict)):
            return {
                "type": "function",
                "function": {
                    "name": str(tool["name"]).strip(),
                    "description": str(tool.get("description") or ""),
                    "parameters": tool.get("parameters") or tool.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        return None

    fn = tool.get("function")
    if isinstance(fn, dict) and str(fn.get("name") or "").strip():
        out_fn: Dict[str, Any] = {"name": str(fn["name"]).strip()}
        if fn.get("description") is not None:
            out_fn["description"] = str(fn["description"])
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}}
        out_fn["parameters"] = params
        if "strict" in fn and isinstance(fn["strict"], bool):
            out_fn["strict"] = fn["strict"]
        return {"type": "function", "function": out_fn}

    # Codex Responses API flat function tool: {"type": "function", "name": "...", "parameters": {...}}
    flat_name = str(tool.get("name") or "").strip()
    if flat_name:
        out_fn = {
            "name": flat_name,
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("parameters") if isinstance(tool.get("parameters"), dict) else {"type": "object", "properties": {}},
        }
        if isinstance(tool.get("strict"), bool):
            out_fn["strict"] = tool["strict"]
        return {"type": "function", "function": out_fn}
    return None


def sanitize_openai_tools_and_payload(
    payload: Dict[str, Any],
    *,
    strip_history_thinking: bool = False,
) -> Dict[str, Any]:
    """Normalize tool schemas, drop non-function tools that make llama-server 400, and keep prefix hygiene."""
    cleaned = dict(payload)

    raw_tools = cleaned.get("tools")
    if isinstance(raw_tools, list):
        norm_tools: List[Dict[str, Any]] = []
        for t in raw_tools:
            nt = _normalize_single_tool(t)
            if nt is not None:
                norm_tools.append(nt)
        if norm_tools:
            cleaned["tools"] = norm_tools
        else:
            cleaned.pop("tools", None)
            cleaned.pop("tool_choice", None)

    if strip_history_thinking and isinstance(cleaned.get("messages"), list):
        new_msgs: List[Dict[str, Any]] = []
        for m in cleaned["messages"]:
            if not isinstance(m, dict):
                continue
            mc = dict(m)
            if mc.get("role") == "assistant" and isinstance(mc.get("content"), str) and "<think>" in mc["content"]:
                mc["content"] = _THINK_BLOCK_RE.sub("", mc["content"]).strip()
            new_msgs.append(mc)
        cleaned["messages"] = new_msgs

    return cleaned


_DEEP_CODE_MATH_RE = re.compile(
    r"(```|`[^`]+`|\b(?:def|class|function|import|return|SELECT|async|await|const|let|var|struct|impl|fn|public|private|traceback|error|exception|bug|debug|refactor|regex|sql|api|solve|prove|proof|integral|derivative|matrix|theorem|equation|probability|algorithm|complexity)\b"
    r"|=>|::|->|!=|==|\{\}|\[\]|\(\);"
    r"|[=^∑∫√≤≥≠πθλ]|\\(?:frac|sum|int|sqrt|lim|alpha|beta|theta|mathbf)"
    r"|代码|函数|报错|异常|调试|重构|脚本|算法|复杂度|优化|架构|实现|编写|修复"
    r"|方程|微积分|积分|导数|求导|矩阵|概率|证明|求解|不等式|极限|数列|几何|三角|向量|数学|推导|逻辑|计算)",
    re.IGNORECASE,
)


def resolve_thinking_params(
    mode: str = "auto",
    text: str = "",
    *,
    has_attachments: bool = False,
    model_name: str = "",
) -> Dict[str, Any]:
    """Resolve per-request llama-server thinking controls without ever degrading coding/math quality.

    Passes both `enable_thinking` (Gemma 4 / Qwen3.5) and `reasoning_effort` (Qwen4) so every model
    family honors per-request fast/deep thinking toggles reliably.
    """
    m = str(mode or "auto").strip().lower()
    mlow = str(model_name or "").strip().lower()
    is_inkling = "inkling" in mlow
    is_lfm2 = ("lfm2" in mlow) or ("lfm-2" in mlow) or ("lfm_2" in mlow)

    if m in {"deep", "high", "on", "thinking"}:
        want_deep = True
    elif m in {"fast", "off", "none", "direct"}:
        want_deep = False
    else:
        # Auto mode: strictly bias toward FULL unlimited thinking for coding, math, attachments, multi-line, or substantive queries
        cleaned = str(text or "").strip()
        want_deep = bool(
            has_attachments
            or len(cleaned) >= 48
            or "\n" in cleaned
            or bool(_DEEP_CODE_MATH_RE.search(cleaned))
        )

    if is_inkling:
        return {
            "chat_template_kwargs": {"reasoning_effort": "high" if want_deep else "none"},
            "reasoning_budget_tokens": -1 if want_deep else 0,
        }
    if is_lfm2:
        return {
            "chat_template_kwargs": {},
            "reasoning_budget_tokens": -1 if want_deep else 0,
        }
    if want_deep:
        return {
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            "reasoning_budget_tokens": -1,
        }
    return {
        "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
        "reasoning_budget_tokens": 0,
    }


def map_reasoning_effort_to_llama(
    effort: str,
    *,
    ctx_size: Optional[int] = None,
    model_name: str = "",
) -> Dict[str, Any]:
    """Map OpenAI/Codex reasoning.effort levels to llama-server per-request thinking & budget."""
    e = str(effort or "").strip().lower()
    eff_ctx = int(ctx_size) if ctx_size is not None and int(ctx_size) > 0 else 0
    mlow = str(model_name or "").strip().lower()
    is_gpt_oss = ("gpt-oss" in mlow) or ("gpt_oss" in mlow)
    is_inkling = "inkling" in mlow
    is_lfm2 = ("lfm2" in mlow) or ("lfm-2" in mlow) or ("lfm_2" in mlow)

    if is_inkling:
        if e in {"none", "off", "disabled", "fast"}:
            return {
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "reasoning_budget_tokens": 0,
            }
        if e in {"minimal", "low"}:
            return {
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "reasoning_budget_tokens": 512,
            }
        if e == "medium":
            budget = 1536 if (eff_ctx and eff_ctx <= 20480) else 2048
            return {
                "chat_template_kwargs": {"reasoning_effort": "medium"},
                "reasoning_budget_tokens": budget,
            }
        if e in {"high", "xhigh", "max"}:
            budget = 2560 if (eff_ctx and eff_ctx <= 20480) else (4096 if (eff_ctx and eff_ctx < 49152) else -1)
            return {
                "chat_template_kwargs": {"reasoning_effort": "high"},
                "reasoning_budget_tokens": budget,
            }
        return {}

    if is_lfm2:
        if e in {"none", "off", "disabled", "fast"}:
            return {"reasoning_budget_tokens": 0}
        if e in {"minimal", "low"}:
            return {"reasoning_budget_tokens": 512}
        if e == "medium":
            budget = 1536 if (eff_ctx and eff_ctx <= 20480) else 2048
            return {"reasoning_budget_tokens": budget}
        if e in {"high", "xhigh", "max"}:
            budget = 2560 if (eff_ctx and eff_ctx <= 20480) else (4096 if (eff_ctx and eff_ctx < 49152) else -1)
            return {"reasoning_budget_tokens": budget}
        return {}

    if is_gpt_oss:
        # GPT-OSS Harmony template only supports low / medium / high (cannot disable thinking via "off")
        if e in {"none", "off", "disabled", "minimal", "low"}:
            return {
                "chat_template_kwargs": {"reasoning_effort": "low"},
                "reasoning_budget_tokens": 512,
            }
        if e == "medium":
            budget = 1536 if (eff_ctx and eff_ctx <= 20480) else 2048
            return {
                "chat_template_kwargs": {"reasoning_effort": "medium"},
                "reasoning_budget_tokens": budget,
            }
        if e in {"high", "xhigh", "max"}:
            budget = 2560 if (eff_ctx and eff_ctx <= 20480) else (4096 if (eff_ctx and eff_ctx < 49152) else -1)
            return {
                "chat_template_kwargs": {"reasoning_effort": "high"},
                "reasoning_budget_tokens": budget,
            }
        return {}

    if e in {"none", "off", "disabled"}:
        return {
            "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"},
            "reasoning_budget_tokens": 0,
        }
    if e in {"minimal", "low"}:
        return {
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "reasoning_budget_tokens": 512,
        }
    if e == "medium":
        budget = 1536 if (eff_ctx and eff_ctx <= 20480) else 2048
        return {
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
            "reasoning_budget_tokens": budget,
        }
    if e in {"high", "xhigh", "max"}:
        if eff_ctx and eff_ctx <= 20480:
            budget = 2560
        elif eff_ctx and eff_ctx < 49152:
            budget = 4096
        else:
            budget = -1
        return {
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "high"},
            "reasoning_budget_tokens": budget,
        }
    return {}


def compact_old_tool_outputs(
    messages: List[Dict[str, Any]],
    *,
    keep_recent: int = 2,
    max_chars: int = 4800,
    head_chars: int = 2000,
    tail_chars: int = 1200,
    min_total_chars: int = 0,
) -> List[Dict[str, Any]]:
    """Deterministically fold oversized historical tool outputs while keeping recent N intact (KV-prefix friendly)."""
    if not isinstance(messages, list) or not messages:
        return messages
    if min_total_chars > 0:
        total_chars = 0
        for m in messages:
            if not isinstance(m, dict):
                continue
            c = m.get("content")
            if isinstance(c, str):
                total_chars += len(c)
            elif c is not None:
                total_chars += len(json.dumps(c, ensure_ascii=False))
        if total_chars < min_total_chars:
            return messages
    tool_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "tool"]
    if len(tool_indices) <= keep_recent:
        return messages
    protected = set(tool_indices[-keep_recent:]) if keep_recent > 0 else set()
    changed = False
    out: List[Dict[str, Any]] = []
    for i, m in enumerate(messages):
        if i in protected or not isinstance(m, dict) or m.get("role") != "tool":
            out.append(m)
            continue
        content = m.get("content")
        if isinstance(content, str) and len(content) > max_chars and "已折叠" not in content:
            omitted = len(content) - head_chars - tail_chars
            if omitted > 200:
                mc = dict(m)
                mc["content"] = (
                    content[:head_chars]
                    + f"\n\n...[已折叠历史工具输出中间 {omitted} 字符以节省上下文]...\n\n"
                    + content[-tail_chars:]
                )
                out.append(mc)
                changed = True
                continue
        out.append(m)
    return out if changed else messages


def _tool_call_signature(tc: Dict[str, Any]) -> str:
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or tc.get("name") or "").strip().lower()
    raw_args = str(fn.get("arguments") or tc.get("arguments") or "")
    norm_args = re.sub(r"\s+", " ", raw_args).strip()[:120]
    return f"{name}:{norm_args}"


def inject_tool_loop_guard(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Detect repeated (A,A,A) or alternating (A,B,A,B) tool-call loops and append a tail-only hint."""
    if not isinstance(messages, list) or len(messages) < 4:
        return messages
    last_msg = messages[-1]
    if not isinstance(last_msg, dict) or last_msg.get("role") != "tool":
        return messages
    last_content = last_msg.get("content")
    if isinstance(last_content, str) and "[Agent Loop Guard]" in last_content:
        return messages

    sigs: List[str] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls")
        if isinstance(tcs, list) and tcs:
            sig = "|".join(_tool_call_signature(tc) for tc in tcs if isinstance(tc, dict))
            if sig:
                sigs.append(sig)

    loop_detected = False
    if len(sigs) >= 3 and sigs[-1] == sigs[-2] == sigs[-3]:
        loop_detected = True
    elif len(sigs) >= 4 and sigs[-1] == sigs[-3] and sigs[-2] == sigs[-4] and sigs[-1] != sigs[-2]:
        loop_detected = True

    if not loop_detected:
        return messages

    guard_note = (
        "\n\n[Agent Loop Guard] 检测到最近连续重复同类工具调用且状态未变化。"
        "请勿再次执行相同检查，立即切换新的排查思路或基于已有证据直接给出最终结论。"
    )
    out = list(messages)
    tail = dict(last_msg)
    if isinstance(last_content, str):
        tail["content"] = last_content + guard_note
    else:
        tail["content"] = json.dumps(last_content, ensure_ascii=False) + guard_note
    out[-1] = tail
    return out


def apply_agent_coding_defaults(
    chat_req: Dict[str, Any],
    *,
    ctx_size: int = 16384,
    allow_llama_extras: bool = True,
) -> Dict[str, Any]:
    """Apply shared terminal-agent optimizations (Codex /v1/responses + OpenCode /v1/chat/completions)."""
    if not isinstance(chat_req, dict) or not has_client_tools(chat_req):
        return chat_req
    out = dict(chat_req)
    eff_ctx = int(ctx_size or 16384)

    # 1. Batch-fold oversized historical tool outputs only under context pressure (keeps KV prefix intact) & inject tail-only loop guard
    if isinstance(out.get("messages"), list):
        msgs = compact_old_tool_outputs(
            out["messages"],
            keep_recent=2,
            max_chars=4800,
            min_total_chars=int(eff_ctx * 2.2),
        )
        msgs = inject_tool_loop_guard(msgs)
        out["messages"] = msgs

    # 2. Support OpenCode / OpenAI Chat reasoning_effort or reasoning.effort passthrough (llama-server only; preserve standard fields for external APIs)
    if allow_llama_extras:
        reasoning_obj = out.pop("reasoning", None)
        effort_raw = out.pop("reasoning_effort", None)
        if not effort_raw and isinstance(reasoning_obj, dict):
            effort_raw = reasoning_obj.get("effort")
        if effort_raw:
            mapped = map_reasoning_effort_to_llama(
                str(effort_raw),
                ctx_size=eff_ctx,
                model_name=str(out.get("model") or ""),
            )
            if mapped:
                ctk = dict(out.get("chat_template_kwargs") or {}) if isinstance(out.get("chat_template_kwargs"), dict) else {}
                ctk.update(mapped.get("chat_template_kwargs") or {})
                if ctk:
                    out["chat_template_kwargs"] = ctk
                if "reasoning_budget_tokens" in mapped:
                    out["reasoning_budget_tokens"] = mapped["reasoning_budget_tokens"]

    # 3. Coding-agent sampling defaults (never override caller-specified temperature/top_p/repeat_penalty)
    if out.get("temperature") is None:
        out["temperature"] = 0.3
    if out.get("top_p") is None:
        out["top_p"] = 0.9
    if allow_llama_extras:
        if out.get("cache_prompt") is None:
            out["cache_prompt"] = True
        if out.get("repeat_penalty") is None:
            out["repeat_penalty"] = 1.05
    return out


# ========================= Quantized Tool-Call JSON Repair =========================

def repair_json_args(raw: Any) -> Tuple[Any, str]:
    """Parse and lightly repair tool argument JSON (trailing commas, fenced code, missing closing brace)."""
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False)
    s = str(raw or "").strip()
    if not s:
        return {}, "{}"
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s).strip()

    candidates = [s]
    no_trailing = _TRAILING_COMMA_RE.sub(r"\1", s)
    if no_trailing != s:
        candidates.append(no_trailing)
    if no_trailing.count("{") > no_trailing.count("}"):
        candidates.append(no_trailing + "}" * (no_trailing.count("{") - no_trailing.count("}")))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj, json.dumps(obj, ensure_ascii=False)
            if isinstance(obj, list):
                return {"items": obj}, json.dumps({"items": obj}, ensure_ascii=False)
        except json.JSONDecodeError:
            continue
    return {"raw": s}, json.dumps({"raw": s}, ensure_ascii=False)


def _coerce_qwen4_param_value(raw_val: str) -> Any:
    """Coerce Qwen4 XML parameter body into JSON primitive/container if valid, else preserve text."""
    val = raw_val.strip("\r\n")
    s = val.strip()
    if not s:
        return ""
    if (
        s in {"true", "false", "null"}
        or (s.startswith("{") and s.endswith("}"))
        or (s.startswith("[") and s.endswith("]"))
        or re.fullmatch(r"-?(?:0|[1-9]\d*)(?:\.\d+)?", s)
    ):
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            pass
    return val


def _sanitize_tool_call_args(name: str, parsed: Any, args_json: str) -> Tuple[Any, str]:
    """Fix recurring open-weight tool argument hallucinations (e.g., Codex exec_command justification / bool shell)."""
    if str(name or "").strip() == "exec_command" and isinstance(parsed, dict):
        drop_keys = set()
        if "justification" in parsed and str(parsed.get("sandbox_permissions") or "").strip() != "require_escalated":
            drop_keys.add("justification")
        if "shell" in parsed and not isinstance(parsed.get("shell"), str):
            drop_keys.add("shell")
        if drop_keys:
            cleaned = {k: v for k, v in parsed.items() if k not in drop_keys}
            return cleaned, json.dumps(cleaned, ensure_ascii=False)
    return parsed, args_json


def _parse_qwen4_xml_inner(inner: str, *, allow_unclosed: bool = False) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Parse Qwen4 official Jinja XML format: `<function=name><parameter=k>v</parameter></function>`."""
    m = _QWEN4_FUNC_RE.search(inner or "")
    if not m:
        return None
    fname = (m.group(1) or "").strip()
    if not fname:
        return None
    body = m.group(2) or ""
    args: Dict[str, Any] = {}
    param_re = _QWEN4_PARAM_LOOSE_RE if allow_unclosed else _QWEN4_PARAM_RE
    for pm in param_re.finditer(body):
        pname = (pm.group(1) or "").strip()
        if pname:
            args[pname] = _coerce_qwen4_param_value(pm.group(2) or "")
    return fname, args


def extract_fallback_tool_calls(
    text: str,
    *,
    allow_unclosed: bool = False,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Extract leaked `<tool_call>` blocks (both Qwen4 native XML `<function=...>` and JSON) into OpenAI `tool_calls`."""
    if not text or "<tool_call>" not in text.lower():
        return text, []

    extracted: List[Dict[str, Any]] = []

    def _extract_inner(inner: str, *, loose: bool) -> bool:
        inner_s = (inner or "").strip()
        if not inner_s:
            return False

        # 1. Try Qwen4 official XML format first: <function=name><parameter=k>v</parameter></function>
        qwen_xml = _parse_qwen4_xml_inner(inner_s, allow_unclosed=loose)
        if qwen_xml is not None:
            q_name, q_args = qwen_xml
            _, q_args_json = _sanitize_tool_call_args(q_name, q_args, json.dumps(q_args, ensure_ascii=False))
            extracted.append({
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": q_name, "arguments": q_args_json},
            })
            return True

        # 2. Fall back to JSON format: {"name": "...", "arguments": {...}}
        parsed, _ = repair_json_args(inner_s)
        if not isinstance(parsed, dict):
            return False
        name = str(parsed.get("name") or (parsed.get("function") or {}).get("name") or "").strip()
        if not name:
            return False
        raw_args = parsed.get("arguments")
        if raw_args is None and isinstance(parsed.get("function"), dict):
            raw_args = parsed["function"].get("arguments")
        if raw_args is None:
            raw_args = parsed.get("input") or {}
        p_args, args_json = repair_json_args(raw_args)
        _, args_json = _sanitize_tool_call_args(name, p_args, args_json)
        extracted.append({
            "id": f"call_{uuid.uuid4().hex[:12]}",
            "type": "function",
            "function": {"name": name, "arguments": args_json},
        })
        return True

    def _collect(match: re.Match[str]) -> str:
        if _extract_inner(match.group(1) or "", loose=False):
            return ""
        return match.group(0)

    remaining = _TOOL_CALL_TAG_RE.sub(_collect, text)
    if allow_unclosed and "<tool_call>" in remaining.lower():
        def _collect_unclosed(match: re.Match[str]) -> str:
            if _extract_inner(match.group(1) or "", loose=True):
                return ""
            return match.group(0)

        remaining = _UNCLOSED_TOOL_CALL_RE.sub(_collect_unclosed, remaining)
    return remaining.strip(), extracted


def patch_openai_chat_response(resp: Dict[str, Any], *, had_tools: bool) -> Dict[str, Any]:
    """Normalize/repair tool_calls in a non-streaming OpenAI chat completion response."""
    if not had_tools or not isinstance(resp, dict):
        return resp
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return resp
    first = choices[0]
    if not isinstance(first, dict):
        return resp
    msg = first.get("message")
    if not isinstance(msg, dict):
        return resp

    existing = msg.get("tool_calls")
    if isinstance(existing, list) and existing:
        repaired_list: List[Dict[str, Any]] = []
        for idx, tc in enumerate(existing):
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
            name = str(fn.get("name") or "").strip()
            if not name:
                continue
            p_args, args_json = repair_json_args(fn.get("arguments"))
            _, args_json = _sanitize_tool_call_args(name, p_args, args_json)
            repaired_list.append({
                "id": str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:8]}"),
                "type": "function",
                "function": {"name": name, "arguments": args_json},
            })
        if repaired_list:
            msg["tool_calls"] = repaired_list
        return resp

    content = msg.get("content")
    if isinstance(content, str) and "<tool_call>" in content.lower():
        clean_txt, extracted = extract_fallback_tool_calls(content, allow_unclosed=True)
        if extracted:
            msg["content"] = clean_txt or None
            msg["tool_calls"] = extracted
            first["finish_reason"] = "tool_calls"
    return resp


def _partial_open_tag_suffix_len(text: str) -> int:
    """Return length of longest suffix of `text` that is a prefix of `<tool_call` (case-insensitive)."""
    low = text.lower()
    max_k = min(len(low), len(_OPEN_TAG_LIT) - 1)
    for k in range(max_k, 0, -1):
        if low.endswith(_OPEN_TAG_LIT[:k]):
            return k
    return 0


def wrap_openai_stream_with_tool_repair(
    chunks: Iterator[Dict[str, Any]],
    *,
    had_tools: bool,
) -> Iterator[Dict[str, Any]]:
    """Zero-latency pass-through for normal tokens; BPE-split-safe buffering if `<tool_call>` appears."""
    if not had_tools:
        yield from chunks
        return

    pending_open = ""
    tag_buf = ""
    in_tag = False
    saw_native_tool = False
    next_tc_idx = 0
    pre_emitted: Optional[Tuple[int, str, str]] = None
    _early_name_rx = re.compile(r'(?:<function=([a-zA-Z_][a-zA-Z0-9_.-]{0,63})>|"name"\s*:\s*"([a-zA-Z_][a-zA-Z0-9_.-]{0,63})")')
    meta_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    meta_created = int(time.time())
    meta_model = "qwen4-35b-a3b"

    def _text_chunk(txt: str) -> Dict[str, Any]:
        return {
            "id": meta_id,
            "object": "chat.completion.chunk",
            "created": meta_created,
            "model": meta_model,
            "choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": None}],
        }

    def _maybe_pre_emit_tool_name() -> Optional[Dict[str, Any]]:
        nonlocal next_tc_idx, pre_emitted
        if pre_emitted is not None or not tag_buf:
            return None
        m = _early_name_rx.search(tag_buf)
        if not m:
            return None
        nm = str(m.group(1) or m.group(2) or "").strip()
        if not nm:
            return None
        pre_idx = next_tc_idx
        next_tc_idx += 1
        pre_id = f"call_{uuid.uuid4().hex[:12]}"
        pre_emitted = (pre_idx, pre_id, nm)
        return {
            "id": meta_id,
            "object": "chat.completion.chunk",
            "created": meta_created,
            "model": meta_model,
            "choices": [{
                "index": 0,
                "delta": {
                    "tool_calls": [{
                        "index": pre_idx,
                        "id": pre_id,
                        "type": "function",
                        "function": {"name": nm, "arguments": ""},
                    }]
                },
                "finish_reason": None,
            }],
        }

    def _tool_chunk(extracted: List[Dict[str, Any]]) -> Dict[str, Any]:
        nonlocal next_tc_idx, pre_emitted
        indexed: List[Dict[str, Any]] = []
        start_i = 0
        if pre_emitted is not None and extracted:
            pre_idx, pre_id, pre_name = pre_emitted
            first_fn = extracted[0].get("function") if isinstance(extracted[0].get("function"), dict) else {}
            if str(first_fn.get("name") or "").strip() == pre_name:
                indexed.append({
                    "index": pre_idx,
                    "id": pre_id,
                    "type": "function",
                    "function": {"arguments": str(first_fn.get("arguments") or "{}")},
                })
                start_i = 1
        pre_emitted = None
        for tc in extracted[start_i:]:
            indexed.append({"index": next_tc_idx, **tc})
            next_tc_idx += 1
        return {
            "id": meta_id,
            "object": "chat.completion.chunk",
            "created": meta_created,
            "model": meta_model,
            "choices": [{"index": 0, "delta": {"tool_calls": indexed}, "finish_reason": None}],
        }

    def _flush_tag_buffer() -> Iterator[Dict[str, Any]]:
        nonlocal tag_buf, in_tag, pending_open, pre_emitted
        if pending_open:
            txt = pending_open
            pending_open = ""
            yield _text_chunk(txt)
        if tag_buf:
            early_chunk = _maybe_pre_emit_tool_name()
            if early_chunk is not None:
                yield early_chunk
            clean_txt, extracted = extract_fallback_tool_calls(tag_buf, allow_unclosed=True)
            tag_buf = ""
            in_tag = False
            if clean_txt:
                yield _text_chunk(clean_txt)
            if extracted:
                yield _tool_chunk(extracted)
            elif pre_emitted is not None:
                pre_idx, pre_id, _ = pre_emitted
                pre_emitted = None
                yield {
                    "id": meta_id,
                    "object": "chat.completion.chunk",
                    "created": meta_created,
                    "model": meta_model,
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": pre_idx,
                                "id": pre_id,
                                "type": "function",
                                "function": {"arguments": "{}"},
                            }]
                        },
                        "finish_reason": None,
                    }],
                }

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        meta_id = str(chunk.get("id") or meta_id)
        meta_created = int(chunk.get("created") or meta_created)
        meta_model = str(chunk.get("model") or meta_model)
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            yield chunk
            continue
        c0 = choices[0]
        delta = c0.get("delta") if isinstance(c0, dict) and isinstance(c0.get("delta"), dict) else {}
        finish = c0.get("finish_reason") if isinstance(c0, dict) else None

        if delta.get("tool_calls"):
            if pending_open:
                yield _text_chunk(pending_open)
                pending_open = ""
            pre_emitted = None
            saw_native_tool = True
            yield chunk
            continue

        piece = delta.get("content")
        handled_piece = False
        if isinstance(piece, str) and piece and not saw_native_tool:
            handled_piece = True
            # Preserve any non-content delta fields (role / reasoning_content) on the same chunk
            other_delta = {k: v for k, v in delta.items() if k != "content" and v is not None}
            if other_delta:
                extra_chunk = dict(chunk)
                extra_c0 = dict(c0)
                extra_c0["delta"] = other_delta
                extra_c0["finish_reason"] = None
                extra_chunk["choices"] = [extra_c0]
                yield extra_chunk

            work = pending_open + piece
            pending_open = ""
            while work or (in_tag and "</tool_call>" in tag_buf.lower()):
                if in_tag:
                    if work:
                        tag_buf += work
                        work = ""
                    low_buf = tag_buf.lower()
                    close_pos = low_buf.find("</tool_call>")
                    if close_pos != -1:
                        end_idx = close_pos + len("</tool_call>")
                        block = tag_buf[:end_idx]
                        rest = tag_buf[end_idx:]
                        tag_buf = ""
                        in_tag = False
                        clean_txt, extracted = extract_fallback_tool_calls(block)
                        if clean_txt:
                            yield _text_chunk(clean_txt)
                        if extracted:
                            yield _tool_chunk(extracted)
                        else:
                            pre_emitted = None
                        work = rest
                        continue
                    early_chunk = _maybe_pre_emit_tool_name()
                    if early_chunk is not None:
                        yield early_chunk
                    break

                low_work = work.lower()
                open_pos = low_work.find(_OPEN_TAG_LIT)
                if open_pos != -1:
                    prefix = work[:open_pos]
                    if prefix:
                        yield _text_chunk(prefix)
                    in_tag = True
                    tag_buf = work[open_pos:]
                    work = ""
                    continue

                hold = _partial_open_tag_suffix_len(work)
                safe = work[:-hold] if hold else work
                pending_open = work[-hold:] if hold else ""
                work = ""
                if safe:
                    yield _text_chunk(safe)

        if finish is not None:
            yield from _flush_tag_buffer()
            out_chunk = dict(chunk)
            out_c0 = dict(c0)
            if handled_piece:
                out_c0["delta"] = {}
            if next_tc_idx > 0 and finish == "stop":
                out_c0["finish_reason"] = "tool_calls"
            out_chunk["choices"] = [out_c0]
            yield out_chunk
            continue

        if not handled_piece:
            yield chunk

    # EOF flush (handles streams that end without an explicit finish_reason chunk)
    yield from _flush_tag_buffer()


# ========================= OpenAI Responses API (/v1/responses) =========================

def _convert_responses_content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    parts: List[Dict[str, Any]] = []
    text_only = True
    for item in content:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        itype = str(item.get("type") or "").strip()
        if itype in {"input_text", "output_text", "text"}:
            parts.append({"type": "text", "text": str(item.get("text") or "")})
        elif itype == "input_image":
            img_url = str(item.get("image_url") or "")
            if isinstance(item.get("image_url"), dict):
                img_url = str(item["image_url"].get("url") or "")
            if img_url:
                text_only = False
                parts.append({"type": "image_url", "image_url": {"url": img_url}})
        elif itype == "image_url":
            text_only = False
            parts.append(item)
    if text_only:
        return "\n".join(p["text"] for p in parts if p.get("text"))
    return parts


def responses_req_to_chat_req(
    payload: Dict[str, Any],
    *,
    ctx_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Translate OpenAI Responses API request (Codex CLI/Desktop) to OpenAI Chat Completions request."""
    leading_sys_parts: List[str] = []
    instructions = str(payload.get("instructions") or "").strip()
    if instructions:
        leading_sys_parts.append(instructions)

    messages: List[Dict[str, Any]] = []
    raw_input = payload.get("input")
    if isinstance(raw_input, str):
        messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        pending_tool_calls: List[Dict[str, Any]] = []

        def _flush_pending_calls() -> None:
            if not pending_tool_calls:
                return
            # Merge into immediately preceding assistant text turn to keep strict role alternation
            if messages and messages[-1].get("role") == "assistant" and not messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"] = list(pending_tool_calls)
            else:
                messages.append({"role": "assistant", "content": None, "tool_calls": list(pending_tool_calls)})
            pending_tool_calls.clear()

        for item in raw_input:
            if isinstance(item, str):
                _flush_pending_calls()
                messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, dict):
                continue
            itype = str(item.get("type") or "").strip()
            if itype == "function_call":
                cid = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
                name = str(item.get("name") or "").strip()
                args = item.get("arguments")
                args_str = args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)
                if name:
                    pending_tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })
                continue
            if itype == "custom_tool_call":
                cid = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
                name = str(item.get("name") or "").strip()
                raw_inp = item.get("input")
                args_str = json.dumps({"input": raw_inp if isinstance(raw_inp, str) else json.dumps(raw_inp or "", ensure_ascii=False)}, ensure_ascii=False)
                if name:
                    pending_tool_calls.append({
                        "id": cid,
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })
                continue
            if itype == "local_shell_call":
                cid = str(item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:10]}")
                action = item.get("action") if isinstance(item.get("action"), dict) else {}
                pending_tool_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {"name": "local_shell", "arguments": json.dumps(action, ensure_ascii=False)},
                })
                continue
            if itype in {"function_call_output", "custom_tool_call_output", "local_shell_call_output"}:
                _flush_pending_calls()
                cid = str(item.get("call_id") or "")
                out_val = item.get("output")
                out_str = out_val if isinstance(out_val, str) else json.dumps(out_val, ensure_ascii=False)
                messages.append({"role": "tool", "tool_call_id": cid, "content": out_str})
                continue
            if itype == "reasoning":
                continue

            # Standard message item (type="message" or role-only dict)
            _flush_pending_calls()
            role = str(item.get("role") or "user").strip().lower()
            content = _convert_responses_content(item.get("content"))
            if role in {"system", "developer"}:
                txt = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                if not messages:
                    if txt.strip():
                        leading_sys_parts.append(txt.strip())
                else:
                    # Mid-conversation developer/system context becomes a tagged user turn (Jinja templates forbid mid-stream system!)
                    messages.append({"role": "user", "content": f"[Developer Context]\n{txt}"})
                continue
            if role not in {"user", "assistant", "tool"}:
                role = "user"
            if (
                role == "assistant"
                and messages
                and messages[-1].get("role") == "assistant"
                and not messages[-1].get("tool_calls")
                and isinstance(messages[-1].get("content"), str)
                and isinstance(content, str)
            ):
                messages[-1]["content"] = (messages[-1]["content"] + "\n" + content).strip()
            else:
                messages.append({"role": role, "content": content})

        _flush_pending_calls()

    final_messages: List[Dict[str, Any]] = []
    if leading_sys_parts:
        final_messages.append({"role": "system", "content": "\n\n".join(leading_sys_parts)})
    final_messages.extend(messages)
    if not final_messages:
        final_messages.append({"role": "user", "content": ""})

    is_stream = bool(payload.get("stream", False))
    chat_req: Dict[str, Any] = {
        "model": str(payload.get("model") or "qwen4-35b-a3b"),
        "messages": final_messages,
        "stream": is_stream,
    }
    if is_stream:
        chat_req["stream_options"] = {"include_usage": True}
    if payload.get("temperature") is not None:
        chat_req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        chat_req["top_p"] = payload["top_p"]
    max_out = payload.get("max_output_tokens") or payload.get("max_tokens")
    if max_out is not None and str(max_out).strip():
        try:
            mv = int(max_out)
            if mv > 0:
                chat_req["max_tokens"] = max(1, min(mv, 65536))
        except (TypeError, ValueError):
            pass
    if payload.get("tools") is not None:
        chat_req["tools"] = payload["tools"]
    if payload.get("tool_choice") is not None:
        tc = payload["tool_choice"]
        if isinstance(tc, dict) and tc.get("type") in {"function", "custom"} and tc.get("name") and "function" not in tc:
            chat_req["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        else:
            chat_req["tool_choice"] = tc
    if payload.get("parallel_tool_calls") is not None:
        chat_req["parallel_tool_calls"] = bool(payload["parallel_tool_calls"])

    reasoning_obj = payload.get("reasoning") if isinstance(payload.get("reasoning"), dict) else {}
    effort = str(reasoning_obj.get("effort") or payload.get("reasoning_effort") or "").strip()
    if effort:
        mapped = map_reasoning_effort_to_llama(
            effort,
            ctx_size=ctx_size,
            model_name=str(chat_req.get("model") or ""),
        )
        if mapped:
            ctk = dict(chat_req.get("chat_template_kwargs") or {}) if isinstance(chat_req.get("chat_template_kwargs"), dict) else {}
            ctk.update(mapped.get("chat_template_kwargs") or {})
            if ctk:
                chat_req["chat_template_kwargs"] = ctk
            if "reasoning_budget_tokens" in mapped:
                chat_req["reasoning_budget_tokens"] = mapped["reasoning_budget_tokens"]

    return sanitize_openai_tools_and_payload(chat_req, strip_history_thinking=True)


def _format_responses_usage(
    raw_usage: Any,
    *,
    timings: Any = None,
    reasoning_text: str = "",
) -> Dict[str, Any]:
    u = raw_usage if isinstance(raw_usage, dict) else {}
    t = timings if isinstance(timings, dict) else {}
    inp = int(u.get("prompt_tokens") or u.get("input_tokens") or 0)
    out = int(u.get("completion_tokens") or u.get("output_tokens") or 0)
    p_det = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
    i_det = u.get("input_tokens_details") if isinstance(u.get("input_tokens_details"), dict) else {}
    cached = max(0, int(p_det.get("cached_tokens") or i_det.get("cached_tokens") or t.get("cache_n") or 0))
    if inp > 0:
        cached = min(inp, cached)
    c_det = u.get("completion_tokens_details") if isinstance(u.get("completion_tokens_details"), dict) else {}
    o_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}
    r_toks = int(c_det.get("reasoning_tokens") or o_det.get("reasoning_tokens") or 0)
    if r_toks <= 0 and reasoning_text:
        r_toks = max(1, len(reasoning_text) // 4)
    return {
        "input_tokens": inp,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens": out,
        "output_tokens_details": {"reasoning_tokens": max(0, r_toks)},
        "total_tokens": int(u.get("total_tokens") or (inp + out)),
    }


_CUSTOM_WRAPPER_RE = re.compile(r'^\s*\{\s*"(?:input|patch|diff|content)"\s*:\s*"([\s\S]*)$', re.IGNORECASE)
_JSON_SIMPLE_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


def _unescape_partial_json_str(raw: str) -> str:
    """Decode JSON string escapes char-by-char even when truncated or containing bare quotes."""
    out: List[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\\" and i + 1 < n:
            nxt = raw[i + 1]
            if nxt in _JSON_SIMPLE_ESCAPES:
                out.append(_JSON_SIMPLE_ESCAPES[nxt])
                i += 2
                continue
            if nxt == "u" and i + 6 <= n:
                hex_part = raw[i + 2 : i + 6]
                try:
                    out.append(chr(int(hex_part, 16)))
                    i += 6
                    continue
                except ValueError:
                    pass
            out.append(nxt)
            i += 2
            continue
        if ch == "\\" and i + 1 == n:
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_patch_fences(txt: str) -> str:
    s = str(txt or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[A-Za-z0-9_-]*\s*\r?\n?", "", s)
        s = re.sub(r"\r?\n?```\s*$", "", s).strip()
    if not s.startswith("*** Begin Patch"):
        marker = s.find("*** Begin Patch")
        if marker > 0 and (marker == 0 or s[marker - 1] in ("\n", "\r", " ", "\t")):
            s = s[marker:]
    return s


def _repair_apply_patch_text(txt: str) -> str:
    """Repair collapsed single-line apply_patch payloads and missing *** End Patch footer without fabricating non-patches."""
    s = _strip_patch_fences(txt)
    if not s.startswith("*** Begin Patch"):
        return s
    # Restore line breaks when model collapsed structural markers onto one line
    s = re.sub(r"[ \t]+(\*\*\*\s+(?:Update|Add|Delete|Move to)\s+File:)", r"\n\1", s)
    s = re.sub(r"[ \t]+(\*\*\*\s+End Patch)", r"\n\1", s)
    if "\n" not in s or re.search(r"^\*\*\*\s+(?:Update|Add|Delete)\s+File:[^\n]*[ \t]+@@", s, flags=re.MULTILINE):
        s = re.sub(r"[ \t]+(@@)[ \t]+([+-])", r"\n\1\n\2", s)
        s = re.sub(r"[ \t]+(@@[ \t]+[^\n]+?@@)[ \t]+([+-])", r"\n\1\n\2", s)
        s = re.sub(r"[ \t]+(@@)(?=\s|$)", r"\n\1", s)
        # Split inline "-old +new" pairs on the same line after @@
        rebuilt: List[str] = []
        in_hunk = False
        for ln in s.splitlines():
            if ln.startswith("@@"):
                in_hunk = True
                rebuilt.append(ln)
                continue
            if ln.startswith("*** "):
                in_hunk = False
                rebuilt.append(ln)
                continue
            if in_hunk and ln.startswith("-") and " +" in ln:
                # Split only on diff-style "+code" or "+  indented" boundaries (never on binary arithmetic "a + b")
                parts = re.split(r"(?<=[;>)\]}'\"`])[ \t]+(?=\+(?:\S|[ \t]{2,}))", ln, maxsplit=1)
                if len(parts) == 1:
                    parts = re.split(r"[ \t]+(?=\+(?:[ \t]{2,}|[^\s=]))", ln, maxsplit=1)
                rebuilt.extend(parts)
            else:
                rebuilt.append(ln)
        s = "\n".join(rebuilt)
    lines = [ln.rstrip("\r") for ln in s.splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()
    if lines and not lines[-1].strip().startswith("*** End Patch"):
        lines.append("*** End Patch")
    return "\n".join(lines)


def _extract_custom_input_str(raw_args: Any, _depth: int = 0) -> str:
    parsed, args_json = repair_json_args(raw_args)
    if isinstance(parsed, dict):
        for k in ("input", "patch", "diff", "content"):
            if k in parsed:
                val = parsed[k]
                val_str = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
                if _depth < 2 and _CUSTOM_WRAPPER_RE.match(val_str):
                    return _extract_custom_input_str(val_str, _depth=_depth + 1)
                return _repair_apply_patch_text(val_str)
        if "raw" in parsed and len(parsed) == 1:
            raw_txt = str(parsed["raw"])
            m = _CUSTOM_WRAPPER_RE.match(raw_txt)
            if m:
                inner = re.sub(r'"\s*\}\s*$', "", m.group(1))
                return _repair_apply_patch_text(_unescape_partial_json_str(inner))
            return _repair_apply_patch_text(raw_txt)
    return _repair_apply_patch_text(args_json)


def chat_resp_to_responses_resp(
    chat_resp: Dict[str, Any],
    *,
    req_model: str,
    resp_id: Optional[str] = None,
    custom_tool_names: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Translate non-streaming OpenAI Chat Completions response to OpenAI Responses API object."""
    rid = resp_id or f"resp_{uuid.uuid4().hex[:16]}"
    created = int(chat_resp.get("created") or time.time())
    choice = (chat_resp.get("choices") or [{}])[0]
    msg = choice.get("message") if isinstance(choice, dict) and isinstance(choice.get("message"), dict) else {}
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    text = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []
    custom_set = custom_tool_names or set()

    output_items: List[Dict[str, Any]] = []
    if reasoning:
        output_items.append({
            "id": f"rs_{uuid.uuid4().hex[:12]}",
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": reasoning}],
        })
    if text or (not tool_calls and not reasoning):
        output_items.append({
            "id": f"msg_{uuid.uuid4().hex[:12]}",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        })
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        cid = str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}")
        if name in custom_set:
            output_items.append({
                "id": f"ctc_{uuid.uuid4().hex[:12]}",
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": cid,
                "name": name,
                "input": _extract_custom_input_str(fn.get("arguments")),
            })
        else:
            p_args, args_json = repair_json_args(fn.get("arguments"))
            _, args_json = _sanitize_tool_call_args(name, p_args, args_json)
            output_items.append({
                "id": f"fc_{uuid.uuid4().hex[:12]}",
                "type": "function_call",
                "status": "completed",
                "call_id": cid,
                "name": name,
                "arguments": args_json,
            })

    finish_reason = str(choice.get("finish_reason") or "") if isinstance(choice, dict) else ""
    is_incomplete = finish_reason == "length"
    return {
        "id": rid,
        "object": "response",
        "created_at": created,
        "status": "incomplete" if is_incomplete else "completed",
        "model": req_model,
        "output": output_items,
        "output_text": text,
        "usage": _format_responses_usage(
            chat_resp.get("usage"),
            timings=chat_resp.get("timings"),
            reasoning_text=reasoning,
        ),
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if is_incomplete else None,
    }


def stream_chat_to_responses_sse(
    chunks: Iterator[Dict[str, Any]],
    *,
    req_model: str,
    resp_id: Optional[str] = None,
    custom_tool_names: Optional[set[str]] = None,
) -> Iterator[str]:
    """Stream OpenAI Chat Completions chunks as strict OpenAI Responses API SSE events."""
    rid = resp_id or f"resp_{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    seq = 0
    custom_set = custom_tool_names or set()

    def _emit(event_type: str, data: Dict[str, Any]) -> str:
        nonlocal seq
        seq += 1
        payload = {"type": event_type, "sequence_number": seq, **data}
        return f"event: {event_type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    base_resp = {
        "id": rid,
        "object": "response",
        "created_at": created,
        "status": "in_progress",
        "model": req_model,
        "output": [],
    }
    yield _emit("response.created", {"response": base_resp})
    yield _emit("response.in_progress", {"response": base_resp})

    reason_started = False
    reason_item_id = f"rs_{uuid.uuid4().hex[:12]}"
    reason_output_idx = 0
    full_reason_parts: List[str] = []

    msg_started = False
    msg_item_id = f"msg_{uuid.uuid4().hex[:12]}"
    msg_output_idx = 0
    full_text_parts: List[str] = []

    fc_map: Dict[int, Dict[str, Any]] = {}
    output_items: List[Dict[str, Any]] = []
    next_out_idx = 0
    usage_obj: Dict[str, Any] = {}
    timings_obj: Dict[str, Any] = {}
    last_finish_reason = ""

    def _close_reason_if_open() -> Iterator[str]:
        nonlocal reason_started
        if not reason_started:
            return
        full_r = "".join(full_reason_parts)
        yield _emit("response.reasoning_summary_text.done", {
            "item_id": reason_item_id,
            "output_index": reason_output_idx,
            "summary_index": 0,
            "text": full_r,
        })
        done_r = {
            "id": reason_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [{"type": "summary_text", "text": full_r}],
        }
        output_items.append(done_r)
        yield _emit("response.output_item.done", {"output_index": reason_output_idx, "item": done_r})
        reason_started = False

    def _close_msg_if_open() -> Iterator[str]:
        nonlocal msg_started
        if not msg_started:
            return
        full_text = "".join(full_text_parts)
        yield _emit("response.output_text.done", {
            "item_id": msg_item_id,
            "output_index": msg_output_idx,
            "content_index": 0,
            "text": full_text,
        })
        yield _emit("response.content_part.done", {
            "item_id": msg_item_id,
            "output_index": msg_output_idx,
            "content_index": 0,
            "part": {"type": "output_text", "text": full_text, "annotations": []},
        })
        done_item = {
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": full_text, "annotations": []}],
        }
        output_items.append(done_item)
        yield _emit("response.output_item.done", {"output_index": msg_output_idx, "item": done_item})
        msg_started = False

    def _emit_fc_added(rec: Dict[str, Any]) -> Iterator[str]:
        if rec["added"]:
            return
        rec["added"] = True
        is_custom = rec["name"] in custom_set
        rec["is_custom"] = is_custom
        rec["buffer_args"] = (not is_custom) and (str(rec["name"] or "").strip() == "exec_command")
        if is_custom:
            yield _emit("response.output_item.added", {
                "output_index": rec["output_index"],
                "item": {
                    "id": rec["item_id"],
                    "type": "custom_tool_call",
                    "status": "in_progress",
                    "call_id": rec["call_id"],
                    "name": rec["name"],
                    "input": "",
                },
            })
        else:
            yield _emit("response.output_item.added", {
                "output_index": rec["output_index"],
                "item": {
                    "id": rec["item_id"],
                    "type": "function_call",
                    "status": "in_progress",
                    "call_id": rec["call_id"],
                    "name": rec["name"],
                    "arguments": "",
                },
            })
            if not rec["buffer_args"]:
                for pending_arg in rec["pending_arg_deltas"]:
                    yield _emit("response.function_call_arguments.delta", {
                        "item_id": rec["item_id"],
                        "output_index": rec["output_index"],
                        "delta": pending_arg,
                    })
            rec["pending_arg_deltas"].clear()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("usage"), dict):
            usage_obj = chunk["usage"]
        if isinstance(chunk.get("timings"), dict):
            timings_obj = chunk["timings"]
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        if isinstance(choices[0], dict) and choices[0].get("finish_reason"):
            last_finish_reason = str(choices[0]["finish_reason"])
        delta = choices[0].get("delta") if isinstance(choices[0], dict) and isinstance(choices[0].get("delta"), dict) else {}

        reason = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reason, str) and reason:
            if not reason_started:
                reason_started = True
                reason_output_idx = next_out_idx
                next_out_idx += 1
                yield _emit("response.output_item.added", {
                    "output_index": reason_output_idx,
                    "item": {
                        "id": reason_item_id,
                        "type": "reasoning",
                        "status": "in_progress",
                        "summary": [],
                    },
                })
                yield _emit("response.reasoning_summary_part.added", {
                    "item_id": reason_item_id,
                    "output_index": reason_output_idx,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                })
            full_reason_parts.append(reason)
            yield _emit("response.reasoning_summary_text.delta", {
                "item_id": reason_item_id,
                "output_index": reason_output_idx,
                "summary_index": 0,
                "delta": reason,
            })

        txt = delta.get("content")
        if isinstance(txt, str) and txt:
            if reason_started:
                yield from _close_reason_if_open()
            if not msg_started:
                msg_started = True
                msg_output_idx = next_out_idx
                next_out_idx += 1
                yield _emit("response.output_item.added", {
                    "output_index": msg_output_idx,
                    "item": {
                        "id": msg_item_id,
                        "type": "message",
                        "status": "in_progress",
                        "role": "assistant",
                        "content": [],
                    },
                })
                yield _emit("response.content_part.added", {
                    "item_id": msg_item_id,
                    "output_index": msg_output_idx,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                })
            full_text_parts.append(txt)
            yield _emit("response.output_text.delta", {
                "item_id": msg_item_id,
                "output_index": msg_output_idx,
                "content_index": 0,
                "delta": txt,
            })

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            if reason_started:
                yield from _close_reason_if_open()
            if msg_started:
                yield from _close_msg_if_open()
            for pos, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                idx = int(tc.get("index")) if tc.get("index") is not None else pos
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                rec = fc_map.get(idx)
                if rec is None:
                    out_idx = next_out_idx
                    next_out_idx += 1
                    rec = {
                        "item_id": f"fc_{uuid.uuid4().hex[:12]}",
                        "output_index": out_idx,
                        "call_id": str(tc.get("id") or f"call_{idx}_{uuid.uuid4().hex[:8]}"),
                        "name": str(fn.get("name") or "").strip(),
                        "args_parts": [],
                        "pending_arg_deltas": [],
                        "added": False,
                        "is_custom": False,
                    }
                    fc_map[idx] = rec
                else:
                    if tc.get("id"):
                        rec["call_id"] = str(tc["id"])
                    if fn.get("name"):
                        new_nm = str(fn["name"]).strip()
                        if not rec["name"]:
                            rec["name"] = new_nm
                        elif new_nm != rec["name"] and not rec["added"]:
                            rec["name"] = new_nm if new_nm.startswith(rec["name"]) else (rec["name"] + new_nm)

                if rec["name"] and not rec["added"]:
                    yield from _emit_fc_added(rec)

                arg_delta = fn.get("arguments")
                if isinstance(arg_delta, dict):
                    arg_delta = json.dumps(arg_delta, ensure_ascii=False)
                if isinstance(arg_delta, str) and arg_delta:
                    rec["args_parts"].append(arg_delta)
                    if rec["added"]:
                        if (not rec["is_custom"]) and (not rec.get("buffer_args")):
                            yield _emit("response.function_call_arguments.delta", {
                                "item_id": rec["item_id"],
                                "output_index": rec["output_index"],
                                "delta": arg_delta,
                            })
                    else:
                        rec["pending_arg_deltas"].append(arg_delta)

    if reason_started:
        yield from _close_reason_if_open()
    if msg_started:
        yield from _close_msg_if_open()

    for idx in sorted(fc_map.keys()):
        rec = fc_map[idx]
        if not rec["name"]:
            continue
        if not rec["added"]:
            yield from _emit_fc_added(rec)
        raw_args = "".join(rec["args_parts"])
        if rec["is_custom"]:
            final_inp = _extract_custom_input_str(raw_args)
            if final_inp:
                yield _emit("response.custom_tool_call_input.delta", {
                    "item_id": rec["item_id"],
                    "output_index": rec["output_index"],
                    "delta": final_inp,
                })
            yield _emit("response.custom_tool_call_input.done", {
                "item_id": rec["item_id"],
                "output_index": rec["output_index"],
                "input": final_inp,
            })
            done_ctc = {
                "id": rec["item_id"],
                "type": "custom_tool_call",
                "status": "completed",
                "call_id": rec["call_id"],
                "name": rec["name"],
                "input": final_inp,
            }
            output_items.append(done_ctc)
            yield _emit("response.output_item.done", {"output_index": rec["output_index"], "item": done_ctc})
        else:
            p_args, final_args = repair_json_args(raw_args)
            _, final_args = _sanitize_tool_call_args(rec["name"], p_args, final_args)
            if rec.get("buffer_args") and final_args:
                yield _emit("response.function_call_arguments.delta", {
                    "item_id": rec["item_id"],
                    "output_index": rec["output_index"],
                    "delta": final_args,
                })
            yield _emit("response.function_call_arguments.done", {
                "item_id": rec["item_id"],
                "output_index": rec["output_index"],
                "arguments": final_args,
            })
            done_fc = {
                "id": rec["item_id"],
                "type": "function_call",
                "status": "completed",
                "call_id": rec["call_id"],
                "name": rec["name"],
                "arguments": final_args,
            }
            output_items.append(done_fc)
            yield _emit("response.output_item.done", {"output_index": rec["output_index"], "item": done_fc})

    if not output_items:
        empty_item = {
            "id": msg_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "", "annotations": []}],
        }
        output_items.append(empty_item)

    is_incomplete = last_finish_reason == "length"
    final_resp = {
        "id": rid,
        "object": "response",
        "created_at": created,
        "status": "incomplete" if is_incomplete else "completed",
        "model": req_model,
        "output": output_items,
        "output_text": "".join(full_text_parts),
        "usage": _format_responses_usage(
            usage_obj,
            timings=timings_obj,
            reasoning_text="".join(full_reason_parts),
        ),
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if is_incomplete else None,
    }
    yield _emit("response.incomplete" if is_incomplete else "response.completed", {"response": final_resp})


# ========================= Anthropic Messages API (/v1/messages) =========================

def _extract_anthropic_text(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return str(blocks or "")
    out: List[str] = []
    for b in blocks:
        if isinstance(b, str):
            out.append(b)
        elif isinstance(b, dict) and b.get("type") == "text":
            out.append(str(b.get("text") or ""))
    return "\n".join(x for x in out if x)


def anthropic_req_to_chat_req(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Translate Anthropic Messages API request (Claude Code) to OpenAI Chat Completions request."""
    messages: List[Dict[str, Any]] = []
    sys_txt = _extract_anthropic_text(payload.get("system"))
    if sys_txt.strip():
        messages.append({"role": "system", "content": sys_txt})

    for msg in (payload.get("messages") or []):
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            messages.append({"role": role, "content": str(content or "")})
            continue

        if role == "assistant":
            txt_parts: List[str] = []
            tcs: List[Dict[str, Any]] = []
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = str(blk.get("type") or "")
                if btype == "text":
                    txt_parts.append(str(blk.get("text") or ""))
                elif btype == "tool_use":
                    tid = str(blk.get("id") or f"toolu_{uuid.uuid4().hex[:12]}")
                    tname = str(blk.get("name") or "").strip()
                    tinp = blk.get("input") if isinstance(blk.get("input"), dict) else {}
                    if tname:
                        tcs.append({
                            "id": tid,
                            "type": "function",
                            "function": {"name": tname, "arguments": json.dumps(tinp, ensure_ascii=False)},
                        })
            amsg: Dict[str, Any] = {"role": "assistant", "content": "\n".join(txt_parts) if txt_parts else None}
            if tcs:
                amsg["tool_calls"] = tcs
            elif amsg["content"] is None:
                amsg["content"] = ""
            messages.append(amsg)
        else:
            # User turn may mix text, image, and tool_result blocks
            user_parts: List[Dict[str, Any]] = []
            has_image = False
            tool_results: List[Dict[str, Any]] = []
            for blk in content:
                if isinstance(blk, str):
                    user_parts.append({"type": "text", "text": blk})
                    continue
                if not isinstance(blk, dict):
                    continue
                btype = str(blk.get("type") or "")
                if btype == "tool_result":
                    tid = str(blk.get("tool_use_id") or "")
                    rc = blk.get("content")
                    rtxt = _extract_anthropic_text(rc) if isinstance(rc, list) else str(rc or "")
                    if isinstance(rc, list):
                        for sub_b in rc:
                            if isinstance(sub_b, dict) and sub_b.get("type") == "image":
                                src = sub_b.get("source") if isinstance(sub_b.get("source"), dict) else {}
                                if src.get("type") == "base64" and src.get("data"):
                                    mime = str(src.get("media_type") or "image/png")
                                    has_image = True
                                    user_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{src['data']}"}})
                                elif src.get("type") == "url" and src.get("url"):
                                    has_image = True
                                    user_parts.append({"type": "image_url", "image_url": {"url": str(src["url"])}})
                    if blk.get("is_error"):
                        rtxt = f"[TOOL ERROR]\n{rtxt}" if rtxt else "[TOOL ERROR] (tool returned an error)"
                    tool_results.append({"role": "tool", "tool_call_id": tid, "content": rtxt})
                elif btype == "text":
                    user_parts.append({"type": "text", "text": str(blk.get("text") or "")})
                elif btype == "image":
                    src = blk.get("source") if isinstance(blk.get("source"), dict) else {}
                    if src.get("type") == "base64" and src.get("data"):
                        mime = str(src.get("media_type") or "image/png")
                        has_image = True
                        user_parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{src['data']}"}})
                    elif src.get("type") == "url" and src.get("url"):
                        has_image = True
                        user_parts.append({"type": "image_url", "image_url": {"url": str(src["url"])}})

            for tr in tool_results:
                messages.append(tr)
            if user_parts:
                if has_image:
                    messages.append({"role": "user", "content": user_parts})
                else:
                    messages.append({"role": "user", "content": "\n".join(p["text"] for p in user_parts if p.get("text"))})

    if not messages:
        messages.append({"role": "user", "content": ""})

    oai_tools: List[Dict[str, Any]] = []
    for t in (payload.get("tools") or []):
        if not isinstance(t, dict):
            continue
        ttype = str(t.get("type") or "").strip().lower()
        has_schema = isinstance(t.get("input_schema"), dict)
        # Filter Anthropic server-side tools (e.g. web_search_20250305, computer_20250124) lacking client input_schema
        if ttype and not has_schema and (
            ttype in _UNSUPPORTED_TOOL_TYPES
            or any(ttype.startswith(p) for p in _ANTHROPIC_SERVER_TOOL_PREFIXES)
        ):
            continue
        tname = str(t.get("name") or "").strip()
        if not tname:
            continue
        oai_tools.append({
            "type": "function",
            "function": {
                "name": tname,
                "description": str(t.get("description") or ""),
                "parameters": t.get("input_schema") if has_schema else {"type": "object", "properties": {}},
            },
        })

    is_stream = bool(payload.get("stream", False))
    try:
        max_tok = max(1, min(int(payload.get("max_tokens") or 4096), 65536))
    except (TypeError, ValueError):
        max_tok = 4096
    chat_req: Dict[str, Any] = {
        "model": str(payload.get("model") or "qwen4-35b-a3b"),
        "messages": messages,
        "max_tokens": max_tok,
        "stream": is_stream,
    }
    if is_stream:
        chat_req["stream_options"] = {"include_usage": True}
    if payload.get("temperature") is not None:
        chat_req["temperature"] = payload["temperature"]
    if payload.get("top_p") is not None:
        chat_req["top_p"] = payload["top_p"]
    if isinstance(payload.get("stop_sequences"), list) and payload["stop_sequences"]:
        chat_req["stop"] = payload["stop_sequences"]
    if oai_tools:
        chat_req["tools"] = oai_tools
        tc = payload.get("tool_choice")
        if isinstance(tc, dict):
            tct = str(tc.get("type") or "").lower()
            if tct == "auto":
                chat_req["tool_choice"] = "auto"
            elif tct == "any":
                chat_req["tool_choice"] = "required"
            elif tct == "none":
                chat_req["tool_choice"] = "none"
            elif tct == "tool" and tc.get("name"):
                chat_req["tool_choice"] = {"type": "function", "function": {"name": str(tc["name"])}}

    thinking_obj = payload.get("thinking")
    if isinstance(thinking_obj, dict):
        ttype = str(thinking_obj.get("type") or "").strip().lower()
        mlow_ant = str(chat_req.get("model") or "").strip().lower()
        is_inkling_ant = "inkling" in mlow_ant
        is_lfm2_ant = ("lfm2" in mlow_ant) or ("lfm-2" in mlow_ant) or ("lfm_2" in mlow_ant)
        if ttype == "disabled":
            if is_inkling_ant:
                chat_req["chat_template_kwargs"] = {"reasoning_effort": "none"}
            elif not is_lfm2_ant:
                chat_req["chat_template_kwargs"] = {"enable_thinking": False}
            chat_req["reasoning_budget_tokens"] = 0
        elif ttype == "enabled":
            if is_inkling_ant:
                chat_req["chat_template_kwargs"] = {"reasoning_effort": "high"}
            elif not is_lfm2_ant:
                chat_req["chat_template_kwargs"] = {"enable_thinking": True}
            raw_budget = thinking_obj.get("budget_tokens")
            if raw_budget is not None:
                try:
                    b_int = int(raw_budget)
                    if b_int > 0:
                        chat_req["reasoning_budget_tokens"] = max(64, min(b_int, 32768))
                except (TypeError, ValueError):
                    pass

    return sanitize_openai_tools_and_payload(chat_req, strip_history_thinking=True)


def _map_stop_reason(finish_reason: Optional[str], has_tool_use: bool) -> str:
    if has_tool_use or finish_reason == "tool_calls":
        return "tool_use"
    if finish_reason == "length":
        return "max_tokens"
    return "end_turn"


def chat_resp_to_anthropic_resp(
    chat_resp: Dict[str, Any],
    *,
    req_model: str,
    msg_id: Optional[str] = None,
) -> Dict[str, Any]:
    mid = msg_id or f"msg_{uuid.uuid4().hex[:16]}"
    choice = (chat_resp.get("choices") or [{}])[0]
    msg = choice.get("message") if isinstance(choice, dict) and isinstance(choice.get("message"), dict) else {}
    reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
    text = str(msg.get("content") or "")
    tool_calls = msg.get("tool_calls") if isinstance(msg.get("tool_calls"), list) else []

    blocks: List[Dict[str, Any]] = []
    if reasoning:
        blocks.append({"type": "thinking", "thinking": reasoning})
    if text:
        blocks.append({"type": "text", "text": text})
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        inp_obj, _ = repair_json_args(fn.get("arguments"))
        blocks.append({
            "type": "tool_use",
            "id": str(tc.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
            "name": name,
            "input": inp_obj if isinstance(inp_obj, dict) else {},
        })
    if not blocks:
        blocks.append({"type": "text", "text": ""})

    usage = chat_resp.get("usage") if isinstance(chat_resp.get("usage"), dict) else {}
    return {
        "id": mid,
        "type": "message",
        "role": "assistant",
        "model": req_model,
        "content": blocks,
        "stop_reason": _map_stop_reason(choice.get("finish_reason"), bool(tool_calls)),
        "stop_sequence": None,
        "usage": {
            "input_tokens": int(usage.get("prompt_tokens") or 0),
            "output_tokens": int(usage.get("completion_tokens") or 0),
        },
    }


def stream_chat_to_anthropic_sse(
    chunks: Iterator[Dict[str, Any]],
    *,
    req_model: str,
    msg_id: Optional[str] = None,
) -> Iterator[str]:
    mid = msg_id or f"msg_{uuid.uuid4().hex[:16]}"

    def _ev(name: str, data: Dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

    yield _ev("message_start", {
        "type": "message_start",
        "message": {
            "id": mid,
            "type": "message",
            "role": "assistant",
            "model": req_model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        },
    })

    block_idx = -1
    cur_block_type = ""  # thinking | text | tool_use
    active_tool_idx: Optional[int] = None
    tool_state: Dict[int, Dict[str, Any]] = {}
    has_tool_use = False
    finish_reason: Optional[str] = None
    in_tokens = 0
    out_tokens = 0
    cache_read_tokens = 0

    def _close_cur_block() -> Iterator[str]:
        nonlocal cur_block_type, active_tool_idx
        if cur_block_type:
            yield _ev("content_block_stop", {"type": "content_block_stop", "index": block_idx})
            cur_block_type = ""
            active_tool_idx = None

    def _start_tool_block(idx: int, rec: Dict[str, Any]) -> Iterator[str]:
        nonlocal block_idx, cur_block_type, active_tool_idx
        if rec["started"]:
            return
        yield from _close_cur_block()
        block_idx += 1
        cur_block_type = "tool_use"
        active_tool_idx = idx
        rec["block_idx"] = block_idx
        rec["started"] = True
        yield _ev("content_block_start", {
            "type": "content_block_start",
            "index": block_idx,
            "content_block": {
                "type": "tool_use",
                "id": rec["id"],
                "name": rec["name"],
                "input": {},
            },
        })
        for p_arg in rec["pending_args"]:
            yield _ev("content_block_delta", {
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "input_json_delta", "partial_json": p_arg},
            })
        rec["pending_args"].clear()

    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("usage"), dict):
            u = chunk["usage"]
            in_tokens = int(u.get("prompt_tokens") or u.get("input_tokens") or in_tokens)
            out_tokens = int(u.get("completion_tokens") or u.get("output_tokens") or out_tokens)
            ptd = u.get("prompt_tokens_details") if isinstance(u.get("prompt_tokens_details"), dict) else {}
            if ptd.get("cached_tokens"):
                cache_read_tokens = int(ptd["cached_tokens"])
        if isinstance(chunk.get("timings"), dict) and chunk["timings"].get("cache_n") and not cache_read_tokens:
            cache_read_tokens = int(chunk["timings"]["cache_n"])
        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        c0 = choices[0]
        if isinstance(c0, dict) and c0.get("finish_reason"):
            finish_reason = str(c0["finish_reason"])
        delta = c0.get("delta") if isinstance(c0, dict) and isinstance(c0.get("delta"), dict) else {}

        reason = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(reason, str) and reason:
            if cur_block_type != "thinking":
                yield from _close_cur_block()
                block_idx += 1
                cur_block_type = "thinking"
                yield _ev("content_block_start", {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "thinking", "thinking": ""},
                })
            yield _ev("content_block_delta", {
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "thinking_delta", "thinking": reason},
            })

        txt = delta.get("content")
        if isinstance(txt, str) and txt:
            if cur_block_type != "text":
                yield from _close_cur_block()
                block_idx += 1
                cur_block_type = "text"
                yield _ev("content_block_start", {
                    "type": "content_block_start",
                    "index": block_idx,
                    "content_block": {"type": "text", "text": ""},
                })
            yield _ev("content_block_delta", {
                "type": "content_block_delta",
                "index": block_idx,
                "delta": {"type": "text_delta", "text": txt},
            })

        tcs = delta.get("tool_calls")
        if isinstance(tcs, list):
            for pos, tc in enumerate(tcs):
                if not isinstance(tc, dict):
                    continue
                has_tool_use = True
                idx = int(tc.get("index")) if tc.get("index") is not None else pos
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                rec = tool_state.get(idx)
                if rec is None:
                    rec = {
                        "id": str(tc.get("id") or f"toolu_{idx}_{uuid.uuid4().hex[:10]}"),
                        "name": str(fn.get("name") or "").strip(),
                        "started": False,
                        "block_idx": -1,
                        "pending_args": [],
                    }
                    tool_state[idx] = rec
                else:
                    if tc.get("id"):
                        rec["id"] = str(tc["id"])
                    if fn.get("name"):
                        nm = str(fn["name"]).strip()
                        if not rec["name"]:
                            rec["name"] = nm
                        elif not rec["started"] and nm != rec["name"]:
                            rec["name"] = nm if nm.startswith(rec["name"]) else (rec["name"] + nm)

                if rec["name"] and not rec["started"]:
                    yield from _start_tool_block(idx, rec)

                arg_piece = fn.get("arguments")
                if isinstance(arg_piece, dict):
                    arg_piece = json.dumps(arg_piece, ensure_ascii=False)
                if isinstance(arg_piece, str) and arg_piece:
                    if rec["started"] and active_tool_idx == idx:
                        yield _ev("content_block_delta", {
                            "type": "content_block_delta",
                            "index": rec["block_idx"],
                            "delta": {"type": "input_json_delta", "partial_json": arg_piece},
                        })
                    elif not rec["started"]:
                        rec["pending_args"].append(arg_piece)

    # Flush any tool call that arrived with delayed name
    for idx in sorted(tool_state.keys()):
        rec = tool_state[idx]
        if rec["name"] and not rec["started"]:
            yield from _start_tool_block(idx, rec)

    yield from _close_cur_block()
    delta_usage: Dict[str, Any] = {
        "input_tokens": in_tokens,
        "output_tokens": out_tokens,
    }
    if cache_read_tokens > 0:
        delta_usage["cache_read_input_tokens"] = cache_read_tokens
    yield _ev("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": _map_stop_reason(finish_reason, has_tool_use), "stop_sequence": None},
        "usage": delta_usage,
    })
    yield _ev("message_stop", {"type": "message_stop"})


def estimate_anthropic_tokens(payload: Dict[str, Any]) -> int:
    """Fast heuristic token estimator for Anthropic /v1/messages/count_tokens."""
    raw = json.dumps(
        {
            "system": payload.get("system"),
            "messages": payload.get("messages"),
            "tools": payload.get("tools"),
        },
        ensure_ascii=False,
    )
    # Mixed CJK/English conservative estimate (~2.8 chars per token)
    return max(1, int(len(raw) / 2.8))

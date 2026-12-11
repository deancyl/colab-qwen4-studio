"""Standard OpenAI (/v1/*) and Ollama (/api/*) compatible API gateway router."""

from __future__ import annotations

import asyncio
import contextlib
import datetime as _dt
import hmac
import json
import threading
import time
import uuid
from typing import Any, AsyncIterator, Callable, Dict, Iterator, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse


async def _sse_with_keepalive(
    request: Request,
    sync_iter_fn: Callable[[], Iterator[str]],
    *,
    keepalive_sec: float = 12.0,
) -> AsyncIterator[str]:
    """Bridge a sync SSE generator to async streaming with periodic SSE comment keepalives."""
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
    cancel_ev = threading.Event()

    def _worker() -> None:
        it = None
        try:
            it = sync_iter_fn()
            for chunk in it:
                if cancel_ev.is_set():
                    break
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(q.put_nowait, ("data", chunk))
        except Exception as exc:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(q.put_nowait, ("err", exc))
        finally:
            if it is not None and hasattr(it, "close"):
                with contextlib.suppress(Exception):
                    it.close()
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))

    worker = threading.Thread(target=_worker, name="qwen4-gw-sse", daemon=True)
    worker.start()
    try:
        while True:
            try:
                kind, val = await asyncio.wait_for(q.get(), timeout=max(0.02, float(keepalive_sec)))
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    cancel_ev.set()
                    break
                yield ": keepalive\n\n"
                continue
            if kind == "done":
                break
            if kind == "err":
                raise val
            yield val
    finally:
        cancel_ev.set()

try:
    from ..core.coding_gateway_adapter import (
        anthropic_req_to_chat_req,
        apply_agent_coding_defaults,
        chat_resp_to_anthropic_resp,
        chat_resp_to_responses_resp,
        estimate_anthropic_tokens,
        extract_custom_tool_names,
        has_client_tools,
        patch_openai_chat_response,
        responses_req_to_chat_req,
        sanitize_openai_tools_and_payload,
        stream_chat_to_anthropic_sse,
        stream_chat_to_responses_sse,
        wrap_openai_stream_with_tool_repair,
    )
    from ..core.upstream_client import UpstreamError
except (ImportError, ValueError):
    from core.coding_gateway_adapter import (  # type: ignore
        anthropic_req_to_chat_req,
        apply_agent_coding_defaults,
        chat_resp_to_anthropic_resp,
        chat_resp_to_responses_resp,
        estimate_anthropic_tokens,
        extract_custom_tool_names,
        has_client_tools,
        patch_openai_chat_response,
        responses_req_to_chat_req,
        sanitize_openai_tools_and_payload,
        stream_chat_to_anthropic_sse,
        stream_chat_to_responses_sse,
        wrap_openai_stream_with_tool_repair,
    )
    from core.upstream_client import UpstreamError  # type: ignore

AGENT_MODEL_ALIASES = frozenset({
    "qwen4-35b-a3b-agent",
    "qwen4-35b-a3b:agent",
    "qwen4-agent",
})


def _utc_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _check_gateway_auth(request: Request, cfg: Dict[str, Any]) -> None:
    expected = str(cfg.get("gateway_api_key") or "").strip()
    if not expected:
        return
    auth = (request.headers.get("authorization") or "").strip()
    x_key = (request.headers.get("x-api-key") or "").strip()
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    elif x_key:
        token = x_key
    if not hmac.compare_digest(token, expected):
        raise HTTPException(
            status_code=401,
            detail={
                "error": {
                    "message": "Invalid or missing API key for Colab Qwen4 Studio gateway.",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )


def _is_agent_request(model: str, request: Request, payload: Optional[Dict[str, Any]] = None) -> bool:
    hdr = (request.headers.get("x-agent-mode") or "").strip().lower()
    if hdr == "force":
        return True
    # Anti-dual-agent hijack guard: external coding agents (Codex/OpenCode/Claude Code) pass their own `tools`.
    # Always forward those directly to the base LLM so native `tool_calls` flow back to the client!
    if payload is not None and has_client_tools(payload):
        return False
    m = (model or "").strip().lower()
    if m in AGENT_MODEL_ALIASES or m.endswith("-agent") or m.endswith(":agent"):
        return True
    return hdr in {"1", "true", "yes", "on"}


def _safe_float(val: Any, default: float, *, lo: Optional[float] = None, hi: Optional[float] = None, field: str = "value") -> float:
    if val is None or val == "":
        out = default
    else:
        try:
            out = float(val)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid numeric field '{field}'") from exc
    if lo is not None:
        out = max(lo, out)
    if hi is not None:
        out = min(hi, out)
    return out


def _safe_positive_int(val: Any, default: int, *, lo: int = 1, hi: int = 65536, field: str = "value") -> int:
    if val is None or val == "":
        return default
    try:
        num = int(val)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid integer field '{field}'") from exc
    if num <= 0:
        return default
    return max(lo, min(hi, num))


def _detect_image_mime(b64_data: str) -> str:
    head = (b64_data or "").strip()[:16]
    if head.startswith("iVBORw0KGgo"):
        return "image/png"
    if head.startswith("UklGR"):
        return "image/webp"
    if head.startswith("R0lGOD"):
        return "image/gif"
    return "image/jpeg"


def _convert_ollama_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert Ollama chat messages (including `images: [base64]`) into OpenAI multimodal format."""
    converted: List[Dict[str, Any]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user")
        content = msg.get("content", "")
        images = msg.get("images")
        if isinstance(images, list) and images:
            parts: List[Dict[str, Any]] = []
            if content:
                parts.append({"type": "text", "text": str(content)})
            for raw_img in images:
                s = str(raw_img or "").strip()
                if not s:
                    continue
                if s.startswith("data:"):
                    url = s
                else:
                    mime = _detect_image_mime(s)
                    url = f"data:{mime};base64,{s}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            converted.append({"role": role, "content": parts})
        else:
            converted.append({"role": role, "content": content})
    return converted


def _convert_openai_tool_calls_to_ollama(raw_tool_calls: Any) -> List[Dict[str, Any]]:
    """Convert OpenAI `tool_calls` array to Ollama `/api/chat` `tool_calls` format."""
    if not isinstance(raw_tool_calls, list):
        return []
    out: List[Dict[str, Any]] = []
    for tc in raw_tool_calls:
        if not isinstance(tc, dict):
            continue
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
        out.append({"function": {"name": name, "arguments": args}})
    return out


def _agent_to_openai_response(result: Dict[str, Any], model: str) -> Dict[str, Any]:
    return {
        "id": f"chatcmpl-agent-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": result.get("answer", "")},
                "finish_reason": "stop",
            }
        ],
        "usage": result.get("usage") or {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "agent_steps": result.get("steps") or [],
    }


def create_gateway_router(
    *,
    runtime_mgr: Any,
    upstream: Any,
    agent_engine: Any,
    cfg: Dict[str, Any],
) -> APIRouter:
    router = APIRouter()

    def _exposed_model_list() -> List[Dict[str, Any]]:
        st = runtime_mgr.get_public_status()
        base_model = str(st.get("model") or "qwen4-35b-a3b")
        now_ts = int(time.time())
        names = [base_model, f"{base_model}-agent", "qwen4-35b-a3b", "qwen4-35b-a3b-agent"]
        if st.get("ready"):
            for m in upstream.list_upstream_models():
                if m and m not in names:
                    names.append(m)
        seen = set()
        models: List[Dict[str, Any]] = []
        for nm in names:
            if nm not in seen:
                seen.add(nm)
                models.append({
                    "id": nm,
                    "object": "model",
                    "created": now_ts,
                    "owned_by": "colab-qwen4-studio",
                    "meta": {
                        "ready": bool(st.get("ready")),
                        "mode": st.get("mode"),
                        "quant": st.get("quant"),
                        "ctx_size": int(st.get("ctx_size") or 8192),
                        "mtp_enabled": bool(st.get("mtp_enabled")),
                        "sampling_profile": st.get("sampling_profile") or "chat",
                        "vision": bool(st.get("enable_vision")),
                        "agent": nm.endswith("-agent"),
                    },
                })
        return models

    # ========================= OpenAI Standard Endpoints =========================

    def _resolve_agent_runtime_hints() -> tuple[int, bool]:
        rt_st = runtime_mgr.get_public_status() if runtime_mgr is not None else {}
        cur_ctx = int((rt_st or {}).get("ctx_size") or 16384)
        allow_llama_extras = str((rt_st or {}).get("mode") or "").strip().lower() != "external"
        return cur_ctx, allow_llama_extras

    @router.get("/v1/models")
    def openai_list_models(request: Request):
        _check_gateway_auth(request, cfg)
        return {"object": "list", "data": _exposed_model_list()}

    @router.post("/v1/chat/completions")
    def openai_chat_completions(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty array")

        req_model = str(payload.get("model") or "qwen4-35b-a3b")
        stream = bool(payload.get("stream", False))

        # Route to ReAct Agent when caller targets qwen4-35b-a3b-agent (and did NOT pass its own client tools)
        if _is_agent_request(req_model, request, payload):
            base_model = str(runtime_mgr.get_public_status().get("model") or "qwen4-35b-a3b")
            temp_val = _safe_float(payload.get("temperature"), 0.4, lo=0.0, hi=2.0, field="temperature")
            max_tok = _safe_positive_int(payload.get("max_tokens"), 1536, field="max_tokens")
            try:
                if not stream:
                    res = agent_engine.run_sync(
                        messages=messages,
                        temperature=temp_val,
                        max_tokens=max_tok,
                        model=base_model,
                    )
                    return _agent_to_openai_response(res, req_model)

                def _agent_sse() -> Iterator[str]:
                    cid = f"chatcmpl-agent-{uuid.uuid4().hex[:12]}"
                    created = int(time.time())
                    sent_role = False
                    try:
                        for ev in agent_engine.run_stream(
                            messages=messages,
                            temperature=temp_val,
                            max_tokens=max_tok,
                            model=base_model,
                        ):
                            etype = ev.get("type")
                            if etype == "tool_call":
                                delta_obj: Dict[str, Any] = {
                                    "content": f"\n> 🛠️ 调用工具 `{ev.get('name')}`: `{json.dumps(ev.get('arguments', {}), ensure_ascii=False)}`\n"
                                }
                                if not sent_role:
                                    delta_obj["role"] = "assistant"
                                    sent_role = True
                                chunk = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                                }
                                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                            elif etype == "final_answer":
                                ans = str(ev.get("content") or "")
                                for idx in range(0, max(1, len(ans)), 32):
                                    piece = ans[idx:idx + 32]
                                    if not piece and sent_role:
                                        continue
                                    delta_obj = {"content": piece}
                                    if not sent_role:
                                        delta_obj["role"] = "assistant"
                                        sent_role = True
                                    chunk = {
                                        "id": cid,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": req_model,
                                        "choices": [{"index": 0, "delta": delta_obj, "finish_reason": None}],
                                    }
                                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                                done_chunk: Dict[str, Any] = {
                                    "id": cid,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                }
                                if ev.get("usage"):
                                    done_chunk["usage"] = ev["usage"]
                                yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
                    except UpstreamError as exc:
                        err_obj = {"error": {"message": str(exc), "type": "upstream_error"}}
                        yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                    except Exception as exc:
                        err_obj = {"error": {"message": str(exc), "type": "agent_error"}}
                        yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(_agent_sse(), media_type="text/event-stream")
            except UpstreamError as exc:
                return JSONResponse(status_code=exc.status_code, content={"error": {"message": str(exc), "type": "upstream_error"}})

        # Standard OpenAI forwarding (with tool schema sanitization & quantized <tool_call> repair)
        caller_had_tools = has_client_tools(payload)
        cur_ctx, allow_llama_extras = _resolve_agent_runtime_hints()
        fwd_payload = sanitize_openai_tools_and_payload(payload, strip_history_thinking=caller_had_tools)
        if caller_had_tools:
            fwd_payload = apply_agent_coding_defaults(
                fwd_payload,
                ctx_size=cur_ctx,
                allow_llama_extras=allow_llama_extras,
            )
        try:
            if not stream:
                raw_resp = upstream.chat_completion(fwd_payload)
                return patch_openai_chat_response(raw_resp, had_tools=caller_had_tools)

            def _openai_sse() -> Iterator[str]:
                try:
                    raw_iter = upstream.stream_chat_completion(fwd_payload)
                    for chunk in wrap_openai_stream_with_tool_repair(raw_iter, had_tools=caller_had_tools):
                        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
                except UpstreamError as exc:
                    err_obj = {"error": {"message": str(exc), "type": "upstream_error"}}
                    yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    err_obj = {"error": {"message": f"Gateway stream error: {exc}", "type": "server_error"}}
                    yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_sse_with_keepalive(request, _openai_sse), media_type="text/event-stream")
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": {"message": str(exc), "type": "upstream_error"}})

    # ========================= OpenAI Responses API (Codex CLI / Desktop) =========================

    @router.post("/v1/responses")
    def openai_responses_api(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        req_model = str(payload.get("model") or "qwen4-35b-a3b")
        stream = bool(payload.get("stream", False))
        custom_tool_names = extract_custom_tool_names(payload.get("tools"))
        cur_ctx, allow_llama_extras = _resolve_agent_runtime_hints()
        chat_req = responses_req_to_chat_req(payload, ctx_size=cur_ctx)
        caller_had_tools = has_client_tools(chat_req)
        if caller_had_tools:
            chat_req = apply_agent_coding_defaults(
                chat_req,
                ctx_size=cur_ctx,
                allow_llama_extras=allow_llama_extras,
            )
        resp_id = f"resp_{uuid.uuid4().hex[:16]}"
        try:
            if not stream:
                raw_resp = upstream.chat_completion(chat_req)
                patched = patch_openai_chat_response(raw_resp, had_tools=caller_had_tools)
                return chat_resp_to_responses_resp(
                    patched,
                    req_model=req_model,
                    resp_id=resp_id,
                    custom_tool_names=custom_tool_names,
                )

            def _responses_sse() -> Iterator[str]:
                created_ts = int(time.time())
                try:
                    raw_iter = upstream.stream_chat_completion(chat_req)
                    repaired_iter = wrap_openai_stream_with_tool_repair(raw_iter, had_tools=caller_had_tools)
                    yield from stream_chat_to_responses_sse(
                        repaired_iter,
                        req_model=req_model,
                        resp_id=resp_id,
                        custom_tool_names=custom_tool_names,
                    )
                except UpstreamError as exc:
                    err_msg = str(exc)
                    failed_resp = {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_ts,
                        "status": "failed",
                        "model": req_model,
                        "output": [],
                        "error": {"code": "upstream_error", "message": err_msg},
                        "incomplete_details": None,
                    }
                    yield f"event: response.failed\ndata: {json.dumps({'type': 'response.failed', 'response': failed_resp}, ensure_ascii=False)}\n\n"
                    err_ev = {"type": "error", "error": {"message": err_msg, "type": "upstream_error"}}
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    err_msg = f"Responses stream internal error: {exc}"
                    failed_resp = {
                        "id": resp_id,
                        "object": "response",
                        "created_at": created_ts,
                        "status": "failed",
                        "model": req_model,
                        "output": [],
                        "error": {"code": "server_error", "message": err_msg},
                        "incomplete_details": None,
                    }
                    yield f"event: response.failed\ndata: {json.dumps({'type': 'response.failed', 'response': failed_resp}, ensure_ascii=False)}\n\n"
                    err_ev = {"type": "error", "error": {"message": err_msg, "type": "server_error"}}
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"

            return StreamingResponse(_sse_with_keepalive(request, _responses_sse), media_type="text/event-stream")
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": {"message": str(exc), "type": "upstream_error"}})

    # ========================= Anthropic Messages API (Claude Code) =========================

    @router.post("/v1/messages")
    def anthropic_messages_api(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        req_model = str(payload.get("model") or "qwen4-35b-a3b")
        stream = bool(payload.get("stream", False))
        cur_ctx, allow_llama_extras = _resolve_agent_runtime_hints()
        chat_req = anthropic_req_to_chat_req(payload)
        caller_had_tools = has_client_tools(chat_req)
        if caller_had_tools:
            chat_req = apply_agent_coding_defaults(
                chat_req,
                ctx_size=cur_ctx,
                allow_llama_extras=allow_llama_extras,
            )
        msg_id = f"msg_{uuid.uuid4().hex[:16]}"
        try:
            if not stream:
                raw_resp = upstream.chat_completion(chat_req)
                patched = patch_openai_chat_response(raw_resp, had_tools=caller_had_tools)
                return chat_resp_to_anthropic_resp(patched, req_model=req_model, msg_id=msg_id)

            def _anthropic_sse() -> Iterator[str]:
                try:
                    raw_iter = upstream.stream_chat_completion(chat_req)
                    repaired_iter = wrap_openai_stream_with_tool_repair(raw_iter, had_tools=caller_had_tools)
                    yield from stream_chat_to_anthropic_sse(repaired_iter, req_model=req_model, msg_id=msg_id)
                except UpstreamError as exc:
                    err_ev = {"type": "error", "error": {"type": "api_error", "message": str(exc)}}
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    err_ev = {"type": "error", "error": {"type": "api_error", "message": f"Anthropic stream error: {exc}"}}
                    yield f"event: error\ndata: {json.dumps(err_ev, ensure_ascii=False)}\n\n"

            return StreamingResponse(_sse_with_keepalive(request, _anthropic_sse), media_type="text/event-stream")
        except UpstreamError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content={"type": "error", "error": {"type": "api_error", "message": str(exc)}},
            )

    @router.post("/v1/messages/count_tokens")
    def anthropic_count_tokens_api(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        return {"input_tokens": estimate_anthropic_tokens(payload)}

    @router.post("/v1/completions")
    def openai_legacy_completions(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Request body must be a JSON object")
        prompt = payload.get("prompt", "")
        if isinstance(prompt, list):
            prompt = "\n".join(str(x) for x in prompt)
        stream = bool(payload.get("stream", False))
        req_model = str(payload.get("model") or "qwen4-35b-a3b")
        chat_payload = {
            "model": req_model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": _safe_float(payload.get("temperature"), 0.7, lo=0.0, hi=2.0, field="temperature"),
            "max_tokens": _safe_positive_int(payload.get("max_tokens"), 512, field="max_tokens"),
            "stream": stream,
        }
        if payload.get("stop") is not None:
            chat_payload["stop"] = payload["stop"]

        if stream:
            def _cmpl_sse() -> Iterator[str]:
                cid = f"cmpl-{uuid.uuid4().hex[:12]}"
                created = int(time.time())
                try:
                    for chunk in upstream.stream_chat_completion(chat_payload):
                        choice = (chunk.get("choices") or [{}])[0]
                        delta = choice.get("delta") if isinstance(choice, dict) else {}
                        piece = str((delta or {}).get("content") or "")
                        finish = choice.get("finish_reason") if isinstance(choice, dict) else None
                        if piece or finish:
                            frame = {
                                "id": cid,
                                "object": "text_completion",
                                "created": created,
                                "model": str(chunk.get("model") or req_model),
                                "choices": [{"text": piece, "index": 0, "finish_reason": finish}],
                            }
                            yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"
                except UpstreamError as exc:
                    err_obj = {"error": {"message": str(exc), "type": "upstream_error"}}
                    yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                except Exception as exc:
                    err_obj = {"error": {"message": f"Completion stream error: {exc}", "type": "server_error"}}
                    yield f"data: {json.dumps(err_obj, ensure_ascii=False)}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(_cmpl_sse(), media_type="text/event-stream")

        try:
            res = upstream.chat_completion(chat_payload)
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": {"message": str(exc), "type": "upstream_error"}})
        choice = (res.get("choices") or [{}])[0]
        txt = str(((choice.get("message") if isinstance(choice, dict) else {}) or {}).get("content") or "")
        return {
            "id": f"cmpl-{uuid.uuid4().hex[:12]}",
            "object": "text_completion",
            "created": int(time.time()),
            "model": str(res.get("model") or chat_payload["model"]),
            "choices": [{"text": txt, "index": 0, "finish_reason": choice.get("finish_reason") or "stop"}],
            "usage": res.get("usage") or {},
        }

    @router.post("/v1/embeddings")
    def openai_embeddings(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        try:
            return upstream.create_embeddings(payload)
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": {"message": str(exc), "type": "upstream_error"}})

    # ========================= Ollama Standard Endpoints =========================

    @router.get("/api/version")
    def ollama_version():
        return {"version": "0.6.0-colab-qwen4-studio"}

    @router.get("/api/tags")
    def ollama_tags():
        st = runtime_mgr.get_public_status()
        quant = str(st.get("quant") or "UD-IQ2_XXS")
        now_iso = _utc_iso()
        return {
            "models": [
                {
                    "name": "qwen4-35b-a3b:latest",
                    "model": "qwen4-35b-a3b:latest",
                    "modified_at": now_iso,
                    "size": 11_800_000_000,
                    "digest": "sha256:qwen435ba3bgguf",
                    "details": {
                        "parent_model": "",
                        "format": "gguf",
                        "family": "qwen4moe",
                        "families": ["qwen4moe"],
                        "parameter_size": "35B-A3B",
                        "quantization_level": quant,
                    },
                },
                {
                    "name": "qwen4-35b-a3b:agent",
                    "model": "qwen4-35b-a3b:agent",
                    "modified_at": now_iso,
                    "size": 11_800_000_000,
                    "digest": "sha256:qwen435ba3bagent",
                    "details": {
                        "parent_model": "qwen4-35b-a3b:latest",
                        "format": "gguf",
                        "family": "qwen4moe",
                        "families": ["qwen4moe"],
                        "parameter_size": "35B-A3B",
                        "quantization_level": quant,
                    },
                },
            ]
        }

    @router.post("/api/show")
    def ollama_show(payload: Dict[str, Any]):
        st = runtime_mgr.get_public_status()
        model_name = str((payload or {}).get("name") or (payload or {}).get("model") or "qwen4-35b-a3b:latest")
        caps = ["completion", "tools"]
        if st.get("enable_vision", True):
            caps.append("vision")
        return {
            "modelfile": f"FROM {model_name}\nPARAMETER num_ctx {st.get('ctx_size', 8192)}",
            "parameters": f"num_ctx {st.get('ctx_size', 8192)}",
            "template": "{{ .Prompt }}",
            "details": {
                "format": "gguf",
                "family": "qwen4moe",
                "parameter_size": "35B-A3B",
                "quantization_level": str(st.get("quant") or "UD-IQ2_XXS"),
            },
            "capabilities": caps,
            "model_info": {
                "general.architecture": "qwen4moe",
                "qwen4moe.context_length": int(st.get("ctx_size") or 8192),
            },
        }

    @router.get("/api/ps")
    def ollama_ps():
        st = runtime_mgr.get_public_status()
        if not st.get("ready"):
            return {"models": []}
        vram_bytes = int(st.get("vram_used_mb") or 11035) * 1024 * 1024
        return {
            "models": [
                {
                    "name": "qwen4-35b-a3b:latest",
                    "model": "qwen4-35b-a3b:latest",
                    "size": vram_bytes,
                    "size_vram": vram_bytes,
                    "digest": "sha256:qwen435ba3bgguf",
                    "details": {
                        "format": "gguf",
                        "family": "qwen4moe",
                        "parameter_size": "35B-A3B",
                        "quantization_level": str(st.get("quant") or "UD-IQ2_XXS"),
                    },
                    "expires_at": _utc_iso(),
                }
            ]
        }

    @router.post("/api/chat")
    def ollama_chat(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Body must be JSON object")
        req_model = str(payload.get("model") or "qwen4-35b-a3b:latest")
        raw_msgs = payload.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            raise HTTPException(status_code=400, detail="messages must be a non-empty array")
        stream = bool(payload.get("stream", True))
        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
        openai_msgs = _convert_ollama_messages(raw_msgs)

        # Agent mode via qwen4-35b-a3b:agent (unless external caller supplies its own client tools)
        if _is_agent_request(req_model, request, payload):
            agent_temp = _safe_float(options.get("temperature"), 0.4, lo=0.0, hi=2.0, field="options.temperature")
            agent_max_tok = _safe_positive_int(options.get("num_predict"), 1536, field="options.num_predict")
            base_model = str(runtime_mgr.get_public_status().get("model") or "qwen4-35b-a3b")
            if not stream:
                try:
                    res = agent_engine.run_sync(
                        messages=openai_msgs,
                        temperature=agent_temp,
                        max_tokens=agent_max_tok,
                        model=base_model,
                    )
                except UpstreamError as exc:
                    return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})
                return {
                    "model": req_model,
                    "created_at": _utc_iso(),
                    "message": {"role": "assistant", "content": res.get("answer", "")},
                    "done": True,
                    "done_reason": "stop",
                }

            def _ollama_agent_ndjson() -> Iterator[str]:
                try:
                    for ev in agent_engine.run_stream(
                        messages=openai_msgs,
                        temperature=agent_temp,
                        max_tokens=agent_max_tok,
                        model=base_model,
                    ):
                        etype = ev.get("type")
                        if etype == "tool_call":
                            note = f"\n> 🛠️ 调用工具 `{ev.get('name')}`: `{json.dumps(ev.get('arguments', {}), ensure_ascii=False)}`\n"
                            yield json.dumps({
                                "model": req_model,
                                "created_at": _utc_iso(),
                                "message": {"role": "assistant", "content": note},
                                "done": False,
                            }, ensure_ascii=False) + "\n"
                        elif etype == "final_answer":
                            ans = str(ev.get("content") or "")
                            for idx in range(0, len(ans), 32):
                                yield json.dumps({
                                    "model": req_model,
                                    "created_at": _utc_iso(),
                                    "message": {"role": "assistant", "content": ans[idx:idx + 32]},
                                    "done": False,
                                }, ensure_ascii=False) + "\n"
                            yield json.dumps({
                                "model": req_model,
                                "created_at": _utc_iso(),
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                            }, ensure_ascii=False) + "\n"
                except UpstreamError as exc:
                    yield json.dumps({"error": str(exc), "done": True}, ensure_ascii=False) + "\n"
                except Exception as exc:
                    yield json.dumps({"error": str(exc), "done": True}, ensure_ascii=False) + "\n"

            return StreamingResponse(_ollama_agent_ndjson(), media_type="application/x-ndjson")

        oai_payload: Dict[str, Any] = {
            "model": str(runtime_mgr.get_public_status().get("model") or "qwen4-35b-a3b"),
            "messages": openai_msgs,
            "temperature": _safe_float(options.get("temperature"), 0.7, lo=0.0, hi=2.0, field="options.temperature"),
            "max_tokens": _safe_positive_int(options.get("num_predict"), 2048, field="options.num_predict"),
        }
        if options.get("top_p") is not None:
            oai_payload["top_p"] = _safe_float(options.get("top_p"), 0.95, lo=0.0, hi=1.0, field="options.top_p")
        if options.get("stop") is not None:
            oai_payload["stop"] = options["stop"]
        if payload.get("format") == "json":
            oai_payload["response_format"] = {"type": "json_object"}
        caller_had_tools = has_client_tools(payload)
        if payload.get("tools"):
            oai_payload["tools"] = payload["tools"]
        if caller_had_tools:
            oai_payload = sanitize_openai_tools_and_payload(oai_payload, strip_history_thinking=True)

        try:
            if not stream:
                res = upstream.chat_completion(oai_payload)
                res = patch_openai_chat_response(res, had_tools=caller_had_tools)
                choice = (res.get("choices") or [{}])[0]
                msg = choice.get("message") if isinstance(choice, dict) else {}
                out_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": str((msg or {}).get("content") or ""),
                }
                oll_tool_calls = _convert_openai_tool_calls_to_ollama((msg or {}).get("tool_calls"))
                if oll_tool_calls:
                    out_msg["tool_calls"] = oll_tool_calls
                return {
                    "model": req_model,
                    "created_at": _utc_iso(),
                    "message": out_msg,
                    "done": True,
                    "done_reason": choice.get("finish_reason") or "stop",
                }

            def _ollama_chat_ndjson() -> Iterator[str]:
                tool_call_acc: Dict[int, Dict[str, Any]] = {}
                last_finish_reason = "stop"
                try:
                    raw_iter = upstream.stream_chat_completion(oai_payload)
                    for chunk in wrap_openai_stream_with_tool_repair(raw_iter, had_tools=caller_had_tools):
                        choice = (chunk.get("choices") or [{}])[0]
                        if isinstance(choice, dict) and choice.get("finish_reason"):
                            last_finish_reason = str(choice["finish_reason"])
                        delta = choice.get("delta") if isinstance(choice, dict) else {}
                        piece = str((delta or {}).get("content") or "")
                        if piece:
                            yield json.dumps({
                                "model": req_model,
                                "created_at": _utc_iso(),
                                "message": {"role": "assistant", "content": piece},
                                "done": False,
                            }, ensure_ascii=False) + "\n"

                        raw_tcs = (delta or {}).get("tool_calls")
                        if isinstance(raw_tcs, list):
                            for pos, tc in enumerate(raw_tcs):
                                if not isinstance(tc, dict):
                                    continue
                                raw_idx = tc.get("index")
                                idx = raw_idx if (isinstance(raw_idx, int) and not isinstance(raw_idx, bool)) else pos
                                slot = tool_call_acc.setdefault(
                                    idx,
                                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                                )
                                if tc.get("id"):
                                    slot["id"] = str(tc["id"])
                                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                                raw_name = fn.get("name")
                                if isinstance(raw_name, str) and raw_name:
                                    existing_name = slot["function"]["name"]
                                    if not existing_name:
                                        slot["function"]["name"] = raw_name
                                    elif raw_name == existing_name:
                                        pass
                                    elif raw_name.startswith(existing_name):
                                        slot["function"]["name"] = raw_name
                                    else:
                                        slot["function"]["name"] = existing_name + raw_name
                                arg_piece = fn.get("arguments")
                                if isinstance(arg_piece, str):
                                    if isinstance(slot["function"]["arguments"], str):
                                        slot["function"]["arguments"] += arg_piece
                                    elif arg_piece:
                                        slot["function"]["arguments"] = arg_piece
                                elif isinstance(arg_piece, dict):
                                    slot["function"]["arguments"] = arg_piece

                    if tool_call_acc:
                        assembled = [tool_call_acc[k] for k in sorted(tool_call_acc.keys())]
                        oll_tcs = _convert_openai_tool_calls_to_ollama(assembled)
                        if oll_tcs:
                            yield json.dumps({
                                "model": req_model,
                                "created_at": _utc_iso(),
                                "message": {"role": "assistant", "content": "", "tool_calls": oll_tcs},
                                "done": False,
                            }, ensure_ascii=False) + "\n"

                    yield json.dumps({
                        "model": req_model,
                        "created_at": _utc_iso(),
                        "message": {"role": "assistant", "content": ""},
                        "done": True,
                        "done_reason": last_finish_reason or "stop",
                    }, ensure_ascii=False) + "\n"
                except UpstreamError as exc:
                    yield json.dumps({"error": str(exc), "done": True}, ensure_ascii=False) + "\n"
                except Exception as exc:
                    yield json.dumps({"error": f"Ollama stream error: {exc}", "done": True}, ensure_ascii=False) + "\n"

            return StreamingResponse(_ollama_chat_ndjson(), media_type="application/x-ndjson")
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})

    @router.post("/api/generate")
    def ollama_generate(payload: Dict[str, Any], request: Request):
        _check_gateway_auth(request, cfg)
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Body must be JSON object")
        req_model = str(payload.get("model") or "qwen4-35b-a3b:latest")
        prompt = str(payload.get("prompt") or "")
        system = str(payload.get("system") or "")
        stream = bool(payload.get("stream", True))
        options = payload.get("options") if isinstance(payload.get("options"), dict) else {}

        raw_msgs: List[Dict[str, Any]] = []
        if system:
            raw_msgs.append({"role": "system", "content": system})
        user_msg: Dict[str, Any] = {"role": "user", "content": prompt}
        if isinstance(payload.get("images"), list) and payload["images"]:
            user_msg["images"] = payload["images"]
        raw_msgs.append(user_msg)

        oai_payload: Dict[str, Any] = {
            "model": str(runtime_mgr.get_public_status().get("model") or "qwen4-35b-a3b"),
            "messages": _convert_ollama_messages(raw_msgs),
            "temperature": _safe_float(options.get("temperature"), 0.7, lo=0.0, hi=2.0, field="options.temperature"),
            "max_tokens": _safe_positive_int(options.get("num_predict"), 2048, field="options.num_predict"),
        }
        if options.get("top_p") is not None:
            oai_payload["top_p"] = _safe_float(options.get("top_p"), 0.95, lo=0.0, hi=1.0, field="options.top_p")
        if options.get("stop") is not None:
            oai_payload["stop"] = options["stop"]
        if payload.get("format") == "json":
            oai_payload["response_format"] = {"type": "json_object"}

        try:
            if not stream:
                res = upstream.chat_completion(oai_payload)
                choice = (res.get("choices") or [{}])[0]
                msg = choice.get("message") if isinstance(choice, dict) else {}
                return {
                    "model": req_model,
                    "created_at": _utc_iso(),
                    "response": str((msg or {}).get("content") or ""),
                    "done": True,
                    "done_reason": choice.get("finish_reason") or "stop",
                }

            def _ollama_gen_ndjson() -> Iterator[str]:
                try:
                    for chunk in upstream.stream_chat_completion(oai_payload):
                        choice = (chunk.get("choices") or [{}])[0]
                        delta = choice.get("delta") if isinstance(choice, dict) else {}
                        piece = str((delta or {}).get("content") or "")
                        if piece:
                            yield json.dumps({
                                "model": req_model,
                                "created_at": _utc_iso(),
                                "response": piece,
                                "done": False,
                            }, ensure_ascii=False) + "\n"
                    yield json.dumps({
                        "model": req_model,
                        "created_at": _utc_iso(),
                        "response": "",
                        "done": True,
                        "done_reason": "stop",
                    }, ensure_ascii=False) + "\n"
                except UpstreamError as exc:
                    yield json.dumps({"error": str(exc), "done": True}, ensure_ascii=False) + "\n"
                except Exception as exc:
                    yield json.dumps({"error": f"Ollama stream error: {exc}", "done": True}, ensure_ascii=False) + "\n"

            return StreamingResponse(_ollama_gen_ndjson(), media_type="application/x-ndjson")
        except UpstreamError as exc:
            return JSONResponse(status_code=exc.status_code, content={"error": str(exc)})

    return router

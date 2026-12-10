"""Unified upstream inference client supporting Direct HTTP, Cloudflared Tunnel, and Colab Kernel Relay."""

from __future__ import annotations

import base64
import contextlib
import json
import time
import uuid
from typing import Any, Dict, Iterator, List

import httpx

try:
    from .bridge_adapter import BridgeAdapterError, _is_transient_network_ssl
    from .storage_utils import create_safe_httpx_client
except (ImportError, ValueError):
    from core.bridge_adapter import BridgeAdapterError, _is_transient_network_ssl  # type: ignore
    from core.storage_utils import create_safe_httpx_client  # type: ignore


class UpstreamError(RuntimeError):
    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = int(status_code)


def normalize_base_url(url: str) -> str:
    cleaned = (url or "").strip().rstrip("/")
    if cleaned.endswith("/v1"):
        cleaned = cleaned[:-3]
    return cleaned


def _clean_upstream_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Drop optional keys with explicit None values before forwarding to strict OpenAI/llama-server upstreams."""
    return {k: v for k, v in payload.items() if v is not None}


def _build_resumable_kernel_relay_code(
    *,
    req_id: str,
    since_seq: int,
    port: int,
    path: str,
    req_b64: str,
    api_key: str = "",
    relay_dir: str = "/tmp",
) -> str:
    """Build remote Colab Python script with detached background SSE buffer + cursor-based tail resume."""
    safe_req_id = "".join(ch for ch in str(req_id) if ch.isalnum() or ch in ("_", "-")) or "req"
    worker_src = (
        "import base64, json, os, urllib.request, urllib.error\n"
        f"_out_path = os.path.join({relay_dir!r}, f'q4_relay_{safe_req_id}.jsonl')\n"
        f"_body = base64.b64decode({req_b64!r})\n"
        f"_req = urllib.request.Request('http://127.0.0.1:{int(port)}{path}', data=_body, method='POST')\n"
        "_req.add_header('Content-Type', 'application/json')\n"
        + (f"_req.add_header('Authorization', 'Bearer ' + {api_key!r})\n" if api_key else "")
        + "_seq = 0\n"
        "_wrote_done = False\n"
        "with open(_out_path, 'a', encoding='utf-8') as _fh:\n"
        "    try:\n"
        "        with urllib.request.urlopen(_req, timeout=240) as _r:\n"
        "            for _raw_ln in _r:\n"
        "                _txt = _raw_ln.decode('utf-8', errors='replace').strip()\n"
        "                if not _txt.startswith('data:'):\n"
        "                    continue\n"
        "                _d = _txt[5:].strip()\n"
        "                if _d == '[DONE]':\n"
        "                    _fh.write(f'__QWEN4_SSEQ_DONE__{_seq}__\\n')\n"
        "                    _fh.flush()\n"
        "                    _wrote_done = True\n"
        "                    break\n"
        "                if _d:\n"
        "                    _fh.write(f'__QWEN4_SSEQ__{_seq}__{_d}\\n')\n"
        "                    _fh.flush()\n"
        "                    _seq += 1\n"
        "        if not _wrote_done:\n"
        "            _fh.write(f'__QWEN4_SSEQ_DONE__{_seq}__\\n')\n"
        "            _fh.flush()\n"
        "    except urllib.error.HTTPError as _e:\n"
        "        _eb = _e.read().decode('utf-8', errors='replace')\n"
        "        _fh.write(f'__QWEN4_SSEQ_ERR__{_seq}__' + json.dumps({'status': _e.code, 'body': _eb}, ensure_ascii=False) + '\\n')\n"
        "        _fh.flush()\n"
        "    except Exception as _e:\n"
        "        _fh.write(f'__QWEN4_SSEQ_ERR__{_seq}__' + json.dumps({'status': 502, 'body': str(_e)}, ensure_ascii=False) + '\\n')\n"
        "        _fh.flush()\n"
    )
    return (
        "import json, os, subprocess, sys, time\n"
        f"_relay_dir = {relay_dir!r}\n"
        f"_since_seq = {int(since_seq)}\n"
        f"_out_path = os.path.join(_relay_dir, f'q4_relay_{safe_req_id}.jsonl')\n"
        f"_flag_path = os.path.join(_relay_dir, f'q4_relay_{safe_req_id}.started')\n"
        "if _since_seq > 0 and not os.path.exists(_out_path):\n"
        "    print('__QWEN4_SSEQ_ERR__0__' + json.dumps({'status': 502, 'body': 'Relay buffer missing or expired on resume'}, ensure_ascii=False), flush=True)\n"
        "    sys.exit(0)\n"
        "if _since_seq == 0:\n"
        "    try:\n"
        "        _now = time.time()\n"
        "        for _fn in os.listdir(_relay_dir):\n"
        "            if _fn.startswith('q4_relay_') and (_fn.endswith('.jsonl') or _fn.endswith('.started')):\n"
        "                _fp = os.path.join(_relay_dir, _fn)\n"
        "                try:\n"
        "                    if _now - os.path.getmtime(_fp) > 1800:\n"
        "                        os.remove(_fp)\n"
        "                except Exception:\n"
        "                    pass\n"
        "    except Exception:\n"
        "        pass\n"
        "    _claimed = False\n"
        "    try:\n"
        "        _fd = os.open(_flag_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)\n"
        "        os.close(_fd)\n"
        "        _claimed = True\n"
        "    except FileExistsError:\n"
        "        _claimed = False\n"
        "    if _claimed:\n"
        "        open(_out_path, 'a', encoding='utf-8').close()\n"
        f"        _wcode = {worker_src!r}\n"
        "        _kw = {'stdin': subprocess.DEVNULL, 'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL, 'start_new_session': True}\n"
        "        if sys.platform == 'win32':\n"
        "            _kw['creationflags'] = 0x08000000\n"
        "        subprocess.Popen([sys.executable, '-c', _wcode], **_kw)\n"
        "_deadline = time.monotonic() + 250.0\n"
        "while not os.path.exists(_out_path) and time.monotonic() < _deadline:\n"
        "    time.sleep(0.02)\n"
        "if not os.path.exists(_out_path):\n"
        "    print('__QWEN4_SSEQ_TIMEOUT__', flush=True)\n"
        "    sys.exit(0)\n"
        "with open(_out_path, 'rb') as _rf:\n"
        "    _finished = False\n"
        "    while time.monotonic() < _deadline:\n"
        "        _pos = _rf.tell()\n"
        "        _raw = _rf.readline()\n"
        "        if not _raw or not _raw.endswith(b'\\n'):\n"
        "            _rf.seek(_pos)\n"
        "            time.sleep(0.02)\n"
        "            continue\n"
        "        _s = _raw.decode('utf-8', errors='replace').strip()\n"
        "        if not _s:\n"
        "            continue\n"
        "        if _s.startswith('__QWEN4_SSEQ_DONE__') or _s.startswith('__QWEN4_SSEQ_ERR__'):\n"
        "            print(_s, flush=True)\n"
        "            _finished = True\n"
        "            break\n"
        "        if _s.startswith('__QWEN4_SSEQ__'):\n"
        "            _rest = _s[len('__QWEN4_SSEQ__'):]\n"
        "            _sep = _rest.find('__')\n"
        "            if _sep > 0:\n"
        "                try:\n"
        "                    _sq = int(_rest[:_sep])\n"
        "                except Exception:\n"
        "                    _sq = _since_seq\n"
        "                if _sq >= _since_seq:\n"
        "                    print(_s, flush=True)\n"
        "    if not _finished:\n"
        "        print('__QWEN4_SSEQ_TIMEOUT__', flush=True)\n"
    )


class UpstreamInferenceClient:
    """Routes OpenAI-style chat/completion/embedding calls to the active Qwen4 backend."""

    def __init__(self, runtime_mgr: Any, http_proxy: str = "") -> None:
        self.runtime_mgr = runtime_mgr
        self.http_proxy = (http_proxy or "").strip()

    def _new_client(self, timeout: float = 180.0) -> httpx.Client:
        return create_safe_httpx_client(
            http_proxy=self.http_proxy,
            timeout=httpx.Timeout(timeout, connect=15.0),
            follow_redirects=True,
        )

    def _resolve_target(self) -> Dict[str, Any]:
        target = self.runtime_mgr.get_active_upstream()
        if not target or not target.get("ready"):
            raise UpstreamError(
                "尚未连接可用的 Qwen4 推理后端。请先在「算力与部署」页启动 Colab 运行时或连接外部/本地端点。",
                status_code=503,
            )
        return target

    def _build_headers(self, api_key: str) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def probe_http_endpoint(self, base_url: str, api_key: str = "") -> Dict[str, Any]:
        root = normalize_base_url(base_url)
        if not root:
            return {"ok": False, "error": "URL 不能为空"}
        headers = self._build_headers(api_key)
        models: List[str] = []
        health_ok = False
        err_msg = ""
        try:
            with self._new_client(timeout=12.0) as cli:
                try:
                    r_h = cli.get(f"{root}/health", headers=headers)
                    if r_h.status_code == 200:
                        health_ok = True
                except Exception:
                    pass
                r_m = cli.get(f"{root}/v1/models", headers=headers)
                if r_m.status_code == 200:
                    data = r_m.json()
                    if isinstance(data, dict) and isinstance(data.get("data"), list):
                        models = [str(m.get("id") or "") for m in data["data"] if isinstance(m, dict) and m.get("id")]
                    health_ok = True
                else:
                    err_msg = f"/v1/models 返回 HTTP {r_m.status_code}"
        except Exception as exc:
            return {"ok": False, "error": f"连接失败: {exc}", "models": []}
        return {
            "ok": health_ok,
            "base_url": root,
            "models": models,
            "error": "" if health_ok else (err_msg or "无法识别为 OpenAI / llama-server 端点"),
        }

    def list_upstream_models(self) -> List[str]:
        target = self.runtime_mgr.get_active_upstream()
        if not target or not target.get("ready"):
            return []
        default_model = str(target.get("model") or "qwen4-35b-a3b")
        if target.get("transport") == "kernel_relay":
            return [default_model]
        base_url = normalize_base_url(str(target.get("base_url") or ""))
        if not base_url:
            return [default_model]
        probe = self.probe_http_endpoint(base_url, str(target.get("api_key") or ""))
        return probe.get("models") or [default_model]

    def _relay_via_colab_kernel(self, target: Dict[str, Any], path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        adapter = self.runtime_mgr.adapter
        account = str(target.get("account") or "")
        session_name = str(target.get("session_name") or "")
        port = int(target.get("llama_port") or 8081)
        api_key = str(target.get("api_key") or "")
        req_b64 = base64.b64encode(json.dumps(payload, ensure_ascii=False).encode("utf-8")).decode("ascii")
        code = (
            "import base64, json, urllib.request, urllib.error\n"
            f"_body = base64.b64decode({req_b64!r})\n"
            f"_req = urllib.request.Request('http://127.0.0.1:{port}{path}', data=_body, method='POST')\n"
            "_req.add_header('Content-Type', 'application/json')\n"
            + (f"_req.add_header('Authorization', 'Bearer ' + {api_key!r})\n" if api_key else "")
            + "try:\n"
            "    with urllib.request.urlopen(_req, timeout=240) as _r:\n"
            "        _raw = _r.read().decode('utf-8', errors='replace')\n"
            "        print('__QWEN4_RELAY_OK__' + base64.b64encode(_raw.encode('utf-8')).decode('ascii'))\n"
            "except urllib.error.HTTPError as _e:\n"
            "    _eb = _e.read().decode('utf-8', errors='replace')\n"
            "    print('__QWEN4_RELAY_ERR__' + json.dumps({'status': _e.code, 'body': _eb}, ensure_ascii=False))\n"
        )
        busy_ctx = getattr(self.runtime_mgr, "relay_busy", contextlib.nullcontext)
        with busy_ctx():
            res = adapter.exec_code(
                code=code,
                account=account,
                session_name=session_name,
                timeout_sec=260.0,
                auto_create=False,
            )
        stdout = str(res.get("stdout") or "")
        for line in stdout.splitlines():
            if line.startswith("__QWEN4_RELAY_OK__"):
                b64_part = line[len("__QWEN4_RELAY_OK__"):].strip()
                return json.loads(base64.b64decode(b64_part).decode("utf-8"))
            if line.startswith("__QWEN4_RELAY_ERR__"):
                err_info = json.loads(line[len("__QWEN4_RELAY_ERR__"):].strip())
                raise UpstreamError(
                    f"Colab 内核中继返回错误: {err_info.get('body', '')}",
                    status_code=int(err_info.get("status") or 502),
                )
        raise UpstreamError(f"Colab 内核中继未收到有效响应: {stdout[-400:]}", status_code=502)

    def _stream_via_colab_kernel(
        self,
        target: Dict[str, Any],
        path: str,
        payload: Dict[str, Any],
    ) -> Iterator[Dict[str, Any]]:
        adapter = self.runtime_mgr.adapter
        account = str(target.get("account") or "")
        session_name = str(target.get("session_name") or "")
        port = int(target.get("llama_port") or 8081)
        api_key = str(target.get("api_key") or "")
        stream_body = dict(payload)
        stream_body["stream"] = True
        if "stream_options" not in stream_body:
            stream_body["stream_options"] = {"include_usage": True}
        req_b64 = base64.b64encode(json.dumps(stream_body, ensure_ascii=False).encode("utf-8")).decode("ascii")
        req_id = uuid.uuid4().hex[:12]
        cursor = 0
        resume_delays = (0.8, 1.8, 3.0)
        busy_ctx = getattr(self.runtime_mgr, "relay_busy", contextlib.nullcontext)
        yielded_any = False

        def _parse_relay_line(ln: str) -> tuple[str, Any]:
            if ln == "__QWEN4_SSE_DONE__" or ln.startswith("__QWEN4_SSEQ_DONE__"):
                return ("done", None)
            if ln.startswith("__QWEN4_SSEQ_TIMEOUT__"):
                return ("timeout", None)
            if ln.startswith("__QWEN4_SSEQ_ERR__") or ln.startswith("__QWEN4_RELAY_ERR__"):
                if ln.startswith("__QWEN4_SSEQ_ERR__"):
                    rest = ln[len("__QWEN4_SSEQ_ERR__"):]
                    sep = rest.find("__")
                    raw_err = rest[sep + 2:] if sep >= 0 else rest
                else:
                    raw_err = ln[len("__QWEN4_RELAY_ERR__"):]
                try:
                    err_info = json.loads(raw_err.strip())
                    return ("err", err_info if isinstance(err_info, dict) else {"status": 502, "body": str(err_info)})
                except json.JSONDecodeError:
                    return ("err", {"status": 502, "body": raw_err.strip()})
            if ln.startswith("__QWEN4_SSEQ__"):
                rest = ln[len("__QWEN4_SSEQ__"):]
                sep = rest.find("__")
                if sep > 0:
                    try:
                        seq = int(rest[:sep])
                    except ValueError:
                        return ("ignore", None)
                    return ("sseq", (seq, rest[sep + 2:].strip()))
            if ln.startswith("__QWEN4_SSE__"):
                return ("sse", ln[len("__QWEN4_SSE__"):].strip())
            return ("ignore", None)

        def _decode_chunk(raw_json: str) -> Optional[Dict[str, Any]]:
            try:
                obj = json.loads(raw_json)
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None

        try:
            with busy_ctx():
                for resume_attempt in range(len(resume_delays) + 1):
                    code = _build_resumable_kernel_relay_code(
                        req_id=req_id,
                        since_seq=cursor,
                        port=port,
                        path=path,
                        req_b64=req_b64,
                        api_key=api_key,
                    )
                    buf = ""
                    saw_sseq = False
                    saw_legacy_sse = False
                    saw_done = False
                    saw_timeout = False
                    try:
                        for fragment in adapter.exec_code_stream(
                            code=code,
                            account=account,
                            session_name=session_name,
                            timeout_sec=260.0,
                        ):
                            buf += str(fragment or "")
                            while "\n" in buf:
                                line, buf = buf.split("\n", 1)
                                ln = line.strip()
                                if not ln:
                                    continue
                                kind, val = _parse_relay_line(ln)
                                if kind == "done":
                                    saw_done = True
                                    return
                                if kind == "timeout":
                                    saw_timeout = True
                                    break
                                if kind == "err":
                                    raise UpstreamError(
                                        f"Colab 内核流式中继返回错误: {val.get('body', '')}",
                                        status_code=int(val.get("status") or 502),
                                    )
                                if kind == "sseq":
                                    saw_sseq = True
                                    seq, raw_json = val
                                    if seq >= cursor:
                                        chunk = _decode_chunk(raw_json)
                                        if chunk is not None:
                                            cursor = seq + 1
                                            yielded_any = True
                                            yield chunk
                                elif kind == "sse":
                                    saw_legacy_sse = True
                                    chunk = _decode_chunk(val)
                                    if chunk is not None:
                                        cursor += 1
                                        yielded_any = True
                                        yield chunk
                            if saw_timeout:
                                break
                        tail = buf.strip()
                        if tail and not saw_timeout:
                            kind, val = _parse_relay_line(tail)
                            if kind == "done":
                                saw_done = True
                                return
                            if kind == "timeout":
                                saw_timeout = True
                            elif kind == "err":
                                raise UpstreamError(
                                    f"Colab 内核流式中继返回错误: {val.get('body', '')}",
                                    status_code=int(val.get("status") or 502),
                                )
                            elif kind == "sseq":
                                saw_sseq = True
                                seq, raw_json = val
                                if seq >= cursor:
                                    chunk = _decode_chunk(raw_json)
                                    if chunk is not None:
                                        cursor = seq + 1
                                        yielded_any = True
                                        yield chunk
                            elif kind == "sse":
                                saw_legacy_sse = True
                                chunk = _decode_chunk(val)
                                if chunk is not None:
                                    cursor += 1
                                    yielded_any = True
                                    yield chunk
                        if saw_done or (not saw_timeout and saw_legacy_sse):
                            return
                        if resume_attempt < len(resume_delays):
                            time.sleep(resume_delays[resume_attempt])
                            continue
                        raise UpstreamError(
                            "Colab 内核流式中继超时或未收到完整结束标记",
                            status_code=504 if saw_timeout else 502,
                        )
                    except UpstreamError:
                        raise
                    except BridgeAdapterError as exc:
                        can_resume = resume_attempt < len(resume_delays) and (
                            exc.code in {"BRIDGE_STREAM_EOF", "BRIDGE_STREAM_INIT_ERROR", "BRIDGE_STREAM_IO"}
                            or _is_transient_network_ssl(str(exc))
                        )
                        if can_resume:
                            time.sleep(resume_delays[resume_attempt])
                            continue
                        raise
        except UpstreamError:
            raise
        except Exception as exc:
            if not yielded_any:
                raise UpstreamError(f"Colab 内核流式中继失败: {exc}", status_code=502) from exc
            raise UpstreamError(f"Colab 内核流式传输中断: {exc}", status_code=502) from exc

    def chat_completion(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = self._resolve_target()
        self.runtime_mgr.mark_activity()
        body = _clean_upstream_payload(payload)
        body["stream"] = False
        if not body.get("model"):
            body["model"] = str(target.get("model") or "qwen4-35b-a3b")
        elif target.get("upstream_model_override"):
            body["model"] = str(target["upstream_model_override"])

        if target.get("transport") == "kernel_relay":
            return self._relay_via_colab_kernel(target, "/v1/chat/completions", body)

        base_url = normalize_base_url(str(target.get("base_url") or ""))
        headers = self._build_headers(str(target.get("api_key") or ""))
        try:
            with self._new_client(timeout=240.0) as cli:
                resp = cli.post(f"{base_url}/v1/chat/completions", headers=headers, json=body)
                if resp.status_code >= 400:
                    raise UpstreamError(f"上游返回 HTTP {resp.status_code}: {resp.text[:500]}", status_code=resp.status_code)
                return resp.json()
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(f"请求上游推理服务失败: {exc}", status_code=502) from exc

    def stream_chat_completion(self, payload: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
        """Yield parsed OpenAI SSE chunk dicts from the active backend."""
        target = self._resolve_target()
        self.runtime_mgr.mark_activity()
        body = _clean_upstream_payload(payload)
        if not body.get("model"):
            body["model"] = str(target.get("model") or "qwen4-35b-a3b")
        elif target.get("upstream_model_override"):
            body["model"] = str(target["upstream_model_override"])

        if target.get("transport") == "kernel_relay":
            if callable(getattr(self.runtime_mgr.adapter, "exec_code_stream", None)):
                yield from self._stream_via_colab_kernel(target, "/v1/chat/completions", body)
                return
            body["stream"] = False
            full = self._relay_via_colab_kernel(target, "/v1/chat/completions", body)
            choice = (full.get("choices") or [{}])[0]
            msg = choice.get("message") if isinstance(choice, dict) else {}
            content = str((msg or {}).get("content") or "")
            tool_calls = (msg or {}).get("tool_calls")
            cid = str(full.get("id") or f"chatcmpl-{uuid.uuid4().hex[:12]}")
            created = int(full.get("created") or time.time())
            model_name = str(full.get("model") or body["model"])
            if content:
                step = 24
                for idx in range(0, len(content), step):
                    yield {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {"content": content[idx:idx + step]}, "finish_reason": None}],
                    }
            if tool_calls:
                yield {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": {"tool_calls": tool_calls}, "finish_reason": None}],
                }
            yield {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}],
                "usage": full.get("usage"),
                "timings": full.get("timings"),
            }
            return

        body["stream"] = True
        base_url = normalize_base_url(str(target.get("base_url") or ""))
        headers = self._build_headers(str(target.get("api_key") or ""))
        try:
            with self._new_client(timeout=300.0) as cli:
                with cli.stream("POST", f"{base_url}/v1/chat/completions", headers=headers, json=body) as resp:
                    if resp.status_code >= 400:
                        err_txt = resp.read().decode("utf-8", errors="replace")
                        raise UpstreamError(f"上游流式请求返回 HTTP {resp.status_code}: {err_txt[:500]}", status_code=resp.status_code)
                    for line in resp.iter_lines():
                        if not line:
                            continue
                        text = line.strip()
                        if not text.startswith("data:"):
                            continue
                        data_str = text[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                            if isinstance(chunk, dict):
                                yield chunk
                        except json.JSONDecodeError:
                            continue
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(f"流式连接上游推理服务失败: {exc}", status_code=502) from exc

    def create_embeddings(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        target = self._resolve_target()
        self.runtime_mgr.mark_activity()
        body = _clean_upstream_payload(payload)
        if not body.get("model"):
            body["model"] = str(target.get("model") or "qwen4-35b-a3b")
        elif target.get("upstream_model_override"):
            body["model"] = str(target["upstream_model_override"])
        if target.get("transport") == "kernel_relay":
            return self._relay_via_colab_kernel(target, "/v1/embeddings", body)
        base_url = normalize_base_url(str(target.get("base_url") or ""))
        headers = self._build_headers(str(target.get("api_key") or ""))
        try:
            with self._new_client(timeout=60.0) as cli:
                resp = cli.post(f"{base_url}/v1/embeddings", headers=headers, json=body)
                if resp.status_code >= 400:
                    raise UpstreamError(f"上游 Embeddings 返回 HTTP {resp.status_code}: {resp.text[:300]}", status_code=resp.status_code)
                return resp.json()
        except UpstreamError:
            raise
        except Exception as exc:
            raise UpstreamError(f"请求上游 Embeddings 失败: {exc}", status_code=502) from exc

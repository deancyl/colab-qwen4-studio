"""Subprocess JSON-RPC helper executed inside colab-bridge's Python runtime.

Works identically with sibling `tools/colab-bridge` without modifying it.
"""

from __future__ import annotations

import http.client
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple


_TRANSIENT_NET_TOKENS = (
    "unexpected_eof_while_reading",
    "eof occurred in violation of protocol",
    "ssleoferror",
    "ssl handshake",
    "remotedisconnected",
    "connectionreseterror",
    "connection aborted",
    "connection broken",
    "connection was lost",
    "connection is already closed",
    "broken pipe",
    "winerror 10054",
    "timed out",
    "timeout",
)


def _is_transient_ssl_or_net_exc(exc: BaseException) -> bool:
    """Return True for transient TLS EOF / proxy drop / socket reset errors (never HTTP 4xx/5xx)."""
    if isinstance(exc, urllib.error.HTTPError):
        return False
    if isinstance(
        exc,
        (
            ssl.SSLEOFError,
            ssl.SSLError,
            http.client.RemoteDisconnected,
            http.client.IncompleteRead,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            TimeoutError,
        ),
    ):
        return True
    reason = getattr(exc, "reason", None)
    if isinstance(reason, BaseException) and reason is not exc and _is_transient_ssl_or_net_exc(reason):
        return True
    low = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in low for tok in _TRANSIENT_NET_TOKENS)


def _urlopen_json_with_retry(
    url: str,
    headers: Dict[str, str],
    *,
    data: Optional[bytes] = None,
    method: str = "GET",
    timeout: float = 25.0,
    delays: Tuple[float, ...] = (0.8, 1.8, 3.2),
) -> Tuple[int, Any]:
    """Perform an HTTPS JSON request with backoff retries on transient TLS/proxy EOF errors."""
    last_exc: Optional[BaseException] = None
    for attempt in range(len(delays) + 1):
        req = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return resp.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as he:
            raw = he.read().decode("utf-8", errors="replace")
            try:
                return he.code, json.loads(raw)
            except Exception:
                return he.code, {"error": raw[:300]}
        except Exception as exc:
            last_exc = exc
            if (not _is_transient_ssl_or_net_exc(exc)) or attempt >= len(delays):
                raise
            time.sleep(delays[attempt])
    raise last_exc or RuntimeError(f"HTTP request failed: {url}")


def _urlopen_bytes_with_retry(
    url: str,
    headers: Dict[str, str],
    *,
    data: Optional[bytes] = None,
    method: str = "POST",
    timeout: float = 180.0,
    delays: Tuple[float, ...] = (0.8, 1.8, 3.2),
) -> bytes:
    """Perform an HTTPS binary request with backoff retries on transient TLS/proxy EOF errors."""
    last_exc: Optional[BaseException] = None
    for attempt in range(len(delays) + 1):
        req = urllib.request.Request(url, data=data, headers=dict(headers), method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError:
            raise
        except Exception as exc:
            last_exc = exc
            if (not _is_transient_ssl_or_net_exc(exc)) or attempt >= len(delays):
                raise
            time.sleep(delays[attempt])
    raise last_exc or RuntimeError(f"HTTP binary request failed: {url}")


def _build_drive_failure_result(
    *,
    req_acc: str,
    pref_acc: str,
    cached_qp: Dict[str, Any],
    reasons: List[str],
    action_by_acc: Dict[str, Dict[str, Any]],
    net_err_accounts: Set[str],
    quota_updates: Dict[str, str],
) -> Dict[str, Any]:
    """Build prepare_drive_docs failure payload without misleadingly prompting secondary GCP setup on primary SSL glitch."""
    cached_net_hit = sorted(
        a for a in net_err_accounts
        if (cached_qp.get(a) or (pref_acc and a == pref_acc))
    )
    if req_acc.lower() == "auto" and cached_net_hit:
        detail = "；".join(reasons[:4])
        return {
            "ok": True,
            "enabled": False,
            "transient_network_error": True,
            "reason": (
                f"主网盘账号（{', '.join(cached_net_hit)}）连接 Google API 时遇本机代理/TLS 瞬断，"
                f"请待代理稳定后点「检测 / 启用 Drive」重试（无需给其他小号新建 GCP 项目）。明细：{detail}"
            ),
            "quota_map_updates": quota_updates,
        }
    first_action = action_by_acc.get(req_acc) or action_by_acc.get(pref_acc) or next(iter(action_by_acc.values()), None)
    fail_res: Dict[str, Any] = {
        "ok": True,
        "enabled": False,
        "reason": "；".join(reasons[:4]) or "未找到已启用 Drive API 的账号",
        "quota_map_updates": quota_updates,
    }
    if first_action:
        fail_res["action_required"] = first_action
    return fail_res


def _setup_sys_path() -> Path:
    src_override = (os.environ.get("COLAB_BRIDGE_SRC") or "").strip()
    bridge_home = Path(os.environ.get("COLAB_BRIDGE_HOME", "")).resolve()
    src_dir = Path(src_override).resolve() if src_override else (bridge_home / "src")
    if not src_dir.is_dir():
        raise FileNotFoundError(f"colab-bridge src directory not found: {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    return bridge_home


def _patch_bridge_storage_retries(storage_mod: Any) -> None:
    orig: Callable[[Path, bytes], None] | None = getattr(storage_mod, "atomic_write_bytes", None)
    if orig is None or getattr(orig, "_qwen4_win_retry_patched", False):
        return

    def _retrying_atomic_write_bytes(path: Path, payload: bytes) -> None:
        delay = 0.04
        for attempt in range(8):
            try:
                orig(path, payload)
                return
            except PermissionError:
                if attempt >= 7:
                    raise
                time.sleep(delay)
                delay = min(0.5, delay * 1.5)

    setattr(_retrying_atomic_write_bytes, "_qwen4_win_retry_patched", True)
    storage_mod.atomic_write_bytes = _retrying_atomic_write_bytes


def _parse_env_ws_proxy() -> Dict[str, Any]:
    raw = (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("https_proxy")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("http_proxy")
        or ""
    ).strip()
    if not raw:
        return {}
    from urllib.parse import unquote, urlparse

    url_s = raw if "://" in raw else f"http://{raw}"
    parsed = urlparse(url_s)
    if not parsed.hostname or not parsed.port:
        return {}
    scheme = (parsed.scheme or "http").lower()
    ptype = "http" if scheme in {"http", "https"} else (
        scheme if scheme in {"socks5h", "socks5", "socks4", "socks4a"} else "http"
    )
    opts: Dict[str, Any] = {
        "http_proxy_host": parsed.hostname,
        "http_proxy_port": int(parsed.port),
        "proxy_type": ptype,
    }
    if parsed.username is not None:
        opts["http_proxy_auth"] = (unquote(parsed.username), unquote(parsed.password or ""))
    no_raw = (os.environ.get("NO_PROXY") or os.environ.get("no_proxy") or "").strip()
    if no_raw:
        no_list = [item.strip() for item in no_raw.split(",") if item.strip()]
        if no_list:
            opts["http_no_proxy"] = no_list
    return opts


def _patch_websocket_env_proxy() -> bool:
    proxy_opts = _parse_env_ws_proxy()
    if not proxy_opts:
        return False
    try:
        import websocket as ws_mod
    except Exception:
        return False

    def _inject(kwargs: Dict[str, Any]) -> Dict[str, Any]:
        if kwargs.get("http_proxy_host"):
            return kwargs
        merged = dict(kwargs)
        for k, v in proxy_opts.items():
            merged.setdefault(k, v)
        return merged

    ws_app = getattr(ws_mod, "WebSocketApp", None)
    orig_rf = getattr(ws_app, "run_forever", None) if ws_app is not None else None
    if callable(orig_rf) and not getattr(orig_rf, "_qwen4_ws_proxy_patched", False):
        def _patched_run_forever(self_app: Any, *args: Any, **kwargs: Any) -> Any:
            return orig_rf(self_app, *args, **_inject(kwargs))
        setattr(_patched_run_forever, "_qwen4_ws_proxy_patched", True)
        ws_app.run_forever = _patched_run_forever

    ws_cls = getattr(ws_mod, "WebSocket", None)
    orig_conn = getattr(ws_cls, "connect", None) if ws_cls is not None else None
    if callable(orig_conn) and not getattr(orig_conn, "_qwen4_ws_proxy_patched", False):
        def _patched_connect(self_ws: Any, url: str, **options: Any) -> Any:
            return orig_conn(self_ws, url, **_inject(options))
        setattr(_patched_connect, "_qwen4_ws_proxy_patched", True)
        ws_cls.connect = _patched_connect

    orig_create = getattr(ws_mod, "create_connection", None)
    if callable(orig_create) and not getattr(orig_create, "_qwen4_ws_proxy_patched", False):
        def _patched_create_connection(url: str, *args: Any, **options: Any) -> Any:
            return orig_create(url, *args, **_inject(options))
        setattr(_patched_create_connection, "_qwen4_ws_proxy_patched", True)
        ws_mod.create_connection = _patched_create_connection
    return True


def _build_local_service(bridge_home: Path) -> Any:
    _patch_websocket_env_proxy()
    import storage as _bridge_storage
    _patch_bridge_storage_retries(_bridge_storage)

    from auth_manager import AuthManager
    from colab_service import ColabService
    from router import AccountRouter
    from storage import BridgePaths, StateRepository, TokenStore, load_config, setup_logging

    paths = BridgePaths(home=bridge_home)
    paths.ensure_dirs()
    setup_logging(paths.logs_dir, log_to_stderr=False)
    config = load_config(paths)
    repo = StateRepository(paths)
    token_store = TokenStore(paths.tokens_dir)
    auth_manager = AuthManager(paths, repo, token_store, config)
    router = AccountRouter()
    return ColabService(paths, repo, token_store, config, auth_manager, router)


def _dispatch(action: str, params: Dict[str, Any], svc: Any = None) -> Any:
    if action in {"create_runtime", "exec_code", "exec_file"}:
        os.environ["COLAB_CLI_ASSIGN_RETRIES"] = str(int(params.get("assign_retries", 1)))
        os.environ.setdefault("COLAB_CLI_RETRY_BACKOFF", "5")
    if svc is None:
        bridge_home = _setup_sys_path()
        svc = _build_local_service(bridge_home)

    if action == "list_accounts":
        return svc.list_accounts(refresh_usage=bool(params.get("refresh_usage", False)))

    if action == "list_runtimes":
        return svc.sync_and_list_runtimes(
            account=params.get("account") or None,
            sync_remote=bool(params.get("sync_remote", True)),
        )

    if action == "create_runtime":
        return svc.create_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            tpu=params.get("tpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            auto_failover=bool(params.get("auto_failover", False)),
            fallback_gpus=params.get("fallback_gpus") or None,
        )

    if action == "stop_runtime":
        return svc.stop_runtime(
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            endpoint=params.get("endpoint") or None,
            stop_all_for_account=bool(params.get("stop_all_for_account", False)),
        )

    if action == "upload_file":
        return svc.upload_file(
            local_path=str(params["local_path"]),
            remote_path=str(params["remote_path"]),
            account=str(params["account"]),
            session_name=params.get("session_name") or None,
        )

    if action == "download_file":
        return svc.download_file(
            remote_path=str(params["remote_path"]),
            local_path=str(params["local_path"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
        )

    if action == "exec_code":
        return svc.exec_code(
            code=str(params["code"]),
            account=params.get("account") or None,
            session_name=params.get("session_name") or None,
            gpu=params.get("gpu") or None,
            high_mem=bool(params.get("high_mem", False)),
            auto_create=bool(params.get("auto_create", False)),
            timeout_sec=float(params.get("timeout_sec", 120.0)),
            env=params.get("env") or None,
            save_images=False,
        )

    if action == "login_start":
        return svc.auth_manager.start_login(
            account_hint=params.get("account_hint") or None,
            label=params.get("label") or None,
            open_browser=bool(params.get("open_browser", True)),
        )

    if action == "remove_account":
        acc_name = str(params.get("account") or "").strip()
        if not acc_name:
            raise ValueError("account 不能为空")
        if callable(getattr(svc, "remove_account", None)):
            return svc.remove_account(acc_name)
        if callable(getattr(svc.auth_manager, "remove_account", None)):
            return svc.auth_manager.remove_account(acc_name)
        svc.repo.delete_account(acc_name)
        return {"ok": True, "removed": acc_name}

    if action == "login_finish":
        return svc.auth_manager.finish_login(
            flow_id=str(params["flow_id"]),
            code=str(params["code"]),
            account=params.get("account") or None,
            label=params.get("label") or None,
        )

    if action in {"prepare_drive_docs", "drive_list_docs", "drive_upload_doc", "drive_delete_doc"}:
        import mimetypes as _mimetypes
        import urllib.error as _uerr
        import urllib.parse as _uparse
        import urllib.request as _ureq

        def _http_json(
            url: str,
            token: str,
            *,
            qp: str = "",
            method: str = "GET",
            payload: Any = None,
            timeout: float = 25.0,
        ):
            hdrs = {"Authorization": f"Bearer {token}"}
            if qp:
                hdrs["X-Goog-User-Project"] = qp
            data_b = None
            if payload is not None:
                data_b = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                hdrs["Content-Type"] = "application/json; charset=UTF-8"
            return _urlopen_json_with_retry(url, hdrs, data=data_b, method=method, timeout=timeout)

        def _ensure_folder(token: str, qp: str, name: str, parent_id: str = "") -> str:
            esc = name.replace("\\", "\\\\").replace("'", "\\'")
            clauses = [f"name = '{esc}'", "mimeType = 'application/vnd.google-apps.folder'", "trashed = false"]
            if parent_id:
                clauses.append(f"'{parent_id}' in parents")
            q = _uparse.quote(" and ".join(clauses))
            st_l, d_l = _http_json(
                f"https://www.googleapis.com/drive/v3/files?q={q}&fields=files(id,name)&pageSize=5",
                token,
                qp=qp,
            )
            if st_l == 200:
                files = d_l.get("files") or []
                if files and files[0].get("id"):
                    return str(files[0]["id"])
            meta: Dict[str, Any] = {"name": name, "mimeType": "application/vnd.google-apps.folder"}
            if parent_id:
                meta["parents"] = [parent_id]
            st_c, d_c = _http_json(
                "https://www.googleapis.com/drive/v3/files?fields=id,name",
                token,
                qp=qp,
                method="POST",
                payload=meta,
            )
            if st_c not in (200, 201) or not d_c.get("id"):
                raise RuntimeError(f"创建 Drive 目录 {name} 失败 (HTTP {st_c}): {str(d_c)[:200]}")
            return str(d_c["id"])

        if action == "prepare_drive_docs":
            def _resolve_qp(aname: str, token: str, preferred_pid: str, auto_enable: bool):
                pid = (preferred_pid or "").strip()
                if not pid:
                    st_p, d_p = _http_json("https://cloudresourcemanager.googleapis.com/v1/projects", token)
                    if st_p != 200:
                        return "", f"列出 GCP 项目失败 (HTTP {st_p})", None
                    projs = [
                        p.get("projectId")
                        for p in (d_p.get("projects") or [])
                        if p.get("lifecycleState") == "ACTIVE" and p.get("projectId")
                    ]
                    if not projs:
                        return "", "该账号暂无 ACTIVE GCP 项目", {
                            "code": "CREATE_GCP_PROJECT",
                            "account": aname,
                            "project_id": "",
                            "url": "https://console.cloud.google.com/projectcreate",
                            "button_label": f"打开浏览器为 {aname} 创建免费 GCP 项目",
                            "message": f"账号 {aname} 尚未创建 GCP 项目，请点击按钮新建免费项目后再点「重新检测」。",
                        }
                    pid = str(projs[0])
                svc_url = f"https://serviceusage.googleapis.com/v1/projects/{_uparse.quote(pid)}/services/drive.googleapis.com"
                st_s, d_s = _http_json(svc_url, token)
                if st_s != 200:
                    return "", f"检查 drive.googleapis.com 状态失败 (HTTP {st_s})", None
                if d_s.get("state") == "ENABLED":
                    return pid, "", None
                if not auto_enable:
                    return "", f"项目 {pid} 尚未启用 drive.googleapis.com", {
                        "code": "ENABLE_DRIVE_API",
                        "account": aname,
                        "project_id": pid,
                        "url": "https://console.developers.google.com/terms/universal",
                        "enable_url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                        "button_label": f"打开浏览器启用 Drive API（{aname}）",
                        "message": f"账号 {aname}（项目 {pid}）尚未启用 Google Drive API，请同意条款或手动启用后点「重新检测」。",
                    }
                st_en, d_en = _http_json(f"{svc_url}:enable", token, method="POST", payload={})
                if st_en not in (200, 201, 202):
                    err_txt = json.dumps(d_en, ensure_ascii=False)
                    if "UREQ_TOS_NOT_ACCEPTED" in err_txt or "terms/universal" in err_txt:
                        return "", f"项目 {pid} 需先同意 Google Cloud 服务条款", {
                            "code": "ACCEPT_GCP_TOS",
                            "account": aname,
                            "project_id": pid,
                            "url": "https://console.developers.google.com/terms/universal",
                            "enable_url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                            "button_label": f"打开浏览器同意条款（{aname}）",
                            "message": f"账号 {aname}（项目 {pid}）需先在浏览器点击一次「同意条款」，完成后点「重新检测」。",
                        }
                    return "", f"自动启用 drive.googleapis.com 失败 (HTTP {st_en})", {
                        "code": "ENABLE_DRIVE_API",
                        "account": aname,
                        "project_id": pid,
                        "url": f"https://console.cloud.google.com/apis/library/drive.googleapis.com?project={_uparse.quote(pid)}",
                        "button_label": f"打开浏览器手动启用 Drive API（{aname}）",
                        "message": f"账号 {aname}（项目 {pid}）自动启用 Drive API 返回 HTTP {st_en}，请点按钮手动启用。",
                    }
                op_name = d_en.get("name")
                if op_name and not d_en.get("done"):
                    deadline = time.monotonic() + 25.0
                    while time.monotonic() < deadline:
                        st_o, d_o = _http_json(f"https://serviceusage.googleapis.com/v1/{op_name}", token)
                        if st_o == 200 and d_o.get("done"):
                            break
                        time.sleep(1.5)
                time.sleep(1.0)
                return pid, "", None

            req_acc = str(params.get("account") or "auto").strip()
            pref_acc = str(params.get("preferred_account") or "").strip()
            cached_qp = params.get("cached_quota_projects") if isinstance(params.get("cached_quota_projects"), dict) else {}
            include_token = bool(params.get("include_token", False))
            auto_enable = bool(params.get("auto_enable", True))
            root_name = str(params.get("root_folder") or "ColabQwen4Studio").strip() or "ColabQwen4Studio"

            all_accts = svc.repo.list_accounts()
            if req_acc and req_acc.lower() != "auto":
                cand_accts = [a for a in all_accts if a.account == req_acc]
            else:
                cand_accts = sorted(
                    all_accts,
                    key=lambda a: (
                        0 if (pref_acc and a.account == pref_acc) else 1,
                        0 if cached_qp.get(a.account) else 1,
                        0 if a.effective_tier == "free" else 1,
                    ),
                )

            quota_updates: Dict[str, str] = {}
            reasons: List[str] = []
            action_by_acc: Dict[str, Dict[str, Any]] = {}
            net_err_accounts: Set[str] = set()
            passes = [False, True] if (req_acc.lower() == "auto" and auto_enable) else [auto_enable]
            for allow_en in passes:
                for acc_rec in cand_accts:
                    aname = acc_rec.account
                    allow_en_acc = True if (auto_enable and pref_acc and aname == pref_acc) else allow_en
                    try:
                        creds = svc.auth_manager.get_credentials(aname)
                        tok = str(creds.token or "")
                        if not tok:
                            reasons.append(f"{aname}: 缺少有效 OAuth 令牌")
                            continue
                        pref_pid = str(cached_qp.get(aname) or "")
                        pid = ""
                        about_d: Dict[str, Any] = {}
                        if pref_pid:
                            st_fast, d_fast = _http_json(
                                "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress),storageQuota(limit,usage)",
                                tok,
                                qp=pref_pid,
                            )
                            if st_fast == 200:
                                pid = pref_pid
                                about_d = d_fast
                        if not pid:
                            pid, err_r, act_info = _resolve_qp(aname, tok, pref_pid, allow_en_acc)
                            if act_info:
                                action_by_acc[aname] = act_info
                            if not pid:
                                reasons.append(f"{aname}: {err_r}")
                                continue
                            st_fast, about_d = _http_json(
                                "https://www.googleapis.com/drive/v3/about?fields=user(emailAddress),storageQuota(limit,usage)",
                                tok,
                                qp=pid,
                            )
                            if st_fast != 200:
                                reasons.append(f"{aname}: Drive 访问失败 (HTTP {st_fast})")
                                continue

                        sq = about_d.get("storageQuota") or {}
                        lim_gb = int(sq.get("limit", 0)) / (1024 ** 3) if sq.get("limit") else 0.0
                        use_gb = int(sq.get("usage", 0)) / (1024 ** 3) if sq.get("usage") else 0.0
                        free_gb = max(0.0, lim_gb - use_gb) if lim_gb > 0 else 0.0
                        quota_updates[aname] = pid
                        root_fid = _ensure_folder(tok, pid, root_name)
                        docs_fid = _ensure_folder(tok, pid, "Docs", parent_id=root_fid)
                        cache_fid = _ensure_folder(tok, pid, "ParsedCache", parent_id=root_fid)
                        out_res: Dict[str, Any] = {
                            "ok": True,
                            "enabled": True,
                            "account": aname,
                            "email": str((about_d.get("user") or {}).get("emailAddress") or ""),
                            "quota_project_id": pid,
                            "root_folder": root_name,
                            "root_folder_id": root_fid,
                            "docs_folder_id": docs_fid,
                            "cache_folder_id": cache_fid,
                            "storage_total_gb": round(lim_gb, 1),
                            "storage_free_gb": round(free_gb, 1),
                            "quota_map_updates": quota_updates,
                        }
                        if include_token:
                            out_res["access_token"] = tok
                        return out_res
                    except Exception as exc:
                        if _is_transient_ssl_or_net_exc(exc):
                            net_err_accounts.add(aname)
                        reasons.append(f"{aname}: {exc}")
                        continue

            return _build_drive_failure_result(
                req_acc=req_acc,
                pref_acc=pref_acc,
                cached_qp=cached_qp,
                reasons=reasons,
                action_by_acc=action_by_acc,
                net_err_accounts=net_err_accounts,
                quota_updates=quota_updates,
            )

        if action == "drive_list_docs":
            aname = str(params["account"]).strip()
            qp = str(params.get("quota_project_id") or "").strip()
            docs_fid = str(params.get("docs_folder_id") or "").strip()
            include_all = bool(params.get("include_my_drive", False))
            query_txt = str(params.get("query") or "").strip()
            creds = svc.auth_manager.get_credentials(aname)
            tok = str(creds.token or "")
            clauses = ["trashed = false", "mimeType != 'application/vnd.google-apps.folder'"]
            if docs_fid and not include_all:
                clauses.append(f"'{docs_fid}' in parents")
            if query_txt:
                esc_q = query_txt.replace("\\", "\\\\").replace("'", "\\'")
                clauses.append(f"name contains '{esc_q}'")
            q = _uparse.quote(" and ".join(clauses))
            fields = _uparse.quote("files(id,name,mimeType,size,modifiedTime,md5Checksum,parents)")
            st, data = _http_json(
                f"https://www.googleapis.com/drive/v3/files?q={q}&fields={fields}&orderBy=modifiedTime+desc&pageSize=60",
                tok,
                qp=qp,
            )
            if st != 200:
                raise RuntimeError(f"列出 Google Drive 文件失败 (HTTP {st}): {str(data)[:240]}")
            files_out = []
            for f in (data.get("files") or []):
                if not isinstance(f, dict) or not f.get("id"):
                    continue
                mime = str(f.get("mimeType") or "")
                files_out.append({
                    "id": str(f["id"]),
                    "name": str(f.get("name") or "untitled"),
                    "mimeType": mime,
                    "size": int(f.get("size") or 0),
                    "modifiedTime": str(f.get("modifiedTime") or ""),
                    "md5Checksum": str(f.get("md5Checksum") or ""),
                    "is_google_native": mime.startswith("application/vnd.google-apps."),
                })
            return {"ok": True, "files": files_out}

        if action == "drive_upload_doc":
            aname = str(params["account"]).strip()
            qp = str(params.get("quota_project_id") or "").strip()
            docs_fid = str(params["docs_folder_id"]).strip()
            local_p = Path(str(params["local_path"])).resolve()
            display_name = str(params.get("name") or local_p.name).strip() or local_p.name
            convert_legacy = bool(params.get("convert_legacy_office", False))
            if not local_p.is_file():
                raise FileNotFoundError(f"本地待上传文档不存在: {local_p}")
            creds = svc.auth_manager.get_credentials(aname)
            tok = str(creds.token or "")
            raw_bytes = local_p.read_bytes()
            src_mime = _mimetypes.guess_type(display_name)[0] or "application/octet-stream"
            meta: Dict[str, Any] = {"name": display_name, "parents": [docs_fid]}
            ext = local_p.suffix.lower()
            if convert_legacy:
                if ext == ".doc":
                    meta["mimeType"] = "application/vnd.google-apps.document"
                elif ext == ".xls":
                    meta["mimeType"] = "application/vnd.google-apps.spreadsheet"
                elif ext == ".ppt":
                    meta["mimeType"] = "application/vnd.google-apps.presentation"
            boundary = f"----ColabQwen4Boundary{int(time.time() * 1000)}"
            meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
            body = (
                f"--{boundary}\r\n"
                "Content-Type: application/json; charset=UTF-8\r\n\r\n"
            ).encode("utf-8") + meta_bytes + (
                f"\r\n--{boundary}\r\n"
                f"Content-Type: {src_mime}\r\n\r\n"
            ).encode("utf-8") + raw_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
            hdrs = {
                "Authorization": f"Bearer {tok}",
                "Content-Type": f"multipart/related; boundary={boundary}",
                "Content-Length": str(len(body)),
            }
            if qp:
                hdrs["X-Goog-User-Project"] = qp
            raw_resp = _urlopen_bytes_with_retry(
                "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,mimeType,size,modifiedTime,md5Checksum",
                hdrs,
                data=body,
                method="POST",
                timeout=180.0,
            )
            created = json.loads(raw_resp.decode("utf-8", errors="replace"))
            return {"ok": True, "file": created}

        if action == "drive_delete_doc":
            aname = str(params["account"]).strip()
            qp = str(params.get("quota_project_id") or "").strip()
            file_id = str(params["file_id"]).strip()
            creds = svc.auth_manager.get_credentials(aname)
            tok = str(creds.token or "")
            st, data = _http_json(
                f"https://www.googleapis.com/drive/v3/files/{_uparse.quote(file_id)}",
                tok,
                qp=qp,
                method="PATCH",
                payload={"trashed": True},
            )
            if st not in (200, 204):
                raise RuntimeError(f"移入回收站失败 (HTTP {st}): {str(data)[:240]}")
            return {"ok": True, "file_id": file_id}

    raise ValueError(f"Unsupported bridge RPC action: {action!r}")


def _emit_ndjson(obj: Dict[str, Any]) -> None:
    line = (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
    sys.stdout.buffer.write(line)
    sys.stdout.buffer.flush()


def _exec_code_stream(params: Dict[str, Any]) -> int:
    import contextlib
    from datetime import datetime, timezone

    bridge_home = _setup_sys_path()
    svc = _build_local_service(bridge_home)
    account = str(params.get("account") or "").strip()
    session_name = str(params.get("session_name") or "").strip() or None
    code = str(params.get("code") or "")
    timeout_sec = float(params.get("timeout_sec", 260.0))
    if not code.strip():
        _emit_ndjson({"event": "error", "error": "Code cannot be empty.", "code": "EMPTY_CODE"})
        return 1

    session, _ = svc._acquire_or_create_session(
        account=account or None,
        session_name=session_name,
        gpu=None,
        tpu=None,
        high_mem=False,
        auto_create=False,
    )
    lock = svc._get_session_lock(session.account, session.session_name)
    had_err = False
    with lock, svc._mark_account_busy(session.account):
        s = svc._ensure_fresh_session(session.account, session.session_name)

        def on_kernel_started(kid: str) -> None:
            s.kernel_id = kid
            svc.repo.upsert_session(s)

        def on_session_started(sid: str) -> None:
            s.session_id = sid
            svc.repo.upsert_session(s)

        runtime = svc._runtime_factory(
            url=s.url,
            token=s.token,
            session_name=s.session_name,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_kernel_started,
            on_session_started=on_session_started,
        )

        def on_iopub_msg(msg: Dict[str, Any]) -> None:
            nonlocal had_err
            hdr = msg.get("header") if isinstance(msg.get("header"), dict) else {}
            mtype = str(hdr.get("msg_type") or "")
            content = msg.get("content") if isinstance(msg.get("content"), dict) else {}
            if mtype == "stream" and content.get("name") == "stdout":
                txt = str(content.get("text") or "")
                if txt:
                    _emit_ndjson({"event": "stdout", "text": txt})
            elif mtype == "error":
                had_err = True
                ename = str(content.get("ename") or "KernelError")
                evalue = str(content.get("evalue") or "")
                _emit_ndjson({"event": "error", "error": f"{ename}: {evalue}", "code": "KERNEL_ERROR"})

        try:
            if callable(getattr(runtime, "_execute_streaming", None)):
                runtime._execute_streaming(code, on_iopub_msg, timeout_sec)
            else:
                def _out_hook(out: Dict[str, Any]) -> None:
                    nonlocal had_err
                    if out.get("output_type") == "stream" and out.get("name") == "stdout":
                        txt = str(out.get("text") or "")
                        if txt:
                            _emit_ndjson({"event": "stdout", "text": txt})
                    elif out.get("output_type") == "error":
                        had_err = True
                        _emit_ndjson({
                            "event": "error",
                            "error": f"{out.get('ename', 'KernelError')}: {out.get('evalue', '')}",
                            "code": "KERNEL_ERROR",
                        })

                runtime.execute_code(code, allow_stdin=False, timeout=timeout_sec, output_hook=_out_hook)
        finally:
            with contextlib.suppress(Exception):
                runtime.stop(shutdown_kernel=False)

        now_iso = datetime.now(timezone.utc).isoformat()
        s.last_used_at = now_iso
        svc.repo.upsert_session(s)

    _emit_ndjson({"event": "done", "ok": not had_err})
    return 1 if had_err else 0


def _run_stream_daemon(init_params: Dict[str, Any]) -> int:
    """Persistent Jupyter iopub WebSocket daemon keeping one ColabRuntime alive across turns."""
    import contextlib
    from datetime import datetime, timezone

    bridge_home = _setup_sys_path()
    svc = _build_local_service(bridge_home)
    account = str(init_params.get("account") or "").strip()
    session_name = str(init_params.get("session_name") or "").strip() or None

    runtime: Any = None
    session_rec: Any = None

    def _connect() -> None:
        nonlocal runtime, session_rec
        if runtime is not None:
            with contextlib.suppress(Exception):
                runtime.stop(shutdown_kernel=False)
            runtime = None
        sess, _ = svc._acquire_or_create_session(
            account=account or None,
            session_name=session_name,
            gpu=None,
            tpu=None,
            high_mem=False,
            auto_create=False,
        )
        s = svc._ensure_fresh_session(sess.account, sess.session_name)

        def on_kernel_started(kid: str) -> None:
            s.kernel_id = kid
            svc.repo.upsert_session(s)

        def on_session_started(sid: str) -> None:
            s.session_id = sid
            svc.repo.upsert_session(s)

        rt = svc._runtime_factory(
            url=s.url,
            token=s.token,
            session_name=s.session_name,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_kernel_started,
            on_session_started=on_session_started,
        )
        # Warm up kernel_client WebSocket connection upfront so first turn has minimal latency
        _ = rt.kernel_client
        runtime = rt
        session_rec = s

    try:
        _connect()
        _emit_ndjson({
            "event": "ready",
            "account": session_rec.account,
            "session_name": session_rec.session_name,
        })
    except Exception as exc:
        _emit_ndjson({"event": "error", "error": str(exc), "code": str(getattr(exc, "code", type(exc).__name__)), "fatal": True})
        return 1

    try:
        while True:
            raw_line = sys.stdin.buffer.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8-sig", errors="replace").strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(cmd, dict):
                continue
            if cmd.get("cmd") == "close":
                break
            req_id = str(cmd.get("req_id") or "")
            code = str(cmd.get("code") or "")
            timeout_sec = float(cmd.get("timeout_sec", 260.0))
            if not code.strip():
                _emit_ndjson({"req_id": req_id, "event": "error", "error": "Code cannot be empty.", "code": "EMPTY_CODE"})
                continue

            emitted_any = False
            had_err = False
            for attempt in range(2):
                emitted_any = False
                had_err = False

                def on_iopub_msg(msg: Dict[str, Any]) -> None:
                    nonlocal emitted_any, had_err
                    hdr = msg.get("header") if isinstance(msg.get("header"), dict) else {}
                    mtype = str(hdr.get("msg_type") or "")
                    content = msg.get("content") if isinstance(msg.get("content"), dict) else {}
                    if mtype == "stream" and content.get("name") == "stdout":
                        txt = str(content.get("text") or "")
                        if txt:
                            emitted_any = True
                            _emit_ndjson({"req_id": req_id, "event": "stdout", "text": txt})
                    elif mtype == "error":
                        had_err = True
                        ename = str(content.get("ename") or "KernelError")
                        evalue = str(content.get("evalue") or "")
                        _emit_ndjson({"req_id": req_id, "event": "error", "error": f"{ename}: {evalue}", "code": "KERNEL_ERROR"})

                try:
                    if runtime is None:
                        _connect()
                    if callable(getattr(runtime, "_execute_streaming", None)):
                        runtime._execute_streaming(code, on_iopub_msg, timeout_sec)
                    else:
                        def _out_hook(out: Dict[str, Any]) -> None:
                            nonlocal emitted_any, had_err
                            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                                txt = str(out.get("text") or "")
                                if txt:
                                    emitted_any = True
                                    _emit_ndjson({"req_id": req_id, "event": "stdout", "text": txt})
                            elif out.get("output_type") == "error":
                                had_err = True
                                _emit_ndjson({
                                    "req_id": req_id,
                                    "event": "error",
                                    "error": f"{out.get('ename', 'KernelError')}: {out.get('evalue', '')}",
                                    "code": "KERNEL_ERROR",
                                })

                        runtime.execute_code(code, allow_stdin=False, timeout=timeout_sec, output_hook=_out_hook)
                    if session_rec is not None:
                        session_rec.last_used_at = datetime.now(timezone.utc).isoformat()
                        svc.repo.upsert_session(session_rec)
                    _emit_ndjson({"req_id": req_id, "event": "done", "ok": not had_err})
                    break
                except Exception as exc:
                    if attempt == 0 and not emitted_any:
                        with contextlib.suppress(Exception):
                            _connect()
                        if runtime is not None:
                            continue
                    _emit_ndjson({
                        "req_id": req_id,
                        "event": "error",
                        "error": str(exc),
                        "code": str(getattr(exc, "code", type(exc).__name__)),
                        "fatal": True,
                    })
                    with contextlib.suppress(Exception):
                        if runtime is not None:
                            runtime.stop(shutdown_kernel=False)
                    runtime = None
                    break
    finally:
        if runtime is not None:
            with contextlib.suppress(Exception):
                runtime.stop(shutdown_kernel=False)
    return 0


def _serve_forever() -> int:
    """Persistent NDJSON RPC loop isolating protocol output on duplicated fd 1."""
    proto_fd = os.dup(1)
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    svc: Any = None
    init_err = ""
    try:
        bridge_home = _setup_sys_path()
        svc = _build_local_service(bridge_home)
    except Exception as exc:
        init_err = f"{type(exc).__name__}: {exc}"

    def _emit(payload: Dict[str, Any]) -> None:
        proto_out.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        proto_out.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = str(req.get("action") or "").strip()
            params = req.get("params") if isinstance(req.get("params"), dict) else {}
            if action == "__shutdown__":
                _emit({"id": req_id, "ok": True, "data": {"shutdown": True}})
                break
            if action == "__ping__":
                _emit({"id": req_id, "ok": True, "data": {"ok": True, "pid": os.getpid()}})
                continue
            if svc is None:
                _emit({"id": req_id, "ok": False, "error": init_err or "bridge service init failed", "code": "INIT_ERROR"})
                continue
            data = _dispatch(action, params, svc=svc)
            _emit({"id": req_id, "ok": True, "data": data})
        except Exception as exc:
            code = getattr(exc, "code", type(exc).__name__)
            details = getattr(exc, "details", None)
            payload: Dict[str, Any] = {"id": req_id, "ok": False, "error": str(exc), "code": str(code)}
            if details is not None:
                payload["details"] = details
            _emit(payload)
    return 0


def main() -> int:
    if "--serve" in sys.argv[1:]:
        return _serve_forever()
    if "--stream-daemon" in sys.argv[1:]:
        raw_first = sys.stdin.buffer.readline().decode("utf-8-sig", errors="replace").strip()
        if not raw_first:
            _emit_ndjson({"event": "error", "error": "Empty daemon handshake", "code": "EMPTY_REQUEST", "fatal": True})
            return 1
        try:
            req = json.loads(raw_first)
            params = req.get("params") if isinstance(req.get("params"), dict) else {}
        except Exception as exc:
            _emit_ndjson({"event": "error", "error": f"Invalid daemon handshake: {exc}", "code": "BAD_REQUEST", "fatal": True})
            return 1
        return _run_stream_daemon(params)

    raw = sys.stdin.buffer.read().decode("utf-8-sig").strip()
    if not raw:
        sys.stdout.write(json.dumps({"ok": False, "error": "Empty RPC request", "code": "EMPTY_REQUEST"}))
        return 1
    action = ""
    try:
        req = json.loads(raw)
        action = str(req.get("action") or "").strip()
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        if action == "exec_code_stream":
            return _exec_code_stream(params)
        data = _dispatch(action, params)
        sys.stdout.write(json.dumps({"ok": True, "data": data}, ensure_ascii=False))
        return 0
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        details = getattr(exc, "details", None)
        if action == "exec_code_stream":
            _emit_ndjson({"event": "error", "error": str(exc), "code": str(code)})
            return 1
        payload = {"ok": False, "error": str(exc), "code": str(code)}
        if details is not None:
            payload["details"] = details
        sys.stdout.write(json.dumps(payload, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

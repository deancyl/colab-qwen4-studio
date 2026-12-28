"""Generator for the self-contained headless Qwen4-35B-A3B Colab worker script.

Runs inside Google Colab (/content/qwen4_studio/worker.py):
- Downloads precompiled llama.cpp b13721 CUDA 12.8 + cudart (explicit LD_LIBRARY_PATH)
- Downloads selected Qwen4-35B-A3B GGUF + optional mmproj + optional external MTP draft head
- Launches llama-server on port 8081 with Engram mmap CPU offload, MTP speculative decoding (with draft KV quant, silent-failure verification & OOM fallback), non-vision prefix cache reuse, optional dynamic MoE expert cache (-cmoe/--moe-cache-mib), configurable -np slots, --jinja, and per-session --api-key
- Optionally launches zero-signup cloudflared quick tunnel for low-latency SSE streaming
- Writes atomic status snapshots to /content/qwen4_studio/status.json
"""

from __future__ import annotations

import json
from typing import Any, Dict

_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import fnmatch
import glob
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

CFG = json.loads(__CFG_JSON__)
WORK_DIR = "/content/qwen4_studio"
LLAMA_DIR = "/content/llama"
MODEL_DIR = "/content/models/qwen4"
STATUS_FILE = f"{WORK_DIR}/status.json"
LLAMA_LOG = f"{WORK_DIR}/llama_server.log"
STRATA_LOG = f"{WORK_DIR}/strata.log"
STRATA_ENV = f"{WORK_DIR}/strata_env"
TUNNEL_LOG = f"{WORK_DIR}/cloudflared.log"


def _asymptotic_pct(elapsed_sec, tau=75.0, cap=96.0):
    try:
        el = max(0.0, float(elapsed_sec))
        t = max(5.0, float(tau))
        c = max(10.0, min(99.0, float(cap)))
        return round(min(c, c * (1.0 - math.exp(-el / t))), 1)
    except Exception:
        return 50.0


def _estimate_gpu_model_mib(model_file, pool, is_qwen4=True):
    try:
        base = os.path.basename(str(model_file or "")).lower()
        if "-00001-of-" in base and isinstance(pool, (list, tuple)) and len(pool) >= 2 and os.path.isfile(model_file):
            return int(os.path.getsize(model_file) / (1024 * 1024))
        total_b = 0
        seen = set()
        for fp in (pool or [model_file]):
            if fp and fp not in seen and os.path.isfile(fp):
                seen.add(fp)
                total_b += os.path.getsize(fp)
        total_mib = int(total_b / (1024 * 1024))
        if is_qwen4 and total_mib > 18000 and len(seen) <= 1:
            return max(4096, total_mib - 11000)
        return total_mib
    except Exception:
        return 0


def _compute_auto_moe_cache_mib(
    vram_total_mb,
    ctx_size,
    kv_cache_type="q8_0",
    enable_vision=False,
    has_external_mtp=False,
    requested_mib=0,
    model_gpu_mib=0,
):
    req = int(requested_mib or 0)
    if req > 0:
        return req, f"手动预算 {req} MiB"
    vtot = int(vram_total_mb or 0)
    if vtot >= 36000:
        return 0, f"检测到高显存 GPU ({vtot} MiB >= 36GB)，自动全量常驻显存（跳过 -cmoe）"
    if vtot <= 0:
        return 8192, "未读取到总显存，使用保守自动预算 8192 MiB"
    kv_low = str(kv_cache_type or "q8_0").lower()
    kv_factor = 0.025 if kv_low == "q4_0" else (0.035 if kv_low == "k8v4" else (0.045 if kv_low == "q8_0" else 0.09))
    kv_reserve = int(int(ctx_size or 8192) * kv_factor)
    vision_reserve = 1100 if enable_vision else 0
    ext_mtp_reserve = 1600 if has_external_mtp else 400
    m_mib = int(model_gpu_mib or 0)
    if m_mib > 0 and (m_mib + kv_reserve + vision_reserve + ext_mtp_reserve + 1000) <= vtot:
        return 0, f"检测到模型本体约 {m_mib / 1024:.1f} GiB 可完整常驻 {vtot / 1024:.1f} GiB 显存，自动跳过 -cmoe（避免把可常驻权重踢回内存导致掉速）"
    base_reserve = 3800 if vtot <= 16500 else 4200
    raw_mib = vtot - base_reserve - kv_reserve - vision_reserve - ext_mtp_reserve
    auto_mib = max(2048, int((raw_mib // 256) * 256))
    return auto_mib, f"自动预算 {auto_mib} MiB（总显存 {vtot} MiB）"


def _is_ngram_spec(spec_type):
    return str(spec_type or "").strip().lower() in {"ngram-simple", "ngram-mod"}


def _split_kv_cache_types(kv_cache_type):
    """Split logical KV cache preset into independent (-ctk, -ctv) types for llama.cpp."""
    kv = str(kv_cache_type or "q8_0").strip().lower()
    if kv == "k8v4":
        return "q8_0", "q4_0"
    if kv in {"q8_0", "q4_0", "f16"}:
        return kv, kv
    return "q8_0", "q8_0"


def _should_enable_speculative(
    *,
    mtp_draft_max,
    is_qwen4,
    builtin_mtp,
    external_mtp_path,
    spec_type="draft-mtp",
):
    eff_spec = str(spec_type or "draft-mtp").strip().lower()
    return bool(
        int(mtp_draft_max or 0) > 0
        and (is_qwen4 or builtin_mtp or bool(external_mtp_path) or _is_ngram_spec(eff_spec))
    )


_SLOT_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\.bin$")


def _sanitize_slot_filename(filename):
    fn = str(filename or "").strip()
    if (not fn) or ("/" in fn) or ("\\" in fn) or (".." in fn) or (not _SLOT_FILENAME_RE.fullmatch(fn)):
        raise ValueError(f"非法的 KV 快照文件名: {fn}")
    return fn


def _prune_slot_save_dir(slot_dir, max_bytes=2 * 1024 * 1024 * 1024):
    if not slot_dir or not os.path.isdir(slot_dir):
        return 0
    entries = []
    total = 0
    for fn in os.listdir(slot_dir):
        fp = os.path.join(slot_dir, fn)
        if not os.path.isfile(fp) or not fn.endswith(".bin"):
            continue
        try:
            st = os.stat(fp)
            entries.append((st.st_mtime, st.st_size, fp))
            total += st.st_size
        except OSError:
            continue
    entries.sort(key=lambda x: x[0])
    removed = 0
    for _, sz, fp in entries:
        if total <= int(max_bytes):
            break
        try:
            os.remove(fp)
            total -= sz
            removed += 1
        except OSError:
            continue
    return removed


def _assemble_llama_cmd(
    *,
    server_dir,
    model_file,
    model_alias,
    is_qwen4,
    use_ctx,
    ubatch,
    kv_cache_type,
    sampling_profile,
    cache_ram_mb,
    cache_reuse,
    n_parallel,
    use_mtp,
    mtp_draft_max,
    external_mtp_path,
    moe_cache_mib,
    moe_cache_cpu_share,
    port,
    enable_vision,
    mmproj_file,
    api_key,
    help_text="",
    lora_path="",
    lora_scale=1.0,
    spec_draft_p_min=None,
    model_family="",
    builtin_mtp=False,
    ple_file="",
    batch_size=2048,
    spec_type="draft-mtp",
    slot_save_path="",
):
    fam = str(model_family or ("qwen4" if is_qwen4 else "generic")).strip().lower()
    is_q4 = bool(is_qwen4 or fam == "qwen4")
    eff_batch = max(128, min(int(batch_size or 2048), 4096))
    eff_ubatch = max(128, min(int(ubatch or 1024), eff_batch))
    eff_spec_type = str(spec_type or "draft-mtp").strip().lower()
    if eff_spec_type not in {"draft-mtp", "draft-eagle3", "draft-dspark", "draft-dflash", "draft-dflash2", "ngram-simple", "ngram-mod"}:
        eff_spec_type = "draft-mtp"
    if eff_spec_type == "draft-dflash2" and help_text and ("draft-dflash2" not in help_text) and ("draft-dflash" in help_text):
        eff_spec_type = "draft-dflash"
    c = [
        f"{server_dir}/llama-server",
        "-m", model_file,
        "--alias", model_alias,
        "--load-mode", "mmap",
        "--fit", "off",
    ]
    if ple_file and ((not help_text) or ("--ple" in help_text)):
        c.extend(["--ple", ple_file])
    if is_q4 and ((not help_text) or ("--lazy-mode" in help_text)):
        c.extend(["--lazy-mode", "on"])
    if (not help_text) or ("--no-warmup" in help_text):
        c.append("--no-warmup")
    if is_q4:
        c.extend(["-ot", "per_layer_token_embd=CPU"])
    kv_k, kv_v = _split_kv_cache_types(kv_cache_type)
    eff_np = max(1, min(int(n_parallel or 1), 4))
    c.extend([
        "-ngl", "99",
        "-c", str(int(use_ctx)),
        "-np", str(eff_np),
        "-b", str(eff_batch),
        "-ub", str(eff_ubatch),
        "-ctk", kv_k,
        "-ctv", kv_v,
        "-fa", "on",
    ])
    eff_moe_mib = int(moe_cache_mib or 0)
    if eff_moe_mib > 0 and ((not help_text) or ("--moe-cache-mib" in help_text and ("-cmoe" in help_text or "--cpu-moe" in help_text))):
        c.extend(["-cmoe", "--moe-cache-mib", str(eff_moe_mib)])
        cpu_share = max(0.0, min(float(moe_cache_cpu_share or 0.0), 1.0))
        if cpu_share > 0.0 and ((not help_text) or ("--moe-cache-cpu-share" in help_text)):
            c.extend(["--moe-cache-cpu-share", f"{cpu_share:.2f}"])
    is_qwen_fam = bool(is_q4 or fam in {"qwen3.5", "qwen3.6"})
    if fam == "inkling2":
        c.extend([
            "--temp", "1.0",
            "--top-p", "1.0",
            "--top-k", "0",
            "--min-p", "0.0",
        ])
    elif fam == "lfm2":
        c.extend([
            "--temp", "0.1",
            "--top-k", "50",
            "--repeat-penalty", "1.05",
        ])
    elif fam == "muse_glimmer":
        c.extend([
            "--temp", "1.0",
            "--top-p", "0.95",
            "--top-k", "64",
        ])
    elif fam == "minicpm5":
        c.extend([
            "--temp", "0.6" if sampling_profile == "coding" else "1.0",
            "--top-p", "0.95",
            "--min-p", "0.0",
            "--repeat-penalty", "1.05",
        ])
    elif not is_qwen_fam:
        if sampling_profile == "coding":
            c.extend([
                "--temp", "0.4",
                "--top-p", "0.9",
                "--min-p", "0.01",
                "--presence-penalty", "0.0",
            ])
        else:
            c.extend([
                "--temp", "0.7",
                "--top-p", "0.95",
                "--min-p", "0.01",
                "--presence-penalty", "0.0",
            ])
    elif sampling_profile == "coding":
        c.extend([
            "--temp", "0.4",
            "--top-p", "0.9",
            "--min-p", "0.01",
            "--presence-penalty", "0.0",
        ])
        if (not help_text) or ("--chat-template-kwargs" in help_text):
            c.extend(["--chat-template-kwargs", '{"preserve_thinking": false}'])
    else:
        c.extend([
            "--temp", "0.7",
            "--top-p", "0.95",
            "--min-p", "0.01",
            "--presence-penalty", "1.5",
        ])
    if int(cache_ram_mb or 0) > 0 and ((not help_text) or ("--cache-ram" in help_text)):
        c.extend(["--cache-ram", str(int(cache_ram_mb))])
    if (not help_text) or ("--checkpoint-min-step" in help_text):
        c.extend(["--checkpoint-min-step", "4096"])
    has_vision_active = bool(enable_vision and mmproj_file)
    if is_q4 and ((not help_text) or ("--swa-full" in help_text)):
        c.append("--swa-full")
    if int(cache_reuse or 0) > 0 and (not has_vision_active) and ((not help_text) or ("--cache-reuse" in help_text)):
        c.extend(["--cache-reuse", str(int(cache_reuse))])
    if slot_save_path and ((not help_text) or ("--slot-save-path" in help_text)):
        c.extend(["--slot-save-path", str(slot_save_path)])
    is_ngram = _is_ngram_spec(eff_spec_type)
    mtp_capable = bool(is_q4 or builtin_mtp or external_mtp_path or is_ngram)
    # Guard: CPU-offloaded MoE experts (-cmoe --moe-cache-mib) + speculative drafting thrashes PCIe/RAM bus
    if use_mtp and mtp_capable and eff_moe_mib <= 0 and int(mtp_draft_max or 0) > 0 and ((not help_text) or ("--spec-type" in help_text)):
        c.extend(["--spec-type", eff_spec_type, "--spec-draft-n-max", str(int(mtp_draft_max))])
        if not is_ngram:
            default_p_min = 0.0 if eff_spec_type in {"draft-dspark", "draft-dflash", "draft-dflash2"} else 0.2
            raw_p_min = default_p_min if (spec_draft_p_min is None or str(spec_draft_p_min).strip() == "") else spec_draft_p_min
            try:
                parsed_p_min = float(raw_p_min)
                if parsed_p_min != parsed_p_min:
                    parsed_p_min = default_p_min
            except (TypeError, ValueError):
                parsed_p_min = default_p_min
            eff_p_min = round(max(0.0, min(parsed_p_min, 0.95)), 2)
            if eff_p_min > 0.0 and ((not help_text) or ("--spec-draft-p-min" in help_text)):
                c.extend(["--spec-draft-p-min", f"{eff_p_min:.2f}"])
            if (not help_text) or ("--cache-type-k-draft" in help_text):
                c.extend(["--cache-type-k-draft", kv_k])
            if (not help_text) or ("--cache-type-v-draft" in help_text):
                c.extend(["--cache-type-v-draft", kv_v])
            if external_mtp_path:
                c.extend(["-md", external_mtp_path])
                if (not help_text) or ("--gpu-layers-draft" in help_text) or ("-ngld" in help_text):
                    c.extend(["-ngld", "99"])
    c.extend([
        "--jinja",
        "--host", "127.0.0.1",
        "--port", str(int(port)),
    ])
    if has_vision_active:
        c.extend(["--mmproj", mmproj_file])
        if fam == "muse_glimmer" and ((not help_text) or ("--image-max-tokens" in help_text)):
            c.extend(["--image-max-tokens", "4096"])
    if lora_path:
        eff_scale = max(0.1, min(float(lora_scale or 1.0), 2.0))
        if abs(eff_scale - 1.0) > 1e-3 and ((not help_text) or ("--lora-scaled" in help_text)):
            c.extend(["--lora-scaled", f"{lora_path}:{eff_scale:.2f}"])
        elif (not help_text) or ("--lora" in help_text):
            c.extend(["--lora", lora_path])
    if api_key:
        c.extend(["--api-key", api_key])
    return c


def _gpu_ram_stats():
    stats = {"gpu_name": "", "vram_used_mb": 0, "vram_total_mb": 0, "driver_version": "", "ram_used_gb": 0.0, "ram_total_gb": 0.0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 3:
            stats["gpu_name"] = parts[0]
            stats["vram_used_mb"] = int(float(parts[1]))
            stats["vram_total_mb"] = int(float(parts[2]))
        if len(parts) >= 4:
            stats["driver_version"] = parts[3]
    except Exception:
        pass
    try:
        out = subprocess.check_output(["free", "-m"], text=True, timeout=5)
        for line in out.splitlines():
            if line.startswith("Mem:"):
                cols = line.split()
                if len(cols) >= 3:
                    stats["ram_total_gb"] = round(int(cols[1]) / 1024.0, 2)
                    stats["ram_used_gb"] = round(int(cols[2]) / 1024.0, 2)
                break
    except Exception:
        pass
    return stats


def write_status(stage, message, **extra):
    payload = {
        "stage": stage,
        "message": message,
        "deploy_id": str(CFG.get("deploy_id") or ""),
        "updated_at": time.time(),
        "pid": os.getpid(),
        "llama_tag": str(CFG.get("llama_tag") or "b13721"),
        "quant": CFG.get("quant", "UD-IQ2_XXS"),
        "ctx_size": int(CFG.get("ctx_size", 8192)),
        "enable_vision": bool(CFG.get("enable_vision", False)),
        "mtp_draft_max": int(CFG.get("mtp_draft_max", 3 if (CFG.get("builtin_mtp") or CFG.get("is_qwen4", True)) else 0)),
        "mtp_model_file": str(CFG.get("mtp_model_file") or ""),
        "lora_file": str(CFG.get("lora_file") or ""),
        "kv_cache_type": str(CFG.get("kv_cache_type") or "q8_0"),
        "sampling_profile": str(CFG.get("sampling_profile") or "chat"),
        "cache_ram_mb": int(CFG.get("cache_ram_mb") or 2048),
        "cache_reuse": int(CFG.get("cache_reuse") if CFG.get("cache_reuse") is not None else 256),
        "slot_save_path": str(CFG.get("slot_save_path") or ""),
        "slot_save_enabled": bool(CFG.get("slot_save_path")),
        "moe_cache_enabled": bool(CFG.get("moe_cache_enabled", False)),
        "moe_cache_mib": int(CFG.get("moe_cache_mib") or 0),
        "moe_cache_cpu_share": float(CFG.get("moe_cache_cpu_share") or 0.0),
        "n_parallel": int(CFG.get("n_parallel") or 1),
        "port": int(CFG.get("llama_port", 8081)),
        "model_alias": CFG.get("model_alias", "qwen4-35b-a3b"),
        **_gpu_ram_stats(),
        **extra,
    }
    tmp = STATUS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, STATUS_FILE)


def _format_eta(sec):
    try:
        s = max(0, int(round(float(sec))))
    except Exception:
        return "--"
    if s < 60:
        return f"{s}秒"
    m, rem = divmod(s, 60)
    if m < 60:
        return f"{m}分{rem:02d}秒"
    h, m = divmod(m, 60)
    return f"{h}小时{m:02d}分"


def _dir_bytes(path):
    total = 0
    if not path or not os.path.isdir(path):
        return 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return total


def _file_or_part_bytes(paths):
    total = 0
    for p in paths:
        for cand in (p, p + ".part"):
            try:
                if os.path.isfile(cand):
                    total += os.path.getsize(cand)
            except OSError:
                pass
    return total


def _snapshot_download_with_progress(
    repo_id,
    allow_patterns,
    local_dir,
    label,
    *,
    ignore_patterns=None,
    overall_start=15.0,
    overall_end=60.0,
):
    from huggingface_hub import HfApi, snapshot_download

    expected_total_bytes = 0
    already_done_bytes = 0
    try:
        info = HfApi().repo_info(repo_id=repo_id, files_metadata=True)
        for sib in (getattr(info, "siblings", None) or []):
            rfn = str(getattr(sib, "rfilename", "") or "")
            if not rfn:
                continue
            if allow_patterns and not any(fnmatch.fnmatch(rfn, pat) for pat in allow_patterns):
                continue
            if ignore_patterns and any(fnmatch.fnmatch(rfn, pat) for pat in ignore_patterns):
                continue
            sz = int(getattr(sib, "size", 0) or 0)
            if sz <= 0:
                continue
            expected_total_bytes += sz
            loc_fp = os.path.join(local_dir, rfn)
            try:
                if os.path.isfile(loc_fp) and os.path.getsize(loc_fp) >= sz:
                    already_done_bytes += sz
            except OSError:
                pass
    except Exception:
        expected_total_bytes = 0
        already_done_bytes = 0

    if expected_total_bytes > 0 and already_done_bytes >= expected_total_bytes:
        tot_gb = expected_total_bytes / (1024 ** 3)
        write_status(
            "downloading_model",
            f"复用节点缓存的 {label}（{tot_gb:.2f} GB，免重复下载）...",
            progress={
                "phase": "downloading_model",
                "phase_label": "核验缓存权重",
                "percent": 100.0,
                "done_bytes": expected_total_bytes,
                "total_bytes": expected_total_bytes,
                "speed_mbps": 0.0,
                "eta_sec": 0,
                "elapsed_sec": 0,
                "overall_percent": round(overall_end, 1),
            },
        )
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_dir=local_dir,
        )
        return

    pre_dir_bytes = _dir_bytes(local_dir)
    started_at = time.monotonic()
    samples = [(started_at, 0)]
    stop_ev = threading.Event()

    def _emit(cur_done, now_ts, final=False):
        elapsed = max(0.0, now_ts - started_at)
        delta_new = max(0, cur_done - already_done_bytes)
        samples.append((now_ts, delta_new))
        while len(samples) > 2 and (now_ts - samples[0][0]) > 18.0:
            samples.pop(0)
        dt = max(0.1, samples[-1][0] - samples[0][0])
        db = max(0, samples[-1][1] - samples[0][1])
        speed_bps = (db / dt) if dt >= 0.5 else 0.0
        speed_mbs = speed_bps / (1024 ** 2)
        if expected_total_bytes > 0:
            capped = expected_total_bytes if final else min(cur_done, expected_total_bytes)
            pct = 100.0 if final else min(99.9, (capped / expected_total_bytes) * 100.0)
            rem_bytes = max(0, expected_total_bytes - capped)
            eta_sec = int(rem_bytes / speed_bps) if (not final and speed_bps > 102400) else (0 if final else None)
            eta_part = f" · 预计剩余 {_format_eta(eta_sec)}" if eta_sec is not None else f" · 已耗时 {_format_eta(elapsed)}"
            speed_part = f" · {speed_mbs:.1f} MB/s" if speed_mbs >= 0.1 else ""
            msg = f"正在下载 {label}：{capped / (1024 ** 3):.2f} / {expected_total_bytes / (1024 ** 3):.2f} GB（{pct:.1f}%{speed_part}{eta_part}）"
            overall = overall_start + (overall_end - overall_start) * (pct / 100.0)
            prog = {
                "phase": "downloading_model",
                "phase_label": "下载模型权重",
                "percent": round(pct, 1),
                "done_bytes": int(capped),
                "total_bytes": int(expected_total_bytes),
                "speed_mbps": round(speed_mbs, 1),
                "eta_sec": eta_sec,
                "elapsed_sec": int(elapsed),
                "overall_percent": round(overall, 1),
            }
        else:
            speed_part = f" · {speed_mbs:.1f} MB/s" if speed_mbs >= 0.1 else ""
            msg = f"正在下载 {label}：已拉取 {cur_done / (1024 ** 3):.2f} GB（已耗时 {_format_eta(elapsed)}{speed_part}）"
            est_pct = 100.0 if final else min(95.0, (elapsed / 240.0) * 100.0)
            overall = overall_start + (overall_end - overall_start) * (est_pct / 100.0)
            prog = {
                "phase": "downloading_model",
                "phase_label": "下载模型权重",
                "percent": round(est_pct, 1),
                "done_bytes": int(cur_done),
                "total_bytes": 0,
                "speed_mbps": round(speed_mbs, 1),
                "eta_sec": None,
                "elapsed_sec": int(elapsed),
                "overall_percent": round(overall, 1),
            }
        write_status("downloading_model", msg, progress=prog)

    def _monitor():
        _emit(already_done_bytes, time.monotonic(), final=False)
        while not stop_ev.wait(3.0):
            cur_delta = max(0, _dir_bytes(local_dir) - pre_dir_bytes)
            _emit(already_done_bytes + cur_delta, time.monotonic(), final=False)

    mon = threading.Thread(target=_monitor, name="hf-dl-progress", daemon=True)
    mon.start()
    try:
        snapshot_download(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            ignore_patterns=ignore_patterns,
            local_dir=local_dir,
        )
    finally:
        stop_ev.set()
        mon.join(timeout=2.0)
    final_done = expected_total_bytes or (already_done_bytes + max(0, _dir_bytes(local_dir) - pre_dir_bytes))
    _emit(final_done, time.monotonic(), final=True)


def run_step(cmd, env=None):
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if proc.returncode != 0:
        tail = (proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"命令失败 (code={proc.returncode}): {' '.join(cmd)} | {tail}")


def _ensure_hf_transfer_deps():
    try:
        import huggingface_hub as _hh  # noqa: F401
        import hf_transfer as _ht  # noqa: F401
    except Exception:
        pip_stop = threading.Event()
        pip_t0 = time.monotonic()

        def _pip_mon():
            while not pip_stop.wait(4.0):
                el = int(time.monotonic() - pip_t0)
                write_status(
                    "downloading_model",
                    f"正在安装高速下载依赖 huggingface_hub + hf_transfer（首次约需 15~25 秒，已耗时 {_format_eta(el)}）...",
                    progress={"phase": "downloading_model", "phase_label": "安装下载组件", "elapsed_sec": el, "overall_percent": 16.0},
                )

        pt = threading.Thread(target=_pip_mon, daemon=True)
        pt.start()
        try:
            run_step([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_transfer"])
        finally:
            pip_stop.set()
            pt.join(timeout=2.0)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    # huggingface_hub >= 1.x: hf_transfer deprecated, Xet high-throughput mode replaces it
    os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"


def _parse_driver_version(ver):
    s = str(ver or "").strip()
    m = re.match(r"^(\d+)(?:\.(\d+))?", s)
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2) or 0))


def _select_strata_cuda_mode(driver_version, gpu_name=""):
    drv = _parse_driver_version(driver_version)
    raw = str(driver_version or "").strip() or "未知"
    if drv < (575, 51):
        return ("fallback", f"当前 Colab 节点驱动版本过旧（{raw} < 575.51），自动回退至 llama.cpp 继续部署")
    gpu_raw = str(gpu_name or "").strip()
    gpu_up = gpu_raw.upper()
    if "V100" in gpu_up:
        return (
            "cuda12",
            f"检测到 {gpu_raw}（Strata CUDA 13 引擎包缺少 sm_70 内核），自动启用 Strata CUDA 12 兼容引擎 (STRATA_CUDA=12)",
        )
    if drv >= (580, 65):
        return ("cuda13", f"节点驱动 {raw} >= 580.65，启用 Strata 默认 CUDA 13 引擎")
    return ("cuda12", f"节点驱动 {raw}（575.51~580.64），自动启用 Strata CUDA 12 兼容引擎 (STRATA_CUDA=12)")


def _locate_strata_bin():
    for cand in (
        shutil.which("strata"),
        os.path.expanduser("~/.local/bin/strata"),
        "/usr/local/bin/strata",
        f"{STRATA_ENV}/bin/strata",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return ""


def _locate_strata_bundle(strata_bin):
    real_bin = os.path.realpath(str(strata_bin or "")) if strata_bin else ""
    candidates = []
    if real_bin:
        candidates.append(os.path.dirname(os.path.dirname(real_bin)))
    candidates.append(os.path.expanduser("~/.local/share/strata/terminal/current"))
    term_root = ""
    for cand in candidates:
        if cand and os.path.isfile(os.path.join(cand, "setup.py")):
            term_root = cand
            break
    if not term_root and candidates:
        term_root = candidates[0]
    setup_py = os.path.join(term_root, "setup.py") if term_root else ""
    bundled_py = ""
    for py_cand in (
        os.path.join(term_root, "python", "bin", "python3") if term_root else "",
        os.path.join(term_root, "python", "bin", "python") if term_root else "",
        sys.executable,
    ):
        if py_cand and os.path.isfile(py_cand):
            bundled_py = py_cand
            break
    return term_root, bundled_py or sys.executable, setup_py


def _map_strata_kv(kv_cache_type):
    kv = str(kv_cache_type or "q4_0").strip().lower()
    mapping = {
        "q8_0": "int8",
        "int8": "int8",
        "f16": "fp16",
        "fp16": "fp16",
        "q4_0": "q4_0",
        "k8v4": "k8v4",
    }
    return mapping.get(kv, "q4_0")


def _select_strata_native_build(vram_total_mb, quant):
    q_low = str(quant or "").strip().lower()
    if any(tok in q_low for tok in ("iq2", "q2_", "compact")):
        return "Compact"
    vram = int(vram_total_mb or 0)
    if vram >= 32000:
        return "Ultra"
    if vram >= 22000:
        return "Balanced"
    return "Compact"


def _resolve_strata_native_spec(vram_total_mb, quant, model_repo="", qwen4_variant="", strata_pack_tier="auto"):
    """Resolve exact HuggingFace repo, .strata pack file, and MTP sidecar for native Strata launch."""
    tier = _select_strata_native_build(vram_total_mb, quant)
    repo_low = str(model_repo or "").strip().lower()
    var_low = str(qwen4_variant or "").strip().lower()
    is_unbound = (var_low == "unbound") or ("unbound" in repo_low and "nokeepai/" in repo_low)
    if is_unbound:
        return {
            "repo_id": "nokeepai/Qwen4-35B-A3B-Unbound-Strata",
            "tier": tier,
            "pack_label": f"Unbound {tier}",
            "remote_pack_file": f"Qwen4-35B-A3B-Unbound-{tier}.strata",
            "remote_mtp_file": "Qwen4-35B-A3B-Unbound-MTP.strata",
            "is_unbound": True,
        }
    req_tier = str(strata_pack_tier or "auto").strip().lower()
    vram = int(vram_total_mb or 0)
    use_v3 = (req_tier == "v3") or (req_tier == "auto" and vram >= 22000)
    if use_v3 and tier in {"Compact", "Balanced"}:
        pack_file = f"Qwen4-35B-A3B-{tier}-v3.strata"
        pack_label = f"{tier}-v3"
    else:
        pack_file = f"Qwen4-35B-A3B-{tier}.strata"
        pack_label = tier
    return {
        "repo_id": "strata-engine/Qwen4-35B-A3B-Strata",
        "tier": tier,
        "pack_label": pack_label,
        "remote_pack_file": pack_file,
        "remote_mtp_file": "Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata",
        "is_unbound": False,
    }


def _find_strata_q4_lite_exe(strata_home):
    """Locate unified `strata` binary (0.1.89/0.1.91+) or legacy `strata-q4-lite` under strata_home."""
    legacy = ""
    for root_d, _, fnames in os.walk(strata_home):
        for fn in fnames:
            cand = os.path.join(root_d, fn)
            if not os.path.isfile(cand):
                continue
            if fn == "strata":
                return cand
            if fn == "strata-q4-lite" and not legacy:
                legacy = cand
    return legacy


STRATA_PINNED_TAG = "v0.2.41"
STRATA_PINNED_ENGINE_VER = "0.1.93"
STRATA_PINNED_FEED_BASE = f"https://github.com/Niko1221/Strata/releases/download/{STRATA_PINNED_TAG}"


def _resolve_strata_q4_lite_asset_url(cuda_mode="cuda13"):
    """Resolve Linux x86_64 CUDA strata-q4-lite tarball URL pinned to STRATA_PINNED_TAG -> recent releases -> pinned fallback."""
    cm = "cuda12" if str(cuda_mode or "").strip().lower() == "cuda12" else "cuda13"
    suffix = f"-linux-x86_64-cuda-{cm}.tar.gz"
    fallback = f"{STRATA_PINNED_FEED_BASE}/strata-q4-lite-{STRATA_PINNED_ENGINE_VER}{suffix}"
    headers = {"User-Agent": "colab-qwen4-studio"}

    def _ver_key(ver_text, fallback_text=""):
        for src in (ver_text, fallback_text):
            m = re.search(r"(?:strata-q4-lite-)?v?(\d+(?:\.\d+)+)", str(src or "").strip())
            if m:
                try:
                    return tuple(int(p) for p in m.group(1).split("."))
                except ValueError:
                    pass
        return ()

    # 1) Prefer pinned strata-feed.json manifest (survives releases that omit Linux CUDA assets or ship broken Terminal)
    try:
        req = urllib.request.Request(
            f"{STRATA_PINNED_FEED_BASE}/strata-feed.json",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            feed = json.loads(resp.read().decode("utf-8", errors="replace"))
        app_info = feed.get("app") if isinstance(feed, dict) else None
        app_ver = str(app_info.get("version") or "").strip().lstrip("v") if isinstance(app_info, dict) else ""
        base_dl = (
            f"https://github.com/Niko1221/Strata/releases/download/v{app_ver}/"
            if app_ver
            else f"{STRATA_PINNED_FEED_BASE}/"
        )
        shape_engines = feed.get("shape_engines") if isinstance(feed, dict) else None
        packages = shape_engines.get("packages") if isinstance(shape_engines, dict) else None
        if isinstance(packages, list):
            candidates = []
            for idx, pkg in enumerate(packages):
                if not isinstance(pkg, dict):
                    continue
                if (
                    str(pkg.get("shape") or "").strip().lower() == "q4_lite"
                    and str(pkg.get("platform") or "").strip().lower() == "linux-x86_64"
                    and str(pkg.get("backend") or "").strip().lower() == "cuda"
                    and str(pkg.get("variant") or "").strip().lower() == cm
                ):
                    raw_url = str(pkg.get("url") or pkg.get("download_url") or pkg.get("browser_download_url") or "").strip()
                    if raw_url:
                        url = raw_url if raw_url.startswith(("http://", "https://")) else (base_dl + raw_url.lstrip("/"))
                        fname = str(pkg.get("filename") or pkg.get("name") or "").strip() or os.path.basename(url.split("?")[0])
                        candidates.append((_ver_key(pkg.get("version"), fname), idx, url, fname))
            if candidates:
                _, _, best_url, best_fname = max(candidates, key=lambda item: (item[0], item[1]))
                return best_url, best_fname
    except Exception:
        pass
    # 2) Fallback: scan recent GitHub releases (?per_page=10) and pick highest matching version
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/Niko1221/Strata/releases?per_page=10",
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            rels = json.loads(resp.read().decode("utf-8", errors="replace"))
        if isinstance(rels, list):
            candidates = []
            for r_idx, rel in enumerate(rels):
                if not isinstance(rel, dict) or rel.get("draft"):
                    continue
                for asset in (rel.get("assets") or []):
                    if not isinstance(asset, dict):
                        continue
                    name = str(asset.get("name") or "")
                    url = str(asset.get("browser_download_url") or "")
                    if name.startswith("strata-q4-lite-") and name.endswith(suffix) and url:
                        candidates.append((_ver_key("", name), -r_idx, url, name))
            if candidates:
                _, _, best_url, best_name = max(candidates, key=lambda item: (item[0], item[1]))
                return best_url, best_name
    except Exception:
        pass
    return fallback, os.path.basename(fallback)


def _download_strata_q4_lite_engine(strata_home, cuda_mode="cuda13"):
    """Directly download & extract strata-q4-lite engine binary from GitHub Releases for custom .strata packs."""
    existing = _find_strata_q4_lite_exe(strata_home)
    if existing:
        return existing
    url, fname = _resolve_strata_q4_lite_asset_url(cuda_mode)
    eng_dir = os.path.join(strata_home, "engines", "q4-lite")
    os.makedirs(eng_dir, exist_ok=True)
    tgz_path = os.path.join(eng_dir, fname)
    write_status(
        "downloading_engine",
        f"正在直接拉取 Strata 推理引擎 {fname}（跳过官方包哈希校验）...",
        engine="strata",
        progress={"phase": "downloading_engine", "phase_label": "下载 Strata 引擎", "percent": 30.0, "overall_percent": 62.0},
    )
    subprocess.run(
        ["curl", "-fSL", "--retry", "3", "--connect-timeout", "15", "--max-time", "300", "-o", tgz_path, url],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=320,
        check=True,
    )
    subprocess.run(
        ["tar", "-xzf", tgz_path, "-C", eng_dir],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=180,
        check=True,
    )
    try:
        os.remove(tgz_path)
    except OSError:
        pass
    exe_path = _find_strata_q4_lite_exe(strata_home)
    if exe_path:
        try:
            os.chmod(exe_path, 0o755)
        except OSError:
            pass
    return exe_path


def _prepare_strata_converted_tokenizer(bundled_py, setup_py, raw_tok_dir, out_parent):
    """Convert raw HF tokenizer files into Strata's serve format (vocab.json + merges.txt + token_type.json) via Strata's own strata_tokenizer.extract_hf."""
    out_tok = os.path.join(out_parent, "tokenizer")
    if os.path.isfile(os.path.join(out_tok, "vocab.json")):
        return out_tok
    os.makedirs(out_parent, exist_ok=True)
    strata_root = os.path.dirname(os.path.abspath(setup_py))
    tools_dir = os.path.join(strata_root, "tools")
    conv_code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {tools_dir!r}); sys.path.insert(0, {strata_root!r}); "
        "import strata_tokenizer; "
        f"strata_tokenizer.extract_hf(Path({raw_tok_dir!r}), Path({out_parent!r}), pre='qwen35')"
    )
    subprocess.run(
        [bundled_py, "-c", conv_code],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
        check=True,
    )
    return out_tok if os.path.isfile(os.path.join(out_tok, "vocab.json")) else raw_tok_dir


def _build_custom_strata_run_config(
    *,
    strata_home,
    exe_path,
    pack_path,
    ple_path,
    mtp_path,
    vision_path,
    tokenizer_dir,
    model_alias,
    ctx_size,
    kv_cache_type,
    strata_mtp_spec=2,
    api_key="",
    cwd="",
    port=8081,
    strata_build="Compact",
    n_parallel=1,
    strata_ple_mode="mmap",
):
    """Build a direct Strata run_config.json for third-party/v3 .strata packs, matching setup.py:13328."""
    os.makedirs(strata_home, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(model_alias or "qwen4-custom")).strip("-").lower()[:40] or "qwen4-custom"
    cfg_path = os.path.join(strata_home, f"strata-qwen4-35b-a3b-custom-{slug}.json")
    tier_low = str(strata_build or "Compact").strip().lower()
    if tier_low not in {"compact", "balanced", "ultra"}:
        tier_low = "compact"
    canonical_model_name = f"qwen4-35b-a3b-{tier_low}"
    exe_base = os.path.basename(str(exe_path or "")).lower()
    is_unified_strata = exe_base in {"strata", "strata.exe"}
    model_flag = "--native" if is_unified_strata else "--model"
    ctx_flag = "--max-context" if is_unified_strata else "--max-ctx"
    eff_spec = max(2, min(int(strata_mtp_spec or 2), 5))
    eff_ple_mode = str(strata_ple_mode or "mmap").strip().lower()
    if eff_ple_mode not in {"mmap", "ram", "auto"}:
        eff_ple_mode = "mmap"
    try:
        eff_parallel = max(1, min(int(n_parallel or 1), 4))
    except (TypeError, ValueError):
        eff_parallel = 1
    args = [
        model_flag, str(pack_path),
        "--ple-gguf", str(ple_path),
        ctx_flag, str(int(ctx_size)),
    ]
    if eff_ple_mode == "ram":
        args.append("--ple-ram")
    elif eff_ple_mode == "mmap":
        args.extend(["--ple-io", "mmap"])
    if is_unified_strata:
        args.extend(["--spec", str(eff_spec)])
    kv_low = str(kv_cache_type or "").strip().lower()
    if kv_low in {"q8_0", "int8", "f16", "fp16", "k8v4"}:
        args.extend(["--kv", _map_strata_kv(kv_low)])
    if vision_path and os.path.isfile(vision_path):
        args.extend(["--vision", str(vision_path)])
    exe_dir = os.path.dirname(str(exe_path))
    alias_clean = str(model_alias or "").strip()
    aliases = [alias_clean] if (alias_clean and alias_clean != canonical_model_name) else []
    cfg = {
        "family": "qwen4-35b-a3b",
        "exe": str(exe_path),
        "arch": "qwen4exp_q4_lite",
        "model": str(pack_path),
        "model_name": canonical_model_name,
        "aliases": aliases,
        "tokenizer": str(tokenizer_dir),
        "cwd": str(cwd or exe_dir),
        "lib_dirs": [exe_dir] if exe_dir else [],
        "port": int(port or 8081),
        "parallel": eff_parallel,
        "qwen4_mtp": str(mtp_path or ""),
        "drafting": "mtp" if mtp_path else "off",
        "mtp": bool(mtp_path),
        "qwen4_mtp_mode": "on" if mtp_path else "off",
        "qwen4_mtp_spec": eff_spec if mtp_path else 0,
        "args": args,
    }
    if api_key:
        cfg["api_key"] = str(api_key)
    tmp_p = cfg_path + ".tmp"
    with open(tmp_p, "w", encoding="utf-8") as wf:
        json.dump(cfg, wf, ensure_ascii=False, indent=2)
    os.replace(tmp_p, cfg_path)
    return cfg_path, cfg


_QWEN4_ENGRAM_SKIP_SHARD2_REPOS = frozenset({
    "unsloth/qwen4-35b-a3b-gguf",
    "sc117/qwen4-35b-a3b-abliterated-ud-gguf",
    "nokeepai/qwen4-35b-a3b-unbound-gguf",
    "atomicchat/qwen4-35b-a3b-uncensored-gguf",
    "os-software/qwen4-35b-a3b-uncensored-heretic-v2-gguf",
    "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf",
})

_QWEN4_SHARED_ENGRAM_SPECS = {
    "q8_0": {
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "rel_path": "engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file",
        "size_gb": 20.3,
        "min_valid_bytes": int(15 * 1024**3),
        "label": "高准确 Q8_0 (20.3G)",
    },
    "bf16": {
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "rel_path": "engram/Qwen4-35B-A3B-engram-BF16.gguf_file",
        "size_gb": 38.2,
        "min_valid_bytes": int(30 * 1024**3),
        "label": "满血无损 BF16 (38.2G)",
    },
}


def _apply_engram_skip_shard2_filters(model_repo, patterns, qwen4_engram_precision, ignore_patterns=None):
    """When Q8_0/BF16 shared Engram is selected on whitelisted repos, skip 00002-of-00002.gguf and repo engram/ngram."""
    prec = str(qwen4_engram_precision or "default").strip().lower()
    repo_low = str(model_repo or "").strip().lower()
    base_patterns = list(patterns or [])
    base_ignores = list(ignore_patterns or [])
    if prec not in _QWEN4_SHARED_ENGRAM_SPECS or repo_low not in _QWEN4_ENGRAM_SKIP_SHARD2_REPOS:
        return base_patterns, base_ignores, False
    filtered = []
    for p in base_patterns:
        pl = str(p or "").strip().lower().replace("\\", "/")
        if not pl:
            continue
        if "00002-of-00002" in pl or pl.startswith(("ngram/", "engram/")) or "/ngram/" in pl or "/engram/" in pl:
            continue
        filtered.append(p)
    if not filtered:
        filtered = base_patterns
    extra_ignores = [
        "*-00002-of-00002.gguf",
        "*/*-00002-of-00002.gguf",
        "ngram/*",
        "engram/*",
    ]
    merged_ignores = list(base_ignores)
    for ig in extra_ignores:
        if ig not in merged_ignores:
            merged_ignores.append(ig)
    return filtered, merged_ignores, True


def _ensure_engram_gguf_symlink(engram_path):
    """Create a sibling .gguf symlink next to .gguf_file for double safety with tooling expecting .gguf."""
    if not engram_path or not str(engram_path).lower().endswith(".gguf_file"):
        return ""
    link_path = str(engram_path)[:-len("_file")]
    if os.path.exists(link_path) or os.path.islink(link_path):
        return link_path
    try:
        os.symlink(engram_path, link_path)
        return link_path
    except OSError:
        return ""


class _EngramDiskSpaceError(RuntimeError):
    """Raised when Colab node disk space is insufficient for shared Qwen4 Q8_0/BF16 Engram."""


def _cleanup_stale_shared_engram_symlinks(repo_model_dir):
    """Remove stale 00002-of-00002.gguf symlinks pointing into _shared_qwen4_engram when returning to default precision."""
    if not repo_model_dir or not os.path.isdir(repo_model_dir):
        return
    for root_d, _, fnames in os.walk(repo_model_dir):
        for fn in fnames:
            if not fn.lower().endswith("-00002-of-00002.gguf"):
                continue
            fp = os.path.join(root_d, fn)
            if os.path.islink(fp):
                try:
                    target = os.readlink(fp)
                    if "_shared_qwen4_engram" in target.replace("\\", "/"):
                        os.unlink(fp)
                except OSError:
                    pass


def _ensure_shared_qwen4_engram_file(precision, prune_fn=None):
    """Ensure shared Qwen4 Q8_0/BF16 Engram file exists under {MODEL_DIR}/_shared_qwen4_engram with disk pre-check."""
    prec = str(precision or "default").strip().lower()
    spec = _QWEN4_SHARED_ENGRAM_SPECS.get(prec)
    if not spec:
        return ""
    shared_dir = f"{MODEL_DIR}/_shared_qwen4_engram"
    os.makedirs(shared_dir, exist_ok=True)
    rel_path = spec["rel_path"]
    target_path = os.path.join(shared_dir, rel_path)
    min_valid = int(spec["min_valid_bytes"])
    if os.path.isfile(target_path) and os.path.getsize(target_path) >= min_valid:
        link_path = _ensure_engram_gguf_symlink(target_path)
        write_status(
            "downloading_model",
            f"复用节点缓存的共享 Qwen4 Engram 知识表（{spec['label']} · 免重复下载）...",
            progress={"phase": "downloading_model", "phase_label": f"复用共享 Engram ({prec.upper()})", "percent": 100.0, "overall_percent": 58.0},
        )
        return link_path if (link_path and os.path.isfile(link_path)) else target_path

    need_gb = float(spec["size_gb"]) + 2.0
    try:
        free_gb = shutil.disk_usage(MODEL_DIR).free / (1024 ** 3)
    except Exception:
        free_gb = need_gb + 1.0
    if free_gb < need_gb and callable(prune_fn):
        try:
            prune_fn(min_free_gb=need_gb)
        except Exception:
            pass
        try:
            free_gb = shutil.disk_usage(MODEL_DIR).free / (1024 ** 3)
        except Exception:
            pass
    if free_gb < need_gb:
        raise _EngramDiskSpaceError(
            f"节点剩余磁盘空间不足以拉取共享 Qwen4 Engram 知识表（{spec['label']}）："
            f"当前仅剩 {free_gb:.1f} GiB，需至少 {need_gb:.1f} GiB（请切回「默认极速 (10.7G)」或使用 Pro 高配磁盘节点）"
        )

    write_status(
        "downloading_model",
        f"正在拉取共享 Qwen4 Engram 知识表（{spec['label']} · 首次拉取后同节点切换不同 Qwen4 版本直接复用）...",
        progress={"phase": "downloading_model", "phase_label": f"下载共享 Engram ({prec.upper()})", "percent": 2.0, "overall_percent": 54.0},
    )
    _snapshot_download_with_progress(
        repo_id=spec["repo_id"],
        allow_patterns=[rel_path],
        local_dir=shared_dir,
        label=f"共享 Qwen4 Engram ({spec['label']})",
        overall_start=54.0,
        overall_end=60.0,
    )
    if not (os.path.isfile(target_path) and os.path.getsize(target_path) >= min_valid):
        raise RuntimeError(f"共享 Qwen4 Engram 文件下载不完整或缺失：{target_path}")
    link_path = _ensure_engram_gguf_symlink(target_path)
    return link_path if (link_path and os.path.isfile(link_path)) else target_path


def _find_external_ple_file(repo_model_dir, model_file):
    if not repo_model_dir or not os.path.isdir(repo_model_dir):
        return ""
    if model_file:
        base1 = os.path.basename(model_file)
        idx_tag = base1.lower().find("-00001-of-")
        if idx_tag > 0:
            prefix = base1[:idx_tag]
            dir1 = os.path.dirname(model_file)
            try:
                for fn in os.listdir(dir1):
                    if fn != base1 and fn.startswith(prefix) and re.search(r"-\d{5}-of-\d{5}\.gguf$", fn, re.I):
                        return ""
            except OSError:
                pass
    cands = []
    for root_d, _, fnames in os.walk(repo_model_dir):
        rel_dir = os.path.relpath(root_d, repo_model_dir).replace("\\", "/").lower()
        in_ngram_dir = rel_dir in {"ngram", "engram"} or rel_dir.startswith("ngram/") or rel_dir.startswith("engram/")
        for fn in fnames:
            low = fn.lower()
            if (not (low.endswith(".gguf") or low.endswith(".gguf_file"))) or "mmproj" in low or "lora" in low or low.startswith(("mtp-", "dspark-", "dflash-", "eagle3-")) or "-dflash-" in low:
                continue
            if in_ngram_dir or "ngram" in low or "engram" in low:
                fp = os.path.join(root_d, fn)
                if os.path.abspath(fp) != os.path.abspath(model_file or ""):
                    cands.append(fp)
    if not cands:
        return ""
    cands.sort(
        key=lambda p: (
            0 if "q8_0" in os.path.basename(p).lower() else (1 if ("iq4" in os.path.basename(p).lower() or "q4" in os.path.basename(p).lower()) else (2 if "bf16" in os.path.basename(p).lower() else 3)),
            p,
        )
    )
    return cands[0]


def _resolve_gguf_shards(repo_model_dir, quant):
    all_ggufs = []
    for root_d, _, fnames in os.walk(repo_model_dir):
        rel_dir = os.path.relpath(root_d, repo_model_dir).replace("\\", "/").lower()
        if (
            rel_dir in {"mtp", "dspark", "ngram", "engram"}
            or rel_dir.startswith(("mtp/", "dspark/", "ngram/", "engram/"))
            or "/mtp/" in f"/{rel_dir}/"
            or "/dspark/" in f"/{rel_dir}/"
            or "/dflash/" in f"/{rel_dir}/"
            or "/comparison/" in f"/{rel_dir}/"
        ):
            continue
        for fn in fnames:
            low = fn.lower()
            if not low.endswith(".gguf") or "mmproj" in low or "lora" in low or low.startswith(("mtp-", "dspark-", "dflash-", "eagle3-")) or "-dflash-" in low or "ngram" in low or "engram" in low:
                continue
            all_ggufs.append(os.path.join(root_d, fn))
    all_ggufs.sort()
    q_low = str(quant or "").strip().lower()
    q_matched = []
    if q_low:
        if "/" in q_low:
            q_dir, q_tail = q_low.rsplit("/", 1)
            q_tail_pat = re.compile(rf"(?:^|(?<!ud)(?<!ad)(?<!rco)[-_/\.]|/){re.escape(q_tail)}(?:$|[-_/\.])")
            q_matched = [
                p for p in all_ggufs
                if os.path.relpath(p, repo_model_dir).replace("\\", "/").lower().startswith(q_dir + "/")
                and q_tail_pat.search(os.path.basename(p).lower())
            ]
        else:
            q_matched = [
                p for p in all_ggufs
                if q_low in os.path.relpath(p, repo_model_dir).replace("\\", "/").lower().split("/")[:-1]
            ]
            if not q_matched:
                q_pat = re.compile(rf"(?:^|(?<!ud)(?<!ad)(?<!rco)[-_/\.]|/){re.escape(q_low)}(?:$|[-_/\.])")
                q_matched = [
                    p for p in all_ggufs
                    if q_pat.search(os.path.relpath(p, repo_model_dir).replace("\\", "/").lower())
                ]
        if not q_matched:
            q_matched = [p for p in all_ggufs if q_low in p.lower()]
    pool = q_matched or all_ggufs
    if not pool:
        return "", ""
    first_shards = [p for p in pool if "-00001-of-" in os.path.basename(p).lower()]
    if first_shards:
        s1 = first_shards[0]
        base1 = os.path.basename(s1)
        idx_tag = base1.lower().find("-00001-of-")
        prefix = base1[:idx_tag] if idx_tag > 0 else ""
        dir1 = os.path.dirname(s1)
        siblings = sorted(
            p for p in pool
            if os.path.dirname(p) == dir1
            and (not prefix or os.path.basename(p).startswith(prefix))
            and re.search(r"-\d{5}-of-\d{5}\.gguf$", os.path.basename(p), re.I)
        )
        if len(siblings) >= 2:
            s2 = siblings[-1]
        else:
            ext_ple = _find_external_ple_file(repo_model_dir, s1)
            s2 = ext_ple or s1
        return s1, s2
    ext_ple = _find_external_ple_file(repo_model_dir, pool[0])
    return pool[0], (ext_ple or pool[0])


def _build_strata_setup_cmd(
    *,
    bundled_py,
    setup_py,
    strata_format,
    model_build,
    shard1,
    shard2,
    custom_label,
    ctx_size,
    kv_cache_type,
    enable_vision,
    mtp_draft_max,
    port,
    api_key,
    strata_data,
    cuda_mode,
    local_strata_pack="",
    mtp_sidecar="",
):
    cmd = [
        bundled_py,
        setup_py,
        "--family", "qwen4-35b-a3b",
        "--model", str(model_build),
        "--context", str(int(ctx_size)),
        "--kv", _map_strata_kv(kv_cache_type),
        "--vision", "yes" if enable_vision else "no",
        "--mtp", "auto" if int(mtp_draft_max or 0) > 0 else "off",
        "--host", "127.0.0.1",
        "--port", str(int(port)),
        "--data-dir", str(strata_data),
        "--cuda", "12" if cuda_mode == "cuda12" else "13",
        "--no-browser",
        "--yes",
        "--no-start",
    ]
    if api_key:
        cmd.extend(["--api-key", str(api_key)])
    if strata_format == "native_strata":
        cmd.extend(["--ple", "q4"])
        if local_strata_pack:
            cmd.extend(["--gguf-dir", str(local_strata_pack)])
        if mtp_sidecar and int(mtp_draft_max or 0) > 0:
            cmd.extend(["--mtp-sidecar", str(mtp_sidecar)])
    else:
        cmd.extend([
            "--gguf-dir", os.path.dirname(str(shard1)),
            "--gguf-file", f"shard1={shard1}",
            "--gguf-file", f"shard2={shard2}",
        ])
        if custom_label:
            cmd.extend(["--custom-label", str(custom_label)])
    return cmd


_STRATA_DRAFT_STRIP_PAIR = {
    "--mtp", "--spec", "--spec-min-p", "--draft", "--draft-model",
    "--draft-fallback", "--draft-tap", "--draft-conf", "--draft-cap",
    "--mtp-draft-vocab", "--ple-io",
}
_STRATA_DRAFT_STRIP_FLAG = {"--ple-ram", "--batch-mtp"}


def _strip_strata_flags(tokens):
    cleaned = []
    skip_next = False
    for tok in (tokens or []):
        s = str(tok)
        if skip_next:
            skip_next = False
            continue
        if s in _STRATA_DRAFT_STRIP_FLAG:
            continue
        if s in _STRATA_DRAFT_STRIP_PAIR:
            skip_next = True
            continue
        cleaned.append(s)
    return cleaned


def _detect_strata_active_drafter(log_paths, requested_drafting="off", requested_spec=4):
    """Parse Strata server/engine logs to report the real active drafter (dflash2 / mtp / off) & window."""
    req = str(requested_drafting or "off").strip().lower()
    if req not in {"dflash2", "mtp", "off"}:
        req = "off"
    if req == "off":
        return "off", 0
    try:
        spec_k = max(2, min(int(requested_spec or 4), 5))
    except (TypeError, ValueError):
        spec_k = 4
    blob = ""
    for lp in (log_paths or []):
        if lp and os.path.isfile(lp):
            try:
                with open(lp, "r", encoding="utf-8", errors="replace") as fp:
                    blob += "\n" + fp.read()[-8000:]
            except Exception:
                pass
    low = blob.lower()
    if "--draft dflash2" in low or "drafting: dflash2" in low:
        m = re.search(r"--draft\s+dflash2[^\n]*?--spec\s+(\d+)", low)
        return "dflash2", (int(m.group(1)) if m else 5)
    m_mtp = re.search(r"--mtp\s+(?!off\b|none\b|false\b|0\b)\S+([^\n]*)", low)
    if m_mtp:
        m_sp = re.search(r"--spec\s+(\d+)", m_mtp.group(1) or "")
        return "mtp", (int(m_sp.group(1)) if m_sp else 2)
    if "without drafting" in low or "starts without it" in low:
        return "off", 0
    return (req, 5 if req == "dflash2" else spec_k)


def _locate_and_patch_strata_run_config(
    strata_home,
    model_alias,
    api_key,
    prefer_substr="",
    n_parallel=1,
    strata_ple_mode="mmap",
    strata_drafting="off",
    strata_mtp_spec=2,
):
    if not os.path.isdir(strata_home):
        return "", None
    cands = [
        p for p in glob.glob(os.path.join(strata_home, "strata-qwen4-35b-a3b-*.json"))
        if os.path.isfile(p) and not p.endswith(".bak")
    ]
    if not cands:
        return "", None
    pref = str(prefer_substr or "").strip().lower()
    cands.sort(
        key=lambda p: (1 if (pref and pref in os.path.basename(p).lower()) else 0, os.path.getmtime(p)),
        reverse=True,
    )
    for cfg_path in cands:
        try:
            with open(cfg_path, "r", encoding="utf-8-sig") as fp:
                cfg = json.load(fp)
        except Exception:
            continue
        if not isinstance(cfg, dict):
            continue
        args = cfg.get("args")
        if not isinstance(args, list) or not all(isinstance(x, str) for x in args):
            continue
        if not isinstance(cfg.get("exe"), str) or not cfg.get("exe"):
            continue
        if not isinstance(cfg.get("tokenizer"), str) or not cfg.get("tokenizer"):
            continue
        alias_clean = str(model_alias or "").strip()
        if alias_clean and alias_clean != str(cfg.get("model_name") or "").strip():
            cur_aliases = cfg.get("aliases")
            if isinstance(cur_aliases, str):
                alias_list = [x.strip() for x in cur_aliases.split(",") if x.strip()]
            elif isinstance(cur_aliases, list):
                alias_list = [str(x).strip() for x in cur_aliases if str(x).strip()]
            else:
                alias_list = []
            if alias_clean not in alias_list:
                alias_list.append(alias_clean)
            cfg["aliases"] = alias_list
        if api_key:
            # always sync the current session secret (a reused node keeps the previous run's key -> relay 401)
            cfg["api_key"] = str(api_key)
        # lock engine slots: without it Strata auto-picks --parallel 12 on T4, reserving ~4.5 GiB VRAM
        # for MTP slots and spilling ~31% of experts into pinned RAM
        try:
            np_val = int(n_parallel or 1)
        except (TypeError, ValueError):
            np_val = 1
        cfg["parallel"] = max(1, min(np_val, 4))
        ple_mode = str(strata_ple_mode or "mmap").strip().lower()
        if ple_mode not in {"mmap", "ram", "auto"}:
            ple_mode = "mmap"
        draft_mode = str(strata_drafting or "off").strip().lower()
        if draft_mode not in {"dflash2", "mtp", "off"}:
            draft_mode = "off"
        try:
            spec_val = max(2, min(int(strata_mtp_spec or 4), 5))
        except (TypeError, ValueError):
            spec_val = 4

        orig_spec_val = None
        for idx, tok in enumerate(args):
            if str(tok) == "--spec" and idx + 1 < len(args):
                try:
                    orig_spec_val = max(2, int(args[idx + 1]))
                except (TypeError, ValueError):
                    orig_spec_val = 2
                break

        cleaned_args = _strip_strata_flags(args)
        cleaned_user_args = _strip_strata_flags(cfg.get("user_args") if isinstance(cfg.get("user_args"), list) else [])

        if ple_mode == "ram":
            cleaned_args.append("--ple-ram")
        elif ple_mode == "mmap":
            # Strata v0.2.41 (engine 0.1.93) ignores STRATA_Q4_PLE_IO=mmap and keeps default direct (2463 rows/s)
            cleaned_args.extend(["--ple-io", "mmap"])

        if draft_mode == "dflash2":
            cfg["drafting"] = "dflash2"
            cfg["mtp"] = True
            cfg["qwen4_mtp_mode"] = "auto"
            cfg.pop("qwen4_mtp_spec", None)
        elif draft_mode == "mtp":
            cfg["drafting"] = "mtp"
            cfg["mtp"] = True
            cfg["qwen4_mtp_mode"] = "on"
            cfg["qwen4_mtp_spec"] = spec_val
            mtp_path = str(cfg.get("qwen4_mtp") or "").strip()
            exe_low = str(cfg.get("exe") or "").lower()
            is_strata_tier = ("strata-q4-lite" in exe_low) or (str(cfg.get("arch") or "").lower() == "qwen4exp_q4_lite")
            if is_strata_tier and mtp_path and spec_val != 2:
                # Bypass qwen4_family.mtp_engine_args() hardcoded --spec 2 on .strata tiers
                cleaned_args.extend(["--mtp", mtp_path, "--spec", str(spec_val)])
                cleaned_user_args.extend(["--mtp", mtp_path, "--spec", str(spec_val)])
        else:
            cfg["drafting"] = "off"
            cfg["mtp"] = False
            cfg["qwen4_mtp_mode"] = "off"
            cfg.pop("qwen4_mtp_spec", None)

        # Strata v0.2.32 unified main engine requires --spec T (T >= 2) alongside --native for native (IQ) packs
        if "--native" in cleaned_args and "--spec" not in cleaned_args:
            native_spec = spec_val if draft_mode == "mtp" else (orig_spec_val or 2)
            cleaned_args.extend(["--spec", str(max(2, native_spec))])

        cfg["args"] = cleaned_args
        if cleaned_user_args:
            cfg["user_args"] = cleaned_user_args
        else:
            cfg.pop("user_args", None)
        tmp_p = cfg_path + ".tmp"
        with open(tmp_p, "w", encoding="utf-8") as wf:
            json.dump(cfg, wf, ensure_ascii=False, indent=2)
        os.replace(tmp_p, cfg_path)
        return cfg_path, cfg
    return "", None


def _port_in_use(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.5)
    try:
        return s.connect_ex(("127.0.0.1", int(port))) == 0
    except Exception:
        return False
    finally:
        s.close()


def _listen_pids(port):
    pids = set()
    try:
        out = subprocess.run(
            ["ss", "-ltnpH", f"sport = :{int(port)}"],
            capture_output=True, timeout=5,
        ).stdout.decode("utf-8", errors="replace")
    except Exception:
        return pids
    for m in re.finditer(r"pid=(\d+)", out):
        pids.add(int(m.group(1)))
    return pids


def _kill_stale_strata():
    if os.name == "nt":
        return
    # NOTE: the server runs as `python3.12 .../strata.py serve`; v0.2.32 unified engine binary is `strata`
    for pat in (["pkill", "-f", "strata(.py)? serve"], ["pkill", "-x", "strata-q4-lite"], ["pkill", "-x", "strata"]):
        try:
            subprocess.run(pat, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL, timeout=5)
        except Exception:
            pass


def _free_listen_port(port, wait_sec=8.0):
    """Free our serving port from stale listeners (old Strata/llama-server of a reused node)."""
    if not _port_in_use(port):
        return True
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid in _listen_pids(port):
            if pid == os.getpid():
                continue
            try:
                os.kill(pid, sig)
            except Exception:
                pass
        deadline = time.time() + max(0.2, float(wait_sec) / 2.0)
        while time.time() < deadline:
            if not _port_in_use(port):
                return True
            time.sleep(0.25)
    return not _port_in_use(port)


def _disk_free_gib(path):
    probe = path
    while probe and not os.path.exists(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    try:
        return shutil.disk_usage(probe or "/").free / (1024 ** 3)
    except Exception:
        return 0.0


def _cleanup_strata_temp(strata_data, strata_format, keep_min_free_gib=30.0):
    _kill_stale_strata()
    targets = [os.path.join(strata_data, "packs")]
    if strata_format == "native_strata":
        # keep the ~23 GB official .strata cache for the next Strata attempt when the disk still fits the GGUF fallback
        if _disk_free_gib(strata_data) < float(keep_min_free_gib):
            targets.append(os.path.join(strata_data, "models", "qwen4-35b-a3b"))
    else:
        targets.append(os.path.join(strata_data, "models", "qwen4-35b-a3b", "prepared"))
    for tp in targets:
        try:
            if os.path.isdir(tp):
                shutil.rmtree(tp, ignore_errors=True)
        except Exception:
            pass


def _run_strata_pro_beta(
    *,
    stats,
    model_repo,
    quant,
    download_patterns,
    repo_model_dir,
    ctx_size,
    port,
    api_key,
    enable_tunnel,
    model_alias,
    kv_cache_type,
    enable_vision=False,
    mtp_draft_max=3,
    strata_format="auto",
    qwen4_variant="",
    strata_pack_tier="auto",
    qwen4_engram_precision="default",
    prune_fn=None,
    fallback_note_out=None,
):
    strata_home = os.path.join(WORK_DIR, "strata_home")
    strata_data = os.path.join(WORK_DIR, "strata_data")
    strata_setup_log = os.path.join(WORK_DIR, "strata_setup.log")
    eff_format = str(strata_format or "auto").strip().lower()
    if eff_format not in {"native_strata", "gguf"}:
        repo_low_eff = str(model_repo or "").strip().lower()
        eff_format = (
            "native_strata"
            if (
                str(qwen4_variant or "").strip().lower() in {"official", "unbound"}
                or repo_low_eff in {"unsloth/qwen4-35b-a3b-gguf", "nokeepai/qwen4-35b-a3b-unbound-gguf"}
            )
            else "gguf"
        )

    def _fallback(reason_text, cleanup=True):
        if cleanup:
            _cleanup_strata_temp(strata_data, eff_format)
        reuse_note = (
            "官方 .strata 与 GGUF 格式不通用，需下载对应 GGUF"
            if eff_format == "native_strata"
            else "免重下已缓存模型"
        )
        warn_msg = f"Strata (Beta) 未能完成启动（{reason_text}），已在当前节点自动回退至 llama.cpp 继续部署（{reuse_note}）"
        if isinstance(fallback_note_out, list):
            fallback_note_out.append(warn_msg)
        write_status(
            "downloading_engine",
            f"⚠️ {warn_msg}",
            engine="llama.cpp",
            strata_fallback_warning=warn_msg,
            progress={
                "phase": "downloading_engine",
                "phase_label": "Strata 自动回退 llama.cpp",
                "percent": 12.0,
                "overall_percent": 10.0,
            },
        )
        return None

    engram_prec = str(qwen4_engram_precision or "default").strip().lower()
    if engram_prec not in {"default", "q8_0", "bf16"}:
        engram_prec = "default"
    if eff_format == "gguf" and engram_prec in {"q8_0", "bf16"}:
        return _fallback(
            f"Strata GGUF 模式不支持混搭高精度共享 Engram ({engram_prec.upper()} · 上游 Issue #9111)，已自动切换至 llama.cpp 通过 --ple 加载（白名单仓跳过 00002 分片）",
            cleanup=False,
        )

    cuda_mode, cuda_note = _select_strata_cuda_mode(stats.get("driver_version"), stats.get("gpu_name"))
    if cuda_mode == "fallback":
        return _fallback(cuda_note, cleanup=False)

    try:
        os.makedirs(strata_home, exist_ok=True)
        os.makedirs(strata_data, exist_ok=True)

        strata_bin = _locate_strata_bin()
        cached = bool(strata_bin)
        write_status(
            "downloading_engine",
            (
                f"复用节点缓存的 Strata (Beta) Terminal（{cuda_note}）..."
                if cached
                else f"正在通过官方 install.sh 安装 Strata (Beta) Terminal（{cuda_note} · 首次约 30~60 秒）..."
            ),
            engine="strata",
            progress={
                "phase": "downloading_engine",
                "phase_label": "准备 Strata (Beta)",
                "percent": 100.0 if cached else 10.0,
                "overall_percent": 12.0 if cached else 6.0,
            },
        )
        if not strata_bin:
            inst_script = os.path.join(WORK_DIR, "strata_install.sh")
            downloaded = False
            for url in (
                f"{STRATA_PINNED_FEED_BASE}/install.sh",
                "https://github.com/Niko1221/Strata/releases/latest/download/install.sh",
                "https://github.com/Niko1221/Strata/raw/main/install.sh",
            ):
                dl = subprocess.run(
                    ["curl", "-fsSL", "--connect-timeout", "15", "--max-time", "120", url, "-o", inst_script],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                )
                if dl.returncode == 0 and os.path.isfile(inst_script) and os.path.getsize(inst_script) > 0:
                    downloaded = True
                    break
            if not downloaded:
                return _fallback("无法下载 Niko1221/Strata 官方 install.sh", cleanup=False)
            inst_env = os.environ.copy()
            inst_env["STRATA_FEED"] = STRATA_PINNED_FEED_BASE
            run_step(["bash", inst_script], env=inst_env)
            strata_bin = _locate_strata_bin()
            if not strata_bin:
                return _fallback("Strata 官方 install.sh 执行完成但未找到可执行 strata", cleanup=False)

        _term_root, bundled_py, setup_py = _locate_strata_bundle(strata_bin)
        if not setup_py or not os.path.isfile(setup_py):
            return _fallback("Strata Terminal 目录缺少 setup.py，无法装配 Qwen4 运行配置", cleanup=False)

        _ensure_hf_transfer_deps()

        env = os.environ.copy()
        env["STRATA_FEED"] = STRATA_PINNED_FEED_BASE
        env["STRATA_UPDATE_FEED"] = STRATA_PINNED_FEED_BASE
        env["STRATA_PREBUILT_URL"] = f"{STRATA_PINNED_FEED_BASE}/"
        env["STRATA_CONTROL_INSTALL"] = "1"
        env["STRATA_INSTALL_DIR"] = strata_home
        env["STRATA_CUDA"] = "12" if cuda_mode == "cuda12" else "13"
        gpu_up = str(stats.get("gpu_name") or "").upper()
        if any(tok in gpu_up for tok in ("T4", "RTX 20", "QUADRO RTX")):
            env["STRATA_SM75_PERF"] = "1"
        env.pop("STRATA_BF16_TC", None)
        ple_mode = str(CFG.get("strata_ple_mode") or "mmap").strip().lower()
        if ple_mode not in {"mmap", "ram", "auto"}:
            ple_mode = "mmap"
        if ple_mode == "mmap":
            env["STRATA_Q4_PLE_IO"] = "mmap"
        else:
            env.pop("STRATA_Q4_PLE_IO", None)
        strata_drafting = str(CFG.get("strata_drafting") or "off").strip().lower()
        if strata_drafting not in {"dflash2", "mtp", "off"}:
            strata_drafting = "off"
        try:
            strata_mtp_spec = max(2, min(int(CFG.get("strata_mtp_spec") or 2), 5))
        except (TypeError, ValueError):
            strata_mtp_spec = 2
        if api_key:
            env["STRATA_API_KEY"] = api_key

        shard1 = ""
        shard2 = ""
        custom_label = ""
        strata_build = ""

        if eff_format == "native_strata":
            native_spec = _resolve_strata_native_spec(
                stats.get("vram_total_mb"),
                quant,
                model_repo=model_repo,
                qwen4_variant=qwen4_variant,
                strata_pack_tier=strata_pack_tier,
            )
            strata_build = native_spec["tier"]
            pack_label = native_spec["pack_label"]
            remote_pack_file = native_spec["remote_pack_file"]
            remote_mtp_file = native_spec["remote_mtp_file"]
            native_dir = os.path.join(strata_data, "models", "qwen4-35b-a3b")
            os.makedirs(native_dir, exist_ok=True)
            canonical_pack = os.path.join(native_dir, f"Qwen4-35B-A3B-{strata_build}.strata")
            canonical_backup = canonical_pack + ".v2.orig"
            if os.path.islink(canonical_pack):
                try:
                    os.unlink(canonical_pack)
                except OSError:
                    pass
            if remote_pack_file != os.path.basename(canonical_pack):
                if os.path.isfile(canonical_pack) and not os.path.exists(canonical_backup):
                    try:
                        os.replace(canonical_pack, canonical_backup)
                    except OSError:
                        pass
            elif os.path.isfile(canonical_backup) and not os.path.exists(canonical_pack):
                try:
                    os.replace(canonical_backup, canonical_pack)
                except OSError:
                    pass

            use_shared_high_engram = engram_prec in {"q8_0", "bf16"}
            native_patterns = [
                remote_pack_file,
                "tokenizer/*",
            ]
            if not use_shared_high_engram:
                native_patterns.append("Qwen4-35B-A3B-PLE-Q4.gguf")
            if strata_drafting != "off":
                native_patterns.append(remote_mtp_file)
            if enable_vision:
                native_patterns.append("Qwen4-35B-A3B-Vision.strata")

            ple_desc = f"共享高精度 Engram ({engram_prec.upper()})" if use_shared_high_engram else "PLE-Q4"
            if use_shared_high_engram:
                # Fail fast on low disk BEFORE downloading the multi-GB .strata pack
                ple_fp = _ensure_shared_qwen4_engram_file(engram_prec, prune_fn=prune_fn)
            else:
                ple_fp = os.path.join(native_dir, "Qwen4-35B-A3B-PLE-Q4.gguf")
            write_status(
                "downloading_model",
                f"正在拉取 Strata 原生权重 {remote_pack_file}（{ple_desc} · 免转换）...",
                engine="strata",
                progress={"phase": "downloading_model", "phase_label": f"下载原生 .strata ({pack_label})", "percent": 2.0, "overall_percent": 16.0},
            )
            _snapshot_download_with_progress(
                repo_id=native_spec["repo_id"],
                allow_patterns=native_patterns,
                local_dir=native_dir,
                label=f"{remote_pack_file} ({ple_desc})",
                overall_start=16.0,
                overall_end=58.0,
            )
            target_pack_fp = os.path.join(native_dir, remote_pack_file)
            mtp_remote_fp = os.path.join(native_dir, remote_mtp_file)
            vision_fp = os.path.join(native_dir, "Qwen4-35B-A3B-Vision.strata") if enable_vision else ""
            tokenizer_dir = os.path.join(native_dir, "tokenizer")
            is_custom_strata_pack = (remote_pack_file != os.path.basename(canonical_pack)) or use_shared_high_engram
            if not is_custom_strata_pack:
                mtp_local_fp = os.path.join(native_dir, "Qwen4-35B-A3B-MTP.strata")
                if os.path.isfile(mtp_remote_fp) and not os.path.isfile(mtp_local_fp):
                    try:
                        os.replace(mtp_remote_fp, mtp_local_fp)
                    except OSError:
                        shutil.copy2(mtp_remote_fp, mtp_local_fp)
            model_build = strata_build
            prefer_substr = strata_build.lower()
        else:
            strata_build = "GGUF"
            write_status(
                "downloading_model",
                f"正在为 Strata (Beta · GGUF 路径) 拉取模型 {model_repo} ({quant})...",
                engine="strata",
                progress={"phase": "downloading_model", "phase_label": "下载模型权重", "percent": 2.0, "overall_percent": 16.0},
            )
            _snapshot_download_with_progress(
                repo_id=model_repo,
                allow_patterns=download_patterns,
                ignore_patterns=["MTP/*", "mtp_patch/*", "*LoRA*", "*lora*"],
                local_dir=repo_model_dir,
                label=f"{model_repo} ({quant})",
                overall_start=16.0,
                overall_end=54.0,
            )
            shard1, shard2 = _resolve_gguf_shards(repo_model_dir, quant)
            if not shard1 or not os.path.isfile(shard1):
                return _fallback(f"未在 {repo_model_dir} 找到匹配的 GGUF 分片 (quant={quant})", cleanup=True)

            # 预处理需额外写入 trunk40.gguf (~shard1 大小) + iq_pack (~1.8GB) + mtp-rt (~0.6GB)
            try:
                shard1_bytes = os.path.getsize(shard1)
                need_bytes = shard1_bytes + 4 * (1024 ** 3)
                free_bytes = shutil.disk_usage(WORK_DIR).free
            except Exception:
                need_bytes = 0
                free_bytes = 1
            if need_bytes > 0 and free_bytes < need_bytes:
                return _fallback(
                    f"节点剩余磁盘空间不足以执行 Strata GGUF 切片预处理（剩余 {free_bytes / (1024**3):.1f} GB，需约 {need_bytes / (1024**3):.1f} GB）",
                    cleanup=True,
                )
            model_build = "GSQ-RCO-IQ2_S"
            custom_label = re.sub(r"[^a-zA-Z0-9_-]+", "-", str(model_alias or "qwen4-custom")).strip("-").lower()[:40] or "qwen4-custom"
            prefer_substr = "custom-"

        def _direct_q4_lite_launch():
            exe_path = _find_strata_q4_lite_exe(strata_home)
            if not exe_path:
                try:
                    exe_path = _download_strata_q4_lite_engine(strata_home, cuda_mode=cuda_mode)
                except Exception as dl_exc:
                    return "", f"直下 strata-q4-lite 引擎失败: {dl_exc}"
            if not exe_path:
                return "", f"未找到 strata-q4-lite 引擎二进制以直启 {remote_pack_file}"
            exe_dir = os.path.dirname(exe_path)
            if exe_dir:
                prev_ld = env.get("LD_LIBRARY_PATH") or ""
                env["LD_LIBRARY_PATH"] = f"{exe_dir}:{prev_ld}" if prev_ld else exe_dir
            converted_tok_dir = tokenizer_dir
            try:
                converted_tok_dir = _prepare_strata_converted_tokenizer(
                    bundled_py=bundled_py,
                    setup_py=setup_py,
                    raw_tok_dir=tokenizer_dir,
                    out_parent=os.path.join(native_dir, "strata_tok_out"),
                )
            except Exception as tok_exc:
                return "", f"转换 Strata Qwen4 词表失败: {tok_exc}"
            cfg_p, _ = _build_custom_strata_run_config(
                strata_home=strata_home,
                exe_path=exe_path,
                pack_path=target_pack_fp,
                ple_path=ple_fp,
                mtp_path=(mtp_remote_fp if (strata_drafting != "off" and os.path.isfile(mtp_remote_fp)) else ""),
                vision_path=vision_fp,
                tokenizer_dir=converted_tok_dir,
                model_alias=model_alias,
                ctx_size=ctx_size,
                kv_cache_type=kv_cache_type,
                strata_mtp_spec=strata_mtp_spec,
                api_key=api_key,
                cwd=os.path.dirname(os.path.abspath(setup_py)),
                port=port,
                strata_build=strata_build,
            )
            return cfg_p, ""

        custom_direct_cfg_path = ""
        use_direct_q4_lite = bool(eff_format == "native_strata" and locals().get("use_shared_high_engram"))
        if use_direct_q4_lite:
            custom_direct_cfg_path, direct_err = _direct_q4_lite_launch()
            if direct_err:
                return _fallback(direct_err, cleanup=False)
            prefer_substr = os.path.basename(custom_direct_cfg_path).lower()
        else:
            is_third_party_pack = bool(eff_format == "native_strata" and locals().get("is_custom_strata_pack"))
            setup_cmd = _build_strata_setup_cmd(
                bundled_py=bundled_py,
                setup_py=setup_py,
                strata_format=eff_format,
                model_build=model_build,
                shard1=shard1,
                shard2=shard2,
                custom_label=custom_label,
                ctx_size=ctx_size,
                kv_cache_type=kv_cache_type,
                enable_vision=enable_vision,
                mtp_draft_max=(0 if strata_drafting == "off" else mtp_draft_max),
                port=port,
                api_key=api_key,
                strata_data=strata_data,
                cuda_mode=cuda_mode,
                local_strata_pack=(target_pack_fp if is_third_party_pack else ""),
                mtp_sidecar=(mtp_remote_fp if (is_third_party_pack and strata_drafting != "off" and os.path.isfile(mtp_remote_fp)) else ""),
            )

            prep_desc = (
                f"正在装配 Strata 统一主引擎与配置（{strata_build} · {cuda_mode.upper()} · 拉取签名 CUDA 引擎）..."
                if eff_format == "native_strata"
                else f"正在执行 Strata GGUF 装配（拉取签名 CUDA 引擎 + 切分 40 层主干 + 构建专家包 + 提取内置 MTP · 约 1~3 分钟）..."
            )
            write_status(
                "downloading_engine",
                prep_desc,
                engine="strata",
                progress={"phase": "downloading_engine", "phase_label": "装配 Strata 引擎与权重", "percent": 15.0, "overall_percent": 60.0},
            )
            with open(strata_setup_log, "w", encoding="utf-8") as sfp:
                setup_proc = subprocess.Popen(
                    setup_cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=sfp,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

            t_setup0 = time.monotonic()
            last_setup_push = 0.0
            setup_rc = None
            while time.monotonic() - t_setup0 < 900.0:
                setup_rc = setup_proc.poll()
                if setup_rc is not None:
                    break
                now_m = time.monotonic()
                if now_m - last_setup_push >= 5.0:
                    last_setup_push = now_m
                    el_s = int(now_m - t_setup0)
                    tail_ln = ""
                    try:
                        with open(strata_setup_log, "r", encoding="utf-8", errors="replace") as rf:
                            lines = [ln.strip() for ln in rf.read()[-2000:].splitlines() if ln.strip()]
                            if lines:
                                tail_ln = lines[-1][:140]
                    except Exception:
                        pass
                    hint = f" · {tail_ln}" if tail_ln else ""
                    ov_pct = min(74.0, 60.0 + (el_s / 180.0) * 14.0)
                    write_status(
                        "downloading_engine",
                        f"Strata 引擎装配中（{strata_build} · 已耗时 {_format_eta(el_s)}）{hint}",
                        engine="strata",
                        progress={"phase": "downloading_engine", "phase_label": "装配 Strata 引擎", "percent": round(min(95.0, 15.0 + el_s * 0.5), 1), "overall_percent": round(ov_pct, 1)},
                    )
                time.sleep(1.0)

            if setup_rc is None:
                try:
                    setup_proc.terminate()
                except Exception:
                    pass
                return _fallback("Strata setup.py 装配超时 (>900s)", cleanup=True)
            if setup_rc != 0:
                tail = ""
                try:
                    with open(strata_setup_log, "r", encoding="utf-8", errors="replace") as rf:
                        lines = [ln.strip() for ln in rf.read()[-1500:].splitlines() if ln.strip()]
                        tail = " | ".join(lines[-3:])[-400:]
                except Exception:
                    pass
                if is_third_party_pack:
                    # Smooth fallback to direct strata-q4-lite (latest resolved, offline v0.2.41/0.1.93) if main-engine prep fails (e.g. tight disk)
                    custom_direct_cfg_path, direct_err = _direct_q4_lite_launch()
                    if not direct_err and custom_direct_cfg_path:
                        prefer_substr = os.path.basename(custom_direct_cfg_path).lower()
                    else:
                        return _fallback(
                            f"Strata 主引擎装配退出 (code={setup_rc}: {tail or '见 strata_setup.log'})，且 q4-lite 回退失败: {direct_err}",
                            cleanup=True,
                        )
                else:
                    return _fallback(f"Strata setup.py 装配退出 (code={setup_rc}): {tail or '请检查 strata_setup.log'}", cleanup=True)

        try:
            strata_np = max(1, min(int(CFG.get("n_parallel") or 1), 4))
        except (TypeError, ValueError):
            strata_np = 1
        eff_drafting = strata_drafting
        eff_mtp_spec = strata_mtp_spec
        run_cfg_path, run_cfg = _locate_and_patch_strata_run_config(
            strata_home,
            model_alias,
            api_key,
            prefer_substr=prefer_substr,
            n_parallel=strata_np,
            strata_ple_mode=ple_mode,
            strata_drafting=eff_drafting,
            strata_mtp_spec=eff_mtp_spec,
        )
        if not run_cfg_path or not isinstance(run_cfg, dict):
            return _fallback("Strata 装配完成但未生成合法运行配置 (缺少 exe/tokenizer/args)", cleanup=True)

        if eff_drafting == "dflash2":
            write_status(
                "downloading_model",
                "正在拉取并打包 DFlash2 块并行草稿器（RadixArk/Qwen4-35B-A3B-Dflash2 · 0.79GB → 222MB · 约 405 MiB 显存）...",
                engine="strata",
                strata_drafting="dflash2",
                progress={"phase": "downloading_model", "phase_label": "准备 DFlash2 草稿器", "percent": 92.0, "overall_percent": 72.0},
            )
            try:
                df_res = subprocess.run(
                    [strata_bin, "drafting", "fetch", "--config", run_cfg_path, "--mode", "dflash2", "--if-needed"],
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    timeout=300,
                )
                if df_res.returncode != 0:
                    eff_drafting = "mtp"
                    run_cfg_path, run_cfg = _locate_and_patch_strata_run_config(
                        strata_home,
                        model_alias,
                        api_key,
                        prefer_substr=prefer_substr,
                        n_parallel=strata_np,
                        strata_ple_mode=ple_mode,
                        strata_drafting="mtp",
                        strata_mtp_spec=eff_mtp_spec,
                    )
            except Exception:
                eff_drafting = "mtp"
                run_cfg_path, run_cfg = _locate_and_patch_strata_run_config(
                    strata_home,
                    model_alias,
                    api_key,
                    prefer_substr=prefer_substr,
                    n_parallel=strata_np,
                    strata_ple_mode=ple_mode,
                    strata_drafting="mtp",
                    strata_mtp_spec=eff_mtp_spec,
                )

        serve_cmd = [
            strata_bin, "serve", "--profile", run_cfg_path, "--port", str(port),
            "--parallel", str(strata_np),
        ]
        draft_label = "DFlash2" if eff_drafting == "dflash2" else (f"MTP spec={eff_mtp_spec}" if eff_drafting == "mtp" else "无草稿器")
        write_status(
            "loading_model",
            f"正在启动 Strata (Beta · {strata_build} · {cuda_mode.upper()} · {draft_label}) 服务（{model_alias} · ctx={ctx_size}）...",
            engine="strata",
            strata_ple_mode=ple_mode,
            strata_drafting=eff_drafting,
            strata_mtp_spec=eff_mtp_spec,
            progress={"phase": "loading_model", "phase_label": "加载 Strata 引擎", "percent": 20.0, "overall_percent": 76.0},
        )
        _kill_stale_strata()
        if not _free_listen_port(port):
            return _fallback(f"端口 {port} 被旧服务占用且无法释放", cleanup=False)

        def _spawn_strata_serve():
            with open(STRATA_LOG, "w", encoding="utf-8") as slog_fp:
                return subprocess.Popen(
                    serve_cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=slog_fp,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )

        strata_proc = _spawn_strata_serve()
        spec_downgraded = False

        ready_ok = False
        t_wait0 = time.monotonic()
        last_log_push = 0.0
        while time.monotonic() - t_wait0 < 480.0:
            if strata_proc.poll() is not None:
                tail = ""
                try:
                    with open(STRATA_LOG, "r", encoding="utf-8", errors="replace") as sf:
                        lines = [ln.strip() for ln in sf.read()[-1500:].splitlines() if ln.strip()]
                        tail = " | ".join(lines[-3:])[-400:]
                except Exception:
                    pass
                low_tail = tail.lower()
                if (
                    not spec_downgraded
                    and eff_drafting == "mtp"
                    and eff_mtp_spec > 2
                    and any(k in low_tail for k in ("spec", "unsupported", "invalid", "unrecognized"))
                ):
                    spec_downgraded = True
                    eff_mtp_spec = 2
                    run_cfg_path, run_cfg = _locate_and_patch_strata_run_config(
                        strata_home,
                        model_alias,
                        api_key,
                        prefer_substr=prefer_substr,
                        n_parallel=strata_np,
                        strata_ple_mode=ple_mode,
                        strata_drafting="mtp",
                        strata_mtp_spec=2,
                    )
                    _kill_stale_strata()
                    _free_listen_port(port)
                    strata_proc = _spawn_strata_serve()
                    t_wait0 = time.monotonic()
                    continue
                return _fallback(f"Strata 服务进程提前退出 (code={strata_proc.returncode}): {tail or '请查看 strata.log'}", cleanup=True)
            try:
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/models", method="GET")
                if api_key:
                    req.add_header("Authorization", f"Bearer {api_key}")
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    if 200 <= int(getattr(resp, "status", 0) or 0) < 300:
                        ready_ok = True
                        break
            except Exception:
                pass
            now_m = time.monotonic()
            if now_m - last_log_push >= 8.0:
                last_log_push = now_m
                elapsed_s = int(now_m - t_wait0)
                last_line = ""
                try:
                    with open(STRATA_LOG, "r", encoding="utf-8", errors="replace") as sf:
                        lines = [ln.strip() for ln in sf.read()[-1500:].splitlines() if ln.strip()]
                        if lines:
                            last_line = lines[-1][:140]
                except Exception:
                    pass
                live_st = _gpu_ram_stats()
                vram_txt = f"VRAM {live_st.get('vram_used_mb', 0)}/{live_st.get('vram_total_mb', 0)} MiB"
                hint = f" · {last_line}" if last_line else ""
                pct = min(92.0, 20.0 + (elapsed_s / 240.0) * 70.0)
                write_status(
                    "loading_model",
                    f"正在初始化 Strata ({strata_build} · {cuda_mode.upper()} · {vram_txt} · 已等待 {elapsed_s}秒){hint}",
                    engine="strata",
                    progress={"phase": "loading_model", "phase_label": "加载 Strata 引擎", "percent": round(pct, 1), "overall_percent": round(75.0 + pct * 0.22, 1)},
                )
            time.sleep(2.0)

        if not ready_ok:
            try:
                strata_proc.terminate()
            except Exception:
                pass
            return _fallback("Strata 服务在 480s 内未就绪", cleanup=True)

        # 1-token warmup to pre-fault PLE mmap pages & allocate CUDA workspace before first real request
        write_status(
            "warming_up",
            "Strata 引擎已载入，正在执行 1-token 内存热身（预热 PLE 映射与显存缓冲）...",
            engine="strata",
            strata_mode=eff_format,
            strata_build=strata_build,
            strata_drafting=eff_drafting,
            strata_mtp_spec=eff_mtp_spec,
            llama_pid=strata_proc.pid,
            strata_pid=strata_proc.pid,
            ctx_size=ctx_size,
            cache_reuse_active=0,
            n_parallel=strata_np,
            progress={"phase": "warming_up", "phase_label": "Strata 内存热身", "percent": 50.0, "overall_percent": 96.0},
        )
        strata_warmup_warn = ""
        try:
            s_warm_body = json.dumps({
                "model": model_alias,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
            }).encode("utf-8")
            s_warm_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=s_warm_body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            if api_key:
                s_warm_req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(s_warm_req, timeout=90) as _sw_resp:
                _sw_resp.read(256)
        except Exception as sw_exc:
            strata_warmup_warn = str(sw_exc)[:300]

        tunnel_url = ""
        tunnel_pid = None
        tunnel_warn = ""
        if enable_tunnel:
            cf_bin = os.path.join(WORK_DIR, "cloudflared")
            try:
                if not os.path.isfile(cf_bin) or os.path.getsize(cf_bin) == 0:
                    run_step(["wget", "-q", "-O", cf_bin, "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"])
                    os.chmod(cf_bin, 0o755)
                pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
                with open(TUNNEL_LOG, "w", encoding="utf-8") as tlog_fp:
                    tproc = subprocess.Popen(
                        [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate", "--protocol", "http2"],
                        stdin=subprocess.DEVNULL,
                        stdout=tlog_fp,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                tunnel_pid = tproc.pid
                for _ in range(18):
                    if tproc.poll() is not None:
                        break
                    try:
                        with open(TUNNEL_LOG, "r", encoding="utf-8", errors="replace") as tf:
                            txt = tf.read()
                        m = pat.search(txt)
                        if m:
                            tunnel_url = m.group(0)
                            break
                    except Exception:
                        pass
                    time.sleep(1.0)
            except Exception as cf_exc:
                tunnel_warn = str(cf_exc)

        engine_log_path = str((run_cfg or {}).get("log") or "")
        active_drafting, active_spec = _detect_strata_active_drafter(
            [STRATA_LOG, engine_log_path], eff_drafting, eff_mtp_spec
        )
        has_drafter = active_drafting in {"dflash2", "mtp"}
        active_mtp_mode = "dflash2" if active_drafting == "dflash2" else ("builtin" if active_drafting == "mtp" else "off")
        transport = "tunnel" if tunnel_url else "kernel_relay"
        mode_tag = f"原生 {strata_build}" if eff_format == "native_strata" else "GGUF 装配"
        draft_done_tag = "DFlash2" if active_drafting == "dflash2" else (f"MTP spec={active_spec}" if active_drafting == "mtp" else "无草稿")
        write_status(
            "ready",
            f"{model_alias} [Strata Beta · {mode_tag} · {draft_done_tag}] 推理服务已就绪",
            engine="strata",
            strata_mode=eff_format,
            strata_build=strata_build,
            strata_drafting=active_drafting,
            strata_mtp_spec=active_spec,
            llama_pid=strata_proc.pid,
            strata_pid=strata_proc.pid,
            tunnel_pid=tunnel_pid,
            tunnel_url=tunnel_url,
            transport=transport,
            tunnel_warning=tunnel_warn,
            warmup_warning=strata_warmup_warn,
            ctx_size=ctx_size,
            mtp_enabled=has_drafter,
            mtp_mode=active_mtp_mode,
            mtp_draft_max=(active_spec if has_drafter else 0),
            cache_reuse_active=0,
            n_parallel=strata_np,
            progress={"phase": "ready", "phase_label": "服务就绪", "percent": 100.0, "overall_percent": 100.0},
        )
        return 0
    except _EngramDiskSpaceError:
        raise
    except Exception as exc:
        return _fallback(str(exc), cleanup=True)


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(LLAMA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    try:
        stats = _gpu_ram_stats()
        if not stats["gpu_name"]:
            write_status("failed", "未检测到 NVIDIA GPU，请勿在纯 CPU/TPU 节点部署大模型推理服务。", error="NO_GPU")
            return 1

        llama_tag = str(CFG.get("llama_tag") or "b13721")
        model_repo = str(CFG.get("model_repo") or "unsloth/Qwen4-35B-A3B-GGUF")
        quant = str(CFG.get("quant") or "UD-IQ2_XXS")
        download_patterns = CFG.get("download_patterns")
        if not isinstance(download_patterns, list) or not download_patterns:
            download_patterns = [f"{quant}/*", f"*{quant}*.gguf"]
        mmproj_repo = str(CFG.get("mmproj_repo") or model_repo)
        mmproj_file_name = str(CFG.get("mmproj_file") or "mmproj-F16.gguf")
        model_family = str(CFG.get("model_family") or "").strip().lower()
        if not model_family:
            low_mr = model_repo.lower()
            if "qwen4" in low_mr or "qwen-4" in low_mr:
                model_family = "qwen4"
            elif "gemma-4" in low_mr or "gemma4" in low_mr:
                model_family = "gemma4"
            elif "qwen3.6" in low_mr or "qwen-3.6" in low_mr or "qwen3_6" in low_mr:
                model_family = "qwen3.6"
            elif "qwen3.5" in low_mr or "qwen-3.5" in low_mr or "qwen3_5" in low_mr:
                model_family = "qwen3.5"
            elif "gpt-oss" in low_mr or "gpt_oss" in low_mr:
                model_family = "gpt_oss"
            elif "inkling-2" in low_mr or "inkling2" in low_mr or "inkling_2" in low_mr:
                model_family = "inkling2"
            elif "lfm2" in low_mr or "lfm-2" in low_mr or "lfm_2" in low_mr:
                model_family = "lfm2"
            elif "ernie-4.5" in low_mr or "ernie4.5" in low_mr or "ernie_4.5" in low_mr:
                model_family = "ernie45"
            elif "ling-mini" in low_mr or "ling_mini" in low_mr:
                model_family = "ling_mini"
            elif "muse-glimmer" in low_mr or "muse_glimmer" in low_mr:
                model_family = "muse_glimmer"
            elif "minicpm5" in low_mr or "minicpm-5" in low_mr or "minicpm_5" in low_mr:
                model_family = "minicpm5"
            else:
                model_family = "generic"
        is_qwen4 = bool(CFG.get("is_qwen4", model_family == "qwen4"))
        builtin_mtp = bool(CFG.get("builtin_mtp", is_qwen4))
        ctx_size = int(CFG.get("ctx_size") or 8192)
        port = int(CFG.get("llama_port") or 8081)
        api_key = str(CFG.get("api_key") or "")
        enable_vision = bool(CFG.get("enable_vision", False))
        enable_tunnel = bool(CFG.get("enable_tunnel", False))
        model_alias = str(CFG.get("model_alias") or "qwen4-35b-a3b")
        cfg_spec_type_early = str(CFG.get("spec_type") or "draft-mtp").strip().lower()
        if cfg_spec_type_early not in {"draft-mtp", "draft-eagle3", "draft-dspark", "draft-dflash", "draft-dflash2", "ngram-simple", "ngram-mod"}:
            cfg_spec_type_early = "draft-mtp"
        mtp_max_cap = 64 if _is_ngram_spec(cfg_spec_type_early) else (15 if cfg_spec_type_early == "draft-dflash2" else (8 if cfg_spec_type_early in {"draft-dspark", "draft-dflash"} else 4))
        mtp_draft_max = max(0, min(int(CFG.get("mtp_draft_max", 3 if builtin_mtp else 0)), mtp_max_cap))
        mtp_model_repo = str(CFG.get("mtp_model_repo") or model_repo or "unsloth/Qwen4-35B-A3B-GGUF").strip()
        mtp_model_file = str(CFG.get("mtp_model_file") or "").strip().replace("\\", "/")
        lora_repo = str(CFG.get("lora_repo") or "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF").strip()
        lora_file = str(CFG.get("lora_file") or "").strip().replace("\\", "/")
        lora_scale = max(0.1, min(float(CFG.get("lora_scale") or 1.0), 2.0))
        kv_cache_type = str(CFG.get("kv_cache_type") or "q8_0").strip().lower()
        if kv_cache_type not in {"q8_0", "k8v4", "q4_0", "f16"}:
            kv_cache_type = "q8_0"
        sampling_profile = str(CFG.get("sampling_profile") or "chat").strip().lower()
        if sampling_profile not in {"chat", "coding"}:
            sampling_profile = "chat"
        cache_ram_mb = max(0, min(int(CFG.get("cache_ram_mb") if CFG.get("cache_ram_mb") is not None else 2048), 24576))
        cache_reuse = max(0, min(int(CFG.get("cache_reuse") if CFG.get("cache_reuse") is not None else 256), 2048))
        moe_cache_enabled = bool(CFG.get("moe_cache_enabled", False))
        moe_cache_req_mib = max(0, min(int(CFG.get("moe_cache_mib") or 0), 65536))
        moe_cache_cpu_share = max(0.0, min(float(CFG.get("moe_cache_cpu_share") or 0.0), 1.0))
        n_parallel = max(1, min(int(CFG.get("n_parallel") or 1), 4))

        repo_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_repo).strip("_") or "qwen4"
        repo_model_dir = f"{MODEL_DIR}/{repo_slug}"
        os.makedirs(repo_model_dir, exist_ok=True)

        def _prune_old_caches_if_low_disk(min_free_gb=28.0):
            try:
                free_gb = shutil.disk_usage(MODEL_DIR).free / (1024 ** 3)
            except Exception:
                return
            if free_gb >= min_free_gb:
                return
            keep_llama = {f"llama-{llama_tag}", f"cudart-llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64"}
            try:
                for nm in os.listdir(LLAMA_DIR):
                    if nm in keep_llama:
                        continue
                    fp = os.path.join(LLAMA_DIR, nm)
                    if os.path.isdir(fp):
                        shutil.rmtree(fp, ignore_errors=True)
                    else:
                        try:
                            os.remove(fp)
                        except OSError:
                            pass
            except Exception:
                pass
            try:
                for nm in os.listdir(MODEL_DIR):
                    if nm in {repo_slug, "_mmproj", "_mtp", "_lora", "_shared_qwen4_engram"}:
                        continue
                    fp = os.path.join(MODEL_DIR, nm)
                    if os.path.isdir(fp):
                        shutil.rmtree(fp, ignore_errors=True)
            except Exception:
                pass
            try:
                if shutil.disk_usage(MODEL_DIR).free / (1024 ** 3) >= min_free_gb:
                    return
                q_keep = {quant.lower(), quant.lower().split("/")[0]}
                for nm in os.listdir(repo_model_dir):
                    fp = os.path.join(repo_model_dir, nm)
                    if os.path.isdir(fp) and nm.lower() not in q_keep and nm.lower() != "mtp":
                        shutil.rmtree(fp, ignore_errors=True)
            except Exception:
                pass

        qwen4_engram_precision = str(CFG.get("qwen4_engram_precision") or "default").strip().lower()
        if qwen4_engram_precision not in {"default", "q8_0", "bf16"}:
            qwen4_engram_precision = "default"
        if not is_qwen4:
            qwen4_engram_precision = "default"

        engine_name = str(CFG.get("engine") or "llama.cpp").strip().lower()
        strata_fallback_notes = []
        if engine_name == "strata":
            strata_rc = _run_strata_pro_beta(
                stats=stats,
                model_repo=model_repo,
                quant=quant,
                download_patterns=download_patterns,
                repo_model_dir=repo_model_dir,
                ctx_size=ctx_size,
                port=port,
                api_key=api_key,
                enable_tunnel=enable_tunnel,
                model_alias=model_alias,
                kv_cache_type=kv_cache_type,
                enable_vision=enable_vision,
                mtp_draft_max=mtp_draft_max,
                strata_format=str(CFG.get("strata_format") or "auto"),
                qwen4_variant=str(CFG.get("qwen4_variant") or ""),
                strata_pack_tier=str(CFG.get("strata_pack_tier") or "auto"),
                qwen4_engram_precision=qwen4_engram_precision,
                prune_fn=_prune_old_caches_if_low_disk,
                fallback_note_out=strata_fallback_notes,
            )
            if strata_rc is not None:
                return strata_rc
        strata_fallback_warn = strata_fallback_notes[-1] if strata_fallback_notes else ""

        base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{llama_tag}"
        server_dir = f"{LLAMA_DIR}/llama-{llama_tag}"
        cudart_dir = f"{LLAMA_DIR}/cudart-llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64"
        engine_cached = os.path.exists(f"{server_dir}/llama-server") and os.path.exists(cudart_dir)
        write_status(
            "downloading_engine",
            (
                f"复用节点缓存的预编译 llama.cpp {llama_tag} (CUDA 12.8)..."
                if engine_cached
                else f"正在下载预编译 llama.cpp {llama_tag} (CUDA 12.8)..."
            ),
            progress={
                "phase": "downloading_engine",
                "phase_label": "准备推理引擎",
                "percent": 100.0 if engine_cached else 5.0,
                "overall_percent": 15.0 if engine_cached else 6.0,
            },
        )
        engine_items = [
            (f"llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{server_dir}/llama-server", "llama.cpp 主程序"),
            (f"cudart-llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", cudart_dir, "CUDA 12.8 运行库"),
        ]
        for idx_eng, (fn, check_path, eng_label) in enumerate(engine_items):
            dst = f"{LLAMA_DIR}/{fn}"
            if not os.path.exists(check_path):
                if not os.path.isfile(dst) or os.path.getsize(dst) == 0:
                    part = dst + ".part"
                    eng_stop = threading.Event()
                    eng_t0 = time.monotonic()

                    def _eng_mon(p_path=dst, lbl=eng_label, base_ov=6.0 + idx_eng * 4.0):
                        prev_b = 0
                        prev_t = eng_t0
                        while not eng_stop.wait(2.5):
                            cur_b = _file_or_part_bytes([p_path])
                            now_t = time.monotonic()
                            spd = max(0.0, (cur_b - prev_b) / max(0.1, now_t - prev_t)) / (1024 ** 2)
                            prev_b, prev_t = cur_b, now_t
                            el = int(now_t - eng_t0)
                            write_status(
                                "downloading_engine",
                                f"正在下载 {lbl}：已下载 {cur_b / (1024 ** 2):.1f} MB（{spd:.1f} MB/s · 已耗时 {_format_eta(el)}）",
                                progress={
                                    "phase": "downloading_engine",
                                    "phase_label": "下载推理引擎",
                                    "done_bytes": int(cur_b),
                                    "speed_mbps": round(spd, 1),
                                    "elapsed_sec": el,
                                    "overall_percent": round(min(base_ov + 3.5, base_ov + cur_b / (500 * 1024 ** 2) * 3.5), 1),
                                },
                            )

                    et = threading.Thread(target=_eng_mon, daemon=True)
                    et.start()
                    try:
                        run_step(["wget", "-q", "-O", part, f"{base_url}/{fn}"])
                    finally:
                        eng_stop.set()
                        et.join(timeout=2.0)
                    os.replace(part, dst)
                write_status(
                    "downloading_engine",
                    f"正在解压 {eng_label} ({llama_tag})...",
                    progress={"phase": "downloading_engine", "phase_label": "解压推理引擎", "overall_percent": 11.0 + idx_eng * 3.5},
                )
                run_step(["tar", "-xzf", dst, "-C", LLAMA_DIR])
                try:
                    os.remove(dst)
                except OSError:
                    pass

        vision_note = f" + 视觉投影 {mmproj_file_name}" if (enable_vision and mmproj_file_name) else ""
        write_status(
            "downloading_model",
            f"正在准备下载 {model_repo} ({quant}){vision_note}...",
            progress={"phase": "downloading_model", "phase_label": "准备下载权重", "percent": 0.0, "overall_percent": 15.0},
        )
        _ensure_hf_transfer_deps()

        _prune_old_caches_if_low_disk()

        patterns = list(download_patterns)
        same_mmproj_repo = bool(enable_vision and mmproj_file_name and mmproj_repo.lower() == model_repo.lower())
        if same_mmproj_repo and mmproj_file_name not in patterns:
            patterns.append(mmproj_file_name)
        dl_ignores = ["MTP/*", "mtp_patch/*", "*LoRA*", "*lora*"]
        skipped_engram_shard2 = False
        shared_ple_override = ""
        if is_qwen4 and qwen4_engram_precision in {"q8_0", "bf16"}:
            # Ensure shared high-precision Engram (with disk pre-check) BEFORE downloading the main GGUF
            shared_ple_override = _ensure_shared_qwen4_engram_file(
                qwen4_engram_precision,
                prune_fn=_prune_old_caches_if_low_disk,
            )
            patterns, dl_ignores, skipped_engram_shard2 = _apply_engram_skip_shard2_filters(
                model_repo, patterns, qwen4_engram_precision, ignore_patterns=dl_ignores
            )
            if skipped_engram_shard2:
                write_status(
                    "downloading_model",
                    f"已启用共享高精度 Engram ({qwen4_engram_precision.upper()})，自动跳过原仓 00002-of-00002.gguf（省 10.7 GiB 磁盘与下载）...",
                    progress={"phase": "downloading_model", "phase_label": "跳过 00002 主权重下载", "percent": 1.0, "overall_percent": 15.5},
                )
        elif is_qwen4:
            _cleanup_stale_shared_engram_symlinks(repo_model_dir)
        _snapshot_download_with_progress(
            repo_id=model_repo,
            allow_patterns=patterns,
            ignore_patterns=dl_ignores,
            local_dir=repo_model_dir,
            label=f"{model_repo} ({quant}){vision_note}",
            overall_start=16.0,
            overall_end=54.0,
        )

        mmproj_file = ""
        if enable_vision and mmproj_file_name:
            if same_mmproj_repo:
                cand = os.path.join(repo_model_dir, mmproj_file_name)
                if os.path.isfile(cand):
                    mmproj_file = cand
            elif mmproj_repo:
                mm_dir = f"{MODEL_DIR}/_mmproj"
                os.makedirs(mm_dir, exist_ok=True)
                _snapshot_download_with_progress(
                    repo_id=mmproj_repo,
                    allow_patterns=[mmproj_file_name],
                    local_dir=mm_dir,
                    label=f"视觉投影 {mmproj_file_name}",
                    overall_start=54.0,
                    overall_end=58.0,
                )
                cand = os.path.join(mm_dir, mmproj_file_name)
                if os.path.isfile(cand):
                    mmproj_file = cand

        external_mtp_path = ""
        mtp_missing_warn = ""
        if mtp_draft_max > 0 and mtp_model_file and ".." not in mtp_model_file and not mtp_model_file.startswith("/"):
            mtp_repo_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", mtp_model_repo).strip("_") or "default"
            mtp_dir = f"{MODEL_DIR}/_mtp/{mtp_repo_slug}"
            os.makedirs(mtp_dir, exist_ok=True)
            _snapshot_download_with_progress(
                repo_id=mtp_model_repo,
                allow_patterns=[mtp_model_file],
                local_dir=mtp_dir,
                label=f"外挂 MTP 投机草案头 ({os.path.basename(mtp_model_file)})",
                overall_start=58.0,
                overall_end=62.0,
            )
            cand_mtp = os.path.realpath(os.path.join(mtp_dir, mtp_model_file))
            if cand_mtp.startswith(os.path.realpath(mtp_dir) + os.sep) and os.path.isfile(cand_mtp):
                external_mtp_path = cand_mtp
            else:
                mtp_missing_warn = f"未在 {mtp_model_repo} 找到指定外挂 MTP 文件 ({mtp_model_file})，已降级为标准解码"
                write_status(
                    "downloading_model",
                    f"⚠️ {mtp_missing_warn}",
                    mtp_enabled=False,
                    mtp_fallback_warning=mtp_missing_warn,
                )

        lora_path = ""
        if lora_file and ".." not in lora_file and not lora_file.startswith("/"):
            lora_dir = f"{MODEL_DIR}/_lora"
            os.makedirs(lora_dir, exist_ok=True)
            _snapshot_download_with_progress(
                repo_id=lora_repo,
                allow_patterns=[lora_file],
                local_dir=lora_dir,
                label=f"LoRA 补丁 ({os.path.basename(lora_file)})",
                overall_start=60.0,
                overall_end=63.0,
            )
            cand_lora = os.path.realpath(os.path.join(lora_dir, lora_file))
            if cand_lora.startswith(os.path.realpath(lora_dir) + os.sep) and os.path.isfile(cand_lora):
                lora_path = cand_lora

        all_ggufs = []
        for root_d, _, fnames in os.walk(repo_model_dir):
            rel_dir = os.path.relpath(root_d, repo_model_dir).replace("\\", "/").lower()
            if (
                rel_dir in {"mtp", "dspark", "ngram", "engram"}
                or rel_dir.startswith(("mtp/", "dspark/", "ngram/", "engram/"))
                or "/mtp/" in f"/{rel_dir}/"
                or "/dspark/" in f"/{rel_dir}/"
                or "/dflash/" in f"/{rel_dir}/"
                or "/comparison/" in f"/{rel_dir}/"
            ):
                continue
            for fn in fnames:
                low = fn.lower()
                if not low.endswith(".gguf") or "mmproj" in low or "lora" in low or low.startswith(("mtp-", "dspark-", "dflash-", "eagle3-")) or "-dflash-" in low or "ngram" in low or "engram" in low:
                    continue
                all_ggufs.append(os.path.join(root_d, fn))
        all_ggufs.sort()
        q_low = quant.lower()
        q_matched = []
        if q_low:
            if "/" in q_low:
                q_dir, q_tail = q_low.rsplit("/", 1)
                q_tail_pat = re.compile(rf"(?:^|(?<!ud)(?<!ad)(?<!rco)[-_/\.]|/){re.escape(q_tail)}(?:$|[-_/\.])")
                q_matched = [
                    p for p in all_ggufs
                    if os.path.relpath(p, repo_model_dir).replace("\\", "/").lower().startswith(q_dir + "/")
                    and q_tail_pat.search(os.path.basename(p).lower())
                ]
            else:
                q_matched = [
                    p for p in all_ggufs
                    if q_low in os.path.relpath(p, repo_model_dir).replace("\\", "/").lower().split("/")[:-1]
                ]
                if not q_matched:
                    q_pat = re.compile(rf"(?:^|(?<!ud)(?<!ad)(?<!rco)[-_/\.]|/){re.escape(q_low)}(?:$|[-_/\.])")
                    q_matched = [
                        p for p in all_ggufs
                        if q_pat.search(os.path.relpath(p, repo_model_dir).replace("\\", "/").lower())
                    ]
            if not q_matched:
                q_matched = [p for p in all_ggufs if q_low in p.lower()]
        pool = q_matched or all_ggufs
        first_shards = [p for p in pool if "-00001-of-" in os.path.basename(p).lower()]
        shards = first_shards or pool
        if not shards:
            raise RuntimeError(f"未在 {repo_model_dir} 找到匹配的 GGUF 权重文件 (quant={quant})")
        model_file = shards[0]

        offload_note = "Engram CPU 卸载 + CUDA 12.8" if is_qwen4 else "CUDA 12.8 GPU 卸载"
        write_status("starting_server", f"正在启动 llama-server（{model_alias} · {offload_note}）...")
        subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
        subprocess.run(["pkill", "-x", "cloudflared"], stderr=subprocess.DEVNULL)
        _kill_stale_strata()
        time.sleep(1)
        if not _free_listen_port(port):
            raise RuntimeError(f"端口 {port} 仍被其他进程占用（{sorted(_listen_pids(port))}），无法启动 llama-server")

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = f"{server_dir}:{cudart_dir}:" + env.get("LD_LIBRARY_PATH", "")

        help_text = ""
        try:
            hp = subprocess.run(
                [f"{server_dir}/llama-server", "--help"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=15,
            )
            help_text = hp.stdout or ""
        except Exception:
            help_text = ""

        ple_file = shared_ple_override
        if not ple_file:
            ple_file = _find_external_ple_file(repo_model_dir, model_file) if is_qwen4 else ""
        if is_qwen4 and (not ple_file) and model_file and ("-00001-of-" not in os.path.basename(model_file).lower()):
            try:
                m_sz = os.path.getsize(model_file)
            except OSError:
                m_sz = 0
            # Single-file community Qwen4 GGUFs (e.g. Fable-5) omit the 20.5B engram table and require --ple
            if 0 < m_sz < int(20 * 1024**3):
                shared_ple_dir = f"{MODEL_DIR}/_shared_qwen4_engram"
                os.makedirs(shared_ple_dir, exist_ok=True)
                shared_ple_rel = "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file"
                shared_ple_path = os.path.join(shared_ple_dir, shared_ple_rel)
                if not (os.path.exists(shared_ple_path) and os.path.getsize(shared_ple_path) > int(5 * 1024**3)):
                    write_status(
                        "downloading_model",
                        "检测到单文件 Qwen4 权重，正在自动拉取共享 Engram 词表（IQ4_NL · 10.7 GiB，首次拉取后续复用）...",
                        progress={"phase": "downloading_model", "phase_label": "拉取共享 Engram 词表", "percent": 60.0, "overall_percent": 58.0},
                    )
                    try:
                        from huggingface_hub import hf_hub_download
                        hf_hub_download(
                            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
                            filename=shared_ple_rel,
                            local_dir=shared_ple_dir,
                        )
                    except Exception:
                        pass
                if os.path.exists(shared_ple_path) and os.path.getsize(shared_ple_path) > int(5 * 1024**3):
                    ple_file = shared_ple_path
        if ple_file and help_text and ("--ple" not in help_text):
            base1 = os.path.basename(model_file)
            idx_tag = base1.lower().find("-00001-of-")
            if idx_tag > 0:
                link_s2 = os.path.join(os.path.dirname(model_file), base1[:idx_tag] + "-00002-of-00002.gguf")
                if os.path.islink(link_s2):
                    try:
                        if os.path.realpath(link_s2) != os.path.realpath(ple_file):
                            os.unlink(link_s2)
                            os.symlink(ple_file, link_s2)
                    except OSError:
                        pass
                elif not os.path.exists(link_s2):
                    try:
                        os.symlink(ple_file, link_s2)
                    except OSError:
                        pass
                ple_file = ""

        cfg_batch_size = max(128, min(int(CFG.get("batch_size") or 2048), 4096))
        cfg_ubatch = max(128, min(int(CFG.get("ubatch") or 1024), cfg_batch_size))
        cfg_spec_type = str(CFG.get("spec_type") or "draft-mtp").strip().lower()
        if cfg_spec_type not in {"draft-mtp", "draft-eagle3", "draft-dspark", "draft-dflash", "draft-dflash2", "ngram-simple", "ngram-mod"}:
            cfg_spec_type = "draft-mtp"
        cfg_slot_save_path = str(CFG.get("slot_save_path") if CFG.get("slot_save_path") is not None else "/tmp/llama-kv-slots").strip()
        if cfg_slot_save_path:
            try:
                os.makedirs(cfg_slot_save_path, exist_ok=True)
                _prune_slot_save_dir(cfg_slot_save_path, max_bytes=2 * 1024 * 1024 * 1024)
            except OSError:
                cfg_slot_save_path = ""

        def _build_llama_cmd(use_mtp: bool, ubatch: int = 1024, eff_ctx: int = 0, use_ext_mtp: bool = True, eff_moe_mib: int = 0, eff_np: int = 1, batch_size: int = 0):
            use_ctx = int(eff_ctx or ctx_size)
            use_batch = int(batch_size or cfg_batch_size)
            return _assemble_llama_cmd(
                server_dir=server_dir,
                model_file=model_file,
                model_alias=model_alias,
                is_qwen4=is_qwen4,
                model_family=model_family,
                builtin_mtp=builtin_mtp,
                use_ctx=use_ctx,
                batch_size=use_batch,
                ubatch=ubatch,
                kv_cache_type=kv_cache_type,
                sampling_profile=sampling_profile,
                cache_ram_mb=cache_ram_mb,
                cache_reuse=cache_reuse,
                n_parallel=eff_np,
                use_mtp=use_mtp,
                mtp_draft_max=mtp_draft_max,
                spec_type=cfg_spec_type,
                external_mtp_path=(external_mtp_path if use_ext_mtp else ""),
                moe_cache_mib=eff_moe_mib,
                moe_cache_cpu_share=moe_cache_cpu_share,
                port=port,
                enable_vision=enable_vision,
                mmproj_file=mmproj_file,
                api_key=api_key,
                help_text=help_text,
                lora_path=lora_path,
                lora_scale=lora_scale,
                ple_file=ple_file,
                slot_save_path=cfg_slot_save_path,
            )

        def _read_llama_log_tail(max_chars: int = 8000):
            try:
                with open(LLAMA_LOG, "r", encoding="utf-8", errors="replace") as lf:
                    return lf.read()[-max_chars:]
            except Exception:
                return ""

        def _launch_and_wait(use_mtp: bool, ubatch: int = 1024, eff_ctx: int = 0, use_ext_mtp: bool = True, eff_moe_mib: int = 0, eff_np: int = 1):
            use_ctx = int(eff_ctx or ctx_size)
            cmd = _build_llama_cmd(
                use_mtp,
                ubatch=ubatch,
                eff_ctx=use_ctx,
                use_ext_mtp=use_ext_mtp,
                eff_moe_mib=eff_moe_mib,
                eff_np=eff_np,
            )
            with open(LLAMA_LOG, "w", encoding="utf-8") as llama_log_fp:
                proc = subprocess.Popen(
                    cmd,
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=llama_log_fp,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            health_timeout_sec = 300 if (use_mtp and cfg_spec_type in {"draft-dspark", "draft-dflash2"}) else 240
            for sec in range(health_timeout_sec):
                if proc.poll() is not None:
                    return None, proc.returncode, _read_llama_log_tail(2000)
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
                    if api_key:
                        req.add_header("Authorization", f"Bearer {api_key}")
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        if resp.status == 200 and json.loads(resp.read().decode()).get("status") == "ok":
                            # make sure the listener is OUR llama-server, not a stale server on the same port
                            owners = _listen_pids(port)
                            if proc.poll() is None and (not owners or proc.pid in owners):
                                return proc, 0, ""
                except Exception:
                    pass
                if sec % 5 == 0:
                    cur_hw = _gpu_ram_stats()
                    vram_part = (
                        f" · 显存 {cur_hw['vram_used_mb']}/{cur_hw['vram_total_mb']} MiB"
                        if cur_hw.get("vram_total_mb")
                        else ""
                    )
                    if eff_moe_mib > 0 and use_mtp:
                        mtp_tag = "MTP=已因MoE卸载自动关闭"
                    elif use_mtp and _is_ngram_spec(cfg_spec_type):
                        mtp_tag = f"{cfg_spec_type} n={mtp_draft_max}"
                    elif use_mtp and cfg_spec_type == "draft-dflash2":
                        mtp_tag = f"DFlash-2 n={mtp_draft_max}"
                    elif use_mtp and cfg_spec_type == "draft-dflash":
                        mtp_tag = f"DFlash n={mtp_draft_max}"
                    elif use_mtp and cfg_spec_type == "draft-dspark":
                        mtp_tag = f"DSpark n={mtp_draft_max}"
                    elif use_mtp and cfg_spec_type == "draft-eagle3":
                        mtp_tag = f"EAGLE-3 n={mtp_draft_max}"
                    else:
                        mtp_tag = f"MTP n={mtp_draft_max}" + ("(外挂)" if (use_mtp and use_ext_mtp and external_mtp_path) else "") if use_mtp else "标准解码"
                    moe_tag = f" · MoE缓存={eff_moe_mib}MiB" if eff_moe_mib > 0 else ""
                    spec_warmup_hint = (
                        " · 首次推理预热约 64–70s"
                        if (use_mtp and cfg_spec_type == "draft-dspark")
                        else (" · DFlash-2 首次推理预热约 30–90s" if (use_mtp and cfg_spec_type == "draft-dflash2") else "")
                    )
                    load_pct = _asymptotic_pct(sec, tau=75.0, cap=96.0)
                    write_status(
                        "loading_model",
                        f"正在加载权重至显存与 mmap（{mtp_tag} · KV={kv_cache_type}{moe_tag}{vram_part}{spec_warmup_hint} · 已等待 {_format_eta(sec)}）...",
                        llama_pid=proc.pid,
                        mtp_enabled=use_mtp,
                        ctx_size=use_ctx,
                        moe_cache_enabled=(eff_moe_mib > 0),
                        moe_cache_mib=eff_moe_mib,
                        n_parallel=eff_np,
                        progress={
                            "phase": "loading_model",
                            "phase_label": "装载显存与 mmap",
                            "percent": round(load_pct, 1),
                            "elapsed_sec": sec,
                            "overall_percent": round(64.0 + load_pct * 0.18, 1),
                        },
                    )
                time.sleep(1)
            return None, -1, f"等待 llama-server /health 超时（{health_timeout_sec}s）"

        # Proactive VRAM protection on 16GB (15.00 GiB) T4 for Qwen3.6 / Inkling-2 / Muse Glimmer tight budget and vision+16K
        init_ubatch = cfg_ubatch
        if stats["vram_total_mb"] and stats["vram_total_mb"] <= 16500:
            if model_family in {"qwen3.6", "inkling2", "muse_glimmer"}:
                cfg_batch_size = min(cfg_batch_size, 512)
                init_ubatch = min(init_ubatch, 256)
            elif enable_vision and ctx_size >= 16384:
                init_ubatch = min(init_ubatch, 512)
        want_mtp = _should_enable_speculative(
            mtp_draft_max=mtp_draft_max,
            is_qwen4=is_qwen4,
            builtin_mtp=builtin_mtp,
            external_mtp_path=external_mtp_path,
            spec_type=cfg_spec_type,
        )
        mtp_enabled = want_mtp
        use_ext_mtp = bool(want_mtp and external_mtp_path)
        mtp_fallback_warn = mtp_missing_warn
        oom_fallback_warn = ""
        eff_ctx = ctx_size
        eff_np = n_parallel
        eff_moe_mib = 0
        moe_cache_note = ""
        if moe_cache_enabled:
            est_model_gpu_mib = _estimate_gpu_model_mib(model_file, pool, is_qwen4=is_qwen4)
            eff_moe_mib, moe_cache_note = _compute_auto_moe_cache_mib(
                vram_total_mb=stats["vram_total_mb"],
                ctx_size=eff_ctx,
                kv_cache_type=kv_cache_type,
                enable_vision=bool(enable_vision and mmproj_file),
                has_external_mtp=use_ext_mtp,
                requested_mib=moe_cache_req_mib,
                model_gpu_mib=est_model_gpu_mib,
            )

        llama_proc, exit_code, err_tail = _launch_and_wait(
            want_mtp,
            ubatch=init_ubatch,
            eff_ctx=eff_ctx,
            use_ext_mtp=use_ext_mtp,
            eff_moe_mib=eff_moe_mib,
            eff_np=eff_np,
        )
        if llama_proc is None:
            low_err = (err_tail or "").lower()
            is_oom = any(k in low_err for k in (
                "out of memory", "cudamalloc failed", "failed to allocate",
                "ggml_backend_cuda_buffer_type_alloc_buffer", "cuda error", "oom",
            ))
            is_mtp_err = want_mtp and any(k in low_err for k in (
                "mtp", "spec-type", "spec_type", "draft", "speculative",
                "blk.40", "gemma4-assistant", "unknown argument", "failed to create mtp",
                "dspark", "dflash", "confidence head",
            ))
            if is_oom:
                eff_ctx = min(ctx_size, 16384)
                eff_np = 1
                mtp_enabled = False
                use_ext_mtp = False
                if eff_moe_mib > 0:
                    eff_moe_mib = max(2048, int((eff_moe_mib * 0.7) // 256 * 256))
                    oom_fallback_warn = f"显存不足已自动收缩参数（MoE缓存={eff_moe_mib}MiB, ub=512, ctx={eff_ctx}, np=1, 关闭 MTP）"
                else:
                    oom_fallback_warn = f"显存不足已自动降级稳健参数（ub=512, ctx={eff_ctx}, np=1, 关闭 MTP）"
                write_status(
                    "starting_server",
                    f"{oom_fallback_warn}...",
                    mtp_enabled=False,
                    ctx_size=eff_ctx,
                    moe_cache_enabled=(eff_moe_mib > 0),
                    moe_cache_mib=eff_moe_mib,
                    n_parallel=eff_np,
                    oom_fallback_warning=oom_fallback_warn,
                )
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                time.sleep(1)
                llama_proc, exit_code, err_tail = _launch_and_wait(
                    False,
                    ubatch=min(init_ubatch, 512),
                    eff_ctx=eff_ctx,
                    use_ext_mtp=False,
                    eff_moe_mib=eff_moe_mib,
                    eff_np=eff_np,
                )
            elif is_mtp_err:
                mtp_fallback_warn = "外挂或内置 MTP 预测层不兼容，已自动降级为标准解码启动"
                mtp_enabled = False
                use_ext_mtp = False
                write_status(
                    "starting_server",
                    f"{mtp_fallback_warn}...",
                    mtp_enabled=False,
                    mtp_fallback_warning=mtp_fallback_warn,
                )
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                time.sleep(1)
                llama_proc, exit_code, err_tail = _launch_and_wait(
                    False,
                    ubatch=init_ubatch,
                    eff_ctx=eff_ctx,
                    use_ext_mtp=False,
                    eff_moe_mib=eff_moe_mib,
                    eff_np=eff_np,
                )

        if llama_proc is None:
            raise RuntimeError(f"llama-server 启动失败 (code={exit_code}): {err_tail}")

        # Verify llama-server did NOT silently disable MTP (b13090+ logs 'failed to create MTP context' and stays 200 OK!)
        if mtp_enabled:
            boot_log = _read_llama_log_tail(12000).lower()
            if any(k in boot_log for k in (
                "failed to create mtp", "mtp block missing", "n_layer_nextn == 0",
                "unknown speculative type", "disabling speculative",
                "failed to create dspark", "failed to create dflash", "confidence head",
            )):
                mtp_enabled = False
                use_ext_mtp = False
                mtp_fallback_warn = "当前 GGUF 未包含兼容 MTP 层，llama-server 已静默回退为标准解码"

        ctx_size = eff_ctx
        mtp_mode = (
            cfg_spec_type
            if (mtp_enabled and _is_ngram_spec(cfg_spec_type))
            else ("external" if (mtp_enabled and use_ext_mtp) else ("builtin" if mtp_enabled else "off"))
        )
        cache_reuse_active = 0 if (enable_vision and mmproj_file) else (cache_reuse if ((not help_text) or ("--cache-reuse" in help_text)) else 0)
        warm_intro = (
            "模型已载入，正在执行 1-token 内存热身（首次 Engram 分页可能需要 1~3 分钟）..."
            if is_qwen4
            else (
                "模型已载入，正在执行 1-token 预热（DSpark 首次推理预热约 64–70 秒）..."
                if (mtp_enabled and cfg_spec_type == "draft-dspark")
                else (
                    "模型已载入，正在执行 1-token 预热（DFlash-2 首次推理预热可能需 30–90 秒）..."
                    if (mtp_enabled and cfg_spec_type == "draft-dflash2")
                    else "模型已载入，正在执行 1-token 快速热身（约 5~15 秒）..."
                )
            )
        )
        write_status(
            "warming_up",
            warm_intro,
            llama_pid=llama_proc.pid,
            ctx_size=ctx_size,
            mtp_enabled=mtp_enabled,
            mtp_mode=mtp_mode,
            mtp_fallback_warning=mtp_fallback_warn,
            oom_fallback_warning=oom_fallback_warn,
            moe_cache_enabled=(eff_moe_mib > 0),
            moe_cache_mib=eff_moe_mib,
            moe_cache_note=moe_cache_note,
            cache_reuse_active=cache_reuse_active,
            n_parallel=eff_np,
            progress={"phase": "warming_up", "phase_label": "内存热身", "percent": 5.0, "elapsed_sec": 0, "overall_percent": 83.0},
        )
        warmup_warn = ""
        warm_stop = threading.Event()
        warm_t0 = time.monotonic()

        def _warm_mon():
            while not warm_stop.wait(5.0):
                el = int(time.monotonic() - warm_t0)
                hw = _gpu_ram_stats()
                ram_s = f"RAM {hw['ram_used_gb']:.1f}/{hw['ram_total_gb']:.1f} GB" if hw.get("ram_total_gb") else ""
                vram_s = f"VRAM {hw['vram_used_mb']}/{hw['vram_total_mb']} MiB" if hw.get("vram_total_mb") else ""
                hw_s = " · ".join([x for x in (ram_s, vram_s) if x])
                hw_part = f" · {hw_s}" if hw_s else ""
                w_pct = _asymptotic_pct(el, tau=(90.0 if is_qwen4 else 15.0), cap=96.0)
                warm_sub = "Engram 分页中" if is_qwen4 else "CUDA Kernel 预热中"
                write_status(
                    "warming_up",
                    f"正在执行 1-token 内存热身（{warm_sub}{hw_part} · 已等待 {_format_eta(el)}）...",
                    llama_pid=llama_proc.pid,
                    ctx_size=ctx_size,
                    mtp_enabled=mtp_enabled,
                    mtp_mode=mtp_mode,
                    moe_cache_enabled=(eff_moe_mib > 0),
                    moe_cache_mib=eff_moe_mib,
                    cache_reuse_active=cache_reuse_active,
                    n_parallel=eff_np,
                    progress={
                        "phase": "warming_up",
                        "phase_label": "内存热身",
                        "percent": round(w_pct, 1),
                        "elapsed_sec": el,
                        "overall_percent": round(83.0 + w_pct * 0.10, 1),
                    },
                )

        wt = threading.Thread(target=_warm_mon, name="warmup-progress", daemon=True)
        wt.start()
        try:
            warm_ctk = {"reasoning_effort": "none"} if model_family == "inkling2" else {"enable_thinking": False}
            warm_body = json.dumps({
                "model": model_alias,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": warm_ctk,
            }).encode("utf-8")
            warm_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=warm_body,
                method="POST",
            )
            warm_req.add_header("Content-Type", "application/json")
            if api_key:
                warm_req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(warm_req, timeout=420) as wresp:
                wresp.read()
        except Exception as w_exc:
            warmup_warn = f"预热阶段提示: {w_exc}"
        finally:
            warm_stop.set()
            wt.join(timeout=2.0)

        tunnel_url = ""
        tunnel_pid = None
        tunnel_warn = ""
        if enable_tunnel:
            write_status(
                "starting_tunnel",
                "热身完成，正在建立安全零注册 Cloudflared 流式隧道...",
                llama_pid=llama_proc.pid,
                ctx_size=ctx_size,
                mtp_enabled=mtp_enabled,
                mtp_fallback_warning=mtp_fallback_warn,
                oom_fallback_warning=oom_fallback_warn,
                progress={"phase": "starting_tunnel", "phase_label": "建立流式隧道", "percent": 50.0, "overall_percent": 95.0},
            )
            try:
                cf_bin = f"{WORK_DIR}/cloudflared"
                if not os.path.isfile(cf_bin) or os.path.getsize(cf_bin) == 0:
                    cf_part = cf_bin + ".part"
                    run_step([
                        "wget", "-q", "-O", cf_part,
                        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
                    ])
                    os.replace(cf_part, cf_bin)
                    os.chmod(cf_bin, 0o755)
                pat = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
                rate_limited_429 = False
                for attempt in range(3):
                    cf_cmd = [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"]
                    if attempt != 1:
                        cf_cmd.extend(["--protocol", "http2"])
                    with open(TUNNEL_LOG, "w", encoding="utf-8") as tlog_fp:
                        tproc = subprocess.Popen(
                            cf_cmd,
                            stdin=subprocess.DEVNULL,
                            stdout=tlog_fp,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    tunnel_pid = tproc.pid
                    for _ in range(18):
                        if tproc.poll() is not None:
                            break
                        try:
                            with open(TUNNEL_LOG, "r", encoding="utf-8", errors="replace") as tf:
                                txt = tf.read()
                            m = pat.search(txt)
                            if m:
                                tunnel_url = m.group(0)
                                break
                            low_txt = txt.lower()
                            if ("status 429" in low_txt) or ("too many requests" in low_txt) or ("tunnelstore request failed" in low_txt):
                                rate_limited_429 = True
                                break
                        except Exception:
                            pass
                        time.sleep(1)
                    if tunnel_url:
                        break
                    try:
                        with open(TUNNEL_LOG, "r", encoding="utf-8", errors="replace") as tf:
                            lines = [ln.strip() for ln in tf.read().splitlines() if ln.strip()]
                        if lines:
                            tunnel_warn = lines[-1][:300]
                            low_w = tunnel_warn.lower()
                            if ("429" in low_w) or ("too many requests" in low_w) or ("tunnelstore request failed" in low_w):
                                rate_limited_429 = True
                    except Exception:
                        pass
                    if tproc.poll() is None:
                        tproc.terminate()
                        try:
                            tproc.wait(timeout=3)
                        except Exception:
                            tproc.kill()
                    tunnel_pid = None
                    if rate_limited_429:
                        break
                    if attempt < 2:
                        time.sleep(3 + attempt * 2)
            except Exception as cf_exc:
                tunnel_warn = str(cf_exc)
                tunnel_pid = None

        transport = "tunnel" if tunnel_url else "kernel_relay"
        if tunnel_url:
            suffix = f"（隧道通道: {tunnel_url}）"
        elif "429" in tunnel_warn:
            suffix = "（Cloudflare 429 限流，已自动使用内核 WebSocket 实时流式中继）"
        else:
            suffix = "（内核 WebSocket 实时流式中继）"
        write_status(
            "ready",
            f"{model_alias} 推理服务已就绪{suffix}",
            engine="llama.cpp",
            llama_pid=llama_proc.pid,
            tunnel_pid=tunnel_pid,
            tunnel_url=tunnel_url,
            transport=transport,
            tunnel_warning=tunnel_warn,
            warmup_warning=warmup_warn,
            ctx_size=ctx_size,
            mtp_enabled=mtp_enabled,
            mtp_mode=mtp_mode,
            mtp_fallback_warning=mtp_fallback_warn,
            oom_fallback_warning=oom_fallback_warn,
            strata_fallback_warning=strata_fallback_warn,
            moe_cache_enabled=(eff_moe_mib > 0),
            moe_cache_mib=eff_moe_mib,
            moe_cache_note=moe_cache_note,
            cache_reuse_active=cache_reuse_active,
            n_parallel=eff_np,
            progress={"phase": "ready", "phase_label": "服务就绪", "percent": 100.0, "overall_percent": 100.0},
        )
        return 0
    except Exception as exc:
        write_status("failed", f"部署失败: {exc}", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def build_remote_worker_script(config: Dict[str, Any]) -> str:
    """Return a standalone Python script string configured for the requested Colab run."""
    cfg_json = json.dumps(config, ensure_ascii=False)
    return _WORKER_TEMPLATE.replace("__CFG_JSON__", repr(cfg_json))

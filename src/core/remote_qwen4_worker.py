"""Generator for the self-contained headless Qwen4-35B-A3B Colab worker script.

Runs inside Google Colab (/content/qwen4_studio/worker.py):
- Downloads precompiled llama.cpp b13098 CUDA 12.8 + cudart (explicit LD_LIBRARY_PATH)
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
    kv_factor = 0.025 if kv_low == "q4_0" else (0.045 if kv_low == "q8_0" else 0.09)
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
    spec_draft_p_min=0.2,
    model_family="",
):
    fam = str(model_family or ("qwen4" if is_qwen4 else "generic")).strip().lower()
    is_q4 = bool(is_qwen4 or fam == "qwen4")
    c = [
        f"{server_dir}/llama-server",
        "-m", model_file,
        "--alias", model_alias,
        "--load-mode", "mmap",
        "--fit", "off",
    ]
    if is_q4 and ((not help_text) or ("--lazy-mode" in help_text)):
        c.extend(["--lazy-mode", "on"])
    if (not help_text) or ("--no-warmup" in help_text):
        c.append("--no-warmup")
    if is_q4:
        c.extend(["-ot", "per_layer_token_embd=CPU"])
    eff_np = max(1, min(int(n_parallel or 1), 4))
    c.extend([
        "-ngl", "99",
        "-c", str(int(use_ctx)),
        "-np", str(eff_np),
        "-b", "2048",
        "-ub", str(int(ubatch)),
        "-ctk", kv_cache_type,
        "-ctv", kv_cache_type,
        "-fa", "on",
    ])
    eff_moe_mib = int(moe_cache_mib or 0)
    if eff_moe_mib > 0 and ((not help_text) or ("--moe-cache-mib" in help_text and ("-cmoe" in help_text or "--cpu-moe" in help_text))):
        c.extend(["-cmoe", "--moe-cache-mib", str(eff_moe_mib)])
        cpu_share = max(0.0, min(float(moe_cache_cpu_share or 0.0), 1.0))
        if cpu_share > 0.0 and ((not help_text) or ("--moe-cache-cpu-share" in help_text)):
            c.extend(["--moe-cache-cpu-share", f"{cpu_share:.2f}"])
    is_qwen_fam = bool(is_q4 or fam == "qwen3.5")
    if not is_qwen_fam:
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
    mtp_capable = bool(is_q4 or external_mtp_path)
    if use_mtp and mtp_capable and int(mtp_draft_max or 0) > 0 and ((not help_text) or ("--spec-type" in help_text)):
        c.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(int(mtp_draft_max))])
        eff_p_min = max(0.0, min(float(spec_draft_p_min if spec_draft_p_min is not None else 0.2), 0.95))
        if eff_p_min > 0.0 and ((not help_text) or ("--spec-draft-p-min" in help_text)):
            c.extend(["--spec-draft-p-min", f"{eff_p_min:.2f}"])
        if (not help_text) or ("--cache-type-k-draft" in help_text):
            c.extend(["--cache-type-k-draft", kv_cache_type])
        if (not help_text) or ("--cache-type-v-draft" in help_text):
            c.extend(["--cache-type-v-draft", kv_cache_type])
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
    stats = {"gpu_name": "", "vram_used_mb": 0, "vram_total_mb": 0, "ram_used_gb": 0.0, "ram_total_gb": 0.0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in out.split(",")]
        if len(parts) >= 3:
            stats["gpu_name"] = parts[0]
            stats["vram_used_mb"] = int(float(parts[1]))
            stats["vram_total_mb"] = int(float(parts[2]))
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
        "llama_tag": str(CFG.get("llama_tag") or "b13098"),
        "quant": CFG.get("quant", "UD-IQ2_XXS"),
        "ctx_size": int(CFG.get("ctx_size", 8192)),
        "enable_vision": bool(CFG.get("enable_vision", False)),
        "mtp_draft_max": int(CFG.get("mtp_draft_max", 3 if CFG.get("is_qwen4", True) else 0)),
        "mtp_model_file": str(CFG.get("mtp_model_file") or ""),
        "lora_file": str(CFG.get("lora_file") or ""),
        "kv_cache_type": str(CFG.get("kv_cache_type") or "q8_0"),
        "sampling_profile": str(CFG.get("sampling_profile") or "chat"),
        "cache_ram_mb": int(CFG.get("cache_ram_mb") or 2048),
        "cache_reuse": int(CFG.get("cache_reuse") if CFG.get("cache_reuse") is not None else 256),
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


def run_step(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if proc.returncode != 0:
        tail = (proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"命令失败 (code={proc.returncode}): {' '.join(cmd)} | {tail}")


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
):
    strata_bin = _locate_strata_bin()
    cached = bool(strata_bin)
    write_status(
        "downloading_engine",
        (
            "复用节点缓存的 Strata (Beta) 推理引擎..."
            if cached
            else "正在通过官方 install.sh 安装 Strata (Beta) 推理引擎（首次约 1~3 分钟）..."
        ),
        progress={
            "phase": "downloading_engine",
            "phase_label": "准备 Strata (Beta)",
            "percent": 100.0 if cached else 10.0,
            "overall_percent": 15.0 if cached else 8.0,
        },
    )
    if not strata_bin:
        inst_script = f"{WORK_DIR}/strata_install.sh"
        downloaded = False
        for url in (
            "https://github.com/Niko1221/Strata/raw/main/install.sh",
            "https://github.com/Niko1221/Strata/releases/latest/download/install.sh",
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
            raise RuntimeError("无法下载 Niko1221/Strata 官方 install.sh，请检查节点网络或切换回 llama.cpp")
        run_step(["bash", inst_script])
        strata_bin = _locate_strata_bin()
        if not strata_bin:
            raise RuntimeError("Strata 官方 install.sh 执行完成但未找到可执行 strata 二进制，请切换回 llama.cpp")

    write_status(
        "downloading_model",
        f"正在为 Strata (Beta) 拉取模型 {model_repo} ({quant})...",
        progress={"phase": "downloading_model", "phase_label": "下载模型权重", "percent": 5.0, "overall_percent": 24.0},
    )
    download_hf_with_progress(
        repo_id=model_repo,
        allow_patterns=download_patterns,
        local_dir=repo_model_dir,
        label=f"{model_repo} ({quant})",
        base_overall=22.0,
        span_overall=48.0,
    )

    gguf_files = sorted(
        glob.glob(f"{repo_model_dir}/**/*.gguf", recursive=True),
        key=lambda p: os.path.getsize(p),
        reverse=True,
    )
    model_target = gguf_files[0] if gguf_files else repo_model_dir

    env = os.environ.copy()
    if "T4" in str(stats.get("gpu_name") or "").upper():
        env["STRATA_SM75_PERF"] = "1"
    if api_key:
        env["STRATA_API_KEY"] = api_key

    help_txt = ""
    try:
        hp = subprocess.run(
            [strata_bin, "serve", "--help"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=10,
        )
        help_txt = hp.stdout or ""
    except Exception:
        help_txt = ""

    profile_path = f"{WORK_DIR}/strata_profile.json"
    profile_payload = {
        "schema_version": 1,
        "profile_name": "qwen4-studio",
        "host": "127.0.0.1",
        "port": int(port),
        "model": model_target,
        "ctx_size": int(ctx_size),
    }
    with open(profile_path, "w", encoding="utf-8") as pf:
        json.dump(profile_payload, pf, ensure_ascii=False, indent=2)

    if "--profile" in help_txt or ("--model" not in help_txt):
        cmd = [strata_bin, "serve", "--profile", profile_path, "--port", str(port)]
    else:
        cmd = [strata_bin, "serve", "--model", model_target, "--port", str(port)]
        if "--host" in help_txt:
            cmd.extend(["--host", "127.0.0.1"])
        if ctx_size > 0 and "--ctx-size" in help_txt:
            cmd.extend(["--ctx-size", str(ctx_size)])

    write_status(
        "loading_model",
        f"正在启动 Strata (Beta) 服务（{model_alias} · ctx={ctx_size} · KV={kv_cache_type}）...",
        progress={"phase": "loading_model", "phase_label": "加载 Strata 引擎", "percent": 20.0, "overall_percent": 75.0},
    )
    with open(STRATA_LOG, "w", encoding="utf-8") as slog_fp:
        strata_proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=slog_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    ready_ok = False
    t_wait0 = time.monotonic()
    while time.monotonic() - t_wait0 < 360.0:
        if strata_proc.poll() is not None:
            tail = ""
            try:
                with open(STRATA_LOG, "r", encoding="utf-8", errors="replace") as sf:
                    tail = sf.read()[-1000:]
            except Exception:
                pass
            raise RuntimeError(f"Strata (Beta) 进程提前退出 (code={strata_proc.returncode}): {tail}")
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
        time.sleep(2.0)

    if not ready_ok:
        strata_proc.terminate()
        raise RuntimeError("Strata (Beta) 服务在 360s 内未就绪，请检查 strata.log")

    tunnel_url = ""
    tunnel_pid = None
    tunnel_warn = ""
    if enable_tunnel:
        cf_bin = f"{WORK_DIR}/cloudflared"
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
                    txt = open(TUNNEL_LOG, "r", encoding="utf-8", errors="replace").read()
                    m = pat.search(txt)
                    if m:
                        tunnel_url = m.group(0)
                        break
                except Exception:
                    pass
                time.sleep(1.0)
        except Exception as cf_exc:
            tunnel_warn = str(cf_exc)

    transport = "tunnel" if tunnel_url else "kernel_relay"
    write_status(
        "ready",
        f"{model_alias} [Strata Beta] 推理服务已就绪",
        engine="strata",
        llama_pid=strata_proc.pid,
        strata_pid=strata_proc.pid,
        tunnel_pid=tunnel_pid,
        tunnel_url=tunnel_url,
        transport=transport,
        tunnel_warning=tunnel_warn,
        ctx_size=ctx_size,
        mtp_enabled=False,
        mtp_mode="off",
        n_parallel=1,
        progress={"phase": "ready", "phase_label": "服务就绪", "percent": 100.0, "overall_percent": 100.0},
    )
    return 0


def main():
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(LLAMA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    try:
        stats = _gpu_ram_stats()
        if not stats["gpu_name"]:
            write_status("failed", "未检测到 NVIDIA GPU，请勿在纯 CPU/TPU 节点部署大模型推理服务。", error="NO_GPU")
            return 1

        llama_tag = str(CFG.get("llama_tag") or "b13098")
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
            model_family = "qwen4" if ("qwen4" in low_mr or "qwen-4" in low_mr) else ("gemma4" if ("gemma-4" in low_mr or "gemma4" in low_mr) else ("qwen3.5" if ("qwen3.5" in low_mr or "qwen-3.5" in low_mr) else "generic"))
        is_qwen4 = bool(CFG.get("is_qwen4", model_family == "qwen4"))
        ctx_size = int(CFG.get("ctx_size") or 8192)
        port = int(CFG.get("llama_port") or 8081)
        api_key = str(CFG.get("api_key") or "")
        enable_vision = bool(CFG.get("enable_vision", False))
        enable_tunnel = bool(CFG.get("enable_tunnel", False))
        model_alias = str(CFG.get("model_alias") or "qwen4-35b-a3b")
        mtp_draft_max = max(0, min(int(CFG.get("mtp_draft_max", 3 if is_qwen4 else 0)), 4))
        mtp_model_repo = str(CFG.get("mtp_model_repo") or model_repo or "unsloth/Qwen4-35B-A3B-GGUF").strip()
        mtp_model_file = str(CFG.get("mtp_model_file") or "").strip().replace("\\", "/")
        lora_repo = str(CFG.get("lora_repo") or "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF").strip()
        lora_file = str(CFG.get("lora_file") or "").strip().replace("\\", "/")
        lora_scale = max(0.1, min(float(CFG.get("lora_scale") or 1.0), 2.0))
        kv_cache_type = str(CFG.get("kv_cache_type") or "q8_0").strip().lower()
        if kv_cache_type not in {"q8_0", "q4_0", "f16"}:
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

        engine_name = str(CFG.get("engine") or "llama.cpp").strip().lower()
        if engine_name == "strata":
            return _run_strata_pro_beta(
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
            )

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
                    if nm in {repo_slug, "_mmproj", "_mtp", "_lora"}:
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

        _prune_old_caches_if_low_disk()

        patterns = list(download_patterns)
        same_mmproj_repo = bool(enable_vision and mmproj_file_name and mmproj_repo.lower() == model_repo.lower())
        if same_mmproj_repo and mmproj_file_name not in patterns:
            patterns.append(mmproj_file_name)
        _snapshot_download_with_progress(
            repo_id=model_repo,
            allow_patterns=patterns,
            ignore_patterns=["MTP/*", "mtp_patch/*", "*LoRA*", "*lora*"],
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
            if rel_dir == "mtp" or rel_dir.startswith("mtp/") or "/mtp/" in f"/{rel_dir}/":
                continue
            for fn in fnames:
                low = fn.lower()
                if not low.endswith(".gguf") or "mmproj" in low or "lora" in low or low.startswith("mtp-"):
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
        time.sleep(1)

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

        def _build_llama_cmd(use_mtp: bool, ubatch: int = 1024, eff_ctx: int = 0, use_ext_mtp: bool = True, eff_moe_mib: int = 0, eff_np: int = 1):
            use_ctx = int(eff_ctx or ctx_size)
            return _assemble_llama_cmd(
                server_dir=server_dir,
                model_file=model_file,
                model_alias=model_alias,
                is_qwen4=is_qwen4,
                model_family=model_family,
                use_ctx=use_ctx,
                ubatch=ubatch,
                kv_cache_type=kv_cache_type,
                sampling_profile=sampling_profile,
                cache_ram_mb=cache_ram_mb,
                cache_reuse=cache_reuse,
                n_parallel=eff_np,
                use_mtp=use_mtp,
                mtp_draft_max=mtp_draft_max,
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
            for sec in range(240):
                if proc.poll() is not None:
                    return None, proc.returncode, _read_llama_log_tail(2000)
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
                    if api_key:
                        req.add_header("Authorization", f"Bearer {api_key}")
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        if resp.status == 200 and json.loads(resp.read().decode()).get("status") == "ok":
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
                    mtp_tag = f"MTP n={mtp_draft_max}" + ("(外挂)" if (use_mtp and use_ext_mtp and external_mtp_path) else "") if use_mtp else "标准解码"
                    moe_tag = f" · MoE缓存={eff_moe_mib}MiB" if eff_moe_mib > 0 else ""
                    load_pct = _asymptotic_pct(sec, tau=75.0, cap=96.0)
                    write_status(
                        "loading_model",
                        f"正在加载权重至显存与 mmap（{mtp_tag} · KV={kv_cache_type}{moe_tag}{vram_part} · 已等待 {_format_eta(sec)}）...",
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
            return None, -1, "等待 llama-server /health 超时（240s）"

        # Proactive VRAM protection on 16GB T4 when vision + large ctx are enabled together
        init_ubatch = 512 if (stats["vram_total_mb"] and stats["vram_total_mb"] <= 16500 and enable_vision and ctx_size >= 16384) else 1024
        want_mtp = bool(mtp_draft_max > 0 and (is_qwen4 or bool(external_mtp_path)))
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
                    ubatch=512,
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
            )):
                mtp_enabled = False
                use_ext_mtp = False
                mtp_fallback_warn = "当前 GGUF 未包含兼容 MTP 层，llama-server 已静默回退为标准解码"

        ctx_size = eff_ctx
        mtp_mode = ("external" if (mtp_enabled and use_ext_mtp) else ("builtin" if mtp_enabled else "off"))
        cache_reuse_active = 0 if (enable_vision and mmproj_file) else (cache_reuse if ((not help_text) or ("--cache-reuse" in help_text)) else 0)
        warm_intro = (
            "模型已载入，正在执行 1-token 内存热身（首次 Engram 分页可能需要 1~3 分钟）..."
            if is_qwen4
            else "模型已载入，正在执行 1-token 快速热身（约 5~15 秒）..."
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
            warm_body = json.dumps({
                "model": model_alias,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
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

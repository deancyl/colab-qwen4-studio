"""Generator for the self-contained headless Qwen4-35B-A3B Colab worker script.

Runs inside Google Colab (/content/qwen4_studio/worker.py):
- Downloads precompiled llama.cpp b13075 CUDA 12.8 + cudart (explicit LD_LIBRARY_PATH)
- Downloads unsloth/Qwen4-35B-A3B-GGUF (UD-IQ2_XXS / UD-IQ3_XXS) + optional mmproj-F16.gguf
- Launches llama-server on port 8081 with Engram mmap CPU offload, --jinja, and per-session --api-key
- Optionally launches zero-signup cloudflared quick tunnel for low-latency SSE streaming
- Writes atomic status snapshots to /content/qwen4_studio/status.json
"""

from __future__ import annotations

import json
from typing import Any, Dict

_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

CFG = json.loads(__CFG_JSON__)
WORK_DIR = "/content/qwen4_studio"
LLAMA_DIR = "/content/llama"
MODEL_DIR = "/content/models/qwen4"
STATUS_FILE = f"{WORK_DIR}/status.json"
LLAMA_LOG = f"{WORK_DIR}/llama_server.log"
TUNNEL_LOG = f"{WORK_DIR}/cloudflared.log"

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(LLAMA_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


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
        "updated_at": time.time(),
        "pid": os.getpid(),
        "llama_tag": str(CFG.get("llama_tag") or "b13090"),
        "quant": CFG.get("quant", "UD-IQ2_XXS"),
        "ctx_size": int(CFG.get("ctx_size", 8192)),
        "enable_vision": bool(CFG.get("enable_vision", False)),
        "mtp_draft_max": int(CFG.get("mtp_draft_max", 3 if CFG.get("is_qwen4", True) else 0)),
        "kv_cache_type": str(CFG.get("kv_cache_type") or "q8_0"),
        "sampling_profile": str(CFG.get("sampling_profile") or "chat"),
        "cache_ram_mb": int(CFG.get("cache_ram_mb") or 4096),
        "port": int(CFG.get("llama_port", 8081)),
        "model_alias": CFG.get("model_alias", "qwen4-35b-a3b"),
        **_gpu_ram_stats(),
        **extra,
    }
    tmp = STATUS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, STATUS_FILE)


def run_step(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if proc.returncode != 0:
        tail = (proc.stdout or "").strip()[-1200:]
        raise RuntimeError(f"命令失败 (code={proc.returncode}): {' '.join(cmd)} | {tail}")


def main():
    try:
        stats = _gpu_ram_stats()
        if not stats["gpu_name"]:
            write_status("failed", "未检测到 NVIDIA GPU，请勿在纯 CPU/TPU 节点部署 Qwen4-35B-A3B。", error="NO_GPU")
            return 1

        llama_tag = str(CFG.get("llama_tag") or "b13090")
        model_repo = str(CFG.get("model_repo") or "unsloth/Qwen4-35B-A3B-GGUF")
        quant = str(CFG.get("quant") or "UD-IQ2_XXS")
        download_patterns = CFG.get("download_patterns")
        if not isinstance(download_patterns, list) or not download_patterns:
            download_patterns = [f"{quant}/*", f"*{quant}*.gguf"]
        mmproj_repo = str(CFG.get("mmproj_repo") or model_repo)
        mmproj_file_name = str(CFG.get("mmproj_file") or "mmproj-F16.gguf")
        is_qwen4 = bool(CFG.get("is_qwen4", "qwen4" in model_repo.lower()))
        ctx_size = int(CFG.get("ctx_size") or 8192)
        port = int(CFG.get("llama_port") or 8081)
        api_key = str(CFG.get("api_key") or "")
        enable_vision = bool(CFG.get("enable_vision", False))
        enable_tunnel = bool(CFG.get("enable_tunnel", True))
        model_alias = str(CFG.get("model_alias") or "qwen4-35b-a3b")
        mtp_draft_max = max(0, min(int(CFG.get("mtp_draft_max", 3 if is_qwen4 else 0)), 4))
        kv_cache_type = str(CFG.get("kv_cache_type") or "q8_0").strip().lower()
        if kv_cache_type not in {"q8_0", "q4_0", "f16"}:
            kv_cache_type = "q8_0"
        sampling_profile = str(CFG.get("sampling_profile") or "chat").strip().lower()
        if sampling_profile not in {"chat", "coding"}:
            sampling_profile = "chat"
        cache_ram_mb = max(0, min(int(CFG.get("cache_ram_mb") or 4096), 24576))

        repo_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_repo).strip("_") or "qwen4"
        repo_model_dir = f"{MODEL_DIR}/{repo_slug}"
        os.makedirs(repo_model_dir, exist_ok=True)

        write_status("downloading_engine", f"正在下载预编译 llama.cpp {llama_tag} (CUDA 12.8)...")
        base_url = f"https://github.com/ggml-org/llama.cpp/releases/download/{llama_tag}"
        server_dir = f"{LLAMA_DIR}/llama-{llama_tag}"
        cudart_dir = f"{LLAMA_DIR}/cudart-llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64"
        for fn, check_path in [
            (f"llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", f"{server_dir}/llama-server"),
            (f"cudart-llama-{llama_tag}-bin-ubuntu-cuda-12.8-x64.tar.gz", cudart_dir),
        ]:
            dst = f"{LLAMA_DIR}/{fn}"
            if not os.path.exists(check_path):
                if not os.path.isfile(dst) or os.path.getsize(dst) == 0:
                    part = dst + ".part"
                    run_step(["wget", "-q", "-O", part, f"{base_url}/{fn}"])
                    os.replace(part, dst)
                run_step(["tar", "-xzf", dst, "-C", LLAMA_DIR])

        vision_note = f" + 视觉投影 {mmproj_file_name}" if (enable_vision and mmproj_file_name) else ""
        write_status("downloading_model", f"正在下载 {model_repo} ({quant}){vision_note}...")
        run_step([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub", "hf_transfer"])
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        from huggingface_hub import snapshot_download

        patterns = list(download_patterns)
        same_mmproj_repo = bool(enable_vision and mmproj_file_name and mmproj_repo.lower() == model_repo.lower())
        if same_mmproj_repo and mmproj_file_name not in patterns:
            patterns.append(mmproj_file_name)
        snapshot_download(
            repo_id=model_repo,
            allow_patterns=patterns,
            local_dir=repo_model_dir,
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
                snapshot_download(
                    repo_id=mmproj_repo,
                    allow_patterns=[mmproj_file_name],
                    local_dir=mm_dir,
                )
                cand = os.path.join(mm_dir, mmproj_file_name)
                if os.path.isfile(cand):
                    mmproj_file = cand

        all_ggufs = []
        for root_d, _, fnames in os.walk(repo_model_dir):
            for fn in fnames:
                low = fn.lower()
                if not low.endswith(".gguf") or "mmproj" in low or "lora" in low:
                    continue
                all_ggufs.append(os.path.join(root_d, fn))
        all_ggufs.sort()
        q_low = quant.lower()
        q_matched = [p for p in all_ggufs if q_low in p.lower()] if q_low else all_ggufs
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

        def _build_llama_cmd(use_mtp: bool):
            c = [
                f"{server_dir}/llama-server",
                "-m", model_file,
                "--alias", model_alias,
                "--load-mode", "mmap",
                "--fit", "off",
            ]
            if (not help_text) or ("--lazy-mode" in help_text):
                c.extend(["--lazy-mode", "on"])
            if is_qwen4:
                c.extend(["-ot", "per_layer_token_embd=CPU"])
            c.extend([
                "-ngl", "99",
                "-c", str(ctx_size),
                "-np", "1",
                "-b", "2048",
                "-ub", "1024",
                "-ctk", kv_cache_type,
                "-ctv", kv_cache_type,
                "-fa", "on",
            ])
            if sampling_profile == "coding":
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
            if cache_ram_mb > 0 and ((not help_text) or ("--cache-ram" in help_text)):
                c.extend(["--cache-ram", str(cache_ram_mb)])
            if (not help_text) or ("--checkpoint-min-step" in help_text):
                c.extend(["--checkpoint-min-step", "4096"])
            if (not help_text) or ("--swa-full" in help_text):
                c.append("--swa-full")
            if use_mtp and is_qwen4 and mtp_draft_max > 0 and ((not help_text) or ("--spec-type" in help_text)):
                c.extend(["--spec-type", "draft-mtp", "--spec-draft-n-max", str(mtp_draft_max)])
            c.extend([
                "--jinja",
                "--host", "127.0.0.1",
                "--port", str(port),
            ])
            if enable_vision and mmproj_file and os.path.isfile(mmproj_file):
                c.extend(["--mmproj", mmproj_file])
            if api_key:
                c.extend(["--api-key", api_key])
            return c

        def _launch_and_wait(use_mtp: bool):
            cmd = _build_llama_cmd(use_mtp)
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
                    tail = ""
                    try:
                        with open(LLAMA_LOG, "r", encoding="utf-8", errors="replace") as lf:
                            tail = lf.read()[-1400:]
                    except Exception:
                        pass
                    return None, proc.returncode, tail
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/health")
                    if api_key:
                        req.add_header("Authorization", f"Bearer {api_key}")
                    with urllib.request.urlopen(req, timeout=2) as resp:
                        if resp.status == 200 and json.loads(resp.read().decode()).get("status") == "ok":
                            return proc, 0, ""
                except Exception:
                    pass
                if sec % 10 == 0:
                    mtp_tag = f"MTP n={mtp_draft_max}" if use_mtp else "标准解码"
                    write_status(
                        "loading_model",
                        f"正在加载权重至显存与 mmap（{mtp_tag} · KV={kv_cache_type} · 已等待 {sec}s）...",
                        llama_pid=proc.pid,
                        mtp_enabled=use_mtp,
                    )
                time.sleep(1)
            return None, -1, "等待 llama-server /health 超时（240s）"

        want_mtp = bool(is_qwen4 and mtp_draft_max > 0)
        mtp_enabled = want_mtp
        mtp_fallback_warn = ""
        llama_proc, exit_code, err_tail = _launch_and_wait(want_mtp)
        if llama_proc is None and want_mtp:
            low_err = (err_tail or "").lower()
            if any(k in low_err for k in ("mtp", "spec-type", "spec_type", "draft", "speculative", "blk.40", "unknown argument")):
                mtp_fallback_warn = "当前 GGUF 未包含兼容 MTP 预测层，已自动降级为标准解码启动"
                mtp_enabled = False
                write_status("starting_server", f"{mtp_fallback_warn}...", mtp_enabled=False, mtp_fallback_warning=mtp_fallback_warn)
                subprocess.run(["pkill", "-x", "llama-server"], stderr=subprocess.DEVNULL)
                time.sleep(1)
                llama_proc, exit_code, err_tail = _launch_and_wait(False)

        if llama_proc is None:
            raise RuntimeError(f"llama-server 启动失败 (code={exit_code}): {err_tail}")

        write_status("warming_up", "模型已载入，正在执行 1-token 内存热身（大幅加速首次对话）...", llama_pid=llama_proc.pid)
        try:
            warm_body = json.dumps({
                "model": model_alias,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
                "temperature": 0.0,
                "stream": False,
            }).encode("utf-8")
            warm_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=warm_body,
                method="POST",
            )
            warm_req.add_header("Content-Type", "application/json")
            if api_key:
                warm_req.add_header("Authorization", f"Bearer {api_key}")
            with urllib.request.urlopen(warm_req, timeout=240) as wresp:
                wresp.read()
        except Exception:
            pass

        tunnel_url = ""
        tunnel_pid = None
        tunnel_warn = ""
        if enable_tunnel:
            write_status("starting_tunnel", "热身完成，正在建立安全零注册 Cloudflared 流式隧道...", llama_pid=llama_proc.pid)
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
                for attempt in range(2):
                    with open(TUNNEL_LOG, "w", encoding="utf-8") as tlog_fp:
                        tproc = subprocess.Popen(
                            [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}", "--protocol", "http2", "--no-autoupdate"],
                            stdin=subprocess.DEVNULL,
                            stdout=tlog_fp,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                    tunnel_pid = tproc.pid
                    for _ in range(25):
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
                        time.sleep(1)
                    if tunnel_url:
                        break
                    try:
                        with open(TUNNEL_LOG, "r", encoding="utf-8", errors="replace") as tf:
                            lines = [ln.strip() for ln in tf.read().splitlines() if ln.strip()]
                        if lines:
                            tunnel_warn = lines[-1][:300]
                    except Exception:
                        pass
                    if tproc.poll() is None:
                        tproc.terminate()
                    if attempt == 0:
                        time.sleep(2)
            except Exception as cf_exc:
                tunnel_warn = str(cf_exc)

        transport = "tunnel" if tunnel_url else "kernel_relay"
        if tunnel_url:
            suffix = f"（隧道通道: {tunnel_url}）"
        elif "429" in tunnel_warn:
            suffix = "（Cloudflare 429 限流，已自动使用内核中继模式）"
        else:
            suffix = "（内核中继模式）"
        write_status(
            "ready",
            f"Qwen4-35B-A3B 推理服务已就绪{suffix}",
            llama_pid=llama_proc.pid,
            tunnel_pid=tunnel_pid,
            tunnel_url=tunnel_url,
            transport=transport,
            tunnel_warning=tunnel_warn,
            mtp_enabled=mtp_enabled,
            mtp_fallback_warning=mtp_fallback_warn,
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

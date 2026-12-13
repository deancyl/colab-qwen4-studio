"""One-click deterministic micro-benchmark runner and atomic history store for Colab Qwen4 Studio."""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from .storage_utils import atomic_write_json, safe_read_json
except (ImportError, ValueError):
    from core.storage_utils import atomic_write_json, safe_read_json  # type: ignore

BENCHMARK_FILENAME = "benchmarks.json"
MAX_BENCHMARK_RECORDS = 20
_BENCH_LOCK = threading.Lock()

# Deterministic ~450+ token shared system prefix so --cache-reuse 256 can be empirically measured on Probe 3.
_SHARED_CODING_SYSTEM = (
    "You are a concise, deterministic systems software engineer benchmarking local LLM inference performance. "
    "Follow these strict engineering rules for all responses:\n"
    "1. Prefer standard library Python 3.12+ with full type annotations and clean docstrings.\n"
    "2. Ensure all data structures maintain O(1) amortized lookup and eviction where applicable.\n"
    "3. Keep explanations brief and direct; prioritize clean, syntactically valid, self-contained code blocks.\n"
    "4. Avoid external third-party dependencies, network calls, or placeholder ellipses.\n"
    "5. Explicitly handle edge cases including zero capacity, duplicate keys, missing entries, and invalid inputs.\n"
    "6. Preserve deterministic ordering in all outputs so latency and speculative decoding acceptance rates can be "
    "compared consistently across quantization tiers (UD-IQ2_XXS, UD-IQ3_XXS, UD-Q4_K_XL), KV cache precisions "
    "(q4_0, q8_0, f16), MTP draft step counts (n_max=2 vs 3), and dynamic MoE expert cache budgets (--moe-cache-mib).\n"
    "7. When writing test cases, use Python unittest.TestCase with explicit assertions covering normal operations, "
    "eviction order, update-in-place semantics, and boundary conditions.\n"
    "8. Keep variable names clear and idiomatic (cache, capacity, head, tail, node, key, value, result).\n"
    "9. Format output cleanly in Markdown without filler greetings or repetitive disclaimers.\n"
    "10. Ensure every function terminates cleanly and leaves no mutable default arguments or unclosed handles.\n"
)


def _run_single_probe(
    upstream: Any,
    messages: List[Dict[str, Any]],
    *,
    max_tokens: int,
    label: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    first_tok_t: Optional[float] = None
    out_chars = 0
    usage: Dict[str, Any] = {}
    timings: Dict[str, Any] = {}

    payload: Dict[str, Any] = {
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": 0.0,
        "top_p": 1.0,
        "stream_options": {"include_usage": True},
    }

    for chunk in upstream.stream_chat_completion(payload):
        if not isinstance(chunk, dict):
            continue
        if isinstance(chunk.get("usage"), dict) and chunk["usage"]:
            usage = chunk["usage"]
        if isinstance(chunk.get("timings"), dict) and chunk["timings"]:
            timings = chunk["timings"]
        choices = chunk.get("choices") or []
        if choices and isinstance(choices[0], dict):
            delta = choices[0].get("delta")
            if isinstance(delta, dict):
                piece = str(delta.get("content") or "") + str(delta.get("reasoning_content") or "")
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    out_chars += len(piece)

    t_end = time.perf_counter()
    wall_total_ms = round(max(0.1, (t_end - t0) * 1000.0), 1)
    wall_ttft_ms = round(max(0.1, ((first_tok_t if first_tok_t is not None else t_end) - t0) * 1000.0), 1)

    if timings and (timings.get("predicted_per_second") is not None or timings.get("predicted_n") is not None):
        source = "llama_timings"
        prompt_n = int(timings.get("prompt_n") or usage.get("prompt_tokens") or 0)
        prompt_ms = float(timings.get("prompt_ms") or 0.0)
        raw_p_tps = timings.get("prompt_per_second")
        prompt_tps = round(
            float(raw_p_tps) if raw_p_tps is not None else (prompt_n / (prompt_ms / 1000.0) if prompt_ms > 0 else 0.0),
            2,
        )
        predicted_n = int(timings.get("predicted_n") or usage.get("completion_tokens") or 0)
        predicted_ms = float(timings.get("predicted_ms") or 0.0)
        raw_d_tps = timings.get("predicted_per_second")
        decode_tps = round(
            float(raw_d_tps) if raw_d_tps is not None else (predicted_n / (predicted_ms / 1000.0) if predicted_ms > 0 else 0.0),
            2,
        )
        cache_n = int(timings.get("cache_n") or 0)
        draft_n = int(timings.get("draft_n") or 0)
        draft_n_accepted = int(timings.get("draft_n_accepted") or 0)
        ttft_ms = round(prompt_ms if (wall_ttft_ms <= 0.1 and prompt_ms > 0) else wall_ttft_ms, 1)
    else:
        source = "wall_estimate"
        prompt_n = int(usage.get("prompt_tokens") or 0)
        predicted_n = int(usage.get("completion_tokens") or max(1, out_chars // 3))
        if first_tok_t is not None and t_end > first_tok_t:
            decode_sec = max(0.001, t_end - first_tok_t)
            prompt_sec = max(0.001, first_tok_t - t0)
        else:
            decode_sec = max(0.001, t_end - t0)
            prompt_sec = decode_sec
        decode_tps = round(predicted_n / decode_sec, 2)
        prompt_tps = round(prompt_n / prompt_sec, 2) if prompt_n > 0 else 0.0
        prompt_ms = round(prompt_sec * 1000.0, 1)
        predicted_ms = round(decode_sec * 1000.0, 1)
        cache_n = 0
        draft_n = 0
        draft_n_accepted = 0
        ttft_ms = wall_ttft_ms

    return {
        "label": label,
        "source": source,
        "ttft_ms": ttft_ms,
        "wall_total_ms": wall_total_ms,
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 1),
        "prompt_tps": prompt_tps,
        "predicted_n": predicted_n,
        "predicted_ms": round(predicted_ms, 1),
        "decode_tps": decode_tps,
        "cache_n": cache_n,
        "draft_n": draft_n,
        "draft_n_accepted": draft_n_accepted,
    }


def load_benchmark_history(data_dir: Path) -> List[Dict[str, Any]]:
    raw = safe_read_json(Path(data_dir) / BENCHMARK_FILENAME)
    if isinstance(raw, dict) and isinstance(raw.get("records"), list):
        return [item for item in raw["records"] if isinstance(item, dict)]
    return []


def save_benchmark_record(data_dir: Path, record: Dict[str, Any]) -> List[Dict[str, Any]]:
    with _BENCH_LOCK:
        history = load_benchmark_history(data_dir)
        updated = ([record] + history)[:MAX_BENCHMARK_RECORDS]
        atomic_write_json(Path(data_dir) / BENCHMARK_FILENAME, {"version": 1, "records": updated})
        return updated


def clear_benchmark_history(data_dir: Path) -> None:
    with _BENCH_LOCK:
        atomic_write_json(Path(data_dir) / BENCHMARK_FILENAME, {"version": 1, "records": []})


def run_runtime_benchmark(
    *,
    upstream: Any,
    runtime_mgr: Any,
    data_dir: Path,
) -> Dict[str, Any]:
    """Execute a 3-probe micro-benchmark (short chat + coding + prefix cache reuse) and persist results."""
    status = runtime_mgr.get_public_status()
    if not status.get("ready"):
        raise RuntimeError("当前推理服务尚未就绪，请先在「算力与部署」页启动 Colab 运行时或连接外部端点。")

    started_at = time.time()
    chat_probe = _run_single_probe(
        upstream,
        [
            {"role": "system", "content": "请用简洁中文分条回答，不要寒暄。"},
            {"role": "user", "content": "用 4 点说明 KV-cache 量化与 MTP 投机解码在有限显存 GPU 上如何协同提速。"},
        ],
        max_tokens=128,
        label="short_chat",
    )
    code_probe = _run_single_probe(
        upstream,
        [
            {"role": "system", "content": _SHARED_CODING_SYSTEM},
            {"role": "user", "content": "Implement a thread-safe O(1) LRUCache[K, V] class in Python using OrderedDict with get, put, and stats."},
        ],
        max_tokens=160,
        label="code_gen",
    )
    cache_probe = _run_single_probe(
        upstream,
        [
            {"role": "system", "content": _SHARED_CODING_SYSTEM},
            {"role": "user", "content": "Write 3 concise unittest assertions verifying eviction order and update-in-place for LRUCache."},
        ],
        max_tokens=96,
        label="prefix_cache",
    )

    probes = (chat_probe, code_probe, cache_probe)
    source = "llama_timings" if any(p["source"] == "llama_timings" for p in probes) else "wall_estimate"
    total_draft = sum(int(p.get("draft_n") or 0) for p in probes)
    total_accepted = sum(int(p.get("draft_n_accepted") or 0) for p in probes)
    mtp_acceptance_pct: Optional[float] = (
        round((total_accepted / total_draft) * 100.0, 1) if total_draft > 0 else None
    )

    post_status = runtime_mgr.get_public_status()
    snapshot = {
        "mode": str(post_status.get("mode") or ""),
        "transport": str(post_status.get("transport") or ""),
        "gpu_name": str(post_status.get("gpu_name") or post_status.get("gpu") or ""),
        "model": str(post_status.get("model") or ""),
        "quant": str(post_status.get("quant") or ""),
        "ctx_size": int(post_status.get("ctx_size") or 0),
        "engine": str(post_status.get("engine") or "llama.cpp"),
        "strata_build": str(post_status.get("strata_build") or ""),
        "strata_drafting": str(post_status.get("strata_drafting") or ""),
        "llama_tag": str(post_status.get("llama_tag") or ""),
        "kv_cache_type": str(post_status.get("kv_cache_type") or ""),
        "sampling_profile": str(post_status.get("sampling_profile") or ""),
        "enable_vision": bool(post_status.get("enable_vision", False)),
        "mtp_enabled": bool(post_status.get("mtp_enabled", False)),
        "spec_type": str(post_status.get("spec_type") or ""),
        "mtp_mode": str(post_status.get("mtp_mode") or ""),
        "mtp_draft_max": int(post_status.get("mtp_draft_max") or 0),
        "mtp_model_file": str(post_status.get("mtp_model_file") or ""),
        "moe_cache_enabled": bool(post_status.get("moe_cache_enabled", False)),
        "moe_cache_mib": int(post_status.get("moe_cache_mib") or 0),
        "cache_reuse_active": int(post_status.get("cache_reuse_active") or 0),
        "n_parallel": int(post_status.get("n_parallel") or 1),
        "vram_used_mb": int(post_status.get("vram_used_mb") or 0),
        "vram_total_mb": int(post_status.get("vram_total_mb") or 0),
        "ram_used_gb": float(post_status.get("ram_used_gb") or 0.0),
        "ram_total_gb": float(post_status.get("ram_total_gb") or 0.0),
    }

    record: Dict[str, Any] = {
        "id": f"bench-{uuid.uuid4().hex[:10]}",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_sec": round(max(0.01, time.time() - started_at), 2),
        "snapshot": snapshot,
        "summary": {
            "source": source,
            "ttft_ms": chat_probe["ttft_ms"],
            "cache_ttft_ms": cache_probe["ttft_ms"],
            "prefill_tps": round(max(chat_probe["prompt_tps"], code_probe["prompt_tps"]), 2),
            "decode_tps": chat_probe["decode_tps"],
            "code_decode_tps": code_probe["decode_tps"],
            "mtp_acceptance_pct": mtp_acceptance_pct,
            "draft_n": total_draft,
            "draft_n_accepted": total_accepted,
            "cache_reuse_hit": int(cache_probe.get("cache_n") or 0),
        },
        "probes": {
            "chat": chat_probe,
            "code": code_probe,
            "cache": cache_probe,
        },
    }
    history = save_benchmark_record(data_dir, record)
    return {"ok": True, "record": record, "records": history}

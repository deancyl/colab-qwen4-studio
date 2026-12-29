"""Model catalog & HuggingFace GGUF repository inspector for Colab Qwen4 Studio.

Supports:
- Curated presets (Official Qwen4-35B-A3B, OpenUncensored GGUF builds, etc.)
- Arbitrary HuggingFace repo IDs or full URLs (e.g. https://huggingface.co/owner/repo)
- All 3 GGUF repo layouts: subdirectory quants (Unsloth), flat split shards (AtomicChat/Heretic), single GGUF files
- Automatic GGUF community repo suggestions when user pastes a Safetensors base repo
- Automatic fallback mmproj-F16.gguf reuse for Qwen4-35B-A3B-Uncensored repos that omit mmproj
"""

from __future__ import annotations

import re
import time
import urllib.parse
from typing import Any, Dict, List, Optional

try:
    from .storage_utils import create_safe_httpx_client
except (ImportError, ValueError):
    from core.storage_utils import create_safe_httpx_client  # type: ignore

DEFAULT_MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_LLAMA_TAG = "b13721"
DEFAULT_MMPROJ_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"
DEFAULT_MTP_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_LORA_REPO = "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF"
DEFAULT_SC117_REPO = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"
DEFAULT_OPENUNCENSORED_GGUF_REPO = "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF"
DEFAULT_UNBOUND_GGUF_REPO = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"
DEFAULT_UNBOUND_STRATA_REPO = "nokeepai/Qwen4-35B-A3B-Unbound-Strata"
DEFAULT_ISTA_GGUF_REPO = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
DEFAULT_QWEN4_VARIANT = "sc117"
DEFAULT_QWEN35_MTP_REPO = "unsloth/Qwen3.5-35B-A3B-MTP-GGUF"
DEFAULT_QWEN35_HERETIC_I1_REPO = "mradermacher/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-i1-GGUF"
DEFAULT_QWEN35_HERETIC_STATIC_REPO = "mradermacher/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GGUF"
DEFAULT_QWEN35_HERETIC_PRO_REPO = "llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GGUF"
DEFAULT_QWEN35_HAUHAUCS_REPO = "HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive"
DEFAULT_QWEN35_EXTERNAL_MTP_REPO = "a4lg/Qwen3.5-35B-A3B-MTP-ONLY-GGUF"
DEFAULT_QWEN35_EXTERNAL_MTP_FILE = "Qwen3.5-35B-A3B-MTP-ONLY-Q4_K_M.gguf"
DEFAULT_QWEN35_VARIANT = "official"
DEFAULT_QWEN36_MTP_REPO = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF"
DEFAULT_QWEN36_ABLITERATED_REPO = "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF"
DEFAULT_GPT_OSS_20B_REPO = "ggml-org/gpt-oss-20b-GGUF"
DEFAULT_GPT_OSS_20B_EAGLE3_FILE = "eagle3-gpt-oss-20b-Q8_0.gguf"
DEFAULT_INKLING2_MINI_REPO = "unsloth/Inkling-2-Mini-GGUF"
DEFAULT_INKLING2_MINI_DSPARK_FILE = "dspark-Inkling-2-Mini-Q8_0.gguf"
DEFAULT_LFM25_24B_REPO = "unsloth/LFM2.5-24B-A2B-GGUF"
DEFAULT_ERNIE45_21B_REPO = "unsloth/ERNIE-4.5-21B-A3B-PT-GGUF"
DEFAULT_LING_MINI_20_REPO = "inclusionAI/Ling-mini-2.0-GGUF"
DEFAULT_GEMMA4_E4B_QAT_REPO = "unsloth/gemma-4-E4B-it-qat-GGUF"
DEFAULT_QWEN35_9B_REPO = "unsloth/Qwen3.5-9B-GGUF"
DEFAULT_MINICPM5_15B_REPO = "openbmb/MiniCPM5-15B-A2.5B-GGUF"
DEFAULT_MINICPM5_15B_DSPARK_REPO = "openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF"
DEFAULT_MINICPM5_15B_DSPARK_FILE = "MiniCPM5-15B-A2.5B-DSpark.gguf"
MUSE_GLIMMER_LLAMA_TAG = "b13721"
DEFAULT_MUSE_GLIMMER_PRO_REPO = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
DEFAULT_MUSE_GLIMMER_FREE_REPO = "bartowski/Muse-Glimmer-1.5-30B-GGUF"
DEFAULT_MUSE_GLIMMER_ATOMIC_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-GGUF"
DEFAULT_MUSE_GLIMMER_UNCENSORED_REPO = "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO = "ggml-org/Muse-Glimmer-1.5-30B-GGUF"
DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE = "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf"
DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE = "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE = "mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
DEFAULT_DFLASH_GEMMA4_12B_REPO = "williamliao/gemma-4-12B-it-DFlash-GGUF"
DEFAULT_DFLASH_GEMMA4_12B_FILE = "gemma-4-12B-it-DFlash-Q8_0.gguf"
DEFAULT_DFLASH_GEMMA4_26B_REPO = "Alittlehammmer/gemma-4-26B-A4B-it-DFlash-GGUF-llama.cpp"
DEFAULT_DFLASH_GEMMA4_26B_FILE = "gemma-4-26B-A4B-it-DFlash-Q8_0.gguf"
DEFAULT_DFLASH_QWEN4_FILE = "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
DEFAULT_LONG_DOC_VARIANT = "gemma4_12b"
DEFAULT_SCENARIO_ID = "code_vision_pro"

QWEN4_ENGRAM_PRECISIONS = ("default", "q8_0", "bf16")
QWEN4_SHARED_ENGRAM_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_ENGRAM_SKIP_SHARD2_REPOS = frozenset({
    "unsloth/qwen4-35b-a3b-gguf",
    "sc117/qwen4-35b-a3b-abliterated-ud-gguf",
    "nokeepai/qwen4-35b-a3b-unbound-gguf",
    "atomicchat/qwen4-35b-a3b-uncensored-gguf",
    "os-software/qwen4-35b-a3b-uncensored-heretic-v2-gguf",
    "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf",
})


def repo_has_builtin_mtp(repo_id: str) -> bool:
    """Detect whether a HuggingFace GGUF repo embeds native MTP draft tensors inside the main model."""
    low = (repo_id or "").strip().lower()
    if not low or "mtp-only" in low:
        return False
    fam = detect_model_family(low)
    if fam == "qwen4":
        return True
    if fam in {"qwen3.5", "qwen3.6"}:
        return ("native-mtp" in low) or ("mtp-gguf" in low) or ("-mtp-" in low)
    return False


def detect_model_family(repo_id: str) -> str:
    """Detect model architecture family from HuggingFace repo ID for optimal MTP & sampling rules."""
    low = (repo_id or "").strip().lower()
    if "qwen4" in low or "qwen-4" in low:
        return "qwen4"
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    if "qwen3.6" in low or "qwen-3.6" in low or "qwen3_6" in low:
        return "qwen3.6"
    if "qwen3.5" in low or "qwen-3.5" in low or "qwen3_5" in low:
        return "qwen3.5"
    if "gpt-oss" in low or "gpt_oss" in low:
        return "gpt_oss"
    if "inkling-2" in low or "inkling2" in low or "inkling_2" in low:
        return "inkling2"
    if "lfm2" in low or "lfm-2" in low or "lfm_2" in low:
        return "lfm2"
    if "ernie-4.5" in low or "ernie4.5" in low or "ernie_4.5" in low:
        return "ernie45"
    if "ling-mini" in low or "ling_mini" in low:
        return "ling_mini"
    if "muse-glimmer" in low or "muse_glimmer" in low:
        return "muse_glimmer"
    if "minicpm5" in low or "minicpm-5" in low or "minicpm_5" in low:
        return "minicpm5"
    return "generic"


def is_compatible_external_mtp(model_repo: str, model_family: str, mtp_file: str) -> bool:
    """Guard against mounting a cross-family or cross-size external MTP drafter onto a different base model."""
    mf = (mtp_file or "").strip().lower()
    if not mf:
        return True
    fam = (model_family or detect_model_family(model_repo)).strip().lower()
    repo_low = (model_repo or "").strip().lower()

    if "gemma-4" in mf or "gemma4" in mf:
        if fam != "gemma4":
            return False
        if "26b" in mf and ("12b" in repo_low or "e4b" in repo_low):
            return False
        if "12b" in mf and ("26b" in repo_low or "e4b" in repo_low):
            return False
        if "e4b" in mf and ("26b" in repo_low or "12b" in repo_low):
            return False
        return True
    if "qwen4" in mf or "qwen-4" in mf:
        return fam == "qwen4"
    if "qwen3.5" in mf or "qwen-3.5" in mf:
        return fam == "qwen3.5"
    if "minicpm5" in mf or "minicpm-5" in mf:
        return fam == "minicpm5"
    if "inkling" in mf:
        return fam == "inkling2"
    if "dspark" in mf:
        return fam in {"inkling2", "minicpm5"}
    if "muse-glimmer" in mf or "muse_glimmer" in mf:
        return fam == "muse_glimmer"
    if "eagle3" in mf or "gpt-oss" in mf or "gpt_oss" in mf:
        return fam == "gpt_oss"
    return True


EXTERNAL_MTP_PRESETS: List[Dict[str, str]] = [
    {
        "id": "",
        "repo": "",
        "file": "",
        "label": "自动匹配 / 模型内置 MTP 层（默认）",
    },
    {
        "id": "gemma4-26b-mtp-q4",
        "repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "file": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
        "label": "Gemma 4 26B-A4B QAT 官方 MTP Q4_0（240 MiB · QAT 版 Free T4 推荐 · 0.73 接受率）",
    },
    {
        "id": "gemma4-26b-mtp-q8",
        "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "file": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "label": "Gemma 4 26B-A4B 官方 MTP Q8_0（440 MiB · 非 QAT 开看图 / Pro 推荐 · 0.72 接受率）",
    },
    {
        "id": "gemma4-12b-mtp-q8",
        "repo": "unsloth/gemma-4-12B-it-qat-GGUF",
        "file": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
        "label": "Gemma 4 12B 官方 MTP Q8_0（433 MiB · 实测 3.1x 提速）",
    },
    {
        "id": "gemma4-e4b-mtp-q8",
        "repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
        "file": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
        "label": "Gemma 4 E4B 官方 MTP Q8_0（90 MiB · E4B 原生投机加速）",
    },
    {
        "id": "gemma4-12b-dflash-q8",
        "repo": DEFAULT_DFLASH_GEMMA4_12B_REPO,
        "file": DEFAULT_DFLASH_GEMMA4_12B_FILE,
        "label": "Gemma 4 12B DFlash 块扩散草稿 Q8_0（0.73 GiB · 并行块投机实验）",
    },
    {
        "id": "gemma4-26b-dflash-q8",
        "repo": DEFAULT_DFLASH_GEMMA4_26B_REPO,
        "file": DEFAULT_DFLASH_GEMMA4_26B_FILE,
        "label": "Gemma 4 26B-A4B DFlash 块扩散草稿 Q8_0（0.44 GiB · 并行块投机实验）",
    },
    {
        "id": "qwen4-dflash-q8",
        "repo": DEFAULT_MTP_REPO,
        "file": DEFAULT_DFLASH_QWEN4_FILE,
        "label": "Qwen4 官方 DFlash 块扩散草稿 Q8_0（0.40 GiB · 并行块投机实验）",
    },
    {
        "id": "unsloth-mtp-q4k",
        "repo": DEFAULT_MTP_REPO,
        "file": "MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf",
        "label": "Qwen4 外挂官方 MTP Q4_K（1.47 GiB · 补齐第三方无 MTP 仓）",
    },
    {
        "id": "unsloth-mtp-q8",
        "repo": DEFAULT_MTP_REPO,
        "file": "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        "label": "Qwen4 外挂官方 MTP Q8_0（1.87 GiB · 最高接受率 1.63x · Pro 推荐）",
    },
    {
        "id": "qwen35-mtp-only-q4km",
        "repo": DEFAULT_QWEN35_EXTERNAL_MTP_REPO,
        "file": DEFAULT_QWEN35_EXTERNAL_MTP_FILE,
        "label": "Qwen3.5 外挂 MTP-ONLY Q4_K_M（1.51 GiB · 补齐 HauhauCS 等无内置 MTP 仓 · 实验版）",
    },
    {
        "id": "inkling2-mini-dspark-q8",
        "repo": DEFAULT_INKLING2_MINI_REPO,
        "file": DEFAULT_INKLING2_MINI_DSPARK_FILE,
        "label": "Inkling-2-Mini 官方 DSpark Q8_0（470 MiB · 3 层投机草稿 · draft-dspark）",
    },
    {
        "id": "muse-glimmer-15-dflash-q4_0",
        "repo": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
        "file": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
        "label": "Muse Glimmer 1.5 官方 DFlash-2 Q4_0（1.466 GiB · Free T4 首选 · 省 296 MiB）",
    },
    {
        "id": "muse-glimmer-15-dflash-q4km",
        "repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "file": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE,
        "label": "Muse Glimmer 1.5 官方 DFlash-2 Q4_K_M（1.755 GiB · Pro L4 推荐）",
    },
    {
        "id": "minicpm5-15b-dspark",
        "repo": DEFAULT_MINICPM5_15B_DSPARK_REPO,
        "file": DEFAULT_MINICPM5_15B_DSPARK_FILE,
        "label": "MiniCPM5-15B-A2.5B 官方 DSpark（0.803 GiB · draft-dspark 投机草稿）",
    },
]

LORA_PRESETS: List[Dict[str, str]] = [
    {
        "id": "",
        "repo": "",
        "file": "",
        "label": "不加载 LoRA 补丁（推荐 · 零 MoE 掉速）",
    },
    {
        "id": "sc117-p3-lora",
        "repo": DEFAULT_SC117_REPO,
        "file": "Qwen4-35B-A3B-abliterated-P3-LoRA-r2-F16.gguf",
        "label": "SC117 P3 Rank-2 LoRA（65.9 MiB · ⚠️ 动态 MoE LoRA 降速 ~80%，日常全速请直选 SC117 融合仓）",
    },
    {
        "id": "heretic-v2-lora",
        "repo": DEFAULT_LORA_REPO,
        "file": "v2/lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf",
        "label": "Heretic-v2 无审查 LoRA（199 MiB · ⚠️ 动态 MoE LoRA 降速 ~80%，仅作兼容保留）",
    },
]

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9])((?:(?:GSQ-)?RCO-(?:\d+M-)?|UD-|AD-)?(?:IQ|Q)[-_]?[A-Za-z0-9_]+(?:-(?:Paired|RL|S|RCO))?)$",
    re.IGNORECASE,
)
_QUANT_DIR_RE = re.compile(
    r"^(?:(?:(?:GSQ-)?RCO-)?(?:UD-|AD-)?(?:IQ|Q)[-_]?[A-Za-z0-9_-]+|BF16|F16|F32|FP16|FP8|MXFP4|NVFP4)$",
    re.IGNORECASE,
)

MODEL_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "unsloth-qwen4-35b-a3b",
        "label": "Qwen4-35B-A3B 官方原版 (Unsloth Dynamic v3.5 GGUF)",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "model_alias": "qwen4-35b-a3b",
        "default_quant_free": "UD-IQ2_XS",
        "default_quant_pro": "UD-IQ3_S",
        "quants": [
            {"id": "UD-IQ2_XS", "label": "UD-IQ2_XS (12.11 GiB · UD3.5 · Free T4 纯文本首选 · 93.35% 恢复)", "patterns": ["UD-IQ2_XS/*"]},
            {"id": "UD-IQ2_XXS", "label": "UD-IQ2_XXS (11.55 GiB · UD3.5 · Free T4 看图/省显存档)", "patterns": ["UD-IQ2_XXS/*"]},
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL (15.05 GiB · UD3.5 · 95.06% 恢复)", "patterns": ["UD-Q2_K_XL/*"]},
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (16.11 GiB · UD3.5 · Pro L4 轻量 · 95.31% 恢复)", "patterns": ["UD-IQ3_XXS/*"]},
            {"id": "UD-IQ3_S", "label": "UD-IQ3_S (17.10 GiB · UD3.5 · Pro L4 推荐 · 96.08% 恢复 · 1.00x 思考)", "patterns": ["UD-IQ3_S/*"]},
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL (18.03 GiB · UD3.5 · Pro L4 高精 · 96.15% 恢复)", "patterns": ["UD-Q3_K_XL/*"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (23.37 GiB · UD3.5 · Pro L4 动态 MoE 缓存 / A100 推荐 · 97.08% 恢复)", "patterns": ["UD-Q4_K_XL/*"]},
            {"id": "Q4_K_M", "label": "UD-Q4_K_M (22.04 GiB · 暂未升 UD3.5，4-bit 建议优先选 UD-Q4_K_XL)", "patterns": ["UD-Q4_K_M/*"]},
        ],
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "is_qwen4": True,
        "notes": "官方原版 Qwen4-35B-A3B，自带多模态 mmproj-F16.gguf。2026-12-28 升级 Unsloth Dynamic v3.5（仅换 00001-of-00002；官方基准均外挂 BF16 Engram 测得）。Free T4（llama.cpp b13721, 16K k8v4, MTP n=3）实测 UD-IQ2_XS：纯文本峰值 12.64 GiB（余量 1.61 GiB）、对话 27.15 / 代码 32.92 tok/s、tool_calls PASS；开看图峰值 13.57 GiB（余量偏紧，默认自动回落 UD-IQ2_XXS）；外挂 Q8_0 Engram (20.27 GiB) 0 OOM、显存不变 12.64 GiB、RAM 仅 2.66 GiB。",
    },
    {
        "id": "sc117-qwen4-abliterated",
        "label": "Qwen4-35B-A3B 无审查 · SC117 综合推荐 (原位融合 UD-GGUF · 9.7% 最低拒答)",
        "repo_id": DEFAULT_SC117_REPO,
        "source_base_repo": "Qwen/Qwen4-35B-A3B",
        "model_alias": "qwen4-35b-a3b-sc117",
        "family": "qwen4",
        "default_quant_free": "UD-IQ2_XS",
        "default_quant_pro": "UD-Q3_K_XL",
        "quants": [
            {"id": "UD-IQ2_XS", "label": "UD-IQ2_XS (12.06G+10.73G 小表 · Free T4 首选 · 内置 MTP)", "patterns": ["UD-IQ2_XS/*"]},
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL (15.05G+10.73G · T4/L4)", "patterns": ["UD-Q2_K_XL/*"]},
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL (18.03G+10.73G · Pro L4 24GB 推荐)", "patterns": ["UD-Q3_K_XL/*"]},
            {"id": "UD-IQ4_XS", "label": "UD-IQ4_XS (19.11G+10.73G · Pro L4 高精度)", "patterns": ["UD-IQ4_XS/*"]},
            {"id": "UD-Q4_K_M", "label": "UD-Q4_K_M (22.04G+10.73G · Pro/A100)", "patterns": ["UD-Q4_K_M/*"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (23.02G+10.73G · A100/H100 满血)", "patterns": ["UD-Q4_K_XL/*"]},
        ],
        "mmproj_repo": DEFAULT_SC117_REPO,
        "mmproj_file": "mmproj-BF16.gguf",
        "is_qwen4": True,
        "notes": "7,566 次横评综合第一：MMLU 74.7% / HumanEval 93.3% 零降智，总拒答率 9.7% 全场最低；原位静态融合无 LoRA 掉速，10.73G 小表不爆 Free 内存，Shard 1 内置最新官方 MTP。",
    },
    {
        "id": "openuncensored-qwen4-bartowski",
        "label": "Qwen4-35B-A3B 无审查 · OpenUncensored 短剧推荐 (bartowski GGUF · 中文关思考 12%)",
        "repo_id": DEFAULT_OPENUNCENSORED_GGUF_REPO,
        "source_base_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored",
        "model_alias": "qwen4-35b-a3b-openuncensored",
        "family": "qwen4",
        "default_quant_free": "IQ2_XS",
        "default_quant_pro": "IQ3_XXS",
        "quants": [
            {"id": "IQ2_XS", "label": "IQ2_XS (21.97G 单文件 · Free T4 首选 · 内置 Q4_0 MTP)", "patterns": ["OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ2_XS.gguf"]},
            {"id": "IQ2_S", "label": "IQ2_S (22.86G 单文件 · T4 均衡)", "patterns": ["OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ2_S.gguf"]},
            {"id": "IQ3_XXS", "label": "IQ3_XXS (26.00G · Pro L4 推荐)", "patterns": ["OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ3_XXS.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (30.01G · Pro L4/A100)", "patterns": ["OpenUncensored_Qwen4-35B-A3B-Uncensored-IQ4_XS.gguf"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (34.75G · A100/H100 推荐)", "patterns": ["OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"]},
        ],
        "mmproj_repo": DEFAULT_OPENUNCENSORED_GGUF_REPO,
        "mmproj_file": "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf",
        "is_qwen4": True,
        "notes": "基于官方 OpenUncensored/Qwen4-35B-A3B-Uncensored 的全档位 imatrix 量化：中文关闭思考拒答仅 12%（关键词 1.3%）全场最放得开，内置 Q4_0 MTP 且无 LoRA 掉速，短剧批量写作首选。",
    },
    {
        "id": "nokeepai-qwen4-unbound-v12",
        "label": "Qwen4-35B-A3B Unbound v2.0 无审查 (nokeepai · 拒答 0.5% · 原生 Strata + GGUF)",
        "repo_id": DEFAULT_UNBOUND_GGUF_REPO,
        "source_base_repo": "nokeepai/Qwen4-35B-A3B-Unbound",
        "model_alias": "qwen4-35b-a3b-unbound",
        "family": "qwen4",
        "default_quant_free": "IQ2_M",
        "default_quant_pro": "IQ4_XS",
        "quants": [
            {"id": "IQ2_M", "label": "IQ2_M (13.04G+10.73G · Free T4 默认 · 实测峰值 13.27 GiB)", "patterns": ["IQ2_M/*IQ2_M*.gguf"]},
            {"id": "IQ2_M-Paired", "label": "IQ2_M-Paired (13.34G+10.73G · Free T4 可选 · 实测峰值 13.57 GiB)", "patterns": ["IQ2_M-Paired/*IQ2_M-Paired*.gguf"]},
            {"id": "RCO-IQ3_XXS", "label": "RCO-IQ3_XXS (14.47G+10.73G · Pro L4 可选)", "patterns": ["RCO-IQ3_XXS/*RCO-IQ3_XXS*.gguf"]},
            {"id": "IQ3_XXS", "label": "IQ3_XXS (15.27G+10.73G · Pro L4 轻量)", "patterns": ["IQ3_XXS/*IQ3_XXS*.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (19.28G+10.73G · Pro L4 推荐)", "patterns": ["IQ4_XS/*IQ4_XS*.gguf"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (21.63G+13.11G · Pro A100 推荐)", "patterns": ["Q4_K_M/*Q4_K_M*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_UNBOUND_GGUF_REPO,
        "mmproj_file": "mmproj-Q8_0.gguf",
        "is_qwen4": True,
        "notes": "nokeepai/Unbound v2.0（预设 id 保持 v12 兼容旧配置）：官方宣传 BFCL +7pp / 状态 +50pp / H8 2.4% vs 37.0% 均指 v2.0 BF16 vs Stock Qwen4；相对 v1.4：BFCL-100 93→95、Benign Helpful 10/24→19/24、GPQA/GSM8K/RULER 32K/State 持平、HumanEval 155→153。Free T4 实测 IQ2_M 对话 27.9–28.5 / 代码 45.0–46.8 tok/s（tool_call PASS）。支持原生 Strata 零转换直跑。",
    },
    {
        "id": "ista-qwen4-gsq-rco",
        "label": "Qwen4-35B-A3B ISTA GSQ-RCO 高精度原版 (Pro L4/A100 专享 · 100.2% 基准恢复)",
        "repo_id": DEFAULT_ISTA_GGUF_REPO,
        "source_base_repo": "Qwen/Qwen4-35B-A3B",
        "model_alias": "qwen4-35b-a3b-ista",
        "family": "qwen4",
        "default_quant_free": "GSQ-RCO-IQ2_S",
        "default_quant_pro": "GSQ-RCO-IQ3_XXS",
        "quants": [
            {
                "id": "GSQ-RCO-IQ3_XXS",
                "label": "GSQ-RCO-IQ3_XXS (13.07G GPU + 20.27G Q8 词表 · Pro L4/A100 推荐 · 100.2% 恢复)",
                "patterns": ["*GSQ-RCO-IQ3_XXS*.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
            },
            {
                "id": "GSQ-RCO-IQ3_S",
                "label": "GSQ-RCO-IQ3_S (14.07G GPU + 20.27G Q8 词表 · Pro L4/A100)",
                "patterns": ["*GSQ-RCO-IQ3_S*.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
            },
            {
                "id": "GSQ-RCO-Q2_K_XL",
                "label": "GSQ-RCO-Q2_K_XL (12.07G GPU + 20.27G Q8 词表 · 轻量)",
                "patterns": ["*GSQ-RCO-Q2_K_XL*.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
            },
            {
                "id": "GSQ-RCO-IQ2_S",
                "label": "GSQ-RCO-IQ2_S (11.06G GPU + 20.27G Q8 词表 · 极轻)",
                "patterns": ["*GSQ-RCO-IQ2_S*.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"],
            },
        ],
        "mmproj_repo": DEFAULT_ISTA_GGUF_REPO,
        "mmproj_file": "mmproj-Qwen4-35B-A3B-BF16.gguf",
        "is_qwen4": True,
        "notes": "ISTA-DASLab 非均匀混合精度量化（含 1207 新版 MTP 与 BF16 视觉）：IQ3_XXS 仅占 13.07 GiB 显存，比常规 3-bit 省 ~3 GiB 显存给长上下文，配 Pro 53GB+ 内存常驻 Q8_0 词表极速流畅。",
    },
    {
        "id": "atomicchat-qwen4-uncensored",
        "label": "Qwen4-35B-A3B-Uncensored (AtomicChat 独立消融 · 中文 C-Eval 85.3% / 数学 98%)",
        "repo_id": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "source_base_repo": "Qwen/Qwen4-35B-A3B",
        "model_alias": "qwen4-35b-a3b-atomicchat",
        "family": "qwen4",
        "default_quant_free": "AD-IQ2_XXS",
        "default_quant_pro": "AD-IQ3_S",
        "quants": [
            {
                "id": "AD-IQ2_XXS",
                "label": "AD-IQ2_XXS (10.82G+10.73G · Free T4 16GB)",
                "patterns": ["Qwen4-35B-A3B-Uncensored-AD-IQ2_XXS-*.gguf"],
            },
            {
                "id": "AD-IQ2_XS",
                "label": "AD-IQ2_XS (11.84G+10.73G · T4/L4 均衡)",
                "patterns": ["Qwen4-35B-A3B-Uncensored-AD-IQ2_XS-*.gguf"],
            },
            {
                "id": "AD-IQ3_S",
                "label": "AD-IQ3_S (18.22G+10.73G · Pro L4 24GB)",
                "patterns": ["Qwen4-35B-A3B-Uncensored-AD-IQ3_S-*.gguf"],
            },
            {
                "id": "AD-IQ4_XS",
                "label": "AD-IQ4_XS (高显存推荐)",
                "patterns": ["Qwen4-35B-A3B-Uncensored-AD-IQ4_XS-*.gguf"],
            },
            {
                "id": "AD-Q4_K_M",
                "label": "AD-Q4_K_M (A100/H100 推荐)",
                "patterns": ["Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-*.gguf"],
            },
        ],
        "mmproj_repo": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "mmproj_file": "mmproj-Qwen4-35B-A3B-F16.gguf",
        "is_qwen4": True,
        "notes": "AtomicChat 独立消融 GGUF：C-Eval 85.3%、GSM8K 98.0% 略高于原版，但总拒答率 17.7% 高于 SC117 (9.7%) 与 OpenUncensored (12%)。",
    },
    {
        "id": "heretic-qwen4-uncensored",
        "label": "Qwen4-35B-A3B-Uncensored Heretic v2 (旧版兼容 · 20.3G 大表不推荐 T4)",
        "repo_id": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
        "source_base_repo": "Qwen/Qwen4-35B-A3B",
        "model_alias": "qwen4-35b-a3b-heretic",
        "default_quant_free": "GSQ-RCO-IQ2_S",
        "default_quant_pro": "GSQ-RCO-IQ3_XXS",
        "quants": [
            {
                "id": "GSQ-RCO-IQ2_S",
                "label": "GSQ-RCO-IQ2_S (含 20.3G 大表 · T4 易换页掉速)",
                "patterns": ["*GSQ-RCO-IQ2_S*.gguf"],
            },
            {
                "id": "UD-Q2_K_XL",
                "label": "UD-Q2_K_XL (T4/L4)",
                "patterns": ["*UD-Q2_K_XL*.gguf"],
            },
            {
                "id": "GSQ-RCO-IQ3_XXS",
                "label": "GSQ-RCO-IQ3_XXS (Pro L4 推荐)",
                "patterns": ["*GSQ-RCO-IQ3_XXS*.gguf"],
            },
            {
                "id": "UD-Q3_K_XL",
                "label": "UD-Q3_K_XL (Pro L4/A100)",
                "patterns": ["*UD-Q3_K_XL*.gguf"],
            },
            {
                "id": "UD-IQ4_XS",
                "label": "UD-IQ4_XS (高显存推荐)",
                "patterns": ["*UD-IQ4_XS*.gguf"],
            },
        ],
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "is_qwen4": True,
        "family": "qwen4",
        "notes": "旧版 Heretic v2 独立仓含 20.3 GiB Q8 N-gram 表，Free T4 仅 12.7 GB 内存会严重掉速；强烈推荐直接选用 SC117 或 OpenUncensored 原位融合满速仓。",
    },
    {
        "id": "gemma4-26b-a4b",
        "label": "Gemma 4 26B-A4B MoE (Unsloth GGUF · Free T4 多模态代码首选)",
        "repo_id": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "model_alias": "gemma4-26b-a4b",
        "family": "gemma4",
        "is_qwen4": False,
        "default_quant_free": "UD-Q3_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 4,
        "default_mtp_file_free": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "default_mtp_file_pro": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "quants": [
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL (12.02 GiB · Free T4 全显存+视觉首选)", "patterns": ["*UD-Q3_K_XL*.gguf"]},
            {"id": "UD-IQ4_XS", "label": "UD-IQ4_XS (12.66 GiB · Free T4 高精度)", "patterns": ["*UD-IQ4_XS*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (15.84 GiB · Pro L4 推荐)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
            {"id": "UD-Q6_K_XL", "label": "UD-Q6_K_XL (21.70 GiB · Pro/A100 推荐)", "patterns": ["*UD-Q6_K_XL*.gguf"]},
        ],
        "mmproj_repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "25.2B MoE（3.8B 激活），无 20B N-gram 内存黑洞，原生图文+视频，LCB v6 77.1%，配 235MB 官方 MTP 提速 +62%。",
    },
    {
        "id": "gemma4-26b-a4b-qat",
        "label": "Gemma 4 26B-A4B QAT 4-bit (Google 官方量化感知无损版)",
        "repo_id": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "model_alias": "gemma4-26b-a4b-qat",
        "family": "gemma4",
        "is_qwen4": False,
        "default_quant_free": "UD-Q4_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 4,
        "default_mtp_file_free": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
        "default_mtp_file_pro": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "quants": [
            {"id": "UD-Q4_K_XL", "label": "qat-UD-Q4_K_XL (13.27 GiB · 官方 QAT 4-bit 近无损)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": "unsloth/gemma-4-26B-A4B-it-qat-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Google 官方 QAT 4-bit 权重仅 13.27 GiB，Free T4 关视觉纯代码可 100% 全显存常驻 + 官方 MTP 加速。",
    },
    {
        "id": "gemma4-12b-qat",
        "label": "Gemma 4 12B QAT (6.26G 超轻 · 163MB 视觉 · 3.1x MTP · 32K+ 长上下文)",
        "repo_id": "unsloth/gemma-4-12B-it-qat-GGUF",
        "model_alias": "gemma4-12b-qat",
        "family": "gemma4",
        "is_qwen4": False,
        "default_quant_free": "UD-Q4_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 4,
        "default_mtp_file_free": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
        "default_mtp_file_pro": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
        "quants": [
            {"id": "UD-Q4_K_XL", "label": "qat-UD-Q4_K_XL (6.26 GiB · Free T4 32K~64K 首选)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Unified 统一多模态架构，mmproj 仅 163 MiB，官方 MTP 实测 3.1x 提速，Free T4 轻松开 32K~64K 上下文。",
    },
    {
        "id": "qwen35-35b-a3b",
        "label": "Qwen3.5-35B-A3B 官方内置 MTP (Unsloth MTP-GGUF · 35.51B · SWE-bench 69.2%)",
        "repo_id": DEFAULT_QWEN35_MTP_REPO,
        "model_alias": "qwen3.5-35b-a3b",
        "family": "qwen3.5",
        "is_qwen4": False,
        "builtin_mtp": True,
        "default_quant_free": "UD-Q2_K_XL",
        "default_quant_pro": "UD-IQ4_XS",
        "default_mtp_draft_max": 3,
        "quants": [
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL (11.71 GiB · Free T4 纯文本+内置 MTP 稳健默认)", "patterns": ["*UD-Q2_K_XL*.gguf"]},
            {"id": "UD-IQ2_M", "label": "UD-IQ2_M (11.07 GiB · Free T4 看图+内置 MTP 共存推荐)", "patterns": ["*UD-IQ2_M*.gguf"]},
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (13.10 GiB · Free T4 高精度贴边 A/B 档)", "patterns": ["*UD-IQ3_XXS*.gguf"]},
            {"id": "UD-IQ4_XS", "label": "UD-IQ4_XS (16.93 GiB · Pro L4 推荐)", "patterns": ["*UD-IQ4_XS*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (21.50 GiB · Pro/A100 推荐)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN35_MTP_REPO,
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Unsloth 官方内置 MTP 版（35.51B），llama.cpp b13721 原生支持 draft-mtp 投机加速且与视觉 --mmproj 共存，无 Qwen4 大表内存瓶颈。",
    },
    {
        "id": "qwen35-35b-a3b-heretic",
        "label": "Qwen3.5-35B-A3B Heretic-v2 无审查 (原生内置 MTP 完整保留 · 14% 拒答)",
        "repo_id": DEFAULT_QWEN35_HERETIC_I1_REPO,
        "model_alias": "qwen3.5-35b-a3b-heretic",
        "family": "qwen3.5",
        "is_qwen4": False,
        "builtin_mtp": True,
        "default_quant_free": "i1-Q2_K",
        "default_quant_pro": "i1-Q2_K",
        "default_mtp_draft_max": 3,
        "quants": [
            {"id": "i1-Q2_K", "label": "i1-Q2_K (12.34 GiB · Free T4 原生 MTP 完整保留)", "patterns": ["*i1-Q2_K*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN35_HERETIC_STATIC_REPO,
        "mmproj_file": "Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved.mmproj-Q8_0.gguf",
        "notes": "完整保留 785 个原生 MTP 张量（35.51B，KL=0.0487，拒答率 14% vs 原版 92%），开看图自动跨仓挂载同源 mmproj-Q8_0（0.57 GiB），绝不偷换模型。",
    },
    {
        "id": "qwen35-35b-a3b-heretic-pro",
        "label": "Qwen3.5-35B-A3B Heretic-v2 无审查 Pro (llmfan46 原生 MTP 高精度)",
        "repo_id": DEFAULT_QWEN35_HERETIC_PRO_REPO,
        "model_alias": "qwen3.5-35b-a3b-heretic",
        "family": "qwen3.5",
        "is_qwen4": False,
        "builtin_mtp": True,
        "default_quant_free": "Q3_K_M",
        "default_quant_pro": "Q3_K_M",
        "default_mtp_draft_max": 3,
        "quants": [
            {"id": "Q3_K_M", "label": "Q3_K_M (16.08 GiB · Pro L4 推荐)", "patterns": ["*Q3_K_M*.gguf"]},
            {"id": "Q4_K_S", "label": "Q4_K_S (19.03 GiB · Pro L4/A100 高精度)", "patterns": ["*Q4_K_S*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN35_HERETIC_PRO_REPO,
        "mmproj_file": "Qwen3.5-35B-A3B-uncensored-heretic-mmproj-BF16.gguf",
        "notes": "llmfan46 原生 MTP 保留版，适配 Pro L4 24GB 显存。",
    },
    {
        "id": "qwen35-35b-a3b-hauhaucs",
        "label": "Qwen3.5-35B-A3B HauhauCS 零拒答 (外挂 MTP-ONLY 实验版 · 0/465 拒答)",
        "repo_id": DEFAULT_QWEN35_HAUHAUCS_REPO,
        "model_alias": "qwen3.5-35b-a3b-hauhaucs",
        "family": "qwen3.5",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_quant_free": "IQ2_M",
        "default_quant_pro": "IQ4_XS",
        "default_mtp_draft_max": 3,
        "default_mtp_repo": DEFAULT_QWEN35_EXTERNAL_MTP_REPO,
        "default_mtp_file_free": DEFAULT_QWEN35_EXTERNAL_MTP_FILE,
        "default_mtp_file_pro": DEFAULT_QWEN35_EXTERNAL_MTP_FILE,
        "quants": [
            {"id": "IQ2_M", "label": "IQ2_M (10.74 GiB · Free T4 + 外挂 MTP-ONLY 1.51 GiB)", "patterns": ["*IQ2_M*.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (17.37 GiB · Pro L4 + 外挂 MTP-ONLY)", "patterns": ["*IQ4_XS*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN35_HAUHAUCS_REPO,
        "mmproj_file": "mmproj-Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf",
        "notes": "社区高下载 Aggressive 零拒答版（0/465 拒答，34.66B 无原生 MTP），跨仓外挂 a4lg MTP-ONLY Q4_K_M；外挂草案头源自官方基座且多占约 0.8~1.0G 显存，建议实机测速验证。",
    },
    {
        "id": "unsloth-qwen36-35b-a3b-mtp",
        "label": "Qwen3.6-35B-A3B 官方原版 (Unsloth 内置 MTP · Agent 主力)",
        "repo_id": DEFAULT_QWEN36_MTP_REPO,
        "model_alias": "qwen3.6-35b-a3b",
        "family": "qwen3.6",
        "is_qwen4": False,
        "builtin_mtp": True,
        "default_quant_free": "UD-IQ3_XXS",
        "default_quant_pro": "UD-IQ4_XS",
        "default_mtp_draft_max": 2,
        "quants": [
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL (11.71 GiB · Free T4 看图推荐)", "patterns": ["*UD-Q2_K_XL*.gguf"]},
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (13.10 GiB · Free T4 纯文本高精度)", "patterns": ["*UD-IQ3_XXS*.gguf"]},
            {"id": "UD-IQ4_XS", "label": "UD-IQ4_XS (16.96 GiB · Pro L4 推荐)", "patterns": ["*UD-IQ4_XS*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (21.28 GiB · Pro A100 旗舰)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN36_MTP_REPO,
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Terminal-Bench 51.5% (+11%) / MCPMark 37.0% (+10%)；内置单头 MTP（推荐 n_max=2），Free T4 自动压紧 -b 512 -ub 256 严守 15.00 GiB 红线。",
    },
    {
        "id": "huihui-qwen36-35b-a3b-abliterated-mtp",
        "label": "Qwen3.6-35B-A3B 无审查版 (huihui-ai 内置 MTP)",
        "repo_id": DEFAULT_QWEN36_ABLITERATED_REPO,
        "model_alias": "qwen3.6-35b-a3b-abliterated",
        "family": "qwen3.6",
        "is_qwen4": False,
        "builtin_mtp": True,
        "default_quant_free": "Q2_K",
        "default_quant_pro": "Q3_K",
        "default_mtp_draft_max": 2,
        "quants": [
            {"id": "Q2_K", "label": "Q2_K (12.34 GiB · Free T4 全显存)", "patterns": ["*Q2_K*.gguf"]},
            {"id": "Q3_K", "label": "Q3_K (15.99 GiB · Pro L4 推荐)", "patterns": ["*Q3_K*.gguf"]},
            {"id": "Q4_K", "label": "Q4_K (20.22 GiB · Pro A100 高精度)", "patterns": ["*Q4_K*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN36_ABLITERATED_REPO,
        "mmproj_file": "mmproj-model-f16.gguf",
        "notes": "huihui-ai 官方去审查原生 MTP 版，支持 Free T4 全显存运行与可选视觉。",
    },
    {
        "id": "ggml-gpt-oss-20b-mxfp4",
        "label": "GPT-OSS-20B 原生 MXFP4 (32K 4-bit 逻辑推理 · 可选 EAGLE-3)",
        "repo_id": DEFAULT_GPT_OSS_20B_REPO,
        "model_alias": "gpt-oss-20b",
        "family": "gpt_oss",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_quant_free": "MXFP4",
        "default_quant_pro": "MXFP4",
        "default_mtp_draft_max": 0,
        "default_mtp_repo": DEFAULT_GPT_OSS_20B_REPO,
        "default_mtp_file_free": DEFAULT_GPT_OSS_20B_EAGLE3_FILE,
        "default_mtp_file_pro": DEFAULT_GPT_OSS_20B_EAGLE3_FILE,
        "quants": [
            {"id": "MXFP4", "label": "MXFP4 (11.28 GiB · 原生 4-bit 全显存 32K)", "patterns": ["*MXFP4*.gguf"]},
        ],
        "mmproj_repo": "",
        "mmproj_file": "",
        "notes": "12 全注意力 + 12 滑动窗口（保持 --swa-full 关闭，32K q8_0 KV 仅占 ~418 MiB）；默认纯 MXFP4 稳态，支持开启 EAGLE-3 草稿 A/B 测速。",
    },
    {
        "id": "unsloth-inkling-2-mini",
        "label": "Inkling-2-Mini (26.4B-A3.4B Looped MoE · SWE-bench 79.2% · 官方 DSpark 加速)",
        "repo_id": DEFAULT_INKLING2_MINI_REPO,
        "model_alias": "inkling-2-mini",
        "family": "inkling2",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dspark",
        "default_quant_free": "UD-Q3_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 3,
        "default_mtp_repo": DEFAULT_INKLING2_MINI_REPO,
        "default_mtp_file_free": DEFAULT_INKLING2_MINI_DSPARK_FILE,
        "default_mtp_file_pro": DEFAULT_INKLING2_MINI_DSPARK_FILE,
        "quants": [
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (10.86 GiB · Free T4 看图 + 32K + DSpark 推荐)", "patterns": ["*UD-IQ3_XXS*.gguf"]},
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL (12.70 GiB · Free T4 纯文本 3-bit 高精度 + DSpark)", "patterns": ["*UD-Q3_K_XL*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (Pro L4 推荐 · 32K + DSpark)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_INKLING2_MINI_REPO,
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Thinking Machines 26.4B-A3.4B Looped MoE（SWE-bench 79.2% / MCP-Atlas 82.7%）；自带 0.47 GiB 官方 3 层 DSpark 投机草稿（--spec-type draft-dspark），Free T4 纯文本可直跑 3-bit 高精度。",
    },
    {
        "id": "unsloth-lfm25-24b-a2b",
        "label": "LFM2.5-24B-A2B (2.45B 极小激活 MoE · 32K 极速工具调用 + ngram-mod)",
        "repo_id": DEFAULT_LFM25_24B_REPO,
        "model_alias": "lfm2.5-24b-a2b",
        "family": "lfm2",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "ngram-mod",
        "default_quant_free": "UD-Q3_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 64,
        "quants": [
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL (10.20 GiB · Free T4 32K 全显存极速首选)", "patterns": ["*UD-Q3_K_XL*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (13.86 GiB · Pro L4 / 贴边 4-bit)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": "",
        "mmproj_file": "",
        "notes": "Liquid AI 24B-A2.45B MoE（专为 OpenCode / OpenClaw 高频工具调用蒸馏），极低显存带宽占用，Free T4 轻松全显存常驻 + 32K q8_0。",
    },
    {
        "id": "unsloth-ernie-45-21b-a3b",
        "label": "🚀 ERNIE-4.5-21B-A3B（21B-A3B · Free T4 破百中文主力 · 4-bit）",
        "repo_id": DEFAULT_ERNIE45_21B_REPO,
        "source_base_repo": "baidu/ERNIE-4.5-21B-A3B-PT",
        "model_alias": "ernie-4.5-21b-a3b",
        "family": "ernie45",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "ngram-mod",
        "default_quant_free": "IQ4_XS",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 64,
        "quants": [
            {"id": "IQ4_XS", "label": "IQ4_XS (11.01 GiB · Free T4 16K 65–90 tok/s 中文首选)", "patterns": ["*IQ4_XS*.gguf"]},
            {"id": "Q4_K_S", "label": "Q4_K_S (11.68 GiB · Free T4 均衡 4-bit)", "patterns": ["*Q4_K_S*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (12.51 GiB · Unsloth 动态高精度 4-bit)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": "",
        "mmproj_file": "",
        "notes": "百度原生中英双语 21B-A3B MoE（Apache 2.0，20Q/4KV GQA）；Free T4 全显存 4-bit 搭配零显存 N-gram 自投机预计 65–90 tok/s，原生中文写作与对话稳健（纯文本非 Agent 写文件）。",
    },
    {
        "id": "inclusionai-ling-mini-20",
        "label": "⚡ Ling-mini-2.0（16B-A1.4B · Free T4 6-bit 实测 125–135 tok/s）",
        "repo_id": DEFAULT_LING_MINI_20_REPO,
        "source_base_repo": "inclusionAI/Ling-mini-2.0",
        "model_alias": "ling-mini-2.0",
        "family": "ling_mini",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "ngram-mod",
        "default_quant_free": "Q6_K",
        "default_quant_pro": "Q6_K",
        "default_mtp_draft_max": 64,
        "quants": [
            {"id": "Q6_K", "label": "Q6_K (12.45 GiB · Free T4 6-bit 实测 125–135 tok/s 首选)", "patterns": ["*Q6_K*.gguf"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (9.23 GiB · Free T4 32K 预计 140–160 tok/s)", "patterns": ["*Q4_K_M*.gguf"]},
        ],
        "mmproj_repo": "",
        "mmproj_file": "",
        "notes": "蚂蚁 inclusionAI 16.3B-A1.4B 超低激活 MoE；单步激活权重极小，在 Free T4 上 6-bit 准无损实测 125–135 tok/s，适合极速纯对话与写作。",
    },
    {
        "id": "unsloth-gemma4-e4b-qat",
        "label": "⚡ Gemma 4 E4B QAT（极速看图 + Codex 工具 · 3.93 GiB · 32K + MTP）",
        "repo_id": DEFAULT_GEMMA4_E4B_QAT_REPO,
        "source_base_repo": "google/gemma-4-E4B-it",
        "model_alias": "gemma4-e4b-qat",
        "family": "gemma4",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-mtp",
        "default_quant_free": "UD-Q4_K_XL",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 4,
        "default_mtp_repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
        "default_mtp_file_free": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
        "default_mtp_file_pro": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
        "quants": [
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (3.93 GiB · QAT 4-bit + 0.92G 视觉 + 32K 极速首选)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL (3.00 GiB · 超轻极限速度)", "patterns": ["*UD-Q2_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "Google Gemma 4 边缘多模态旗舰（Effective 4B）；含视觉与官方 MTP 仅占 ~5 GiB 显存，Free T4 轻松开 32K 上下文并达到 80–120 tok/s，支持看图与 Codex 工具调用。",
    },
    {
        "id": "unsloth-qwen35-9b",
        "label": "⚡ Qwen3.5-9B（4-bit 高精度看图 + Codex 写文件 · 32K + ngram-mod）",
        "repo_id": DEFAULT_QWEN35_9B_REPO,
        "source_base_repo": "Qwen/Qwen3.5-9B",
        "model_alias": "qwen3.5-9b",
        "family": "qwen3.5",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "ngram-mod",
        "default_quant_free": "UD-Q4_K_XL",
        "default_quant_pro": "UD-Q6_K_XL",
        "default_mtp_draft_max": 64,
        "quants": [
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (5.56 GiB · Free T4 4-bit 高精度 + 32K 看图首选)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (5.29 GiB · 标准 4-bit 均衡)", "patterns": ["*Q4_K_M*.gguf"]},
            {"id": "UD-Q6_K_XL", "label": "UD-Q6_K_XL (8.16 GiB · 6-bit 近无损)", "patterns": ["*UD-Q6_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_QWEN35_9B_REPO,
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "阿里 Qwen3.5-9B 原生多模态稠密模型；无需压到 2-bit，在 Free T4 上以 4-bit 高精度 + 32K 上下文 + 零显存 ngram-mod 哈希加速运行，兼顾看截图、中文与 Codex 写文件。",
    },
    {
        "id": "unsloth-muse-glimmer-15-30b",
        "label": "🧪 Muse Glimmer 1.5 30B 官方版 (Unsloth Dynamic · DFlash-2 · DeepSWE 74.1%)",
        "repo_id": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "source_base_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "model_alias": "muse-glimmer-1.5-30b",
        "family": "muse_glimmer",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dflash2",
        "recommended_llama_tag": MUSE_GLIMMER_LLAMA_TAG,
        "default_quant_free": "UD-IQ2_XXS",
        "default_quant_pro": "UD-Q4_K_XL",
        "default_mtp_draft_max": 7,
        "default_mtp_repo": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
        "default_mtp_repo_pro": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "default_mtp_file_free": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
        "default_mtp_file_pro": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE,
        "quants": [
            {"id": "UD-IQ2_XXS", "label": "UD-IQ2_XXS (10.00 GiB · Free T4 极限轻档 + 可开 Q4 视觉)", "patterns": ["*UD-IQ2_XXS*.gguf"]},
            {"id": "UD-IQ2_M", "label": "UD-IQ2_M (11.41 GiB · Free T4 2-bit 均衡)", "patterns": ["*UD-IQ2_M*.gguf"]},
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (12.22 GiB · 3-bit 贴边)", "patterns": ["*UD-IQ3_XXS*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (14.61 GiB · Pro L4 推荐 · Meta INT4 QAD 近无损)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
            {"id": "UD-Q6_K_XL", "label": "UD-Q6_K_XL (24.44 GiB · Pro A100 满血)", "patterns": ["*UD-Q6_K_XL*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "mmproj_file": DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE,
        "notes": "Meta 29.6B 稠密编程 Agent（DeepSWE v1.1 74.1% / Terminal-Bench 4.1 ~34.9%），3:1 局部滑动窗口 2048（关闭 --swa-full），自动路由 llama.cpp b13721 + draft-dflash2。",
    },
    {
        "id": "bartowski-muse-glimmer-15-30b",
        "label": "🧪 Muse Glimmer 1.5 30B 官方版 (bartowski imatrix · Free T4 3-bit 首选)",
        "repo_id": DEFAULT_MUSE_GLIMMER_FREE_REPO,
        "source_base_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "model_alias": "muse-glimmer-1.5-30b",
        "family": "muse_glimmer",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dflash2",
        "recommended_llama_tag": MUSE_GLIMMER_LLAMA_TAG,
        "default_quant_free": "IQ3_XXS",
        "default_quant_pro": "IQ4_XS",
        "default_mtp_draft_max": 7,
        "default_mtp_repo": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
        "default_mtp_repo_pro": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "default_mtp_file_free": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
        "default_mtp_file_pro": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE,
        "quants": [
            {"id": "IQ3_XXS", "label": "IQ3_XXS (10.75 GiB · Free T4 纯文本 3-bit 首选 + ggml-org DFlash Q4_0)", "patterns": ["*IQ3_XXS*.gguf"]},
            {"id": "IQ3_XS", "label": "IQ3_XS (11.47 GiB · Free T4 3-bit 进阶)", "patterns": ["*IQ3_XS*.gguf"]},
            {"id": "Q3_K_S", "label": "Q3_K_S (11.91 GiB · Free T4 纯文本)", "patterns": ["*Q3_K_S*.gguf"]},
            {"id": "Q3_K_M", "label": "Q3_K_M (13.00 GiB · Pro L4 轻量)", "patterns": ["*Q3_K_M*.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (14.38 GiB · Pro L4 推荐)", "patterns": ["*IQ4_XS*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "mmproj_file": DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE,
        "notes": "bartowski imatrix 量化：Free T4 推荐 IQ3_XXS (10.754 GiB) + 跨仓 ggml-org DFlash-2 Q4_0 (1.466 GiB)，合计 12.220 GiB 留 ~2.03 GiB 余量。",
    },
    {
        "id": "atomicchat-muse-glimmer-15-30b",
        "label": "🧪 Muse Glimmer 1.5 30B 标准版 (AtomicChat RCO · DFlash-2 · 实验)",
        "repo_id": DEFAULT_MUSE_GLIMMER_ATOMIC_REPO,
        "source_base_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "model_alias": "muse-glimmer-1.5-30b",
        "family": "muse_glimmer",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dflash2",
        "recommended_llama_tag": MUSE_GLIMMER_LLAMA_TAG,
        "default_quant_free": "IQ3_XXS",
        "default_quant_pro": "IQ4_XS",
        "default_mtp_draft_max": 7,
        "default_mtp_repo": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
        "default_mtp_repo_pro": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "default_mtp_file_free": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
        "default_mtp_file_pro": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE,
        "quants": [
            {"id": "IQ3_XXS", "label": "IQ3_XXS (10.38 GiB · Free T4 默认 3-bit)", "patterns": ["*IQ3_XXS*.gguf"]},
            {"id": "RCO-10650M-IQ3_S_RCO", "label": "RCO-10650M-IQ3_S_RCO (9.92 GiB · 实验 · 峰值 11.6 GiB · Top-1 90.45%/90.63%)", "patterns": ["*RCO-10650M-IQ3_S_RCO*.gguf"]},
            {"id": "IQ3_S", "label": "IQ3_S (11.66 GiB · Free T4 高精度纯文本)", "patterns": ["*IQ3_S*.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (14.17 GiB · Pro L4 推荐)", "patterns": ["*IQ4_XS*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "mmproj_file": DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE,
        "notes": "AtomicChat 标准版 RCO 实验档：Free T4 实测 RCO-10650M-IQ3_S_RCO 峰值 11849 MiB（11.57 GiB，距 14.25 GiB 余 2.68 GiB），DFlash-2 n=7 代码 +25%–65%（9.96–12.63 vs 7.65–7.98 tok/s），但长思考/自由对话可能波动（10.20–10.83 tok/s）。",
    },
    {
        "id": "atomicchat-muse-glimmer-15-30b-uncensored",
        "label": "🔓 Muse Glimmer 1.5 30B 无审查 (AtomicChat · 0% 拒答 · DFlash-2)",
        "repo_id": DEFAULT_MUSE_GLIMMER_UNCENSORED_REPO,
        "source_base_repo": "meta-models/Muse-Glimmer-1.5-30B",
        "model_alias": "muse-glimmer-1.5-30b-uncensored",
        "family": "muse_glimmer",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dflash2",
        "recommended_llama_tag": MUSE_GLIMMER_LLAMA_TAG,
        "default_quant_free": "IQ3_XXS",
        "default_quant_pro": "IQ4_XS",
        "default_mtp_draft_max": 7,
        "default_mtp_repo": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
        "default_mtp_repo_pro": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "default_mtp_file_free": DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
        "default_mtp_file_pro": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE,
        "quants": [
            {"id": "IQ2_M", "label": "IQ2_M (9.17 GiB · Free T4 看图 + DFlash-2 Q4_0 宽裕)", "patterns": ["*IQ2_M*.gguf"]},
            {"id": "IQ3_XXS", "label": "IQ3_XXS (10.38 GiB · Free T4 纯文本 3-bit 首选 · Top-1 89.97%)", "patterns": ["*IQ3_XXS*.gguf"]},
            {"id": "RCO-10650M-IQ3_S_RCO", "label": "RCO-10650M-IQ3_S_RCO (9.92 GiB · 实验 · 峰值 11.6 GiB · Top-1 89.95%/89.97%)", "patterns": ["*RCO-10650M-IQ3_S_RCO*.gguf"]},
            {"id": "IQ3_S", "label": "IQ3_S (11.66 GiB · Free T4 高精度纯文本 · Top-1 92.06%)", "patterns": ["*IQ3_S*.gguf"]},
            {"id": "IQ4_XS", "label": "IQ4_XS (14.17 GiB · Pro L4 推荐 · Top-1 94.91% / KL 0.0236)", "patterns": ["*IQ4_XS*.gguf"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (15.77 GiB · Pro L4 / A100 标准 4-bit)", "patterns": ["*Q4_K_M*.gguf"]},
        ],
        "mmproj_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
        "mmproj_file": DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE,
        "notes": "AtomicChat 2026-12-19 更新版 rank-1 残差消融：英文 low/xhigh 与俄文 low 0% 拒答；可选 RCO-10650M-IQ3_S_RCO 峰值 11.6 GiB 稳进预算，DFlash-2 n=7 代码 +25%–65%（11.24–12.81 vs 7.90–8.02 tok/s），但长思考/自由对话可能波动（7.69–9.38 tok/s，尾段最低 3.63 t/s）。",
    },
    {
        "id": "openbmb-minicpm5-15b-a25b",
        "label": "⚡ MiniCPM5-15B-A2.5B（Free T4 默认无草稿对话 64–68 / 代码 64–66 tok/s · 可选 DSpark 代码加速）",
        "repo_id": DEFAULT_MINICPM5_15B_REPO,
        "source_base_repo": "openbmb/MiniCPM5-15B-A2.5B",
        "model_alias": "minicpm5-15b-a2.5b",
        "family": "minicpm5",
        "is_qwen4": False,
        "builtin_mtp": False,
        "default_spec_type": "draft-dspark",
        "default_quant_free": "Q4_K_M",
        "default_quant_pro": "Q8_0",
        "default_mtp_draft_max": 0,
        "default_mtp_repo": DEFAULT_MINICPM5_15B_DSPARK_REPO,
        "default_mtp_file_free": DEFAULT_MINICPM5_15B_DSPARK_FILE,
        "default_mtp_file_pro": DEFAULT_MINICPM5_15B_DSPARK_FILE,
        "quants": [
            {"id": "Q4_K_M", "label": "Q4_K_M (8.49 GiB · Free T4 32K 默认无草稿 · 9.3 GiB · 首字 ~0.5s)", "patterns": ["*Q4_K_M*.gguf"]},
            {"id": "Q8_0", "label": "Q8_0 (14.88 GiB · Pro L4 / A100 近无损)", "patterns": ["*Q8_0*.gguf"]},
        ],
        "mmproj_repo": "",
        "mmproj_file": "",
        "notes": "OpenBMB 15B-A2.5B 稀疏 MoE 端侧 Agent（Apache 2.0，纯文本，原生 tool_calls + enable_thinking）；Free T4 四象限实测（32K q8_0）：默认无草稿（n=0）对话 64.0–67.7 / 代码 63.5–66.5 tok/s、首字 0.49–0.52s（9303–9307 MiB）；可选 DSpark n=2 代码加速至 69.7–78.8 tok/s（93.3%），但自由对话降至 39.2–47.7 tok/s 且首请求预热 64–70s、10K 冷首段额外 8–12s（10609–10771 MiB）。",
    },
]

SCENARIO_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "code_vision_pro",
        "badge": "推荐",
        "icon": "🥇",
        "title": "全能默认与看图（Gemma 4）",
        "subtitle": "预计质量 ★★★★★ · 看图 / 编码 / 32K 长文",
        "speed_hint": "预计速度 25–50 tok/s · 26B 全能 / 12B 32K 两档切换",
        "desc": "日常写代码、看图读截图与 32K 超长文档的默认首选，开箱即用不折腾。",
        "default_vision": True,
        "supports_vision": True,
        "supports_uncensored": False,
    },
    {
        "id": "qwen_agent_cn",
        "badge": "Agent 专精",
        "icon": "🛠️",
        "title": "终端编码与 Agent 工具（Codex / OpenCode）",
        "subtitle": "预计质量 ★★★★★ · 全员支持自主调工具写文件",
        "speed_hint": "实测 32–70 tok/s · LFM2.5 / Qwen3.6 / 3.5 / Inkling-2 / GPT-OSS",
        "desc": "Codex / OpenCode / Claude Code 终端编程主力，聚合 LFM2.5（32K 实测 66–70 t/s）、Qwen3.6/3.5、Inkling-2 与 GPT-OSS。",
        "default_vision": False,
        "supports_vision": True,
        "supports_uncensored": True,
        "default_qwen35_variant": "qwen36_official",
    },
    {
        "id": "long_code_doc",
        "badge": "100+ 极速",
        "icon": "⚡",
        "title": "极速破百 · 纯对话与写作（100+ tok/s）",
        "subtitle": "预计质量 ★★★☆~★★★★☆ · 纯对话 / 写作 / 快速出片段",
        "speed_hint": "实测 125–135 tok/s（Ling-mini）· 预计 65–90 tok/s（ERNIE-4.5）",
        "desc": "专为极限响应速度打造（已开零显存 ngram-mod 加速），适合问答、写作与轻量代码片段（非 Agent 写文件）。",
        "default_vision": False,
        "supports_vision": False,
        "supports_uncensored": False,
        "default_long_doc_variant": "ling_mini_20",
    },
    {
        "id": "qwen4_fast_uncensored",
        "badge": "无审查",
        "icon": "🔓",
        "title": "无审查与自由创作（Qwen4 35B）",
        "subtitle": "预计质量 ★★★★☆ · 拒答低至 0.5%",
        "speed_hint": "实测 37–50 tok/s（k8v4）· 专注低拒答与短剧创作",
        "desc": "支持 Unbound v2.0 / SC117 / 短剧版 / 官方原版一键切换，适合自由创作与无审查对话。",
        "default_vision": False,
        "supports_vision": True,
        "supports_uncensored": True,
        "default_qwen4_variant": DEFAULT_QWEN4_VARIANT,
    },
]


def resolve_scenario_deploy_config(
    scenario_id: str,
    *,
    mode: str = "free",
    enable_vision: Optional[bool] = None,
    uncensored: Optional[bool] = None,
    qwen4_variant: str = "",
    qwen35_variant: str = "",
    long_doc_variant: str = "",
    gemma_variant: str = "",
    enable_eagle3: bool = False,
    enable_dflash: bool = False,
) -> Dict[str, Any]:
    """Resolve a user-facing 1-click scenario card into an exact, validated deploy parameter dict."""
    sid = (scenario_id or DEFAULT_SCENARIO_ID).strip().lower()
    is_pro = (mode or "free").strip().lower() == "pro"

    if sid == "long_code_doc":
        ld_var = str(long_doc_variant or DEFAULT_LONG_DOC_VARIANT).strip().lower()
        if ld_var not in {"gemma4_12b", "gpt_oss_20b", "lfm25_24b", "ernie45_21b", "ling_mini_20"}:
            ld_var = DEFAULT_LONG_DOC_VARIANT
        if ld_var == "ernie45_21b":
            return {
                "scenario_id": "long_code_doc",
                "long_doc_variant": "ernie45_21b",
                "enable_eagle3": False,
                "model_repo": DEFAULT_ERNIE45_21B_REPO,
                "model_alias": "ernie-4.5-21b-a3b",
                "quant": "UD-Q4_K_XL" if is_pro else "IQ4_XS",
                "ctx_size": 32768 if is_pro else 16384,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "ngram-mod",
                "mtp_draft_max": 64,
                "mtp_model_repo": "",
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }
        if ld_var == "ling_mini_20":
            return {
                "scenario_id": "long_code_doc",
                "long_doc_variant": "ling_mini_20",
                "enable_eagle3": False,
                "model_repo": DEFAULT_LING_MINI_20_REPO,
                "model_alias": "ling-mini-2.0",
                "quant": "Q6_K",
                "ctx_size": 32768 if is_pro else 16384,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "ngram-mod",
                "mtp_draft_max": 64,
                "mtp_model_repo": "",
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }
        if ld_var == "lfm25_24b":
            return {
                "scenario_id": "long_code_doc",
                "long_doc_variant": "lfm25_24b",
                "enable_eagle3": False,
                "model_repo": DEFAULT_LFM25_24B_REPO,
                "model_alias": "lfm2.5-24b-a2b",
                "quant": "UD-Q4_K_XL" if is_pro else "UD-Q3_K_XL",
                "ctx_size": 32768,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "ngram-mod",
                "mtp_draft_max": 64,
                "mtp_model_repo": "",
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }
        if ld_var == "gpt_oss_20b":
            use_eagle3 = bool(enable_eagle3)
            return {
                "scenario_id": "long_code_doc",
                "long_doc_variant": "gpt_oss_20b",
                "enable_eagle3": use_eagle3,
                "model_repo": DEFAULT_GPT_OSS_20B_REPO,
                "model_alias": "gpt-oss-20b",
                "quant": "MXFP4",
                "ctx_size": 32768,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "draft-eagle3" if use_eagle3 else "draft-mtp",
                "mtp_draft_max": 3 if use_eagle3 else 0,
                "mtp_model_repo": DEFAULT_GPT_OSS_20B_REPO if use_eagle3 else "",
                "mtp_model_file": DEFAULT_GPT_OSS_20B_EAGLE3_FILE if use_eagle3 else "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }
        vis = True if enable_vision is None else bool(enable_vision)
        return {
            "scenario_id": "long_code_doc",
            "long_doc_variant": "gemma4_12b",
            "enable_eagle3": False,
            "model_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
            "model_alias": "gemma4-12b-qat",
            "quant": "UD-Q4_K_XL",
            "ctx_size": 65536 if is_pro else 32768,
            "enable_vision": vis,
            "mmproj_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
            "mmproj_file": "mmproj-F16.gguf",
            "mtp_draft_max": 4,
            "mtp_model_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
            "mtp_model_file": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
            "kv_cache_type": "q8_0",
            "sampling_profile": "coding",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": "",
            "lora_file": "",
            "enable_tunnel": False,
        }

    if sid == "qwen_agent_cn":
        vis = False if enable_vision is None else bool(enable_vision)
        var35 = str(qwen35_variant or "").strip().lower()
        if var35 not in {"minicpm5_15b", "lfm25_24b", "qwen35_9b", "gpt_oss_20b", "inkling2_mini", "qwen36_official", "qwen36_abliterated", "official", "heretic", "hauhaucs", "muse_glimmer_15", "muse_glimmer_15_uncensored"}:
            var35 = "heretic" if uncensored is True else DEFAULT_QWEN35_VARIANT

        if var35 in {"muse_glimmer_15", "muse_glimmer_15_uncensored"}:
            is_unc = var35 == "muse_glimmer_15_uncensored"
            if is_unc:
                mg_repo = DEFAULT_MUSE_GLIMMER_UNCENSORED_REPO
                mg_alias = "muse-glimmer-1.5-30b-uncensored"
                mg_quant = "IQ4_XS" if is_pro else ("IQ2_M" if vis else "IQ3_XXS")
            else:
                mg_repo = DEFAULT_MUSE_GLIMMER_PRO_REPO if (is_pro or vis) else DEFAULT_MUSE_GLIMMER_FREE_REPO
                mg_alias = "muse-glimmer-1.5-30b"
                mg_quant = "UD-Q4_K_XL" if is_pro else ("UD-IQ2_XXS" if vis else "IQ3_XXS")
            return {
                "scenario_id": "qwen_agent_cn",
                "qwen35_variant": var35,
                "enable_eagle3": False,
                "enable_dflash": True,
                "model_repo": mg_repo,
                "model_alias": mg_alias,
                "model_family": "muse_glimmer",
                "quant": mg_quant,
                "ctx_size": 32768 if is_pro else 16384,
                "batch_size": 2048 if is_pro else 512,
                "ubatch": 1024 if is_pro else 256,
                "enable_vision": vis,
                "mmproj_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO,
                "mmproj_file": DEFAULT_MUSE_GLIMMER_MMPROJ_Q4_FILE,
                "builtin_mtp": False,
                "spec_type": "draft-dflash2",
                "mtp_draft_max": 15 if is_pro else 7,
                "mtp_model_repo": DEFAULT_MUSE_GLIMMER_PRO_REPO if is_pro else DEFAULT_MUSE_GLIMMER_DFLASH_FREE_REPO,
                "mtp_model_file": DEFAULT_MUSE_GLIMMER_DFLASH_PRO_FILE if is_pro else DEFAULT_MUSE_GLIMMER_DFLASH_FREE_FILE,
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "llama_tag": MUSE_GLIMMER_LLAMA_TAG,
                "enable_tunnel": False,
            }

        if var35 == "minicpm5_15b":
            return {
                "scenario_id": "qwen_agent_cn",
                "qwen35_variant": "minicpm5_15b",
                "enable_eagle3": False,
                "model_repo": DEFAULT_MINICPM5_15B_REPO,
                "model_alias": "minicpm5-15b-a2.5b",
                "quant": "Q8_0" if is_pro else "Q4_K_M",
                "ctx_size": 65536 if is_pro else 32768,
                "batch_size": 2048 if is_pro else 1024,
                "ubatch": 1024 if is_pro else 512,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "draft-dspark",
                "mtp_draft_max": 0,
                "mtp_model_repo": DEFAULT_MINICPM5_15B_DSPARK_REPO,
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "slot_save_path": "/tmp/llama-kv-slots",
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }

        if var35 == "qwen35_9b":
            return {
                "scenario_id": "qwen_agent_cn",
                "qwen35_variant": "qwen35_9b",
                "enable_eagle3": False,
                "model_repo": DEFAULT_QWEN35_9B_REPO,
                "model_alias": "qwen3.5-9b",
                "quant": "UD-Q6_K_XL" if is_pro else "UD-Q4_K_XL",
                "ctx_size": 65536 if is_pro else 32768,
                "enable_vision": vis,
                "mmproj_repo": DEFAULT_QWEN35_9B_REPO,
                "mmproj_file": "mmproj-F16.gguf",
                "builtin_mtp": False,
                "spec_type": "ngram-mod",
                "mtp_draft_max": 64,
                "mtp_model_repo": "",
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }

        if var35 == "lfm25_24b":
            return {
                "scenario_id": "qwen_agent_cn",
                "qwen35_variant": "lfm25_24b",
                "enable_eagle3": False,
                "model_repo": DEFAULT_LFM25_24B_REPO,
                "model_alias": "lfm2.5-24b-a2b",
                "quant": "UD-Q4_K_XL" if is_pro else "UD-Q3_K_XL",
                "ctx_size": 32768,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "ngram-mod",
                "mtp_draft_max": 64,
                "mtp_model_repo": "",
                "mtp_model_file": "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }
        if var35 == "gpt_oss_20b":
            use_eagle3 = bool(enable_eagle3)
            return {
                "scenario_id": "qwen_agent_cn",
                "qwen35_variant": "gpt_oss_20b",
                "enable_eagle3": use_eagle3,
                "model_repo": DEFAULT_GPT_OSS_20B_REPO,
                "model_alias": "gpt-oss-20b",
                "quant": "MXFP4",
                "ctx_size": 32768,
                "enable_vision": False,
                "mmproj_repo": "",
                "mmproj_file": "",
                "builtin_mtp": False,
                "spec_type": "draft-eagle3" if use_eagle3 else "draft-mtp",
                "mtp_draft_max": 3 if use_eagle3 else 0,
                "mtp_model_repo": DEFAULT_GPT_OSS_20B_REPO if use_eagle3 else "",
                "mtp_model_file": DEFAULT_GPT_OSS_20B_EAGLE3_FILE if use_eagle3 else "",
                "kv_cache_type": "q8_0",
                "sampling_profile": "coding",
                "cache_reuse": 256,
                "moe_cache_enabled": False,
                "moe_cache_mib": 0,
                "moe_cache_cpu_share": 0.0,
                "n_parallel": 1,
                "lora_repo": "",
                "lora_file": "",
                "enable_tunnel": False,
            }

        q_batch = 2048
        q_ubatch = 1024
        q_mtp_max = 3
        q_spec_type = "draft-mtp"
        q_ctx = 32768 if is_pro else 16384
        q_kv = "q8_0" if is_pro else "k8v4"
        if var35 == "inkling2_mini":
            q35_repo = DEFAULT_INKLING2_MINI_REPO
            q35_alias = "inkling-2-mini"
            q35_quant = "UD-Q4_K_XL" if is_pro else ("UD-IQ3_XXS" if vis else "UD-Q3_K_XL")
            q35_mm_repo = DEFAULT_INKLING2_MINI_REPO
            q35_mm_file = "mmproj-F16.gguf"
            q35_builtin_mtp = False
            q35_mtp_repo = DEFAULT_INKLING2_MINI_REPO
            q35_mtp_file = DEFAULT_INKLING2_MINI_DSPARK_FILE
            q_spec_type = "draft-dspark"
            q_mtp_max = 3
            if is_pro or vis:
                q_ctx = 32768
                q_kv = "q8_0"
            if not is_pro:
                q_batch = 512
                q_ubatch = 256
        elif var35 == "qwen36_official":
            q35_repo = DEFAULT_QWEN36_MTP_REPO
            q35_alias = "qwen3.6-35b-a3b"
            q35_quant = "UD-IQ4_XS" if is_pro else ("UD-Q2_K_XL" if vis else "UD-IQ3_XXS")
            q35_mm_repo = DEFAULT_QWEN36_MTP_REPO
            q35_mm_file = "mmproj-F16.gguf"
            q35_builtin_mtp = True
            q35_mtp_repo = ""
            q35_mtp_file = ""
            q_mtp_max = 2
            if not is_pro:
                q_batch = 512
                q_ubatch = 256
        elif var35 == "qwen36_abliterated":
            q35_repo = DEFAULT_QWEN36_ABLITERATED_REPO
            q35_alias = "qwen3.6-35b-a3b-abliterated"
            q35_quant = "Q3_K" if is_pro else "Q2_K"
            q35_mm_repo = DEFAULT_QWEN36_ABLITERATED_REPO
            q35_mm_file = "mmproj-model-f16.gguf"
            q35_builtin_mtp = True
            q35_mtp_repo = ""
            q35_mtp_file = ""
            q_mtp_max = 2
            if not is_pro:
                q_batch = 512
                q_ubatch = 256
        elif var35 == "heretic":
            if is_pro:
                q35_repo = DEFAULT_QWEN35_HERETIC_PRO_REPO
                q35_quant = "Q3_K_M"
                q35_mm_repo = DEFAULT_QWEN35_HERETIC_PRO_REPO
                q35_mm_file = "Qwen3.5-35B-A3B-uncensored-heretic-mmproj-BF16.gguf"
            else:
                q35_repo = DEFAULT_QWEN35_HERETIC_I1_REPO
                q35_quant = "i1-Q2_K"
                q35_mm_repo = DEFAULT_QWEN35_HERETIC_STATIC_REPO
                q35_mm_file = "Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved.mmproj-Q8_0.gguf"
            q35_alias = "qwen3.5-35b-a3b-heretic"
            q35_builtin_mtp = True
            q35_mtp_repo = ""
            q35_mtp_file = ""
        elif var35 == "hauhaucs":
            q35_repo = DEFAULT_QWEN35_HAUHAUCS_REPO
            q35_alias = "qwen3.5-35b-a3b-hauhaucs"
            q35_quant = "IQ4_XS" if is_pro else "IQ2_M"
            q35_mm_repo = DEFAULT_QWEN35_HAUHAUCS_REPO
            q35_mm_file = "mmproj-Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf"
            q35_builtin_mtp = False
            q35_mtp_repo = DEFAULT_QWEN35_EXTERNAL_MTP_REPO
            q35_mtp_file = DEFAULT_QWEN35_EXTERNAL_MTP_FILE
        else:
            var35 = "official"
            q35_repo = DEFAULT_QWEN35_MTP_REPO
            q35_alias = "qwen3.5-35b-a3b"
            q35_quant = "UD-IQ4_XS" if is_pro else ("UD-IQ2_M" if vis else "UD-Q2_K_XL")
            q35_mm_repo = DEFAULT_QWEN35_MTP_REPO
            q35_mm_file = "mmproj-F16.gguf"
            q35_builtin_mtp = True
            q35_mtp_repo = ""
            q35_mtp_file = ""

        return {
            "scenario_id": "qwen_agent_cn",
            "qwen35_variant": var35,
            "model_repo": q35_repo,
            "model_alias": q35_alias,
            "quant": q35_quant,
            "ctx_size": q_ctx,
            "batch_size": q_batch,
            "ubatch": q_ubatch,
            "enable_vision": vis,
            "mmproj_repo": q35_mm_repo,
            "mmproj_file": q35_mm_file,
            "builtin_mtp": q35_builtin_mtp,
            "spec_type": q_spec_type,
            "mtp_draft_max": q_mtp_max,
            "mtp_model_repo": q35_mtp_repo,
            "mtp_model_file": q35_mtp_file,
            "kv_cache_type": q_kv,
            "sampling_profile": "coding",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": "",
            "lora_file": "",
            "enable_tunnel": False,
        }

    if sid == "qwen4_fast_uncensored":
        vis = (is_pro if enable_vision is None else bool(enable_vision))
        var_clean = str(qwen4_variant or "").strip().lower()
        if var_clean not in {"sc117", "openuncensored", "official", "unbound", "ista_gsq"}:
            if uncensored is False:
                var_clean = "official"
            else:
                var_clean = DEFAULT_QWEN4_VARIANT
        if var_clean == "ista_gsq" and not is_pro:
            # ISTA-DASLab GSQ-RCO relies on a 20.27 GiB Q8_0 / 38.15 GiB BF16 N-gram table,
            # which thrashes Free T4's 12.7 GB RAM; safely fall back to official on Free mode.
            var_clean = "official"

        q_download_patterns: List[str] = []
        if var_clean == "ista_gsq":
            q_repo = DEFAULT_ISTA_GGUF_REPO
            q_alias = "qwen4-35b-a3b-ista"
            q_quant = "GSQ-RCO-IQ3_XXS"
            q_mm_repo = DEFAULT_ISTA_GGUF_REPO
            q_mm_file = "mmproj-Qwen4-35B-A3B-BF16.gguf"
            q_download_patterns = ["*GSQ-RCO-IQ3_XXS*.gguf", "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"]
        elif var_clean == "unbound":
            q_repo = DEFAULT_UNBOUND_GGUF_REPO
            q_alias = "qwen4-35b-a3b-unbound"
            q_quant = "IQ4_XS" if is_pro else "IQ2_M"
            q_mm_repo = DEFAULT_UNBOUND_GGUF_REPO
            q_mm_file = "mmproj-BF16.gguf" if is_pro else "mmproj-Q8_0.gguf"
        elif var_clean == "openuncensored":
            q_repo = DEFAULT_OPENUNCENSORED_GGUF_REPO
            q_alias = "qwen4-35b-a3b-openuncensored"
            q_quant = "IQ3_XXS" if is_pro else "IQ2_XS"
            q_mm_repo = DEFAULT_OPENUNCENSORED_GGUF_REPO
            q_mm_file = "mmproj-OpenUncensored_Qwen4-35B-A3B-Uncensored-f16.gguf"
        elif var_clean == "official":
            q_repo = DEFAULT_MODEL_REPO
            q_alias = "qwen4-35b-a3b"
            q_quant = "UD-IQ3_S" if is_pro else ("UD-IQ2_XXS" if vis else "UD-IQ2_XS")
            q_mm_repo = DEFAULT_MMPROJ_REPO
            q_mm_file = DEFAULT_MMPROJ_FILE
        else:
            var_clean = "sc117"
            q_repo = DEFAULT_SC117_REPO
            q_alias = "qwen4-35b-a3b-sc117"
            q_quant = "UD-Q3_K_XL" if is_pro else "UD-IQ2_XS"
            q_mm_repo = DEFAULT_SC117_REPO
            q_mm_file = "mmproj-BF16.gguf"

        out_cfg: Dict[str, Any] = {
            "scenario_id": "qwen4_fast_uncensored",
            "qwen4_variant": var_clean,
            "model_repo": q_repo,
            "model_alias": q_alias,
            "quant": q_quant,
            "ctx_size": 32768 if is_pro else 16384,
            "enable_vision": vis,
            "mmproj_repo": q_mm_repo,
            "mmproj_file": q_mm_file,
            "mtp_draft_max": 3,
            "mtp_model_repo": "",
            "mtp_model_file": "",
            "kv_cache_type": "q8_0" if is_pro else "k8v4",
            "sampling_profile": "coding" if var_clean == "ista_gsq" else "chat",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": "",
            "lora_file": "",
            "enable_tunnel": False,
        }
        if q_download_patterns:
            out_cfg["download_patterns"] = q_download_patterns
        return out_cfg

    # Default: code_vision_pro (Gemma 4 26B-A4B, 12B QAT 32K, or E4B QAT fast vision)
    g_var = str(gemma_variant or "").strip().lower()
    use_dflash = bool(enable_dflash)
    if g_var == "gemma4_e4b":
        vis_e4b = True if enable_vision is None else bool(enable_vision)
        return {
            "scenario_id": "code_vision_pro",
            "gemma_variant": "gemma4_e4b",
            "enable_dflash": False,
            "model_repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
            "model_alias": "gemma4-e4b-qat",
            "quant": "UD-Q4_K_XL",
            "ctx_size": 65536 if is_pro else 32768,
            "enable_vision": vis_e4b,
            "mmproj_repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
            "mmproj_file": "mmproj-F16.gguf",
            "spec_type": "draft-mtp",
            "mtp_draft_max": 4,
            "mtp_model_repo": DEFAULT_GEMMA4_E4B_QAT_REPO,
            "mtp_model_file": "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf",
            "kv_cache_type": "q8_0",
            "sampling_profile": "coding",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": "",
            "lora_file": "",
            "enable_tunnel": False,
        }
    if g_var == "gemma4_12b":
        vis12 = True if enable_vision is None else bool(enable_vision)
        return {
            "scenario_id": "code_vision_pro",
            "gemma_variant": "gemma4_12b",
            "enable_dflash": use_dflash,
            "model_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
            "model_alias": "gemma4-12b-qat",
            "quant": "UD-Q4_K_XL",
            "ctx_size": 65536 if is_pro else 32768,
            "enable_vision": vis12,
            "mmproj_repo": "unsloth/gemma-4-12B-it-qat-GGUF",
            "mmproj_file": "mmproj-F16.gguf",
            "spec_type": "draft-dflash" if use_dflash else "draft-mtp",
            "mtp_draft_max": 7 if use_dflash else 4,
            "mtp_model_repo": DEFAULT_DFLASH_GEMMA4_12B_REPO if use_dflash else "unsloth/gemma-4-12B-it-qat-GGUF",
            "mtp_model_file": DEFAULT_DFLASH_GEMMA4_12B_FILE if use_dflash else "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
            "kv_cache_type": "q8_0",
            "sampling_profile": "coding",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": "",
            "lora_file": "",
            "enable_tunnel": False,
        }
    vis = True if enable_vision is None else bool(enable_vision)
    use_qat = bool(is_pro or (not vis))
    repo = "unsloth/gemma-4-26B-A4B-it-qat-GGUF" if use_qat else "unsloth/gemma-4-26B-A4B-it-GGUF"
    mtp_file = (
        DEFAULT_DFLASH_GEMMA4_26B_FILE
        if use_dflash
        else (
            ("MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf" if is_pro else "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf")
            if use_qat
            else "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf"
        )
    )
    return {
        "scenario_id": "code_vision_pro",
        "gemma_variant": "gemma4_26b",
        "enable_dflash": use_dflash,
        "model_repo": repo,
        "model_alias": "gemma4-26b-a4b-qat" if use_qat else "gemma4-26b-a4b",
        "quant": "UD-Q4_K_XL" if use_qat else "UD-Q3_K_XL",
        "ctx_size": 32768 if is_pro else 16384,
        "enable_vision": vis,
        "mmproj_repo": repo,
        "mmproj_file": "mmproj-F16.gguf",
        "spec_type": "draft-dflash" if use_dflash else "draft-mtp",
        "mtp_draft_max": 7 if use_dflash else 4,
        "mtp_model_repo": DEFAULT_DFLASH_GEMMA4_26B_REPO if use_dflash else repo,
        "mtp_model_file": mtp_file,
        "kv_cache_type": "q8_0" if is_pro else "k8v4",
        "sampling_profile": "coding",
        "cache_reuse": 256,
        "moe_cache_enabled": False,
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": 0.0,
        "n_parallel": 1,
        "lora_repo": "",
        "lora_file": "",
        "enable_tunnel": False,
    }


def normalize_hf_repo_id(raw: str) -> str:
    """Normalize a HuggingFace URL or `owner/repo` string into a clean validated repo ID."""
    txt = (raw or "").strip()
    if not txt:
        return DEFAULT_MODEL_REPO
    if txt.startswith("http://") or txt.startswith("https://"):
        parsed = urllib.parse.urlparse(txt)
        host = (parsed.hostname or "").lower()
        if host not in {"huggingface.co", "www.huggingface.co", "hf-mirror.com"}:
            raise ValueError("仅支持 huggingface.co 或 hf-mirror.com 模型仓库链接")
        parts = [p for p in parsed.path.strip("/").split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"无法从链接中解析 HuggingFace 仓库 ID: {raw}")
        txt = f"{parts[0]}/{parts[1]}"
    txt = txt.strip("/")
    if not _REPO_ID_RE.match(txt):
        raise ValueError(f"非法的 HuggingFace 仓库格式（应为 owner/repo）: {raw}")
    return txt


def get_preset_by_repo(repo_id: str) -> Optional[Dict[str, Any]]:
    norm = (repo_id or "").strip().lower()
    for p in MODEL_PRESETS:
        if p["repo_id"].lower() == norm:
            return p
    return None


def derive_model_alias(repo_id: str) -> str:
    preset = get_preset_by_repo(repo_id)
    if preset:
        return str(preset["model_alias"])
    name = repo_id.split("/")[-1].strip().lower()
    name = re.sub(r"-gguf$", "", name)
    name = re.sub(r"[^a-z0-9._-]+", "-", name).strip("-")
    return name or "qwen4-35b-a3b"


def resolve_quant_patterns(repo_id: str, quant: str, explicit_patterns: Optional[List[str]] = None) -> List[str]:
    """Return `snapshot_download` allow_patterns for the chosen repo and quant."""
    if explicit_patterns:
        cleaned = [str(p).strip() for p in explicit_patterns if str(p).strip()]
        if cleaned:
            return cleaned
    preset = get_preset_by_repo(repo_id)
    if preset:
        for q in preset.get("quants") or []:
            if q["id"].lower() == quant.lower() and q.get("patterns"):
                return list(q["patterns"])
    q_clean = (quant or "").strip()
    if not q_clean:
        return ["*.gguf"]
    if q_clean.lower().endswith(".gguf"):
        return [q_clean]
    # Covers both subdirectory layout (`UD-IQ2_XXS/*`) and flat root layout (`*AD-IQ2_XXS*.gguf`)
    return [f"{q_clean}/*", f"*{q_clean}*.gguf"]


def parse_gguf_siblings(repo_id: str, filenames: List[str]) -> Dict[str, Any]:
    """Classify a HuggingFace repo's file list into selectable GGUF quants, mmproj, ngram/PLE tables, and standalone MTP heads."""
    mmproj_files: List[str] = []
    mtp_files: List[str] = []
    lora_files: List[str] = []
    ngram_files: List[str] = []
    grouped: Dict[str, Dict[str, Any]] = {}
    safetensors_count = 0

    for fn in filenames:
        if not isinstance(fn, str) or not fn.strip():
            continue
        norm_fn = fn.replace("\\", "/").strip("/")
        low = norm_fn.lower()
        if low.endswith(".safetensors"):
            safetensors_count += 1
            continue
        if not low.endswith(".gguf"):
            continue
        parts = norm_fn.split("/")
        base = parts[-1]
        base_low = base.lower()
        dir_parts_low = [p.lower() for p in parts[:-1]]
        if "comparison" in dir_parts_low:
            continue
        if "mmproj" in base_low:
            mmproj_files.append(norm_fn)
            continue
        if "lora" in base_low or "lora" in dir_parts_low:
            lora_files.append(norm_fn)
            continue
        if (
            "mtp" in dir_parts_low
            or "dspark" in dir_parts_low
            or "dflash" in dir_parts_low
            or base_low.startswith("mtp-")
            or base_low.startswith("dspark-")
            or base_low.startswith("dflash-")
            or base_low.startswith("eagle3-")
            or "-dflash-" in base_low
            or "mtp-only" in base_low
        ):
            mtp_files.append(norm_fn)
            continue
        if "ngram" in dir_parts_low or "engram" in dir_parts_low or "ngram" in base_low or "engram" in base_low:
            ngram_files.append(norm_fn)
            continue

        if len(parts) == 2 and _QUANT_DIR_RE.fullmatch(parts[0]):
            quant_key = parts[0]
            display_label = quant_key
            pattern = f"{quant_key}/*"
        else:
            parent_dir = "/".join(parts[:-1])
            stem = _SHARD_RE.sub("", base)
            if stem.lower().endswith(".gguf"):
                stem = stem[:-5]
            m = _QUANT_EXTRACT_RE.search(stem)
            q_name = m.group(1) if m else stem
            if parent_dir:
                quant_key = f"{parent_dir}/{q_name}"
                display_label = f"{q_name} [{parent_dir}]"
                pattern = f"{parent_dir}/{stem}-*.gguf" if _SHARD_RE.search(base) else norm_fn
            else:
                quant_key = q_name
                display_label = q_name
                pattern = f"{stem}-*.gguf" if _SHARD_RE.search(base) else norm_fn

        slot = grouped.setdefault(
            quant_key,
            {"id": quant_key, "label": display_label, "patterns": [pattern], "files": []},
        )
        slot["files"].append(norm_fn)

    ngram_files.sort(
        key=lambda x: (
            0 if "q8_0" in x.lower() else (1 if ("iq4" in x.lower() or "q4" in x.lower()) else (2 if "bf16" in x.lower() else 3)),
            x,
        )
    )
    preferred_ngram = ngram_files[0] if ngram_files else ""

    quants: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        item = grouped[key]
        files = sorted(item["files"])
        shard_note = f" ({len(files)} 分片)" if len(files) > 1 else ""
        pats = list(item["patterns"])
        if preferred_ngram and preferred_ngram not in pats:
            pats.append(preferred_ngram)
        quants.append({
            "id": item["id"],
            "label": f"{item['label']}{shard_note}",
            "patterns": pats,
            "files": files,
        })

    mmproj_files.sort(
        key=lambda x: (
            0 if ("f16" in x.lower() and "bf16" not in x.lower()) else (1 if "bf16" in x.lower() else 2),
            x,
        )
    )
    mtp_files.sort()
    lora_files.sort()
    chosen_mmproj = mmproj_files[0] if mmproj_files else ""
    model_family = detect_model_family(repo_id)
    is_qwen4 = model_family == "qwen4"
    fallback_mmproj_repo = DEFAULT_MMPROJ_REPO if (not chosen_mmproj and is_qwen4 and "35b" in repo_id.lower()) else ""
    fallback_mmproj_file = DEFAULT_MMPROJ_FILE if fallback_mmproj_repo else ""

    return {
        "repo_id": repo_id,
        "model_alias": derive_model_alias(repo_id),
        "model_family": model_family,
        "is_qwen4": is_qwen4,
        "has_gguf": len(quants) > 0,
        "safetensors_count": safetensors_count,
        "quants": quants,
        "mmproj_files": mmproj_files,
        "mtp_files": mtp_files,
        "lora_files": lora_files,
        "ngram_files": ngram_files,
        "mmproj_repo": repo_id if chosen_mmproj else fallback_mmproj_repo,
        "mmproj_file": chosen_mmproj or fallback_mmproj_file,
        "uses_fallback_mmproj": bool(not chosen_mmproj and fallback_mmproj_repo),
    }


def _httpx_get_with_retry(cli: Any, url: str, *, params: Optional[Dict[str, Any]] = None, delays: tuple[float, ...] = (0.8, 1.8, 3.0)) -> Any:
    """Retry transient TLS EOF / proxy drop errors on HuggingFace Hub API probes."""
    last_exc: Optional[BaseException] = None
    for attempt in range(len(delays) + 1):
        try:
            return cli.get(url, params=params)
        except Exception as exc:
            low = f"{type(exc).__name__}: {exc}".lower()
            is_transient = any(
                tok in low
                for tok in (
                    "unexpected_eof_while_reading",
                    "eof occurred in violation of protocol",
                    "ssleoferror",
                    "sslerror",
                    "readerror",
                    "connecterror",
                    "remoteprotocolerror",
                    "connection reset",
                    "timed out",
                )
            )
            last_exc = exc
            if (not is_transient) or attempt >= len(delays):
                raise
            time.sleep(delays[attempt])
    raise last_exc or RuntimeError(f"GET {url} failed")


def inspect_hf_model_repo(repo_input: str, *, http_proxy: str = "") -> Dict[str, Any]:
    """Inspect a HuggingFace repo via Hub API; suggest GGUF repos if user passed a Safetensors base repo."""
    repo_id = normalize_hf_repo_id(repo_input)
    with create_safe_httpx_client(http_proxy=http_proxy, timeout=20.0, follow_redirects=True) as cli:
        r = _httpx_get_with_retry(cli, f"https://huggingface.co/api/models/{repo_id}")
        if r.status_code == 404:
            raise ValueError(f"HuggingFace 未找到仓库: {repo_id}")
        if r.status_code == 401 or r.status_code == 403:
            raise ValueError(f"仓库 {repo_id} 为私有或受限访问（HTTP {r.status_code}）")
        r.raise_for_status()
        data = r.json()
        siblings = [str(s.get("rfilename") or "") for s in (data.get("siblings") or []) if isinstance(s, dict)]
        parsed = parse_gguf_siblings(repo_id, siblings)
        parsed["downloads"] = int(data.get("downloads") or 0)
        parsed["likes"] = int(data.get("likes") or 0)
        parsed["suggested_gguf_repos"] = []

        if not parsed["has_gguf"]:
            model_tail = repo_id.split("/")[-1]
            suggestions: List[Dict[str, Any]] = []
            # Include matching built-in presets first
            for p in MODEL_PRESETS:
                if (p.get("source_base_repo") or "").lower() == repo_id.lower():
                    suggestions.append({
                        "repo_id": p["repo_id"],
                        "label": p["label"],
                        "downloads": 0,
                        "preset_id": p["id"],
                    })
            seen = {s["repo_id"].lower() for s in suggestions}
            try:
                sr = _httpx_get_with_retry(
                    cli,
                    "https://huggingface.co/api/models",
                    params={"search": model_tail, "limit": 12},
                )
                if sr.status_code == 200:
                    for item in sr.json():
                        if not isinstance(item, dict):
                            continue
                        cid = str(item.get("id") or "")
                        if cid and "gguf" in cid.lower() and cid.lower() not in seen:
                            seen.add(cid.lower())
                            suggestions.append({
                                "repo_id": cid,
                                "label": f"{cid} (下载量: {int(item.get('downloads') or 0)})",
                                "downloads": int(item.get("downloads") or 0),
                            })
            except Exception:
                pass
            parsed["suggested_gguf_repos"] = suggestions[:8]
            parsed["warning"] = (
                f"仓库 {repo_id} 为原始 Safetensors 权重（不含 .gguf 文件），llama.cpp 无法直接加载。"
                "请从下方推荐列表中一键切换至对应的 GGUF 量化仓库。"
            )
        return parsed


_CODEX_COMPACT_INSTRUCTIONS = """You are Codex, an engineering coding agent sharing a workspace with the user until the goal is verified.

# Core Rules
- Use `commentary` for concise progress updates before tool chains; yield a self-contained `final` answer leading with outcomes.
- Format local file links as `[name](/abs/path/name:line)` (wrap paths with spaces in `<>`; never put backticks inside links or links inside backticks).
- Prefer `rg` / `rg --files` for search and `apply_patch` for local edits (do not rewrite files via `cat` or Python). Parallelize read-only tool calls when helpful.
- `apply_patch` format (strict multi-line, never collapse onto one line):
  *** Begin Patch
  *** Update File: <path>
  @@
  -<old line>
  +<new line>
  *** End Patch
- Anti-loop & Windows PowerShell guard: never repeat the same check/command more than twice without new findings—switch strategy or summarize immediately; omit `justification` on `exec_command` unless `sandbox_permissions: "require_escalated"` is set.
- Context & truncation guard: Keep file edits incremental. When creating or editing large files (>150 lines), split into focused `apply_patch` blocks or concise chunks so tool arguments never truncate.
- Respect existing dirty worktree changes; never run destructive git/delete commands without explicit approval.
- When a skill applies (`$SkillName` or clear match), read its `SKILL.md` completely before acting.

# 语言规范
除非用户明确要求其他语言，否则始终使用简体中文（Simplified Chinese）思考、回答与解释。
"""


def build_codex_model_catalog() -> Dict[str, Any]:
    """Build a compact, zero-bloat Codex model-catalog JSON preserving full agent tool contracts."""
    entries = [
        ("gemma4-26b-a4b", "Gemma 4 26B-A4B (Colab Free/Pro)", "Google", 1000, 16384, ["text", "image"], "Colab Studio 主力推荐：Gemma 4 26B-A4B MoE（3.8B 激活 + MTP + 看图，Free T4 16K 紧凑配置）"),
        ("gemma4-26b-a4b-qat", "Gemma 4 26B-A4B QAT (Colab Free/Pro)", "Google", 990, 16384, ["text", "image"], "Gemma 4 26B-A4B 官方 QAT 4-bit 无损版（Free T4 16K 紧凑配置）"),
        ("gemma4-12b-qat", "Gemma 4 12B QAT (Colab 32K Long)", "Google", 980, 32768, ["text", "image"], "Gemma 4 12B QAT 长上下文专精（Free T4 原生 32K + MTP / DFlash）"),
        ("gemma4-e4b-qat", "Gemma 4 E4B QAT (极速看图 + Codex · 32K)", "Google", 979, 32768, ["text", "image"], "Gemma 4 E4B 边缘多模态（Free T4 80–120 tok/s + 看图 + 32K + 官方 MTP）"),
        ("qwen3.5-9b", "Qwen3.5-9B (4-bit 看图 + Codex · 32K)", "Qwen", 978, 32768, ["text", "image"], "Qwen3.5-9B 原生多模态 4-bit 高精度（Free T4 32K + 零显存 ngram-mod 加速）"),
        ("gpt-oss-20b", "GPT-OSS-20B MXFP4 (Colab 32K Logic)", "OpenAI", 978, 32768, ["text"], "GPT-OSS-20B 原生 4-bit MoE（Free T4 32K 全显存逻辑推理，可选 EAGLE-3）"),
        ("inkling-2-mini", "Inkling-2-Mini + DSpark (Agent 新王)", "Thinking Machines", 977, 32768, ["text", "image"], "Inkling-2-Mini 26.4B-A3.4B Looped MoE（SWE-bench 79.2% / MCP-Atlas 82.7%，Free T4 3-bit + DSpark 投机草稿）"),
        ("muse-glimmer-1.5-30b", "Muse Glimmer 1.5 30B (DFlash-2 · 实验)", "Meta", 977, 16384, ["text", "image"], "Meta Muse Glimmer 1.5 30B 稠密编程 Agent（DeepSWE 74.1% · 3:1 滑动窗口 · b13721 + draft-dflash2）"),
        ("muse-glimmer-1.5-30b-uncensored", "Muse Glimmer 1.5 30B 无审查 (AtomicChat · 实验)", "Meta / AtomicChat", 976, 16384, ["text", "image"], "AtomicChat 消融版（0% 拒答 · MMLU 持平 · b13721 + draft-dflash2）"),
        ("minicpm5-15b-a2.5b", "MiniCPM5-15B-A2.5B (无草稿 64–68 / DSpark 代码 70–79 tok/s)", "OpenBMB", 977, 32768, ["text"], "OpenBMB 15B-A2.5B 稀疏 MoE 端侧 Agent（Free T4 默认无草稿对话 64–68 / 代码 64–66 tok/s、首字 ~0.5s；可选 DSpark n=2 代码 70–79 tok/s）"),
        ("lfm2.5-24b-a2b", "LFM2.5-24B-A2B (32K 极速代理)", "Liquid AI", 976, 32768, ["text"], "LFM2.5-24B-A2B（2.45B 极小激活 MoE，Free T4 32K 全显存高频工具调用）"),
        ("ernie-4.5-21b-a3b", "ERNIE-4.5-21B-A3B (65–90 tok/s 中文写作)", "Baidu", 975, 16384, ["text"], "ERNIE-4.5-21B-A3B 原生 4-bit MoE（Free T4 全显存 + N-gram 自投机，预计 65–90 tok/s 中文写作主力）"),
        ("ling-mini-2.0", "Ling-mini-2.0 (实测 125–135 tok/s 极速破百)", "inclusionAI", 974, 16384, ["text"], "Ling-mini-2.0（16B-A1.4B 超低激活，Free T4 6-bit 准无损实测 125–135 tok/s 极速档）"),
        ("qwen3.6-35b-a3b", "Qwen3.6-35B-A3B MTP (Agent 主力)", "Qwen", 975, 16384, ["text", "image"], "Qwen3.6-35B-A3B 官方内置 MTP 版（Terminal-Bench 51.5%，编码与 Agent 首选）"),
        ("qwen3.6-35b-a3b-abliterated", "Qwen3.6-35B-A3B 无审查 (原生 MTP)", "Qwen", 973, 16384, ["text", "image"], "huihui-ai Qwen3.6-35B-A3B 去审查内置 MTP 版（Free T4 16K 全显存）"),
        ("qwen3.5-35b-a3b", "Qwen3.5-35B-A3B MTP (Colab Free/Pro)", "Qwen", 970, 16384, ["text", "image"], "Qwen3.5-35B-A3B 官方内置 MTP 版（Free T4 16K 紧凑配置，编码与中文专精）"),
        ("qwen3.5-35b-a3b-heretic", "Qwen3.5-35B-A3B Heretic-v2 (无审查原生 MTP)", "Qwen", 968, 16384, ["text", "image"], "Qwen3.5-35B-A3B Heretic-v2 原生 MTP 无审查版（Free T4 16K 紧凑配置）"),
        ("qwen3.5-35b-a3b-hauhaucs", "Qwen3.5-35B-A3B HauhauCS (零拒答实验版)", "Qwen", 965, 16384, ["text", "image"], "Qwen3.5-35B-A3B HauhauCS 零拒答版 + 外挂 MTP-ONLY（Free T4 16K 紧凑配置）"),
        ("qwen4-35b-a3b", "Qwen4-35B-A3B (Colab Free/Pro)", "Qwen", 960, 16384, ["text", "image"], "Qwen4-35B-A3B 官方原版（Free T4 16K 紧凑配置）"),
        ("qwen4-35b-a3b-sc117", "Qwen4-35B-A3B SC117 (无审查满速)", "Qwen", 955, 16384, ["text", "image"], "Qwen4-35B-A3B SC117 原位融合无审查版（Free T4 16K 紧凑配置）"),
        ("qwen4-35b-a3b-unbound", "Qwen4-35B-A3B Unbound v2.0 (0.5% 拒答)", "Qwen", 957, 16384, ["text", "image"], "Qwen4-35B-A3B Unbound v2.0 无审查旗舰（0.5% 拒答 + 去 AI 味 + 原生 Strata）"),
        ("qwen4-35b-a3b-ista", "Qwen4-35B-A3B ISTA GSQ-RCO (Pro 高精度)", "Qwen", 956, 32768, ["text", "image"], "ISTA-DASLab GSQ-RCO-IQ3_XXS + ngram-Q8_0（Pro L4/A100 专享高精度原版）"),
        ("qwen4-35b-a3b-openuncensored", "Qwen4-35B-A3B OpenUncensored (短剧)", "Qwen", 950, 16384, ["text", "image"], "Qwen4-35B-A3B OpenUncensored 原位融合版（Free T4 16K 紧凑配置）"),
    ]
    levels = [
        {"effort": "low", "description": "快速响应"},
        {"effort": "medium", "description": "均衡思考（16K 推荐）"},
        {"effort": "high", "description": "深度推理"},
        {"effort": "xhigh", "description": "极限深度推理"},
    ]
    models: List[Dict[str, Any]] = []
    for slug, display_name, vendor, prio, ctx_win, modalities, desc in entries:
        is_32k = ctx_win >= 32768
        models.append({
            "shell_type": "shell_command",
            "visibility": "list",
            "supported_in_api": True,
            "priority": prio,
            "additional_speed_tiers": [],
            "availability_nux": None,
            "upgrade": None,
            "base_instructions": _CODEX_COMPACT_INSTRUCTIONS,
            "model_messages": {"instructions_template": _CODEX_COMPACT_INSTRUCTIONS},
            "supports_reasoning_summaries": True,
            "default_reasoning_summary": "none",
            "support_verbosity": True,
            "default_verbosity": "low",
            "apply_patch_tool_type": "freeform",
            "web_search_tool_type": "text",
            "truncation_policy": {"mode": "tokens", "limit": 6000 if is_32k else 3200},
            "supports_parallel_tool_calls": True,
            "supports_image_detail_original": False,
            "context_window": ctx_win,
            "max_context_window": ctx_win,
            "effective_context_window_percent": 95,
            "experimental_supported_tools": [],
            "input_modalities": modalities,
            "supports_search_tool": False,
            "prefer_websockets": False,
            "service_tiers": [],
            "tool_mode": None,
            "multi_agent_version": "v2",
            "use_responses_lite": False,
            "include_skills_usage_instructions": False,
            "auto_compact_token_limit": 26000 if is_32k else 13800,
            "comp_hash": "3000",
            "reasoning_summary_format": "experimental",
            "minimal_client_version": "0.144.0",
            "slug": slug,
            "display_name": display_name,
            "description": desc,
            "default_reasoning_level": "high" if is_32k else "medium",
            "supported_reasoning_levels": levels,
            "include_plugin_usage_instructions": False,
            "include_apps_usage_instructions": False,
            "node_repl_auto_review_required": False,
            "node_repl_disabled": False,
            "max_output_tokens": 8192 if is_32k else 6144,
            "name": display_name,
            "vendor": vendor,
            "quota_tier": "free",
            "foreign_proxy_required": False,
            "is_official": True,
            "source": "guest_free_only",
        })
    return {"models": models}

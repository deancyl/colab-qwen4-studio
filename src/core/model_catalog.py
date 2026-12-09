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
import urllib.parse
from typing import Any, Dict, List, Optional

try:
    from .storage_utils import create_safe_httpx_client
except (ImportError, ValueError):
    from core.storage_utils import create_safe_httpx_client  # type: ignore

DEFAULT_MODEL_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MMPROJ_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_MMPROJ_FILE = "mmproj-F16.gguf"
DEFAULT_MTP_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
DEFAULT_LORA_REPO = "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF"
DEFAULT_SCENARIO_ID = "code_vision_pro"


def detect_model_family(repo_id: str) -> str:
    """Detect model architecture family from HuggingFace repo ID for optimal MTP & sampling rules."""
    low = (repo_id or "").strip().lower()
    if "qwen4" in low or "qwen-4" in low:
        return "qwen4"
    if "gemma-4" in low or "gemma4" in low:
        return "gemma4"
    if "qwen3.5" in low or "qwen-3.5" in low or "qwen3_5" in low:
        return "qwen3.5"
    return "generic"


EXTERNAL_MTP_PRESETS: List[Dict[str, str]] = [
    {
        "id": "",
        "repo": "",
        "file": "",
        "label": "自动匹配 / 模型内置 MTP 层（默认）",
    },
    {
        "id": "gemma4-26b-mtp-q4",
        "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "file": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
        "label": "Gemma 4 26B-A4B 官方 MTP Q4_0（235 MiB · Free T4 推荐 · +62% 提速）",
    },
    {
        "id": "gemma4-26b-mtp-q8",
        "repo": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "file": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf",
        "label": "Gemma 4 26B-A4B 官方 MTP Q8_0（430 MiB · Pro 推荐）",
    },
    {
        "id": "gemma4-12b-mtp-q8",
        "repo": "unsloth/gemma-4-12B-it-qat-GGUF",
        "file": "MTP/mtp-gemma-4-12B-it-Q8_0.gguf",
        "label": "Gemma 4 12B 官方 MTP Q8_0（433 MiB · 实测 3.1x 提速）",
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
]

LORA_PRESETS: List[Dict[str, str]] = [
    {
        "id": "",
        "repo": "",
        "file": "",
        "label": "不加载 LoRA 补丁（保持底座原样）",
    },
    {
        "id": "heretic-v2-lora",
        "repo": DEFAULT_LORA_REPO,
        "file": "lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf",
        "label": "Heretic-v2 无审查 LoRA（199 MiB · 强推叠加官方 UD-IQ2_XXS，免下 21GB 巨表！）",
    },
]

_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_EXTRACT_RE = re.compile(
    r"((?:UD|AD|GSQ-RCO|IQ|Q)[-_]?[A-Za-z0-9_]+(?:_(?:XXS|XS|S|M|L|XL|K_S|K_M|K_L|K_XL|NL|0|1))?)$",
    re.IGNORECASE,
)
_QUANT_DIR_RE = re.compile(
    r"^(?:(?:UD|AD|GSQ-RCO|IQ|Q)[-_]?[A-Za-z0-9_]+|BF16|F16|F32|FP16|FP8|MXFP4|NVFP4)$",
    re.IGNORECASE,
)

MODEL_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "unsloth-qwen4-35b-a3b",
        "label": "Qwen4-35B-A3B 官方原版 (Unsloth Dynamic GGUF)",
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "model_alias": "qwen4-35b-a3b",
        "default_quant_free": "UD-IQ2_XXS",
        "default_quant_pro": "UD-IQ3_XXS",
        "quants": [
            {"id": "UD-IQ2_XXS", "label": "UD-IQ2_XXS (~11GB VRAM · Free T4 首选)", "patterns": ["UD-IQ2_XXS/*"]},
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (~16GB VRAM · Pro L4 推荐)", "patterns": ["UD-IQ3_XXS/*"]},
            {"id": "UD-Q2_K_XL", "label": "UD-Q2_K_XL", "patterns": ["UD-Q2_K_XL/*"]},
            {"id": "UD-Q3_K_XL", "label": "UD-Q3_K_XL", "patterns": ["UD-Q3_K_XL/*"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (~23GB · Pro L4 动态 MoE 缓存 / A100 推荐)", "patterns": ["UD-Q4_K_XL/*"]},
            {"id": "Q4_K_M", "label": "Q4_K_M (A100/H100 推荐)", "patterns": ["*Q4_K_M*"]},
        ],
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "is_qwen4": True,
        "notes": "官方原版 Qwen4-35B-A3B，自带多模态 mmproj-F16.gguf。",
    },
    {
        "id": "atomicchat-qwen4-uncensored",
        "label": "Qwen4-35B-A3B-Uncensored (OpenUncensored · AtomicChat GGUF)",
        "repo_id": "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        "source_base_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored",
        "model_alias": "qwen4-35b-a3b-uncensored",
        "default_quant_free": "AD-IQ2_XXS",
        "default_quant_pro": "AD-IQ3_S",
        "quants": [
            {
                "id": "AD-IQ2_XXS",
                "label": "AD-IQ2_XXS (Free T4 16GB 首选)",
                "patterns": ["*AD-IQ2_XXS*.gguf"],
            },
            {
                "id": "AD-IQ2_XS",
                "label": "AD-IQ2_XS (T4/L4 均衡)",
                "patterns": ["*AD-IQ2_XS*.gguf"],
            },
            {
                "id": "AD-IQ3_S",
                "label": "AD-IQ3_S (Pro L4 24GB 推荐)",
                "patterns": ["*AD-IQ3_S*.gguf"],
            },
            {
                "id": "AD-IQ4_XS",
                "label": "AD-IQ4_XS (高显存推荐)",
                "patterns": ["*AD-IQ4_XS*.gguf"],
            },
            {
                "id": "AD-Q4_K_M",
                "label": "AD-Q4_K_M (A100/H100 推荐)",
                "patterns": ["*AD-Q4_K_M*.gguf"],
            },
        ],
        "mmproj_repo": "unsloth/Qwen4-35B-A3B-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "is_qwen4": True,
        "notes": "源自 OpenUncensored/Qwen4-35B-A3B-Uncensored 的 GGUF 量化版，自动复用官方 mmproj-F16.gguf 支持视觉。",
    },
    {
        "id": "heretic-qwen4-uncensored",
        "label": "Qwen4-35B-A3B-Uncensored Heretic v2 (OS-Software GGUF)",
        "repo_id": "OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v2-GGUF",
        "source_base_repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored",
        "model_alias": "qwen4-35b-a3b-heretic",
        "default_quant_free": "GSQ-RCO-IQ2_S",
        "default_quant_pro": "GSQ-RCO-IQ3_XXS",
        "quants": [
            {
                "id": "GSQ-RCO-IQ2_S",
                "label": "GSQ-RCO-IQ2_S (Free T4 推荐)",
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
        "notes": "Heretic v2 去审查版本 GGUF，注意其 20.3 GiB Q8 N-gram 表超出 Free 12.7 GB 内存，T4 强烈建议改用官方 UD-IQ2_XXS 叠加 199 MiB Heretic LoRA。",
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
        "default_mtp_file_free": "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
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
        "label": "Qwen3.5-35B-A3B MoE (Unsloth GGUF · 3-bit 全显存 · SWE-bench 69.2%)",
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "model_alias": "qwen3.5-35b-a3b",
        "family": "qwen3.5",
        "is_qwen4": False,
        "default_quant_free": "UD-IQ3_XXS",
        "default_quant_pro": "UD-IQ4_XS",
        "default_mtp_draft_max": 0,
        "quants": [
            {"id": "UD-IQ3_XXS", "label": "UD-IQ3_XXS (12.18 GiB · Free T4 全显存+视觉推荐)", "patterns": ["*UD-IQ3_XXS*.gguf"]},
            {"id": "UD-IQ3_S", "label": "UD-IQ3_S (12.65 GiB · Free T4 高精度)", "patterns": ["*UD-IQ3_S*.gguf"]},
            {"id": "UD-IQ4_XS", "label": "UD-IQ4_XS (16.29 GiB · Pro L4 推荐)", "patterns": ["*UD-IQ4_XS*.gguf"]},
            {"id": "UD-Q4_K_XL", "label": "UD-Q4_K_XL (20.71 GiB · Pro/A100 推荐)", "patterns": ["*UD-Q4_K_XL*.gguf"]},
        ],
        "mmproj_repo": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "mmproj_file": "mmproj-F16.gguf",
        "notes": "无 Qwen4 的 20B N-gram 内存黑洞，Free T4 可用 3-bit 全显存运行 + 原生视觉，中文与 Codex/Claude Code Agent 工具调用极稳。",
    },
]

SCENARIO_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "code_vision_pro",
        "badge": "推荐",
        "icon": "🥇",
        "title": "写代码 + 看图全能",
        "subtitle": "Gemma 4 26B-A4B · 3.5~4bit 全显存 + 官方 MTP",
        "speed_hint": "80–120 tok/s · 内存仅 ~2 GB",
        "desc": "Free T4 综合天花板：开看图用 UD-Q3_K_XL（12.0G），关看图自动升官方 QAT 4-bit 无损版（13.3G）。",
        "default_vision": True,
        "supports_vision": True,
        "supports_uncensored": False,
    },
    {
        "id": "long_code_doc",
        "badge": "长上下文",
        "icon": "⚡",
        "title": "超长工程 / 读图文档最稳",
        "subtitle": "Gemma 4 12B QAT · 32K 上下文 + 3.1x MTP",
        "speed_hint": "70–95+ tok/s · 仅占一半显存",
        "desc": "权重仅 6.26G + 163MB 视觉，轻松贴整套源码与高分辨率文档图表，绝不爆显存。",
        "default_vision": True,
        "supports_vision": True,
        "supports_uncensored": False,
    },
    {
        "id": "qwen_agent_cn",
        "badge": "Agent 专精",
        "icon": "🛠️",
        "title": "中文 / Codex & Claude 专精",
        "subtitle": "Qwen3.5-35B-A3B · 3-bit 全显存 + 原生视觉",
        "speed_hint": "55–75 tok/s · SWE-bench 69.2%",
        "desc": "无 Qwen4 20B 大表爆内存问题，保留 Qwen 系顶尖中文理解与编码 Agent 工具调用稳定性。",
        "default_vision": True,
        "supports_vision": True,
        "supports_uncensored": False,
    },
    {
        "id": "qwen4_fast_uncensored",
        "badge": "支持无审查",
        "icon": "🔓",
        "title": "Qwen4 极速 / 无审查模式",
        "subtitle": "Qwen4 官方 UD-IQ2_XXS + 可选 199MB LoRA",
        "speed_hint": "75–110 tok/s · 避开 32GB 大表坑",
        "desc": "锁定官方小表底座与内置 MTP；勾选「解除内容审查」自动挂载 199MB Heretic-v2 LoRA。",
        "default_vision": False,
        "supports_vision": True,
        "supports_uncensored": True,
    },
]


def resolve_scenario_deploy_config(
    scenario_id: str,
    *,
    mode: str = "free",
    enable_vision: Optional[bool] = None,
    uncensored: bool = False,
) -> Dict[str, Any]:
    """Resolve a user-facing 1-click scenario card into an exact, validated deploy parameter dict."""
    sid = (scenario_id or DEFAULT_SCENARIO_ID).strip().lower()
    is_pro = (mode or "free").strip().lower() == "pro"

    if sid == "long_code_doc":
        vis = True if enable_vision is None else bool(enable_vision)
        return {
            "scenario_id": "long_code_doc",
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
        vis = True if enable_vision is None else bool(enable_vision)
        return {
            "scenario_id": "qwen_agent_cn",
            "model_repo": "unsloth/Qwen3.5-35B-A3B-GGUF",
            "model_alias": "qwen3.5-35b-a3b",
            "quant": "UD-IQ4_XS" if is_pro else "UD-IQ3_XXS",
            "ctx_size": 32768 if is_pro else 16384,
            "enable_vision": vis,
            "mmproj_repo": "unsloth/Qwen3.5-35B-A3B-GGUF",
            "mmproj_file": "mmproj-F16.gguf",
            "mtp_draft_max": 0,
            "mtp_model_repo": "",
            "mtp_model_file": "",
            "kv_cache_type": "q8_0" if is_pro else "q4_0",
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
        return {
            "scenario_id": "qwen4_fast_uncensored",
            "model_repo": DEFAULT_MODEL_REPO,
            "model_alias": "qwen4-35b-a3b",
            "quant": "UD-IQ3_XXS" if is_pro else "UD-IQ2_XXS",
            "ctx_size": 32768 if is_pro else 16384,
            "enable_vision": vis,
            "mmproj_repo": DEFAULT_MMPROJ_REPO,
            "mmproj_file": DEFAULT_MMPROJ_FILE,
            "mtp_draft_max": 3,
            "mtp_model_repo": "",
            "mtp_model_file": "",
            "kv_cache_type": "q8_0" if is_pro else "q4_0",
            "sampling_profile": "chat",
            "cache_reuse": 256,
            "moe_cache_enabled": False,
            "moe_cache_mib": 0,
            "moe_cache_cpu_share": 0.0,
            "n_parallel": 1,
            "lora_repo": DEFAULT_LORA_REPO if uncensored else "",
            "lora_file": "lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf" if uncensored else "",
            "enable_tunnel": False,
        }

    # Default: code_vision_pro (Gemma 4 26B-A4B)
    vis = True if enable_vision is None else bool(enable_vision)
    use_qat = bool(is_pro or (not vis))
    repo = "unsloth/gemma-4-26B-A4B-it-qat-GGUF" if use_qat else "unsloth/gemma-4-26B-A4B-it-GGUF"
    return {
        "scenario_id": "code_vision_pro",
        "model_repo": repo,
        "model_alias": "gemma4-26b-a4b-qat" if use_qat else "gemma4-26b-a4b",
        "quant": "UD-Q4_K_XL" if use_qat else "UD-Q3_K_XL",
        "ctx_size": 32768 if is_pro else 16384,
        "enable_vision": vis,
        "mmproj_repo": repo,
        "mmproj_file": "mmproj-F16.gguf",
        "mtp_draft_max": 4,
        "mtp_model_repo": repo,
        "mtp_model_file": "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf" if is_pro else "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",
        "kv_cache_type": "q8_0" if is_pro else "q4_0",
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
    """Classify a HuggingFace repo's file list into selectable GGUF quants, mmproj, and standalone MTP heads."""
    mmproj_files: List[str] = []
    mtp_files: List[str] = []
    lora_files: List[str] = []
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
        if "mmproj" in base_low:
            mmproj_files.append(norm_fn)
            continue
        if "lora" in base_low or "lora" in dir_parts_low:
            lora_files.append(norm_fn)
            continue
        if "mtp" in dir_parts_low or base_low.startswith("mtp-"):
            mtp_files.append(norm_fn)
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
                pattern = f"{parent_dir}/*{q_name}*.gguf" if _SHARD_RE.search(base) else norm_fn
            else:
                quant_key = q_name
                display_label = q_name
                pattern = f"*{q_name}*.gguf" if _SHARD_RE.search(base) else norm_fn

        slot = grouped.setdefault(
            quant_key,
            {"id": quant_key, "label": display_label, "patterns": [pattern], "files": []},
        )
        slot["files"].append(norm_fn)

    quants: List[Dict[str, Any]] = []
    for key in sorted(grouped.keys()):
        item = grouped[key]
        files = sorted(item["files"])
        shard_note = f" ({len(files)} 分片)" if len(files) > 1 else ""
        quants.append({
            "id": item["id"],
            "label": f"{item['label']}{shard_note}",
            "patterns": item["patterns"],
            "files": files,
        })

    mmproj_files.sort(key=lambda x: (0 if "f16" in x.lower() else 1, x))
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
        "mmproj_repo": repo_id if chosen_mmproj else fallback_mmproj_repo,
        "mmproj_file": chosen_mmproj or fallback_mmproj_file,
        "uses_fallback_mmproj": bool(not chosen_mmproj and fallback_mmproj_repo),
    }


def inspect_hf_model_repo(repo_input: str, *, http_proxy: str = "") -> Dict[str, Any]:
    """Inspect a HuggingFace repo via Hub API; suggest GGUF repos if user passed a Safetensors base repo."""
    repo_id = normalize_hf_repo_id(repo_input)
    with create_safe_httpx_client(http_proxy=http_proxy, timeout=20.0, follow_redirects=True) as cli:
        r = cli.get(f"https://huggingface.co/api/models/{repo_id}")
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
                sr = cli.get(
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

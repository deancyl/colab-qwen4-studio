"""Targeted regression tests for v0.2.14 Batch 1 config P0/P1/P2 fixes."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.core.model_catalog import (
    DEFAULT_MUSE_GLIMMER_PRO_REPO,
    EXTERNAL_MTP_PRESETS,
    LORA_PRESETS,
    MODEL_PRESETS,
    SCENARIO_PRESETS,
    build_codex_model_catalog,
    get_preset_by_repo,
    is_compatible_external_mtp,
    resolve_scenario_deploy_config,
)
from src.core.remote_qwen4_worker import build_remote_worker_script
from src.core.runtime_manager import RuntimeManager


def _load_worker_helpers() -> dict:
    import ast

    src = build_remote_worker_script({"model_repo": "unsloth/gemma-4-12B-it-qat-GGUF", "model_alias": "test"})
    tree = ast.parse(src)
    keep = []
    for node in tree.body:
        if isinstance(node, ast.If):
            continue
        if isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "CFG" for t in node.targets):
                continue
        keep.append(node)
    ns: dict = {"CFG": {}}
    exec(compile(ast.Module(body=keep, type_ignores=[]), "<worker>", "exec"), ns)
    return ns


class TestV0214ConfigFixes(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.rm = RuntimeManager(adapter=None, data_dir=Path(self._tmp.name), cfg={})
        self.accounts = [
            {"account": "free-1", "tier": "free"},
            {"account": "pro-1", "tier": "pro"},
        ]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pro_heretic_mmproj_file_is_exact(self) -> None:
        expected = "Qwen3.5-35B-A3B-uncensored-heretic-mmproj-BF16.gguf"
        preset = next(p for p in MODEL_PRESETS if p["id"] == "qwen35-35b-a3b-heretic-pro")
        self.assertEqual(preset["mmproj_file"], expected)
        resolved = resolve_scenario_deploy_config(
            "qwen_agent_cn", mode="pro", qwen35_variant="heretic", enable_vision=True
        )
        self.assertEqual(resolved["mmproj_file"], expected)

    def test_heretic_i1_missing_quant_removed(self) -> None:
        preset = next(p for p in MODEL_PRESETS if p["id"] == "qwen35-35b-a3b-heretic")
        quant_ids = [q["id"] for q in preset["quants"]]
        self.assertNotIn("i1-IQ2_M", quant_ids)
        self.assertIn("i1-Q2_K", quant_ids)

    def test_heretic_v2_lora_path_updated(self) -> None:
        lora = next(x for x in LORA_PRESETS if x["id"] == "heretic-v2-lora")
        self.assertEqual(lora["file"], "v2/lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-LoRA.gguf")

    def test_muse_glimmer_pro_mtp_repo_resolves_to_unsloth(self) -> None:
        mg_ids = {
            "unsloth-muse-glimmer-15-30b",
            "bartowski-muse-glimmer-15-30b",
            "atomicchat-muse-glimmer-15-30b",
            "atomicchat-muse-glimmer-15-30b-uncensored",
        }
        for pid in mg_ids:
            preset = next(p for p in MODEL_PRESETS if p["id"] == pid)
            self.assertEqual(preset.get("default_mtp_repo_pro"), DEFAULT_MUSE_GLIMMER_PRO_REPO, msg=pid)

        # Custom/direct Pro deploy without explicit mtp_model_repo must resolve to unsloth repo
        plan = self.rm.validate_deploy_request(
            {
                "mode": "pro",
                "account": "pro-1",
                "model_repo": "bartowski/Muse-Glimmer-1.5-30B-GGUF",
                "quant": "IQ4_XS",
                "mtp_draft_max": 7,
            },
            accounts=self.accounts,
        )
        self.assertEqual(plan["mtp_model_file"], "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")
        self.assertEqual(plan["mtp_model_repo"], DEFAULT_MUSE_GLIMMER_PRO_REPO)

    def test_eagle3_cross_family_mtp_rejected(self) -> None:
        eagle_file = "eagle3-gpt-oss-20b-Q8_0.gguf"
        self.assertTrue(is_compatible_external_mtp("ggml-org/gpt-oss-20b-GGUF", "gpt_oss", eagle_file))
        self.assertFalse(is_compatible_external_mtp("unsloth/gemma-4-12B-it-qat-GGUF", "gemma4", eagle_file))
        self.assertFalse(is_compatible_external_mtp("unsloth/Qwen3.5-35B-A3B-MTP-GGUF", "qwen3.5", eagle_file))
        self.assertFalse(is_compatible_external_mtp("unsloth/Qwen4-35B-A3B-GGUF", "qwen4", eagle_file))

        # Also rejected through RuntimeManager.validate_deploy_request()
        plan = self.rm.validate_deploy_request(
            {
                "mode": "free",
                "account": "free-1",
                "model_repo": "unsloth/LFM2.5-24B-A2B-GGUF",
                "mtp_model_file": eagle_file,
            },
            accounts=self.accounts,
        )
        self.assertEqual(plan["mtp_model_file"], "")

    def test_long_code_doc_copy_and_codex_catalog_ctx_match(self) -> None:
        sc = next(s for s in SCENARIO_PRESETS if s["id"] == "long_code_doc")
        self.assertNotIn("ngram-simple", sc["desc"])
        self.assertIn("ngram-mod", sc["desc"])

        catalog = build_codex_model_catalog()["models"]
        by_slug = {m["slug"]: m for m in catalog}
        # Free T4 default ctx: muse-glimmer=16384; inkling-2-mini=32768 (matches Free+vision/Pro)
        self.assertEqual(by_slug["muse-glimmer-1.5-30b"]["context_window"], 16384)
        self.assertEqual(by_slug["muse-glimmer-1.5-30b-uncensored"]["context_window"], 16384)
        self.assertEqual(by_slug["inkling-2-mini"]["context_window"], 32768)

    def test_build_custom_strata_run_config_standalone_defaults(self) -> None:
        wns = _load_worker_helpers()
        build_cfg = wns["_build_custom_strata_run_config"]
        strata_dir = Path(self._tmp.name) / "strata"
        _, cfg = build_cfg(
            strata_home=str(strata_dir),
            exe_path="/opt/strata/strata",
            pack_path="/models/test.strata",
            ple_path="/models/ple.gguf",
            mtp_path="",
            vision_path="",
            tokenizer_dir="/models/tok",
            model_alias="qwen4-standalone",
            ctx_size=16384,
            kv_cache_type="k8v4",
            strata_mtp_spec=3,
            api_key="k1",
        )
        self.assertEqual(cfg.get("parallel"), 1)
        self.assertIn("--ple-io", cfg["args"])
        ple_idx = cfg["args"].index("--ple-io")
        self.assertEqual(cfg["args"][ple_idx + 1], "mmap")
        self.assertIn("--spec", cfg["args"])
        spec_idx = cfg["args"].index("--spec")
        self.assertGreaterEqual(int(cfg["args"][spec_idx + 1]), 2)


if __name__ == "__main__":
    unittest.main()

import unittest
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
HTML_PATH = BASE_DIR / "src" / "static" / "index.html"
JS_PATH = BASE_DIR / "src" / "static" / "app.js"
CSS_PATH = BASE_DIR / "src" / "static" / "styles.css"


class TestWebuiUxFixesV0214(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = HTML_PATH.read_text(encoding="utf-8-sig")
        cls.js = JS_PATH.read_text(encoding="utf-8-sig")
        cls.css = CSS_PATH.read_text(encoding="utf-8-sig")

    def test_pro_gpu_selector_outside_advanced_drawer(self):
        adv_pos = self.html.find('id="drawer-advanced"')
        gpu_pos = self.html.find('id="wrap-deploy-gpu"')
        self.assertGreater(adv_pos, 0)
        self.assertGreater(gpu_pos, 0)
        self.assertLess(
            gpu_pos,
            adv_pos,
            "#wrap-deploy-gpu must appear inside #panel-colab-deploy before #drawer-advanced",
        )

    def test_bootstrap_includes_gemma4_e4b_and_qwen35_9b(self):
        self.assertIn("gemma-4-e4b", self.js)
        self.assertIn('"gemma4_e4b"', self.js)
        self.assertIn('"unsloth/gemma-4-e4b-it-qat-gguf"', self.js)
        self.assertIn("qwen3.5-9b", self.js)
        self.assertIn('"qwen35_9b"', self.js)
        self.assertIn('"unsloth/qwen3.5-9b-gguf"', self.js)

    def test_toast_deduplicated_and_capped(self):
        start = self.js.find("function toast(")
        end = self.js.find("async function apiJson(", start)
        self.assertGreater(start, 0)
        body = self.js[start:end]
        # Must cap/remove older toasts or deduplicate identical messages
        self.assertTrue(
            "children.length" in body or "toast" in body and "remove()" in body and ("slice" in body or "while" in body),
            "toast() should deduplicate identical messages and cap max visible toasts",
        )

    def test_inline_svg_favicon_present(self):
        self.assertIn('rel="icon"', self.html)
        self.assertIn("data:image/svg+xml", self.html)

    def test_gateway_no_raw_markdown_backticks(self):
        gw_start = self.html.find('id="tab-gateway"')
        gw_end = self.html.find('</section>', gw_start)
        gw_html = self.html[gw_start:gw_end]
        self.assertNotIn("`/v1/responses`", gw_html)
        self.assertNotIn("`/v1/messages`", gw_html)
        self.assertNotIn("`/api/version`", gw_html)

    def test_gateway_and_agent_model_badges_have_dynamic_ids(self):
        self.assertIn('id="gw-model-badge"', self.html)
        self.assertIn('id="agent-model-code"', self.html)
        sync_start = self.js.find("function syncDynamicModelLabels()")
        sync_end = self.js.find("function toast(", sync_start)
        sync_body = self.js[sync_start:sync_end]
        self.assertIn("gw-model-badge", sync_body)
        self.assertIn("agent-model-code", sync_body)

    def test_variant_persistence_on_change(self):
        q4_idx = self.js.find('input[name="qwen4-variant"]')
        q35_idx = self.js.find('input[name="qwen35-variant"]')
        # Check listener block near bindEvents persists default_qwen4_variant & default_qwen35_variant
        self.assertIn("default_qwen4_variant", self.js[self.js.find("function bindEvents()"):])
        self.assertIn("default_qwen35_variant", self.js[self.js.find("function bindEvents()"):])
        self.assertIn("active_scenario", self.js[self.js.find("function bindEvents()"):])

    def test_summary_bar_gates_vision_capability(self):
        sum_start = self.js.find("function updateScenarioSummaryUI()")
        sum_end = self.js.find("function renderScenarioCards()", sum_start)
        sum_body = self.js[sum_start:sum_end]
        self.assertIn('visOn ? "看图" : "支持看图(未开启)"', sum_body)

    def test_endpoint_cards_three_columns_and_sticky_deploy_bar(self):
        self.assertIn("repeat(3, 1fr)", self.css)
        self.assertIn("sticky-deploy-bar", self.html)
        self.assertIn(".sticky-deploy-bar", self.css)
        self.assertIn("white-space: nowrap", self.css)

    def test_idle_telemetry_reflects_active_selection(self):
        self.assertIn("待部署（左侧已选：", self.js)

    def test_no_ngram_simple_copy_in_html(self):
        self.assertNotIn("ngram-simple", self.html)


if __name__ == "__main__":
    unittest.main()

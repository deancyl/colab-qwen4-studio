(() => {
  "use strict";

  const state = {
    activeTab: "chat",
    runtimeMode: "free",
    config: {
      port: 18795,
      openai_base_url: "http://127.0.0.1:18795/v1",
      ollama_base_url: "http://127.0.0.1:18795",
      gateway_api_key: "",
      system_presets: [],
    },
    accounts: [],
    accountsLoaded: false,
    runtime: null,
    chats: [],
    activeChatId: null,
    pendingImages: [],
    pendingDocs: [],
    parsedDocs: [],
    driveSelected: new Map(),
    driveFiles: [],
    modelPresets: [],
    scenarioPresets: [],
    activeScenario: "",
    qwen4Variant: "sc117",
    qwen35Variant: "qwen36_official",
    gemmaVariant: "gemma4_26b",
    longDocVariant: "ling_mini_20",
    strataPackTier: "auto",
    qwen4EngramPrecision: "default",
    externalMtpPresets: [],
    loraPresets: [],
    benchmarks: [],
    benchmarkRunning: false,
    inspectedRepo: null,
    driveStatus: null,
    chatAbort: null,
    agentTools: [],
    agentRunning: false,
    agentAbort: null,
    agentRunId: null,
    logSeq: 0,
    logMode: "plain",
    intentionalShutdown: false,
    logPaused: false,
    logEntries: [],
    loginFlowId: "",
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const _MODEL_DISPLAY_MAP = {
    "gemma4-26b-a4b": "Gemma 4 26B-A4B",
    "gemma4-26b-a4b-qat": "Gemma 4 26B-A4B QAT",
    "gemma4-12b-qat": "Gemma 4 12B QAT",
    "qwen3.5-35b-a3b": "Qwen3.5-35B-A3B",
    "qwen4-35b-a3b": "Qwen4-35B-A3B",
    "qwen4-35b-a3b-unbound": "Qwen4 Unbound v2.0",
    "qwen4-35b-a3b-sc117": "Qwen4-35B-A3B (SC117 无审查)",
    "qwen4-35b-a3b-openuncensored": "Qwen4-35B-A3B (OpenUncensored)",
    "qwen4-35b-a3b-atomicchat": "Qwen4-35B-A3B (AtomicChat)",
    "qwen4-35b-a3b-uncensored": "Qwen4-35B-A3B-Uncensored",
    "qwen4-35b-a3b-heretic": "Qwen4-35B-A3B-Heretic",
  };

  function formatModelDisplayName(rawModelId) {
    const id = String(rawModelId || "").trim();
    if (!id) return "云端大模型";
    const key = id.toLowerCase();
    return _MODEL_DISPLAY_MAP[key] || id;
  }

  function getActiveModelId() {
    if (state.runtime && (state.runtime.ready || (state.runtime.stage && state.runtime.stage !== "idle")) && state.runtime.model) {
      return String(state.runtime.model).trim();
    }
    const repoVal = ($("#deploy-model-repo")?.value || "").trim();
    if (repoVal) {
      const preset = (state.modelPresets || []).find((p) => p.repo_id.toLowerCase() === repoVal.toLowerCase());
      if (preset && preset.model_alias) return preset.model_alias;
      const tail = repoVal.split("/").pop() || "";
      const clean = tail.replace(/-gguf$/i, "").trim();
      if (clean) return clean;
    }
    return String(state.runtime?.model || state.config?.direct_model || "gemma4-26b-a4b").trim();
  }

  function getActiveModelDisplayName() {
    return formatModelDisplayName(getActiveModelId());
  }

  function syncDynamicModelLabels() {
    const activeId = getActiveModelId();
    const emptyH2 = $("#chat-empty-title");
    if (emptyH2) {
      emptyH2.textContent = `开始与 ${getActiveModelDisplayName()} 对话`;
    }
    const gwBadge = $("#gw-model-badge");
    if (gwBadge) {
      gwBadge.textContent = `模型: ${activeId} / ${activeId}-agent`;
    }
    const agentCode = $("#agent-model-code");
    if (agentCode) {
      agentCode.textContent = `${activeId}-agent`;
    }
    if (state.activeTab === "gateway") {
      renderSnippets();
    }
  }

  function toast(msg) {
    const host = $("#toast-container");
    if (!host) return;
    const text = String(msg || "");
    for (const old of Array.from(host.children)) {
      if (old.textContent === text) old.remove();
    }
    while (host.children.length >= 2) {
      host.firstElementChild?.remove();
    }
    const node = document.createElement("div");
    node.className = "toast";
    node.textContent = text;
    host.appendChild(node);
    setTimeout(() => node.remove(), 3200);
  }

  async function apiJson(url, opts = {}) {
    const resp = await fetch(url, opts);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const detail = typeof data.detail === "string" ? data.detail : (data.error || `HTTP ${resp.status}`);
      throw new Error(detail);
    }
    return data;
  }

  async function copyText(text, label = "已复制") {
    try {
      await navigator.clipboard.writeText(text);
      toast(label);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      toast(label);
    }
  }

  // ==================== Native Dialog Light-Dismiss Fallback & Confirm ====================
  function initDialogPolyfillFallback() {
    if (!("closedBy" in HTMLDialogElement.prototype)) {
      const isOutside = (e, dialog) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      for (const dialog of $$('dialog[closedby="any"]')) {
        let pressedOutside = false;
        dialog.addEventListener("pointerdown", (e) => {
          pressedOutside = isOutside(e, dialog);
        });
        dialog.addEventListener("pointerup", (e) => {
          if (pressedOutside && isOutside(e, dialog)) dialog.close("");
          pressedOutside = false;
        });
      }
    }
  }

  function confirmAction(title, bodyText) {
    return new Promise((resolve) => {
      const dlg = $("#confirm-dialog");
      $("#confirm-dialog-title").textContent = title;
      $("#confirm-dialog-body").textContent = bodyText;
      const onClose = () => {
        const chosen = dlg.returnValue;
        dlg.returnValue = "";
        dlg.removeEventListener("close", onClose);
        resolve(chosen === "confirm");
      };
      dlg.addEventListener("close", onClose);
      dlg.showModal();
    });
  }

  // ==================== Safe Markdown & <think> Rendering (Zero Unsanitized innerHTML) ====================
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function renderInlineSafe(container, rawLine) {
    // Convert **bold** and `code` cleanly; use native Sanitizer API if available, otherwise pure DOM nodes.
    const tokens = [];
    const regex = /(\*\*[^*]+\*\*|`[^`]+`)/g;
    let lastIdx = 0;
    let match;
    while ((match = regex.exec(rawLine)) !== null) {
      if (match.index > lastIdx) tokens.push({ type: "text", val: rawLine.slice(lastIdx, match.index) });
      const tok = match[0];
      if (tok.startsWith("**") && tok.endsWith("**")) {
        tokens.push({ type: "strong", val: tok.slice(2, -2) });
      } else if (tok.startsWith("`") && tok.endsWith("`")) {
        tokens.push({ type: "code", val: tok.slice(1, -1) });
      }
      lastIdx = regex.lastIndex;
    }
    if (lastIdx < rawLine.length) tokens.push({ type: "text", val: rawLine.slice(lastIdx) });

    if ("setHTML" in Element.prototype) {
      try {
        const html = tokens
          .map((t) => {
            if (t.type === "strong") return `<strong>${escapeHtml(t.val)}</strong>`;
            if (t.type === "code") return `<code class="inline-code">${escapeHtml(t.val)}</code>`;
            return escapeHtml(t.val);
          })
          .join("");
        container.setHTML(html, { sanitizer: { elements: ["strong", "code"], attributes: ["class"] } });
        return;
      } catch {
        // Fall back to pure DOM construction if browser implements an older Sanitizer signature
        container.replaceChildren();
      }
    }

    for (const t of tokens) {
      if (t.type === "strong") {
        const el = document.createElement("strong");
        el.textContent = t.val;
        container.appendChild(el);
      } else if (t.type === "code") {
        const el = document.createElement("code");
        el.className = "inline-code";
        el.textContent = t.val;
        container.appendChild(el);
      } else {
        container.appendChild(document.createTextNode(t.val));
      }
    }
  }

  function renderMarkdownBlocks(rootEl, text) {
    const lines = String(text || "").split("\n");
    let i = 0;
    const isTableSep = (ln) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(ln || "");
    const splitRow = (ln) => {
      let s = String(ln || "").trim();
      if (s.startsWith("|")) s = s.slice(1);
      if (s.endsWith("|")) s = s.slice(0, -1);
      return s.split("|").map((c) => c.trim());
    };
    while (i < lines.length) {
      const ln = lines[i];
      const trimmed = ln.trim();
      if (!trimmed) {
        i += 1;
        continue;
      }
      if (/^([-*_])\1{2,}$/.test(trimmed)) {
        const hr = document.createElement("hr");
        hr.className = "md-hr";
        rootEl.appendChild(hr);
        i += 1;
        continue;
      }
      const hMatch = /^(#{1,4})\s+(.+)$/.exec(trimmed);
      if (hMatch) {
        const lvl = Math.min(4, hMatch[1].length);
        const h = document.createElement(`h${lvl + 1}`);
        h.className = `md-heading md-h${lvl}`;
        renderInlineSafe(h, hMatch[2]);
        rootEl.appendChild(h);
        i += 1;
        continue;
      }
      if (trimmed.includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1])) {
        const headers = splitRow(ln);
        i += 2;
        const bodyRows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
          bodyRows.push(splitRow(lines[i]));
          i += 1;
        }
        const wrap = document.createElement("div");
        wrap.className = "md-table-wrap";
        const tbl = document.createElement("table");
        tbl.className = "md-table";
        const thead = document.createElement("thead");
        const htr = document.createElement("tr");
        for (const hc of headers) {
          const th = document.createElement("th");
          renderInlineSafe(th, hc);
          htr.appendChild(th);
        }
        thead.appendChild(htr);
        tbl.appendChild(thead);
        const tbody = document.createElement("tbody");
        for (const rcells of bodyRows) {
          const tr = document.createElement("tr");
          for (let c = 0; c < headers.length; c += 1) {
            const td = document.createElement("td");
            renderInlineSafe(td, rcells[c] || "");
            tr.appendChild(td);
          }
          tbody.appendChild(tr);
        }
        tbl.appendChild(tbody);
        wrap.appendChild(tbl);
        rootEl.appendChild(wrap);
        continue;
      }
      if (trimmed.startsWith("> ")) {
        const bq = document.createElement("blockquote");
        bq.className = "md-quote";
        const qLines = [];
        while (i < lines.length && lines[i].trim().startsWith("> ")) {
          qLines.push(lines[i].trim().slice(2));
          i += 1;
        }
        qLines.forEach((ql, idx) => {
          const sp = document.createElement("span");
          renderInlineSafe(sp, ql);
          bq.appendChild(sp);
          if (idx < qLines.length - 1) bq.appendChild(document.createElement("br"));
        });
        rootEl.appendChild(bq);
        continue;
      }
      if (/^[-*+]\s+/.test(trimmed)) {
        const ul = document.createElement("ul");
        ul.className = "md-list";
        while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
          const li = document.createElement("li");
          renderInlineSafe(li, lines[i].trim().replace(/^[-*+]\s+/, ""));
          ul.appendChild(li);
          i += 1;
        }
        rootEl.appendChild(ul);
        continue;
      }
      if (/^\d+\.\s+/.test(trimmed)) {
        const ol = document.createElement("ol");
        ol.className = "md-list";
        while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
          const li = document.createElement("li");
          renderInlineSafe(li, lines[i].trim().replace(/^\d+\.\s+/, ""));
          ol.appendChild(li);
          i += 1;
        }
        rootEl.appendChild(ol);
        continue;
      }
      const pLines = [];
      while (
        i < lines.length
        && lines[i].trim()
        && !/^([-*_])\1{2,}$/.test(lines[i].trim())
        && !/^(#{1,4})\s+/.test(lines[i].trim())
        && !/^[-*+]\s+/.test(lines[i].trim())
        && !/^\d+\.\s+/.test(lines[i].trim())
        && !lines[i].trim().startsWith("> ")
        && !(lines[i].includes("|") && i + 1 < lines.length && isTableSep(lines[i + 1]))
      ) {
        pLines.push(lines[i]);
        i += 1;
      }
      const p = document.createElement("div");
      p.style.marginBottom = "6px";
      pLines.forEach((pl, idx) => {
        const span = document.createElement("span");
        renderInlineSafe(span, pl);
        p.appendChild(span);
        if (idx < pLines.length - 1) p.appendChild(document.createElement("br"));
      });
      rootEl.appendChild(p);
    }
  }

  function renderMarkdownInto(rootEl, rawText, extraReasoning = "") {
    rootEl.replaceChildren();
    let text = String(rawText || "");
    const thinkChunks = [];
    if (extraReasoning) thinkChunks.push(extraReasoning);

    const thinkRe = /<think>([\s\S]*?)(?:<\/think>|$)/g;
    text = text.replace(thinkRe, (_m, inner) => {
      if (inner && inner.trim()) thinkChunks.push(inner.trim());
      return "";
    }).trim();

    if (thinkChunks.length > 0) {
      const details = document.createElement("details");
      details.className = "think-box";
      const sum = document.createElement("summary");
      sum.textContent = `💭 思考过程（${thinkChunks.join("\n").length} 字，点击展开）`;
      const body = document.createElement("div");
      body.className = "think-body";
      body.textContent = thinkChunks.join("\n\n");
      details.append(sum, body);
      rootEl.appendChild(details);
    }

    if (!text) return;
    const parts = text.split(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g);
    for (let i = 0; i < parts.length; i += 3) {
      const normalText = parts[i] || "";
      if (normalText.trim()) {
        renderMarkdownBlocks(rootEl, normalText);
      }
      if (i + 2 < parts.length) {
        const lang = parts[i + 1] || "code";
        const codeBody = parts[i + 2] || "";
        const wrap = document.createElement("div");
        wrap.className = "code-block-wrap";
        const head = document.createElement("div");
        head.className = "code-block-head";
        const lbl = document.createElement("span");
        lbl.textContent = lang;
        const cpBtn = document.createElement("button");
        cpBtn.type = "button";
        cpBtn.className = "btn btn-ghost btn-xs";
        cpBtn.textContent = "复制代码";
        cpBtn.addEventListener("click", () => copyText(codeBody, "代码已复制"));
        head.append(lbl, cpBtn);
        const pre = document.createElement("pre");
        const code = document.createElement("code");
        code.textContent = codeBody;
        pre.appendChild(code);
        wrap.append(head, pre);
        rootEl.appendChild(wrap);
      }
    }
  }

  // ==================== Tabs ====================
  function switchTab(tabName) {
    state.activeTab = tabName;
    for (const btn of $$(".tab-btn")) {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    }
    for (const panel of $$(".tab-panel")) {
      const active = panel.id === `tab-${tabName}`;
      panel.hidden = !active;
      panel.classList.toggle("active", active);
    }
    if (tabName === "agent") {
      refreshSandboxFiles();
      refreshParsedDocs();
    }
    if (tabName === "gateway") renderSnippets();
  }

  // ==================== Runtime & Telemetry ====================
  function setRuntimeModeUI(mode) {
    state.runtimeMode = mode;
    for (const btn of $$(".mode-btn")) {
      btn.classList.toggle("active", btn.dataset.mode === mode);
    }
    const isDirect = mode === "direct";
    $("#panel-colab-deploy").hidden = isDirect;
    $("#panel-direct-connect").hidden = !isDirect;

    if (!isDirect) {
      const isPro = mode === "pro";
      $("#colab-panel-title").textContent = isPro
        ? "1. 选择 Pro 高配场景（完事 / 闲置自动止费）"
        : "1. 选择 Free T4 场景（全自动匹配最优模型与加速参数）";
      const costBadge = $("#colab-cost-badge");
      costBadge.textContent = isPro ? "Pro 付费模式 · 消耗 CCU" : "零费用模式 · 绝不触碰 Pro";
      costBadge.className = `badge ${isPro ? "badge-pro" : "badge-free"}`;

      const gpuWrap = $("#wrap-deploy-gpu");
      if (gpuWrap) gpuWrap.hidden = !isPro;
      const gpuSel = $("#deploy-gpu");
      gpuSel.replaceChildren();
      const gpuOpts = isPro
        ? [
            ["L4", "L4 (24GB VRAM · 推荐)"],
            ["T4", "T4 (16GB VRAM)"],
            ["A100", "A100 (40/80GB · 高 CCU)"],
            ["H100", "H100 (80GB · 极高 CCU)"],
          ]
        : [["T4", "T4 (16GB VRAM · Free 锁定)"]];
      for (const [val, label] of gpuOpts) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = label;
        gpuSel.appendChild(opt);
      }
      const savedCtx = isPro
        ? Number(state.config.default_ctx_pro || 16384)
        : Number(state.config.default_ctx_free || 16384);
      const savedVision = isPro
        ? (state.config.default_enable_vision_pro !== undefined ? Boolean(state.config.default_enable_vision_pro) : true)
        : Boolean(state.config.default_enable_vision_free);
      $("#deploy-ctx").value = String(savedCtx);
      $("#deploy-vision").checked = savedVision;
      if ($("#simple-vision-toggle")) $("#simple-vision-toggle").checked = savedVision;
      $("#wrap-high-mem").hidden = !isPro;
      $("#wrap-pro-idle").hidden = !isPro;
      if ($("#wrap-pro-beta")) $("#wrap-pro-beta").hidden = !isPro;
      if (!isPro) {
        if ($("#deploy-pro-engine")) $("#deploy-pro-engine").value = "llama.cpp";
        if ($("#deploy-pro-ssh-tunnel")) $("#deploy-pro-ssh-tunnel").checked = false;
      }
      if ($("#wrap-n-parallel")) $("#wrap-n-parallel").hidden = !isPro;
      if (!isPro && $("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
      if (state.activeScenario) {
        applyScenarioCard(state.activeScenario, { silent: true, preserveSwitches: true });
      } else {
        syncQuantDefaultForMode();
        syncV004ControlsUI();
      }
      renderAccountList();
      if (state.runtime && !state.runtime.ready && (!state.runtime.stage || state.runtime.stage === "idle")) {
        updateRuntimeUI(state.runtime);
      }
    }
  }

  function populateExternalMtpOptions(repoMtpFiles = [], repoId = "", preferredFile = "") {
    const sel = $("#deploy-mtp-external");
    if (!sel) return;
    const prevVal = preferredFile !== undefined && preferredFile !== null ? String(preferredFile) : sel.value;
    sel.replaceChildren();
    const seen = new Set();
    const baseList = Array.isArray(state.externalMtpPresets) && state.externalMtpPresets.length > 0
      ? state.externalMtpPresets
      : [{ id: "", repo: "", file: "", label: "模型内置 MTP 层（默认 · 免额外下载）" }];
    // Always keep empty/default first option at top
    const firstEmpty = baseList.find((item) => !String(item.file || ""));
    const defOpt = document.createElement("option");
    defOpt.value = "";
    defOpt.textContent = firstEmpty?.label || "自动匹配 / 模型内置 MTP 层（默认）";
    defOpt.dataset.repo = "";
    sel.appendChild(defOpt);
    seen.add("");
    // Prefer same-repo MTP entries FIRST so dataset.repo strictly binds to the active model repo
    if (Array.isArray(repoMtpFiles) && repoId) {
      for (const rf of repoMtpFiles) {
        const f = String(rf || "");
        if (!f || seen.has(f)) continue;
        seen.add(f);
        const presetLabel = baseList.find((x) => String(x.file || "") === f && String(x.repo || "").toLowerCase() === repoId.toLowerCase())?.label;
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = presetLabel || `当前仓库外挂 MTP：${f}`;
        opt.dataset.repo = repoId;
        sel.appendChild(opt);
      }
    }
    for (const item of baseList) {
      const f = String(item.file || "");
      if (seen.has(f)) continue;
      seen.add(f);
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = item.label || f;
      opt.dataset.repo = String(item.repo || "");
      sel.appendChild(opt);
    }
    if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    } else {
      sel.value = "";
    }
  }

  function populateLoraOptions(repoLoraFiles = [], repoId = "", preferredFile = "") {
    const sel = $("#deploy-lora");
    if (!sel) return;
    const prevVal = preferredFile !== undefined && preferredFile !== null ? String(preferredFile) : sel.value;
    sel.replaceChildren();
    const seen = new Set();
    const baseList = Array.isArray(state.loraPresets) && state.loraPresets.length > 0
      ? state.loraPresets
      : [{ id: "", repo: "", file: "", label: "不加载 LoRA 补丁（保持底座原样）" }];
    for (const item of baseList) {
      const f = String(item.file || "");
      if (seen.has(f)) continue;
      seen.add(f);
      const opt = document.createElement("option");
      opt.value = f;
      opt.textContent = item.label || f;
      opt.dataset.repo = String(item.repo || "");
      sel.appendChild(opt);
    }
    if (Array.isArray(repoLoraFiles) && repoId) {
      for (const rf of repoLoraFiles) {
        const f = String(rf || "");
        if (!f || seen.has(f)) continue;
        seen.add(f);
        const opt = document.createElement("option");
        opt.value = f;
        opt.textContent = `当前仓库 LoRA：${f}`;
        opt.dataset.repo = repoId;
        sel.appendChild(opt);
      }
    }
    if (prevVal && Array.from(sel.options).some((o) => o.value === prevVal)) {
      sel.value = prevVal;
    } else {
      sel.value = "";
    }
  }

  function syncV004ControlsUI() {
    const isPro = state.runtimeMode === "pro";
    const moeOn = Boolean($("#deploy-moe-cache")?.checked);
    const moeBox = $("#moe-cache-options");
    if (moeBox) moeBox.hidden = !moeOn;
    const moeTip = $("#moe-cache-tip");
    if (moeTip) {
      const qVal = String($("#deploy-quant")?.value || "").toUpperCase();
      const is2BitQuant = /(?:^|[-_/])(?:UD-|GSQ-|RCO-)?I?Q2/.test(qVal);
      if (is2BitQuant) {
        moeTip.className = "notice-box notice-warn full-span";
        moeTip.textContent = "⚠️ 当前为 2-bit 轻量化档位（本体 ~11–12 GiB），本身即可全量常驻 16GB T4 显存！强行启用 -cmoe 反而会把专家踢回内存导致速度暴跌至个位数 tok/s（留 0 自动预算时后端将智能跳过 -cmoe）。动态缓存仅建议用于 4-bit (UD-Q4_K_XL) 等超显存档位。";
      } else if (isPro) {
        moeTip.className = "notice-box full-span";
        moeTip.textContent = "Pro L4 (24GB + 53GB High-RAM) 推荐搭配 UD-Q4_K_XL：自动估算 ~16 GiB 热点专家常驻显存，剩余常驻内存（开启后将自动关闭 MTP 以防总线争抢；A100/H100 ≥36GB 自动跳过 -cmoe）。";
      } else {
        moeTip.className = "notice-box notice-warn full-span";
        moeTip.textContent = "🧪 Free T4 实验模式：通过 -cmoe --moe-cache-mib + O_DIRECT 在 16GB 显存运行 4-bit 权重（开启后自动关闭 MTP 防内存总线争抢掉速）；建议部署后用右侧「⚡ 一键测速」横向对比。";
      }
    }
    const visOn = Boolean($("#deploy-vision")?.checked);
    const crHint = $("#cache-reuse-hint");
    if (crHint) {
      crHint.textContent = visOn
        ? "当前已勾选视觉：llama-server 多模态模式会自动跳过 --cache-reuse。"
        : "纯文本模式生效：多轮/编码续聊自动复用已计算前缀缓存。";
    }
    const npHint = $("#n-parallel-hint");
    if (npHint) {
      const ctx = Math.max(2048, Number($("#deploy-ctx")?.value || 16384));
      const np = Math.max(1, Number($("#deploy-n-parallel")?.value || 1));
      npHint.textContent = `单槽可用上下文 ≈ ${Math.floor(ctx / np).toLocaleString()} tokens（总上下文 ${ctx.toLocaleString()} ÷ ${np}）`;
    }
    const loraHint = $("#lora-hint");
    if (loraHint) {
      const loraVal = ($("#deploy-lora")?.value || "").trim();
      if (loraVal) {
        loraHint.textContent = "⚠️ 实测警告：llama.cpp 3D MoE 动态挂 --lora 会使解码降速约 80%（96 → 19 tok/s），仅建议用于临时调强试水；日常全速无审查请直接选择 SC117 或 OpenUncensored 融合仓。";
      } else {
        loraHint.textContent = "推荐保持不加载 LoRA（零掉速）；需要无审查请直接选场景 4 的 SC117 或 OpenUncensored 原位融合满速版。";
      }
    }
    const repoLow = ($("#deploy-model-repo")?.value || "").trim().toLowerCase();
    const isHereticBig = repoLow.includes("heretic-v2-gguf") || repoLow.includes("os-software/qwen4");
    const hereticBanner = $("#heretic-bigtable-banner");
    if (hereticBanner) {
      hereticBanner.hidden = isPro || !isHereticBig;
    }
    const freeWarn = $("#free-ram-warning");
    if (freeWarn) {
      const isQwen4Repo = repoLow.includes("qwen4") || repoLow.includes("qwen-4");
      freeWarn.hidden = isPro || !(isQwen4Repo && visOn);
    }
    if ($("#simple-vision-toggle")) {
      $("#simple-vision-toggle").checked = visOn;
    }
    const wrapQ4 = $("#wrap-qwen4-variant");
    if (wrapQ4) {
      wrapQ4.hidden = state.activeScenario !== "qwen4_fast_uncensored";
    }
    const activeQ4Var = getSelectedQwen4Variant();
    const istaChip = $("#chip-qwen4-var-ista-gsq");
    if (istaChip) {
      istaChip.hidden = !isPro;
    }
    if (!isPro && activeQ4Var === "ista_gsq") {
      setSelectedQwen4Variant("unbound");
    }
    const effQ4Var = getSelectedQwen4Variant();
    for (const radio of $$('input[name="qwen4-variant"]')) {
      radio.checked = radio.value === effQ4Var;
    }
    const wrapLongDoc = $("#wrap-long-doc-variant");
    if (wrapLongDoc) {
      wrapLongDoc.hidden = state.activeScenario !== "long_code_doc";
    }
    const wrapGemma = $("#wrap-gemma-variant");
    if (wrapGemma) {
      wrapGemma.hidden = state.activeScenario !== "code_vision_pro";
    }
    const activeGemmaVar = getSelectedGemmaVariant();
    for (const radio of $$('input[name="gemma-variant"]')) {
      radio.checked = radio.value === activeGemmaVar;
    }
    const activeLongDocVar = getSelectedLongDocVariant();
    for (const radio of $$('input[name="long-doc-variant"]')) {
      radio.checked = radio.value === activeLongDocVar;
    }
    const wrapQ35 = $("#wrap-qwen35-variant");
    if (wrapQ35) {
      wrapQ35.hidden = state.activeScenario !== "qwen_agent_cn";
    }
    const activeQ35Var = getSelectedQwen35Variant();
    for (const radio of $$('input[name="qwen35-variant"]')) {
      radio.checked = radio.value === activeQ35Var;
    }
    const wrapEagle3 = $("#wrap-gpt-oss-eagle3");
    if (wrapEagle3) {
      wrapEagle3.hidden = !(state.activeScenario === "qwen_agent_cn" && activeQ35Var === "gpt_oss_20b");
    }
    const wrapMc5Dspark = $("#wrap-minicpm5-dspark");
    if (wrapMc5Dspark) {
      wrapMc5Dspark.hidden = !(state.activeScenario === "qwen_agent_cn" && activeQ35Var === "minicpm5_15b");
    }
    const wrapDflash = $("#wrap-gemma-dflash");
    if (wrapDflash) {
      const gVarNow = getSelectedGemmaVariant();
      wrapDflash.hidden = !(state.activeScenario === "code_vision_pro" && (gVarNow === "gemma4_26b" || gVarNow === "gemma4_12b"));
    }
    const visToggleEl = $("#simple-vision-toggle");
    if (visToggleEl) {
      const disableVis = state.activeScenario === "long_code_doc"
        || (state.activeScenario === "qwen_agent_cn" && ["gpt_oss_20b", "lfm25_24b", "minicpm5_15b"].includes(activeQ35Var));
      visToggleEl.disabled = disableVis;
      if (disableVis) visToggleEl.checked = false;
    }
    const visNote = $("#simple-vision-note");
    if (visNote) {
      if (state.activeScenario === "code_vision_pro") {
        if (activeGemmaVar === "gemma4_12b") {
          visNote.textContent = "（32K 超长文档与读图最稳）";
        } else if (!isPro) {
          visNote.textContent = visOn ? "（支持发图/截屏，速度稳定）" : "（纯文本模式，质量自动升至最高）";
        } else {
          visNote.textContent = visOn ? "（支持看图）" : "";
        }
      } else if (state.activeScenario === "long_code_doc") {
        visNote.textContent = activeLongDocVar === "ernie45_21b"
          ? "（ERNIE-4.5-21B 为纯文本对话/写作模型）"
          : "（Ling-mini-2.0 为纯文本极速对话/写作模型）";
      } else if (state.activeScenario === "qwen_agent_cn") {
        if (activeQ35Var === "lfm25_24b") {
          visNote.textContent = "（LFM2.5-24B 为纯文本 32K 工具调用模型）";
        } else if (activeQ35Var === "gpt_oss_20b") {
          visNote.textContent = "（GPT-OSS-20B 为纯文本 32K 逻辑推理模型）";
        } else if (activeQ35Var === "minicpm5_15b") {
          visNote.textContent = "（MiniCPM5-15B 为纯文本 32K 工具调用模型）";
        } else if (!isPro && activeQ35Var === "inkling2_mini") {
          visNote.textContent = visOn ? "（支持看图 · 自动切轻量档 + 32K）" : "（纯文本 3-bit 高精度 + DSpark 草稿）";
        } else if (!isPro) {
          visNote.textContent = visOn ? "（支持看图，速度略降）" : "（纯文本更流畅）";
        } else {
          visNote.textContent = visOn ? "（支持看图）" : "";
        }
      } else {
        visNote.textContent = visOn ? "（支持看图）" : "";
      }
    }
    const wrapTier = $("#wrap-strata-pack-tier");
    if (wrapTier) {
      const showTier = state.activeScenario === "qwen4_fast_uncensored"
        && activeQ4Var === "official"
        && (isPro ? ($("#deploy-pro-engine")?.value === "strata") : Boolean($("#qwen4-strata-toggle")?.checked));
      wrapTier.hidden = !showTier;
    }
    updateScenarioSummaryUI();
  }

  function updateScenarioSummaryUI() {
    const bar = $("#scenario-live-summary");
    if (!bar) return;
    const isPro = state.runtimeMode === "pro";
    const repoVal = ($("#deploy-model-repo")?.value || "").trim();
    const preset = state.modelPresets.find((p) => p.repo_id.toLowerCase() === repoVal.toLowerCase());
    const modelName = preset ? preset.model_alias : (repoVal || "未选择模型");
    const ctx = Number($("#deploy-ctx")?.value || 16384);
    const visOn = Boolean($("#deploy-vision")?.checked);
    const gpuLabel = isPro ? `Pro ${$("#deploy-gpu")?.value || "L4"}` : "Free T4";
    const isQwen4RepoNow = repoVal.toLowerCase().includes("qwen4") || repoVal.toLowerCase().includes("qwen-4");
    const wantStrata = isPro
      ? ($("#deploy-pro-engine")?.value === "strata" && isQwen4RepoNow)
      : (state.activeScenario === "qwen4_fast_uncensored" && Boolean($("#qwen4-strata-toggle")?.checked));
    const packTier = ($("#qwen4-strata-pack-tier")?.value || state.strataPackTier || "auto").toLowerCase();
    const engramPrec = ($("#qwen4-engram-precision")?.value || state.qwen4EngramPrecision || "default").toLowerCase();

    let cfgTitle = modelName;
    let estQuality = "★★★★☆";
    let estSpeed = isPro ? "65–110 tok/s" : "35–50 tok/s";
    let capSummary = "";
    let extraHint = "";

    const visCap = visOn ? "看图" : "支持看图(未开启)";
    if (state.activeScenario === "code_vision_pro") {
      const gVar = getSelectedGemmaVariant();
      const dflashOn = Boolean($("#toggle-gemma-dflash")?.checked) && (gVar === "gemma4_26b" || gVar === "gemma4_12b");
      if (gVar === "gemma4_e4b") {
        cfgTitle = "Gemma 4 E4B QAT（极速看图 + 32K）";
        estQuality = "★★★★☆（4B 级多模态 + 官方 MTP）";
        estSpeed = isPro ? "110–170 tok/s" : "80–120 tok/s";
        capSummary = `${visCap} + 32K长文 + Codex调工具 + 百速多模态`;
      } else if (gVar === "gemma4_12b") {
        cfgTitle = dflashOn ? "Gemma 4 12B QAT（32K · DFlash 实验）" : "Gemma 4 12B QAT（32K 超长文档/读图）";
        estQuality = "★★★★☆（32K 长文+读图极稳）";
        estSpeed = dflashOn ? (isPro ? "75–130 tok/s（DFlash）" : "预计 45–75 tok/s（DFlash A/B）") : (isPro ? "45–80 tok/s" : "25–35 tok/s");
        capSummary = `${visCap} + 32K长文 + Codex写文件 + 深度思考`;
      } else {
        cfgTitle = dflashOn ? "Gemma 4 26B-A4B（DFlash 实验）" : "Gemma 4 26B-A4B（全能编码与看图）";
        estQuality = visOn && !isPro ? "★★★★★（均衡全能）" : "★★★★★（最高精度）";
        estSpeed = dflashOn ? (isPro ? "90–150 tok/s（DFlash）" : "待实机 A/B 测速（DFlash）") : (isPro ? "65–110 tok/s" : "35–50 tok/s");
        capSummary = `${visCap} + Codex写文件 + 深度思考`;
      }
    } else if (state.activeScenario === "long_code_doc") {
      const ldVar = getSelectedLongDocVariant();
      if (ldVar === "ernie45_21b") {
        cfgTitle = "ERNIE-4.5-21B-A3B（4-bit 中文写作）";
        estQuality = "★★★★☆（原生中文写作 · 非 Agent 写文件）";
        estSpeed = isPro ? "100–150 tok/s" : "65–90 tok/s";
        capSummary = "中文写作/对话 + 深度思考（纯文本 · 不写文件）";
      } else {
        cfgTitle = "Ling-mini-2.0（6-bit 极限破百）";
        estQuality = "★★★☆☆（1.4B 激活 · 纯对话/写作）";
        estSpeed = isPro ? "140–200 tok/s" : "实测 125–135 tok/s";
        capSummary = "极速纯对话/写作（纯文本 · 不写文件）";
      }
    } else if (state.activeScenario === "qwen_agent_cn") {
      const q35 = getSelectedQwen35Variant();
      if (q35 === "lfm25_24b") {
        cfgTitle = "LFM2.5-24B-A2B（32K 高速调工具 · ngram-mod）";
        estQuality = "★★★★☆（Prefill 830–955 t/s · 32K 工具调用）";
        estSpeed = isPro ? "90–140 tok/s" : "实测 66–70 tok/s";
        capSummary = "Codex调工具 + 32K长文 + ngram-mod（纯文本）";
      } else if (q35 === "qwen35_9b") {
        cfgTitle = "Qwen3.5-9B（4-bit 看图 + Codex · 32K）";
        estQuality = "★★★★☆（4-bit 高精度不降智 + ngram-mod）";
        estSpeed = isPro ? "80–135 tok/s" : "50–85 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 32K长文 + ngram-mod`;
      } else if (q35 === "gpt_oss_20b") {
        const eagleOn = Boolean($("#toggle-gpt-oss-eagle3")?.checked);
        cfgTitle = eagleOn ? "GPT-OSS-20B（32K · EAGLE-3 A/B）" : "GPT-OSS-20B（32K · 纯 4-bit 稳态）";
        estQuality = "★★★★☆（原生 4-bit 逻辑推理）";
        estSpeed = eagleOn ? "待实机 A/B 测速" : (isPro ? "70–115 tok/s" : "35–50 tok/s");
        capSummary = "Codex调工具 + 32K长文 + 强逻辑思考（纯文本）";
      } else if (q35 === "muse_glimmer_15") {
        cfgTitle = "Muse Glimmer 1.5 30B 官方版（DFlash-2 · b13721）";
        estQuality = "★★★★★（DeepSWE 74.1% · 3-bit / 可选 AtomicChat RCO-10650M）";
        estSpeed = isPro ? "预计 30–45 tok/s（L4 · n=15）" : "RCO 峰值 11.6 GiB · DFlash-2 代码 +25%–65%（长思考波动）";
        capSummary = "Codex写文件 + 看图(2-bit) + DFlash-2 + b13721";
      } else if (q35 === "muse_glimmer_15_uncensored") {
        cfgTitle = "Muse Glimmer 1.5 30B 无审查（AtomicChat · 0% 拒答 · b13721）";
        estQuality = "★★★★★（0% 拒答 · 可选 RCO-10650M Top-1 89.95%）";
        estSpeed = isPro ? "预计 30–45 tok/s（L4 · n=15）" : "RCO 峰值 11.6 GiB · DFlash-2 代码 +25%–65%（长思考/对话波动）";
        capSummary = "Codex写文件 + 看图(2-bit) + 无审查0% + DFlash-2 + b13721";
      } else if (q35 === "minicpm5_15b") {
        const mc5DsparkOn = Boolean($("#toggle-minicpm5-dspark")?.checked);
        cfgTitle = mc5DsparkOn ? "MiniCPM5-15B-A2.5B（32K · DSpark n=2）" : "MiniCPM5-15B-A2.5B（32K · 无草稿稳态）";
        estQuality = "★★★★☆（15B-A2.5B MoE · 原生工具调用）";
        estSpeed = isPro
          ? "预计 90–140 tok/s（L4）"
          : (mc5DsparkOn ? "实测代码 70–79 / 对话 39–48 tok/s（首请求预热 ~64–70s）" : "实测对话 64–68 / 代码 64–66 tok/s（无草稿 · 首字 ~0.5s）");
        capSummary = mc5DsparkOn ? "Codex写文件 + 32K长文 + DSpark n=2（代码加速 · 纯文本）" : "Codex写文件 + 32K长文 + 无草稿低延迟（纯文本）";
      } else if (q35 === "inkling2_mini") {
        cfgTitle = "Inkling-2-Mini（3-bit + DSpark）";
        estQuality = "★★★★★（SWE 79.2% · 工具 82.7%）";
        estSpeed = isPro ? "60–100 tok/s" : "实测 32–35 tok/s（DSpark 62%）";
        capSummary = `Codex写文件 + ${visCap} + 高智力推理`;
      } else if (q35 === "qwen36_official") {
        cfgTitle = "Qwen3.6 官方原版（Agent 新主力）";
        estQuality = "★★★★★（终端编码 +11% · 工具调用最强）";
        estSpeed = isPro ? "75–120 tok/s" : "45–60 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 深度思考`;
      } else if (q35 === "qwen36_abliterated") {
        cfgTitle = "Qwen3.6 无审查版";
        estQuality = "★★★★☆（低拒答 · 原生加速）";
        estSpeed = isPro ? "75–120 tok/s" : "45–60 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 无审查`;
      } else if (q35 === "heretic") {
        cfgTitle = "Qwen3.5 Heretic-v2 无审查";
        estQuality = "★★★★☆（拒答 14%）";
        estSpeed = isPro ? "85–135 tok/s" : "实测 60–67 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 无审查`;
      } else if (q35 === "hauhaucs") {
        cfgTitle = "Qwen3.5 HauhauCS 零拒答";
        estQuality = "★★★★☆（零拒答 0/465）";
        estSpeed = isPro ? "70–110 tok/s" : "35–48 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 零拒答`;
      } else {
        cfgTitle = "Qwen3.5 官方原版";
        estQuality = "★★★★★（中文与编程稳）";
        estSpeed = isPro ? "85–135 tok/s" : "50–65 tok/s";
        capSummary = `Codex写文件 + ${visCap} + 深度思考`;
      }
    } else if (state.activeScenario === "qwen4_fast_uncensored") {
      const q4 = getSelectedQwen4Variant();
      if (q4 === "unbound") {
        cfgTitle = "Qwen4 Unbound v2.0 无审查";
        estQuality = "★★★★★（拒答 0.5% · 相对 Stock Qwen4 BFCL +7pp）";
        estSpeed = isPro ? "70–120 tok/s" : (wantStrata ? "实测 29–39 tok/s（极速引擎）" : "实测对话 28–29 / 代码 44–47 tok/s");
        capSummary = `无审查0.5% + ${visCap} + 自由创作/对话 + 深度思考`;
      } else if (q4 === "openuncensored") {
        cfgTitle = "Qwen4 OpenUncensored 短剧版";
        estQuality = "★★★★☆（中文直答拒答 12%）";
        estSpeed = isPro ? "70–120 tok/s" : "35–45 tok/s";
        capSummary = `短剧/低拒答 + ${visCap} + 中文直答创作`;
        extraHint = "短剧建议在聊天栏选「快速直答」";
      } else if (q4 === "ista_gsq" && isPro) {
        cfgTitle = "Qwen4 ISTA 高精度原版（Pro 专享）";
        estQuality = "★★★★★（100.2% 基准恢复 · 省 3G 显存）";
        estSpeed = "75–125 tok/s";
        capSummary = `Pro专享 + ${visCap} + Codex写文件 + 32K长文`;
      } else if (q4 === "official") {
        const isV3 = wantStrata && (packTier === "v3" || (packTier === "auto" && isPro));
        cfgTitle = wantStrata
          ? (isV3 ? "Qwen4 官方原版（Strata v3 · 非 UD3.5 GGUF）" : "Qwen4 官方原版（Strata 预打包引擎 · 非 UD3.5 GGUF）")
          : "Qwen4 官方原版 (UD3.5)";
        estQuality = isV3 ? "★★★★★（高精度）" : (wantStrata ? "★★★★☆（标准对齐）" : "★★★★☆（UD3.5 · 基准 93.35%/96.08%）");
        estSpeed = isPro ? "70–120 tok/s" : (wantStrata ? (isV3 ? "25–38 tok/s（建议实测）" : "实测 29–39 tok/s（极速引擎）") : (visOn ? "实测 27–32 tok/s（自动回落 XXS）" : "实测 27–33 tok/s"));
        capSummary = `${visCap} + Codex写文件 + 深度思考`;
      } else {
        cfgTitle = "Qwen4 SC117 无审查";
        estQuality = "★★★★☆（拒答 9.7% · 思考稳）";
        estSpeed = isPro ? "70–120 tok/s" : "35–45 tok/s";
        capSummary = `无审查9.7% + ${visCap} + 创作/编码 + 深度思考`;
      }
      if (engramPrec === "q8_0") {
        extraHint = [extraHint, q4 === "openuncensored" ? "知识表 Engram Q8_0 (20.3G 共享 · --ple 覆盖)" : "知识表 Engram Q8_0 (20.3G 共享 · 跳 00002)"].filter(Boolean).join(" · ");
      } else if (engramPrec === "bf16") {
        extraHint = [extraHint, q4 === "openuncensored" ? "知识表 Engram BF16 (38.2G 满血共享 · --ple 覆盖)" : "知识表 Engram BF16 (38.2G 满血共享 · 跳 00002)"].filter(Boolean).join(" · ");
      }
    } else if (isQwen4RepoNow && (engramPrec === "q8_0" || engramPrec === "bf16")) {
      extraHint = [
        extraHint,
        engramPrec === "bf16" ? "知识表 Engram BF16 (38.2G 共享)" : "知识表 Engram Q8_0 (20.3G 共享)",
      ].filter(Boolean).join(" · ");
    }
    const parts = [
      `当前配置：${gpuLabel} · ${cfgTitle}`,
      capSummary ? `具备能力：${capSummary}` : "",
      `预计质量 ${estQuality}`,
      `预计速度 ${estSpeed}`,
      visOn ? "看图开" : "纯文本",
      `${Math.round(ctx / 1024)}K 上下文`,
      extraHint,
    ].filter(Boolean);
    bar.textContent = parts.join(" · ");
    syncDynamicModelLabels();
  }

  function renderScenarioCards() {
    const grid = $("#scenario-card-grid");
    if (!grid) return;
    grid.replaceChildren();
    const list = Array.isArray(state.scenarioPresets) ? state.scenarioPresets : [];
    for (const sc of list) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `scenario-card${state.activeScenario === sc.id ? " active" : ""}`;
      btn.dataset.scenarioId = sc.id;
      btn.setAttribute("aria-pressed", state.activeScenario === sc.id ? "true" : "false");

      const head = document.createElement("div");
      head.className = "scenario-card-head";
      const title = document.createElement("span");
      title.className = "scenario-card-title";
      title.textContent = `${sc.icon || ""} ${sc.title}`;
      const badge = document.createElement("span");
      badge.className = `badge ${sc.id === "code_vision_pro" ? "badge-free" : "badge-muted"}`;
      badge.textContent = sc.badge || "";
      head.append(title, badge);

      const sub = document.createElement("div");
      sub.className = "scenario-card-sub";
      sub.textContent = sc.subtitle || "";

      const speed = document.createElement("div");
      speed.className = "scenario-card-speed";
      speed.textContent = sc.speed_hint || "";

      const desc = document.createElement("div");
      desc.className = "scenario-card-desc";
      desc.textContent = sc.desc || "";

      btn.append(head, sub, speed, desc);
      btn.addEventListener("click", () => applyScenarioCard(sc.id, { userClicked: true }));
      grid.appendChild(btn);
    }
  }

  function getSelectedQwen4Variant() {
    const checked = $('input[name="qwen4-variant"]:checked');
    const v = String(checked?.value || state.qwen4Variant || "sc117").trim().toLowerCase();
    return ["sc117", "openuncensored", "official", "unbound", "ista_gsq"].includes(v) ? v : "sc117";
  }

  function setSelectedQwen4Variant(variant) {
    const v = ["sc117", "openuncensored", "official", "unbound", "ista_gsq"].includes(String(variant || "").toLowerCase())
      ? String(variant).toLowerCase()
      : "sc117";
    state.qwen4Variant = v;
    for (const radio of $$('input[name="qwen4-variant"]')) {
      radio.checked = radio.value === v;
    }
  }

  function getSelectedGemmaVariant() {
    const checked = $('input[name="gemma-variant"]:checked');
    const v = String(checked?.value || state.gemmaVariant || "gemma4_26b").trim().toLowerCase();
    return ["gemma4_26b", "gemma4_12b", "gemma4_e4b"].includes(v) ? v : "gemma4_26b";
  }

  function setSelectedGemmaVariant(variant) {
    const v = ["gemma4_26b", "gemma4_12b", "gemma4_e4b"].includes(String(variant || "").toLowerCase())
      ? String(variant).toLowerCase()
      : "gemma4_26b";
    state.gemmaVariant = v;
    for (const radio of $$('input[name="gemma-variant"]')) {
      radio.checked = radio.value === v;
    }
  }

  function getSelectedLongDocVariant() {
    const checked = $('input[name="long-doc-variant"]:checked');
    const v = String(checked?.value || state.longDocVariant || "ling_mini_20").trim().toLowerCase();
    return ["ernie45_21b", "ling_mini_20"].includes(v) ? v : "ling_mini_20";
  }

  function setSelectedLongDocVariant(variant) {
    const v = ["ernie45_21b", "ling_mini_20"].includes(String(variant || "").toLowerCase())
      ? String(variant).toLowerCase()
      : "ling_mini_20";
    state.longDocVariant = v;
    for (const radio of $$('input[name="long-doc-variant"]')) {
      radio.checked = radio.value === v;
    }
  }

  function getSelectedQwen35Variant() {
    const checked = $('input[name="qwen35-variant"]:checked');
    const v = String(checked?.value || state.qwen35Variant || "qwen36_official").trim().toLowerCase();
    return ["minicpm5_15b", "lfm25_24b", "qwen35_9b", "gpt_oss_20b", "inkling2_mini", "qwen36_official", "qwen36_abliterated", "official", "heretic", "hauhaucs", "muse_glimmer_15", "muse_glimmer_15_uncensored"].includes(v)
      ? v
      : "qwen36_official";
  }

  function setSelectedQwen35Variant(variant) {
    const v = ["minicpm5_15b", "lfm25_24b", "qwen35_9b", "gpt_oss_20b", "inkling2_mini", "qwen36_official", "qwen36_abliterated", "official", "heretic", "hauhaucs", "muse_glimmer_15", "muse_glimmer_15_uncensored"].includes(String(variant || "").toLowerCase())
      ? String(variant).toLowerCase()
      : "qwen36_official";
    state.qwen35Variant = v;
    for (const radio of $$('input[name="qwen35-variant"]')) {
      radio.checked = radio.value === v;
    }
  }

  function applyScenarioCard(scenarioId, opts = {}) {
    const { userClicked = false, silent = false, preserveSwitches = false } = opts;
    const sc = (state.scenarioPresets || []).find((x) => x.id === scenarioId);
    if (!sc) return;
    state.activeScenario = sc.id;
    const isPro = state.runtimeMode === "pro";

    const visToggle = $("#simple-vision-toggle");
    const wrapGemma = $("#wrap-gemma-variant");
    if (wrapGemma) wrapGemma.hidden = sc.id !== "code_vision_pro";
    const wrapQ4 = $("#wrap-qwen4-variant");
    if (wrapQ4) wrapQ4.hidden = sc.id !== "qwen4_fast_uncensored";
    const wrapQ35 = $("#wrap-qwen35-variant");
    if (wrapQ35) wrapQ35.hidden = sc.id !== "qwen_agent_cn";
    const wrapLongDoc = $("#wrap-long-doc-variant");
    if (wrapLongDoc) wrapLongDoc.hidden = sc.id !== "long_code_doc";

    let visOn = preserveSwitches && visToggle ? Boolean(visToggle.checked) : Boolean(sc.default_vision);
    if (isPro && !preserveSwitches && sc.supports_vision) visOn = true;
    if (visToggle) visToggle.checked = visOn;
    const gVar = getSelectedGemmaVariant();
    state.gemmaVariant = gVar;
    const q4Var = getSelectedQwen4Variant();
    state.qwen4Variant = q4Var;
    const q35Var = getSelectedQwen35Variant();
    state.qwen35Variant = q35Var;

    let targetRepo = "unsloth/gemma-4-26B-A4B-it-GGUF";
    let targetQuant = "UD-Q3_K_XL";
    let targetCtx = 16384;
    let targetMtp = 4;
    let targetMtpRepo = "";
    let targetMtpFile = "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf";
    let targetKv = "k8v4";
    let targetSampling = "coding";
    let targetLora = "";

    if (sc.id === "code_vision_pro") {
      const useDflash = Boolean($("#toggle-gemma-dflash")?.checked) && (gVar === "gemma4_26b" || gVar === "gemma4_12b");
      if (gVar === "gemma4_e4b") {
        targetRepo = "unsloth/gemma-4-E4B-it-qat-GGUF";
        targetQuant = "UD-Q4_K_XL";
        targetCtx = isPro ? 65536 : 32768;
        targetMtp = 4;
        targetMtpRepo = "unsloth/gemma-4-E4B-it-qat-GGUF";
        targetMtpFile = "MTP/mtp-gemma-4-E4B-it-Q8_0.gguf";
        targetKv = "q8_0";
        targetSampling = "coding";
      } else if (gVar === "gemma4_12b") {
        targetRepo = "unsloth/gemma-4-12B-it-qat-GGUF";
        targetQuant = "UD-Q4_K_XL";
        targetCtx = isPro ? 65536 : 32768;
        targetMtp = useDflash ? 7 : 4;
        targetMtpRepo = useDflash ? "williamliao/gemma-4-12B-it-DFlash-GGUF" : "unsloth/gemma-4-12B-it-qat-GGUF";
        targetMtpFile = useDflash ? "gemma-4-12B-it-DFlash-Q8_0.gguf" : "MTP/mtp-gemma-4-12B-it-Q8_0.gguf";
        targetKv = "q8_0";
        targetSampling = "coding";
      } else {
        const useQat = isPro || !visOn;
        targetRepo = useQat ? "unsloth/gemma-4-26B-A4B-it-qat-GGUF" : "unsloth/gemma-4-26B-A4B-it-GGUF";
        targetQuant = useQat ? "UD-Q4_K_XL" : "UD-Q3_K_XL";
        targetCtx = isPro ? 32768 : 16384;
        targetMtp = useDflash ? 7 : 4;
        targetMtpRepo = useDflash ? "Alittlehammmer/gemma-4-26B-A4B-it-DFlash-GGUF-llama.cpp" : targetRepo;
        targetMtpFile = useDflash
          ? "gemma-4-26B-A4B-it-DFlash-Q8_0.gguf"
          : (useQat ? (isPro ? "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf" : "MTP/mtp-gemma-4-26B-A4B-it-Q4_0.gguf") : "MTP/mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
        targetKv = isPro ? "q8_0" : "k8v4";
        targetSampling = "coding";
      }
    } else if (sc.id === "long_code_doc") {
      const ldVar = getSelectedLongDocVariant();
      visOn = false;
      if (visToggle) visToggle.checked = false;
      if (ldVar === "ernie45_21b") {
        targetRepo = "unsloth/ERNIE-4.5-21B-A3B-PT-GGUF";
        targetQuant = isPro ? "UD-Q4_K_XL" : "IQ4_XS";
        targetCtx = isPro ? 32768 : 16384;
        targetMtp = 64;
        targetMtpRepo = "";
        targetMtpFile = "";
        targetKv = "q8_0";
        targetSampling = "coding";
      } else {
        targetRepo = "inclusionAI/Ling-mini-2.0-GGUF";
        targetQuant = "Q6_K";
        targetCtx = isPro ? 32768 : 16384;
        targetMtp = 64;
        targetMtpRepo = "";
        targetMtpFile = "";
        targetKv = "q8_0";
        targetSampling = "coding";
      }
    } else if (sc.id === "qwen_agent_cn") {
      targetCtx = isPro ? 32768 : 16384;
      targetKv = isPro ? "q8_0" : "k8v4";
      if (q35Var === "minicpm5_15b") {
        const useMc5Dspark = Boolean($("#toggle-minicpm5-dspark")?.checked);
        visOn = false;
        if (visToggle) visToggle.checked = false;
        targetRepo = "openbmb/MiniCPM5-15B-A2.5B-GGUF";
        targetQuant = isPro ? "Q8_0" : "Q4_K_M";
        targetCtx = isPro ? 65536 : 32768;
        targetMtp = useMc5Dspark ? 2 : 0;
        targetMtpRepo = useMc5Dspark ? "openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF" : "";
        targetMtpFile = useMc5Dspark ? "MiniCPM5-15B-A2.5B-DSpark.gguf" : "";
        targetKv = "q8_0";
      } else if (q35Var === "lfm25_24b") {
        visOn = false;
        if (visToggle) visToggle.checked = false;
        targetRepo = "unsloth/LFM2.5-24B-A2B-GGUF";
        targetQuant = isPro ? "UD-Q4_K_XL" : "UD-Q3_K_XL";
        targetCtx = 32768;
        targetMtp = 64;
        targetMtpRepo = "";
        targetMtpFile = "";
        targetKv = "q8_0";
      } else if (q35Var === "qwen35_9b") {
        targetRepo = "unsloth/Qwen3.5-9B-GGUF";
        targetQuant = isPro ? "UD-Q6_K_XL" : "UD-Q4_K_XL";
        targetCtx = isPro ? 65536 : 32768;
        targetMtp = 64;
        targetMtpRepo = "";
        targetMtpFile = "";
        targetKv = "q8_0";
      } else if (q35Var === "gpt_oss_20b") {
        const useEagle3 = Boolean($("#toggle-gpt-oss-eagle3")?.checked);
        visOn = false;
        if (visToggle) visToggle.checked = false;
        targetRepo = "ggml-org/gpt-oss-20b-GGUF";
        targetQuant = "MXFP4";
        targetCtx = 32768;
        targetMtp = useEagle3 ? 3 : 0;
        targetMtpRepo = useEagle3 ? "ggml-org/gpt-oss-20b-GGUF" : "";
        targetMtpFile = useEagle3 ? "eagle3-gpt-oss-20b-Q8_0.gguf" : "";
        targetKv = "q8_0";
      } else if (q35Var === "muse_glimmer_15" || q35Var === "muse_glimmer_15_uncensored") {
        const isUnc = q35Var === "muse_glimmer_15_uncensored";
        targetRepo = isUnc
          ? "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
          : ((isPro || visOn) ? "unsloth/Muse-Glimmer-1.5-30B-GGUF" : "bartowski/Muse-Glimmer-1.5-30B-GGUF");
        targetQuant = isUnc
          ? (isPro ? "IQ4_XS" : (visOn ? "IQ2_M" : "IQ3_XXS"))
          : (isPro ? "UD-Q4_K_XL" : (visOn ? "UD-IQ2_XXS" : "IQ3_XXS"));
        targetCtx = isPro ? 32768 : 16384;
        targetMtp = isPro ? 15 : 7;
        targetMtpRepo = isPro ? "unsloth/Muse-Glimmer-1.5-30B-GGUF" : "ggml-org/Muse-Glimmer-1.5-30B-GGUF";
        targetMtpFile = isPro ? "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" : "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf";
        targetKv = "q8_0";
      } else if (q35Var === "inkling2_mini") {
        targetRepo = "unsloth/Inkling-2-Mini-GGUF";
        targetQuant = isPro ? "UD-Q4_K_XL" : (visOn ? "UD-IQ3_XXS" : "UD-Q3_K_XL");
        targetMtpRepo = "unsloth/Inkling-2-Mini-GGUF";
        targetMtpFile = "dspark-Inkling-2-Mini-Q8_0.gguf";
        targetMtp = 3;
        if (isPro || visOn) {
          targetCtx = 32768;
          targetKv = "q8_0";
        }
      } else if (q35Var === "qwen36_official") {
        targetRepo = "unsloth/Qwen3.6-35B-A3B-MTP-GGUF";
        targetQuant = isPro ? "UD-IQ4_XS" : (visOn ? "UD-Q2_K_XL" : "UD-IQ3_XXS");
        targetMtpRepo = "";
        targetMtpFile = "";
        targetMtp = 2;
      } else if (q35Var === "qwen36_abliterated") {
        targetRepo = "huihui-ai/Huihui-Qwen3.6-35B-A3B-abliterated-MTP-GGUF";
        targetQuant = isPro ? "Q3_K" : "Q2_K";
        targetMtpRepo = "";
        targetMtpFile = "";
        targetMtp = 2;
      } else if (q35Var === "heretic") {
        targetRepo = isPro
          ? "llmfan46/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-GGUF"
          : "mradermacher/Qwen3.5-35B-A3B-uncensored-heretic-v2-Native-MTP-Preserved-i1-GGUF";
        targetQuant = isPro ? "Q3_K_M" : "i1-Q2_K";
        targetMtpRepo = "";
        targetMtpFile = "";
        targetMtp = 3;
      } else if (q35Var === "hauhaucs") {
        targetRepo = "HauhauCS/Qwen3.5-35B-A3B-Uncensored-HauhauCS-Aggressive";
        targetQuant = isPro ? "IQ4_XS" : "IQ2_M";
        targetMtpRepo = "a4lg/Qwen3.5-35B-A3B-MTP-ONLY-GGUF";
        targetMtpFile = "Qwen3.5-35B-A3B-MTP-ONLY-Q4_K_M.gguf";
        targetMtp = 3;
      } else {
        targetRepo = "unsloth/Qwen3.5-35B-A3B-MTP-GGUF";
        targetQuant = isPro ? "UD-IQ4_XS" : (visOn ? "UD-IQ2_M" : "UD-Q2_K_XL");
        targetMtpRepo = "";
        targetMtpFile = "";
        targetMtp = 3;
      }
      targetSampling = "coding";
    } else if (sc.id === "qwen4_fast_uncensored") {
      if (q4Var === "ista_gsq" && isPro) {
        targetRepo = "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF";
        targetQuant = "GSQ-RCO-IQ3_XXS";
      } else if (q4Var === "unbound") {
        targetRepo = "nokeepai/Qwen4-35B-A3B-Unbound-GGUF";
        targetQuant = isPro ? "IQ4_XS" : "IQ2_M";
      } else if (q4Var === "openuncensored") {
        targetRepo = "bartowski/OpenUncensored_Qwen4-35B-A3B-Uncensored-GGUF";
        targetQuant = isPro ? "IQ3_XXS" : "IQ2_XS";
      } else if (q4Var === "official") {
        targetRepo = "unsloth/Qwen4-35B-A3B-GGUF";
        targetQuant = isPro ? "UD-IQ3_S" : (visOn ? "UD-IQ2_XXS" : "UD-IQ2_XS");
      } else {
        targetRepo = "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF";
        targetQuant = isPro ? "UD-Q3_K_XL" : "UD-IQ2_XS";
      }
      targetCtx = isPro ? 32768 : 16384;
      targetMtp = 3;
      targetMtpFile = "";
      targetKv = isPro ? "q8_0" : "k8v4";
      targetSampling = (q4Var === "ista_gsq" && isPro) ? "coding" : "chat";
      targetLora = "";
    }

    const preset = state.modelPresets.find((p) => p.repo_id.toLowerCase() === targetRepo.toLowerCase());
    if ($("#deploy-model-preset")) {
      $("#deploy-model-preset").value = preset ? preset.id : "__custom__";
    }
    if ($("#deploy-model-repo")) $("#deploy-model-repo").value = targetRepo;
    if (preset) {
      populateQuantOptions(preset.quants || [], targetQuant);
    } else if ($("#deploy-quant")) {
      $("#deploy-quant").value = targetQuant;
    }
    if ($("#deploy-ctx")) $("#deploy-ctx").value = String(targetCtx);
    if ($("#deploy-vision")) $("#deploy-vision").checked = visOn;
    if ($("#deploy-mtp")) $("#deploy-mtp").value = String(targetMtp);
    populateExternalMtpOptions(targetMtpFile ? [targetMtpFile] : [], targetMtpRepo || targetRepo, targetMtpFile);
    if ($("#deploy-kv-cache")) $("#deploy-kv-cache").value = targetKv;
    if ($("#deploy-sampling")) $("#deploy-sampling").value = targetSampling;
    if ($("#deploy-cache-reuse")) $("#deploy-cache-reuse").value = "256";
    if ($("#deploy-moe-cache")) $("#deploy-moe-cache").checked = false;
    if ($("#deploy-moe-mib")) $("#deploy-moe-mib").value = "0";
    if ($("#deploy-moe-cpu-share")) $("#deploy-moe-cpu-share").value = "0";
    if ($("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
    if ($("#deploy-tunnel")) $("#deploy-tunnel").checked = false;
    populateLoraOptions([], "", targetLora);

    for (const card of $$("#scenario-card-grid .scenario-card")) {
      const isAct = card.dataset.scenarioId === sc.id;
      card.classList.toggle("active", isAct);
      card.setAttribute("aria-pressed", isAct ? "true" : "false");
    }
    syncV004ControlsUI();
    if (userClicked && !silent) {
      state.config.active_scenario = sc.id;
      apiJson("/api/studio/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ active_scenario: sc.id }),
      }).catch(() => {});
      toast(`已选「${sc.title}」，点击「🚀 一键启动算力」即可部署`);
    }
  }

  function populateQuantOptions(quants, preferredId = "") {
    const sel = $("#deploy-quant");
    if (!sel) return;
    sel.replaceChildren();
    const list = Array.isArray(quants) && quants.length > 0
      ? quants
      : [
          { id: "UD-IQ2_XS", label: "UD-IQ2_XS (12.11 GiB · UD3.5 · T4 纯文本首选)" },
          { id: "UD-IQ2_XXS", label: "UD-IQ2_XXS (11.55 GiB · UD3.5 · T4 看图/省显存档)" },
          { id: "UD-IQ3_S", label: "UD-IQ3_S (17.10 GiB · UD3.5 · L4 推荐)" },
          { id: "UD-IQ3_XXS", label: "UD-IQ3_XXS (16.11 GiB · UD3.5 · L4 轻量)" },
        ];
    for (const q of list) {
      const opt = document.createElement("option");
      opt.value = q.id;
      opt.textContent = q.label || q.id;
      if (Array.isArray(q.patterns) && q.patterns.length > 0) {
        opt.dataset.patterns = JSON.stringify(q.patterns);
      }
      sel.appendChild(opt);
    }
    if (preferredId && list.some((q) => q.id === preferredId)) {
      sel.value = preferredId;
    }
  }

  function syncQuantDefaultForMode() {
    const presetSel = $("#deploy-model-preset");
    if (!presetSel) return;
    const preset = state.modelPresets.find((p) => p.id === presetSel.value);
    if (preset) {
      const savedQ = state.runtimeMode === "pro" ? state.config.default_quant_pro : state.config.default_quant_free;
      const fallbackQ = state.runtimeMode === "pro" ? preset.default_quant_pro : preset.default_quant_free;
      const quants = preset.quants || [];
      const chosen = (savedQ && quants.some((q) => q.id === savedQ)) ? savedQ : fallbackQ;
      populateQuantOptions(quants, chosen);
    }
  }

  function initModelCatalogUI() {
    const sel = $("#deploy-model-preset");
    if (!sel) return;
    sel.replaceChildren();
    for (const p of state.modelPresets) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.label;
      sel.appendChild(opt);
    }
    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "➕ 自定义 HuggingFace 模型仓库 (粘贴 URL 或 owner/repo)";
    sel.appendChild(customOpt);

    const savedRepo = String(state.config.default_model_repo || "").toLowerCase();
    const matched = state.modelPresets.find((p) => p.repo_id.toLowerCase() === savedRepo);
    if (matched) {
      sel.value = matched.id;
      $("#deploy-model-repo").value = matched.repo_id;
      const defQ = state.runtimeMode === "pro" ? matched.default_quant_pro : matched.default_quant_free;
      populateQuantOptions(matched.quants || [], defQ);
    } else if (state.config.default_model_repo) {
      sel.value = "__custom__";
      $("#deploy-model-repo").value = state.config.default_model_repo;
    } else if (state.modelPresets.length > 0) {
      sel.value = state.modelPresets[0].id;
      $("#deploy-model-repo").value = state.modelPresets[0].repo_id;
      syncQuantDefaultForMode();
    }
  }

  async function inspectModelRepo(repoOverride = "") {
    const inputEl = $("#deploy-model-repo");
    const box = $("#model-inspect-result");
    const raw = (repoOverride || inputEl.value || "").trim();
    if (!raw) {
      toast("请先输入 HuggingFace 模型链接或 owner/repo");
      return;
    }
    if (repoOverride) inputEl.value = repoOverride;
    box.hidden = false;
    box.className = "notice-box";
    box.textContent = `正在探测 HuggingFace 仓库 ${raw} ...`;
    try {
      const res = await apiJson("/api/models/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ repo: raw }),
      });
      const info = res.repo;
      state.inspectedRepo = info;
      inputEl.value = info.repo_id;
      const presetMatch = state.modelPresets.find((p) => p.repo_id.toLowerCase() === info.repo_id.toLowerCase());
      $("#deploy-model-preset").value = presetMatch ? presetMatch.id : "__custom__";

      box.replaceChildren();
      if (info.has_gguf) {
        box.className = "notice-box";
        const msg = document.createElement("div");
        const mmNote = info.uses_fallback_mmproj
          ? ` · 自动复用官方 ${info.mmproj_file} 支持多模态视觉`
          : (info.mmproj_file ? ` · 自带视觉投影 ${info.mmproj_file}` : " · 纯文本模型");
        msg.textContent = `✅ 探测成功：${info.repo_id} 共发现 ${info.quants.length} 个 GGUF 量化档位${mmNote}`;
        box.appendChild(msg);
        const prefList = state.runtimeMode === "pro"
          ? ["UD-IQ3_S", "UD-IQ3_XXS", "GSQ-RCO-IQ3_XXS", "AD-IQ3_S", "UD-Q3_K_XL", "UD-IQ2_XS", "UD-IQ2_XXS"]
          : ["UD-IQ2_XS", "UD-IQ2_XXS", "GSQ-RCO-IQ2_S", "AD-IQ2_XXS", "UD-Q2_K_XL"];
        const bestQ = prefList.find((id) => info.quants.some((q) => q.id === id))
          || (presetMatch ? (state.runtimeMode === "pro" ? presetMatch.default_quant_pro : presetMatch.default_quant_free) : "")
          || info.quants[0]?.id
          || "";
        populateQuantOptions(info.quants, bestQ);
        populateExternalMtpOptions(info.mtp_files || [], info.repo_id, $("#deploy-mtp-external")?.value || "");
        populateLoraOptions(info.lora_files || [], info.repo_id, $("#deploy-lora")?.value || "");
        syncV004ControlsUI();
        toast(`已加载 ${info.quants.length} 个量化档位`);
      } else {
        box.className = "notice-box notice-warn";
        const warn = document.createElement("div");
        warn.textContent = info.warning || "该仓库不含 GGUF 文件，请改用对应 GGUF 量化仓。";
        box.appendChild(warn);
        if (Array.isArray(info.suggested_gguf_repos) && info.suggested_gguf_repos.length > 0) {
          const list = document.createElement("div");
          list.className = "suggest-repo-list";
          for (const sg of info.suggested_gguf_repos) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "btn btn-primary btn-xs";
            btn.textContent = `一键切换：${sg.repo_id}`;
            btn.addEventListener("click", () => inspectModelRepo(sg.repo_id));
            list.appendChild(btn);
          }
          box.appendChild(list);
        }
      }
    } catch (err) {
      box.className = "notice-box notice-warn";
      box.textContent = `❌ 探测失败：${err.message}`;
    }
  }

  // ==================== Google Drive & Cloud Document Helpers ====================
  function syncDriveAccountOptions() {
    const sel = $("#drive-account-select");
    if (!sel) return;
    const prev = state.config.drive_account || sel.value || "auto";
    sel.replaceChildren();
    const autoOpt = document.createElement("option");
    autoOpt.value = "auto";
    autoOpt.textContent = "自动优选可用账号 (auto)";
    sel.appendChild(autoOpt);
    for (const acc of state.accounts || []) {
      const opt = document.createElement("option");
      opt.value = acc.account;
      opt.textContent = `${acc.account} (${String(acc.tier || "free").toUpperCase()})`;
      sel.appendChild(opt);
    }
    sel.value = Array.from(sel.options).some((o) => o.value === prev) ? prev : "auto";
  }

  function renderDriveStatusUI(st) {
    state.driveStatus = st;
    const badge = $("#drive-status-badge");
    const detail = $("#drive-status-detail");
    const actBox = $("#drive-action-box");
    if (!badge || !detail || !actBox) return;

    actBox.hidden = true;
    actBox.replaceChildren();
    if (!st) {
      badge.textContent = "未检测";
      badge.className = "badge badge-idle";
      return;
    }
    const sumText = $("#drive-summary-text");
    const driveDrawer = $("#drawer-drive");
    if (st.enabled) {
      badge.textContent = `已连接 (${st.account})`;
      badge.className = "badge badge-ready";
      const quotaTxt = st.storage_total_gb > 0
        ? `剩余 ${st.storage_free_gb} / ${st.storage_total_gb} GB`
        : "空间充足";
      detail.textContent = `✅ 账号 ${st.account} (${st.email || "-"}) · 目录 ${st.root_folder}/Docs & ParsedCache · ${quotaTxt}`;
      if (sumText) sumText.textContent = `☁️ 云端文档库已就绪（${st.account} · ${quotaTxt}）`;
    } else {
      badge.textContent = st.drive_enabled_setting === false ? "已暂停" : "需授权/启用";
      badge.className = "badge badge-idle";
      detail.textContent = st.reason || "Google Drive 暂不可用";
      if (sumText) sumText.textContent = `☁️ 云端文档库：${st.drive_enabled_setting === false ? "已暂停" : "需授权或启用（点此展开）"}`;
      if (st.action_required && st.action_required.url) {
        if (driveDrawer) driveDrawer.open = true;
        actBox.hidden = false;
        const p = document.createElement("div");
        p.textContent = st.action_required.message || "需要在浏览器中完成一次前置授权。";
        const row = document.createElement("div");
        row.className = "btn-row";
        row.style.marginTop = "6px";
        const link = document.createElement("a");
        link.href = st.action_required.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.className = "btn btn-primary btn-xs";
        link.textContent = st.action_required.button_label || "打开浏览器完成设置";
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "btn btn-ghost btn-xs";
        retryBtn.textContent = "我已完成，重新检测";
        retryBtn.addEventListener("click", () => checkDriveStatus(true));
        row.append(link, retryBtn);
        actBox.append(p, row);
      }
    }
  }

  async function checkDriveStatus(autoEnable = false) {
    try {
      const st = await apiJson(`/api/drive/status?auto_enable=${autoEnable ? "true" : "false"}`);
      renderDriveStatusUI(st);
      return st;
    } catch (err) {
      renderDriveStatusUI({ enabled: false, reason: err.message });
      return null;
    }
  }

  const MAX_CHAT_DOCS = 8;

  function syncActiveChatDocsRemote() {
    if (!state.activeChatId) return;
    const ids = state.pendingDocs.map((d) => d.doc_id);
    fetch(`/api/chats/${encodeURIComponent(state.activeChatId)}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ active_doc_ids: ids }),
    }).catch(() => {});
  }

  function renderPendingDocChips() {
    const strip = $("#chat-doc-attachments");
    if (!strip) return;
    strip.replaceChildren();
    strip.hidden = state.pendingDocs.length === 0;
    state.pendingDocs.forEach((doc, idx) => {
      const chip = document.createElement("span");
      chip.className = "doc-chip";
      const scanNote = Array.isArray(doc.scanned_pages) && doc.scanned_pages.length > 0 ? " · 含扫描页" : "";
      const txt = document.createElement("span");
      txt.textContent = `📄 ${doc.name} (${doc.page_count || 1}页/表${scanNote})`;
      const rm = document.createElement("button");
      rm.type = "button";
      rm.textContent = "×";
      rm.title = "从当前会话移除此文档";
      rm.addEventListener("click", () => {
        state.pendingDocs.splice(idx, 1);
        renderPendingDocChips();
        syncActiveChatDocsRemote();
      });
      chip.append(txt, rm);
      strip.appendChild(chip);
    });
    if (state.pendingDocs.length > 1) {
      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "btn btn-ghost btn-xs";
      clearBtn.textContent = `清空全部 (${state.pendingDocs.length})`;
      clearBtn.addEventListener("click", () => {
        state.pendingDocs = [];
        renderPendingDocChips();
        syncActiveChatDocsRemote();
      });
      strip.appendChild(clearBtn);
    }
  }

  function attachDocToChat(doc, silent = false) {
    if (!doc || !doc.doc_id) return false;
    if (state.pendingDocs.some((d) => d.doc_id === doc.doc_id)) return true;
    if (state.pendingDocs.length >= MAX_CHAT_DOCS) {
      if (!silent) toast(`单条消息最多附加 ${MAX_CHAT_DOCS} 份文档`);
      return false;
    }
    state.pendingDocs.push(doc);
    renderPendingDocChips();
    return true;
  }

  async function refreshParsedDocs() {
    const host = $("#agent-docs-list");
    if (!host) return;
    try {
      const res = await apiJson("/api/docs");
      state.parsedDocs = res.docs || [];
      host.replaceChildren();
      if (state.parsedDocs.length === 0) {
        const empty = document.createElement("div");
        empty.className = "muted-text";
        empty.textContent = "暂无已解析文档（支持 PDF/Word/Excel/PPT）";
        host.appendChild(empty);
        return;
      }
      for (const d of state.parsedDocs) {
        const row = document.createElement("div");
        row.className = "sandbox-file-row";
        const info = document.createElement("span");
        info.title = `${d.doc_id} · ${d.parser || d.kind}`;
        info.textContent = `${d.name} (${d.page_count || 1})`;
        const acts = document.createElement("span");
        acts.className = "toolbar-actions";
        const attBtn = document.createElement("button");
        attBtn.type = "button";
        attBtn.className = "btn btn-ghost btn-xs";
        attBtn.textContent = "+对话";
        attBtn.addEventListener("click", () => {
          attachDocToChat(d);
          toast(`已附加到对话：${d.name}`);
        });
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger-ghost btn-xs";
        delBtn.textContent = "删";
        delBtn.addEventListener("click", async () => {
          await apiJson(`/api/docs/${encodeURIComponent(d.doc_id)}`, { method: "DELETE" });
          state.pendingDocs = state.pendingDocs.filter((x) => x.doc_id !== d.doc_id);
          renderPendingDocChips();
          refreshParsedDocs();
        });
        acts.append(attBtn, delBtn);
        row.append(info, acts);
        host.appendChild(row);
      }
    } catch {
      // ignore
    }
  }

  function isDocFile(file) {
    if (!file) return false;
    return /\.(pdf|docx?|xlsx?|xlsm|pptx?|csv|txt|md|json|ya?ml|xml|html?|py|js|ts|log)$/i.test(file.name || "");
  }

  async function handleDocumentFile(file, attachChat = true, progressPrefix = "") {
    if (!file) return null;
    const hint = $("#media-hint");
    if (hint) hint.textContent = `${progressPrefix}正在解析文档 ${file.name}（Colab/Drive 零显存引擎）...`;
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiJson("/api/docs/upload?save_to_drive=true", { method: "POST", body: fd });
      const doc = res.doc;
      if (attachChat && doc) attachDocToChat(doc);
      const cacheNote = res.cache_hit ? "（命中 Drive 缓存）" : "";
      if (hint) hint.textContent = `已解析 ${doc.name}${cacheNote}`;
      if (!progressPrefix) {
        refreshParsedDocs();
        toast(`文档解析完成：${doc.name}（${doc.page_count || 1} 页/片段）`);
      }
      return doc;
    } catch (err) {
      if (hint) hint.textContent = "";
      toast(`文档解析失败（${file.name}）：${err.message}`);
      return null;
    }
  }

  async function handleDocumentFiles(fileList, attachChat = true) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (files.length === 0) return;
    if (files.length === 1) {
      await handleDocumentFile(files[0], attachChat);
      return;
    }
    let okCount = 0;
    for (let i = 0; i < files.length; i++) {
      const doc = await handleDocumentFile(files[i], attachChat, `[${i + 1}/${files.length}] `);
      if (doc) okCount += 1;
    }
    refreshParsedDocs();
    const hint = $("#media-hint");
    if (hint) hint.textContent = `批量文档解析完成：成功 ${okCount}/${files.length} 份`;
    toast(`批量解析完成：成功 ${okCount}/${files.length} 份文档`);
  }

  function updateDriveBatchButton() {
    const btn = $("#btn-drive-batch-parse");
    const selAll = $("#drive-select-all");
    const n = state.driveSelected.size;
    if (btn) {
      btn.disabled = n === 0;
      btn.textContent = `⚡ 批量解析并附加已选 (${n})`;
    }
    if (selAll) {
      selAll.checked = state.driveFiles.length > 0 && n === state.driveFiles.length;
    }
  }

  async function loadDriveFilesInModal() {
    const listEl = $("#drive-file-list");
    const statusEl = $("#drive-modal-status");
    const acctEl = $("#drive-modal-acct");
    if (!listEl || !statusEl) return;
    statusEl.textContent = "正在从 Google Drive 拉取文件列表...";
    listEl.replaceChildren();
    state.driveSelected.clear();
    state.driveFiles = [];
    updateDriveBatchButton();
    try {
      const incAll = $("#drive-include-all")?.checked ? "true" : "false";
      const q = encodeURIComponent(($("#drive-search-input")?.value || "").trim());
      const res = await apiJson(`/api/drive/files?include_my_drive=${incAll}&q=${q}`);
      if (acctEl) acctEl.textContent = `${res.account} (${res.email || ""})`;
      const files = res.files || [];
      state.driveFiles = files;
      statusEl.textContent = files.length > 0
        ? `共找到 ${files.length} 个文件（可勾选多份文档后点击左下角「批量解析并附加」）`
        : "当前目录暂无文件，可点击右上角「⬆️ 上传到 Drive」或勾选「搜索整个 My Drive」。";
      for (const f of files) {
        const row = document.createElement("div");
        row.className = "drive-file-row";

        const left = document.createElement("label");
        left.className = "drive-file-left";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.dataset.driveFileId = f.id;
        cb.addEventListener("change", () => {
          if (cb.checked) state.driveSelected.set(f.id, f);
          else state.driveSelected.delete(f.id);
          updateDriveBatchButton();
        });

        const meta = document.createElement("div");
        meta.className = "drive-file-meta";
        const name = document.createElement("strong");
        name.textContent = f.name;
        const sub = document.createElement("span");
        sub.className = "muted-text";
        const sz = f.size > 0 ? `${(f.size / 1024).toFixed(1)} KB` : (f.is_google_native ? "Google 在线文档" : "-");
        const alreadyAttached = state.pendingDocs.some((d) => d.drive_file_id === f.id);
        sub.textContent = `${sz} · ${(f.modifiedTime || "").slice(0, 16).replace("T", " ")}${alreadyAttached ? " · ✓ 已在待发送列表" : ""}`;
        meta.append(name, sub);
        left.append(cb, meta);

        const acts = document.createElement("div");
        acts.className = "toolbar-actions";
        const parseBtn = document.createElement("button");
        parseBtn.type = "button";
        parseBtn.className = "btn btn-primary btn-xs";
        parseBtn.textContent = alreadyAttached ? "✓ 已附加" : "⚡ 解析并附加";
        parseBtn.addEventListener("click", async () => {
          parseBtn.disabled = true;
          parseBtn.textContent = "解析中...";
          try {
            const resIng = await apiJson("/api/docs/ingest-drive", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                file_id: f.id,
                name: f.name,
                mime_type: f.mimeType,
                md5: f.md5Checksum || "",
              }),
            });
            attachDocToChat(resIng.doc);
            refreshParsedDocs();
            toast(`已解析 Drive 文档：${f.name}${resIng.cache_hit ? "（缓存秒中）" : ""}`);
            parseBtn.textContent = "✓ 已附加";
          } catch (err) {
            toast(`解析失败：${err.message}`);
            parseBtn.textContent = "⚡ 解析并附加";
          } finally {
            parseBtn.disabled = false;
          }
        });
        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.className = "btn btn-danger-ghost btn-xs";
        delBtn.textContent = "删除";
        delBtn.addEventListener("click", async () => {
          const ok = await confirmAction("移入 Drive 回收站", `确定将 Google Drive 中的「${f.name}」移入回收站吗？`);
          if (!ok) return;
          try {
            await apiJson(`/api/drive/files/${encodeURIComponent(f.id)}`, { method: "DELETE" });
            toast(`已移入回收站：${f.name}`);
            loadDriveFilesInModal();
          } catch (err) {
            toast(`删除失败：${err.message}`);
          }
        });
        acts.append(parseBtn, delBtn);
        row.append(left, acts);
        listEl.appendChild(row);
      }
      updateDriveBatchButton();
    } catch (err) {
      statusEl.textContent = `❌ ${err.message}`;
    }
  }

  async function runBatchDriveIngest() {
    const selected = Array.from(state.driveSelected.values());
    if (selected.length === 0) return;
    const btn = $("#btn-drive-batch-parse");
    const statusEl = $("#drive-modal-status");
    if (btn) {
      btn.disabled = true;
      btn.textContent = `正在批量解析 ${selected.length} 份文档...`;
    }
    if (statusEl) statusEl.textContent = `正在顺序解析 ${selected.length} 份 Drive 文档（Colab 零显存引擎）...`;
    try {
      const res = await apiJson("/api/docs/ingest-drive-batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          files: selected.map((f) => ({
            file_id: f.id,
            name: f.name,
            mime_type: f.mimeType || "",
            md5: f.md5Checksum || "",
          })),
        }),
      });
      for (const doc of res.docs || []) {
        attachDocToChat(doc, true);
      }
      refreshParsedDocs();
      const cacheNote = res.cache_hits ? `（其中 ${res.cache_hits} 份命中缓存）` : "";
      if (res.failed > 0) {
        const firstErr = (res.errors || [])[0];
        toast(`批量解析完成：成功 ${res.succeeded} 份，失败 ${res.failed} 份（${firstErr ? firstErr.name + ": " + firstErr.error : ""}）`);
      } else {
        toast(`已批量解析并附加 ${res.succeeded} 份文档${cacheNote}`);
        $("#drive-dialog")?.close();
      }
    } catch (err) {
      toast(`批量解析失败：${err.message}`);
    } finally {
      updateDriveBatchButton();
    }
  }

  function openDriveDialog() {
    const dlg = $("#drive-dialog");
    if (!dlg) return;
    dlg.showModal();
    loadDriveFilesInModal();
  }

  function renderAccountList() {
    const host = $("#account-list");
    host.replaceChildren();
    const targetTier = state.runtimeMode === "pro" ? "pro" : "free";
    const filtered = state.accounts.filter((a) => (a.tier || "free").toLowerCase() === targetTier);
    const accSumText = $("#accounts-summary-text");
    const accSumBadge = $("#accounts-summary-badge");
    const accDrawer = $("#drawer-accounts");

    if (filtered.length === 0) {
      if (accSumText) {
        accSumText.textContent = state.accountsLoaded
          ? `👤 ${targetTier.toUpperCase()} 账号池：暂无可用账号（请绑定 Google 账号）`
          : `👤 ${targetTier.toUpperCase()} 账号池：正在检测...`;
      }
      if (accSumBadge) {
        accSumBadge.textContent = state.accountsLoaded ? "需绑定" : "检测中";
        accSumBadge.className = `badge ${state.accountsLoaded ? "badge-warn" : "badge-idle"}`;
      }
      if (accDrawer && state.accountsLoaded) accDrawer.open = true;
      const box = document.createElement("div");
      box.className = "notice-box";
      box.textContent = `当前未找到 ${targetTier.toUpperCase()} 级别账号。请点击右上角「+ 绑定 Google 账号」或刷新账号列表。`;
      host.appendChild(box);
      return;
    }
    const activeNodes = filtered.reduce((sum, a) => sum + (Array.isArray(a.active_runtimes) ? a.active_runtimes.length : 0), 0);
    if (accSumText) {
      accSumText.textContent = `👤 ${targetTier.toUpperCase()} 账号池：已托管 ${filtered.length} 个账号 · 自动轮换${activeNodes > 0 ? `（${activeNodes} 个在线）` : ""}`;
    }
    if (accSumBadge) {
      accSumBadge.textContent = activeNodes > 0 ? `${activeNodes} 运行中` : `${filtered.length} 可用`;
      accSumBadge.className = `badge ${activeNodes > 0 ? "badge-busy" : "badge-free"}`;
    }

    for (const acc of filtered) {
      const row = document.createElement("div");
      row.className = "account-item";

      const left = document.createElement("label");
      left.className = "account-left";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.name = "deploy-account";
      cb.value = acc.account;
      cb.checked = true;
      const nameEl = document.createElement("strong");
      nameEl.textContent = acc.account;
      const tierBadge = document.createElement("span");
      tierBadge.className = `badge ${targetTier === "pro" ? "badge-pro" : "badge-free"}`;
      const ccuTxt = acc.ccu_balance != null ? ` · ${Number(acc.ccu_balance).toFixed(1)} CCU` : "";
      tierBadge.textContent = `${targetTier.toUpperCase()}${ccuTxt}`;
      left.append(cb, nameEl, tierBadge);

      const right = document.createElement("div");
      right.className = "toolbar-actions";
      const activeCount = Array.isArray(acc.active_runtimes) ? acc.active_runtimes.length : 0;
      if (activeCount > 0) {
        const runSpan = document.createElement("span");
        runSpan.className = "badge badge-busy";
        runSpan.textContent = `${activeCount} 运行中`;
        const stopBtn = document.createElement("button");
        stopBtn.type = "button";
        stopBtn.className = "btn btn-danger-ghost btn-xs";
        stopBtn.textContent = "释放";
        stopBtn.addEventListener("click", async () => {
          const ok = await confirmAction("释放 Colab 运行时", `确定停止账号 ${acc.account} 上的所有运行实例？`);
          if (!ok) return;
          try {
            await apiJson("/api/runtimes/stop", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ account: acc.account, stop_all_for_account: true }),
            });
            toast(`已释放 ${acc.account} 运行时`);
            refreshAccounts(true);
          } catch (err) {
            toast(`释放失败: ${err.message}`);
          }
        });
        right.append(runSpan, stopBtn);
      } else {
        const idleSpan = document.createElement("span");
        idleSpan.className = "muted-text";
        idleSpan.textContent = "空闲";
        right.appendChild(idleSpan);
      }
      const unbindBtn = document.createElement("button");
      unbindBtn.type = "button";
      unbindBtn.className = "btn btn-ghost btn-xs";
      unbindBtn.textContent = "解绑";
      unbindBtn.title = `解绑账号 ${acc.account}`;
      unbindBtn.addEventListener("click", async () => {
        const ok = await confirmAction("解绑 Google 账号", `确定从本地账号池解绑 ${acc.account}？（不会删除你的 Google 账号）`);
        if (!ok) return;
        try {
          await apiJson(`/api/accounts/${encodeURIComponent(acc.account)}`, { method: "DELETE" });
          toast(`已解绑账号 ${acc.account}`);
          refreshAccounts(true);
        } catch (err) {
          toast(`解绑失败: ${err.message}`);
        }
      });
      right.appendChild(unbindBtn);

      row.append(left, right);
      host.appendChild(row);
    }
  }

  const _DEPLOY_STAGES = new Set([
    "provisioning", "uploading", "booting", "downloading_engine", "downloading_model",
    "starting_server", "loading_model", "warming_up", "starting_tunnel",
  ]);
  const _STAGE_LABELS_ZH = {
    provisioning: "申请算力",
    uploading: "上传脚本",
    booting: "启动部署器",
    downloading_engine: "准备引擎",
    downloading_model: "下载权重",
    starting_server: "启动服务",
    loading_model: "装载显存",
    warming_up: "内存热身",
    starting_tunnel: "建立隧道",
  };
  let _lastDeployPollTs = 0;
  let _pollFailCount = 0;
  let _localBackendDown = false;
  const _LOCAL_DOWN_MSG = "⚠️ 本地后台服务已断开（端口无响应），界面状态已冻结。请通过桌面快捷方式重新启动；Free 远端算力不受影响，重启后可直接沿用。";

  function setLocalBackendDown(down) {
    if (down === _localBackendDown) return;
    _localBackendDown = down;
    const badge = $("#status-badge");
    const msgEl = $("#telemetry-message");
    if (down) {
      if (badge) {
        badge.textContent = "本地后台已断开";
        badge.className = "badge badge-error";
      }
      if (msgEl) msgEl.textContent = _LOCAL_DOWN_MSG;
      const labelEl = $("#deploy-progress-label");
      if (labelEl) labelEl.textContent = "部署总进度 · 本地后台服务已断开（计时已暂停）";
      toast("本地后台服务已断开，请重新启动 Colab Qwen4 Studio");
    } else {
      toast("本地后台服务已恢复连接");
    }
  }

  function formatDurationMMSS(sec) {
    const s = Math.max(0, Math.floor(Number(sec || 0)));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${String(m).padStart(2, "0")}:${String(rem).padStart(2, "0")}`;
  }

  function renderDeployProgressTick() {
    if (_localBackendDown) return;
    const rt = state.runtime;
    const block = $("#deploy-progress-block");
    if (!block) return;
    if (!rt || rt.ready || !_DEPLOY_STAGES.has(rt.stage)) {
      block.hidden = true;
      return;
    }
    block.hidden = false;
    const prog = (rt.deploy_progress && typeof rt.deploy_progress === "object") ? rt.deploy_progress : {};
    const stageZh = prog.phase_label || _STAGE_LABELS_ZH[rt.stage] || rt.stage;
    const baseElapsed = Number(rt.deploy_elapsed_sec || 0);
    const extraSec = _lastDeployPollTs > 0 ? Math.max(0, Math.floor((Date.now() - _lastDeployPollTs) / 1000)) : 0;
    const elapsedSec = baseElapsed + extraSec;
    const overall = Math.max(2, Math.min(99, Number(prog.overall_percent || 0)));
    const labelEl = $("#deploy-progress-label");
    const textEl = $("#deploy-progress-text");
    const fillEl = $("#deploy-progress-fill");
    const detailEl = $("#deploy-progress-detail");
    if (labelEl) labelEl.textContent = `部署总进度 · ${stageZh}（已用 ${formatDurationMMSS(elapsedSec)}）`;
    if (textEl) textEl.textContent = `${overall.toFixed(0)}%`;
    if (fillEl) fillEl.style.width = `${overall}%`;
    if (detailEl) {
      const parts = [];
      const doneB = Number(prog.done_bytes || 0);
      const totB = Number(prog.total_bytes || 0);
      if (totB > 0) {
        parts.push(`${(doneB / (1024 ** 3)).toFixed(2)} / ${(totB / (1024 ** 3)).toFixed(2)} GB (${Number(prog.percent || 0).toFixed(1)}%)`);
      } else if (doneB > 0) {
        parts.push(`已拉取 ${(doneB / (1024 ** 2)).toFixed(1)} MB`);
      }
      if (Number(prog.speed_mbps || 0) >= 0.1) {
        parts.push(`${Number(prog.speed_mbps).toFixed(1)} MB/s`);
      }
      if (prog.eta_sec != null && Number(prog.eta_sec) > 0) {
        parts.push(`预计剩余 ${formatDurationMMSS(prog.eta_sec)}`);
      }
      detailEl.textContent = parts.length > 0 ? parts.join(" · ") : (rt.message || rt.plain_stage || "正在执行...");
    }
  }

  let _prevRuntimeStage = "";

  function updateRuntimeUI(rt) {
    if (!rt) return;
    const prevStage = _prevRuntimeStage;
    const nextStage = String(rt.stage || "idle");
    _prevRuntimeStage = nextStage;
    state.runtime = rt;
    _lastDeployPollTs = Date.now();
    syncDynamicModelLabels();
    if (
      prevStage
      && prevStage !== nextStage
      && (_DEPLOY_STAGES.has(prevStage) || prevStage === "ready" || prevStage === "stopping")
      && (nextStage === "failed" || nextStage === "idle" || nextStage === "ready")
    ) {
      refreshAccounts(true);
    }
    const badge = $("#status-badge");
    const hwBadge = $("#hw-badge");
    const stageBadge = $("#telemetry-stage");

    if (rt.ready) {
      badge.textContent = `● 在线 (${rt.mode.toUpperCase()})`;
      badge.className = "badge badge-ready";
      stageBadge.textContent = "运行中";
      stageBadge.className = "badge badge-ready";
      hwBadge.hidden = false;
      hwBadge.textContent = `${rt.gpu_name || rt.gpu} · ${rt.quant} · ${rt.transport}`;
    } else if (_DEPLOY_STAGES.has(rt.stage)) {
      const stageZh = _STAGE_LABELS_ZH[rt.stage] || rt.stage;
      badge.textContent = `◐ ${stageZh}...`;
      badge.className = "badge badge-busy";
      stageBadge.textContent = stageZh;
      stageBadge.className = "badge badge-busy";
      hwBadge.hidden = true;
    } else if (rt.stage === "conflict_412") {
      badge.textContent = "⚠️ 412 冲突";
      badge.className = "badge badge-warn";
      stageBadge.textContent = "等待确认接管";
      stageBadge.className = "badge badge-warn";
      hwBadge.hidden = true;
    } else if (rt.stage === "failed") {
      badge.textContent = "✕ 部署失败";
      badge.className = "badge badge-error";
      stageBadge.textContent = "失败";
      stageBadge.className = "badge badge-error";
      hwBadge.hidden = true;
    } else {
      badge.textContent = "未连接算力";
      badge.className = "badge badge-idle";
      stageBadge.textContent = "待机";
      stageBadge.className = "badge badge-idle";
      hwBadge.hidden = true;
    }

    $("#telemetry-message").textContent = rt.message || rt.plain_stage || "";
    renderDeployProgressTick();
    const qBanner = $("#queue-retry-banner");
    if (qBanner) qBanner.hidden = !Boolean(rt.queue_waiting);
    const c412Banner = $("#conflict-412-banner");
    if (c412Banner) {
      const is412 = rt.stage === "conflict_412";
      c412Banner.hidden = !is412;
      const c412Txt = $("#conflict-412-text");
      if (is412 && c412Txt) {
        const accs = Array.isArray(rt.conflict_412_accounts) ? rt.conflict_412_accounts.join(", ") : "";
        c412Txt.textContent = `⚠️ HTTP 412 冲突：账号 ${accs || "目标账号"} 已有外部运行中实例（疑似浏览器网页端占用，已保护未擅自强杀）。`;
      }
    }

    const vUsed = Number(rt.vram_used_mb || 0);
    const vTot = Number(rt.vram_total_mb || 0);
    $("#vram-text").textContent = `${vUsed} / ${vTot} MiB`;
    $("#vram-fill").style.width = vTot > 0 ? `${Math.min(100, Math.round((vUsed / vTot) * 100))}%` : "0%";

    const rUsed = Number(rt.ram_used_gb || 0);
    const rTot = Number(rt.ram_total_gb || 0);
    $("#ram-text").textContent = `${rUsed.toFixed(1)} / ${rTot.toFixed(1)} GB`;
    $("#ram-fill").style.width = rTot > 0 ? `${Math.min(100, Math.round((rUsed / rTot) * 100))}%` : "0%";

    const meta = $("#telemetry-meta");
    meta.replaceChildren();
    const isNgramActive = ["ngram-simple", "ngram-mod"].includes(rt.mtp_mode) || ["ngram-simple", "ngram-mod"].includes(rt.spec_type);
    const activeNgramName = (rt.mtp_mode === "ngram-mod" || rt.spec_type === "ngram-mod") ? "ngram-mod" : "ngram-simple";
    const isDflash2Active = rt.spec_type === "draft-dflash2";
    const isDflashActive = isDflash2Active || rt.spec_type === "draft-dflash" || String(rt.mtp_model_file || "").toLowerCase().includes("dflash");
    const isDsparkActive = rt.spec_type === "draft-dspark" || String(rt.mtp_model_file || "").toLowerCase().includes("dspark");
    const isEagle3Active = rt.spec_type === "draft-eagle3" || String(rt.mtp_model_file || "").toLowerCase().includes("eagle3");
    const mtpModeTag = rt.mtp_mode === "external" ? (isDflash2Active ? "DFlash2外挂" : (isDflashActive ? "DFlash外挂" : "外挂")) : "内置";
    const mtpLabel = rt.mtp_enabled
      ? (isNgramActive ? `${activeNgramName} n=${rt.mtp_draft_max || 64} (零显存)` : (isDflash2Active ? `DFlash2 n=${rt.mtp_draft_max || 7} (块扩散)` : (isDflashActive ? `DFlash n=${rt.mtp_draft_max || 7} (块扩散)` : (isDsparkActive ? `DSpark n=${rt.mtp_draft_max || 2} (外挂)` : (isEagle3Active ? `EAGLE-3 n=${rt.mtp_draft_max || 3} (外挂)` : `MTP n=${rt.mtp_draft_max || 3} (${mtpModeTag})`)))))
      : (rt.ready ? "标准解码（未启用/已降级）" : (Number(rt.mtp_draft_max || 0) > 0 ? (isNgramActive ? `计划 ${activeNgramName} n=${rt.mtp_draft_max}` : (isDsparkActive ? `计划 DSpark n=${rt.mtp_draft_max}` : (isEagle3Active ? `计划 EAGLE-3 n=${rt.mtp_draft_max}` : `计划 MTP n=${rt.mtp_draft_max}`))) : "标准解码"));
    const moeLabel = rt.moe_cache_enabled
      ? (Number(rt.moe_cache_mib || 0) > 0 ? `开启 (${rt.moe_cache_mib} MiB)` : "开启 (自动估算)")
      : "关闭 (全显存)";
    const reuseLabel = Number(rt.cache_reuse_active || 0) > 0 ? `reuse=${rt.cache_reuse_active}` : "reuse=关";
    const npLabel = `np=${Number(rt.n_parallel || 1)}`;
    const strataSubTag = rt.strata_mode === "native_strata"
      ? `原生 .strata (${rt.strata_build || "Compact"})`
      : (rt.strata_mode === "gguf" ? "GGUF 自动装配" : "动态 MoE");
    const engineDisplay = rt.engine === "strata" ? `Strata Beta · ${strataSubTag}` : (rt.llama_tag || "b13721");
    const transportDisplay = rt.transport === "pro_ssh" ? "pro_ssh (Beta)" : (rt.transport || "-");
    const strataAccelTag = rt.engine === "strata"
      ? (
        rt.strata_drafting === "off"
          ? "标准解码"
          : ((rt.mtp_mode === "dflash2" || rt.strata_drafting === "dflash2")
            ? "DFlash2 块并行"
            : (rt.mtp_enabled
              ? `MTP spec=${rt.strata_mtp_spec || rt.mtp_draft_max || 2}`
              : "标准解码"))
      )
      : mtpLabel;
    const isIdleRuntime = !rt.ready && (!rt.stage || rt.stage === "idle");
    const activeCtxPreview = Number($("#deploy-ctx")?.value || rt.ctx_size || 16384);
    const activeKvPreview = $("#deploy-kv-cache")?.value || rt.kv_cache_type || "k8v4";
    const activeVisPreview = Boolean($("#deploy-vision")?.checked);
    const activeSampPreview = $("#deploy-sampling")?.value || rt.sampling_profile || "coding";
    const activeModelPreview = getActiveModelId();
    const pairs = isIdleRuntime
      ? [
          ["运行模式", `${state.runtimeMode || rt.mode || "free"}（待启动）`],
          ["传输通道", "-"],
          ["账号 / 端点", "-"],
          ["待部署模型", `待部署（左侧已选：${activeModelPreview}）`],
          ["引擎 / 加速", `${engineDisplay} · 待启动`],
          ["预计上下文 / KV", `${activeCtxPreview} · ${activeKvPreview}`],
          ["MoE 专家缓存", moeLabel],
          ["前缀复用 / 槽位", `${reuseLabel} · ${npLabel}`],
          ["采样 / 视觉", `${activeSampPreview === "coding" ? "编码 Agent" : "通用对话"} · ${activeVisPreview ? "含视觉" : "纯文本"}`],
          ["Pro 自动止费", state.runtimeMode === "pro" ? `${$("#deploy-pro-idle")?.value || 30} 分钟闲置停机` : "不适用"],
        ]
      : [
          ["运行模式", rt.mode || "-"],
          ["传输通道", transportDisplay],
          ["账号 / 端点", rt.account || rt.base_url || "-"],
          ["模型别名", rt.lora_file ? `${rt.model || "qwen4-35b-a3b"} + LoRA` : (rt.model || "qwen4-35b-a3b")],
          ["引擎 / 加速", `${engineDisplay} · ${strataAccelTag}`],
          ["上下文 / KV", `${rt.ctx_size || 8192} · ${rt.kv_cache_type || "q8_0"} (草稿同步)`],
          ["MoE 专家缓存", moeLabel],
          ["前缀复用 / 槽位", `${reuseLabel} · ${npLabel}`],
          ["采样 / 视觉", `${rt.sampling_profile === "coding" ? "编码 Agent" : "通用对话"} · ${rt.enable_vision ? "含视觉" : "纯文本"}`],
          ["Pro 自动止费", rt.pro_auto_stop_remaining_sec != null ? `${Math.ceil(rt.pro_auto_stop_remaining_sec / 60)} 分钟后` : "不适用"],
        ];
    for (const [k, v] of pairs) {
      const box = document.createElement("div");
      box.className = "meta-kv";
      const kEl = document.createElement("div");
      kEl.className = "muted-text";
      kEl.textContent = k;
      const vEl = document.createElement("strong");
      vEl.textContent = String(v);
      box.append(kEl, vEl);
      meta.appendChild(box);
    }
    const benchBtn = $("#btn-run-benchmark");
    if (benchBtn) {
      benchBtn.disabled = Boolean(state.benchmarkRunning || !rt.ready);
    }
  }

  function renderBenchmarks() {
    const tbody = $("#benchmark-tbody");
    if (!tbody) return;
    tbody.replaceChildren();
    const list = Array.isArray(state.benchmarks) ? state.benchmarks : [];
    if (list.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 8;
      td.className = "bench-empty";
      td.textContent = "暂无实机测速记录。部署就绪后点击「⚡ 运行测速」即可生成横向对比。";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    for (const rec of list) {
      const sn = rec.snapshot || {};
      const sm = rec.summary || {};
      const tr = document.createElement("tr");

      const th = document.createElement("th");
      th.scope = "row";
      if (sn.engine === "strata") {
        const sBuild = sn.strata_build ? `Strata ${sn.strata_build}` : "Strata";
        const sDraft = sn.strata_drafting === "off"
          ? "无草稿"
          : ((sn.mtp_mode === "dflash2" || sn.strata_drafting === "dflash2")
            ? "DFlash2"
            : (sn.mtp_enabled ? `MTP${sn.strata_mtp_spec || sn.mtp_draft_max || 2}` : "无草稿"));
        th.textContent = `${sBuild} · ${sn.kv_cache_type || "q4_0"} · ${sDraft}`;
      } else {
        const mtpPart = sn.mtp_enabled
          ? ((sn.mtp_mode === "ngram-mod" || sn.spec_type === "ngram-mod")
            ? `ngramMod${sn.mtp_draft_max || 64}`
            : ((sn.mtp_mode === "ngram-simple" || sn.spec_type === "ngram-simple")
              ? `ngram${sn.mtp_draft_max || 64}`
              : (sn.spec_type === "draft-dflash2"
                ? `DFlash2${sn.mtp_draft_max || 7}`
                : (sn.spec_type === "draft-dflash"
                  ? `DFlash${sn.mtp_draft_max || 7}`
                  : (sn.spec_type === "draft-dspark"
                    ? `DSpark${sn.mtp_draft_max || 2}外挂`
                    : (sn.spec_type === "draft-eagle3"
                      ? `EAGLE3_${sn.mtp_draft_max || 3}外挂`
                      : `MTP${sn.mtp_draft_max || 3}${sn.mtp_mode === "external" ? "外挂" : ""}`))))))
          : "无MTP";
        const moePart = sn.moe_cache_enabled ? ` · MoE${sn.moe_cache_mib || "auto"}` : "";
        th.textContent = `${sn.quant || sn.model || "direct"} · ${sn.kv_cache_type || "-"} · ${mtpPart}${moePart}`;
      }
      th.title = `${rec.created_at || ""} | ${sn.gpu_name || ""} | ctx=${sn.ctx_size || "-"} | ${sn.engine === "strata" ? "Strata" : (sn.llama_tag || "")} | np=${sn.n_parallel || 1}`;
      tr.appendChild(th);

      const cells = [
        sm.ttft_ms != null ? `${Math.round(Number(sm.ttft_ms))} ms` : "-",
        Number(sm.prefill_tps || 0) > 0 ? `${Number(sm.prefill_tps).toFixed(1)} t/s` : "-",
        Number(sm.decode_tps || 0) > 0 ? `${Number(sm.decode_tps).toFixed(1)} t/s` : "-",
        Number(sm.code_decode_tps || 0) > 0 ? `${Number(sm.code_decode_tps).toFixed(1)} t/s` : "-",
        sm.mtp_acceptance_pct != null ? `${Number(sm.mtp_acceptance_pct).toFixed(1)}%` : "-",
        Number(sm.cache_reuse_hit || 0) > 0 ? `${sm.cache_reuse_hit} tok` : "0",
        Number(sn.vram_total_mb || 0) > 0
          ? `${(Number(sn.vram_used_mb || 0) / 1024).toFixed(1)}G / ${Number(sn.ram_used_gb || 0).toFixed(1)}G`
          : "-",
      ];
      for (const txt of cells) {
        const td = document.createElement("td");
        td.textContent = txt;
        tr.appendChild(td);
      }
      tbody.appendChild(tr);
    }
  }

  async function loadBenchmarks() {
    try {
      const res = await apiJson("/api/runtime/benchmarks");
      state.benchmarks = Array.isArray(res.records) ? res.records : [];
      renderBenchmarks();
    } catch {
      // ignore load errors
    }
  }

  async function runRuntimeBenchmark() {
    if (state.benchmarkRunning) return;
    if (!state.runtime?.ready) {
      toast("请先等待模型部署就绪或直连外部端点后再测速");
      return;
    }
    state.benchmarkRunning = true;
    const btn = $("#btn-run-benchmark");
    const statusEl = $("#benchmark-status");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "⏳ 测速中...";
    }
    if (statusEl) {
      statusEl.textContent = "正在依次执行 3 段标准探针（短对话 → 代码生成 → 同前缀缓存复用），请稍候约 10~30 秒...";
    }
    try {
      const res = await apiJson("/api/runtime/benchmark", { method: "POST" });
      state.benchmarks = Array.isArray(res.records) ? res.records : (res.record ? [res.record, ...state.benchmarks] : state.benchmarks);
      renderBenchmarks();
      const sm = res.record?.summary || {};
      const mtpTxt = sm.mtp_acceptance_pct != null ? ` · MTP 接受率 ${sm.mtp_acceptance_pct}%` : "";
      const cacheTxt = Number(sm.cache_reuse_hit || 0) > 0 ? ` · 前缀命中 ${sm.cache_reuse_hit} tok` : "";
      const summaryMsg = `✅ 测速完成：对话 ${sm.decode_tps ?? "-"} tok/s · 代码 ${sm.code_decode_tps ?? "-"} tok/s · Prefill ${sm.prefill_tps ?? "-"} tok/s · TTFT ${Math.round(Number(sm.ttft_ms || 0))} ms${mtpTxt}${cacheTxt}`;
      if (statusEl) statusEl.textContent = summaryMsg;
      toast("实机测速已完成并写入对比表");
    } catch (err) {
      if (statusEl) statusEl.textContent = `❌ 测速失败：${err.message}`;
      toast(`测速失败：${err.message}`);
    } finally {
      state.benchmarkRunning = false;
      if (btn) {
        btn.textContent = "⚡ 运行测速";
        btn.disabled = !state.runtime?.ready;
      }
    }
  }

  async function clearRuntimeBenchmarks() {
    const ok = await confirmAction("清空测速记录", "确定清空所有历史实机测速对比记录？");
    if (!ok) return;
    try {
      await apiJson("/api/runtime/benchmarks", { method: "DELETE" });
      state.benchmarks = [];
      renderBenchmarks();
      toast("已清空历史测速记录");
    } catch (err) {
      toast(`清空失败：${err.message}`);
    }
  }

  function hasSelectionInside(box) {
    const sel = window.getSelection();
    if (!sel || sel.isCollapsed) return false;
    return box.contains(sel.anchorNode) || box.contains(sel.focusNode);
  }

  function isNearBottom(box, threshold = 40) {
    return box.scrollHeight - box.scrollTop - box.clientHeight < threshold;
  }

  function appendRuntimeLogs(entries) {
    if (!Array.isArray(entries) || entries.length === 0) return;
    const box = $("#runtime-log-box");
    const nearBottom = isNearBottom(box, 36);

    for (const item of entries) {
      state.logEntries.push(item);
      const line = document.createElement("div");
      line.className = `log-line ${item.level || "info"}`;
      line.dataset.plain = `[${item.ts}] ${item.plain}`;
      line.dataset.raw = `[${item.ts}] ${item.raw}`;
      line.textContent = state.logMode === "plain" ? line.dataset.plain : line.dataset.raw;
      box.appendChild(line);
    }
    while (state.logEntries.length > 600) {
      state.logEntries.shift();
      if (box.firstElementChild) box.firstElementChild.remove();
    }
    if (!state.logPaused && nearBottom && !hasSelectionInside(box)) {
      box.scrollTop = box.scrollHeight;
    }
  }

  let _healthPollTick = 0;

  async function checkHealthBanner() {
    try {
      const h = await apiJson("/api/health");
      const rb = $("#restartBanner");
      if (rb) {
        rb.hidden = !Boolean(h.buildStale ?? h.build_stale ?? h.needs_restart);
      }
      const cliVer = h.cli_version;
      if (cliVer && cliVer.outdated) {
        const banner = $("#cli-version-banner");
        const txt = $("#cli-version-text");
        if (txt) txt.textContent = `当前 v${cliVer.version}`;
        if (banner) banner.hidden = false;
      }
    } catch {
      // ignore transient health probe failure
    }
  }

  function markIntentionalShutdown(msg) {
    state.intentionalShutdown = true;
    const rb = $("#restartBanner");
    if (rb) rb.hidden = true;
    const badge = $("#status-badge");
    if (badge) {
      badge.textContent = "已安全退出";
      badge.className = "badge badge-idle";
    }
    const msgEl = $("#telemetry-message");
    if (msgEl) msgEl.textContent = msg || "后台服务已安全退出，可关闭此窗口并重新双击 run-gui.vbs 启动。";
  }

  async function pollRuntimeAndLogs() {
    if (state.intentionalShutdown) return;
    try {
      const [stRes, logRes] = await Promise.all([
        apiJson("/api/runtime/status"),
        apiJson(`/api/runtime/logs?since=${state.logSeq}`),
      ]);
      if (state.intentionalShutdown) return;
      if (stRes.status) updateRuntimeUI(stRes.status);
      if (logRes.last_seq > state.logSeq) {
        state.logSeq = logRes.last_seq;
        appendRuntimeLogs(logRes.logs || []);
      }
      _pollFailCount = 0;
      setLocalBackendDown(false);
      _healthPollTick += 1;
      if (_healthPollTick % 15 === 0) {
        checkHealthBanner();
      }
    } catch {
      if (state.intentionalShutdown) return;
      // tolerate transient blips; 3 consecutive failures (~10s) = local backend gone
      _pollFailCount += 1;
      if (_pollFailCount >= 3) setLocalBackendDown(true);
    }
  }

  async function refreshAccounts(refreshRemote = false) {
    try {
      const res = await apiJson(`/api/accounts?refresh=${refreshRemote ? "true" : "false"}`);
      state.accounts = res.accounts || [];
      state.accountsLoaded = true;
      renderAccountList();
      syncDriveAccountOptions();
    } catch (err) {
      const host = $("#account-list");
      host.replaceChildren();
      const box = document.createElement("div");
      box.className = "notice-box";
      box.textContent = `Colab Bridge 暂不可用：${err.message}（你仍可切换「本地 / 云端直连」模式）`;
      host.appendChild(box);
    }
  }

  // ==================== Chat Studio ====================
  async function loadChats() {
    const res = await apiJson("/api/chats");
    state.chats = res.chats || [];
    if (state.chats.length === 0) {
      const created = await apiJson("/api/chats", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      state.chats = [created.chat];
      state.activeChatId = created.chat.id;
    } else if (!state.activeChatId || !state.chats.some((c) => c.id === state.activeChatId)) {
      state.activeChatId = state.chats[0].id;
    }
    renderChatList();
    await loadActiveChat();
  }

  function renderChatList() {
    const host = $("#chat-list");
    host.replaceChildren();
    for (const c of state.chats) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `chat-item ${c.id === state.activeChatId ? "active" : ""}`;
      const title = document.createElement("div");
      title.className = "chat-item-title";
      title.textContent = c.title || "未命名对话";
      const meta = document.createElement("div");
      meta.className = "chat-item-meta";
      meta.textContent = `${c.message_count || 0} 条消息`;
      btn.append(title, meta);
      btn.addEventListener("click", () => {
        if (state.chatAbort) {
          state.chatAbort.abort();
        }
        state.activeChatId = c.id;
        renderChatList();
        loadActiveChat();
      });
      host.appendChild(btn);
    }
  }

  function createMessageNode(role, content, meta = null) {
    const row = document.createElement("div");
    row.className = `msg-row ${role}`;
    const lbl = document.createElement("div");
    lbl.className = "msg-role";
    const botLabel = meta && meta.model ? formatModelDisplayName(meta.model) : getActiveModelDisplayName();
    lbl.textContent = role === "user" ? "👤 你" : `🤖 ${botLabel}`;

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";

    if (Array.isArray(content)) {
      const imgWrap = document.createElement("div");
      imgWrap.className = "msg-images";
      const texts = [];
      for (const part of content) {
        if (part.type === "image_url" && part.image_url?.url) {
          const img = document.createElement("img");
          img.src = part.image_url.url;
          img.alt = "附件图片";
          imgWrap.appendChild(img);
        } else if (part.type === "text") {
          texts.push(part.text || "");
        }
      }
      if (imgWrap.childElementCount > 0) bubble.appendChild(imgWrap);
      const txtBox = document.createElement("div");
      if (role === "user") txtBox.textContent = texts.join("\n");
      else renderMarkdownInto(txtBox, texts.join("\n"), meta?.reasoning || "");
      bubble.appendChild(txtBox);
    } else if (role === "user") {
      bubble.style.whiteSpace = "pre-wrap";
      bubble.textContent = String(content || "");
    } else {
      renderMarkdownInto(bubble, String(content || ""), meta?.reasoning || "");
    }

    row.append(lbl, bubble);
    if (meta && meta.aborted) {
      const ab = document.createElement("div");
      ab.className = "muted-text";
      ab.textContent = "⏹ 已中止生成（已保留部分输出）";
      row.appendChild(ab);
    }
    if (meta && meta.timings && meta.timings.predicted_per_second) {
      const sp = document.createElement("div");
      sp.className = "muted-text";
      sp.textContent = `Prefill ${Number(meta.timings.prompt_per_second || 0).toFixed(1)} tok/s · Decode ${Number(meta.timings.predicted_per_second).toFixed(1)} tok/s`;
      row.appendChild(sp);
    }
    return { row, bubble };
  }

  async function loadActiveChat() {
    if (!state.activeChatId) return;
    const res = await apiJson(`/api/chats/${encodeURIComponent(state.activeChatId)}`);
    const chat = res.chat;
    $("#active-chat-title").textContent = chat.title || "新对话";
    $("#chat-system-prompt").value = chat.system_prompt || "";
    const activeIds = Array.isArray(chat.active_doc_ids) ? chat.active_doc_ids : [];
    state.pendingDocs = activeIds
      .map((did) => state.parsedDocs.find((d) => d.doc_id === did))
      .filter(Boolean);
    renderPendingDocChips();

    const msgBox = $("#chat-messages");
    msgBox.replaceChildren();
    if (!chat.messages || chat.messages.length === 0) {
      const empty = document.createElement("div");
      empty.className = "empty-state";
      const h2 = document.createElement("h2");
      h2.id = "chat-empty-title";
      h2.textContent = `开始与 ${getActiveModelDisplayName()} 对话`;
      const p = document.createElement("p");
      p.textContent = "支持文本流式推理、图片视觉理解、以及短视频自动关键帧分析。";
      empty.append(h2, p);
      msgBox.appendChild(empty);
      return;
    }
    for (const m of chat.messages) {
      msgBox.appendChild(createMessageNode(m.role, m.content, m.meta).row);
    }
    msgBox.scrollTop = msgBox.scrollHeight;
  }

  function renderPendingAttachments() {
    const strip = $("#chat-attachments");
    strip.replaceChildren();
    strip.hidden = state.pendingImages.length === 0;
    state.pendingImages.forEach((url, idx) => {
      const box = document.createElement("div");
      box.className = "att-thumb";
      const img = document.createElement("img");
      img.src = url;
      img.alt = `待发送图片 ${idx + 1}`;
      const rm = document.createElement("button");
      rm.type = "button";
      rm.className = "att-remove";
      rm.textContent = "×";
      rm.addEventListener("click", () => {
        state.pendingImages.splice(idx, 1);
        renderPendingAttachments();
      });
      box.append(img, rm);
      strip.appendChild(box);
    });
  }

  function safeParseSseData(rawLine) {
    const ln = String(rawLine || "").trim();
    if (!ln.startsWith("data:")) return null;
    const raw = ln.slice(5).trim();
    if (!raw || raw === "[DONE]") return null;
    try {
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null;
    } catch {
      return null;
    }
  }

  function isImageFile(file) {
    if (!file) return false;
    if (file.type && file.type.startsWith("image/")) return true;
    return /\.(png|jpe?g|webp|gif)$/i.test(file.name || "");
  }

  function isVideoFile(file) {
    if (!file) return false;
    if (file.type && file.type.startsWith("video/")) return true;
    return /\.(mp4|mov|webm|mkv|avi)$/i.test(file.name || "");
  }

  function addImageFile(file, quietCap = false) {
    if (!isImageFile(file)) return false;
    if (state.pendingImages.length >= 8) {
      if (!quietCap) toast("单条消息最多附加 8 张图片");
      return false;
    }
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string" && state.pendingImages.length < 8) {
        state.pendingImages.push(reader.result);
        renderPendingAttachments();
      }
    };
    reader.readAsDataURL(file);
    return true;
  }

  async function handleVideoFile(file) {
    if (!file) return;
    $("#media-hint").textContent = "正在通过 FFmpeg 抽取视频关键帧...";
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await apiJson("/api/media/extract-video-frames?max_frames=4", { method: "POST", body: fd });
      for (const fr of res.frames || []) {
        if (fr.data_url && state.pendingImages.length < 8) state.pendingImages.push(fr.data_url);
      }
      renderPendingAttachments();
      $("#media-hint").textContent = `已抽取 ${(res.frames || []).length} 帧关键帧`;
    } catch (err) {
      $("#media-hint").textContent = "";
      toast(`抽帧失败：${err.message}`);
    }
  }

  async function handleDroppedChatFiles(fileList) {
    const files = Array.from(fileList || []);
    if (files.length === 0) return;
    let handled = 0;
    let skipped = 0;
    let hitCap = false;
    for (const file of files) {
      if (isImageFile(file)) {
        if (addImageFile(file, true)) handled += 1;
        else hitCap = true;
      } else if (isVideoFile(file)) {
        handled += 1;
        await handleVideoFile(file);
      } else if (isDocFile(file)) {
        handled += 1;
        await handleDocumentFile(file, true);
      } else {
        skipped += 1;
      }
    }
    if (hitCap) {
      toast("单条消息最多附加 8 张图片，超出部分已忽略");
    }
    if (handled === 0 && !hitCap) {
      toast("仅支持拖入图片、短视频或 PDF/Word/Excel/PPT/文本文件");
    } else if (skipped > 0) {
      toast(`已忽略 ${skipped} 个暂不支持的文件`);
    }
  }

  function extractFilenameFromDisposition(disposition, fallbackName) {
    const raw = String(disposition || "");
    const starMatch = /filename\*\s*=\s*UTF-8''([^;\r\n]+)/i.exec(raw);
    if (starMatch && starMatch[1]) {
      try {
        return decodeURIComponent(starMatch[1].trim());
      } catch {
        // fall through to ASCII filename
      }
    }
    const basicMatch = /filename\s*=\s*"([^"]+)"/i.exec(raw) || /filename\s*=\s*([^;\r\n]+)/i.exec(raw);
    if (basicMatch && basicMatch[1]) {
      return basicMatch[1].trim();
    }
    return fallbackName;
  }

  async function triggerChatExport(fmt) {
    if (!state.activeChatId) return;
    const ext = fmt === "json" ? "json" : "md";
    const url = `/api/chats/${encodeURIComponent(state.activeChatId)}/export?fmt=${encodeURIComponent(ext)}`;
    try {
      const resp = await fetch(url);
      if (!resp.ok) {
        const errData = await resp.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${resp.status}`);
      }
      const blob = await resp.blob();
      const filename = extractFilenameFromDisposition(
        resp.headers.get("content-disposition"),
        `${state.activeChatId}.${ext}`,
      );
      const blobUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = blobUrl;
      a.download = filename;
      a.style.display = "none";
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(blobUrl), 1500);
      toast(`已导出 ${ext.toUpperCase()}：${filename}`);
    } catch (err) {
      toast(`导出失败：${err.message}`);
    }
  }

  async function sendChatMessage(ev) {
    ev.preventDefault();
    if (state.chatAbort) return;
    const inputEl = $("#chat-input");
    const text = inputEl.value.trim();
    const images = [...state.pendingImages];
    const docs = [...state.pendingDocs];
    const docIds = docs.map((d) => d.doc_id);
    if (!text && images.length === 0 && docIds.length === 0) return;

    if (!state.activeChatId) await loadChats();
    const msgBox = $("#chat-messages");
    const empty = msgBox.querySelector(".empty-state");
    if (empty) empty.remove();

    const docLabel = docs.length > 0 ? `[📎 附件文档: ${docs.map((d) => d.name).join(", ")}]\n` : "";
    const displayText = (docLabel + text).trim();
    const userContent = images.length > 0
      ? [
          ...(displayText ? [{ type: "text", text: displayText }] : []),
          ...images.map((url) => ({ type: "image_url", image_url: { url } })),
        ]
      : displayText;
    msgBox.appendChild(createMessageNode("user", userContent).row);

    const { row: aRow, bubble: aBubble } = createMessageNode("assistant", "思考中...");
    msgBox.appendChild(aRow);
    msgBox.scrollTop = msgBox.scrollHeight;

    inputEl.value = "";
    state.pendingImages = [];
    renderPendingAttachments();
    renderPendingDocChips();

    const ctrl = new AbortController();
    state.chatAbort = ctrl;
    $("#btn-send-chat").hidden = true;
    $("#btn-stop-chat").hidden = false;

    let accText = "";
    let accReasoning = "";
    try {
      const resp = await fetch(`/api/chats/${encodeURIComponent(state.activeChatId)}/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          text,
          images,
          doc_ids: docIds,
          system_prompt: $("#chat-system-prompt").value,
          temperature: Number($("#chat-temp").value || 0.7),
          max_tokens: Number($("#chat-max-tokens").value || 4096),
          thinking_mode: $("#chat-thinking-mode")?.value || "auto",
        }),
      });
      if (!resp.ok || !resp.body) {
        const errObj = await resp.json().catch(() => ({}));
        throw new Error(errObj.detail || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      const handleSseLine = (rawLine) => {
        const payload = safeParseSseData(rawLine);
        if (!payload) return;
        const shouldScroll = isNearBottom(msgBox, 48) && !hasSelectionInside(msgBox);
        if (payload.type === "reasoning") {
          accReasoning += payload.delta || "";
          renderMarkdownInto(aBubble, accText, accReasoning);
          if (shouldScroll) msgBox.scrollTop = msgBox.scrollHeight;
        } else if (payload.type === "delta") {
          accText += payload.delta || "";
          renderMarkdownInto(aBubble, accText, accReasoning);
          if (shouldScroll) msgBox.scrollTop = msgBox.scrollHeight;
        } else if (payload.type === "error") {
          throw new Error(payload.error || "流式推理异常");
        } else if (payload.type === "done" && payload.meta?.timings?.predicted_per_second) {
          $("#chat-speed-badge").textContent = `${Number(payload.meta.timings.predicted_per_second).toFixed(1)} tok/s`;
        }
      };
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buf += decoder.decode();
          break;
        }
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const rawLine of lines) handleSseLine(rawLine);
      }
      if (buf.trim()) {
        for (const rawLine of buf.split("\n")) handleSseLine(rawLine);
      }
      const listRes = await apiJson("/api/chats");
      state.chats = listRes.chats || [];
      renderChatList();
      const activeMeta = state.chats.find((c) => c.id === state.activeChatId);
      if (activeMeta) $("#active-chat-title").textContent = activeMeta.title;
    } catch (err) {
      if (err.name === "AbortError") {
        const hasPartial = Boolean(accText || accReasoning);
        if (!hasPartial) {
          aBubble.textContent = "⏹ 已中止生成";
          toast("已中止生成");
        } else {
          toast("已中止生成（已保留当前输出）");
          const abNote = document.createElement("div");
          abNote.className = "muted-text";
          abNote.textContent = "⏹ 已中止生成（已保留部分输出）";
          aRow.appendChild(abNote);
        }
        setTimeout(() => {
          apiJson("/api/chats")
            .then((listRes) => {
              state.chats = listRes.chats || [];
              renderChatList();
              const activeMeta = state.chats.find((c) => c.id === state.activeChatId);
              if (activeMeta) $("#active-chat-title").textContent = activeMeta.title;
            })
            .catch(() => {});
        }, 250);
      } else {
        aBubble.textContent = `❌ ${err.message}`;
      }
    } finally {
      state.chatAbort = null;
      $("#btn-send-chat").hidden = false;
      $("#btn-stop-chat").hidden = true;
    }
  }

  // ==================== Agent Workbench ====================
  async function loadAgentTools() {
    const res = await apiJson("/api/agent/tools");
    state.agentTools = res.tools || [];
    const host = $("#agent-tools-list");
    host.replaceChildren();
    for (const t of state.agentTools) {
      const label = document.createElement("label");
      label.className = "tool-toggle";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.name = "agent-tool";
      cb.value = t.name;
      cb.checked = t.default_enabled !== false;
      const info = document.createElement("div");
      const title = document.createElement("strong");
      title.textContent = `${t.label} (${t.name})`;
      const desc = document.createElement("div");
      desc.className = "muted-text";
      desc.textContent = t.description;
      info.append(title, desc);
      label.append(cb, info);
      host.appendChild(label);
    }
  }

  async function refreshSandboxFiles() {
    try {
      const res = await apiJson("/api/agent/sandbox");
      const host = $("#sandbox-file-list");
      host.replaceChildren();
      const files = res.result?.files || [];
      if (files.length === 0) {
        const empty = document.createElement("div");
        empty.className = "muted-text";
        empty.textContent = "沙箱暂无文件（可上传文本或让 Agent 写入笔记）";
        host.appendChild(empty);
        return;
      }
      for (const f of files) {
        const row = document.createElement("div");
        row.className = "sandbox-file-row";
        const name = document.createElement("span");
        name.textContent = f.path;
        const size = document.createElement("span");
        size.className = "muted-text";
        size.textContent = `${f.size_bytes} B`;
        row.append(name, size);
        host.appendChild(row);
      }
    } catch {
      // ignore
    }
  }

  function appendAgentCard(cls, title, bodyText, isMarkdown = false) {
    const host = $("#agent-timeline");
    const shouldScroll = isNearBottom(host, 48) && !hasSelectionInside(host);
    const empty = host.querySelector(".empty-state");
    if (empty) empty.remove();
    const card = document.createElement("div");
    card.className = `panel-card step-card ${cls}`;
    const head = document.createElement("strong");
    head.textContent = title;
    card.appendChild(head);
    if (isMarkdown) {
      const mdBox = document.createElement("div");
      renderMarkdownInto(mdBox, bodyText);
      card.appendChild(mdBox);
    } else {
      const pre = document.createElement("pre");
      pre.className = "step-pre";
      pre.textContent = bodyText;
      card.appendChild(pre);
    }
    host.appendChild(card);
    if (shouldScroll) host.scrollTop = host.scrollHeight;
  }

  async function runAgentTask() {
    if (state.agentRunning) return;
    const task = $("#agent-task-input").value.trim();
    if (!task) {
      toast("请先输入 Agent 任务指令");
      return;
    }
    const enabledTools = $$('input[name="agent-tool"]:checked').map((el) => el.value);
    const ctrl = new AbortController();
    const runId = typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
      ? crypto.randomUUID()
      : `agent_${Date.now()}_${Math.random().toString(16).slice(2, 10)}`;
    state.agentRunning = true;
    state.agentAbort = ctrl;
    state.agentRunId = runId;
    $("#btn-run-agent").disabled = true;
    $("#btn-stop-agent").hidden = false;
    appendAgentCard("", `🎯 任务开始（已启用 ${enabledTools.length} 个工具）`, task);

    let sawCancelled = false;
    try {
      const resp = await fetch("/api/agent/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: ctrl.signal,
        body: JSON.stringify({
          run_id: runId,
          task,
          enabled_tools: enabledTools,
          max_steps: Number($("#agent-max-steps").value || 6),
          temperature: Number($("#agent-temp").value || 0.4),
        }),
      });
      if (!resp.ok || !resp.body) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buf = "";
      const handleAgentLine = (rawLine) => {
        const ev = safeParseSseData(rawLine);
        if (!ev) return;
        if (ev.type === "agent_start" && ev.run_id) {
          state.agentRunId = ev.run_id;
        } else if (ev.type === "thought") {
          appendAgentCard("", `💭 第 ${ev.step} 步思考`, ev.content || "");
        } else if (ev.type === "tool_call") {
          appendAgentCard("tool", `🛠️ 第 ${ev.step} 步调用工具：${ev.name}`, JSON.stringify(ev.arguments || {}, null, 2));
        } else if (ev.type === "tool_result") {
          appendAgentCard("result", `📦 工具返回：${ev.name}`, JSON.stringify(ev.output || {}, null, 2));
          refreshSandboxFiles();
        } else if (ev.type === "final_answer") {
          appendAgentCard("answer", "✅ Agent 最终结论", ev.content || "", true);
        } else if (ev.type === "cancelled") {
          sawCancelled = true;
          appendAgentCard("error", "⏹ 已中止执行", ev.message || "用户手动停止了本次 Agent 任务。");
          toast("已停止 Agent 执行");
        } else if (ev.type === "error") {
          appendAgentCard("error", "❌ 执行出错", ev.error || "未知错误");
        }
      };
      while (true) {
        const { done, value } = await reader.read();
        if (done) {
          buf += decoder.decode();
          break;
        }
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() || "";
        for (const rawLine of lines) handleAgentLine(rawLine);
      }
      if (buf.trim()) {
        for (const rawLine of buf.split("\n")) handleAgentLine(rawLine);
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (!sawCancelled) {
          appendAgentCard("error", "⏹ 已中止执行", "用户手动停止了本次 Agent 任务。");
          toast("已停止 Agent 执行");
        }
      } else {
        appendAgentCard("error", "❌ 请求失败", err.message);
      }
    } finally {
      state.agentRunning = false;
      state.agentAbort = null;
      state.agentRunId = null;
      $("#btn-run-agent").disabled = false;
      $("#btn-stop-agent").hidden = true;
    }
  }

  // ==================== API Gateway Snippets ====================
  function renderSnippets() {
    const oai = state.config.openai_base_url;
    const oll = state.config.ollama_base_url;
    const key = state.config.gateway_api_key || "not-needed";
    const curCtx = Number(state.runtime?.ctx_size || (state.runtimeMode === "pro" ? 65536 : 16384));
    const curModelId = getActiveModelId();
    const curModelLabel = getActiveModelDisplayName();
    $("#gw-openai-url").textContent = oai;
    if ($("#gw-anthropic-url")) $("#gw-anthropic-url").textContent = oll;
    $("#gw-ollama-url").textContent = oll;
    $("#gw-api-key").value = state.config.gateway_api_key || "";

    const snippets = [
      {
        title: "Codex CLI / Desktop (~/.codex/config.toml · 原生 Responses API)",
        code: `# 重要：请务必填写纯推理模型 ${curModelId}（勿选 -agent，避免双 Agent 冲突）\nmodel = "${curModelId}"\nmodel_provider = "colab_studio"\n\n[model_providers.colab_studio]\nname = "Colab Qwen4 Studio"\nbase_url = "${oai}"\nwire_api = "responses"\nenv_key = "COLAB_STUDIO_API_KEY"  # 如本机免密可随便设非空环境变量，如 not-needed`,
      },
      {
        title: "OpenCode (~/.config/opencode/opencode.json)",
        code: `{\n  "$schema": "https://opencode.ai/config.json",\n  "provider": {\n    "colab_studio": {\n      "npm": "@ai-sdk/openai-compatible",\n      "name": "Colab Qwen4 Studio",\n      "options": {\n        "baseURL": "${oai}",\n        "apiKey": "${key}",\n        "timeout": 300000\n      },\n      "models": {\n        "${curModelId}": {\n          "name": "${curModelLabel} (Colab)",\n          "limit": { "context": ${curCtx}, "output": ${curCtx >= 32768 ? 8192 : 4096} }\n        }\n      }\n    }\n  }\n}`,
      },
      {
        title: "Claude Code（PowerShell / Bash 原生 /v1/messages）",
        code: `# Windows PowerShell:\n$env:ANTHROPIC_BASE_URL="${oll}"\n$env:ANTHROPIC_API_KEY="${key}"\n$env:ANTHROPIC_MODEL="${curModelId}"\n$env:CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"\n$env:CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1"\nclaude\n\n# Linux / macOS / Git Bash:\nexport ANTHROPIC_BASE_URL="${oll}"\nexport ANTHROPIC_API_KEY="${key}"\nexport ANTHROPIC_MODEL="${curModelId}"\nexport CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1"\nexport CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS="1"\nclaude`,
      },
      {
        title: "Python OpenAI SDK（对话 & 内置 Agent）",
        code: `from openai import OpenAI\n\nclient = OpenAI(base_url="${oai}", api_key="${key}")\nresp = client.chat.completions.create(\n    model="${curModelId}",  # 无 tools 时改 ${curModelId}-agent 可直接触发内置 ReAct\n    messages=[{"role": "user", "content": "用三句话介绍你自己"}],\n)\nprint(resp.choices[0].message.content)`,
      },
      {
        title: "cURL (OpenAI / Responses / Anthropic 速测)",
        code: `# OpenAI Chat Completions\ncurl ${oai}/chat/completions -H "Content-Type: application/json" -H "Authorization: Bearer ${key}" \\\n  -d '{"model":"${curModelId}","stream":true,"messages":[{"role":"user","content":"你好"}]}'\n\n# OpenAI Responses (Codex)\ncurl ${oai}/responses -H "Content-Type: application/json" -H "Authorization: Bearer ${key}" \\\n  -d '{"model":"${curModelId}","input":"你好"}'`,
      },
      {
        title: "Ollama / Cline / Cherry Studio 填入参数",
        code: `OpenAI Base URL    : ${oai}\nAnthropic Base URL : ${oll}\nOllama Base URL    : ${oll}\nAPI Key            : ${key}\n编码/通用模型 ID   : ${curModelId}\n内置文档 Agent ID  : ${curModelId}-agent`,
      },
    ];

    const host = $("#snippet-grid");
    host.replaceChildren();
    for (const s of snippets) {
      const card = document.createElement("div");
      card.className = "snippet-card";
      const head = document.createElement("div");
      head.className = "snippet-head";
      const title = document.createElement("span");
      title.textContent = s.title;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-ghost btn-xs";
      btn.textContent = "复制";
      btn.addEventListener("click", () => copyText(s.code, `已复制：${s.title}`));
      head.append(title, btn);
      const pre = document.createElement("pre");
      pre.className = "snippet-code";
      pre.textContent = s.code;
      card.append(head, pre);
      host.appendChild(card);
    }
  }

  // ==================== Bind Events & Bootstrap ====================
  function bindEvents() {
    for (const btn of $$(".tab-btn")) {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    }
    for (const btn of $$(".mode-btn")) {
      btn.addEventListener("click", () => setRuntimeModeUI(btn.dataset.mode));
    }

    $("#btn-copy-oai-quick").addEventListener("click", () => copyText(state.config.openai_base_url, "已复制 OpenAI /v1 地址"));
    $("#btn-copy-codex-catalog")?.addEventListener("click", async () => {
      try {
        const res = await fetch("/api/gateway/codex-catalog");
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        await copyText(JSON.stringify(data, null, 2), "已复制精简版 Codex Catalog（可直接保存至 ~/.codex/model-catalogs/colab-qwen4-catalog.json）");
      } catch (e) {
        toast(`获取精简 Codex Catalog 失败: ${e.message}`, "error");
      }
    });
    for (const btn of $$("[data-copy-target]")) {
      btn.addEventListener("click", () => {
        const el = document.getElementById(btn.dataset.copyTarget);
        if (el) copyText(el.textContent.trim(), "已复制网关地址");
      });
    }

    // Chat events
    const thinkSel = $("#chat-thinking-mode");
    if (thinkSel) {
      const savedThink = localStorage.getItem("qwen4_chat_thinking_mode");
      if (savedThink && ["auto", "deep", "fast"].includes(savedThink)) {
        thinkSel.value = savedThink;
      }
      thinkSel.addEventListener("change", () => {
        try {
          localStorage.setItem("qwen4_chat_thinking_mode", thinkSel.value);
        } catch {}
      });
    }
    $("#btn-new-chat").addEventListener("click", async () => {
      const res = await apiJson("/api/chats", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ system_prompt: $("#chat-system-prompt").value }),
      });
      state.activeChatId = res.chat.id;
      await loadChats();
    });
    $("#btn-delete-chat").addEventListener("click", async () => {
      if (!state.activeChatId) return;
      const ok = await confirmAction("删除当前会话", "确定永久删除当前对话记录吗？此操作无法撤销。");
      if (!ok) return;
      await apiJson(`/api/chats/${encodeURIComponent(state.activeChatId)}`, { method: "DELETE" });
      state.activeChatId = null;
      await loadChats();
      toast("会话已删除");
    });
    $("#btn-export-chat").addEventListener("click", () => triggerChatExport("md"));
    $("#btn-export-chat-json").addEventListener("click", () => triggerChatExport("json"));
    $("#chat-preset-select").addEventListener("change", (e) => {
      const found = (state.config.system_presets || []).find((p) => p.id === e.target.value);
      if (found) $("#chat-system-prompt").value = found.prompt;
    });
    $("#chat-form").addEventListener("submit", sendChatMessage);
    $("#btn-stop-chat").addEventListener("click", () => state.chatAbort?.abort());
    $("#chat-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        $("#chat-form").requestSubmit();
      }
    });
    $("#chat-input").addEventListener("paste", (e) => {
      for (const item of e.clipboardData?.items || []) {
        if (item.type.startsWith("image/")) addImageFile(item.getAsFile());
      }
    });
    $("#chat-img-input").addEventListener("change", (e) => {
      for (const f of e.target.files || []) addImageFile(f);
      e.target.value = "";
    });
    $("#chat-vid-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      await handleVideoFile(file);
    });
    $("#chat-doc-input")?.addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      e.target.value = "";
      await handleDocumentFiles(files, true);
    });
    $("#btn-open-drive-chat")?.addEventListener("click", openDriveDialog);
    $("#btn-open-drive-agent")?.addEventListener("click", openDriveDialog);
    $("#btn-open-drive-runtime")?.addEventListener("click", (ev) => {
      ev.preventDefault();
      ev.stopPropagation();
      openDriveDialog();
    });
    $("#btn-refresh-docs")?.addEventListener("click", refreshParsedDocs);
    $("#btn-attach-all-docs")?.addEventListener("click", () => {
      if (!state.parsedDocs.length) {
        toast("暂无可附加的已解析文档");
        return;
      }
      let added = 0;
      for (const d of state.parsedDocs) {
        if (state.pendingDocs.length >= MAX_CHAT_DOCS) break;
        if (!state.pendingDocs.some((x) => x.doc_id === d.doc_id) && attachDocToChat(d, true)) {
          added += 1;
        }
      }
      toast(added > 0 ? `已附加 ${added} 份文档到对话（当前共 ${state.pendingDocs.length} 份）` : "全部文档均已在对话附件列表中");
    });
    $("#agent-doc-upload-input")?.addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      e.target.value = "";
      await handleDocumentFiles(files, false);
    });
    $("#drive-select-all")?.addEventListener("change", (e) => {
      const checked = Boolean(e.target.checked);
      state.driveSelected.clear();
      if (checked) {
        for (const f of state.driveFiles) state.driveSelected.set(f.id, f);
      }
      for (const cb of $$('#drive-file-list input[type="checkbox"]')) {
        cb.checked = checked;
      }
      updateDriveBatchButton();
    });
    $("#btn-drive-batch-parse")?.addEventListener("click", runBatchDriveIngest);

    // Model selector & HF repo inspector
    $("#deploy-model-preset")?.addEventListener("change", (e) => {
      const pid = e.target.value;
      const preset = state.modelPresets.find((p) => p.id === pid);
      const box = $("#model-inspect-result");
      if (box) box.hidden = true;
      state.inspectedRepo = null;
      if (preset) {
        const isPro = state.runtimeMode === "pro";
        $("#deploy-model-repo").value = preset.repo_id;
        const defQ = isPro ? preset.default_quant_pro : preset.default_quant_free;
        populateQuantOptions(preset.quants || [], defQ);
        const defMtpN = preset.default_mtp_draft_max !== undefined
          ? Number(preset.default_mtp_draft_max)
          : (preset.is_qwen4 ? 3 : 0);
        if ($("#deploy-mtp")) $("#deploy-mtp").value = String(defMtpN);
        const defMtpFile = isPro
          ? String(preset.default_mtp_file_pro || "")
          : String(preset.default_mtp_file_free || "");
        populateExternalMtpOptions(defMtpFile ? [defMtpFile] : [], preset.repo_id, defMtpFile);
        if (!preset.is_qwen4) {
          populateLoraOptions([], "", "");
        }
        syncV004ControlsUI();
      } else {
        $("#deploy-model-repo").focus();
      }
    });
    $("#btn-inspect-model")?.addEventListener("click", () => inspectModelRepo());
    $("#deploy-model-repo")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        inspectModelRepo();
      }
    });

    // Drive config & modal controls
    const saveDriveConfig = async (autoEnable = false) => {
      try {
        const res = await apiJson("/api/drive/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            drive_enabled: Boolean($("#drive-enabled-toggle")?.checked),
            drive_account: $("#drive-account-select")?.value || "auto",
            drive_root_folder: ($("#drive-root-folder")?.value || "ColabQwen4Studio").trim() || "ColabQwen4Studio",
            auto_enable: autoEnable,
          }),
        });
        if (res.saved) Object.assign(state.config, res.saved);
        if (res.status) renderDriveStatusUI(res.status);
        toast(autoEnable ? "Drive 状态检测完成" : "Drive 配置已保存");
      } catch (err) {
        toast(`保存 Drive 配置失败：${err.message}`);
      }
    };
    $("#drive-enabled-toggle")?.addEventListener("change", () => saveDriveConfig(false));
    $("#drive-account-select")?.addEventListener("change", () => saveDriveConfig(false));
    $("#btn-check-drive")?.addEventListener("click", () => saveDriveConfig(true));
    $("#btn-drive-refresh-files")?.addEventListener("click", loadDriveFilesInModal);
    $("#drive-include-all")?.addEventListener("change", loadDriveFilesInModal);
    $("#drive-search-input")?.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        loadDriveFilesInModal();
      }
    });
    $("#drive-upload-input")?.addEventListener("change", async (e) => {
      const files = Array.from(e.target.files || []);
      e.target.value = "";
      if (files.length === 0) return;
      let okCount = 0;
      for (let i = 0; i < files.length; i++) {
        const file = files[i];
        const fd = new FormData();
        fd.append("file", file);
        $("#drive-modal-status").textContent = `正在上传 [${i + 1}/${files.length}] ${file.name} 到 Google Drive...`;
        try {
          await apiJson("/api/drive/upload", { method: "POST", body: fd });
          okCount += 1;
        } catch (err) {
          toast(`上传失败（${file.name}）：${err.message}`);
        }
      }
      if (okCount > 0) {
        toast(`已上传 ${okCount}/${files.length} 个文件至 Google Drive`);
        loadDriveFilesInModal();
      } else {
        $("#drive-modal-status").textContent = "❌ 上传失败，请重试";
      }
    });

    const hasDraggedFiles = (ev) => Array.from(ev.dataTransfer?.types || []).includes("Files");
    window.addEventListener("dragover", (e) => {
      if (hasDraggedFiles(e)) e.preventDefault();
    });
    window.addEventListener("drop", (e) => {
      if (hasDraggedFiles(e)) e.preventDefault();
    });

    const chatMainEl = $(".chat-main");
    if (chatMainEl) {
      let dragDepth = 0;
      const clearDragState = () => {
        dragDepth = 0;
        chatMainEl.classList.remove("drag-over");
      };
      chatMainEl.addEventListener("dragenter", (e) => {
        if (!hasDraggedFiles(e)) return;
        e.preventDefault();
        dragDepth += 1;
        chatMainEl.classList.add("drag-over");
      });
      chatMainEl.addEventListener("dragover", (e) => {
        if (!hasDraggedFiles(e)) return;
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
        chatMainEl.classList.add("drag-over");
      });
      chatMainEl.addEventListener("dragleave", (e) => {
        if (!hasDraggedFiles(e)) return;
        dragDepth = Math.max(0, dragDepth - 1);
        if (dragDepth === 0 || !e.relatedTarget || !chatMainEl.contains(e.relatedTarget)) {
          clearDragState();
        }
      });
      chatMainEl.addEventListener("drop", async (e) => {
        if (!hasDraggedFiles(e)) return;
        e.preventDefault();
        clearDragState();
        await handleDroppedChatFiles(e.dataTransfer?.files);
      });
      window.addEventListener("dragend", clearDragState);
    }

    // Agent events
    for (const chip of $$("[data-agent-sample]")) {
      chip.addEventListener("click", () => {
        $("#agent-task-input").value = chip.dataset.agentSample;
      });
    }
    $("#btn-run-agent").addEventListener("click", runAgentTask);
    $("#btn-stop-agent").addEventListener("click", () => {
      const runId = state.agentRunId;
      if (runId) {
        fetch("/api/agent/cancel", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ run_id: runId }),
        }).catch(() => {});
      }
      state.agentAbort?.abort();
    });
    $("#btn-clear-agent").addEventListener("click", () => {
      $("#agent-timeline").replaceChildren();
    });
    $("#btn-refresh-sandbox").addEventListener("click", refreshSandboxFiles);
    $("#btn-open-sandbox").addEventListener("click", () => apiJson("/api/agent/sandbox/open", { method: "POST" }).catch(() => {}));
    $("#sandbox-upload-input").addEventListener("change", async (e) => {
      const file = e.target.files?.[0];
      e.target.value = "";
      if (!file) return;
      const fd = new FormData();
      fd.append("file", file);
      try {
        const res = await apiJson("/api/agent/sandbox/upload", { method: "POST", body: fd });
        toast(`已上传至沙箱：${res.path}`);
        refreshSandboxFiles();
      } catch (err) {
        toast(`上传失败：${err.message}`);
      }
    });

    // Runtime deploy & direct events
    const isRuntimeBusyOrReady = () => {
      const rt = state.runtime;
      if (!rt) return false;
      return Boolean(rt.ready) || rt.stage === "stopping" || _DEPLOY_STAGES.has(rt.stage);
    };

    $("#btn-refresh-accounts").addEventListener("click", () => refreshAccounts(true));
    const deployBtn = $("#btn-deploy-colab");
    deployBtn.addEventListener("click", async () => {
      if (deployBtn.disabled) return;
      const isForceTakeover = Boolean(state._pendingForceTakeover);
      state._pendingForceTakeover = false;
      const selected = $$('input[name="deploy-account"]:checked').map((el) => el.value);
      if (selected.length === 0) {
        toast("请至少勾选一个 Colab 账号");
        return;
      }
      const needsReplace = isRuntimeBusyOrReady();
      if (needsReplace) {
        const ok = await confirmAction(
          "切换算力部署",
          "当前已有运行中或部署中的推理后端，确定重新部署吗？（若目标账号、会话与显卡规格未变，将自动沿用现有算力卡与本地缓存热重启）",
        );
        if (!ok) return;
      }
      if (state.runtimeMode === "pro") {
        const gpuName = $("#deploy-gpu").value;
        const okPro = await confirmAction(
          "确认启动 Colab Pro 付费算力",
          `即将使用 Pro 账号 [${selected.join(", ")}] 申请 ${gpuName} 显卡（会消耗 CCU，闲置 ${$("#deploy-pro-idle").value || 30} 分钟或退出时自动停机释放）。确定继续？`,
        );
        if (!okPro) return;
      }
      deployBtn.disabled = true;
      try {
        const quantSel = $("#deploy-quant");
        const selOpt = quantSel?.selectedOptions?.[0];
        let dlPatterns = undefined;
        if (selOpt?.dataset?.patterns) {
          try {
            dlPatterns = JSON.parse(selOpt.dataset.patterns);
          } catch {
            dlPatterns = undefined;
          }
        }
        const repoVal = ($("#deploy-model-repo")?.value || "").trim();
        const samplingVal = $("#deploy-sampling")?.value || "chat";
        const mtpVal = Number($("#deploy-mtp")?.value ?? 3);
        const kvVal = $("#deploy-kv-cache")?.value || "q8_0";
        const extMtpSel = $("#deploy-mtp-external");
        const extMtpFile = (extMtpSel?.value || "").trim();
        const extMtpRepo = (extMtpSel?.selectedOptions?.[0]?.dataset?.repo || "").trim();
        const loraSel = $("#deploy-lora");
        const loraFile = (loraSel?.value || "").trim();
        const loraRepo = (loraSel?.selectedOptions?.[0]?.dataset?.repo || "").trim();
        const cacheReuseVal = Number($("#deploy-cache-reuse")?.value ?? 256);
        const moeEnabled = Boolean($("#deploy-moe-cache")?.checked);
        const moeMibVal = Number($("#deploy-moe-mib")?.value || 0);
        const moeCpuShareVal = Number($("#deploy-moe-cpu-share")?.value || 0);
        const nParallelVal = state.runtimeMode === "pro" ? Number($("#deploy-n-parallel")?.value || 1) : 1;
        const isAgentGptOss = state.activeScenario === "qwen_agent_cn" && getSelectedQwen35Variant() === "gpt_oss_20b";
        const useEagle3 = isAgentGptOss && Boolean($("#toggle-gpt-oss-eagle3")?.checked);
        const isMuseGlimmerDflash2 = (state.activeScenario === "qwen_agent_cn" && ["muse_glimmer_15", "muse_glimmer_15_uncensored"].includes(getSelectedQwen35Variant()))
          || (/muse[-_]?glimmer/i.test(repoVal) && extMtpFile.toLowerCase().includes("dflash"));
        const isGemmaDflash = (state.activeScenario === "code_vision_pro" && ["gemma4_26b", "gemma4_12b"].includes(getSelectedGemmaVariant()) && Boolean($("#toggle-gemma-dflash")?.checked))
          || (!isMuseGlimmerDflash2 && extMtpFile.toLowerCase().includes("dflash"));
        const isInklingDspark = (state.activeScenario === "qwen_agent_cn" && getSelectedQwen35Variant() === "inkling2_mini")
          || (state.activeScenario === "qwen_agent_cn" && getSelectedQwen35Variant() === "minicpm5_15b" && Boolean($("#toggle-minicpm5-dspark")?.checked))
          || extMtpFile.toLowerCase().includes("dspark")
          || /inkling[-_]?2|minicpm[-_]?5/i.test(repoVal);
        const isNgramMod = (state.activeScenario === "long_code_doc" && ["ernie45_21b", "ling_mini_20"].includes(getSelectedLongDocVariant()))
          || (state.activeScenario === "qwen_agent_cn" && ["lfm25_24b", "qwen35_9b"].includes(getSelectedQwen35Variant()))
          || /ernie[-_]?4\.5|ling[-_]?mini|lfm2\.5|qwen3\.5-9b/i.test(repoVal)
          || mtpVal === 64;
        const resolvedSpecType = useEagle3
          ? "draft-eagle3"
          : (isMuseGlimmerDflash2 && (Number.isFinite(mtpVal) ? mtpVal : 7) > 0
            ? "draft-dflash2"
            : (isGemmaDflash && (Number.isFinite(mtpVal) ? mtpVal : 7) > 0
              ? "draft-dflash"
              : (isInklingDspark && (Number.isFinite(mtpVal) ? mtpVal : 3) > 0
                ? "draft-dspark"
                : (isNgramMod && (Number.isFinite(mtpVal) ? mtpVal : 64) > 0 ? "ngram-mod" : "draft-mtp"))));
        const deployBody = {
          mode: state.runtimeMode,
          scenario_id: state.activeScenario || "",
          gemma_variant: state.activeScenario === "code_vision_pro" ? getSelectedGemmaVariant() : "",
          qwen4_variant: state.activeScenario === "qwen4_fast_uncensored" ? getSelectedQwen4Variant() : "",
          qwen35_variant: state.activeScenario === "qwen_agent_cn" ? getSelectedQwen35Variant() : "",
          long_doc_variant: state.activeScenario === "long_code_doc" ? getSelectedLongDocVariant() : "",
          enable_eagle3: useEagle3,
          enable_dflash: isGemmaDflash,
          spec_type: resolvedSpecType,
          accounts: selected,
          gpu: $("#deploy-gpu").value,
          model_repo: repoVal || undefined,
          quant: quantSel.value,
          download_patterns: dlPatterns,
          ctx_size: Number($("#deploy-ctx").value || 8192),
          high_mem: $("#deploy-high-mem").checked,
          enable_vision: $("#deploy-vision").checked,
          enable_tunnel: $("#deploy-tunnel").checked,
          coding_mode: samplingVal === "coding",
          mtp_draft_max: Number.isFinite(mtpVal) ? mtpVal : 3,
          mtp_model_repo: extMtpFile ? extMtpRepo : "",
          mtp_model_file: extMtpFile,
          lora_repo: loraFile ? loraRepo : "",
          lora_file: loraFile,
          kv_cache_type: kvVal,
          sampling_profile: samplingVal,
          cache_reuse: Number.isFinite(cacheReuseVal) ? cacheReuseVal : 256,
          moe_cache_enabled: moeEnabled,
          moe_cache_mib: Number.isFinite(moeMibVal) ? moeMibVal : 0,
          moe_cache_cpu_share: Number.isFinite(moeCpuShareVal) ? moeCpuShareVal : 0,
          n_parallel: Number.isFinite(nParallelVal) ? nParallelVal : 1,
          engine: state.runtimeMode === "pro"
            ? ($("#deploy-pro-engine")?.value || "llama.cpp")
            : ((state.activeScenario === "qwen4_fast_uncensored" && $("#qwen4-strata-toggle")?.checked) ? "strata" : "llama.cpp"),
          strata_format: "auto",
          strata_pack_tier: ($("#qwen4-strata-pack-tier")?.value || state.strataPackTier || "auto"),
          qwen4_engram_precision: ($("#qwen4-engram-precision")?.value || state.qwen4EngramPrecision || "default"),
          strata_ple_mode: "mmap",
          strata_drafting: state.runtimeMode === "pro" ? "mtp" : "off",
          strata_mtp_spec: 2,
          enable_pro_ssh_tunnel: state.runtimeMode === "pro" ? Boolean($("#deploy-pro-ssh-tunnel")?.checked) : false,
          pro_idle_stop_minutes: Number($("#deploy-pro-idle").value || 30),
          acquire_strategy: ($("#deploy-acquire-strategy")?.value || "sequential"),
          force_takeover: isForceTakeover,
          force_replace: needsReplace || isForceTakeover,
        };
        if (state.inspectedRepo && state.inspectedRepo.repo_id === repoVal) {
          deployBody.mmproj_repo = state.inspectedRepo.mmproj_repo || "";
          deployBody.mmproj_file = state.inspectedRepo.mmproj_file || "";
          deployBody.is_qwen4 = Boolean(state.inspectedRepo.is_qwen4);
          deployBody.model_alias = state.inspectedRepo.model_alias || undefined;
        }
        const res = await apiJson("/api/runtime/deploy", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(deployBody),
        });
        if (res.status) {
          state.config.preferred_mode = res.status.mode || deployBody.mode;
          state.config.default_mtp_draft_max = res.status.mtp_draft_max ?? deployBody.mtp_draft_max;
          state.config.default_mtp_model_repo = res.status.mtp_model_repo ?? deployBody.mtp_model_repo;
          state.config.default_mtp_model_file = res.status.mtp_model_file ?? deployBody.mtp_model_file;
          state.config.default_lora_repo = res.status.lora_repo ?? deployBody.lora_repo;
          state.config.default_lora_file = res.status.lora_file ?? deployBody.lora_file;
          state.config.default_kv_cache_type = res.status.kv_cache_type || deployBody.kv_cache_type;
          state.config.default_sampling_profile = res.status.sampling_profile || deployBody.sampling_profile;
          state.config.default_cache_reuse = res.status.cache_reuse ?? deployBody.cache_reuse;
          state.config.default_moe_cache_enabled = Boolean(res.status.moe_cache_enabled);
          state.config.default_moe_cache_mib = res.status.moe_cache_mib ?? deployBody.moe_cache_mib;
          state.config.default_moe_cache_cpu_share = res.status.moe_cache_cpu_share ?? deployBody.moe_cache_cpu_share;
          state.config.default_n_parallel = res.status.n_parallel ?? deployBody.n_parallel;
          if (res.status.is_qwen4) {
            state.config.default_qwen4_engram_precision = res.status.qwen4_engram_precision || deployBody.qwen4_engram_precision || "default";
          }
          if (state.config.preferred_mode === "pro") {
            state.config.default_quant_pro = res.status.quant || deployBody.quant;
            state.config.default_ctx_pro = res.status.ctx_size || deployBody.ctx_size;
            state.config.default_enable_vision_pro = Boolean(res.status.enable_vision);
          } else {
            state.config.default_quant_free = res.status.quant || deployBody.quant;
            state.config.default_ctx_free = res.status.ctx_size || deployBody.ctx_size;
            state.config.default_enable_vision_free = Boolean(res.status.enable_vision);
          }
        }
        updateRuntimeUI(res.status);
        toast("已提交云端部署任务，请查看右侧实时日志");
      } catch (err) {
        toast(`部署启动失败：${err.message}`);
      } finally {
        deployBtn.disabled = false;
      }
    });
    $("#simple-vision-toggle")?.addEventListener("change", () => {
      const visOn = Boolean($("#simple-vision-toggle").checked);
      if ($("#deploy-vision")) $("#deploy-vision").checked = visOn;
      if (state.activeScenario) {
        applyScenarioCard(state.activeScenario, { silent: true, preserveSwitches: true });
      } else {
        syncV004ControlsUI();
      }
    });
    for (const radio of $$('input[name="gemma-variant"]')) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        setSelectedGemmaVariant(radio.value);
        const chosenGemmaVar = getSelectedGemmaVariant();
        state.config.default_gemma_variant = chosenGemmaVar;
        applyScenarioCard("code_vision_pro", { silent: true, preserveSwitches: true });
        apiJson("/api/studio/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ default_gemma_variant: chosenGemmaVar }),
        }).catch(() => {});
      });
    }
    for (const radio of $$('input[name="qwen4-variant"]')) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        setSelectedQwen4Variant(radio.value);
        const chosenQ4Var = getSelectedQwen4Variant();
        state.config.default_qwen4_variant = chosenQ4Var;
        applyScenarioCard("qwen4_fast_uncensored", { silent: true, preserveSwitches: true });
        apiJson("/api/studio/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ default_qwen4_variant: chosenQ4Var }),
        }).catch(() => {});
      });
    }
    for (const radio of $$('input[name="qwen35-variant"]')) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        setSelectedQwen35Variant(radio.value);
        const chosenQ35Var = getSelectedQwen35Variant();
        state.config.default_qwen35_variant = chosenQ35Var;
        applyScenarioCard("qwen_agent_cn", { silent: true, preserveSwitches: true });
        apiJson("/api/studio/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ default_qwen35_variant: chosenQ35Var }),
        }).catch(() => {});
      });
    }
    for (const radio of $$('input[name="long-doc-variant"]')) {
      radio.addEventListener("change", () => {
        if (!radio.checked) return;
        setSelectedLongDocVariant(radio.value);
        const chosenLdVar = getSelectedLongDocVariant();
        state.config.default_long_doc_variant = chosenLdVar;
        applyScenarioCard("long_code_doc", { silent: true, preserveSwitches: true });
        apiJson("/api/studio/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ default_long_doc_variant: chosenLdVar }),
        }).catch(() => {});
      });
    }
    $("#toggle-gpt-oss-eagle3")?.addEventListener("change", () => {
      applyScenarioCard("qwen_agent_cn", { silent: true, preserveSwitches: true });
    });
    $("#toggle-minicpm5-dspark")?.addEventListener("change", () => {
      applyScenarioCard("qwen_agent_cn", { silent: true, preserveSwitches: true });
    });
    $("#toggle-gemma-dflash")?.addEventListener("change", () => {
      applyScenarioCard("code_vision_pro", { silent: true, preserveSwitches: true });
    });
    $("#qwen4-strata-toggle")?.addEventListener("change", () => {
      syncV004ControlsUI();
    });
    $("#qwen4-strata-pack-tier")?.addEventListener("change", () => {
      state.strataPackTier = $("#qwen4-strata-pack-tier")?.value || "auto";
      updateScenarioSummaryUI();
    });
    $("#qwen4-engram-precision")?.addEventListener("change", () => {
      const val = String($("#qwen4-engram-precision")?.value || "default").toLowerCase();
      state.qwen4EngramPrecision = ["default", "q8_0", "bf16"].includes(val) ? val : "default";
      state.config.default_qwen4_engram_precision = state.qwen4EngramPrecision;
      updateScenarioSummaryUI();
      apiJson("/api/studio/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ default_qwen4_engram_precision: state.qwen4EngramPrecision }),
      }).catch(() => {});
    });
    $("#btn-switch-sc117-fast")?.addEventListener("click", () => {
      setSelectedQwen4Variant("sc117");
      applyScenarioCard("qwen4_fast_uncensored", { userClicked: true, preserveSwitches: false });
      toast("已切换为 SC117 原位融合满速无审查（总拒答最低 9.7%，零 LoRA 掉速）！");
    });
    $("#btn-switch-openuncensored-fast")?.addEventListener("click", () => {
      setSelectedQwen4Variant("openuncensored");
      applyScenarioCard("qwen4_fast_uncensored", { userClicked: true, preserveSwitches: false });
      toast("已切换为 OpenUncensored 满速无审查（中文关思考拒答仅 12%，短剧推荐）！");
    });
    $("#btn-switch-gemma4-rec")?.addEventListener("click", () => {
      applyScenarioCard("code_vision_pro", { userClicked: true });
    });
    for (const advId of ["#deploy-model-preset", "#deploy-model-repo", "#deploy-quant", "#deploy-ctx", "#deploy-mtp", "#deploy-mtp-external", "#deploy-kv-cache", "#deploy-sampling", "#deploy-tunnel"]) {
      $(advId)?.addEventListener("change", () => {
        state.activeScenario = "";
        for (const card of $$("#scenario-card-grid .scenario-card")) {
          card.classList.remove("active");
          card.setAttribute("aria-pressed", "false");
        }
        syncV004ControlsUI();
      });
    }
    $("#btn-preset-t4fast")?.addEventListener("click", () => {
      const quantSel = $("#deploy-quant");
      if (quantSel) {
        const curQ = String(quantSel.value || "").toUpperCase();
        const isAlready2Bit = /(?:^|[-_/])(?:UD-|GSQ-|RCO-)?I?Q2/.test(curQ);
        if (!isAlready2Bit) {
          const pref2bit = ["UD-IQ2_XXS", "UD-IQ2_XS", "GSQ-RCO-IQ2_S", "UD-Q2_K_XL", "GSQ-RCO-Q2_K_XL"];
          const opts = Array.from(quantSel.options);
          const exact = pref2bit.find((id) => opts.some((o) => o.value === id));
          const any2bit = exact || opts.find((o) => /(?:^|[-_/])(?:UD-|GSQ-|RCO-)?I?Q2/i.test(o.value))?.value;
          if (any2bit) quantSel.value = any2bit;
        }
      }
      $("#deploy-vision").checked = false;
      $("#deploy-ctx").value = "16384";
      if ($("#deploy-mtp")) $("#deploy-mtp").value = "3";
      if ($("#deploy-mtp-external")) $("#deploy-mtp-external").value = "";
      if ($("#deploy-kv-cache")) $("#deploy-kv-cache").value = "k8v4";
      if ($("#deploy-sampling")) $("#deploy-sampling").value = "chat";
      if ($("#deploy-cache-reuse")) $("#deploy-cache-reuse").value = "256";
      if ($("#deploy-moe-cache")) $("#deploy-moe-cache").checked = false;
      if ($("#deploy-moe-mib")) $("#deploy-moe-mib").value = "0";
      if ($("#deploy-moe-cpu-share")) $("#deploy-moe-cpu-share").value = "0";
      if ($("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
      syncV004ControlsUI();
      toast(`已套用 T4 2-bit 全显存极速配置（${quantSel?.value || "2-bit"} · 关 -cmoe · 关视觉 · 内置 MTP n=3 · KV k8v4 · reuse=256）`);
    });
    $("#btn-preset-coding")?.addEventListener("click", () => {
      const isPro = state.runtimeMode === "pro";
      $("#deploy-vision").checked = false;
      $("#deploy-ctx").value = isPro ? "65536" : "32768";
      if ($("#deploy-mtp")) $("#deploy-mtp").value = "3";
      if ($("#deploy-mtp-external")) $("#deploy-mtp-external").value = "";
      if ($("#deploy-kv-cache")) $("#deploy-kv-cache").value = isPro ? "q8_0" : "k8v4";
      if ($("#deploy-sampling")) $("#deploy-sampling").value = "coding";
      if ($("#deploy-cache-reuse")) $("#deploy-cache-reuse").value = "256";
      if ($("#deploy-moe-cache")) $("#deploy-moe-cache").checked = false;
      if ($("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
      syncV004ControlsUI();
      toast(`已套用编码 Agent 极速预设：关视觉 · ${isPro ? "64K" : "32K"} · ${isPro ? "q8_0" : "k8v4"} 主/草稿 KV · reuse=256 · 内置 MTP n=3`);
    });
    $("#btn-preset-moe4bit")?.addEventListener("click", () => {
      const isPro = state.runtimeMode === "pro";
      const quantSel = $("#deploy-quant");
      if (quantSel) {
        const pref4bit = ["UD-Q4_K_XL", "AD-Q4_K_M", "UD-IQ4_XS", "AD-IQ4_XS", "Q4_K_M"];
        const found = pref4bit.find((id) => Array.from(quantSel.options).some((o) => o.value === id));
        if (found) quantSel.value = found;
      }
      $("#deploy-vision").checked = false;
      $("#deploy-ctx").value = isPro ? "32768" : "16384";
      if ($("#deploy-mtp")) $("#deploy-mtp").value = isPro ? "3" : "2";
      if ($("#deploy-mtp-external")) $("#deploy-mtp-external").value = "";
      if ($("#deploy-kv-cache")) $("#deploy-kv-cache").value = isPro ? "q8_0" : "q4_0";
      if ($("#deploy-sampling")) $("#deploy-sampling").value = "coding";
      if ($("#deploy-cache-reuse")) $("#deploy-cache-reuse").value = "256";
      if ($("#deploy-moe-cache")) $("#deploy-moe-cache").checked = true;
      if ($("#deploy-moe-mib")) $("#deploy-moe-mib").value = "0";
      if ($("#deploy-moe-cpu-share")) $("#deploy-moe-cpu-share").value = "0";
      if (isPro && $("#deploy-high-mem")) $("#deploy-high-mem").checked = true;
      if ($("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
      syncV004ControlsUI();
      toast(isPro
        ? "已套用 Pro 4-bit 动态 MoE 缓存预设（L4 24GB + High-RAM 自动预算 ~16 GiB）"
        : "已套用 T4 实验 4-bit 动态 MoE 缓存预设（自动预算 ~10.5 GiB · 建议部署后运行一键测速）");
    });
    $("#btn-preset-chat")?.addEventListener("click", () => {
      const isPro = state.runtimeMode === "pro";
      $("#deploy-vision").checked = isPro;
      $("#deploy-ctx").value = isPro ? "16384" : "8192";
      if ($("#deploy-mtp")) $("#deploy-mtp").value = "3";
      if ($("#deploy-mtp-external")) $("#deploy-mtp-external").value = "";
      if ($("#deploy-kv-cache")) $("#deploy-kv-cache").value = "q8_0";
      if ($("#deploy-sampling")) $("#deploy-sampling").value = "chat";
      if ($("#deploy-cache-reuse")) $("#deploy-cache-reuse").value = "256";
      if ($("#deploy-moe-cache")) $("#deploy-moe-cache").checked = false;
      if ($("#deploy-n-parallel")) $("#deploy-n-parallel").value = "1";
      syncV004ControlsUI();
      toast("已恢复通用对话预设（保留内置 MTP n=3 与草稿 KV 量化）");
    });
    $("#deploy-moe-cache")?.addEventListener("change", syncV004ControlsUI);
    $("#deploy-quant")?.addEventListener("change", syncV004ControlsUI);
    $("#deploy-lora")?.addEventListener("change", syncV004ControlsUI);
    $("#deploy-model-repo")?.addEventListener("input", syncV004ControlsUI);
    $("#deploy-vision")?.addEventListener("change", syncV004ControlsUI);
    $("#deploy-ctx")?.addEventListener("input", syncV004ControlsUI);
    $("#deploy-n-parallel")?.addEventListener("change", syncV004ControlsUI);
    $("#deploy-pro-engine")?.addEventListener("change", () => {
      if ($("#deploy-pro-engine")?.value === "strata") {
        const repoLow = ($("#deploy-model-repo")?.value || "").toLowerCase();
        if (!repoLow.includes("qwen4") && !repoLow.includes("qwen-4")) {
          toast("提示：Strata (Beta) 仅支持 Qwen4 家族，当前非 Qwen4 模型部署时将自动锁定 llama.cpp", "warn");
        } else if ($("#deploy-vision")?.checked) {
          toast("提示：Strata (Beta) 主攻纯文本长上下文与 MoE，如需 Gemma 4 看图请切回 llama.cpp", "warn");
        }
      }
      updateScenarioSummaryUI();
    });
    $("#btn-run-benchmark")?.addEventListener("click", runRuntimeBenchmark);
    $("#btn-clear-benchmarks")?.addEventListener("click", clearRuntimeBenchmarks);

    $("#btn-stop-runtime").addEventListener("click", async () => {
      const ok = await confirmAction("停止并释放算力", "确定停止当前 Qwen4 服务并释放对应 Colab 节点？");
      if (!ok) return;
      const res = await apiJson("/api/runtime/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ release_colab: true }),
      });
      updateRuntimeUI(res.status);
      toast("已释放算力");
    });

    $("#btn-probe-direct").addEventListener("click", async () => {
      $("#direct-probe-result").textContent = "正在探测端点...";
      try {
        const res = await apiJson("/api/runtime/probe-direct", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ base_url: $("#direct-url").value, api_key: $("#direct-key").value }),
        });
        $("#direct-probe-result").textContent = res.ok
          ? `✅ 探测成功！发现模型：${(res.models || []).join(", ") || "默认模型"}`
          : `❌ 探测失败：${res.error}`;
      } catch (err) {
        $("#direct-probe-result").textContent = `❌ ${err.message}`;
      }
    });
    $("#btn-connect-direct").addEventListener("click", async () => {
      if (isRuntimeBusyOrReady() && ["free", "pro"].includes(state.runtime?.mode)) {
        const ok = await confirmAction(
          "切换至外部直连",
          `当前正在运行 Colab ${String(state.runtime.mode).toUpperCase()} 节点（${state.runtime.account || ""}），切换至直连将自动释放该云端节点。确定继续？`,
        );
        if (!ok) return;
      }
      try {
        const res = await apiJson("/api/runtime/connect-direct", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            base_url: $("#direct-url").value,
            api_key: $("#direct-key").value,
            model: $("#direct-model").value,
            enable_vision: $("#direct-vision").checked,
          }),
        });
        updateRuntimeUI(res.status);
        toast("已成功直连外部推理端点！");
      } catch (err) {
        toast(`连接失败：${err.message}`);
      }
    });
    $("#btn-disconnect-direct").addEventListener("click", async () => {
      const res = await apiJson("/api/runtime/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ release_colab: false }),
      });
      updateRuntimeUI(res.status);
      toast("已断开外部直连");
    });

    // Log controls (non-destructive)
    $("#btn-log-mode").addEventListener("click", () => {
      state.logMode = state.logMode === "plain" ? "raw" : "plain";
      $("#btn-log-mode").textContent = state.logMode === "plain" ? "切换：大白话" : "切换：原始日志";
      for (const el of $$("#runtime-log-box .log-line")) {
        el.textContent = state.logMode === "plain" ? el.dataset.plain : el.dataset.raw;
      }
    });
    $("#btn-log-pause").addEventListener("click", () => {
      state.logPaused = !state.logPaused;
      $("#btn-log-pause").textContent = state.logPaused ? "恢复滚底" : "暂停滚底";
    });
    $("#btn-log-copy").addEventListener("click", () => {
      const all = state.logEntries
        .map((e) => `[${e.ts}] ${state.logMode === "plain" ? e.plain : e.raw}`)
        .join("\n");
      copyText(all || "(暂无日志)", "已复制全部日志");
    });

    // Gateway controls
    $("#btn-save-gw-key").addEventListener("click", async () => {
      const val = $("#gw-api-key").value.trim();
      await apiJson("/api/studio/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ gateway_api_key: val }),
      });
      state.config.gateway_api_key = val;
      renderSnippets();
      toast(val ? "网关 API Key 已生效" : "已切换为本机免密访问");
    });
    $("#btn-gen-gw-key").addEventListener("click", async () => {
      const res = await apiJson("/api/studio/gateway-key/generate", { method: "POST" });
      state.config.gateway_api_key = res.gateway_api_key;
      renderSnippets();
      toast("已生成并保存新的本地 API Key");
    });
    $("#btn-test-gateway").addEventListener("click", async () => {
      const box = $("#gateway-selftest-result");
      box.hidden = false;
      box.textContent = "正在执行 OpenAI /v1/models + Ollama /api/tags + /api/health 联调自检...";
      try {
        const headers = state.config.gateway_api_key ? { Authorization: `Bearer ${state.config.gateway_api_key}` } : {};
        const [oai, oll, health] = await Promise.all([
          apiJson("/v1/models", { headers }),
          apiJson("/api/tags"),
          apiJson("/api/health"),
        ]);
        const oaiIds = (oai.data || []).map((m) => m.id).join(", ");
        const ollIds = (oll.models || []).map((m) => m.name).join(", ");
        box.textContent = `✅ 自检全部通过！OpenAI 模型: [${oaiIds}] | Ollama 模型: [${ollIds}] | 后端就绪: ${health.runtime?.ready ? "是" : "否（请先在算力页启动或直连）"}`;
      } catch (err) {
        box.textContent = `❌ 自检异常：${err.message}`;
      }
    });

    // Account login dialog
    const loginDlg = $("#login-dialog");
    loginDlg.addEventListener("close", () => {
      loginDlg.returnValue = "";
    });
    $("#btn-open-login").addEventListener("click", () => {
      $("#login-step2").hidden = true;
      $("#login-status").textContent = "";
      loginDlg.showModal();
    });
    $("#btn-login-start").addEventListener("click", async () => {
      $("#login-status").textContent = "正在生成 Google OAuth 链接...";
      try {
        const res = await apiJson("/api/accounts/login/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ account_hint: $("#login-hint").value.trim() }),
        });
        state.loginFlowId = res.data?.flow_id || "";
        $("#login-step2").hidden = false;
        $("#login-status").textContent = "请在弹出的浏览器完成 Google 授权并粘贴授权码。";
      } catch (err) {
        $("#login-status").textContent = `失败：${err.message}`;
      }
    });
    $("#btn-login-finish").addEventListener("click", async () => {
      try {
        await apiJson("/api/accounts/login/finish", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            flow_id: state.loginFlowId,
            code: $("#login-code").value.trim(),
            account: $("#login-hint").value.trim() || undefined,
          }),
        });
        toast("Google 账号绑定成功！");
        loginDlg.close();
        refreshAccounts(true);
      } catch (err) {
        $("#login-status").textContent = `绑定失败：${err.message}`;
      }
    });

    // Shutdown
    $("#btn-shutdown").addEventListener("click", async () => {
      const ok = await confirmAction("退出 Colab Qwen4 Studio", "确定关闭本地服务与 API 网关？（如当前运行 Pro 节点将自动释放止费）");
      if (!ok) return;
      markIntentionalShutdown("本地后台服务已安全退出（Free 算力保留，Pro 已自动止费）。可关闭此窗口，需要时双击 run-gui.vbs 重新启动。");
      await apiJson("/api/system/shutdown", { method: "POST" }).catch(() => {});
      toast("服务已安全退出");
    });
    $("#btn-restart-shutdown")?.addEventListener("click", async () => {
      const ok = await confirmAction("安全退出以加载新版", "将安全关闭当前旧版后台服务（Free 运行时保留热复用，Pro 节点自动止费）。退出后请重新双击 run-gui.vbs 启动新版，确定继续？");
      if (!ok) return;
      markIntentionalShutdown("旧版后台已安全退出，请关闭此窗口并重新双击 run-gui.vbs 启动新版。");
      await apiJson("/api/system/shutdown", { method: "POST" }).catch(() => {});
      toast("旧版后台已安全退出，请重新双击 run-gui.vbs 启动新版");
    });
  }

  async function bootstrap() {
    initDialogPolyfillFallback();
    bindEvents();

    const cfgRes = await apiJson("/api/studio/config");
    state.config = cfgRes.config || state.config;
    const stratSel = $("#deploy-acquire-strategy");
    if (stratSel) {
      stratSel.value = state.config.acquire_strategy === "race" ? "race" : "sequential";
      stratSel.addEventListener("change", () => {
        const val = stratSel.value === "race" ? "race" : "sequential";
        state.config.acquire_strategy = val;
        apiJson("/api/studio/config", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ acquire_strategy: val }),
        }).catch(() => {});
      });
    }
    $("#btn-retry-now")?.addEventListener("click", async () => {
      try {
        const r = await apiJson("/api/runtime/retry-now", { method: "POST" });
        toast(r.triggered ? "已立即触发下一轮抢卡" : "当前未处于排队状态");
      } catch (err) {
        toast(`触发失败: ${err.message}`);
      }
    });
    $("#btn-force-takeover-412")?.addEventListener("click", async () => {
      const ok = await confirmAction("确认接管外部 Colab 运行时", "将清理冲突账号上的旧运行时并重新启动部署，确认继续？");
      if (!ok) return;
      state._pendingForceTakeover = true;
      $("#btn-deploy-colab")?.click();
    });
    $("#btn-stop-all-runtimes")?.addEventListener("click", async () => {
      const ok = await confirmAction("🛑 释放全部运行时", "确定停止所有已绑定账号下的全部 Colab 运行时实例？");
      if (!ok) return;
      try {
        const r = await apiJson("/api/runtimes/stop-all", { method: "POST" });
        toast(`已向 ${(r.stopped || []).length} 个账号发送释放指令`);
        refreshAccounts(true);
      } catch (err) {
        toast(`释放全部失败: ${err.message}`);
      }
    });
    state.modelPresets = state.config.model_presets || [];
    state.scenarioPresets = state.config.scenario_presets || [];
    state.externalMtpPresets = state.config.external_mtp_presets || [];
    state.loraPresets = state.config.lora_presets || [];
    $("#direct-url").value = state.config.direct_base_url || "http://127.0.0.1:8081";
    $("#direct-model").value = state.config.direct_model || "qwen4-35b-a3b";
    if (state.config.pro_idle_stop_minutes) {
      $("#deploy-pro-idle").value = String(state.config.pro_idle_stop_minutes);
    }
    if ($("#drive-enabled-toggle")) {
      $("#drive-enabled-toggle").checked = state.config.drive_enabled !== false;
    }
    if ($("#drive-root-folder") && state.config.drive_root_folder) {
      $("#drive-root-folder").value = state.config.drive_root_folder;
    }

    const presetSel = $("#chat-preset-select");
    presetSel.replaceChildren();
    for (const p of state.config.system_presets || []) {
      const opt = document.createElement("option");
      opt.value = p.id;
      opt.textContent = p.name;
      presetSel.appendChild(opt);
    }

    if ($("#deploy-mtp") && state.config.default_mtp_draft_max !== undefined) {
      $("#deploy-mtp").value = String(state.config.default_mtp_draft_max);
    }
    if ($("#deploy-kv-cache") && state.config.default_kv_cache_type) {
      $("#deploy-kv-cache").value = state.config.default_kv_cache_type;
    }
    if ($("#deploy-sampling") && state.config.default_sampling_profile) {
      $("#deploy-sampling").value = state.config.default_sampling_profile;
    }
    if ($("#deploy-cache-reuse") && state.config.default_cache_reuse !== undefined) {
      $("#deploy-cache-reuse").value = String(state.config.default_cache_reuse);
    }
    if ($("#deploy-moe-cache")) {
      $("#deploy-moe-cache").checked = Boolean(state.config.default_moe_cache_enabled);
    }
    if ($("#deploy-moe-mib") && state.config.default_moe_cache_mib !== undefined) {
      $("#deploy-moe-mib").value = String(state.config.default_moe_cache_mib);
    }
    if ($("#deploy-moe-cpu-share") && state.config.default_moe_cache_cpu_share !== undefined) {
      $("#deploy-moe-cpu-share").value = String(state.config.default_moe_cache_cpu_share);
    }
    if ($("#deploy-n-parallel") && state.config.default_n_parallel !== undefined) {
      $("#deploy-n-parallel").value = String(state.config.default_n_parallel);
    }
    if ($("#deploy-tunnel")) {
      $("#deploy-tunnel").checked = Boolean(state.config.default_enable_tunnel);
    }
    populateExternalMtpOptions([], "", state.config.default_mtp_model_file || "");
    populateLoraOptions([], "", state.config.default_lora_file || "");

    initModelCatalogUI();
    renderScenarioCards();
    const savedRepoLow = String(state.config.default_model_repo || "").toLowerCase();
    const isLegacyHeretic = savedRepoLow.includes("heretic-v2-gguf");
    const savedSc = String(state.config.active_scenario || "");
    const inferredQ4Var = savedRepoLow.includes("unbound")
      ? "unbound"
      : (savedRepoLow.includes("openuncensored")
        ? "openuncensored"
        : (savedRepoLow.includes("sc117")
          ? "sc117"
          : (savedRepoLow === "unsloth/qwen4-35b-a3b-gguf" ? "official" : (state.config.default_qwen4_variant || "sc117"))));
    setSelectedQwen4Variant(inferredQ4Var);
    state.strataPackTier = String(state.config.default_strata_pack_tier || "auto").toLowerCase();
    if ($("#qwen4-strata-pack-tier")) {
      $("#qwen4-strata-pack-tier").value = ["auto", "v2", "v3"].includes(state.strataPackTier) ? state.strataPackTier : "auto";
    }
    state.qwen4EngramPrecision = String(state.config.default_qwen4_engram_precision || "default").toLowerCase();
    if ($("#qwen4-engram-precision")) {
      $("#qwen4-engram-precision").value = ["default", "q8_0", "bf16"].includes(state.qwen4EngramPrecision) ? state.qwen4EngramPrecision : "default";
    }
    const inferredGemmaVar = savedRepoLow.includes("gemma-4-e4b")
      ? "gemma4_e4b"
      : (savedRepoLow.includes("gemma-4-12b")
        ? "gemma4_12b"
        : (savedRepoLow.includes("gemma-4-26b")
          ? "gemma4_26b"
          : (state.config.default_gemma_variant || "gemma4_26b")));
    setSelectedGemmaVariant(inferredGemmaVar);
    const inferredQ35Var = savedRepoLow.includes("qwen3.5-9b")
      ? "qwen35_9b"
      : (savedRepoLow.includes("minicpm5")
      ? "minicpm5_15b"
      : (savedRepoLow.includes("muse-glimmer")
      ? (savedRepoLow.includes("uncensored") ? "muse_glimmer_15_uncensored" : "muse_glimmer_15")
      : (savedRepoLow.includes("lfm2")
      ? "lfm25_24b"
      : (savedRepoLow.includes("gpt-oss")
        ? "gpt_oss_20b"
        : (savedRepoLow.includes("inkling-2")
          ? "inkling2_mini"
          : (savedRepoLow.includes("qwen3.6") && savedRepoLow.includes("abliterated")
            ? "qwen36_abliterated"
            : (savedRepoLow.includes("qwen3.6")
              ? "qwen36_official"
              : (savedRepoLow.includes("hauhaucs")
                ? "hauhaucs"
                : (savedRepoLow.includes("native-mtp-preserved")
                  ? "heretic"
                  : (savedRepoLow.includes("qwen3.5-35b-a3b-mtp-gguf") ? "official" : (state.config.default_qwen35_variant || "qwen36_official")))))))))));
    setSelectedQwen35Variant(inferredQ35Var);
    const inferredLongDocVar = savedRepoLow.includes("ernie-4.5")
      ? "ernie45_21b"
      : (savedRepoLow.includes("ling-mini")
        ? "ling_mini_20"
        : (["ernie45_21b", "ling_mini_20"].includes(String(state.config.default_long_doc_variant || "").toLowerCase())
          ? String(state.config.default_long_doc_variant).toLowerCase()
          : "ling_mini_20"));
    setSelectedLongDocVariant(inferredLongDocVar);
    // Migrate legacy saved scenario placement cleanly when restoring moved models
    let effectiveSavedSc = savedSc;
    if (savedSc === "long_code_doc") {
      if (savedRepoLow.includes("gemma-4-12b")) effectiveSavedSc = "code_vision_pro";
      else if (savedRepoLow.includes("lfm2") || savedRepoLow.includes("gpt-oss")) effectiveSavedSc = "qwen_agent_cn";
    }
    const knownScenarioRepos = new Set([
      "unsloth/gemma-4-26b-a4b-it-gguf",
      "unsloth/gemma-4-26b-a4b-it-qat-gguf",
      "unsloth/gemma-4-12b-it-qat-gguf",
      "unsloth/gemma-4-e4b-it-qat-gguf",
      "unsloth/qwen3.5-9b-gguf",
      "unsloth/ernie-4.5-21b-a3b-pt-gguf",
      "inclusionai/ling-mini-2.0-gguf",
      "unsloth/lfm2.5-24b-a2b-gguf",
      "openbmb/minicpm5-15b-a2.5b-gguf",
      "atomicchat/muse-glimmer-1.5-30b-gguf",
      "atomicchat/muse-glimmer-1.5-30b-uncensored-gguf",
      "bartowski/muse-glimmer-1.5-30b-gguf",
      "unsloth/muse-glimmer-1.5-30b-gguf",
      "ggml-org/gpt-oss-20b-gguf",
      "unsloth/inkling-2-mini-gguf",
      "unsloth/qwen3.6-35b-a3b-mtp-gguf",
      "huihui-ai/huihui-qwen3.6-35b-a3b-abliterated-mtp-gguf",
      "unsloth/qwen3.5-35b-a3b-gguf",
      "unsloth/qwen3.5-35b-a3b-mtp-gguf",
      "mradermacher/qwen3.5-35b-a3b-uncensored-heretic-v2-native-mtp-preserved-i1-gguf",
      "llmfan46/qwen3.5-35b-a3b-uncensored-heretic-v2-native-mtp-preserved-gguf",
      "hauhaucs/qwen3.5-35b-a3b-uncensored-hauhaucs-aggressive",
      "unsloth/qwen4-35b-a3b-gguf",
      "sc117/qwen4-35b-a3b-abliterated-ud-gguf",
      "bartowski/openuncensored_qwen4-35b-a3b-uncensored-gguf",
      "nokeepai/qwen4-35b-a3b-unbound-gguf",
      "ista-daslab/qwen4-35b-a3b-gsq-rco-gguf",
    ]);
    if (!isLegacyHeretic && effectiveSavedSc && (state.scenarioPresets || []).some((x) => x.id === effectiveSavedSc) && (!savedRepoLow || knownScenarioRepos.has(savedRepoLow))) {
      state.activeScenario = effectiveSavedSc;
      setRuntimeModeUI(state.config.preferred_mode || "free");
      const scMatch = (state.scenarioPresets || []).find((x) => x.id === effectiveSavedSc);
      const isProInit = state.runtimeMode === "pro";
      const initVis = isProInit
        ? (state.config.default_enable_vision_pro !== undefined ? Boolean(state.config.default_enable_vision_pro) : Boolean(scMatch?.default_vision))
        : (state.config.default_enable_vision_free !== undefined ? Boolean(state.config.default_enable_vision_free) : Boolean(scMatch?.default_vision));
      if ($("#simple-vision-toggle")) $("#simple-vision-toggle").checked = initVis;
      applyScenarioCard(effectiveSavedSc, { silent: true, preserveSwitches: true });
    } else {
      state.activeScenario = "";
      setRuntimeModeUI(state.config.preferred_mode || "free");
    }
    renderSnippets();

    await refreshParsedDocs();
    await Promise.all([
      loadChats(),
      loadAgentTools(),
      refreshSandboxFiles(),
      refreshAccounts(false),
      pollRuntimeAndLogs(),
      checkHealthBanner(),
      loadBenchmarks(),
      checkDriveStatus(false),
    ]);
    setInterval(pollRuntimeAndLogs, 3500);
    setInterval(renderDeployProgressTick, 1000);
  }

  function reportClientError(kind, message, source = "", stack = "") {
    try {
      fetch("/api/debug/client-error", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ kind, message: String(message || ""), source: String(source || ""), stack: String(stack || "") }),
        keepalive: true,
      }).catch(() => {});
    } catch {
      // ignore telemetry failures
    }
  }

  window.addEventListener("error", (ev) => {
    reportClientError("error", ev.message, `${ev.filename || ""}:${ev.lineno || 0}:${ev.colno || 0}`, ev.error?.stack || "");
  });
  window.addEventListener("unhandledrejection", (ev) => {
    const r = ev.reason;
    reportClientError("unhandledrejection", r?.message || String(r), "", r?.stack || "");
  });

  bootstrap().catch((err) => {
    reportClientError("bootstrap", err?.message || String(err), "", err?.stack || "");
    toast(`初始化失败：${err.message}`);
  });
})();

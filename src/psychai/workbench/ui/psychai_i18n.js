/**
 * PsychAI Scientist — Unified Android-Style Multi-Language (i18n) Resource Engine
 * Single Source of Truth: /i18n/strings.json  (key -> { "zh-TW", "zh-CN", "en" })
 *
 * STRICT ARCHITECTURE RULES:
 *   1. Identical dictionary lookup mechanism for ALL 3 locales ("zh-TW", "zh-CN", "en") —
 *      NO character-code conversion hacks!
 *   2. O(1) exact-match Map + single compiled phrase RegExp for instant (<2ms) DOM updates.
 *   3. STRICT UI-CHROME ONLY translation: NEVER modifies generated results, AI replies,
 *      manuscript drafts, statistical table data cells (<tbody><td>), logs, or user inputs.
 */
(function () {
  "use strict";

  const STORAGE_KEY = "psychai_ui_lang";
  const SUPPORTED = new Set(["zh-TW", "zh-CN", "en"]);

  let STRINGS = {};
  let EXACT_MAP = new Map(); // tw -> { cn, en }
  let SUBSTR_MAP_CN = new Map();
  let SUBSTR_MAP_EN = new Map();
  let SUBSTR_RE_CN = null;
  let SUBSTR_RE_EN = null;

  function escapeRegex(s) {
    return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function rebuildIndex() {
    EXACT_MAP = new Map();
    SUBSTR_MAP_CN = new Map();
    SUBSTR_MAP_EN = new Map();
    const cnKeys = [];
    const enKeys = [];

    for (const [k, v] of Object.entries(STRINGS)) {
      if (k.startsWith("_") || !v || typeof v !== "object") continue;
      const tw = v["zh-TW"] ? String(v["zh-TW"]) : "";
      if (!tw) continue;
      const cn = String(v["zh-CN"] || tw);
      const en = String(v["en"] || tw);
      EXACT_MAP.set(tw, { cn, en });
      if (cn !== tw) {
        SUBSTR_MAP_CN.set(tw, cn);
        cnKeys.push(tw);
      }
      if (en !== tw) {
        SUBSTR_MAP_EN.set(tw, en);
        enKeys.push(tw);
      }
    }

    // Sort longest-first and compile into ONE single-pass RegExp per target locale
    cnKeys.sort((a, b) => b.length - a.length);
    enKeys.sort((a, b) => b.length - a.length);
    SUBSTR_RE_CN = cnKeys.length ? new RegExp(cnKeys.map(escapeRegex).join("|"), "g") : null;
    SUBSTR_RE_EN = enKeys.length ? new RegExp(enKeys.map(escapeRegex).join("|"), "g") : null;
    window.I18N_STRINGS = STRINGS;
  }

  function t(key, params) {
    const lang = getUiLang();
    const entry = STRINGS[key];
    let str = (entry && (entry[lang] || entry["zh-TW"])) || key;
    if (params && typeof params === "object") {
      Object.entries(params).forEach(([pk, pv]) => {
        str = str.split(`{${pk}}`).join(String(pv));
      });
    }
    return str;
  }

  // Unified dictionary lookup — IDENTICAL O(1)/single-pass RegExp logic for zh-CN and en
  function translateText(orig, lang) {
    if (!orig || lang === "zh-TW" || !EXACT_MAP.size) return orig;
    if (!/[\u4e00-\u9fff]/.test(orig)) return orig;

    // 1. Instant O(1) exact match (preserving leading/trailing whitespace)
    const trimmed = orig.trim();
    const hit = EXACT_MAP.get(trimmed);
    if (hit) {
      const target = lang === "en" ? hit.en : hit.cn;
      if (target && target !== trimmed) {
        const lead = orig.slice(0, orig.indexOf(trimmed));
        const trail = orig.slice(orig.indexOf(trimmed) + trimmed.length);
        return lead + target + trail;
      }
    }

    // 2. Single-pass compiled RegExp lookup for compound labels
    const re = lang === "en" ? SUBSTR_RE_EN : SUBSTR_RE_CN;
    const map = lang === "en" ? SUBSTR_MAP_EN : SUBSTR_MAP_CN;
    if (!re) return orig;
    return orig.replace(re, (m) => map.get(m) || m);
  }

  // ── Lossless UI-Chrome-Only DOM Applier ───────────────────────────────────
  const ORIG_TEXT = new WeakMap();
  const ORIG_ATTR = new WeakMap();
  const SKIP_TAGS = new Set(["SCRIPT", "STYLE", "CODE", "PRE", "TEXTAREA", "NOSCRIPT", "SVG"]);
  const UI_CHROME_SELECTOR = [
    "header", "nav", ".stage-subtabs-bar", ".modal-head", ".modal-foot", ".modal-body",
    "#stageRight", ".sec-box", ".model-card",
    ".card-title", ".sec-banner", ".sub-tabs", ".chip-row", ".opt-grid-2", ".opt-grid-3",
    "button", "label", "th", "option", "h2", "h3", "summary", "details", "dt", "dd",
    ".status-pill", ".field-label", ".step-title", ".step-sub", ".stage-sub", ".stage-title", ".q-help"
  ].join(",");

  let _applying = false;
  let _observer = null;
  let _rafId = null;

  function isProtectedResultNode(el) {
    if (!el || el.nodeType !== 1) return false;
    if (SKIP_TAGS.has(el.tagName)) return true;
    if (el.getAttribute("data-no-i18n") === "1") return true;
    if (el.closest && el.closest(".chat-msg-text, .doc-preview-body, .reader-trans-body, .log-box, pre, code, textarea, [data-no-i18n='1']")) {
      return true;
    }
    // Never touch generated data table cells (<tbody><td>), EXCEPT buttons/pills inside them
    if (el.closest && el.closest("tbody td") && !el.closest("button, .status-pill")) {
      return true;
    }
    return false;
  }

  function isUiChromeElement(el) {
    if (!el || el.nodeType !== 1) return false;
    if (isProtectedResultNode(el)) return false;
    return !!(el.closest && el.closest(UI_CHROME_SELECTOR));
  }

  function applyI18nToTree(root, lang) {
    const activeLang = lang || getUiLang();
    if (!root) return;
    _applying = true;
    try {
      // Pass 1: Explicit Android-style data-i18n="key" elements
      root.querySelectorAll("[data-i18n]").forEach((el) => {
        const key = el.getAttribute("data-i18n");
        if (key && STRINGS[key]) {
          const val = STRINGS[key][activeLang] || STRINGS[key]["zh-TW"];
          if (el.textContent !== val) el.textContent = val;
        }
      });
      root.querySelectorAll("[data-i18n-title]").forEach((el) => {
        const key = el.getAttribute("data-i18n-title");
        if (key && STRINGS[key]) {
          el.setAttribute("title", STRINGS[key][activeLang] || STRINGS[key]["zh-TW"]);
        }
      });

      // Pass 2: UI Chrome elements matched strictly against unified strings.json dictionary
      const walker = document.createTreeWalker(
        root,
        NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT,
        {
          acceptNode(node) {
            if (node.nodeType === 1) {
              if (isProtectedResultNode(node) || node.hasAttribute("data-i18n")) return NodeFilter.FILTER_REJECT;
              return NodeFilter.FILTER_ACCEPT;
            }
            if (node.nodeType === 3) {
              const p = node.parentElement;
              if (!p || p.hasAttribute("data-i18n") || !isUiChromeElement(p)) return NodeFilter.FILTER_REJECT;
              if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
              return NodeFilter.FILTER_ACCEPT;
            }
            return NodeFilter.FILTER_SKIP;
          },
        }
      );

      let node;
      while ((node = walker.nextNode())) {
        if (node.nodeType === 3) {
          let orig = ORIG_TEXT.get(node);
          if (orig === undefined) {
            orig = node.nodeValue;
            ORIG_TEXT.set(node, orig);
          }
          const nextVal = translateText(orig, activeLang);
          if (node.nodeValue !== nextVal) node.nodeValue = nextVal;
        } else if (node.nodeType === 1) {
          for (const attr of ["placeholder", "title"]) {
            if (!node.hasAttribute(attr)) continue;
            let map = ORIG_ATTR.get(node);
            if (!map) {
              map = {};
              ORIG_ATTR.set(node, map);
            }
            if (map[attr] === undefined) map[attr] = node.getAttribute(attr);
            const nextVal = translateText(map[attr], activeLang);
            if (node.getAttribute(attr) !== nextVal) node.setAttribute(attr, nextVal);
          }
        }
      }
    } finally {
      // Flush any mutations caused by applyI18nToTree itself so the observer NEVER loops!
      if (_observer) _observer.takeRecords();
      _applying = false;
    }
  }

  function scheduleI18nRefresh() {
    if (_applying || _rafId) return;
    _rafId = requestAnimationFrame(() => {
      _rafId = null;
      const lang = getUiLang();
      if (lang !== "zh-TW") applyI18nToTree(document.body, lang);
    });
  }

  function startI18nObserver() {
    if (_observer || typeof MutationObserver === "undefined") return;
    _observer = new MutationObserver((mutations) => {
      if (_applying || getUiLang() === "zh-TW") return;
      for (const m of mutations) {
        if (m.type === "childList" && m.addedNodes.length) {
          scheduleI18nRefresh();
          return;
        }
      }
    });
    _observer.observe(document.body, { childList: true, subtree: true });
  }

  function getUiLang() {
    try {
      const saved = localStorage.getItem(STORAGE_KEY);
      if (saved && SUPPORTED.has(saved)) return saved;
    } catch (e) {}
    return "zh-TW";
  }

  function updateLangButtons(lang) {
    const map = { "zh-TW": "btnLangZhTW", "zh-CN": "btnLangZhCN", "en": "btnLangEn" };
    Object.entries(map).forEach(([code, id]) => {
      const btn = document.getElementById(id);
      if (btn) btn.classList.toggle("active-copilot", code === lang);
    });
    document.documentElement.lang = lang === "en" ? "en" : (lang === "zh-CN" ? "zh-Hans" : "zh-Hant");
  }

  function setUiLang(lang, silent = false) {
    const code = SUPPORTED.has(lang) ? lang : "zh-TW";
    try { localStorage.setItem(STORAGE_KEY, code); } catch (e) {}
    if (window.STATE && window.STATE.settings) {
      window.STATE.settings.uiLang = code;
      if (typeof window.saveState === "function" && !silent) {
        try { window.saveState(); } catch (e) {}
      }
    }
    updateLangButtons(code);
    document.title = t("app.title");
    applyI18nToTree(document.body, code);

    if (!silent && typeof window.toast === "function") {
      const msgs = {
        "zh-TW": "🌐 介面與主語言：繁體中文（已依字典切換所有 UI 標籤，保留既有成果原文）",
        "zh-CN": "🌐 界面与主语言：简体中文（已依字典切换所有 UI 标签，保留既有成果原文）",
        "en": "🌐 Primary Language: English (UI labels switched via dictionary; existing results preserved)",
      };
      window.toast(msgs[code]);
    }
  }

  async function loadStringsResource() {
    try {
      const res = await fetch("/i18n/strings.json?v=" + Date.now()).then(r => r.json());
      if (res && typeof res === "object") {
        STRINGS = res;
        rebuildIndex();
        const lang = getUiLang();
        updateLangButtons(lang);
        document.title = t("app.title");
        if (lang !== "zh-TW") applyI18nToTree(document.body, lang);
      }
    } catch (e) {}
  }

  window.t = t;
  window.getUiLang = getUiLang;
  window.setUiLang = setUiLang;
  window.applyPsychAII18n = applyI18nToTree;
  window.translatePsychAIText = translateText;
  window.reloadPsychAIStrings = loadStringsResource;

  document.addEventListener("DOMContentLoaded", () => {
    updateLangButtons(getUiLang());
    startI18nObserver();
    loadStringsResource();
  });
})();

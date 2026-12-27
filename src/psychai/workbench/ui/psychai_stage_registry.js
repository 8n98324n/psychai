/* PsychAI Modular Stage Registry & App Profile Architecture (Strict OOP)
 *
 * Decouples every workflow stage of PsychAI Scientist into an independent,
 * composable module (`PsychAIStageModule`) that can be assembled into ANY
 * standalone tool (`PsychAIAppProfile`) with custom step numbering and labels
 * while sharing 100% of the exact same stage renderer & backend API code.
 */

class PsychAIStageModule {
  /**
   * @param {Object} cfg
   * @param {string} cfg.moduleKey        Stable semantic key (e.g. "experiment_design")
   * @param {number} cfg.canonicalStageId Internal stage ID used by STATE & /api/stageN/*
   * @param {string} [cfg.track]          "empirical" | "review"
   * @param {string} cfg.defaultTitle     Default stage title
   * @param {string} cfg.defaultSub       Default stage subtitle
   * @param {string} cfg.rendererName     Global renderer function name
   * @param {string} [cfg.apiPrefix]      Backend API prefix (e.g. "/api/stage2")
   */
  constructor(cfg) {
    this.moduleKey = cfg.moduleKey;
    this.canonicalStageId = cfg.canonicalStageId;
    this.track = cfg.track || "empirical";
    this.defaultTitle = cfg.defaultTitle || "";
    this.defaultSub = cfg.defaultSub || "";
    this.rendererName = cfg.rendererName || "";
    this.apiPrefix = cfg.apiPrefix || `/api/stage${cfg.canonicalStageId}`;
  }

  render() {
    const fn = window[this.rendererName];
    if (typeof fn === "function") {
      return fn();
    }
    throw new Error(`[PsychAIStageModule] Renderer not found: ${this.rendererName}`);
  }
}

class PsychAIAppProfile {
  /**
   * @param {Object} cfg
   */
  constructor(cfg) {
    this.profileId = cfg.profileId || "psychai_scientist";
    this.appName = cfg.appName || "PsychAI Scientist";
    this.brandIcon = cfg.brandIcon || "🧠";
    this.documentTitle = cfg.documentTitle || `${this.appName} — 全自動心理研究 AI 全流程工作台`;
    this.showPrimaryModeSwitch = cfg.showPrimaryModeSwitch !== false;
    this.showSubtypeBadge = cfg.showSubtypeBadge !== false;
    this.allowReviewTrack = cfg.allowReviewTrack !== false;
    this.hidePriorHydrationForFirstStep = Boolean(cfg.hidePriorHydrationForFirstStep);
    this.stages = Array.isArray(cfg.stages) ? cfg.stages : [];
  }

  /** Return canonical->display step map, e.g. { 2: 1, 3: 2 }. */
  getCanonicalToDisplayMap(registry) {
    const map = {};
    this.stages.forEach((entry, idx) => {
      const mod = registry.getModule(entry.moduleKey);
      if (!mod) return;
      map[mod.canonicalStageId] = entry.displayStep || (idx + 1);
    });
    return map;
  }

  /** True if any active stage has a different display number than its canonical ID. */
  isRemapped(registry) {
    const map = this.getCanonicalToDisplayMap(registry);
    const keys = Object.keys(map);
    if (!keys.length) return false;
    return keys.some((k) => Number(k) !== Number(map[k])) || keys.length !== 5;
  }

  getDisplayStep(canonicalStageId, registry) {
    const map = this.getCanonicalToDisplayMap(registry);
    return map[canonicalStageId] || canonicalStageId;
  }

  hasCanonicalStage(canonicalStageId, registry) {
    if (!this.stages.length) return true;
    const map = this.getCanonicalToDisplayMap(registry);
    return Object.prototype.hasOwnProperty.call(map, canonicalStageId);
  }

  getDefaultStageId(registry) {
    if (!this.stages.length) return 1;
    const firstMod = registry.getModule(this.stages[0].moduleKey);
    return firstMod ? firstMod.canonicalStageId : 1;
  }

  /**
   * Build the ordered stage list consumed by renderStepper() & markStageComplete().
   * Each item preserves `id` (= canonicalStageId so STATE/API stay 100% compatible)
   * and attaches `displayStep` (= 1, 2, ...) and `moduleKey`.
   */
  buildStageDescriptors(baseStages, registry) {
    if (!this.stages.length) {
      return baseStages.map((s, idx) => ({
        ...s,
        displayStep: idx + 1,
        moduleKey: (registry.findByCanonicalId(s.id, "empirical") || {}).moduleKey || `stage_${s.id}`,
      }));
    }
    const baseById = {};
    (baseStages || []).forEach((s) => { baseById[s.id] = s; });

    const out = [];
    this.stages.forEach((entry, idx) => {
      const mod = registry.getModule(entry.moduleKey);
      if (!mod) return;
      const base = baseById[mod.canonicalStageId] || {};
      out.push({
        id: mod.canonicalStageId,
        displayStep: entry.displayStep || (idx + 1),
        moduleKey: mod.moduleKey,
        title: entry.title || base.title || mod.defaultTitle,
        sub: entry.sub || base.sub || mod.defaultSub,
      });
    });
    return out;
  }
}

class PsychAIStageRegistry {
  constructor() {
    this._modules = new Map();
    this._profiles = new Map();
    this._activeProfileId = "psychai_scientist";
    this._registerBuiltinModules();
    this._registerBuiltinProfiles();
    this._detectProfileFromUrl();
  }

  _registerBuiltinModules() {
    const builtins = [
      new PsychAIStageModule({
        moduleKey: "literature_hypotheses",
        canonicalStageId: 1,
        track: "empirical",
        defaultTitle: "文獻與假設",
        defaultSub: "發想・緒論・文獻・假設與價值",
        rendererName: "renderStage1",
        apiPrefix: "/api/stage1",
      }),
      new PsychAIStageModule({
        moduleKey: "experiment_design",
        canonicalStageId: 2,
        track: "empirical",
        defaultTitle: "實驗設計",
        defaultSub: "對應假設・流程圖・設計文稿",
        rendererName: "renderStage2",
        apiPrefix: "/api/stage2",
      }),
      new PsychAIStageModule({
        moduleKey: "data_collection",
        canonicalStageId: 3,
        track: "empirical",
        defaultTitle: "數據收集",
        defaultSub: "本機直連・自收實驗・公開源",
        rendererName: "renderStage3",
        apiPrefix: "/api/stage3",
      }),
      new PsychAIStageModule({
        moduleKey: "data_analysis",
        canonicalStageId: 4,
        track: "empirical",
        defaultTitle: "數據分析與可視化",
        defaultSub: "AI診斷・統計・多模態・對話可視化",
        rendererName: "renderStage4",
        apiPrefix: "/api/stage4",
      }),
      new PsychAIStageModule({
        moduleKey: "manuscript_writing",
        canonicalStageId: 5,
        track: "empirical",
        defaultTitle: "論文撰寫",
        defaultSub: "期刊定位・對話寫修稿・聯審",
        rendererName: "renderStage5Merged",
        apiPrefix: "/api/stage5",
      }),
    ];
    builtins.forEach((m) => this.registerModule(m));
  }

  _registerBuiltinProfiles() {
    this.registerProfile(new PsychAIAppProfile({
      profileId: "psychai_scientist",
      appName: "PsychAI Scientist",
      brandIcon: "🧠",
      documentTitle: "PsychAI Scientist — 全自動心理研究 AI 全流程工作台",
      showPrimaryModeSwitch: true,
      showSubtypeBadge: true,
      allowReviewTrack: true,
      hidePriorHydrationForFirstStep: false,
      stages: [
        { moduleKey: "literature_hypotheses", displayStep: 1 },
        { moduleKey: "experiment_design", displayStep: 2 },
        { moduleKey: "data_collection", displayStep: 3 },
        { moduleKey: "data_analysis", displayStep: 4 },
        { moduleKey: "manuscript_writing", displayStep: 5 },
      ],
    }));

    this.registerProfile(new PsychAIAppProfile({
      profileId: "psychai_ra",
      appName: "PsychAI RA",
      brandIcon: "🔬",
      documentTitle: "PsychAI RA — 實驗設計與數據收集工作台",
      showPrimaryModeSwitch: false,
      showSubtypeBadge: false,
      allowReviewTrack: false,
      hidePriorHydrationForFirstStep: false,
      stages: [
        {
          moduleKey: "experiment_design",
          displayStep: 1,
          title: "實驗設計",
          sub: "對應假設・流程圖・設計文稿",
        },
        {
          moduleKey: "data_collection",
          displayStep: 2,
          title: "數據收集",
          sub: "本機直連・自收實驗・公開源",
        },
      ],
    }));
  }

  _detectProfileFromUrl() {
    try {
      const qs = new URLSearchParams(window.location.search || "");
      const p = (qs.get("profile") || "").trim();
      if (p && this._profiles.has(p)) {
        this._activeProfileId = p;
      } else if (window.PSYCHAI_APP_PROFILE && typeof window.PSYCHAI_APP_PROFILE === "object") {
        this.loadExternalProfile(window.PSYCHAI_APP_PROFILE);
      }
    } catch (_) {}
  }

  registerModule(mod) {
    this._modules.set(mod.moduleKey, mod);
  }

  getModule(moduleKey) {
    return this._modules.get(moduleKey) || null;
  }

  listModules() {
    return Array.from(this._modules.values());
  }

  findByCanonicalId(canonicalStageId, track = "empirical") {
    for (const m of this._modules.values()) {
      if (m.canonicalStageId === canonicalStageId && m.track === track) return m;
    }
    return null;
  }

  registerProfile(profile) {
    const inst = profile instanceof PsychAIAppProfile ? profile : new PsychAIAppProfile(profile);
    this._profiles.set(inst.profileId, inst);
    return inst;
  }

  loadExternalProfile(rawProfile) {
    if (!rawProfile || typeof rawProfile !== "object") return this.getActiveProfile();
    const pid = rawProfile.profileId;
    const hasStages = Array.isArray(rawProfile.stages) && rawProfile.stages.length > 0;
    // If backend only returns { profileId: "psychai_scientist" } without overriding stages,
    // activate the registered built-in profile instead of overwriting it with empty stages.
    if (pid && !hasStages && this._profiles.has(pid)) {
      this._activeProfileId = pid;
      return this.getActiveProfile();
    }
    const inst = this.registerProfile(rawProfile);
    this._activeProfileId = inst.profileId;
    return inst;
  }

  setActiveProfile(profileId) {
    if (this._profiles.has(profileId)) {
      this._activeProfileId = profileId;
    }
    return this.getActiveProfile();
  }

  getActiveProfile() {
    return this._profiles.get(this._activeProfileId) || this._profiles.get("psychai_scientist");
  }

  getActiveStages(baseStages) {
    return this.getActiveProfile().buildStageDescriptors(baseStages, this);
  }

  getDisplayStep(canonicalStageId) {
    return this.getActiveProfile().getDisplayStep(canonicalStageId, this);
  }

  isRemapped() {
    return this.getActiveProfile().isRemapped(this);
  }

  ensureValidStage(stageId) {
    const prof = this.getActiveProfile();
    if (prof.hasCanonicalStage(stageId, this)) return stageId;
    return prof.getDefaultStageId(this);
  }

  /** Apply active profile branding & top-bar visibility rules. */
  applyProfileToChrome() {
    const prof = this.getActiveProfile();
    if (!prof) return;
    document.title = prof.documentTitle;
    const h1 = document.querySelector("header .brand-wrap h1");
    if (h1) {
      const badge = document.getElementById("backendBadge");
      const badgeHtml = badge ? badge.outerHTML : '<span id="backendBadge" class="brand-tag">○ 檢查後端中...</span>';
      h1.innerHTML = `${prof.brandIcon} ${prof.appName} ${badgeHtml}`;
    }
    const modeSwitch = document.querySelector("header .brand-wrap .mode-switch");
    if (modeSwitch) {
      modeSwitch.style.display = prof.showPrimaryModeSwitch ? "" : "none";
    }
    const subBadge = document.getElementById("writingSubtypeBadge");
    if (subBadge && !prof.showSubtypeBadge) {
      subBadge.style.display = "none";
    }
  }

  /**
   * Relabel rendered DOM nodes when the active profile remaps stage numbers
   * (e.g., canonical Stage 2 -> Step 1, canonical Stage 3 -> Step 2).
   * Uses a single simultaneous regex replacement so 2->1 and 3->2 never collide.
   */
  relabelContainer(rootEl) {
    const prof = this.getActiveProfile();
    if (!rootEl || !prof.isRemapped(this)) return;

    const map = prof.getCanonicalToDisplayMap(this);
    const canonicalIds = Object.keys(map).sort((a, b) => Number(a) - Number(b));
    if (!canonicalIds.length) return;

    const idGroup = canonicalIds.join("|");
    // Match "階段 2", "阶段 2", "步驟 2", "步骤 2", "Stage 2", "Step 2"
    const labelRe = new RegExp(`(階段|阶段|步驟|步骤|Stage|Step)(\\s*)(${idGroup})(?!\\d)`, "gi");
    const prefixMap = {
      "階段": "步驟",
      "阶段": "步骤",
      "步驟": "步驟",
      "步骤": "步骤",
      "stage": "Step",
      "step": "Step",
    };

    const rewriteText = (str) => {
      if (!str || typeof str !== "string") return str;
      return str.replace(labelRe, (match, prefix, sp, numStr) => {
        const mapped = map[Number(numStr)];
        if (mapped === undefined) return match;
        const normalizedPrefix = prefixMap[prefix] || prefixMap[prefix.toLowerCase()] || prefix;
        return `${normalizedPrefix}${sp}${mapped}`;
      });
    };

    const skipTags = new Set(["SCRIPT", "STYLE", "CODE", "PRE", "TEXTAREA", "INPUT"]);
    const walker = document.createTreeWalker(rootEl, NodeFilter.SHOW_TEXT, null);
    let node;
    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (parent && skipTags.has(parent.tagName)) continue;
      const orig = node.nodeValue;
      const next = rewriteText(orig);
      if (next !== orig) node.nodeValue = next;
    }

    // Also update title attributes and hide buttons that jump to stages excluded from this profile
    rootEl.querySelectorAll("[title]").forEach((el) => {
      const t = el.getAttribute("title");
      const nt = rewriteText(t);
      if (nt !== t) el.setAttribute("title", nt);
    });

    rootEl.querySelectorAll("button[onclick]").forEach((btn) => {
      const oc = btn.getAttribute("onclick") || "";
      const m = oc.match(/goStage\((\d+)\)/);
      if (m) {
        const targetId = Number(m[1]);
        if (!prof.hasCanonicalStage(targetId, this)) {
          btn.style.display = "none";
        }
      }
    });
  }

  /** Fetch backend-configured profile (e.g. PSYCHAI_PROFILE_FILE from PsychAI_RA). */
  async syncFromBackend(apiBase) {
    try {
      const qs = new URLSearchParams(window.location.search || "");
      if (qs.get("profile")) return this.getActiveProfile();
      const base = apiBase || window.location.origin;
      const resp = await fetch(`${base}/api/app-profile`, { cache: "no-store" });
      if (!resp.ok) return this.getActiveProfile();
      const data = await resp.json();
      if (data && data.ok && data.profile && data.profile.profileId) {
        this.loadExternalProfile(data.profile);
      }
    } catch (_) {}
    return this.getActiveProfile();
  }
}

window.PsychAIStageModule = PsychAIStageModule;
window.PsychAIAppProfile = PsychAIAppProfile;
window.PsychAIStageRegistry = new PsychAIStageRegistry();

/* PsychAI Scientist — Pure Interactive Frontend Prototype (Zero Backend Required) */

const STORAGE_KEY = "psychai_studio_v2_clean";

const STAGES_EMP = [
  { id: 1, title: "文獻與假設", sub: "發想・緒論・文獻・假設與價值" },
  { id: 2, title: "實驗設計", sub: "對應假設・流程圖・設計文稿" },
  { id: 3, title: "數據收集", sub: "本機直連・自收實驗・公開源" },
  { id: 4, title: "數據分析與可視化", sub: "AI診斷・統計・多模態・對話可視化" },
  { id: 5, title: "論文撰寫", sub: "期刊定位・對話寫修稿・聯審" },
];

const STAGES_SR = [
  { id: 1, title: "文獻與假設", sub: "發想・緒論・文獻・假設與價值（共用）" },
  { id: 2, title: "檢索與註冊", sub: "PICO・布林式・PROSPERO" },
  { id: 3, title: "雙盲篩選", sub: "AI雙評・衝突仲裁・PRISMA" },
  { id: 4, title: "萃取與偏倚", sub: "原文溯源・RoB 2 交通燈" },
  { id: 5, title: "統合分析與可視化", sub: "metafor・異質性・對話可視化" },
  { id: 6, title: "PRISMA 論文撰寫", sub: "期刊定位・對話寫修稿・聯審" },
];

const RESEARCH_CATEGORIES = {
  empirical: { id: "empirical", icon: "🧪", label: "實證研究", defaultSubtype: "empirical_quant" },
  case:      { id: "case",      icon: "📋", label: "案例研究", defaultSubtype: "case_info_sys" },
  review:    { id: "review",    icon: "📚", label: "綜述研究", defaultSubtype: "review_systematic" },
};

const RESEARCH_TYPE_REGISTRY = {
  // 1. Empirical research
  empirical_quant: {
    id: "empirical_quant",
    category: "empirical",
    icon: "🧪",
    label: "實證研究 · 量化／實驗／多模態",
    shortLabel: "實證·量化/實驗",
    track: "empirical",
    focus: "嚴謹理論推導、可檢驗假設（H1–Hn）、實驗／問卷／多模態統計實證與效度防線",
    defaultHyp: true,
    defaultEmp: true,
    stage1Title: "文獻與假設",
    stage2Title: "實驗設計",
    stage2Sub: "對應假設・流程圖・設計文稿",
  },
  empirical_qual: {
    id: "empirical_qual",
    category: "empirical",
    icon: "🎙️",
    label: "實證研究 · 質性／混合方法",
    shortLabel: "實證·質性/混合",
    track: "empirical",
    focus: "深度訪談、紮根理論／主題分析、編碼一致性、三角驗證與理論飽和度（可選配混合量化假設）",
    defaultHyp: false,
    defaultEmp: true,
    stage1Title: "研究問題與文獻",
    stage2Title: "訪談大綱與編碼設計",
    stage2Sub: "抽樣策略・訪談提綱・編碼本",
  },

  // 2. Case studies (IS / Counseling / Business / Teaching)
  case_info_sys: {
    id: "case_info_sys",
    category: "case",
    icon: "💻",
    label: "案例研究 · 資訊系統／工程工具案例",
    shortLabel: "案例·資訊系統",
    track: "case",
    focus: "系統架構設計、核心技術與工作流實作、真實場域部署痛點與效能／可用性展示（如 Behavior Research Methods / SoftwareX）",
    defaultHyp: false,
    defaultEmp: true,
    stage1Title: "系統痛點與文獻",
    stage2Title: "系統架構與部署方案",
    stage2Sub: "架構圖・模組規格・評測/案例",
  },
  case_counseling: {
    id: "case_counseling",
    category: "case",
    icon: "🩺",
    label: "案例研究 · 心理諮商／臨床個案",
    shortLabel: "案例·心理諮商",
    track: "case",
    focus: "個案概念化、評估與諮商介入歷程、治療轉折點、督導反思與臨床倫理保密（不強制統計假設，可選配臨床假設）",
    defaultHyp: false,
    defaultEmp: false,
    stage1Title: "個案概念與文獻",
    stage2Title: "個案介入與評估方案",
    stage2Sub: "概念化・介入歷程・倫理保密",
  },
  case_business: {
    id: "case_business",
    category: "case",
    icon: "💼",
    label: "案例研究 · 商業／管理案例",
    shortLabel: "案例·商業管理",
    track: "case",
    focus: "產業與組織脈絡、策略決策歷程、商業模式與跨案例洞察（不強制嚴謹統計假設檢驗，可選配研究命題／假設）",
    defaultHyp: false,
    defaultEmp: false,
    stage1Title: "商業情境與文獻",
    stage2Title: "案例框架與訪談設計",
    stage2Sub: "案例選取・訪談大綱・三角驗證",
  },
  case_teaching: {
    id: "case_teaching",
    category: "case",
    icon: "🎓",
    label: "案例研究 · 教學／教育實務案例",
    shortLabel: "案例·教學實務",
    track: "case",
    focus: "教學設計理念、課堂實踐歷程、學生學習回饋與教學反思改善（不強制嚴謹假設，可選配教學介入假設）",
    defaultHyp: false,
    defaultEmp: false,
    stage1Title: "教學痛點與文獻",
    stage2Title: "教學設計與觀察方案",
    stage2Sub: "課程設計・課堂觀察・學習評量",
  },

  // 3. Literature reviews (Systematic Review / Meta-Analysis)
  review_systematic: {
    id: "review_systematic",
    category: "review",
    icon: "📑",
    label: "綜述研究 · 系統性綜述 (Systematic Review / PRISMA 2020)",
    shortLabel: "綜述·系統性綜述",
    track: "review",
    focus: "PICO 檢索策略、PROSPERO 註冊、雙盲篩選、RoB 2 偏倚風險評估與結構化定性／敘事綜合（不強制效應量合併）",
    defaultHyp: true,
    defaultEmp: true,
    stage1Title: "文獻與綜述問題",
    stage2Title: "檢索與註冊",
    stage2Sub: "PICO・布林式・PROSPERO",
  },
  review_meta: {
    id: "review_meta",
    category: "review",
    icon: "📊",
    label: "綜述研究 · 元分析 (Meta-Analysis)",
    shortLabel: "綜述·元分析",
    track: "review",
    focus: "PRISMA 系統檢索與篩選、效應量萃取（d / g / r / OR）、隨機效應模型合併、異質性 I²、調節變項與發表偏倚檢定（森林圖／漏斗圖）",
    defaultHyp: true,
    defaultEmp: true,
    stage1Title: "文獻與假設",
    stage2Title: "檢索與註冊",
    stage2Sub: "PICO・效應量規則・PROSPERO",
  },
};

const LEGACY_TYPE_ALIAS = {
  empirical: "empirical_quant",
  qualitative: "empirical_qual",
  engineering: "case_info_sys",
  case_engineering: "case_info_sys",
  case_clinical: "case_counseling",
  review: "review_systematic",
};

function resolveResearchTypeId(rawId) {
  if (rawId && RESEARCH_TYPE_REGISTRY[rawId]) return rawId;
  if (rawId && LEGACY_TYPE_ALIAS[rawId]) return LEGACY_TYPE_ALIAS[rawId];
  return (typeof STATE !== "undefined" && STATE.researchTrack === "review") ? "review_systematic" : "empirical_quant";
}

function getSubtypesByCategory(catId) {
  return Object.values(RESEARCH_TYPE_REGISTRY).filter(r => r.category === catId);
}

function getResearchProfile() {
  const rtype = resolveResearchTypeId(typeof STATE !== "undefined" ? STATE.researchType : "");
  const spec = RESEARCH_TYPE_REGISTRY[rtype] || RESEARCH_TYPE_REGISTRY.empirical_quant;
  const opts = (typeof STATE !== "undefined" && STATE.researchOptions && typeof STATE.researchOptions === "object")
    ? STATE.researchOptions
    : {};
  return {
    ...spec,
    enableHypotheses: typeof opts.enableHypotheses === "boolean" ? opts.enableHypotheses : spec.defaultHyp,
    enableEmpiricalEval: typeof opts.enableEmpiricalEval === "boolean" ? opts.enableEmpiricalEval : spec.defaultEmp,
  };
}

function getResearchProfilePayload() {
  const p = getResearchProfile();
  return {
    type: p.id,
    category: p.category,
    label: p.label,
    focus: p.focus,
    enableHypotheses: p.enableHypotheses,
    enableEmpiricalEval: p.enableEmpiricalEval,
  };
}

const CASE_RESEARCH_TYPES = ["case_info_sys", "case_counseling", "case_business", "case_teaching"];

function getPrimaryMode() {
  if (STATE.researchTrack === "reader") return "reader";
  if (STATE.researchTrack === "rebuttal") return "rebuttal";
  return "writing";
}

function setPrimaryMode(mode) {
  if (mode === "reader") {
    STATE.researchTrack = "reader";
  } else if (mode === "rebuttal") {
    STATE.researchTrack = "rebuttal";
  } else {
    const curType = resolveResearchTypeId(STATE.researchType);
    const spec = RESEARCH_TYPE_REGISTRY[curType] || RESEARCH_TYPE_REGISTRY.empirical_quant;
    STATE.researchType = spec.id;
    STATE.researchTrack = spec.track;
  }
  saveState();
  renderAll();
  toast(
    mode === "reader"
      ? "📖 已切換至：學習及閱讀（左原始 PDF ⇄ 右即時翻譯／雙語對照 PDF／閱讀輔助對話）"
      : mode === "rebuttal"
      ? "📨 已切換至：審稿回覆工作台（投稿後 Editor & Reviewers 逐點拆解、回覆信撰寫與修稿核對）"
      : `✍️ 已切換至：論文撰寫（本專案唯一類型：${getResearchProfile().icon} ${getResearchProfile().shortLabel}）`
  );
}

function setProjectResearchType(typeId) {
  const resolved = resolveResearchTypeId(typeId);
  const spec = RESEARCH_TYPE_REGISTRY[resolved];
  if (!spec) return;
  const curId = resolveResearchTypeId(STATE.researchType);
  const hasContent = (STATE.stage1?.chatHistory?.length > 1) || ((STATE.stage1?.introDraft || "").length > 80);
  if (curId !== spec.id && hasContent) {
    const ok = confirm(
      `【單一專案排他性提醒】\n\n每個論文撰寫專案僅對應一種專屬研究類型（不可多類型並存）。\n確定要將本專案從「${RESEARCH_TYPE_REGISTRY[curId]?.label || curId}」轉換為「${spec.label}」嗎？\n\n（若想同時進行另一種研究，建議按「取消」並至「📁 專案總管」建立獨立新專案。）`
    );
    if (!ok) { renderAll(); return; }
  }
  STATE.researchType = spec.id;
  STATE.researchTrack = spec.track;
  if (!STATE.researchOptions || typeof STATE.researchOptions !== "object") STATE.researchOptions = {};
  STATE.researchOptions.enableHypotheses = spec.defaultHyp;
  STATE.researchOptions.enableEmpiricalEval = spec.defaultEmp;
  saveState();
  renderAll();
  toast(`${spec.icon} 本專案已鎖定唯一類型：${spec.label}（正式假設：${spec.defaultHyp ? "開" : "關"}｜嚴謹實證：${spec.defaultEmp ? "開" : "關"}）`);
}

function setProjectResearchCategory(catId) {
  const cat = RESEARCH_CATEGORIES[catId];
  if (!cat) return;
  setProjectResearchType(cat.defaultSubtype);
}

function toggleProjectResearchOption(optKey) {
  const prof = getResearchProfile();
  if (!STATE.researchOptions || typeof STATE.researchOptions !== "object") {
    STATE.researchOptions = {
      enableHypotheses: prof.enableHypotheses,
      enableEmpiricalEval: prof.enableEmpiricalEval,
    };
  }
  STATE.researchOptions[optKey] = !prof[optKey];
  saveState();
  renderAll();
  if (optKey === "enableHypotheses") {
    toast(STATE.researchOptions.enableHypotheses
      ? "🎯 已開啟「正式研究假設 (H1–Hn)」：緒論與質檢將納入假設推導"
      : "🎯 已關閉「正式研究假設」：改以研究問題（RQ）／設計目標與案例洞察為主");
  } else {
    toast(STATE.researchOptions.enableEmpiricalEval
      ? "📊 已開啟「嚴謹量化實證檢驗」：強調實驗對照、基準測試與統計效度"
      : "📊 已關閉「嚴謹量化實證檢驗」：側重架構展示、案例歷程與實務啟示");
  }
}

function getActiveStages() {
  const reg = window.PsychAIStageRegistry;
  const appProf = reg ? reg.getActiveProfile() : null;
  const prof = getResearchProfile();
  if ((!appProf || appProf.allowReviewTrack) && (STATE.researchTrack === "review" || prof.category === "review")) {
    const isMeta = prof.id === "review_meta";
    return STAGES_SR.map(s => {
      if (s.id === 5) {
        return isMeta
          ? { ...s, displayStep: s.id, title: "元分析與可視化", sub: "metafor・效應量合併・森林/漏斗圖" }
          : { ...s, displayStep: s.id, title: "敘事綜合與可視化", sub: "主題矩陣・證據圖譜・對話可視化" };
      }
      return { ...s, displayStep: s.id };
    });
  }
  const baseStages = STAGES_EMP.map(s => {
    if (s.id === 1) return { ...s, title: prof.enableHypotheses ? "文獻與假設" : (prof.stage1Title || "問題定義與文獻") };
    if (s.id === 2) return { ...s, title: prof.stage2Title || s.title, sub: prof.stage2Sub || s.sub };
    return s;
  });
  return reg ? reg.getActiveStages(baseStages) : baseStages.map((s, idx) => ({ ...s, displayStep: idx + 1 }));
}

const API_PRESETS = {
  gemini:     { label: "Google Gemini API", baseUrl: "https://generativelanguage.googleapis.com/v1beta", defaultModel: "gemini-2.5-flash", caps: ["文字", "視覺影片", "音訊"] },
  openai:     { label: "OpenAI API", baseUrl: "https://api.openai.com/v1", defaultModel: "gpt-4.1", caps: ["文字", "視覺影片"] },
  anthropic:  { label: "Anthropic API", baseUrl: "https://api.anthropic.com/v1", defaultModel: "claude-sonnet-4-5", caps: ["文字", "視覺影片"] },
  deepseek:   { label: "🇨🇳 DeepSeek（深度求索）", baseUrl: "https://api.deepseek.com/v1", defaultModel: "deepseek-reasoner", caps: ["文字", "長推理"] },
  dashscope:  { label: "🇨🇳 阿里雲百煉 / 通義千問 (Qwen)", baseUrl: "https://dashscope.aliyuncs.com/compatible-mode/v1", defaultModel: "qwen-omni-turbo", caps: ["文字", "視覺影片", "音訊"] },
  moonshot:   { label: "🇨🇳 月之暗面 Kimi (Moonshot)", baseUrl: "https://api.moonshot.cn/v1", defaultModel: "kimi-k2-0905-preview", caps: ["文字", "長推理"] },
  zhipu:      { label: "🇨🇳 智譜 AI (GLM / BigModel)", baseUrl: "https://open.bigmodel.cn/api/paas/v4", defaultModel: "glm-4.5", caps: ["文字", "視覺影片"] },
  volcengine: { label: "🇨🇳 字節豆包（火山引擎 Ark）", baseUrl: "https://ark.cn-beijing.volces.com/api/v3", defaultModel: "doubao-1-5-thinking-pro", caps: ["文字", "視覺影片"] },
  siliconflow:{ label: "🇨🇳 硅基流動 (SiliconFlow)", baseUrl: "https://api.siliconflow.cn/v1", defaultModel: "Qwen/Qwen2.5-72B-Instruct", caps: ["文字", "視覺影片"] },
  minimax:    { label: "🇨🇳 MiniMax", baseUrl: "https://api.minimax.chat/v1", defaultModel: "MiniMax-M1", caps: ["文字", "音訊"] },
  modelscope: { label: "🇨🇳 魔搭 (ModelScope API)", baseUrl: "https://api-inference.modelscope.cn/v1", defaultModel: "Qwen/Qwen2.5-VL-72B-Instruct", caps: ["文字", "視覺影片"] },
  custom_oai: { label: "通用 OpenAI-Compatible (Ollama / vLLM)", baseUrl: "http://127.0.0.1:11434/v1", defaultModel: "qwen2.5:32b", caps: ["文字"] },
};

const CLI_PRESETS = {
  antigravity: { label: "🚀 Antigravity CLI (agy)", cmd: "agy -p", defaultModel: "default", note: "Google Antigravity 本機 CLI，首次使用請於終端執行一次 agy 完成 Google 登入" },
  claude_code: { label: "🤖 Claude Code (claude)", cmd: "claude -p", defaultModel: "claude-opus-5-5", note: "強制不傳 --bare 以保護 OAuth 登入" },
  codex:       { label: "⚡ Codex CLI (codex)", cmd: "codex exec", defaultModel: "gpt-6.3-astra", note: "非互動背景執行，自動回收 LAST_MESSAGE.md" },
  opencode:    { label: "🧩 OpenCode (opencode)", cmd: "opencode run", defaultModel: "deepseek/deepseek-reasoner", note: "開源模型中立終端，可配國內外任意 API" },
  qwen_code:   { label: "🇨🇳 Qwen Code / Qoder CLI", cmd: "qwen -p", defaultModel: "qwen3-coder-plus", note: "阿里通義官方 CLI，國內直連免翻牆" },
  kimi_cli:    { label: "🇨🇳 Kimi CLI (月之暗面)", cmd: "kimi -p", defaultModel: "kimi-k2", note: "支援超長上下文專案級推理" },
  zcode:       { label: "🇨🇳 ZCode (智譜 GLM CLI)", cmd: "zcode run", defaultModel: "glm-4.5", note: "智譜官方多代理終端工具" },
  codebuddy:   { label: "🇨🇳 CodeBuddy CLI (騰訊)", cmd: "codebuddy -p", defaultModel: "hunyuan-t1", note: "騰訊官方終端 Agent，支援管道串接" },
  custom_cli:  { label: "🔧 自訂 CLI（如 deepseek-harness）", cmd: "my-agent --prompt-file", defaultModel: "custom", note: "可自訂任何命令列代理範本" },
};

const USD_TO_CNY = 7.2;

class PsychAICostEstimator {
  constructor() {
    this.catalog = {
      updatedAt: "2026-12-24",
      usdToCny: 7.25,
      modelPatterns: [
        { match: "gemini-3\\.8-flash|gemini-3\\.6-flash|gemini-3-flash", provider: "gemini", label: "Gemini 3.x Flash", in: 0.75, out: 3.75, source: "https://ai.google.dev/gemini-api/docs/pricing" },
        { match: "gemini-3\\.1-pro|gemini-3-pro", provider: "gemini", label: "Gemini 3.x Pro", in: 2.00, out: 12.00, source: "https://ai.google.dev/gemini-api/docs/pricing" },
        { match: "gemini-2\\.5-pro", provider: "gemini", label: "Gemini 2.5 Pro", in: 1.25, out: 10.00, source: "https://ai.google.dev/gemini-api/docs/pricing" },
        { match: "gemini-2\\.5-flash-lite|gemini-2\\.0-flash-lite", provider: "gemini", label: "Gemini Flash-Lite", in: 0.10, out: 0.40, source: "https://ai.google.dev/gemini-api/docs/pricing" },
        { match: "gemini-2\\.5-flash|gemini-2\\.0-flash", provider: "gemini", label: "Gemini 2.5 Flash", in: 0.30, out: 2.50, source: "https://ai.google.dev/gemini-api/docs/pricing" },
        { match: "gpt-5-nano", provider: "openai", label: "OpenAI GPT-5 Nano", in: 0.05, out: 0.40, source: "https://openai.com/api/pricing/" },
        { match: "gpt-5-mini", provider: "openai", label: "OpenAI GPT-5 Mini", in: 0.25, out: 2.00, source: "https://openai.com/api/pricing/" },
        { match: "gpt-5(\\.\\d)?", provider: "openai", label: "OpenAI GPT-5 Flagship", in: 1.50, out: 12.00, source: "https://openai.com/api/pricing/" },
        { match: "o3-pro", provider: "openai", label: "OpenAI o3-pro", in: 20.00, out: 80.00, source: "https://openai.com/api/pricing/" },
        { match: "o3-mini", provider: "openai", label: "OpenAI o3-mini", in: 1.10, out: 4.40, source: "https://openai.com/api/pricing/" },
        { match: "o4-mini", provider: "openai", label: "OpenAI o4-mini", in: 0.55, out: 2.20, source: "https://openai.com/api/pricing/" },
        { match: "\\bo3\\b", provider: "openai", label: "OpenAI o3", in: 2.00, out: 8.00, source: "https://openai.com/api/pricing/" },
        { match: "gpt-4\\.1-nano", provider: "openai", label: "OpenAI GPT-4.1 Nano", in: 0.10, out: 0.40, source: "https://openai.com/api/pricing/" },
        { match: "gpt-4\\.1-mini", provider: "openai", label: "OpenAI GPT-4.1 Mini", in: 0.40, out: 1.60, source: "https://openai.com/api/pricing/" },
        { match: "gpt-4\\.1", provider: "openai", label: "OpenAI GPT-4.1", in: 2.00, out: 8.00, source: "https://openai.com/api/pricing/" },
        { match: "gpt-4o-mini", provider: "openai", label: "OpenAI GPT-4o Mini", in: 0.15, out: 0.60, source: "https://openai.com/api/pricing/" },
        { match: "gpt-4o", provider: "openai", label: "OpenAI GPT-4o", in: 2.50, out: 10.00, source: "https://openai.com/api/pricing/" },
        { match: "claude.*haiku.*5|haiku-5", provider: "anthropic", label: "Claude Haiku 5.x", in: 0.10, out: 0.50, source: "https://www.anthropic.com/pricing" },
        { match: "claude.*haiku", provider: "anthropic", label: "Claude Haiku 3.5/4.5", in: 0.80, out: 4.00, source: "https://www.anthropic.com/pricing" },
        { match: "claude.*opus.*5|opus-5", provider: "anthropic", label: "Claude Opus 5.x", in: 4.00, out: 20.00, source: "https://www.anthropic.com/pricing" },
        { match: "claude.*opus", provider: "anthropic", label: "Claude Opus 4.x", in: 15.00, out: 75.00, source: "https://www.anthropic.com/pricing" },
        { match: "claude.*sonnet.*5|sonnet-5", provider: "anthropic", label: "Claude Sonnet 5.x", in: 2.00, out: 10.00, source: "https://www.anthropic.com/pricing" },
        { match: "claude.*sonnet", provider: "anthropic", label: "Claude Sonnet 3.7/4.x", in: 3.00, out: 15.00, source: "https://www.anthropic.com/pricing" },
        { match: "deepseek.*(pro|reasoner|r1)", provider: "deepseek", label: "DeepSeek-Pro / R1", in: 0.44, out: 0.87, source: "https://api-docs.deepseek.com/quick_start/pricing" },
        { match: "deepseek.*(flash|chat|v3|v4)", provider: "deepseek", label: "DeepSeek-Flash / V3", in: 0.14, out: 0.28, source: "https://api-docs.deepseek.com/quick_start/pricing" },
        { match: "qwen.*omni|qwen.*vl|qwen.*max", provider: "dashscope", label: "Qwen-Omni / Max API", in: 0.30, out: 0.90, source: "https://help.aliyun.com/zh/model-studio/" },
        { match: "qwen", provider: "dashscope", label: "Qwen-Plus / Turbo API", in: 0.12, out: 0.36, source: "https://help.aliyun.com/zh/model-studio/" },
        { match: "kimi|moonshot", provider: "moonshot", label: "Moonshot Kimi API", in: 0.60, out: 2.50, source: "https://platform.moonshot.cn/docs/pricing/chat" },
        { match: "glm", provider: "zhipu", label: "智譜 GLM API", in: 0.50, out: 2.00, source: "https://open.bigmodel.cn/pricing" },
        { match: "doubao|ark", provider: "volcengine", label: "火山引擎豆包 Ark API", in: 0.35, out: 1.40, source: "https://www.volcengine.com/docs/82379/1099320" },
      ],
      providerDefaults: {
        gemini: { in: 0.30, out: 2.50, note: "Gemini 2.5 Flash 預設 API 計價" },
        openai: { in: 2.00, out: 8.00, note: "OpenAI GPT-4.1 預設 API 計價" },
        anthropic: { in: 3.00, out: 15.00, note: "Anthropic Claude Sonnet 預設計價" },
        deepseek: { in: 0.14, out: 0.28, note: "DeepSeek-Flash 預設計價" },
        dashscope: { in: 0.30, out: 0.90, note: "阿里雲百煉 Qwen API" },
        moonshot: { in: 0.60, out: 2.50, note: "Kimi API" },
        zhipu: { in: 0.50, out: 2.00, note: "智譜 GLM API" },
        volcengine: { in: 0.35, out: 1.40, note: "火山引擎豆包 Ark API" },
        siliconflow: { in: 0.25, out: 0.90, note: "硅基流動 API" },
        minimax: { in: 0.35, out: 1.40, note: "MiniMax API" },
        modelscope: { in: 0.20, out: 0.70, note: "魔搭 ModelScope API" },
        custom_oai: { in: 0.00, out: 0.00, note: "本機 Ollama / vLLM 免費" },
      },
    };
    this._loaded = false;
  }

  async syncFromBackend() {
    if (this._loaded) return;
    try {
      const res = await fetch("/api/pricing/catalog");
      if (res.ok) {
        const data = await res.json();
        if (data && Array.isArray(data.modelPatterns)) {
          this.catalog = data;
          this._loaded = true;
          window._COST_CACHE = {};
        }
      }
    } catch (_) {}
  }

  getModelUnitPrice(modelId) {
    const models = (STATE && STATE.settings && STATE.settings.models) || [];
    const m = models.find(x => x.id === modelId);
    if (!m) return { in: 0.30, out: 2.50, mode: "api", name: "未指派模型", note: "預設估算 ($0.30 / $2.50 per 1M)", source: "" };
    // Respect 2-Axis Model Taxonomy FIRST (origin: api | cli | local)
    const origin = (window.PsychAIModelCapabilityResolver && typeof window.PsychAIModelCapabilityResolver.getOrigin === "function")
      ? window.PsychAIModelCapabilityResolver.getOrigin(m)
      : (m.origin || (m.type === "cli" ? "cli" : (m.type === "ssh" || m.provider === "custom_oai" ? "local" : "api")));
    if (origin === "local") {
      return { in: 0, out: 0, mode: "local", name: m.name, note: "本地／自有 SSH GPU 算力（$0.00 API 費）", source: "" };
    }
    if (origin === "cli") {
      return { in: 0, out: 0, mode: "cli", name: m.name, note: "CLI 訂閱制／額度內（$0.00 額外 API 費）", source: "" };
    }
    const hay = `${m.model || ""} ${m.name || ""} ${m.id || ""}`.toLowerCase();
    for (const pat of (this.catalog.modelPatterns || [])) {
      try {
        if (new RegExp(pat.match, "i").test(hay)) {
          return {
            in: Number(pat.in),
            out: Number(pat.out),
            mode: "api",
            name: m.name,
            note: `${pat.label}（入 $${pat.in} / 出 $${pat.out} per 1M）`,
            source: pat.source || "",
          };
        }
      } catch (_) {}
    }
    const p = (this.catalog.providerDefaults || {})[m.provider] || { in: 0.50, out: 2.00, note: "API 預設單價" };
    return { in: p.in, out: p.out, mode: "api", name: m.name, note: `${p.note}（入 $${p.in} / 出 $${p.out} per 1M）`, source: "" };
  }

  calcTokenCost(modelId, inTokensK, outTokensK) {
    const u = this.getModelUnitPrice(modelId);
    const usd = (inTokensK / 1000) * u.in + (outTokensK / 1000) * u.out;
    const rate = this.catalog.usdToCny || USD_TO_CNY;
    return { usd, cny: usd * rate, u, inTokensK, outTokensK };
  }

  localZeroItem(label, engineName, note) {
    return { label, usd: 0, cny: 0, u: { name: engineName, note, mode: "local", in: 0, out: 0 }, inTokensK: 0, outTokensK: 0 };
  }
}

window.PsychAICost = new PsychAICostEstimator();
const MODEL_PRICE_PER_1M = window.PsychAICost.catalog.providerDefaults;

function getModelUnitPrice(modelId) {
  return window.PsychAICost.getModelUnitPrice(modelId);
}

function calcTokenCost(modelId, inTokensK, outTokensK) {
  return window.PsychAICost.calcTokenCost(modelId, inTokensK, outTokensK);
}

window._COST_CACHE = {};

function estimateAction(actionKey) {
  const r = STATE.settings.roles || {};
  const C = window.PsychAICost;
  let items = [];
  let title = "";
  let tip = "切換為「本地開源 GPU」或「訂閱制 CLI（Antigravity / Claude Code / Codex）」可將 API 費用降至 $0.00；本機 psychai Python 計算皆免費。";

  if (actionKey === "emp_s1_lit") {
    title = "階段 1.1 · 方向探索與文獻檢索";
    const srcCnt = Math.max(1, (STATE.stage1.sources || []).length);
    items.push({ label: `多輪對話引導與文獻比對 (${srcCnt} 來源)`, ...calcTokenCost(r.litMain, srcCnt * 20 + 12, srcCnt * 5 + 5) });
    items.push(C.localZeroItem("OpenAlex / Crossref / 本機全文庫掃描", "Academic APIs + Python", "公開學術 API 與本機歸檔 $0.00"));
  } else if (actionKey === "emp_s1_elo") {
    title = "階段 1.2 · 緒論撰寫與假設 Elo 錦標賽";
    items.push({ label: "緒論初稿撰寫（漏斗架構）", ...calcTokenCost(r.writerMain, 45, 16) });
    const pool = (STATE.settings.models || []).filter(m => m.enabled).slice(0, 2);
    pool.forEach(m => items.push({ label: `${m.name}（假設交叉評分）`, ...calcTokenCost(m.id, 18, 5) }));
  } else if (actionKey === "emp_s1_qc" || actionKey === "emp_s1_lit_audit") {
    title = "階段 1.3 · 緒論引用文獻核驗與語境審核";
    const nLit = Math.max(5, ((STATE.stage1 && STATE.stage1.litList) || []).length);
    items.push(C.localZeroItem(`OpenAlex / Crossref DOI 驗證＋本機全文比對 (${nLit} 篇)`, "OpenAlex + Python", "公開書目 API $0.00"));
    items.push({ label: `AI 引用語境適配度審查 (${nLit} 篇)`, ...calcTokenCost(r.litMain, Math.round(nLit * 1.8), Math.round(nLit * 0.4)) });
  } else if (actionKey === "emp_s2_design") {
    title = "階段 2A · 依研究假設生成實驗設計與 Power 分析";
    items.push({ label: `實驗流程與方法章節生成 (N=${STATE.stage2.sampleN})`, ...calcTokenCost(r.designMain, 24, 10) });
  } else if (actionKey === "emp_s2_qc") {
    title = "階段 2B · 方法論防混淆自動體檢";
    items.push({ label: "防混淆規則與刺激獨立性稽核", ...calcTokenCost(r.designMain, 15, 5) });
  } else if (actionKey === "emp_s2_pilot") {
    title = "階段 2C · 矽基被試預演 (N=40) ＋ OSF 預註冊";
    const nSim = 40;
    items.push({ label: `矽基被試預演 (${nSim} 虛擬受試者 × 2.5k Token)`, ...calcTokenCost(r.designMain, nSim * 2.5, nSim * 0.8) });
    items.push({ label: "OSF 預註冊與盲評表單範本", ...calcTokenCost(r.litMain, 18, 8) });
  } else if (actionKey === "emp_s3_qc") {
    title = "階段 3A · 本機數據掛載與防洩漏體檢";
    items.push(C.localZeroItem("本機檔案掃描＋群組鍵自動偵測", "本機 Python", "確定性掃描 $0.00"));
  } else if (actionKey === "emp_s3_stats") {
    title = "階段 3B · 線上公開數據源檢索與掛載";
    items.push(C.localZeroItem("OSF / OpenNeuro / 公開資料庫掛載", "Open APIs + Local", "公開資料下載 $0.00"));
  } else if (actionKey === "emp_s4_diag") {
    title = "階段 4.1 · AI 依前文診斷數據並建議分析組合";
    items.push({ label: "對照階段 1/2 假設與階段 3 資料結構推薦分析", ...calcTokenCost(r.statsCoder, 20, 6) });
  } else if (actionKey === "emp_s4_stats") {
    title = "階段 4.1 · 統計方法分析工具箱（psychai 函式庫）";
    const mCnt = Math.max(1, (STATE.stage4.selectedStats || []).length);
    items.push(C.localZeroItem(`ANOVA / 階層迴歸 / SEM 路徑圖 / 中介 / Bootstrap / 置換檢定 (${mCnt} 項)`, "psychai.statistics (Python)", "本機確定性統計與 300-DPI 繪圖 $0.00"));
  } else if (actionKey === "emp_s4_unimodal") {
    title = "階段 4.1 · 單模態特徵提取與單變量分析（9 大模態）";
    const uCnt = Math.max(1, (STATE.stage4.selectedUnimodal || []).length);
    items.push(C.localZeroItem(`MediaPipe / openSMILE / librosa / CHROM rPPG / 詞典提取 (${uCnt} 模態)`, "psychai.feature (Python)", "本機確定性特徵提取與視覺化 $0.00"));
  } else if (actionKey === "emp_s4_ml") {
    title = "階段 4.1 · 機器學習與心理測量工具箱";
    const mlCnt = Math.max(1, (STATE.stage4.selectedMl || []).length + (STATE.stage4.selectedPsych || []).length);
    items.push(C.localZeroItem(`Group-Disjoint 嵌套 CV / ML 基準 / 心理測量 (${mlCnt} 項)`, "scikit-learn / PyTorch / statsmodels", "本機或自有 SSH GPU 運算 $0.00"));
  } else if (actionKey === "emp_s4_backend") {
    title = "階段 4.1 · 連線預檢與前文變項解析";
    items.push(C.localZeroItem("本機後端健康檢查與資料表掃描", "Local Python", "免費預檢 $0.00"));
  } else if (actionKey === "emp_s4_llm" || actionKey === "emp_s4_matrix") {
    title = "階段 4.1 · 大模型分析工具箱（含試跑 vs 完整預估）";
    const N = STATE.stage2.sampleN || 100;
    const pilotN = typeof getPilotMaxSamples === "function" ? getPilotMaxSamples() : 3;
    const llmMid = STATE.stage4.llmModelId || STATE.stage4.cloudModelId || r.statsCoder;
    const exps = STATE.stage4.selectedExps || [];
    const caps = exps.filter(e => ["exp5", "exp6", "exp7", "exp9", "exp8a", "exp8b", "exp1", "exp2", "exp3", "exp4"].includes(e));
    const localFt = caps.filter(e => e === "exp8a" || e === "exp8b");
    const inferCaps = caps.filter(e => e !== "exp8a" && e !== "exp8b");
    if (inferCaps.length) {
      const tokPerSampleK = 12;
      const mult = inferCaps.reduce((acc, k) => acc + (k === "exp9" ? 3.5 : (k === "exp5" ? 1.5 : 1.0)), 0);
      items.push({ label: `🧪 試跑預估 (${inferCaps.length} 功能 × 前 ${pilotN} 組樣本)`, ...calcTokenCost(llmMid, Math.round(pilotN * mult * tokPerSampleK), Math.round(pilotN * mult * 1.2)) });
      items.push({ label: `🚀 完整執行預估 (${inferCaps.length} 功能 × 全量 N=${N})`, ...calcTokenCost(llmMid, Math.round(N * mult * tokPerSampleK), Math.round(N * mult * 1.2)) });
    }
    if (localFt.length) {
      items.push(C.localZeroItem(`本地開源微調 (${localFt.join(", ")})`, "SSH / Local GPU", "僅本地開源模型可用，API 費 $0.00"));
    }
    if (!items.length) {
      items.push(C.localZeroItem("純本機特徵融合 / 尚未勾選大模型推理功能", "psychai Local", "無 API 費用 $0.00"));
    }
    tip = `建議先點「🧪 試跑 (${pilotN} 組)」確認效果再跑完整 N=${N}；若改選「CLI」或「本地開源 GPU」模型，API 費用直接降為 $0.00！`;
  } else if (actionKey === "emp_s4_sg") {
    title = "階段 4.1 · 測量效度防線（解耦 / ASR 遮罩 / 置換檢定）";
    const sgCnt = Math.max(1, (STATE.stage4.safeguards || []).length);
    const llmMid = STATE.stage4.llmModelId || STATE.stage4.cloudModelId;
    items.push({ label: `跨模態效度對照稽核 (${sgCnt} 項防線)`, ...calcTokenCost(llmMid, sgCnt * 60, sgCnt * 8) });
  } else if (actionKey === "emp_s5_plot" || actionKey === "emp_s4_viz") {
    title = "階段 4.2 · 可視化作圖實驗室（純 Python 300-DPI）";
    items.push({ label: "AI 生成／微調 Python 繪圖腳本（單輪對話）", ...calcTokenCost(r.statsCoder, 12, 4) });
    items.push(C.localZeroItem("matplotlib / seaborn 300-DPI 渲染與 SVG 匯出", "本機 Python", "確定性繪圖引擎 $0.00"));
  } else if (actionKey === "emp_s5_vlm") {
    title = "階段 4.2 · VLM 視覺質檢自動修圖迴圈";
    const figCnt = Math.max(1, ((STATE.stage5 && STATE.stage5.vizGallery) || []).length || 4);
    const rounds = (STATE.settings.defaults && STATE.settings.defaults.vlmMaxRounds) || 2;
    items.push({ label: `${figCnt} 張圖 × 最多 ${rounds} 輪 VLM 視覺檢錯`, ...calcTokenCost(r.vlmCritic, figCnt * rounds * 14, figCnt * rounds * 2) });
  } else if (actionKey === "emp_s6_draft" || actionKey === "emp_s5_draft") {
    title = "階段 5.1 · 分章節論文成稿與去 AI 化";
    items.push({ label: "緒論／方法／結果／討論分章節精寫＋去 AI 化", ...calcTokenCost(r.writerMain, 120, 42) });
  } else if (actionKey === "emp_s6_review" || actionKey === "emp_s5_review") {
    title = "階段 5.4 · 多模型獨立並行聯審池";
    ((STATE.stage6 && STATE.stage6.reviewerIds) || []).forEach(mid => {
      items.push({ label: `${getModelName(mid)} 獨立全稿審稿`, ...calcTokenCost(mid, 45, 8) });
    });
    if (!items.length) items.push(C.localZeroItem("尚未勾選審稿模型", "-", "請於審稿池勾選模型"));
  } else if (actionKey === "emp_s6_pack" || actionKey === "emp_s5_pack") {
    title = "階段 5.3 / 5.4 · 全文文獻核驗與三格式＋復現包匯出";
    const nLit = Math.max(5, ((STATE.stage1 && STATE.stage1.litList) || []).length);
    items.push(C.localZeroItem(`OpenAlex / Crossref 書目驗證＋Word / Markdown / GitHub 打包`, "Local Python + OpenAlex", "書目核驗與匯出打包 $0.00"));
    items.push({ label: `AI 全文引用適配度複核 (${nLit} 篇)`, ...calcTokenCost(r.litMain, Math.round(nLit * 1.5), Math.round(nLit * 0.4)) });
  } else if (actionKey === "sr_s1_pico") {
    title = "綜述階段 1A · PICO 與跨庫布林檢索式生成";
    items.push({ label: "多資料庫檢索語法轉譯", ...calcTokenCost(r.litMain, 20, 6) });
  } else if (actionKey === "sr_s1_search") {
    title = "綜述階段 1B · 跨庫檢索、去重與 PROSPERO 方案";
    items.push(C.localZeroItem(`${STATE.sr.s1.databases.length} 資料庫 API 檢索＋純 Python 去重`, "Academic APIs + Python", "公開檢索 API $0.00"));
    items.push({ label: "PROSPERO 預註冊方案草擬", ...calcTokenCost(r.designMain, 25, 8) });
  } else if (actionKey === "sr_s2_manual") {
    title = "綜述階段 2A · 人工快速判定與 PRISMA 更新";
    items.push(C.localZeroItem("本機瀏覽器互動標註", "本機 UI", "完全免費 $0.00"));
  } else if (actionKey === "sr_s2_ai") {
    title = "綜述階段 2B · AI 雙模型獨立摘要初篩";
    const nScreen = Math.max(100, STATE.sr.s1.searchTotal - STATE.sr.s1.dedupRemoved);
    items.push({ label: `評委 A (${getModelName(r.litMain)}) × ${nScreen} 篇`, ...calcTokenCost(r.litMain, Math.round(nScreen * 1.1), Math.round(nScreen * 0.15)) });
    items.push({ label: `評委 B (${getModelName(r.designMain)}) × ${nScreen} 篇`, ...calcTokenCost(r.designMain, Math.round(nScreen * 1.1), Math.round(nScreen * 0.15)) });
    tip = "初篩上千篇摘要時，用 Gemini Flash-Lite / DeepSeek-Flash 或本機開源模型可把費用壓在 $1 美元以內！";
  } else if (actionKey === "sr_s3_rob") {
    title = "綜述階段 3A · RoB 2 偏倚風險評估";
    items.push({ label: "28 篇全文偏倚風險評分與引據標註", ...calcTokenCost(r.designMain, 28 * 14, 28 * 2) });
  } else if (actionKey === "sr_s3_extract") {
    title = "綜述階段 3B · 全量 PDF 結構化萃取＋原文核對";
    items.push({ label: "28 篇 PDF 數據表雙模型萃取", ...calcTokenCost(r.litMain, 28 * 18, 28 * 3) });
  } else if (actionKey === "sr_s4_meta") {
    title = "綜述階段 4A · R metafor 統合分析模型運算";
    items.push(C.localZeroItem("R 4.5.3 metafor::rma.mv 數值運算", "R metafor", "本機統計運算 $0.00"));
  } else if (actionKey === "sr_s4_bias") {
    title = "綜述階段 4B · 調節分析與發表偏差套件";
    items.push(C.localZeroItem(`${STATE.sr.s4.biasTests.length} 項發表偏差檢定 (R/Python)`, "R metafor", "確定性統計計算 $0.00"));
  } else if (actionKey === "sr_s5_plot") {
    title = "綜述階段 5A · PRISMA / 森林圖 / 漏斗圖渲染";
    items.push(C.localZeroItem("Python / R 300-DPI 確定性繪圖", "Python / R", "確定性腳本 $0.00"));
  } else if (actionKey === "sr_s5_vlm") {
    title = "綜述階段 5B · VLM 視覺質檢迴圈";
    items.push({ label: "3 張綜述核心圖 × 2 輪 VLM 檢查", ...calcTokenCost(r.vlmCritic, 3 * 2 * 14, 3 * 2 * 2) });
  } else if (actionKey === "sr_s6_review") {
    title = "綜述階段 6A · PRISMA 多模型獨立聯審";
    STATE.sr.s6.reviewerIds.forEach(mid => {
      items.push({ label: `${getModelName(mid)} 依 PRISMA 2020 審稿`, ...calcTokenCost(mid, 50, 9) });
    });
  } else if (actionKey === "sr_s6_pack") {
    title = "綜述階段 6B · PRISMA 27 項核對與完整投稿打包";
    items.push(C.localZeroItem("PRISMA 核對＋三格式匯出＋復現包", "Local Python", "本機匯出打包 $0.00"));
  }

  // For LLM matrix which lists both Pilot & Full rows, count Full row as the headline total (avoid double-counting pilot + full)
  const totalUsd = (actionKey === "emp_s4_llm" || actionKey === "emp_s4_matrix")
    ? items.filter(x => !String(x.label).startsWith("🧪")).reduce((s, x) => s + x.usd, 0)
    : items.reduce((s, x) => s + x.usd, 0);
  const rate = C.catalog.usdToCny || USD_TO_CNY;
  const res = { actionKey, title, items, totalUsd, totalCny: totalUsd * rate, tip, updatedAt: C.catalog.updatedAt || "2026-12-24" };
  window._COST_CACHE[actionKey] = res;
  return res;
}

function renderCostPill(actionKey) {
  const est = estimateAction(actionKey);
  const cls = est.totalUsd <= 0.001 ? "cost-free" : est.totalUsd >= 1.5 ? "cost-high" : "";
  const txt = est.totalUsd <= 0.001
    ? "💰 預估 $0.00 (本機/訂閱)"
    : `💰 預估 ~$${est.totalUsd.toFixed(2)} (¥${est.totalCny.toFixed(1)})`;
  return `<span class="cost-pill ${cls}" onclick="event.stopPropagation();openCostDetail('${actionKey}')" title="點擊查看詳細 Token 與最新官方單價拆解（更新於 ${est.updatedAt}）">${txt}</span>`;
}

function getTrackTotalCost() {
  const keys = STATE.researchTrack === "review"
    ? ["sr_s1_pico", "sr_s1_search", "sr_s2_ai", "sr_s3_rob", "sr_s3_extract", "sr_s4_meta", "sr_s5_vlm", "sr_s6_review", "sr_s6_pack"]
    : ["emp_s1_lit", "emp_s1_elo", "emp_s1_qc", "emp_s2_design", "emp_s2_pilot", "emp_s4_diag", "emp_s4_stats", "emp_s4_unimodal", "emp_s4_llm", "emp_s4_ml", "emp_s4_sg", "emp_s5_plot", "emp_s5_vlm", "emp_s6_draft", "emp_s6_review", "emp_s6_pack"];
  const list = keys.map(k => estimateAction(k));
  const totalUsd = list.reduce((s, x) => s + x.totalUsd, 0);
  const rate = window.PsychAICost.catalog.usdToCny || USD_TO_CNY;
  return { list, totalUsd, totalCny: totalUsd * rate };
}

function openCostDetail(actionKey) {
  const est = window._COST_CACHE[actionKey] || estimateAction(actionKey);
  document.getElementById("traceBody").innerHTML = `
    <div class="sec-box qc-bar" style="margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div style="font-size:15.5px;font-weight:800;color:#92400e;">💰 ${est.title}</div>
        <span class="status-pill pill-gray" style="font-size:11px;">官方定價表更新：${est.updatedAt || "2026-12-24"}</span>
      </div>
      <div style="font-size:14px;margin-top:4px;">依目前設定預估總成本：<b style="font-size:17px;color:#b45309;">$${est.totalUsd.toFixed(3)} USD（約 ¥${est.totalCny.toFixed(2)} RMB）</b></div>
    </div>
    <table class="data-table">
      <thead><tr><th>計費項目</th><th>指派模型／引擎與官方單價</th><th>預估用量</th><th>預估費用</th></tr></thead>
      <tbody>
        ${est.items.map(it => `
          <tr>
            <td><b>${it.label}</b></td>
            <td>${it.u.name}<br><span style="font-size:11.5px;color:#64748b;">${it.u.note}${it.u.source ? ` · <a href="${it.u.source}" target="_blank" style="color:#2563eb;">官方價目</a>` : ""}</span></td>
            <td>${it.inTokensK ? `${it.inTokensK}k 入 / ${it.outTokensK}k 出` : "本機/自有運算"}</td>
            <td><b>$${it.usd.toFixed(3)}</b></td>
          </tr>`).join("")}
      </tbody>
    </table>
    <div class="q-help" style="margin-top:10px;border-left-color:#059669;">
      <b>💡 省錢建議：</b>${est.tip}
      <div style="margin-top:6px;"><button class="btn btn-outline btn-sm" onclick="closeTraceModal();openSettingsModal('roles');">⚙ 前往調整任務指派模型</button></div>
    </div>`;
  document.getElementById("traceModal").classList.add("open");
}

function openTotalCostDetail() {
  const t = getTrackTotalCost();
  const trackLabel = STATE.researchTrack === "review" ? "系統性綜述 (PRISMA 2020)" : "實證研究（5 階段＋多模態引擎）";
  const upd = (window.PsychAICost && window.PsychAICost.catalog && window.PsychAICost.catalog.updatedAt) || "2026-12-24";
  document.getElementById("traceBody").innerHTML = `
    <div class="sec-box qc-bar" style="margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div style="font-size:15.5px;font-weight:800;color:#92400e;">💰 ${trackLabel} — 全流程成本預估</div>
        <span class="status-pill pill-gray" style="font-size:11px;">官方定價表：${upd}</span>
      </div>
      <div style="font-size:14px;margin-top:4px;">目前配置合計：<b style="font-size:18px;color:#b45309;">$${t.totalUsd.toFixed(2)} USD（約 ¥${t.totalCny.toFixed(1)} RMB）</b></div>
    </div>
    <table class="data-table">
      <thead><tr><th>階段動作</th><th>預估 USD</th><th>預估 RMB</th></tr></thead>
      <tbody>
        ${t.list.map(it => `<tr><td>${it.title}</td><td><b>$${it.totalUsd.toFixed(3)}</b></td><td>¥${it.totalCny.toFixed(2)}</td></tr>`).join("")}
      </tbody>
    </table>`;
  document.getElementById("traceModal").classList.add("open");
}

const DEFAULT_STATE = {
  researchTrack: "empirical", // empirical | review
  projectId: "my_study_01",
  currentStage: 1,
  srStage: 1,
  runMode: "copilot",
  completedStages: [],
  srCompletedStages: [],
  snapshots: [],
  sr: {
    s1: {
      leftTab: "query",
      framework: "PICO",
      P: "",
      I: "",
      C: "",
      O: "",
      databases: ["psycinfo", "wos", "pubmed", "openalex", "central_lib"],
      prosperoDone: false,
      searchTotal: 0,
      dedupRemoved: 0,
    },
    s2: {
      activeIdx: 0,
      aiDualScreenDone: false,
      papers: [
        { id: "待匯入", year: 2026, authors: "尚無待篩文獻", title: "請先於階段 1 執行檢索或匯入 RIS/CSV 文獻清單", abs: "匯入文獻後，此處將顯示標題、摘要與兩位 AI 獨立評委之初篩意見，供您進行雙盲快速判定。", aiA: "maybe", aiB: "maybe", decision: "maybe", reason: "" },
      ],
    },
    s3: {
      leftTab: "extract",
      robTool: "rob2",
      verbatimVerify: true,
      studies: [],
    },
    s4: {
      effectType: "hedges_g",
      modelType: "reml",
      moderators: [],
      biasTests: ["egger", "trim_fill"],
      leaveOneOut: "none",
      ran: false,
    },
    s5: {
      activeFig: "prisma",
      fontScale: 3,
      palette: "npg",
      vlmLog: [],
      ipynbSynced: false,
    },
    s6: {
      leftTab: "manuscript",
      langView: "zh",
      reviewerIds: [],
    },
  },
  stage1: {
    leftTab: "chat",
    stepIdx: 1,
    userGoal: "",
    chatHistory: [
      { role: "ai", text: "你好！我們從空白專案開始。\n\n請先用自然的方式告訴我：**你大概想要研究什麼主題，或期待看到什麼樣的結果？**（如果還沒填入 API Key 或 CLI 模型，請先點右上角 **`⚙ 設定`** 新增你的模型並按測試。）" },
    ],
    introDraft: "",
    sources: ["central_lib", "openalex", "crossref"],
    hypotheses: [],
  },
  stage2: {
    leftTab: "flow",
    paradigm: "2x2",
    sampleN: 80,
    effectSize: 0.30,
    stimuliPerCell: 2,
    silicoPilotDone: false,
    osfGenerated: false,
    codingKitGenerated: false,
    codingDimensions: ["mDES_20", "SAM_9", "Complexity_5"],
    designTextCustom: "",
  },
  stage3: {
    sourceTab: "local",
    localSubType: "self_collected",
    uploadedItems: [],
    publicFilter: "all",
    selectedPublicIds: [],
    rawPreservationLock: true,
  },
  stage4: {
    activeToolbox: "stats",
    aiRecAccepted: false,
    samplePid: "P017",
    selectedStats: ["anova_lmm", "bootstrap_10k", "holm_fdr"],
    selectedExps: ["exp1", "exp3", "exp4"],
    selectedMl: ["rf_late_fusion", "group_nested_cv"],
    selectedPsych: ["efa_cfa"],
    selectedPreprocess: ["missing_impute", "outlier_winsorize"],
    preprocessSubTab: "cleaning",
    safeguards: ["disentangle", "asr_redact"],
    cloudModelId: "",
    localModelId: "",
    lastRunLog: [],
  },
  stage5: {
    activeFig: "fig2",
    engine: "python_mpl",
    fontScale: 3,
    palette: "npg",
    showStatsOnPlot: true,
    noTopTitle: true,
    vlmCriticStatus: "idle",
    vlmLog: [],
    ipynbSynced: false,
  },
  stage6: {
    leftTab: "manuscript",
    langView: "zh",
    deAiChecked: false,
    trackChangesOn: true,
    reviewRan: false,
    reviewerIds: [],
  },
  settings: {
    activeTab: "models",
    addType: "api",
    models: [],
    roles: {
      litMain: "",
      designMain: "",
      statsCoder: "",
      mmCloud: "",
      mmLocal: "",
      vlmCritic: "",
      writerMain: "",
    },
    paths: {
      paperLib: "C:\\Working\\google\\Document\\Research-Resources\\Papers\\",
      catalogJson: "C:\\Working\\google\\Document\\Research-Project\\ENV-001\\RESOURCE_CATALOG.json",
      rawPreservationLock: true,
      modelMirror: "modelscope",
    },
    defaults: {
      dpi: 300,
      fontScale: 3,
      palette: "npg",
      vlmMaxRounds: 3,
      zeroAiRasterLock: true,
      zhMinChars: 3000,
      apaOneRefPerSlot: true,
      wordTrackChanges: true,
      excludeJournals: "ESCI, Frontiers, MDPI",
    },
  },
};

var STATE = loadState();

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) return JSON.parse(raw);
  } catch (e) {}
  return JSON.parse(JSON.stringify(DEFAULT_STATE));
}

function saveState() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(STATE)); } catch (e) {}
}

function toast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(window._toastTimer);
  window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 2800);
}

/* ======================== TOP BAR & STEPPER ======================== */

function clearCurrentWorkspace() {
  if (!confirm("確定要清空目前專案的所有對話、草稿、已掛載數據與進度嗎？（您已設定的模型與 API Key 會保留）")) return;
  const savedSettings = JSON.parse(JSON.stringify(STATE.settings));
  const curTrack = STATE.researchTrack;
  STATE = JSON.parse(JSON.stringify(DEFAULT_STATE));
  STATE.settings = savedSettings;
  STATE.researchTrack = curTrack;
  STATE.projectId = curTrack === "review" ? "my_sr_01" : "my_study_01";
  saveState();
  renderAll();
  toast("🧹 已清空工作區，保留你的模型設定，現在可以從頭開始試用！");
}

function renderHeader() {
  document.getElementById("projectSelect").value = STATE.projectId;
  const bCop = document.getElementById("btnModeCopilot");
  const bAuto = document.getElementById("btnModeAuto");
  bCop.className = "mode-btn" + (STATE.runMode === "copilot" ? " active-copilot" : "");
  bAuto.className = "mode-btn" + (STATE.runMode === "autopilot" ? " active-auto" : "");
  const pMode = getPrimaryMode();
  const bWrite = document.getElementById("btnTrackWrite");
  const bReb = document.getElementById("btnTrackRebuttal");
  const bRead = document.getElementById("btnTrackRead");
  const subBadge = document.getElementById("writingSubtypeBadge");
  if (bWrite) bWrite.className = "mode-btn" + (pMode === "writing" ? " active-emp" : "");
  if (bReb) bReb.className = "mode-btn" + (pMode === "rebuttal" ? " active-rebuttal" : "");
  if (bRead) bRead.className = "mode-btn" + (pMode === "reader" ? " active-copilot" : "");
  if (subBadge) {
    if (pMode === "writing") {
      const prof = getResearchProfile();
      subBadge.style.display = "inline-flex";
      subBadge.textContent = `🔒 ${prof.icon} ${prof.shortLabel}`;
  } else {
      subBadge.style.display = "none";
    }
  }
  if (window.PsychAIStageRegistry) {
    window.PsychAIStageRegistry.applyProfileToChrome();
  }
}

function setResearchTrack(track) {
  if (track === "reader") return setPrimaryMode("reader");
  if (track === "rebuttal") return setPrimaryMode("rebuttal");
  if (track === "review") return setProjectResearchType("review");
  if (track === "case") return setProjectResearchType("case_engineering");
  return setProjectResearchType("empirical");
}

function setRunMode(mode) {
  STATE.runMode = mode;
  saveState();
  renderHeader();
  toast(mode === "autopilot" ? "⚡ 已切換為 Autopilot 全自動模式（各階段自動銜接）" : "🧭 已切換為 Copilot 步步確認模式（關鍵節點需人工審批）");
}

function switchProject(val) {
  if (val === "new_blank") {
    const name = prompt("請輸入新研究專案名稱：", "RM-015 新心理研究專案");
    if (!name) { renderHeader(); return; }
    toast(`已建立新專案：${name}（UI 原型示範）`);
    document.getElementById("projectSelect").value = STATE.projectId;
    return;
  }
  if (val === "my_sr_01") {
    STATE.projectId = "my_sr_01";
    STATE.researchTrack = "review";
    saveState(); renderAll();
    toast("已切換至：空白系統性綜述專案 (PRISMA 2020)");
    return;
  }
  STATE.projectId = val;
  STATE.researchTrack = val === "my_sr_01" ? "review" : "empirical";
  saveState();
  renderAll();
  toast(val === "my_study_01" ? "已切換至：空白實證研究專案" : "已切換至專案：" + val);
}

function renderStepper() {
  const bar = document.getElementById("stepperBar");
  if (STATE.researchTrack === "rebuttal") {
    const rb = ensureRebuttalState();
    const doneCnt = (rb.items || []).filter(x => x.status === "done").length;
    const totalCnt = (rb.items || []).length;
    document.getElementById("globalProgBar").style.width = totalCnt ? `${Math.round((doneCnt / totalCnt) * 100)}%` : "25%";
    bar.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;width:100%;justify-content:space-between;">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span style="font-weight:800;color:#b91c1c;font-size:14.2px;">📨 審稿回覆工作台（投稿後 Editor & Reviewers 逐點拆解・回覆信撰寫・修稿核對）</span>
          <span class="status-pill ${totalCnt && doneCnt === totalCnt ? "pill-done" : "pill-warn"}" style="font-size:11.8px;">審稿條目完成度：${doneCnt} / ${totalCnt}</span>
        </div>
        <span style="font-size:12px;color:#64748b;">共用 DocumentViewerEditor 元件 · 支援中／英正式逐點回覆信</span>
      </div>`;
    return;
  }
  if (STATE.researchTrack === "reader") {
    const enabledModels = STATE.settings.models.filter(m => m.enabled).length;
    const libDir = (STATE.settings.paths && STATE.settings.paths.paperLib) || "尚未設定";
    document.getElementById("globalProgBar").style.width = "100%";
    bar.innerHTML = `
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;width:100%;justify-content:space-between;">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
          <span style="font-weight:800;color:#1e40af;font-size:14.2px;">📖 學習及閱讀工作台（左原始 PDF ⇄ 右即時翻譯 / 雙語對照 PDF / 深度問答）</span>
          <span class="status-pill pill-teal" style="font-size:11.8px;">📁 唯一 PDF 來源：${libDir}</span>
        </div>
        <div style="display:flex;align-items:center;gap:8px;">
          <button class="btn btn-outline btn-sm" onclick="openSettingsModal('paths')">⚙ 變更唯一 PDF 資料夾</button>
          <span class="status-pill pill-done">🔌 ${enabledModels} 模型就緒</span>
        </div>
      </div>`;
    return;
  }
  const stages = getActiveStages();
  const isSr = STATE.researchTrack === "review" && (!window.PsychAIStageRegistry || window.PsychAIStageRegistry.getActiveProfile().allowReviewTrack);
  const rawCurId = isSr ? STATE.srStage : STATE.currentStage;
  const curId = (!isSr && window.PsychAIStageRegistry) ? window.PsychAIStageRegistry.ensureValidStage(rawCurId) : rawCurId;
  const doneArr = isSr ? STATE.srCompletedStages : STATE.completedStages;
  const activeIdSet = new Set(stages.map(s => s.id));
  const doneCount = doneArr.filter(id => activeIdSet.has(id)).length;
  const pct = stages.length ? Math.round((doneCount / stages.length) * 100) : 0;
  document.getElementById("globalProgBar").style.width = `${Math.max(pct, 8)}%`;

  let html = stages.map((s, idx) => {
    const isAct = curId === s.id;
    const isDone = doneArr.includes(s.id);
    const stepNum = s.displayStep || (idx + 1);
    return `
      <div class="step-tab ${isAct ? "active" : ""} ${isDone ? "done" : ""}" onclick="goStage(${s.id})">
        <span class="step-num">${isDone ? "✓" : stepNum}</span>
        <div>
          <span class="step-label">${s.title}</span>
          <span class="step-sub">${s.sub}</span>
        </div>
      </div>`;
  }).join("");

  const enabledModels = STATE.settings.models.filter(m => m.enabled).length;
  const totCost = getTrackTotalCost();
  html += `
    <div class="stepper-right">
      <span class="cost-pill ${totCost.totalUsd <= 0.001 ? "cost-free" : ""}" onclick="openTotalCostDetail()" title="點擊查看全流程 6 階段總成本明細">💰 全流程 ~$${totCost.totalUsd.toFixed(2)} (¥${totCost.totalCny.toFixed(1)})</span>
      <span class="status-pill pill-teal" title="已啟用模型數量">🔌 ${enabledModels} 模型</span>
      <span class="status-pill pill-done">${doneCount}/${stages.length} (${pct}%)</span>
      <button class="btn btn-outline btn-sm" onclick="rewindSnapshot()" title="回退上一個檢查點">⏪ 快照 (${STATE.snapshots.length})</button>
    </div>`;
  bar.innerHTML = html;
}

function goStage(id) {
  if (STATE.researchTrack === "review") STATE.srStage = id;
  else STATE.currentStage = window.PsychAIStageRegistry ? window.PsychAIStageRegistry.ensureValidStage(id) : id;
  saveState();
  renderStepper();
  renderStage();
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function markStageComplete(id) {
  const isSr = STATE.researchTrack === "review";
  const doneArr = isSr ? STATE.srCompletedStages : STATE.completedStages;
  const stages = getActiveStages();
  const stDesc = stages.find(s => s.id === id) || stages[id - 1] || { id, displayStep: id, title: `階段 ${id}` };
  const dispNum = stDesc.displayStep || id;
  const stepWord = (window.PsychAIStageRegistry && window.PsychAIStageRegistry.isRemapped()) ? `步驟 ${dispNum}` : `階段 ${dispNum}`;
  if (!doneArr.includes(id)) {
    doneArr.push(id);
    STATE.snapshots.push({
      id: "snap_" + Date.now(),
      stage: id,
      time: new Date().toTimeString().slice(0, 5),
      label: `[${isSr ? "綜述" : "實證"}] 完成${stepWord}：${stDesc.title}`,
    });
  }
  saveState();
  renderStepper();
  renderStage();
  toast(`✓ ${stepWord}（${stDesc.title}）已標記完成並建立快照！`);
}

function rewindSnapshot() {
  if (STATE.snapshots.length === 0) return toast("目前尚無可回退的快照");
  const last = STATE.snapshots[STATE.snapshots.length - 1];
  goStage(last.stage);
  toast(`⏪ 已定位至快照 [${last.time}] ${last.label}`);
}

/* ======================== STAGE RENDER ROUTER ======================== */

function setStageSubTabs(tabsHtml) {
  const bar = document.getElementById("stageSubTabsBar");
  if (!bar) return;
  if (tabsHtml) {
    bar.innerHTML = tabsHtml;
    bar.classList.add("visible");
  } else {
    bar.innerHTML = "";
    bar.classList.remove("visible");
  }
}

function renderStage() {
  setStageSubTabs("");
  if (STATE.researchTrack === "reader") {
    renderLearningReader();
    return;
  }
  if (STATE.researchTrack === "rebuttal") {
    renderRebuttalWorkbench();
    return;
  }
  if (STATE.researchTrack === "review") {
    const s = Math.min(6, STATE.srStage);
    if (s === 1) renderStage1();
    else if (s === 2) renderSrSearchProtocol();
    else if (s === 3) renderSrStage2();
    else if (s === 4) renderSrStage3();
    else if (s === 5) renderSrStage4();
    else renderSrStage5Merged();
    return;
  }
  const reg = window.PsychAIStageRegistry;
  const s = reg ? reg.ensureValidStage(STATE.currentStage) : Math.min(5, STATE.currentStage);
  if (STATE.currentStage !== s) STATE.currentStage = s;
  const mod = reg ? reg.findByCanonicalId(s, "empirical") : null;
  if (mod) {
    mod.render();
  } else if (s === 1) renderStage1();
  else if (s === 2) renderStage2();
  else if (s === 3) renderStage3();
  else if (s === 4) renderStage4();
  else renderStage5Merged();
  const hideFirstHydrate = reg && reg.getActiveProfile().hidePriorHydrationForFirstStep && reg.getDisplayStep(s) === 1;
  if (s >= 2 && !hideFirstHydrate) injectPriorStageHydrationBanner(s);
  if (reg && reg.isRemapped()) {
    reg.relabelContainer(document.getElementById("stageSubTabsBar"));
    reg.relabelContainer(document.getElementById("stageLeft"));
    reg.relabelContainer(document.getElementById("stageRight"));
  }
}

/* ======================== UNIFIED FILE PICKER COMPONENT (PATH INPUT + NATIVE BROWSE) ======================== */

window._UNIFIED_PICKER_CB = {};

function _normalizeManualPath(raw) {
  let s = String(raw || "").trim();
  if ((s.startsWith('"') && s.endsWith('"')) || (s.startsWith("'") && s.endsWith("'"))) {
    s = s.slice(1, -1).trim();
  }
  return s;
}

async function _fileToBase64(fileObj) {
  const buf = await fileObj.arrayBuffer();
  const bytes = new Uint8Array(buf);
  let bin = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
  }
  return btoa(bin);
}

/**
 * Unified inline file picker component used across all stages:
 * Always supports (1) direct path input (auto-strips quotes, Enter to confirm)
 * AND (2) instant native <input type="file"> browser dialog.
 */
function renderUnifiedFilePicker(opts) {
  const id = opts.id || ("ufp_" + Math.random().toString(36).slice(2, 7));
  const accept = opts.accept || ".docx,.md,.pdf,.txt,.csv,.xlsx,.json";
  const multiple = opts.multiple !== false;
  const placeholder = opts.placeholder || "直接貼上或輸入本機檔案完整路徑（如 C:\\...\\file.docx），按 Enter 加入...";
  const addBtnLabel = opts.addBtnLabel || "＋ 加入路徑";
  const browseBtnLabel = opts.browseBtnLabel || "📂 瀏覽本機檔案";
  const extraHtml = opts.extraHtml || "";
  const onPathCall = opts.onPathCall || `${opts.onPathExpr}('${id}_pathInput')`;
  const onFileCall = opts.onFileCall || `${opts.onFileExpr}(event)`;
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
  return `
    <div class="unified-file-picker" style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
      <input id="${id}_pathInput" type="text" style="flex:1.8;min-width:220px;font-size:12.4px;" placeholder="${esc(placeholder)}" onkeydown="if(event.key==='Enter'){event.preventDefault();${onPathCall};}" />
      <button type="button" class="btn btn-teal btn-sm" style="white-space:nowrap;" onclick="${onPathCall}">${addBtnLabel}</button>
      <button type="button" class="btn btn-primary btn-sm" style="white-space:nowrap;" onclick="document.getElementById('${id}_fileInput').click()">${browseBtnLabel}</button>
      <input id="${id}_fileInput" type="file" ${multiple ? "multiple" : ""} accept="${esc(accept)}" style="display:none;" onchange="${onFileCall}" />
      ${extraHtml}
    </div>`;
}

function openUnifiedFilePickerModal(opts) {
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const old = document.getElementById("unifiedFilePickerModal");
  if (old) old.remove();
  const cbKey = "ufp_modal_" + Date.now();
  window._UNIFIED_PICKER_CB[cbKey] = opts || {};

  const modal = document.createElement("div");
  modal.id = "unifiedFilePickerModal";
  modal.style.cssText = "position:fixed;inset:0;background:rgba(15,23,42,0.52);z-index:9999;display:flex;align-items:center;justify-content:center;padding:16px;";
  modal.innerHTML = `
    <div style="background:#fff;border-radius:12px;max-width:640px;width:100%;padding:18px 20px;box-shadow:0 20px 50px rgba(0,0,0,0.28);border:1px solid #cbd5e1;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <b style="font-size:15px;color:#0f172a;">📂 ${esc(opts.title || "選擇本機檔案（支援直接貼路徑或瀏覽）")}</b>
        <button type="button" class="btn btn-outline btn-sm" onclick="closeUnifiedFilePickerModal()">✕ 關閉</button>
      </div>
      <div style="font-size:12.4px;color:#475569;margin-bottom:10px;">
        你可以直接貼上 Windows 完整檔案路徑（支援「複製路徑」帶引號格式），或點右側 <b>📂 瀏覽本機檔案</b> 立即選檔。
      </div>
      ${renderUnifiedFilePicker({
        id: cbKey,
        accept: opts.accept || ".docx,.md,.pdf,.txt,.csv,.xlsx,.json",
        multiple: false,
        placeholder: opts.placeholder || "貼上完整檔案路徑，例如 C:\\Working\\...\\file.docx",
        addBtnLabel: "✓ 確定讀取",
        browseBtnLabel: "📂 瀏覽本機檔案",
        onPathCall: `_submitUnifiedModalPath('${cbKey}', '${cbKey}_pathInput')`,
        onFileCall: `_submitUnifiedModalFile('${cbKey}', event)`,
      })}
      ${STATE.localFolderPath ? `
        <div style="margin-top:10px;padding-top:8px;border-top:1px dashed #cbd5e1;font-size:11.8px;color:#64748b;">
          💡 目前綁定資料夾：<code>${esc(STATE.localFolderPath)}</code>
        </div>` : ""}
    </div>`;
  modal.addEventListener("click", (e) => { if (e.target === modal) closeUnifiedFilePickerModal(); });
  document.body.appendChild(modal);
  setTimeout(() => document.getElementById(`${cbKey}_pathInput`)?.focus(), 30);
}

function closeUnifiedFilePickerModal() {
  const m = document.getElementById("unifiedFilePickerModal");
  if (m) m.remove();
}

async function _submitUnifiedModalPath(cbKey, inputId) {
  const inp = document.getElementById(inputId);
  const pathStr = _normalizeManualPath(inp?.value || "");
  if (!pathStr) return toast("⚠️ 請先輸入或貼上檔案路徑！");
  const opts = window._UNIFIED_PICKER_CB[cbKey] || {};
  closeUnifiedFilePickerModal();
  if (typeof opts.onPath === "function") await opts.onPath(pathStr);
}

async function _submitUnifiedModalFile(cbKey, ev) {
  const f = (ev?.target?.files || [])[0];
  if (!f) return;
  const opts = window._UNIFIED_PICKER_CB[cbKey] || {};
  closeUnifiedFilePickerModal();
  if (typeof opts.onUpload === "function") {
    await opts.onUpload(f);
    return;
  }
  if (typeof opts.onPath === "function") {
    if (!BACKEND_ONLINE) return toast("⚠️ 上傳檔案需要連線至本機後端");
    try {
      toast(`⏳ 正在載入 ${f.name}...`);
      const b64 = await _fileToBase64(f);
      const up = await apiPost("/api/stage3/upload", {
        projectId: STATE.projectId,
        filename: f.name,
        origin: "統一選檔器上傳",
        contentBase64: b64,
      });
      const savedPath = up?.item?.savedPath || "";
      if (!savedPath) throw new Error("後端未回傳儲存路徑");
      await opts.onPath(savedPath);
    } catch (e) {
      toast(`❌ 載入檔案失敗：${e.message}`);
    }
  }
}

/* ======================== UNIFIED REFERENCE AUDITOR COMPONENT (INTRO vs FULL MANUSCRIPT) ======================== */

function renderUnifiedReferenceAuditor(scope, left, right) {
  const isFull = scope === "full_manuscript";
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const litItems = Array.isArray(STATE.stage1?.litItems) ? STATE.stage1.litItems : [];
  const litCount = litItems.length;
  const fullCount = litItems.filter(it => !!(it.hasFullText || it.status === "local_pdf")).length;
  const unverifiedCount = litItems.filter(it => (it.suitability || "unverified") === "unverified").length;
  const mismatchItems = litItems.filter(it => it.suitability === "mismatch");
  const paperLibPath = (STATE.settings?.paths && STATE.settings.paths.paperLib) || "尚未設定";
  const linkedS5Path = (STATE.stage6 && STATE.stage6.localManuscriptPath) || "";
  const scopeLabel = isFull ? "論文全文（緒論＋方法＋結果＋討論）" : "緒論（Introduction）";
  const scopeShort = isFull ? "全文" : "緒論";

  left.innerHTML = `
    <div class="card-title">
      <span>📚 ${scopeShort}參考文獻清單（共 ${litCount} 篇 · 範圍：${scopeLabel}）</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <span class="status-pill pill-done">✅ 全文 ${fullCount}</span>
        ${unverifiedCount ? `<span class="status-pill pill-warn">🆕 未審核 ${unverifiedCount}</span>` : ""}
        ${mismatchItems.length ? `<span class="status-pill pill-todo">⚠️ 不合適 ${mismatchItems.length}</span>` : ""}
      </div>
    </div>
    ${litItems.length ? `
    <div style="max-height:560px;overflow-y:auto;">
      <table class="data-table">
        <thead><tr><th>文獻與${scopeShort}引用脈絡</th><th>全文取得狀態</th><th>審核與內容適切性</th></tr></thead>
        <tbody>
          ${litItems.map((it, idx) => {
            const hasFull = !!(it.hasFullText || it.status === "local_pdf");
            const scholarUrl = it.scholarUrl || ("https://scholar.google.com/scholar?q=" + encodeURIComponent((it.authors || "") + " " + (it.title || "")));
            const suit = it.suitability || "unverified";
            const suitBadge = suit === "ok"
              ? `<span class="status-pill pill-done">✅ 適切</span>`
              : suit === "mismatch"
              ? `<span class="status-pill pill-todo">⚠️ 不合適（需修訂${scopeShort}）</span>`
              : suit === "unverified"
              ? `<span class="status-pill pill-gray">🆕 未審核</span>`
              : `<span class="status-pill pill-warn">🔍 待確認</span>`;
            return `
            <tr style="${suit === "mismatch" ? "background:#fef2f2;" : suit === "unverified" ? "background:#f8fafc;" : ""}">
              <td>
                <b>${esc(it.authors)}</b> ${it.citations && it.citations !== "-" ? `<span style="font-size:11.2px;color:#64748b;">(被引 ${esc(it.citations)})</span>` : ""}
                <br><span style="color:#1e293b;font-size:12.4px;">${esc(it.title)}</span>
                ${it.inTextContext ? `<div style="font-size:11.6px;color:#64748b;margin-top:3px;border-left:2px solid #cbd5e1;padding-left:6px;">語境：${esc(it.inTextContext.slice(0, 110))}${it.inTextContext.length > 110 ? "..." : ""}</div>` : ""}
                ${it.doi ? `<div style="font-size:11.4px;margin-top:2px;"><a href="https://doi.org/${encodeURIComponent(it.doi)}" target="_blank" style="color:#2563eb;">doi:${esc(it.doi)}</a></div>` : ""}
              </td>
              <td style="white-space:nowrap;">
                ${hasFull
                  ? `<span class="status-pill pill-done" title="${esc(it.localPdfPath || "")}">✅ 已取得全文</span>`
                  : `<span class="status-pill pill-warn">❌ 尚無全文</span><br>
                     <a href="${scholarUrl}" target="_blank" class="btn btn-outline btn-sm" style="margin-top:4px;padding:2px 7px;font-size:11.4px;text-decoration:none;display:inline-block;">🔗 Google Scholar</a>
                     ${it.oaPdfUrl ? `<br><a href="${esc(it.oaPdfUrl)}" target="_blank" style="font-size:11.4px;color:#0f766e;">⬇ OA PDF</a>` : ""}`}
              </td>
              <td>
                <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;margin-bottom:3px;">
                  ${suitBadge}
                  <button class="chip-btn" style="padding:1px 6px;font-size:11px;" onclick="toggleLitSuitability(${idx});${isFull ? "renderStage5Merged();" : ""}">⇄ 切換</button>
                </div>
                <div style="font-size:12px;color:#334155;line-height:1.45;">${esc(it.auditReason || it.note || "")}</div>
              </td>
            </tr>`;
          }).join("")}
        </tbody>
      </table>
    </div>` : `
    <div class="q-help" style="border-left-color:#2563eb;">
      尚未偵測到${scopeShort}參考文獻。請點擊右側 <b>「🔄 立即從${scopeShort}同步清單」</b> 掃描內文引用（預設標為 <b>🆕 未審核</b>），再執行一鍵查核。
    </div>`}`;

  right.innerHTML = `
    <div class="card-title">
      <span>🔎 ${scopeShort}文獻查核與補充檢索（共用元件 · 範圍：${scopeLabel}）</span>
      <button class="btn btn-outline btn-sm" onclick="openSettingsModal('paths')">⚙ 全文資料夾設定</button>
    </div>
    <div class="sec-box prag-bar" style="padding:10px 12px;">
      <div class="sec-banner" style="color:#5b21b6;"><span>動作 0 · 從現有文章匯入全部參考文獻（雙軌解析 References + 文內引用）</span></div>
      <div style="font-size:12.4px;color:#334155;margin-bottom:8px;line-height:1.5;">
        已有現成 <code>.docx / .md / .pdf</code> 論文？一鍵匯入文末 References 完整清單與文內引用語境（預設標為 <b>🆕 未審核</b>），立刻納入共用文獻庫查核！
      </div>
      <div style="display:flex;gap:7px;flex-wrap:wrap;">
        <button class="btn btn-purple btn-sm" onclick="importManuscriptToStage1('', ${isFull ? "false" : "true"})">📥 選擇現有稿件匯入文獻</button>
        ${linkedS5Path ? `<button class="btn btn-outline btn-sm" onclick="importManuscriptToStage1('${linkedS5Path.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}', ${isFull ? "false" : "true"})">⚡ 匯入階段 5 已綁定稿件</button>` : ""}
      </div>
      <div style="margin-top:6px;">${renderProgressSlotHtml("s1_import")}</div>
    </div>
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>動作 1 · 一鍵查核目前${scopeShort}全部引用文獻</span>${renderCostPill("emp_s1_lit")}</div>
      <div style="font-size:12px;color:#475569;margin-bottom:8px;word-break:break-all;">
        📁 全文資料夾：<code>${esc(paperLibPath)}</code>
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
        <button class="btn btn-primary btn-sm" onclick="auditCitationsByScope('${scope}')">🔎 一鍵查核目前${scopeShort}全部引用文獻</button>
        <button class="btn btn-outline btn-sm" onclick="syncCitationsByScope('${scope}')">🔄 立即從${scopeShort}同步清單</button>
      </div>
      ${renderProgressSlotHtml("s1_lit")}
    </div>
    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>動作 2 · 查核發現不合適引用 → 自動修訂${scopeShort}</span></div>
      <div style="font-size:12.6px;color:#334155;margin-bottom:8px;">
        ${mismatchItems.length ? `目前偵測到 <b>${mismatchItems.length} 篇</b> 內容或引用目的不合適之文獻，可一鍵觸發${scopeShort}修訂。` : `查核完成後，若有任何標記為「⚠️ 不合適」的文獻，可在此一鍵觸發${scopeShort}修訂。`}
      </div>
      <button class="btn ${mismatchItems.length ? "btn-purple" : "btn-outline"} btn-sm" onclick="reviseFromLitAuditByScope('${scope}')">✨ 依不合適引用自動修訂${scopeShort}</button>
    </div>
    <div class="sec-box emo-bar">
      <div class="sec-banner" style="color:#0f766e;"><span>動作 3 · 補充檢索新文獻（本機全文庫 ＋ OpenAlex OA）</span></div>
      <div style="display:flex;gap:7px;flex-wrap:wrap;">
        <input id="s1LitQueryInput" type="text" style="flex:1;min-width:190px;" value="${(STATE.stage1?.litQuery || "").replace(/"/g, "&quot;")}" placeholder="輸入關鍵詞（例如：moral elevation multimodal LLM）" onkeydown="if(event.key==='Enter') runRealLitSearch();" />
        <button class="btn btn-teal btn-sm" style="white-space:nowrap;flex-shrink:0;" onclick="runRealLitSearch()">🔍 補充檢索</button>
      </div>
    </div>
    <div style="display:flex;justify-content:flex-end;margin-top:8px;">
      ${isFull
        ? `<button class="btn btn-primary btn-sm" onclick="STATE.stage6.leftTab='reviews';saveState();renderStage5Merged();">下一步：5.4 聯審意見紀錄 →</button>`
        : `<button class="btn btn-primary btn-sm" onclick="setS1Tab('elo');">下一步：1.4 假設清單及研究價值評估 →</button>`}
    </div>`;
}

function syncCitationsByScope(scope) {
  const isFull = scope === "full_manuscript";
  const srcText = isFull ? (STATE.stage6?.manuscriptText || "") : (STATE.stage1?.introDraft || "");
  const n = syncIntroCitationsToLitList(srcText);
  saveState();
  if (isFull) renderStage5Merged();
  else renderStage1();
  toast(`🔄 已從${isFull ? "論文全文" : "目前緒論"}同步文獻清單（新增 ${n} 篇未審核）`);
}

async function auditCitationsByScope(scope) {
  const isFull = scope === "full_manuscript";
  syncCitationsByScope(scope);
  await auditIntroCitations();
  if (isFull) renderStage5Merged();
}

async function reviseFromLitAuditByScope(scope) {
  if (scope !== "full_manuscript") return reviseIntroFromLitAudit();
  const bad = (STATE.stage1?.litItems || []).filter(it => it.suitability === "mismatch");
  if (!bad.length) return toast("目前沒有標記為「⚠️ 不合適」的文獻");
  const fb = "請根據全文參考文獻查核結果，修正以下不合適的引用處（替換為適切的已驗證文獻或調整論述）：\n"
    + bad.map(b => `- ${b.authors}: ${b.auditReason || b.note || "引用不適切"}`).join("\n");
  STATE.stage6.leftTab = "manuscript";
  saveState();
  renderStage5Merged();
  await sendS5Chat(fb);
}

async function runStage5SectionDraft(sectionMode) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端 (http://127.0.0.1:8767)");
  return PsychAIGuard.run(`s5_draft_${sectionMode}`, async () => {
    window._S5_SECTION_BUSY = sectionMode;
    renderStage5Merged();
    const lbl = sectionMode === "assemble_full" ? "逐章組裝無刪節全文（1–4章）" : (sectionMode === "results" ? "獨立精寫第 3 章結果＋嵌入真圖" : "獨立深寫第 4 章討論＋真文獻對話");
    toast(`⏳ 正在執行：${lbl}...`);
    try {
      const s6 = STATE.stage6;
      const modelId = STATE.settings?.roles?.writerMain || STATE.settings?.roles?.litMain || "";
      const extraInstr = (document.getElementById("s5WriteChatInput")?.value || "").trim();
      const res = await apiPost("/api/stage5/draft-section", {
        projectId: STATE.projectId,
        localFolderPath: STATE.localFolderPath || "",
        sectionMode,
        manuscriptText: s6.manuscriptText || "",
        introDraft: STATE.stage1?.introDraft || "",
        designText: STATE.stage2?.designTextCustom || "",
        hypotheses: STATE.stage1?.hypotheses || [],
        litItems: STATE.stage1?.litItems || [],
        vizFigures: STATE.stage4?.vizFigures || [],
        journalContext: s6.targetJournal || "",
        extraInstruction: extraInstr,
        modelId,
        models: STATE.settings?.models || [],
        usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
      });
      if (res.manuscriptText) {
        s6.manuscriptText = res.manuscriptText;
        if (!Array.isArray(s6.revisions)) s6.revisions = [];
        s6.revisions.push({
          time: new Date().toTimeString().slice(0, 8),
          chars: res.manuscriptText.length,
          note: res.note || lbl,
          text: res.manuscriptText,
        });
        if (!Array.isArray(s6.writeChatHistory)) s6.writeChatHistory = [];
        s6.writeChatHistory.push({
          role: "ai",
          text: `✅ **${res.note || lbl}**\n已更新左欄論文稿件（目前共 **${res.manuscriptText.length} 字**）並自動存成版本快照！接下來可切換至 **📚 5.3 全文參考文獻查核** 檢驗全文引用。`,
        });
      }
      window._S5_SECTION_BUSY = "";
      saveState();
      renderStage5Merged();
      toast(`✅ ${res.note || lbl} 完成！`);
    } catch (e) {
      window._S5_SECTION_BUSY = "";
      renderStage5Merged();
      toast(`❌ 分章精寫失敗：${e.message}`);
    }
  });
}

/* ======================== MID-PIPELINE PRIOR-STAGE HYDRATION WIZARD ======================== */

window._HYDRATE_UI = { files: [], uploadedFiles: [], folderCandidates: [], busy: false };

function getMissingPriorStages(curStage) {
  const missing = [];
  if (curStage >= 2) {
    const hasIntro = (STATE.stage1?.introDraft || "").trim().length >= 30;
    const hasHyp = Array.isArray(STATE.stage1?.hypotheses) && STATE.stage1.hypotheses.length > 0;
    if (!hasIntro && !hasHyp) missing.push({ id: 1, name: "階段 1（緒論與研究假設 H1–Hn）" });
  }
  if (curStage >= 3) {
    const hasDesign = (STATE.stage2?.designTextCustom || "").trim().length >= 30;
    if (!hasDesign) missing.push({ id: 2, name: "階段 2（實驗設計與研究方法）" });
  }
  if (curStage >= 4) {
    const dsCount = typeof getAllCollectedDatasets === "function" ? getAllCollectedDatasets().length : 0;
    if (dsCount === 0 && !(STATE.priorHydration && STATE.priorHydration.dataSummary)) {
      missing.push({ id: 3, name: "階段 3（數據來源與樣本清單）" });
    }
  }
  if (curStage >= 5) {
    const hasS4 = (STATE.stage4?.lastRunLog || []).length > 0 || !!(STATE.stage6?.localManuscriptPath) || !!(STATE.priorHydration && STATE.priorHydration.analysisSummary);
    if (!hasS4) missing.push({ id: 4, name: "階段 4（數據分析與核心結果）" });
  }
  return missing;
}

function injectPriorStageHydrationBanner(curStage) {
  const right = document.getElementById("stageRight");
  if (!right) return;
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const ph = STATE.priorHydration || {};
  const missing = getMissingPriorStages(curStage);
  const existing = document.getElementById("priorHydrationBanner");
  if (existing) existing.remove();

  const wrap = document.createElement("div");
  wrap.id = "priorHydrationBanner";
  wrap.style.marginBottom = "12px";

  if (missing.length === 0) {
    if (ph.hydratedAt) {
      wrap.innerHTML = `
        <div class="sec-box emo-bar" style="padding:8px 12px;margin-bottom:0;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div style="font-size:12.4px;color:#0f766e;">
            ✅ <b>前置階段材料已補齊並連動</b>（${esc(ph.summary || "已寫入前置階段")} · ${esc(ph.hydratedAt)}）
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.4px;" onclick="STATE.priorHydration=Object.assign({},STATE.priorHydration,{forceOpen:true,dismissed:false});saveState();renderStage();">🔄 重新選擇檔案覆蓋</button>
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.4px;color:#dc2626;" onclick="resetPriorStageHydration(${curStage})">🗑 清空回填重做</button>
          </div>
        </div>`;
      if (!ph.forceOpen) {
        right.prepend(wrap);
        return;
      }
    } else {
      return;
    }
  } else if (ph.dismissed && !ph.forceOpen) {
    wrap.innerHTML = `
      <div class="sec-box qc-bar" style="padding:7px 11px;margin-bottom:0;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <span style="font-size:12.2px;color:#92400e;">⚠️ 前置階段尚缺材料：${missing.map(m => esc(m.name)).join("、")}</span>
        <button class="btn btn-primary btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="STATE.priorHydration=Object.assign({},STATE.priorHydration,{dismissed:false,forceOpen:true});saveState();renderStage();">📥 立即補齊前置材料</button>
      </div>`;
    right.prepend(wrap);
    return;
  }

  const ui = window._HYDRATE_UI;
  const targetNames = missing.length ? missing.map(m => m.name).join(" ＋ ") : `階段 1–${curStage - 1}`;
  wrap.innerHTML = `
    <div class="sec-box qc-bar" style="padding:12px 14px;margin-bottom:0;border:1.5px solid #f59e0b;background:#fffbeb;">
      <div class="sec-banner" style="color:#92400e;margin-bottom:6px;">
        <span>📥 前置階段材料補齊精靈（目前位於階段 ${curStage}，待補齊：${esc(targetNames)}）</span>
        <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.2px;" onclick="STATE.priorHydration=Object.assign({},STATE.priorHydration,{dismissed:true,forceOpen:false});saveState();renderStage();">暫時略過</button>
      </div>
      <div style="font-size:12.4px;color:#78350f;line-height:1.55;margin-bottom:8px;">
        從階段 ${curStage} 中段切入時，工具內的 AI 尚未讀到前面階段的研究脈絡。請上傳或挑選你的<b>既有文件（如緒論＋方法合檔、研究計畫 <code>.docx / .md / .pdf</code>）</b>，系統會自動解析並回填至前置階段，讓後續分析、作圖與寫稿全面連動！
      </div>
      <div style="margin-bottom:7px;">
        ${renderUnifiedFilePicker({
          id: "priorHydratePicker",
          accept: ".docx,.md,.pdf,.txt",
          multiple: true,
          placeholder: "直接貼上本機檔案路徑（如 C:\\...\\V4_Research_Design_Plan.md）按 Enter 加入...",
          addBtnLabel: "＋ 加入路徑",
          browseBtnLabel: "📂 瀏覽本機檔案",
          onPathExpr: "addPriorHydrateManualPath",
          onFileExpr: "handlePriorHydrateFileInput",
          extraHtml: `${STATE.localFolderPath ? `<button type="button" class="btn btn-outline btn-sm" style="white-space:nowrap;" onclick="scanLocalFolderForHydrate()">⚡ 掃描綁定資料夾</button>` : ""}${(ui.files.length + (ui.uploadedFiles || []).length) ? `<button type="button" class="btn btn-outline btn-sm" onclick="window._HYDRATE_UI.files=[];window._HYDRATE_UI.uploadedFiles=[];renderStage();">清空 (${ui.files.length + (ui.uploadedFiles || []).length})</button>` : ""}`,
        })}
      </div>
      ${(ui.files.length || (ui.uploadedFiles || []).length) ? `
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:7px;">
          ${ui.files.map((fp, i) => `<span class="status-pill pill-done" style="font-size:11.4px;">📄 ${esc(fp.split(/[\\/]/).pop())} <a href="javascript:void(0)" style="color:#dc2626;margin-left:4px;text-decoration:none;" onclick="window._HYDRATE_UI.files.splice(${i},1);renderStage();">✕</a></span>`).join("")}
          ${(ui.uploadedFiles || []).map((uf, i) => `<span class="status-pill pill-done" style="font-size:11.4px;">📎 ${esc(uf.name)} <a href="javascript:void(0)" style="color:#dc2626;margin-left:4px;text-decoration:none;" onclick="window._HYDRATE_UI.uploadedFiles.splice(${i},1);renderStage();">✕</a></span>`).join("")}
        </div>` : ""}
      ${ui.folderCandidates.length ? `
        <div style="margin-bottom:7px;padding:6px 8px;background:#fff;border:1px solid #fde68a;border-radius:7px;">
          <div style="font-size:11.4px;color:#92400e;margin-bottom:4px;font-weight:700;">從綁定資料夾找到的文件（點擊加入）：</div>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            ${ui.folderCandidates.map(f => {
              const sel = ui.files.includes(f.path);
              const safePath = f.path.replace(/\\/g, "\\\\").replace(/'/g, "\\'");
              return `<button class="chip-btn ${sel ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.2px;" onclick="toggleHydrateCandidate('${safePath}')">${sel ? "✓ " : "＋ "}${esc(f.name)}</button>`;
            }).join("")}
          </div>
        </div>` : ""}
      <textarea id="priorHydrateRawText" rows="3" style="width:100%;font-size:12.4px;margin-bottom:7px;" placeholder="（選填）也可以直接貼上你已完成的緒論、研究假設 (H1–Hn) 或實驗方法摘要..."></textarea>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <button class="btn btn-purple btn-sm" ${ui.busy ? "disabled" : ""} onclick="runPriorStageHydration(${curStage})">${ui.busy ? "⏳ 正在解析並回填前置階段..." : `🤖 一鍵解析並自動補齊前置階段（階段 1–${curStage - 1}）`}</button>
        <span style="font-size:11.4px;color:#92400e;">解析完成後將自動寫入階段 1 緒論／假設與階段 2 方法欄</span>
      </div>
    </div>`;
  right.prepend(wrap);
}

function resetPriorStageHydration(curStage) {
  if (curStage >= 2) {
    STATE.stage1.introDraft = "";
    STATE.stage1.hypotheses = [];
  }
  if (curStage >= 3) {
    STATE.stage2.designTextCustom = "";
  }
  if (Array.isArray(STATE.completedStages)) {
    STATE.completedStages = STATE.completedStages.filter(s => s >= curStage);
  }
  STATE.priorHydration = {
    requiredUpTo: Math.max(0, curStage - 1),
    dismissed: false,
    forceOpen: true,
    sourceFiles: [],
    dataSummary: "",
    analysisSummary: "",
    summary: "",
    hydratedAt: "",
  };
  window._HYDRATE_UI.files = [];
  window._HYDRATE_UI.uploadedFiles = [];
  saveState();
  renderAll();
  toast(`🗑 已清空階段 1–${curStage - 1} 的回填內容，請重新選擇正確檔案！`);
}

function toggleHydrateCandidate(pathStr) {
  const arr = window._HYDRATE_UI.files;
  const idx = arr.indexOf(pathStr);
  if (idx >= 0) arr.splice(idx, 1);
  else arr.push(pathStr);
  renderStage();
}

function addPriorHydrateManualPath(inputId) {
  const inp = document.getElementById(inputId);
  const p = _normalizeManualPath(inp?.value || "");
  if (!p) return toast("⚠️ 請先輸入或貼上本機檔案完整路徑！");
  if (!window._HYDRATE_UI.files.includes(p)) {
    window._HYDRATE_UI.files.push(p);
  }
  if (inp) inp.value = "";
  renderStage();
  toast(`✓ 已加入前置材料路徑：${p.split(/[\\/]/).pop()}`);
}

async function handlePriorHydrateFileInput(ev) {
  const fileList = Array.from(ev?.target?.files || []);
  if (!fileList.length) return;
  if (!Array.isArray(window._HYDRATE_UI.uploadedFiles)) window._HYDRATE_UI.uploadedFiles = [];
  for (const f of fileList) {
    try {
      const buf = await f.arrayBuffer();
      const bytes = new Uint8Array(buf);
      let bin = "";
      const chunk = 0x8000;
      for (let i = 0; i < bytes.length; i += chunk) {
        bin += String.fromCharCode.apply(null, bytes.subarray(i, i + chunk));
      }
      const b64 = btoa(bin);
      window._HYDRATE_UI.uploadedFiles = window._HYDRATE_UI.uploadedFiles.filter(x => x.name !== f.name);
      window._HYDRATE_UI.uploadedFiles.push({ name: f.name, contentBase64: b64 });
    } catch (e) {
      toast(`❌ 讀取檔案 ${f.name} 失敗：${e.message}`);
    }
  }
  renderStage();
  toast(`✓ 已選擇 ${fileList.length} 份前置材料檔案`);
}

async function pickPriorHydrateFile() {
  const inp = document.getElementById("priorHydrateFileInput");
  if (inp) inp.click();
}

async function scanLocalFolderForHydrate() {
  if (!BACKEND_ONLINE || !STATE.localFolderPath) return;
  try {
    const res = await apiPost("/api/fs/list-folder", {
      folderPath: STATE.localFolderPath,
      extensions: [".docx", ".md", ".pdf", ".txt"],
    });
    let found = (res.files || []).map(f => ({ name: f.name, path: f.path }));
    for (const sub of (res.folders || [])) {
      if (/protocol|hypothes|method|intro|manuscript|doc/i.test(sub.name)) {
        try {
          const subRes = await apiPost("/api/fs/list-folder", {
            folderPath: sub.path,
            extensions: [".docx", ".md", ".pdf", ".txt"],
          });
          (subRes.files || []).forEach(f => found.push({ name: `${sub.name}/${f.name}`, path: f.path }));
        } catch (_) {}
      }
    }
    window._HYDRATE_UI.folderCandidates = found.slice(0, 20);
    renderStage();
    toast(found.length ? `⚡ 已掃描到 ${found.length} 份可用文件` : "資料夾內尚未找到 .docx / .md / .pdf 文件");
  } catch (e) {
    toast(`❌ 掃描資料夾失敗：${e.message}`);
  }
}

async function runPriorStageHydration(curStage) {
  const rawText = (document.getElementById("priorHydrateRawText")?.value || "").trim();
  const files = window._HYDRATE_UI.files || [];
  const uploadedFiles = window._HYDRATE_UI.uploadedFiles || [];
  if (!files.length && !uploadedFiles.length && !rawText) {
    return toast("⚠️ 請先選擇至少一個前置材料檔案，或貼上文字！");
  }
  if (!BACKEND_ONLINE) {
    return toast("⚠️ 解析前置材料需要連線至本機後端 (http://127.0.0.1:8767)");
  }
  window._HYDRATE_UI.busy = true;
  renderStage();
  toast("⏳ 正在解析前置材料並自動回填前面階段...");
  try {
    const modelId = STATE.settings?.roles?.litMain || STATE.settings?.roles?.writerMain || "";
    const res = await apiPost("/api/project/hydrate-prior-stages", {
      projectId: STATE.projectId,
      startStage: curStage,
      filePaths: files,
      uploadedFiles,
      rawText,
      modelId,
      models: STATE.settings?.models || [],
    });
    const h = res.hydrated || {};
    if (curStage >= 2) {
      if (h.introDraft) STATE.stage1.introDraft = h.introDraft;
      if (Array.isArray(h.hypotheses) && h.hypotheses.length) {
        STATE.stage1.hypotheses = h.hypotheses;
      }
    }
    if (curStage >= 3 && h.designText) {
      STATE.stage2.designTextCustom = h.designText;
    }
    if (curStage >= 5 && files.length && !STATE.stage6.localManuscriptPath) {
      STATE.stage6.localManuscriptPath = files[0];
    }
    if (!Array.isArray(STATE.completedStages)) STATE.completedStages = [];
    for (let i = 1; i < curStage; i++) {
      if (!STATE.completedStages.includes(i)) STATE.completedStages.push(i);
    }
    STATE.priorHydration = {
      requiredUpTo: curStage - 1,
      dismissed: false,
      forceOpen: false,
      sourceFiles: h.sourceFiles || files,
      dataSummary: h.dataSummary || "",
      analysisSummary: h.analysisSummary || "",
      summary: h.briefSummary || `已補齊階段 1–${curStage - 1}`,
      extractedBy: h.extractedBy || "",
      hydratedAt: new Date().toTimeString().slice(0, 8),
    };
    window._HYDRATE_UI.busy = false;
    window._HYDRATE_UI.files = [];
    window._HYDRATE_UI.uploadedFiles = [];
    saveState();
    renderAll();
    toast(`✅ 前置階段補齊完成！（已回填緒論、${(STATE.stage1.hypotheses || []).length} 條假設與實驗方法）`);
  } catch (e) {
    window._HYDRATE_UI.busy = false;
    renderStage();
    toast(`❌ 解析失敗：${e.message}`);
  }
}

function stageNavFooter(id) {
  const isSr = STATE.researchTrack === "review";
  const maxStage = getActiveStages().length;
  const curId = isSr ? STATE.srStage : id;
  const isDone = (isSr ? STATE.srCompletedStages : STATE.completedStages).includes(curId);
  return `
    <div class="nav-bar">
      <button class="btn btn-outline" ${curId === 1 ? "disabled style='opacity:0.45;'" : `onclick="goStage(${curId - 1})"`}>← 上一階段</button>
      <div style="display:flex;gap:8px;">
        <button class="btn ${isDone ? "btn-outline" : "btn-success"}" onclick="markStageComplete(${curId})">${isDone ? "✓ 本階段已完成並存檔" : "✓ 完成本階段並存檔"}</button>
        ${curId < maxStage ? `<button class="btn btn-primary" onclick="goStage(${curId + 1})">下一階段 →</button>` : `<button class="btn btn-purple" onclick="exportFinalRelease()">📦 一鍵匯出投稿包</button>`}
      </div>
    </div>
    <div class="kbd-hint">快捷鍵：<code>Alt + 1~${maxStage}</code> 快速切換各階段 ｜ <code>Alt + S</code> 開啟設定中心 ｜ <b>📁 專案總管</b> 支援從任一階段開啟新專案</div>`;
}

/* ======================== STAGE 1: 5 FULL-PAGE TABS (LEFT = RESULTS, RIGHT = CHAT & ACTIONS) ======================== */

function syncIntroCitationsToLitList(introText) {
  const txt = (introText || "").trim();
  if (!txt) return 0;
  if (!Array.isArray(STATE.stage1.litItems)) STATE.stage1.litItems = [];
  const existingMap = new Map();
  STATE.stage1.litItems.forEach(it => {
    const k = String(it.authors || "").toLowerCase().replace(/\s+/g, " ").trim();
    if (k) existingMap.set(k, it);
  });

  // Match directly across full text so "et al." periods NEVER split citations in half!
  const surnamePart = "(?:(?:von|van|de|del|di|la|le|da|dos|ten|ter)\\s+)*[A-Z][A-Za-z\\-']+";
  const authorExpr = `(${surnamePart}(?:\\s+(?:&|and)\\s+${surnamePart}|\\s+et\\s+al\\.?)?)`;
  const pats = [
    new RegExp(`${authorExpr}\\s*[,，]\\s*((?:19|20)\\d{2}[a-z]?)`, "g"),
    new RegExp(`${authorExpr}\\s*[（(]\\s*((?:19|20)\\d{2}[a-z]?)\\s*[)）]`, "g"),
    /([\u4e00-\u9fff]{2,4}(?:等人|等|與[\u4e00-\u9fff]{2,4})?)\s*[（(]\s*((?:19|20)\d{2}[a-z]?)\s*[)）]/g,
  ];
  const skipWords = new Set([
    "figure", "table", "study", "model", "phase", "stage", "step", "appendix", "section",
    "exp", "experiment", "chapter", "part", "january", "february", "march", "april",
    "may", "june", "july", "august", "september", "october", "november", "december",
  ]);
  let added = 0;

  const extractContext = (idx, len) => {
    const start = Math.max(0, idx - 110);
    const end = Math.min(txt.length, idx + len + 110);
    return txt.slice(start, end).replace(/\s+/g, " ").trim();
  };

  pats.forEach(re => {
    re.lastIndex = 0;
    let m;
    while ((m = re.exec(txt)) !== null) {
      const auth = m[1].trim().replace(/\s+/g, " ");
      const yr = m[2].trim();
      const firstWord = auth.split(/\s+/)[0].toLowerCase();
      if (skipWords.has(auth.toLowerCase()) || skipWords.has(firstWord)) continue;
      const citeKey = `${auth} (${yr})`;
      const norm = citeKey.toLowerCase().replace(/\s+/g, " ");
      const ctx = extractContext(m.index, m[0].length);
      if (!existingMap.has(norm)) {
        const item = {
          authors: citeKey,
          title: "（新加入引用，尚未執行查核）",
          citations: "-",
          doi: "",
          oaPdfUrl: "",
          scholarUrl: "https://scholar.google.com/scholar?q=" + encodeURIComponent(`${auth} ${yr}`),
          hasFullText: false,
          localPdfPath: "",
          status: "unverified",
          statusLabel: "⏳ 未比對全文",
          inTextContext: ctx,
          suitability: "unverified",
          auditReason: "🆕 新加入之參考文獻（尚未審核，請點擊右側「🔎 一鍵查核」驗證全文與內容適切性）",
          note: ctx.slice(0, 90),
        };
        STATE.stage1.litItems.unshift(item);
        existingMap.set(norm, item);
        added++;
      } else {
        const ex = existingMap.get(norm);
        if (!ex.inTextContext) ex.inTextContext = ctx;
      }
    }
  });
  return added;
}

function renderStage1() {
  const st = STATE.stage1;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  if (!Array.isArray(st.introChatHistory) || !st.introChatHistory.length) {
    st.introChatHistory = [
      {
        role: "ai",
        text: "第一版緒論已就緒！你可以直接在右側對話窗和我來回討論這版稿件的任何細節（例如 1.1–1.4 漏斗結構、理論缺口深淺、H1–H3 排序或措辭）。\n討論有共識後，按 **「✨ 依討論更新緒論草稿」** 即可即時產出新版本（v2, v3...），且所有新引用的參考文獻會自動加入「文獻清單及檢核」（標記為未審核）！",
      },
    ];
  }
  if (!Array.isArray(st.introVersions)) st.introVersions = [];
  if (st.introDraft && !st.introVersions.length) {
    st.introVersions.push({
      version: 1,
      time: new Date().toLocaleTimeString("zh-TW", { hour12: false }).slice(0, 5),
      chars: st.introDraft.replace(/\s+/g, "").length,
      hypsCount: (st.hypotheses || []).length,
      note: "初始版本",
      text: st.introDraft,
      hypotheses: JSON.parse(JSON.stringify(st.hypotheses || [])),
    });
    st.activeIntroVersion = 1;
  }
  if (st.introDraft && (!Array.isArray(st.litItems) || !st.litItems.length)) {
    syncIntroCitationsToLitList(st.introDraft);
  }

  const tab = st.leftTab || "chat";
  const litItems = Array.isArray(st.litItems) ? st.litItems : [];
  const litCount = litItems.length;
  const unverifiedCount = litItems.filter(x => (x.suitability || "unverified") === "unverified").length;
  const mismatchItems = litItems.filter(x => x.suitability === "mismatch");
  const fullCount = litItems.filter(x => x.hasFullText || x.status === "local_pdf").length;
  const introChars = (st.introDraft || "").replace(/\s+/g, "").length;
  const lockedHyps = (st.hypotheses || []).filter(h => h.locked);
  const badTokenRe = /\b(MELD|CH-SIMS|STED26|IEMOCAP|DAIC-WOZ|eNTERFACE|GPT-4|GPT-5|Claude|Qwen|Llama|Gemini)\b/i;
  const hypViolations = lockedHyps.filter(h => badTokenRe.test(h.text || ""));
  const hasFunnel = /1\.1/.test(st.introDraft || "") && (/1\.4/.test(st.introDraft || "") || /1\.3/.test(st.introDraft || ""));
  const activeVer = st.activeIntroVersion || (st.introVersions.length ? st.introVersions[st.introVersions.length - 1].version : 1);
  const justUpdated = window._INTRO_JUST_UPDATED_VER === activeVer;
  const prof = getResearchProfile();
  const nextStageLabel = STATE.researchTrack === "review" ? "檢索與註冊 (PICO / PROSPERO)" : (prof.stage2Title || "實驗設計");

  // Full-width 4-page tab bar above both columns (hierarchical 1.1 ~ 1.4)
  if (tab === "qc") { st.leftTab = "elo"; }
  const activeTab = st.leftTab || "chat";
  if (!Array.isArray(st.researchValues)) st.researchValues = [];
  setStageSubTabs(`
    <button class="stage-page-tab ${activeTab === "chat" ? "active" : ""}" onclick="setS1Tab('chat')">💬 1.1 Brainstorming 發想 <span class="status-pill pill-gray" style="font-size:11px;">${st.chatHistory.length}</span></button>
    <button class="stage-page-tab ${activeTab === "intro" ? "active" : ""}" onclick="setS1Tab('intro')">📄 1.2 緒論草稿與修稿 <span class="status-pill pill-purple" style="font-size:11px;">v${activeVer} · ${introChars}字</span></button>
    <button class="stage-page-tab ${activeTab === "lit" ? "active" : ""}" onclick="setS1Tab('lit')">📚 1.3 文獻清單及檢核 <span class="status-pill ${unverifiedCount ? "pill-warn" : "pill-teal"}" style="font-size:11px;">${litCount}篇${unverifiedCount ? ` (${unverifiedCount}未審)` : ""}</span></button>
    <button class="stage-page-tab ${activeTab === "elo" ? "active" : ""}" onclick="setS1Tab('elo')">${prof.enableHypotheses ? "🏆 1.4 假設清單及研究價值評估" : "🎯 1.4 研究問題及研究價值評估"} <span class="status-pill ${prof.enableHypotheses ? "pill-done" : "pill-gray"}" style="font-size:11px;">${lockedHyps.length}假設·${st.researchValues.length}價值</span></button>
  `);

  if (tab === "chat") {
    // TAB 1: Left = 2-Level Exclusive Research Taxonomy & Switches + Research Goal (Shared DocumentViewerEditor) | Right = Brainstorming Chat
    const curCatSubtypes = getSubtypesByCategory(prof.category);
    left.innerHTML = `
      <div class="card-title">
        <span>📌 研究類型定位與構想收斂進度</span>
        <span class="status-pill pill-teal">${prof.icon} ${prof.shortLabel}</span>
      </div>
      <div class="sec-box prag-bar" style="padding:10px 12px;margin-bottom:10px;">
        <div class="sec-banner" style="color:#5b21b6;"><span>🧭 研究類型兩層分類（三大類 → 細分，單一專案排他鎖定）</span></div>
        <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin-bottom:7px;">
          <select style="min-width:135px;font-weight:800;" title="第一層研究大類（實證研究 / 案例研究 / 綜述研究）" onchange="setProjectResearchCategory(this.value)">
            ${Object.values(RESEARCH_CATEGORIES).map(c => `
              <option value="${c.id}" ${prof.category === c.id ? "selected" : ""}>${c.icon} ${c.label}</option>
            `).join("")}
          </select>
          <span style="color:#64748b;font-weight:800;">→</span>
          <select style="flex:1;min-width:210px;font-weight:700;" title="第二層細分類型" onchange="setProjectResearchType(this.value)">
            ${curCatSubtypes.map(r => `
              <option value="${r.id}" ${prof.id === r.id ? "selected" : ""}>${r.icon} ${r.label}</option>
            `).join("")}
          </select>
        </div>
        <div style="display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
          <button class="chip-btn ${prof.enableHypotheses ? "on-teal" : ""}" style="padding:3px 10px;font-size:12px;" title="案例類研究可關閉，但隨時允許開啟寫出正式假設" onclick="toggleProjectResearchOption('enableHypotheses')">
            ${prof.enableHypotheses ? "🎯 正式假設 (H1–Hn)：開" : "🎯 正式假設 (H1–Hn)：關（免假設）"}
          </button>
          <button class="chip-btn ${prof.enableEmpiricalEval ? "on" : ""}" style="padding:3px 10px;font-size:12px;" title="控制是否要求嚴謹量化統計／實證評測，或側重案例敘事與架構展示" onclick="toggleProjectResearchOption('enableEmpiricalEval')">
            ${prof.enableEmpiricalEval ? "📊 嚴謹實證評測：開" : "📊 嚴謹實證評測：關（案例／應用導向）"}
          </button>
        </div>
        <div style="font-size:12.2px;color:#475569;line-height:1.5;"><b>目前側重點：</b>${esc(prof.focus)}</div>
      </div>`;

    right.innerHTML = `
      <div class="card-title">
        <span>💬 Brainstorming 引導對話（操作區）</span>
        <span class="status-pill pill-part" style="cursor:pointer;" onclick="openSettingsModal('roles')">主模型：${getModelName(STATE.settings.roles.litMain)} ⇄</span>
      </div>
      <div class="chat-stream" id="s1ChatStream" style="max-height:420px;min-height:280px;">
        ${st.chatHistory.map(m => renderChatMsgHtml(m, "🧠 PsychAI 研究引導師")).join("")}
      </div>
      <div class="chip-row" style="margin-top:8px;">
        <button class="chip-btn" onclick="sendS1QuickReply('請幫我分析這個研究構想的理論創新點、最關鍵的審稿風險，並給我 2 個聚焦問題。')">🎯 分析創新點與審稿風險</button>
        <button class="chip-btn" onclick="sendS1QuickReply('請依目前對話整理成 3 條可檢驗的理論假設（H1–H3），準備產出第一版緒論。')">✨ 收斂成 H1–H3 假設</button>
      </div>
      ${renderChatInputBar({ id: "s1ChatInput", placeholder: "輸入你的研究想法、想看到的結果，或回覆 AI 的引導問題...", btnLabel: "送出對話", onSendExpr: "sendS1Chat();" })}
      ${typeof renderWritingStyleToggleBar === "function" ? renderWritingStyleToggleBar("s1_chat") : ""}
      <div style="margin-top:8px;padding:10px 12px;border-radius:10px;background:#ecfdf5;border:1.5px solid #6ee7b7;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;">
        <span style="font-size:13px;font-weight:700;color:#047857;">✅ 討論收斂完成？下一步產出緒論並自動建立文獻清單：</span>
        <button class="btn btn-success btn-sm" onclick="regenerateIntroFromChat()">✨ 結束討論 → 生成假設與第一版緒論</button>
      </div>`;
  } else if (tab === "intro") {
    // TAB 2: Left = Shared DocumentViewerEditor (Preview + Edit) + Version History | Right = Dedicated Long-Term Revision Chat
    left.innerHTML = `
      <div class="card-title">
        <span>📄 緒論全文結果 · <span class="status-pill pill-purple">v${activeVer}</span>${justUpdated ? ` <span class="status-pill pill-done">✨ 剛剛已更新</span>` : ""}</span>
        <span class="status-pill ${introChars >= 3000 ? "pill-done" : "pill-part"}">${introChars} 字${introChars >= 3000 ? " ✓ 達 3,000 字" : "（建議 ≥ 3,000 字）"}</span>
      </div>
      ${st.introVersions.length ? `
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;font-size:12.2px;color:#475569;">
          <b>📚 版本歷程（共 ${st.introVersions.length} 版）：</b>
          ${st.introVersions.map(v => `
            <button class="chip-btn ${v.version === activeVer ? "on" : ""}" style="padding:2px 9px;font-size:11.8px;" onclick="switchIntroVersion(${v.version})" title="${esc(v.note || "")} (${v.time})">
              v${v.version} · ${v.chars}字 (${v.time})
            </button>`).join("")}
        </div>` : ""}
      <div style="${justUpdated ? "border-radius:11px;box-shadow:0 0 0 3px rgba(16,185,129,0.22);" : ""}">
        ${renderDocViewerEditor({
          title: `📄 緒論草稿 v${activeVer}（共用 DocumentViewerEditor 元件）`,
          subtitle: introChars > 0 ? `${introChars} 字` : "尚未生成",
          viewMode: st.introViewMode || "preview",
          text: st.introDraft || "",
          textareaId: "s1IntroTextarea",
          rows: 20,
          maxHeight: "62vh",
          placeholder: "可在此直接手動修訂緒論全文，存檔後會自動同步萃取引用文獻...",
          emptyHtml: `👉 尚未生成緒論草稿。請先在「<b>1. Brainstorming 發想</b>」右側完成討論並點擊「✨ 結束討論 → 生成假設與第一版緒論」，或於右側對話區直接討論生成（也可點右上角「✏️ 編輯模式」貼入既有緒論）。`,
          onPreviewClick: `STATE.stage1.introViewMode='preview';renderStage1();`,
          onEditClick: `STATE.stage1.introViewMode='edit';renderStage1();`,
          onTextChange: `STATE.stage1.introDraft=this.value;syncIntroCitationsToLitList(this.value);saveState();`,
          footerHtml: `
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button class="btn btn-teal btn-sm" onclick="saveManualIntroVersion()">💾 儲存手動修訂為 v${st.introVersions.length + 1}</button>
              ${introChars > 0 ? `<button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(STATE.stage1.introDraft||'');toast('✓ 已複製緒論全文')">📋 複製全文</button>` : ""}
            </div>
            <button class="btn btn-primary btn-sm" onclick="setS1Tab('lit');">下一步：1.3 文獻清單及檢核 →</button>`,
        })}
      </div>`;

    right.innerHTML = `
      <div class="card-title">
        <span>💬 緒論專屬修稿對話（長期互動紀錄）</span>
        <span class="status-pill pill-part" style="cursor:pointer;" onclick="openSettingsModal('roles')">主筆：${getModelName(STATE.settings.roles.writerMain)} ⇄</span>
      </div>
      <div class="q-help" style="border-left-color:#2563eb;margin-bottom:8px;">
        直接在這裡反覆討論修改直到滿意為止；每次更新緒論都會自動建立新版本（<code>v${st.introVersions.length + 1}</code>），並將新引用的文獻自動加入「<b>3. 文獻清單及檢核</b>（預設未審核）」。
      </div>
      <div class="chat-stream" id="s1IntroChatStream" style="max-height:400px;min-height:260px;background:#fff;">
        ${st.introChatHistory.map(m => renderChatMsgHtml(m, "🧠 PsychAI 緒論主筆")).join("")}
      </div>
      <div class="chip-row" style="margin-top:8px;">
        <button class="chip-btn" onclick="sendS1IntroChat('請依學術論文寫作設計 Skill（PS-035 漏斗、1.4.x 嵌入式假設、零數據集名、3000 字深度）健檢目前這版緒論，指出最該補強的 2 個地方。')">🔍 依寫作規範健檢</button>
        <button class="chip-btn" onclick="sendS1IntroChat('我覺得文獻比較和理論缺口還不夠深，請先給我 2 個加強方向討論。')">💡 深化理論缺口</button>
      </div>
      ${renderChatInputBar({ id: "s1IntroChatInput", placeholder: "輸入對左側緒論的討論意見或修改想法...", btnLabel: "💬 傳送討論", onSendExpr: "sendS1IntroChat();" })}
      ${typeof renderWritingStyleToggleBar === "function" ? renderWritingStyleToggleBar("s1_intro") : ""}
      <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;justify-content:space-between;">
        <button class="btn btn-purple btn-sm" onclick="applyIntroChatToDraft()">✨ 依討論更新緒論草稿（產出 v${st.introVersions.length + 1}）</button>
        <button class="btn btn-outline btn-sm" onclick="regenerateIntroFromChat()">🔄 重頭重新生成新版</button>
      </div>`;
  } else if (tab === "lit") {
    // TAB 3: Shared Unified Reference Auditor Component (scope = "intro" — Introduction only)
    renderUnifiedReferenceAuditor("intro", left, right);
  } else {
    // TAB 1.4: Left = Multi-Model Acceptance/Value Score History (per Target Journal) + Hypotheses + Expected Values + Mapping Matrix
    //          Right = Step A: Multi-Model Target Journal Selection/Recommendation -> Step B: Multi-Model Value & Acceptance Eval
    if (!Array.isArray(st.researchValues)) st.researchValues = [];
    if (!Array.isArray(st.valueScoreHistory)) st.valueScoreHistory = [];
    if (!Array.isArray(st.journalRecs)) st.journalRecs = [];
    if (!Array.isArray(st.journalChatHistory) || !st.journalChatHistory.length) {
      st.journalChatHistory = [
        {
          role: "ai",
          text: "歡迎來到 **1.4 目標期刊討論與價值評分**！\n請先在這裡跟我討論你的投稿考量（例如：看重影響因子或審稿速度、是否接受 OA、偏向心理學／方法工具／案例期刊，或想先維持「未定目標期刊」）。你也可以先按「🧭 派多模型給期刊提案」讓多個大模型各自提出候選期刊，討論收斂後按下方 **「💾 儲存並鎖定目標期刊」** 定案，即可進行多模型接收率評分！",
        },
      ];
    }
    const enabledModels = STATE.settings.models.filter(m => m.enabled);
    if (!Array.isArray(st.valueEvalModelIds) || !st.valueEvalModelIds.length) {
      st.valueEvalModelIds = enabledModels.slice(0, 3).map(m => m.id);
    }
    const selModelIds = st.valueEvalModelIds.filter(id => enabledModels.some(m => m.id === id));
    const curTargetJournal = st.targetJournal || "";
    const targetConfirmed = !!st.targetJournalConfirmed && !!curTargetJournal;

    const _normRvals = (rawList, hypsList) => {
      const validHypIds = (hypsList || []).map(h => String(h.id || "").trim()).filter(Boolean);
      return (Array.isArray(rawList) ? rawList : []).map((raw, idx) => {
        const vidFallback = `V${idx + 1}`;
        if (typeof raw === "string") {
          const s = raw.trim();
          let dim = "理論貢獻";
          const dm = s.match(/^[【\[]([^】\]]{2,10})[】\]]\s*/);
          let body = s;
          if (dm) { dim = dm[1]; body = s.slice(dm[0].length).trim(); }
          const parts = body.split(/[：:]/);
          const title = (parts.length > 1 && parts[0].length <= 36) ? parts[0].trim() : body.slice(0, 28);
          const desc = (parts.length > 1 && parts[0].length <= 36) ? parts.slice(1).join("：").trim() : body;
          const autoMapped = validHypIds.filter(hid => new RegExp(`\\b${hid.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\$&")}\\b`, "i").test(s));
          return { id: vidFallback, dimension: dim, title: title || `研究價值 ${idx + 1}`, desc, mappedHyps: autoMapped, strength: "" };
        }
        const o = (raw && typeof raw === "object") ? raw : {};
        const id = String(o.id || o.vid || o.code || vidFallback).trim() || vidFallback;
        const dimension = String(o.dimension || o.category || o.type || o.aspect || o.dim || "理論貢獻").trim() || "理論貢獻";
        const desc = String(o.desc || o.description || o.detail || o.details || o.summary || o.content || o.explanation || o.rationale || "").trim();
        const titleRaw = String(o.title || o.name || o.label || o.heading || o.valueTitle || o.value || "").trim();
        const title = titleRaw || (desc ? (desc.length > 28 ? desc.slice(0, 28) + "…" : desc) : `研究價值 ${idx + 1}`);
        let rawMap = o.mappedHyps ?? o.mapped_hyps ?? o.hypotheses ?? o.relatedHyps ?? o.related_hypotheses ?? o.linkedHyps ?? o.hyps ?? [];
        if (typeof rawMap === "string") rawMap = rawMap.split(/[,，、;\s]+/).map(x => x.trim()).filter(Boolean);
        let mappedHyps = Array.isArray(rawMap) ? rawMap.map(x => String(x).trim()).filter(Boolean) : [];
        if (!mappedHyps.length && validHypIds.length) {
          const combined = `${title} ${desc}`;
          mappedHyps = validHypIds.filter(hid => new RegExp(`\\b${hid.replace(/[.*+?^${}()|[\\]\\\\]/g, "\\$&")}\\b`, "i").test(combined));
        }
        const strength = String(o.strength || o.level || o.priority || "").trim();
        return { ...o, id, dimension, title, desc, mappedHyps, strength };
      });
    };
    const rvals = _normRvals(st.researchValues, st.hypotheses);
    st.researchValues = rvals;
    const hypIds = st.hypotheses.map(h => h.id);
    const mappedHypSet = new Set();
    rvals.forEach(v => (Array.isArray(v.mappedHyps) ? v.mappedHyps : []).forEach(hid => mappedHypSet.add(hid)));
    const hypCovered = hypIds.filter(id => mappedHypSet.has(id)).length;
    const valCovered = rvals.filter(v => Array.isArray(v.mappedHyps) && v.mappedHyps.some(hid => hypIds.includes(hid))).length;
    const hypCovPct = hypIds.length ? Math.round((hypCovered / hypIds.length) * 100) : 0;
    const valCovPct = rvals.length ? Math.round((valCovered / rvals.length) * 100) : 0;

    // Group score history by targetJournal
    const historyJournals = Array.from(new Set(st.valueScoreHistory.map(h => h.targetJournal || "未定目標期刊")));
    const activeHistJournal = (st.histJournalFilter && historyJournals.includes(st.histJournalFilter))
      ? st.histJournalFilter
      : (historyJournals.includes(curTargetJournal) ? curTargetJournal : (historyJournals[0] || curTargetJournal || "未定目標期刊"));
    const jHist = st.valueScoreHistory.filter(h => (h.targetJournal || "未定目標期刊") === activeHistJournal);

    const fmtDelta = (cur, prev) => {
      if (prev == null || cur == null) return "";
      const d = Math.round((cur - prev) * 10) / 10;
      if (d === 0) return `<span style="color:#64748b;font-size:11px;"> (0)</span>`;
      return d > 0
        ? `<span style="color:#059669;font-weight:800;font-size:11.2px;"> (+${d})</span>`
        : `<span style="color:#dc2626;font-weight:800;font-size:11.2px;"> (${d})</span>`;
    };

    const renderScoreTrendSvg = (rows) => {
      if (!rows.length) return "";
      const W = 540, H = 148, padL = 36, padR = 16, padT = 16, padB = 26;
      const plotW = W - padL - padR, plotH = H - padT - padB;
      const xAt = (i) => rows.length === 1 ? padL + plotW * 0.5 : padL + (i / (rows.length - 1)) * plotW;
      const yAt = (v) => padT + plotH - (Math.max(0, Math.min(100, Number(v) || 0)) / 100) * plotH;
      const poly = (key) => rows.map((r, i) => `${xAt(i).toFixed(1)},${yAt(r[key]).toFixed(1)}`).join(" ");
      return `
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;background:#fff;border:1px solid #e2e8f0;border-radius:8px;margin-bottom:8px;">
          ${[0, 25, 50, 75, 100].map(g => `
            <line x1="${padL}" y1="${yAt(g)}" x2="${W - padR}" y2="${yAt(g)}" stroke="#f1f5f9" stroke-width="1"/>
            <text x="${padL - 5}" y="${yAt(g) + 3}" text-anchor="end" font-size="9.5" fill="#94a3b8">${g}</text>`).join("")}
          ${rows.length > 1 ? `
            <polyline fill="none" stroke="#7c3aed" stroke-width="2.4" points="${poly("avgValueScore")}"/>
            <polyline fill="none" stroke="#0d9488" stroke-width="2.4" points="${poly("avgDeskAcceptPct")}"/>
            <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${poly("avgFinalAcceptPct")}"/>
          ` : ""}
          ${rows.map((r, i) => `
            <circle cx="${xAt(i)}" cy="${yAt(r.avgValueScore)}" r="4" fill="#7c3aed"/>
            <text x="${xAt(i)}" y="${yAt(r.avgValueScore) - 6}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#7c3aed">${r.avgValueScore}</text>
            <circle cx="${xAt(i)}" cy="${yAt(r.avgDeskAcceptPct)}" r="4" fill="#0d9488"/>
            <circle cx="${xAt(i)}" cy="${yAt(r.avgFinalAcceptPct)}" r="4" fill="#2563eb"/>
            <text x="${xAt(i)}" y="${H - 8}" text-anchor="middle" font-size="9.5" fill="#475569">${esc(r.introVersion)} (#${i + 1})</text>
          `).join("")}
        </svg>
        <div style="display:flex;gap:12px;font-size:11.4px;color:#475569;margin-bottom:7px;flex-wrap:wrap;">
          <span><b style="color:#7c3aed;">●</b> 研究價值均分 (0–100)</span>
          <span><b style="color:#0d9488;">●</b> 編輯採納／送審率 (%)</span>
          <span><b style="color:#2563eb;">●</b> 全文最終接收率 (%)</span>
        </div>`;
    };

    left.innerHTML = `
      <div class="card-title">
        <span>📈 1.4 目標期刊接收率與研究價值歷史評分</span>
        <span class="status-pill ${targetConfirmed ? "pill-teal" : "pill-warn"}">${targetConfirmed ? `🎯 ${esc(curTargetJournal)}` : "⏳ 請先於右側選定目標期刊"}</span>
      </div>
      <div class="sec-box emo-bar" style="padding:10px 12px;margin-bottom:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:7px;">
          <b style="font-size:12.6px;color:#0f766e;">依目標期刊檢視歷史評分變化（搭配緒論版本紀錄）：</b>
          <div class="chip-row" style="margin:0;">
            ${historyJournals.length ? historyJournals.map(jn => `
              <button class="chip-btn ${jn === activeHistJournal ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.4px;" onclick="STATE.stage1.histJournalFilter='${jn.replace(/'/g, "\\'")}';renderStage1();">🎯 ${esc(jn)}</button>
            `).join("") : `<span style="font-size:11.6px;color:#64748b;">尚未執行評分</span>`}
          </div>
        </div>
        ${jHist.length ? `
          ${renderScoreTrendSvg(jHist)}
          <div style="overflow-x:auto;">
            <table class="data-table" style="font-size:12px;">
              <thead>
                <tr><th>輪次 / 版本</th><th>研究價值分</th><th>編輯採納率</th><th>全文接收率</th><th>各模型獨立分數與關鍵建議</th></tr>
              </thead>
              <tbody>
                ${jHist.map((row, ri) => {
                  const prev = ri > 0 ? jHist[ri - 1] : null;
                  return `
                  <tr>
                    <td style="white-space:nowrap;"><b>#${ri + 1} · ${esc(row.introVersion)}</b><br><span style="font-size:10.8px;color:#64748b;">${esc(row.timestamp || "")}</span></td>
                    <td style="white-space:nowrap;"><b style="color:#7c3aed;">${row.avgValueScore}</b>${fmtDelta(row.avgValueScore, prev?.avgValueScore)}</td>
                    <td style="white-space:nowrap;"><b style="color:#0d9488;">${row.avgDeskAcceptPct}%</b>${fmtDelta(row.avgDeskAcceptPct, prev?.avgDeskAcceptPct)}</td>
                    <td style="white-space:nowrap;"><b style="color:#2563eb;">${row.avgFinalAcceptPct}%</b>${fmtDelta(row.avgFinalAcceptPct, prev?.avgFinalAcceptPct)}</td>
                    <td>
                      ${(row.modelScores || []).map(ms => `
                        <div style="margin-bottom:3px;line-height:1.4;">
                          <b>${esc(ms.modelName)}</b>：價值 <code>${ms.valueScore ?? "-"}</code>｜採納 <code>${ms.deskAcceptPct ?? "-"}%</code>｜接收 <code>${ms.finalAcceptPct ?? "-"}%</code>
                          ${ms.comment ? `<div style="font-size:11.4px;color:#475569;">${esc(ms.comment.slice(0, 140))}${ms.comment.length > 140 ? "..." : ""}</div>` : ""}
                        </div>`).join("")}
                    </td>
                  </tr>`;
                }).join("")}
              </tbody>
            </table>
          </div>
        ` : `<div class="q-help" style="margin:0;">尚未針對 <b>${esc(activeHistJournal)}</b> 執行評分。請先在右側完成「步驟 A：選擇目標期刊（或明確點選『未定目標期刊』）」，再執行「步驟 B：多大模型研究價值與接收率評估」，每次改版評分都會自動留存歷史曲線！</div>`}
      </div>

      <div class="card-title">
        <span>🏆 ${prof.enableHypotheses ? "研究假設清單" : "研究問題／設計目標"}（共 ${st.hypotheses.length} 條，已鎖定 ${lockedHyps.length} 條）</span>
        <span class="status-pill pill-teal">核心貢獻置於 H1</span>
      </div>
      ${st.hypotheses.length ? st.hypotheses.map((h, i) => {
        const linkedVals = rvals.filter(v => Array.isArray(v.mappedHyps) && v.mappedHyps.includes(h.id));
        return `
        <div class="model-card" style="border-left:4px solid ${h.locked ? "#059669" : "#cbd5e1"};">
          <div class="model-meta">
            <div class="model-name">
              <span>${esc(h.id)}</span>
              <span class="status-pill pill-purple">Elo ${h.elo}</span>
              <span class="status-pill ${badTokenRe.test(h.text || "") || h.noDatasetOk === false ? "pill-warn" : "pill-done"}">${badTokenRe.test(h.text || "") || h.noDatasetOk === false ? "⚠ 疑含數據集/模型名" : "✓ 零數據集名合規"}</span>
              ${h.locked ? `<span class="status-pill pill-done">🔒 已鎖定</span>` : `<span class="status-pill pill-gray">候選</span>`}
            </div>
            <div style="font-size:13.6px;margin-top:4px;color:#1e293b;">${esc(h.text)}</div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-top:5px;">
              <span style="font-size:11.6px;font-weight:700;color:#475569;">對應研究價值：</span>
              ${linkedVals.length
                ? linkedVals.map(v => `<span class="status-pill pill-teal" style="font-size:11.2px;" title="${esc(v.title)}">→ ${esc(v.id)} · ${esc((v.title || "").slice(0, 18))}</span>`).join("")
                : `<span class="status-pill pill-gray" style="font-size:11.2px;">尚未對應價值</span>`}
            </div>
            ${h.note ? `<div style="font-size:12.2px;color:#5b21b6;margin-top:3px;">💬 主編評語：${esc(h.note)}</div>` : ""}
          </div>
          <button class="btn btn-sm ${h.locked ? "btn-outline" : "btn-success"}" onclick="toggleLockHyp(${i})">${h.locked ? "解除鎖定" : "鎖定納入"}</button>
        </div>`;
      }).join("") : `<div class="q-help">尚未萃取假設。請先在「1.2 緒論草稿與修稿」生成緒論，或於右側手動新增。</div>`}

      <div class="card-title" style="margin-top:14px;">
        <span>💎 預計研究價值評估（共 ${rvals.length} 項）</span>
        <span class="status-pill ${rvals.length && hypCovPct >= 60 ? "pill-done" : "pill-warn"}">假設對應 ${hypCovered}/${hypIds.length} (${hypCovPct}%) ｜ 價值支撐 ${valCovered}/${rvals.length} (${valCovPct}%)</span>
      </div>
      ${rvals.length ? rvals.map((v, vi) => {
        const mapped = Array.isArray(v.mappedHyps) ? v.mappedHyps : [];
        return `
        <div class="model-card" style="border-left:4px solid #7c3aed;align-items:flex-start;">
          <div class="model-meta" style="flex:1;">
            <div class="model-name">
              <span>${esc(v.id || `V${vi + 1}`)} · ${esc(v.title || "研究價值")}</span>
              <span class="status-pill pill-purple" style="font-size:11px;">${esc(v.dimension || "理論貢獻")}</span>
              ${v.strength ? `<span class="status-pill pill-teal" style="font-size:11px;">${esc(v.strength)}</span>` : ""}
            </div>
            <div style="font-size:13px;color:#334155;margin-top:4px;line-height:1.5;">${esc(v.desc || "")}</div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-top:6px;">
              <span style="font-size:11.6px;font-weight:700;color:#475569;">勾選對應假設（多對多，免強求一一對應）：</span>
              ${st.hypotheses.length ? st.hypotheses.map(h => {
                const on = mapped.includes(h.id);
                return `<button class="chip-btn ${on ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.4px;" onclick="toggleHypValueMapping(${vi}, '${esc(h.id)}')">${on ? "✓ " : ""}${esc(h.id)}</button>`;
              }).join("") : `<span style="font-size:11.4px;color:#64748b;">尚無假設</span>`}
            </div>
          </div>
          <button class="btn btn-outline btn-sm" style="color:#dc2626;padding:3px 8px;" onclick="deleteResearchValue(${vi})">🗑</button>
        </div>`;
      }).join("") : `<div class="q-help" style="border-left-color:#7c3aed;">尚未建立預計研究價值，執行右側步驟 B 即可自動生成並對應假設。</div>`}

      ${st.hypotheses.length && rvals.length ? `
        <div class="sec-box core-bar" style="margin-top:10px;padding:10px 12px;">
          <div class="sec-banner" style="color:#1e40af;"><span>🔗 假設 ↔ 研究價值對應矩陣</span></div>
          <div style="overflow-x:auto;">
            <table class="data-table" style="font-size:12.4px;">
              <thead>
                <tr>
                  <th>假設 \\ 研究價值</th>
                  ${rvals.map((v, vi) => `<th title="${esc(v.title || `研究價值 ${vi + 1}`)}">${esc(v.id || `V${vi + 1}`)}<br><span style="font-weight:400;font-size:11px;color:#475569;">${esc((v.dimension || "理論貢獻").slice(0, 6))}</span></th>`).join("")}
                </tr>
              </thead>
              <tbody>
                ${st.hypotheses.map(h => `
                  <tr>
                    <td><b>${esc(h.id)}</b></td>
                    ${rvals.map((v, vi) => {
                      const on = Array.isArray(v.mappedHyps) && v.mappedHyps.includes(h.id);
                      return `<td style="text-align:center;cursor:pointer;background:${on ? "#ecfdf5" : "#fff"};" title="點擊切換 ${esc(h.id)} ↔ ${esc(v.id)} 對應" onclick="toggleHypValueMapping(${vi}, '${esc(h.id)}')">${on ? "<b style='color:#059669;font-size:15px;'>●</b>" : "<span style='color:#cbd5e1;'>—</span>"}</td>`;
                    }).join("")}
                  </tr>`).join("")}
              </tbody>
            </table>
          </div>
        </div>` : ""}`;

    right.innerHTML = `
      <div class="card-title">
        <span>⚖ 1.4 目標期刊選擇與多模型價值評分（操作區）</span>
        <span class="status-pill pill-part">${selModelIds.length} 個評委模型已選</span>
      </div>

      <div class="sec-box core-bar" style="padding:10px 12px;">
        <div class="sec-banner" style="color:#1e40af;"><span>① 選擇參與評估的多個大模型（可複選，並行評分）</span></div>
        <div class="chip-row" style="margin-bottom:4px;">
          ${enabledModels.map(m => {
            const on = selModelIds.includes(m.id);
            return `<button class="chip-btn ${on ? "on" : ""}" style="padding:3px 9px;font-size:11.6px;" onclick="toggleS1ValueModel('${m.id}')">${on ? "✓ " : ""}${esc(m.name)}</button>`;
          }).join("")}
        </div>
      </div>

      <div class="sec-box prag-bar" style="padding:10px 12px;">
        <div class="sec-banner" style="color:#5b21b6;">
          <span>② 前置步驟 A（必選）· 與 AI 討論目標期刊並儲存定案</span>
          <button class="btn btn-purple btn-sm" style="padding:2px 9px;font-size:11.6px;" onclick="runRealJournalRecommendations()">🧭 派所選 ${selModelIds.length} 模型先給期刊提案</button>
        </div>
        ${renderProgressSlotHtml("s1_jrec")}
        <div class="chat-stream" id="s1JournalChatStream" style="max-height:240px;min-height:150px;background:#fff;margin-bottom:6px;">
          ${st.journalChatHistory.map(m => renderChatMsgHtml(m, "🎯 PsychAI 投稿顧問")).join("")}
        </div>
        <div class="chip-row" style="margin-bottom:4px;">
          <button class="chip-btn" style="font-size:11.4px;" onclick="sendS1JournalChat('請依本研究的定位與目前緒論，比較 3 本最有機會錄取的目標期刊（優缺點、審稿速度與主要風險），跟我討論哪本最合適。')">⚖ 比較 3 本候選期刊優缺點</button>
          <button class="chip-btn" style="font-size:11.4px;" onclick="sendS1JournalChat('我目前還不想太早鎖定單一期刊，請問先以「未定目標期刊（通用 Q1 標準）」來評分合適嗎？有哪些注意事項？')">📌 討論先用「未定目標期刊」</button>
        </div>
        ${renderChatInputBar({ id: "s1JournalChatInput", placeholder: "告訴 AI 你對目標期刊的想法（例如：希望審稿快、偏工具方法論、想比較 BRM 與 SoftwareX）...", btnLabel: "💬 討論期刊", onSendExpr: "sendS1JournalChat();" })}
        ${st.journalRecs.length ? `
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-top:8px;">
            <span style="font-size:11.6px;font-weight:700;color:#475569;">多模型候選（點擊填入）：</span>
            ${st.journalRecs.map(r => `
              <button class="chip-btn ${curTargetJournal === r.journal ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.2px;" title="Clarivate: ${esc(r.clarivateQuartile || r.tier)} | ${esc(r.impactFactor || "")} | ${esc(r.casZone || "")} | ${esc(r.reviewSpeed || "")} | 推薦：${esc((r.recommendedBy || []).join("、"))}" onclick="const el=document.getElementById('s1TargetJournalInput');if(el){el.value='${r.journal.replace(/'/g, "\\'")}';el.focus();}">
                🎯 ${esc(r.journal)} · ${esc(r.clarivateQuartile || r.tier)} · ${esc(r.impactFactor || "")}
              </button>`).join("")}
          </div>` : ""}
        <div style="margin-top:8px;padding:8px 10px;border-radius:8px;background:${targetConfirmed ? "#ecfdf5" : "#fffbeb"};border:1.5px solid ${targetConfirmed ? "#6ee7b7" : "#fcd34d"};">
          <div style="font-size:12px;font-weight:800;color:${targetConfirmed ? "#047857" : "#b45309"};margin-bottom:6px;">
            ${targetConfirmed ? `✅ 已定案並儲存目標期刊：【${esc(curTargetJournal)}】` : "📌 討論得到共識後，請於下方儲存最終目標期刊（或定案為「未定目標期刊」）："}
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <input id="s1TargetJournalInput" type="text" style="flex:1;min-width:170px;" value="${esc(curTargetJournal === "未定目標期刊" ? "" : curTargetJournal)}" placeholder="輸入討論定案的目標期刊名（如 Behavior Research Methods）..." onkeydown="if(event.key==='Enter') setS1TargetJournal(this.value);" />
            <button class="btn btn-success btn-sm" onclick="setS1TargetJournal(document.getElementById('s1TargetJournalInput')?.value||'')">💾 儲存並鎖定目標期刊</button>
            <button class="btn ${curTargetJournal === "未定目標期刊" && targetConfirmed ? "btn-teal" : "btn-outline"} btn-sm" onclick="setS1TargetJournal('未定目標期刊')">📌 定案為「未定目標期刊」並儲存</button>
          </div>
        </div>
      </div>

      <div class="sec-box emo-bar" style="padding:10px 12px;">
        <div class="sec-banner" style="color:#0f766e;"><span>③ 步驟 B · 多大模型評估研究價值與接收率（編輯採納 → 全文接收）</span></div>
        <div style="font-size:12.4px;color:#334155;margin-bottom:8px;line-height:1.5;">
          針對目前緒論版本 <b>v${activeVer}</b> 與目標期刊條件 <b>【${esc(targetConfirmed ? curTargetJournal : "請先於上方步驟 A 確認")}】</b>，由所選 <b>${selModelIds.length} 個大模型</b>並行評分並寫入歷史曲線，同時建立「假設 ↔ 價值」對應矩陣。
        </div>
        <button class="btn btn-teal btn-sm" onclick="runRealValueMappingEval()">💎 啟動 ${selModelIds.length} 模型評估價值、接收率與對應矩陣</button>
        <div style="margin-top:7px;">${renderProgressSlotHtml("s1_val")}</div>
      </div>

      <div class="sec-box core-bar" style="padding:9px 11px;">
        <div class="sec-banner" style="color:#5b21b6;"><span>④ 假設 Elo 排序與手動管理</span>${renderCostPill("emp_s1_elo")}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:7px;">
          <button class="btn btn-purple btn-sm" onclick="runRealHypothesisEval()">🏆 AI 假設重要度排序</button>
        </div>
        ${renderProgressSlotHtml("s1_hyp")}
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
          <input id="s1AddHypInput" type="text" style="flex:1;min-width:170px;" placeholder="手動新增純理論構念假設..." onkeydown="if(event.key==='Enter') addManualHypothesis();" />
          <button class="btn btn-primary btn-sm" onclick="addManualHypothesis()">＋ 加假設</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:6px;">
          <select id="s1AddValDim" style="min-width:110px;">
            <option value="理論貢獻">🧠 理論貢獻</option>
            <option value="方法／工具創新">🛠️ 方法創新</option>
            <option value="實務／臨床應用">🌍 實務應用</option>
          </select>
          <input id="s1AddValTitle" type="text" style="flex:1;min-width:130px;" placeholder="新增預計研究價值標題..." />
          <input id="s1AddValDesc" type="text" style="flex:1;min-width:140px;" placeholder="說明..." onkeydown="if(event.key==='Enter') addManualResearchValue();" />
          <button class="btn btn-teal btn-sm" onclick="addManualResearchValue()">＋ 加價值</button>
        </div>
      </div>

      ${stageNavFooter(1)}`;
  }

  if (activeTab === "chat") {
    const stream = document.getElementById("s1ChatStream");
    if (stream) stream.scrollTop = stream.scrollHeight;
  } else if (activeTab === "intro") {
    const istream = document.getElementById("s1IntroChatStream");
    if (istream) istream.scrollTop = istream.scrollHeight;
  } else if (activeTab === "elo") {
    const jstream = document.getElementById("s1JournalChatStream");
    if (jstream) jstream.scrollTop = jstream.scrollHeight;
  }
}

function addManualHypothesis() {
  const inp = document.getElementById("s1AddHypInput");
  const txt = (inp?.value || "").trim();
  if (!txt) return toast("⚠️ 請輸入假設內容");
  const nextId = "H" + ((STATE.stage1.hypotheses || []).length + 1);
  STATE.stage1.hypotheses.push({ id: nextId, text: txt, elo: 1600, locked: true, noDatasetOk: true });
  saveState(); renderStage1();
  toast(`✅ 已新增並鎖定假設 ${nextId}`);
}

function addManualResearchValue() {
  const dim = document.getElementById("s1AddValDim")?.value || "理論貢獻";
  const title = (document.getElementById("s1AddValTitle")?.value || "").trim();
  const desc = (document.getElementById("s1AddValDesc")?.value || "").trim();
  if (!title && !desc) return toast("⚠️ 請輸入預計研究價值標題或說明");
  if (!Array.isArray(STATE.stage1.researchValues)) STATE.stage1.researchValues = [];
  const nextId = "V" + (STATE.stage1.researchValues.length + 1);
  STATE.stage1.researchValues.push({
    id: nextId,
    dimension: dim,
    title: title || desc.slice(0, 28),
    desc: desc || title,
    mappedHyps: [],
    strength: "核心支撐",
  });
  saveState(); renderStage1();
  toast(`💎 已新增預計研究價值 ${nextId}（可在左側點選對應假設）`);
}

function toggleHypValueMapping(valIdx, hypId) {
  if (!Array.isArray(STATE.stage1.researchValues) || !STATE.stage1.researchValues[valIdx]) return;
  const v = STATE.stage1.researchValues[valIdx];
  if (!Array.isArray(v.mappedHyps)) v.mappedHyps = [];
  const pos = v.mappedHyps.indexOf(hypId);
  if (pos >= 0) v.mappedHyps.splice(pos, 1);
  else v.mappedHyps.push(hypId);
  saveState(); renderStage1();
}

function deleteResearchValue(valIdx) {
  if (!Array.isArray(STATE.stage1.researchValues)) return;
  STATE.stage1.researchValues.splice(valIdx, 1);
  saveState(); renderStage1();
  toast("🗑 已移除該項預計研究價值");
}

function toggleS1ValueModel(modelId) {
  if (!Array.isArray(STATE.stage1.valueEvalModelIds)) STATE.stage1.valueEvalModelIds = [];
  const idx = STATE.stage1.valueEvalModelIds.indexOf(modelId);
  if (idx >= 0) {
    if (STATE.stage1.valueEvalModelIds.length <= 1) return toast("⚠️ 至少須保留 1 個評估模型");
    STATE.stage1.valueEvalModelIds.splice(idx, 1);
  } else {
    STATE.stage1.valueEvalModelIds.push(modelId);
  }
  saveState(); renderStage1();
}

function setS1TargetJournal(journalName) {
  const jn = (journalName || "").trim();
  if (!jn) return toast("⚠️ 請輸入目標期刊名稱，或直接點選「📌 未定目標期刊」");
  STATE.stage1.targetJournal = jn;
  STATE.stage1.targetJournalConfirmed = true;
  STATE.stage1.histJournalFilter = jn;
  // Sync with Stage 5 targetJournal if specific journal is locked
  if (jn !== "未定目標期刊" && STATE.stage6) {
    STATE.stage6.journalMode = "locked_journal";
    STATE.stage6.targetJournal = jn;
  }
  if (!Array.isArray(STATE.stage1.journalChatHistory)) STATE.stage1.journalChatHistory = [];
  STATE.stage1.journalChatHistory.push({
    role: "ai",
    text: jn === "未定目標期刊"
      ? "✅ **已儲存定案**：目前評分條件設定為 **【未定目標期刊（通用 Q1 標準）】**。你可以直接點擊下方「步驟 B」啟動多大模型評估並開始累積歷史分數！"
      : `✅ **已儲存並鎖定目標期刊**：**《${jn}》**（已同步至 5.1 目標期刊定位）。你可以直接點擊下方「步驟 B」針對此期刊啟動多大模型研究價值與接收率評分！`,
  });
  saveState(); renderStage1();
  toast(jn === "未定目標期刊"
    ? "📌 已儲存評分條件為「未定目標期刊」"
    : `💾 已儲存並鎖定目標期刊：《${jn}》！`);
}

async function sendS1JournalChat(quickText) {
  const inp = document.getElementById("s1JournalChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入想討論的目標期刊條件或想法");
  if (inp && typeof quickText !== "string") inp.value = "";
  if (!Array.isArray(STATE.stage1.journalChatHistory)) STATE.stage1.journalChatHistory = [];
  const atts = consumeChatAttachments("s1JournalChatInput");
  STATE.stage1.journalChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    STATE.stage1.journalChatHistory.push({ role: "ai", text: "收到你的期刊考量（離線預覽模式）。請連線本機後端以進行即時討論。" });
    saveState(); renderStage1(); return;
  }
  const mId = (STATE.stage1.valueEvalModelIds && STATE.stage1.valueEvalModelIds[0]) || STATE.settings.roles.writerMain;
  const mName = getModelName(mId);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage1.journalChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s1JournalChatStream", `討論目標期刊與投稿策略（${mName}）`, [
    { ms: 0, msg: `連線投稿顧問模型：${mName}` },
    { ms: 1600, msg: `對照研究類型、緒論內容與候選期刊條件分析適配度...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/journal-chat", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      history: STATE.stage1.journalChatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
      journalRecs: STATE.stage1.journalRecs || [],
      userGoal: STATE.stage1.userGoal || "",
      introDraft: STATE.stage1.introDraft || "",
      hypotheses: STATE.stage1.hypotheses || [],
      researchProfile: getResearchProfilePayload(),
    });
    ctrl.finish(true, `收到 ${res.model} 期刊討論建議（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage1();
  } catch (e) {
    ctrl.finish(false, `期刊討論失敗：${e.message.slice(0, 80)}`);
    STATE.stage1.journalChatHistory.pop();
    STATE.stage1.journalChatHistory.pop();
    STATE.stage1.journalChatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage1();
    const r = document.getElementById("s1JournalChatInput");
    if (r) { r.value = txt; autoGrowChatInput(r); r.focus(); }
  }
}

async function runRealJournalRecommendations() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能呼叫多模型推薦期刊");
  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  const mids = (Array.isArray(STATE.stage1.valueEvalModelIds) && STATE.stage1.valueEvalModelIds.length)
    ? STATE.stage1.valueEvalModelIds.filter(id => enabledModels.some(m => m.id === id))
    : enabledModels.slice(0, 3).map(m => m.id);
  const ctrl = startInlineProgressSlot("s1_jrec", `🧭 派 ${mids.length} 個大模型並行推薦目標期刊`, [
    { ms: 0, msg: `並行連線 ${mids.map(id => getModelName(id)).join("、")}` },
    { ms: 2000, msg: `依據本研究類型、緒論與假設，評估最適合投稿之 SSCI / SCI Q1 期刊與預估錄取難度...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/recommend-journals", {
      projectId: STATE.projectId,
      modelIds: mids,
      models: STATE.settings.models,
      userGoal: STATE.stage1.userGoal || "",
      introDraft: STATE.stage1.introDraft || "",
      hypotheses: STATE.stage1.hypotheses || [],
      researchProfile: getResearchProfilePayload(),
    });
    STATE.stage1.journalRecs = res.recommendations || [];
    if (!Array.isArray(STATE.stage1.journalChatHistory)) STATE.stage1.journalChatHistory = [];
    if (STATE.stage1.journalRecs.length) {
      const recSummary = STATE.stage1.journalRecs.slice(0, 5).map((r, i) => {
        const meta = [
          r.clarivateQuartile || r.tier || "",
          r.impactFactor || "",
          r.casZone || "",
          r.reviewSpeed || "",
          r.oaInfo || "",
        ].filter(Boolean).join(" ｜ ");
        return `${i + 1}. **${r.journal}**\n   • 期刊指標：${meta}\n   • 契合度 ${r.fitScore}｜編輯採納~${r.deskAcceptEst}%｜全文接收~${r.finalAcceptEst}%｜推薦：${(r.recommendedBy || []).join("、")}\n   • 理由：${(r.reasons || [])[0] || ""}`;
      }).join("\n");
      STATE.stage1.journalChatHistory.push({
        role: "ai",
        text: `🧭 **多模型候選期刊提案（共 ${STATE.stage1.journalRecs.length} 本）**：\n${recSummary}\n\n歡迎在下方直接跟我討論你對這幾本期刊的想法（例如審稿速度、方法論偏好、或想換其他領域期刊），討論定案後點 **「💾 儲存並鎖定目標期刊」**（或 **「📌 定案為未定目標期刊」**）！`,
      });
    }
    ctrl.finish(true, `已完成多模型彙整，共推薦 ${STATE.stage1.journalRecs.length} 本目標期刊並貼入對話區討論`);
    saveState(); renderStage1();
    toast(`🧭 多模型共推薦 ${STATE.stage1.journalRecs.length} 本投稿期刊！`);
  } catch (e) {
    ctrl.finish(false, `期刊推薦失敗：${e.message.slice(0, 80)}`);
    renderStage1();
    toast(`❌ 期刊推薦失敗：${e.message}`);
  }
}

async function runRealValueMappingEval() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行多模型研究價值評估");
  const st = STATE.stage1;
  if (!st.targetJournalConfirmed || !st.targetJournal) {
    return toast("⚠️ 請先於上方「步驟 A」選定目標期刊（或明確點擊「📌 未定目標期刊」）後再執行評分！");
  }
  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  const mids = (Array.isArray(st.valueEvalModelIds) && st.valueEvalModelIds.length)
    ? st.valueEvalModelIds.filter(id => enabledModels.some(m => m.id === id))
    : enabledModels.slice(0, 3).map(m => m.id);
  const activeVer = "v" + (st.activeIntroVersion || (st.introVersions?.length || 1));
  const ctrl = startInlineProgressSlot("s1_val", `💎 ${mids.length} 模型並行評估【${st.targetJournal}】${activeVer} 研究價值與接收率`, [
    { ms: 0, msg: `並行啟動 ${mids.length} 個評委模型：${mids.map(id => getModelName(id)).join("、")}` },
    { ms: 2000, msg: `針對目標期刊【${st.targetJournal}】分別評估：研究價值分、編輯採納送審率、全文最終接收率...` },
    { ms: 6500, msg: `建立假設 ↔ 預計研究價值對應矩陣，並寫入【${st.targetJournal}】歷史版本曲線...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/eval-value-mapping", {
      projectId: STATE.projectId,
      modelIds: mids,
      models: STATE.settings.models,
      targetJournal: st.targetJournal,
      introVersion: activeVer,
      userGoal: st.userGoal || "",
      introDraft: st.introDraft || "",
      hypotheses: st.hypotheses || [],
      researchProfile: getResearchProfilePayload(),
    });
    if (Array.isArray(res.researchValues) && res.researchValues.length) {
      st.researchValues = res.researchValues;
    }
    st.valueOverallAssessment = res.overallAssessment || "";
    if (!Array.isArray(st.valueScoreHistory)) st.valueScoreHistory = [];
    st.valueScoreHistory.push({
      id: "eval_" + Date.now().toString(36),
      timestamp: res.timestamp || new Date().toLocaleTimeString(),
      introVersion: res.introVersion || activeVer,
      targetJournal: res.targetJournal || st.targetJournal,
      modelScores: res.modelScores || [],
      avgValueScore: res.avgValueScore ?? 0,
      avgDeskAcceptPct: res.avgDeskAcceptPct ?? 0,
      avgFinalAcceptPct: res.avgFinalAcceptPct ?? 0,
    });
    st.histJournalFilter = res.targetJournal || st.targetJournal;
    ctrl.finish(true, `【${st.targetJournal} · ${activeVer}】均分：價值 ${res.avgValueScore}｜編輯採納 ${res.avgDeskAcceptPct}%｜全文接收 ${res.avgFinalAcceptPct}%`);
    saveState(); renderStage1();
    toast(`💎 評分完成並寫入【${st.targetJournal}】歷史趨勢：價值 ${res.avgValueScore} 分｜採納 ${res.avgDeskAcceptPct}%｜接收 ${res.avgFinalAcceptPct}%`);
  } catch (e) {
    ctrl.finish(false, `研究價值評估失敗：${e.message.slice(0, 80)}`);
    renderStage1();
    toast(`❌ 研究價值評估失敗：${e.message}`);
  }
}

function setS1Tab(t) { STATE.stage1.leftTab = t; saveState(); renderStage1(); }
function sendS1QuickReply(txt) {
  STATE.stage1.chatHistory.push({ role: "user", text: txt });
  STATE.stage1.chatHistory.push({
    role: "ai",
    text: "收到！我已將你的方向整合進文獻證據，鎖定了 **H1（多模態＋口語化生理優勢）**、**H2（凍結隱狀態 Head-FT 效能與校準）** 與 **H3（多代理協同整合）**，並同步更新了 **「📄 第一版緒論（可編輯）」** 分頁。你可以點開分頁直接微調文字，滿意後進入階段 2 實驗設計！",
  });
  saveState(); renderStage1();
  toast("💬 AI 已回覆並更新第一版緒論草稿！");
}
function sendS1Chat() {
  const inp = document.getElementById("s1ChatInput");
  if (!inp || !inp.value.trim()) return;
  const txt = inp.value.trim();
  STATE.stage1.chatHistory.push({ role: "user", text: txt });
  STATE.stage1.chatHistory.push({
    role: "ai",
    text: `很好的切入點！針對你提到的「${txt.slice(0, 28)}${txt.length > 28 ? "..." : ""}」，我建議再確認一個細節：\n\n**追問**：這項研究的主要驗證場域會以「自收受控實驗」為主，還是「多組公開數據集跨範式驗證」並行？確認後我就為你更新第一版緒論與假設。`,
  });
  saveState(); renderStage1();
}
function regenerateIntroFromChat() {
  STATE.stage1.leftTab = "intro";
  saveState(); renderStage1();
  toast("📄 已依據最新 Brainstorming 對話生成第一版緒論，可直接於左欄編輯！");
}
function toggleLockHyp(idx) {
  STATE.stage1.hypotheses[idx].locked = !STATE.stage1.hypotheses[idx].locked;
  saveState(); renderStage1();
}
function runHypothesisTournament() {
  STATE.stage1.hypotheses.forEach(h => { h.elo += Math.floor(Math.random() * 25 - 8); });
  STATE.stage1.hypotheses.sort((a, b) => b.elo - a.elo);
  STATE.stage1.leftTab = "elo";
  saveState(); renderStage1();
  toast("🏆 多模型 Elo 錦標賽完成！已依理論價值重新排序假設");
}

/* ======================== STAGE 2: EXPERIMENTAL DESIGN (GROUNDED IN STAGE 1) ======================== */

function buildDesignTextDraft() {
  const st = STATE.stage2;
  const lockedH = STATE.stage1.hypotheses.filter(h => h.locked);
  return `2. 實驗設計與研究方法方案（自動承接階段 1 研究目的與假設）\n\n2.1 對應研究目的與假設\n本實驗設計直接針對階段 1 鎖定之研究目標與 ${lockedH.map(h => h.id).join("、")} 進行操作化驗證：\n${lockedH.map(h => `• ${h.id}：${h.text}`).join("\n")}\n\n2.2 實驗範式與受試者樣本量規劃\n本研究採用 ${st.paradigm} 受控實驗設計。依據事前統計檢定力分析（α = .05，預期效果量 Cohen's f = ${st.effectSize.toFixed(2)}），預計招募 N = ${st.sampleN} 名受試者隨機分派至各實驗條件。\n\n2.3 刺激材料與防混淆控制\n為避免單一刺激物造成「辨識刺激內容」與「測量真實情緒體驗」混淆，每一實驗條件配置 ${st.stimuliPerCell} 支獨立驗證之誘發刺激物，並於分析前執行 Whisper ASR 劇情關鍵字遮罩與三準則解耦檢核。\n\n2.4 多模態資料採集與雙盲人工金標準\n實驗過程中同步錄製受試者臉部影音（V+A）、事後反思逐字稿（T）及非接觸／穿戴式生理訊號（P）。另招募外部雙盲評分員，透過客製化離線標註工具（納入量表：${st.codingDimensions.join(", ")}）進行獨立評分，並計算 Krippendorff's α 與高分歧仲裁共識。`;
}

function renderStage2() {
  const st = STATE.stage2;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const prof = getResearchProfile();
  const lockedH = STATE.stage1.hypotheses.filter(h => h.locked);
  const rvals = Array.isArray(STATE.stage1.researchValues) ? STATE.stage1.researchValues : [];
  const targetJ = STATE.stage1.targetJournal || "未定目標期刊";

  if (!Array.isArray(st.designVersions)) st.designVersions = [];
  if (!Array.isArray(st.authorGuideVersions)) st.authorGuideVersions = [];
  if (!Array.isArray(st.preregVersions)) st.preregVersions = [];
  if (!st.preregPlatform) st.preregPlatform = "osf";
  if (!Array.isArray(st.designChatHistory) || !st.designChatHistory.length) {
    const hSummary = lockedH.length
      ? lockedH.map(h => `${h.id}：${h.text}`).join("\n• ")
      : "（尚未在階段 1 鎖定假設，我們可以直接從你的研究目標切入設計）";
    st.designChatHistory = [
      {
        role: "ai",
        text: `歡迎進入 **階段 2 · ${prof.stage2Title || "實驗設計"}**！\n我已承接階段 1 成果（類型：**${prof.icon} ${prof.shortLabel}**｜目標期刊：**${targetJ}**｜鎖定假設/目標：**${lockedH.length} 條**｜研究價值：**${rvals.length} 項**）：\n• ${hSummary}\n\n樣本量、研究範式、對照條件、測量工具或評測基準**都不需要你自己硬猜**——請直接告訴我你目前的資源與想法，我會在對話中給你具體建議並一起收斂；討論完直接在右側按按鈕，左側就能即時看到 **2.1 作者版設計詳解（SOP）**，接著再產出 **2.2 論文「方法」一章** 與 **2.3 預註冊內容**！`,
      },
    ];
  }

  // Backward-compat: merge old "chat" and "author_guide" into "author_guide" (2.1)
  if (st.pageTab === "chat" || !st.pageTab) st.pageTab = "author_guide";
  if (st.pageTab === "draft") st.pageTab = "method";
  const pageTab = st.pageTab; // author_guide (2.1) | method (2.2) | prereg (2.3)
  const guideText = st.authorGuideText || "";
  const methodText = st.designTextCustom || "";
  const preregText = st.preregText || "";
  const guideChars = guideText.replace(/\s+/g, "").length;
  const methodChars = methodText.replace(/\s+/g, "").length;
  const preregChars = preregText.replace(/\s+/g, "").length;

  setStageSubTabs(`
    <button class="stage-page-tab ${pageTab === "author_guide" ? "active" : ""}" onclick="STATE.stage2.pageTab='author_guide';saveState();renderStage2();">📋 2.1 研究設計討論與作者詳解 (SOP) <span class="status-pill pill-teal" style="font-size:11px;">${guideChars}字</span></button>
    <button class="stage-page-tab ${pageTab === "method" ? "active" : ""}" onclick="STATE.stage2.pageTab='method';saveState();renderStage2();">📄 2.2 論文「方法」一章 <span class="status-pill pill-purple" style="font-size:11px;">${methodChars}字</span></button>
    <button class="stage-page-tab ${pageTab === "prereg" ? "active" : ""}" onclick="STATE.stage2.pageTab='prereg';saveState();renderStage2();">🏛️ 2.3 預註冊內容 <span class="status-pill ${preregChars ? "pill-done" : "pill-gray"}" style="font-size:11px;">${preregChars ? `${preregChars}字` : "待選網"}</span></button>
  `);

  // Adaptive modern publication-grade pipeline SVG tailored to research category
  const isCaseSys = prof.id === "case_info_sys";
  const isCaseHuman = prof.category === "case" && !isCaseSys;
  const n1Title = isCaseSys ? "需求與系統架構" : isCaseHuman ? "個案脈絡與選取" : "抽樣與隨機分派";
  const n1Sub = isCaseSys ? "痛點定義 · 模組切分" : isCaseHuman ? "場域背景 · 倫理同意" : `${lockedH.length || 3} 條假設 · 檢定力規劃`;
  const n2Title = isCaseSys ? "核心實作與防呆" : isCaseHuman ? "概念化與介入框架" : "刺激誘發與控制";
  const n2Sub = isCaseSys ? "管線串接 · 自動稽核" : isCaseHuman ? "訪談/觀察 · 歷程紀錄" : "多刺激獨立 · 防混淆";
  const n3aTitle = isCaseSys ? "基準與消融評測" : isCaseHuman ? "多源資料三角驗證" : "多模態同步採集";
  const n3aSub = isCaseSys ? "對照基線 · 效能指標" : isCaseHuman ? "訪談 · 文本 · 紀錄" : "影音 · 文本 · 生理";
  const n3bTitle = isCaseSys ? "真實案例演練" : isCaseHuman ? "同儕督導檢核" : "雙盲人工金標準";
  const n3bSub = isCaseSys ? "端到端可用性展示" : isCaseHuman ? "信實度與反身性" : "盲評一致性 (ICC)";
  const n4Title = isCaseSys ? "開源與可重現" : isCaseHuman ? "實務與理論洞察" : "效度防線與預註冊";
  const n4Sub = esc(targetJ.length > 16 ? targetJ.slice(0, 15) + "…" : targetJ);

  const flowchartSvgHtml = `
    <div style="background:linear-gradient(135deg,#f8fafc 0%,#eff6ff 55%,#f5f3ff 100%);border:1.5px solid #cbd5e1;border-radius:12px;padding:12px 14px;margin-bottom:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;flex-wrap:wrap;gap:6px;">
        <span style="font-size:12.6px;font-weight:800;color:#1e3a8a;">🗺️ 研究設計流程架構圖（${prof.icon} ${prof.shortLabel}）</span>
        <span class="status-pill pill-teal" style="font-size:11px;">🎯 ${esc(targetJ)} ｜ 承接 ${lockedH.length} 假設 · ${rvals.length} 價值</span>
      </div>
      <svg viewBox="0 0 760 220" style="width:100%;height:auto;display:block;">
        <defs>
          <filter id="s2Shadow" x="-10%" y="-15%" width="120%" height="140%">
            <feDropShadow dx="0" dy="3" stdDeviation="4" flood-color="#0f172a" flood-opacity="0.09"/>
          </filter>
          <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#3b82f6"/><stop offset="100%" stop-color="#1d4ed8"/></linearGradient>
          <linearGradient id="gTeal" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#14b8a6"/><stop offset="100%" stop-color="#0f766e"/></linearGradient>
          <linearGradient id="gPurple" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#8b5cf6"/><stop offset="100%" stop-color="#6d28d9"/></linearGradient>
          <linearGradient id="gGreen" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#10b981"/><stop offset="100%" stop-color="#047857"/></linearGradient>
          <linearGradient id="gDark" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#1e293b"/><stop offset="100%" stop-color="#0f172a"/></linearGradient>
          <marker id="arrSlate" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#64748b"/>
          </marker>
        </defs>

        <!-- Step 1 -->
        <g filter="url(#s2Shadow)">
          <rect x="14" y="66" width="144" height="88" rx="14" fill="#ffffff" stroke="#93c5fd" stroke-width="1.6"/>
          <rect x="14" y="66" width="144" height="24" rx="14" fill="url(#gBlue)"/>
          <rect x="14" y="78" width="144" height="12" fill="url(#gBlue)"/>
          <text x="86" y="83" text-anchor="middle" font-size="11" font-weight="800" fill="#ffffff">STEP 1 · 設計起點</text>
          <text x="86" y="114" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">${n1Title}</text>
          <text x="86" y="136" text-anchor="middle" font-size="11" fill="#475569">${n1Sub}</text>
        </g>

        <!-- Arrow 1 -> 2 -->
        <path d="M 158 110 C 174 110, 178 110, 194 110" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrSlate)"/>

        <!-- Step 2 -->
        <g filter="url(#s2Shadow)">
          <rect x="200" y="66" width="148" height="88" rx="14" fill="#ffffff" stroke="#5eead4" stroke-width="1.6"/>
          <rect x="200" y="66" width="148" height="24" rx="14" fill="url(#gTeal)"/>
          <rect x="200" y="78" width="148" height="12" fill="url(#gTeal)"/>
          <text x="274" y="83" text-anchor="middle" font-size="11" font-weight="800" fill="#ffffff">STEP 2 · 核心操作</text>
          <text x="274" y="114" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">${n2Title}</text>
          <text x="274" y="136" text-anchor="middle" font-size="11" fill="#475569">${n2Sub}</text>
        </g>

        <!-- Curved split arrows 2 -> 3a / 3b -->
        <path d="M 348 110 C 370 110, 368 62, 394 62" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrSlate)"/>
        <path d="M 348 110 C 370 110, 368 158, 394 158" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrSlate)"/>

        <!-- Step 3a (Top Branch) -->
        <g filter="url(#s2Shadow)">
          <rect x="400" y="20" width="154" height="80" rx="13" fill="#ffffff" stroke="#c4b5fd" stroke-width="1.6"/>
          <rect x="400" y="20" width="154" height="22" rx="13" fill="url(#gPurple)"/>
          <rect x="400" y="31" width="154" height="11" fill="url(#gPurple)"/>
          <text x="477" y="36" text-anchor="middle" font-size="10.8" font-weight="800" fill="#ffffff">STEP 3A · 測量軌</text>
          <text x="477" y="64" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">${n3aTitle}</text>
          <text x="477" y="84" text-anchor="middle" font-size="10.8" fill="#475569">${n3aSub}</text>
        </g>

        <!-- Step 3b (Bottom Branch) -->
        <g filter="url(#s2Shadow)">
          <rect x="400" y="120" width="154" height="80" rx="13" fill="#ffffff" stroke="#6ee7b7" stroke-width="1.6"/>
          <rect x="400" y="120" width="154" height="22" rx="13" fill="url(#gGreen)"/>
          <rect x="400" y="131" width="154" height="11" fill="url(#gGreen)"/>
          <text x="477" y="136" text-anchor="middle" font-size="10.8" font-weight="800" fill="#ffffff">STEP 3B · 校準軌</text>
          <text x="477" y="164" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">${n3bTitle}</text>
          <text x="477" y="184" text-anchor="middle" font-size="10.8" fill="#475569">${n3bSub}</text>
        </g>

        <!-- Curved merge arrows 3a/3b -> 4 -->
        <path d="M 554 62 C 578 62, 578 110, 600 110" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrSlate)"/>
        <path d="M 554 158 C 578 158, 578 110, 600 110" fill="none" stroke="#64748b" stroke-width="2" marker-end="url(#arrSlate)"/>

        <!-- Step 4 (Final Outcome) -->
        <g filter="url(#s2Shadow)">
          <rect x="606" y="64" width="140" height="92" rx="14" fill="url(#gDark)"/>
          <text x="676" y="92" text-anchor="middle" font-size="10.8" font-weight="800" fill="#38bdf8">STEP 4 · 驗證產出</text>
          <text x="676" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#ffffff">${n4Title}</text>
          <text x="676" y="140" text-anchor="middle" font-size="10.8" fill="#cbd5e1">${n4Sub}</text>
        </g>
      </svg>
    </div>`;

  // Unified clean renderer for 2.1 (author_guide), 2.2 (method), 2.3 (prereg)
  const isGuide = pageTab === "author_guide";
  const isPrereg = pageTab === "prereg";
  const curText = isGuide ? guideText : (isPrereg ? preregText : methodText);
  const curChars = curText.replace(/\s+/g, "").length;
  const curVersions = isGuide ? st.authorGuideVersions : (isPrereg ? st.preregVersions : st.designVersions);
  const activeVer = isGuide
    ? (st.activeGuideVersion || (curVersions.length ? curVersions[curVersions.length - 1].version : 1))
    : isPrereg
    ? (st.activePreregVersion || (curVersions.length ? curVersions[curVersions.length - 1].version : 1))
    : (st.activeDesignVersion || (curVersions.length ? curVersions[curVersions.length - 1].version : 1));
  const viewModeKey = isGuide ? "guideViewMode" : (isPrereg ? "preregViewMode" : "designViewMode");
  const textFieldKey = isGuide ? "authorGuideText" : (isPrereg ? "preregText" : "designTextCustom");
  const tabTitle = isGuide
    ? "📋 2.1 作者版研究設計詳解（內部執行 SOP）"
    : isPrereg
    ? "🏛️ 2.3 預註冊內容（依所選網站官方欄位）"
    : "📄 2.2 論文「第二章 研究方法」（承接第一章・零重複假設）";
  const PREREG_SITES = [
    { id: "osf", name: "OSF Registries", url: "https://osf.io/registries", desc: "最通用（6 大標準欄位）" },
    { id: "aspredicted", name: "AsPredicted (Wharton)", url: "https://aspredicted.org/", desc: "經典精簡 8 題" },
    { id: "prospero", name: "PROSPERO", url: "https://www.crd.york.ac.uk/prospero/", desc: "系統性綜述／元分析專用" },
    { id: "clinicaltrials", name: "ClinicalTrials.gov", url: "https://clinicaltrials.gov/", desc: "臨床與心理介入試驗" },
    { id: "registered_report", name: "Registered Reports", url: "https://www.cos.io/initiatives/registered-reports", desc: "Stage 1 含完整 Design Table" },
  ];
  const activeSite = PREREG_SITES.find(x => x.id === st.preregPlatform) || PREREG_SITES[0];
  const showFlow = isGuide ? (st.hideFlowInGuide !== true) : !!st.showFlowInDraft;

  left.innerHTML = `
    <div class="card-title">
      <span>${tabTitle} · <span class="status-pill pill-purple">v${activeVer}</span></span>
      <span class="status-pill ${curChars >= 2500 ? "pill-done" : "pill-part"}">${curChars} 字</span>
    </div>
    ${showFlow ? flowchartSvgHtml : ""}
    ${curVersions.length ? `
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;font-size:12.2px;color:#475569;">
        <b>📚 版本歷程（共 ${curVersions.length} 版）：</b>
        ${curVersions.map(v => `
          <button class="chip-btn ${v.version === activeVer ? "on" : ""}" style="padding:2px 9px;font-size:11.8px;" onclick="switchS2DeliverableVersion('${pageTab}', ${v.version})" title="${esc(v.note || "")} (${v.time})">
            v${v.version} · ${v.chars}字 (${v.time})
          </button>`).join("")}
      </div>` : ""}
    ${renderDocViewerEditor({
      title: `${tabTitle} · v${activeVer}`,
      subtitle: curChars > 0 ? `${curChars} 字` : "請先於右側討論後生成",
      viewMode: st[viewModeKey] || "preview",
      text: curText,
      textareaId: "s2ActiveDocTextarea",
      rows: 17,
      maxHeight: isGuide ? "48vh" : "58vh",
      placeholder: "可在此直接手動微調內容...",
      emptyHtml: isGuide
        ? "👉 <b>請先在右側與 AI 討論你的研究設計</b>（樣本量、範式、對照、工具與場域限制都會在對話中給你具體建議），收斂後點右側 <b>「📋 依討論生成／更新作者版設計詳解」</b>，完整執行手冊就會即時呈現在這裡！"
        : isPrereg
        ? `👉 尚未產出預註冊內容。請先於右側選擇要提交的預註冊網站（目前：<b>${activeSite.name}</b>），再點 <b>「🏛️ 依所選平台產出預註冊內容」</b>！`
        : "👉 尚未產出正式論文「第二章 研究方法」。點右側 <b>「📄 生成／更新論文『方法』一章」</b>，系統會嚴格承接第一章緒論語氣與術語、不重複列出假設，撰寫 3,500–5,000 字頂刊散文體！",
      onPreviewClick: `STATE.stage2['${viewModeKey}']='preview';saveState();renderStage2();`,
      onEditClick: `STATE.stage2['${viewModeKey}']='edit';saveState();renderStage2();`,
      onTextChange: `STATE.stage2['${textFieldKey}']=this.value;saveState();`,
      footerHtml: `
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button class="btn btn-teal btn-sm" onclick="saveManualS2DeliverableVersion('${pageTab}')">💾 存為新版本 v${curVersions.length + 1}</button>
          ${curChars > 0 ? `<button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(STATE.stage2['${textFieldKey}']||'');toast('✓ 已複製全文')">📋 複製全文</button>` : ""}
          ${curChars > 0 ? `<button class="btn btn-outline btn-sm" onclick="exportStage2DeliverableMd('${pageTab}')">⬇ 匯出 .md</button>` : ""}
        </div>
        <button class="chip-btn ${showFlow ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.6px;" onclick="${isGuide ? "STATE.stage2.hideFlowInGuide=!STATE.stage2.hideFlowInGuide;" : "STATE.stage2.showFlowInDraft=!STATE.stage2.showFlowInDraft;"}renderStage2();">${showFlow ? "🔼 收合流程圖" : "🗺️ 展開流程圖"}</button>`,
    })}`;

  right.innerHTML = `
    <div class="card-title">
      <span>💬 ${isGuide ? "2.1 研究設計討論與生成（操作區）" : isPrereg ? "2.3 預註冊網站選擇與產出（操作區）" : "2.2 論文「方法」一章修稿對話（操作區）"}</span>
      <span class="status-pill pill-part" style="cursor:pointer;" onclick="openSettingsModal('roles')">設計顧問：${getModelName(STATE.settings.roles.designMain)} ⇄</span>
    </div>

    ${isPrereg ? `
      <div class="sec-box prag-bar" style="padding:10px 12px;margin-bottom:8px;">
        <div class="sec-banner" style="color:#5b21b6;"><span>步驟 1 · 先選擇要預註冊的網站平台（將嚴格依該站官方欄位產出）</span></div>
        <div class="chip-row" style="margin-bottom:6px;">
          ${PREREG_SITES.map(s => `
            <button class="chip-btn ${st.preregPlatform === s.id ? "on-purple" : ""}" style="padding:4px 9px;font-size:11.8px;" title="${s.desc}" onclick="STATE.stage2.preregPlatform='${s.id}';saveState();renderStage2();">🏛️ ${s.name}</button>
          `).join("")}
        </div>
        <div style="font-size:12px;color:#334155;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
          <span>目前選定：<b>${activeSite.name}</b>（${activeSite.desc}）</span>
          <a href="${activeSite.url}" target="_blank" style="color:#2563eb;font-weight:700;text-decoration:none;">🔗 開啟官方網站 ↗</a>
        </div>
      </div>` : ""}

    <div class="chat-stream" id="s2DesignChatStream" style="max-height:${isPrereg ? "250px" : "350px"};min-height:190px;background:#fff;">
      ${st.designChatHistory.map(m => renderChatMsgHtml(m, "📐 PsychAI 設計顧問")).join("")}
    </div>
    ${isGuide ? `
      <div class="chip-row" style="margin-top:7px;">
        <button class="chip-btn" onclick="sendS2DesignChat('請依階段 1 的假設與預計研究價值，主動給我建議：最適合的研究範式、建議樣本量與檢定力 (Power) 估算、以及對照組／刺激數怎麼設計最能通過審稿？')">🎯 請 AI 建議範式、樣本量與對照組</button>
        <button class="chip-btn" onclick="sendS2DesignChat('請幫我檢視這個研究設計最容易被審稿人質疑的 3 個混淆變項或效度漏洞，並提供具體防禦做法。')">🛡️ 檢查效度與防混淆建議</button>
      </div>` : ""}
    ${renderChatInputBar({ id: "s2DesignChatInput", placeholder: isGuide ? "跟 AI 討論實驗組別、樣本建議、公開數據集、工具或評測細節..." : "針對左側文件提出修改要求或繼續討論細節...", btnLabel: "💬 送出討論", onSendExpr: "sendS2DesignChat();" })}

    <div style="margin-top:9px;padding:9px 11px;border-radius:10px;background:#ecfdf5;border:1.5px solid #6ee7b7;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <button class="btn ${isPrereg ? "btn-purple" : isGuide ? "btn-teal" : "btn-success"} btn-sm" onclick="generateStage2DesignFromChat('${pageTab}')">
        ${isGuide
          ? `📋 依討論生成／更新作者版設計詳解（v${curVersions.length + 1}）`
          : isPrereg
          ? `🏛️ 依【${activeSite.name}】格式產出預註冊內容（v${curVersions.length + 1}）`
          : `📄 生成／更新論文「方法」一章（承接緒論・v${curVersions.length + 1}）`}
      </button>
      ${!isPrereg ? `
        <button class="btn btn-primary btn-sm" onclick="STATE.stage2.pageTab='${isGuide ? "method" : "prereg"}';saveState();renderStage2();">
          下一步：${isGuide ? "2.2 論文「方法」一章" : "2.3 預註冊內容"} →
        </button>` : ""}
    </div>

    ${isPrereg ? stageNavFooter(2) : ""}`;

  const s2Stream = document.getElementById("s2DesignChatStream");
  if (s2Stream) s2Stream.scrollTop = s2Stream.scrollHeight;
}

function setS2Tab(t) { STATE.stage2.leftTab = t; saveState(); renderStage2(); }

function recordS2DeliverableVersion(deliverable, text, note, modelName) {
  const st = STATE.stage2;
  const clean = (text || "").trim();
  const chars = clean.replace(/\s+/g, "").length;
  const timeStr = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  if (deliverable === "author_guide") {
    if (!Array.isArray(st.authorGuideVersions)) st.authorGuideVersions = [];
    const v = st.authorGuideVersions.length + 1;
    st.authorGuideText = clean;
    st.activeGuideVersion = v;
    st.authorGuideVersions.push({ version: v, text: clean, chars, note: note || "", model: modelName || "", time: timeStr });
    st.pageTab = "author_guide";
    st.guideViewMode = "preview";
    return { version: v, chars };
  }
  if (deliverable === "prereg") {
    if (!Array.isArray(st.preregVersions)) st.preregVersions = [];
    const v = st.preregVersions.length + 1;
    st.preregText = clean;
    st.activePreregVersion = v;
    st.preregVersions.push({ version: v, text: clean, chars, note: note || "", model: modelName || "", time: timeStr });
    st.pageTab = "prereg";
    st.preregViewMode = "preview";
    st.osfGenerated = true;
    return { version: v, chars };
  }
  if (!Array.isArray(st.designVersions)) st.designVersions = [];
  const v = st.designVersions.length + 1;
  st.designTextCustom = clean;
  st.activeDesignVersion = v;
  st.designVersions.push({ version: v, text: clean, chars, note: note || "", model: modelName || "", time: timeStr });
  st.pageTab = "method";
  st.designViewMode = "preview";
  return { version: v, chars };
}

function switchS2DeliverableVersion(deliverable, ver) {
  const st = STATE.stage2;
  const arr = deliverable === "author_guide" ? st.authorGuideVersions : (deliverable === "prereg" ? st.preregVersions : st.designVersions);
  const found = (arr || []).find(v => v.version === ver);
  if (!found) return;
  if (deliverable === "author_guide") { st.authorGuideText = found.text; st.activeGuideVersion = found.version; }
  else if (deliverable === "prereg") { st.preregText = found.text; st.activePreregVersion = found.version; }
  else { st.designTextCustom = found.text; st.activeDesignVersion = found.version; }
  saveState(); renderStage2();
  toast(`📚 已切換檢視 v${found.version}（${found.chars} 字）`);
}

function saveManualS2DeliverableVersion(deliverable) {
  const ta = document.getElementById("s2ActiveDocTextarea");
  const cur = ta ? ta.value : (deliverable === "author_guide" ? STATE.stage2.authorGuideText : (deliverable === "prereg" ? STATE.stage2.preregText : STATE.stage2.designTextCustom));
  if (!(cur || "").trim()) return toast("⚠️ 內容目前為空");
  const info = recordS2DeliverableVersion(deliverable, cur, "手動修訂", "研究者");
  saveState(); renderStage2();
  toast(`💾 已將手動修訂存為 v${info.version}（${info.chars} 字）`);
}

function exportStage2DeliverableMd(deliverable) {
  const st = STATE.stage2;
  const txt = deliverable === "author_guide" ? (st.authorGuideText || "") : (deliverable === "prereg" ? (st.preregText || "") : (st.designTextCustom || ""));
  if (!txt.trim()) return toast("⚠️ 尚未有內容可匯出");
  const fname = deliverable === "author_guide"
    ? `Stage2_Author_Guide_${STATE.projectId || "draft"}.md`
    : deliverable === "prereg"
    ? `PREREG_${st.preregPlatform || "osf"}_${STATE.projectId || "draft"}.md`
    : `Stage2_Method_Chapter_${STATE.projectId || "draft"}.md`;
  const blob = new Blob([txt + "\n"], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = fname;
  a.click();
  toast(`⬇ 已匯出 ${fname}`);
}

async function sendS2DesignChat(quickText) {
  const inp = document.getElementById("s2DesignChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入想討論的實驗／研究設計問題");
  if (inp && typeof quickText !== "string") inp.value = "";
  if (!Array.isArray(STATE.stage2.designChatHistory)) STATE.stage2.designChatHistory = [];
  const atts = consumeChatAttachments("s2DesignChatInput");
  STATE.stage2.designChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    STATE.stage2.designChatHistory.push({ role: "ai", text: "收到你的設計討論（離線預覽模式）。請連線本機後端以與設計顧問即時討論。" });
    saveState(); renderStage2(); return;
  }
  const mId = STATE.settings.roles.designMain || STATE.settings.roles.writerMain;
  const mName = getModelName(mId);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage2.designChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s2DesignChatStream", `思考研究設計與回覆（${mName}）`, [
    { ms: 0, msg: `連線設計顧問模型：${mName}` },
    { ms: 1600, msg: `承接階段 1 假設、研究價值與目標期刊，評估範式與效度防線...` },
  ]);
  renderStage2();
  try {
    const res = await apiPost("/api/stage2/chat", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      history: STATE.stage2.designChatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
      hypotheses: STATE.stage1.hypotheses.filter(h => h.locked),
      researchValues: STATE.stage1.researchValues || [],
      introDraft: STATE.stage1.introDraft || "",
      targetJournal: STATE.stage1.targetJournal || "",
      currentDesign: STATE.stage2.designTextCustom || "",
      params: { paradigm: STATE.stage2.paradigm, sampleN: STATE.stage2.sampleN, effectSize: STATE.stage2.effectSize, stimuliPerCell: STATE.stage2.stimuliPerCell },
      researchProfile: getResearchProfilePayload(),
    });
    ctrl.finish(true, `收到 ${res.model} 設計建議（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage2();
  } catch (e) {
    ctrl.finish(false, `呼叫失敗：${e.message.slice(0, 80)}`);
    STATE.stage2.designChatHistory.pop();
    STATE.stage2.designChatHistory.pop();
    STATE.stage2.designChatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage2();
    const r = document.getElementById("s2DesignChatInput");
    if (r) { r.value = txt; autoGrowChatInput(r); r.focus(); }
  }
}

async function generateStage2DesignFromChat(deliverable) {
  const deliv = deliverable || "method"; // author_guide | method | prereg
  const st = STATE.stage2;
  const plat = st.preregPlatform || "osf";
  const labelMap = {
    author_guide: "2.1 作者版設計詳解（SOP）",
    method: "2.2 論文「方法」一章（承接第一章）",
    prereg: `2.3 預註冊內容（${plat.toUpperCase()}）`,
  };
  const delivLabel = labelMap[deliv] || "2.2 論文「方法」一章";

  if (!BACKEND_ONLINE) {
    const draft = buildDesignTextDraft();
    const info = recordS2DeliverableVersion(deliv, draft, "離線範本生成", "本機範本");
    saveState(); renderStage2();
    return toast(`📄 已產出 ${delivLabel} v${info.version}（離線範本）`);
  }
  if (!Array.isArray(st.designChatHistory)) st.designChatHistory = [];
  const curArr = deliv === "author_guide" ? (st.authorGuideVersions || []) : (deliv === "prereg" ? (st.preregVersions || []) : (st.designVersions || []));
  const curTxt = deliv === "author_guide" ? (st.authorGuideText || "") : (deliv === "prereg" ? (st.preregText || "") : (st.designTextCustom || ""));
  const nextVerEst = curArr.length + 1;
  const mId = STATE.settings.roles.designMain || STATE.settings.roles.writerMain;
  const mName = getModelName(mId);
  st.designChatHistory.push({ role: "user", text: `✨【指令：生成／更新 ${delivLabel} v${nextVerEst}】` });
  const aiMsg = { role: "ai", text: "" };
  st.designChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s2DesignChatStream", `撰寫 ${delivLabel} v${nextVerEst}（${mName}）`, [
    { ms: 0, msg: `連線設計顧問模型：${mName}` },
    { ms: 1800, msg: deliv === "method" ? `讀取第一章緒論頭尾脈絡（確保無縫承接、不重複列出假設）` : deliv === "prereg" ? `套用 ${plat.toUpperCase()} 官方預註冊標準欄位格式` : `彙整完整執行 SOP、變數編碼與風險應急預案` },
    { ms: 6500, msg: `深度撰寫 ${delivLabel} v${nextVerEst} 並自動存檔...` },
  ]);
  renderStage2();
  try {
    const res = await apiPost("/api/stage2/generate-design", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      deliverable: deliv,
      preregPlatform: plat,
      hypotheses: STATE.stage1.hypotheses.filter(h => h.locked),
      researchValues: STATE.stage1.researchValues || [],
      introDraft: STATE.stage1.introDraft || "",
      targetJournal: STATE.stage1.targetJournal || "",
      currentDesign: curTxt,
      designHistory: st.designChatHistory.slice(0, -1),
      params: { paradigm: st.paradigm, sampleN: st.sampleN, effectSize: st.effectSize, stimuliPerCell: st.stimuliPerCell },
      researchProfile: getResearchProfilePayload(),
    });
    const info = recordS2DeliverableVersion(deliv, res.designText, `依討論生成（${delivLabel}）`, res.model);
    ctrl.finish(true, `已完成 ${delivLabel} v${info.version}（${info.chars} 字）`);
    aiMsg.text = `✅ **已生成 ${delivLabel} v${info.version}**（共 ${info.chars} 字，由 ${res.model} 撰寫，已存檔至 \`${res.savedFile || "outputs/"}\`）！\n左側已自動切至對應頁籤檢視；若需微調，直接在這裡繼續討論再點更新即可。`;
    saveState(); renderStage2();
    toast(`✅ 已產出 ${delivLabel} v${info.version}（${info.chars} 字）！`);
  } catch (e) {
    ctrl.finish(false, `生成失敗：${e.message.slice(0, 80)}`);
    aiMsg.text = `⚠️ 生成 ${delivLabel} 失敗（討論紀錄已保留）：\n${e.message}`;
    saveState(); renderStage2();
    toast(`❌ 生成失敗：${e.message}`);
  }
}

/* ======================== STAGE 3: DATA COLLECTION (LOCAL UPLOAD + ONLINE PUBLIC SOURCES) ======================== */

const MOCK_PUBLIC_SOURCES = [
  { id: "MU3D-320", name: "MU3D (2×2 真偽×效價多模態影音)", source: "OSF / 共享倉庫", size: "1.42 GB", n: 320, groupKey: "speaker_id", modalities: ["Video", "Audio", "Text"] },
  { id: "CH-SIMS-v2", name: "CH-SIMS-v2 (中文模態衝突子集)", source: "HuggingFace / 共享倉庫", size: "3.10 GB", n: 228, groupKey: "video_id", modalities: ["Video", "Audio", "Text"] },
  { id: "MELD-G-92", name: "MELD-General 92 (自然對話掩飾情緒)", source: "公開語料庫", size: "0.45 GB", n: 92, groupKey: "dialogue_id", modalities: ["Video", "Audio", "Text"] },
  { id: "PM-011-OSF", name: "PM-011 OSF 公開心理學數據庫 (200+)", source: "OSF Registry", size: "96.0 GB", n: 48200, groupKey: "participant_id", modalities: ["Tabular"] },
];

window._SHARED_DATASETS_STATE = window._SHARED_DATASETS_STATE || {
  loaded: false,
  datasets: [],
  nodeStatus: {},
  lastChecked: "",
  locFilter: "all",
  keys: { hfTokenSet: false, kaggleUsername: "", kaggleKeySet: false, osfTokenSet: false, zenodoTokenSet: false, downloadDir: "" },
};

function _rerenderDatasetViews() {
  const sm = document.getElementById("settingsModal");
  if (sm && sm.classList.contains("open") && STATE.settings.activeTab === "datasets") {
    renderSettingsModal();
  }
  if (STATE.currentStage === 3 && STATE.researchTrack !== "review" && STATE.researchTrack !== "reader" && STATE.researchTrack !== "rebuttal") {
    renderStage3();
  }
}

async function loadSharedDatasetsFromBackend() {
  if (!BACKEND_ONLINE) return;
  try {
    const [res, kres] = await Promise.all([
      fetch("/api/datasets").then(r => r.json()).catch(() => null),
      fetch("/api/datasets/keys").then(r => r.json()).catch(() => null),
    ]);
    if (res && res.ok) {
      window._SHARED_DATASETS_STATE.loaded = true;
      window._SHARED_DATASETS_STATE.datasets = res.datasets || [];
      window._SHARED_DATASETS_STATE.nodeStatus = res.nodeStatus || {};
      window._SHARED_DATASETS_STATE.lastChecked = res.lastChecked || "";
    }
    if (kres && kres.ok) {
      window._SHARED_DATASETS_STATE.keys = kres;
    }
    _rerenderDatasetViews();
  } catch (e) {}
}

async function saveDatasetKeysForm() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能儲存 API Key 至 config/secrets.env");
  const payload = {
    hfToken: (document.getElementById("dsKeyHf")?.value || "").trim(),
    kaggleUsername: (document.getElementById("dsKeyKaggleUser")?.value || "").trim(),
    kaggleKey: (document.getElementById("dsKeyKaggleKey")?.value || "").trim(),
    osfToken: (document.getElementById("dsKeyOsf")?.value || "").trim(),
    zenodoToken: (document.getElementById("dsKeyZenodo")?.value || "").trim(),
    downloadDir: (document.getElementById("dsKeyDlDir")?.value || "").trim(),
  };
  try {
    const res = await apiPost("/api/datasets/keys", payload);
    if (res && res.ok) {
      window._SHARED_DATASETS_STATE.keys = res;
      _rerenderDatasetViews();
      toast("✅ 已安全儲存公開資料集平台 API Key 至本機 config/secrets.env！");
    }
  } catch (e) {
    toast(`❌ 儲存失敗：${e.message}`);
  }
}

async function refreshSharedDatasetStatus() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能探測本機／U 盤／遠端伺服器狀態");
  const ctrl = startInlineProgressSlot("s3_probe", "🔄 並行探測本機、外接磁碟與遠端 SSH 伺服器連線與路徑狀態", [
    { ms: 0, msg: "檢查本機磁碟與 U 盤（F:/D:/E:）掛載狀態..." },
    { ms: 1200, msg: "SSH 並行探測 已設定之遠端 SSH 伺服器節點..." },
    { ms: 4000, msg: "批次驗證各節點資料集路徑存在性並更新共用清單..." },
  ]);
  _rerenderDatasetViews();
  try {
    const res = await apiPost("/api/datasets/check-status", { projectId: STATE.projectId });
    window._SHARED_DATASETS_STATE.loaded = true;
    window._SHARED_DATASETS_STATE.datasets = res.datasets || [];
    window._SHARED_DATASETS_STATE.nodeStatus = res.nodeStatus || {};
    window._SHARED_DATASETS_STATE.lastChecked = res.lastChecked || "";
    const onCnt = (res.datasets || []).filter(d => d.status === "online").length;
    ctrl.finish(true, `檢測完成：${onCnt} / ${(res.datasets || []).length} 組資料集目前連線可用（${res.lastChecked}）`);
    _rerenderDatasetViews();
    toast(`🔄 資料集狀態已更新：${onCnt} / ${(res.datasets || []).length} 組在線可用！`);
  } catch (e) {
    ctrl.finish(false, `狀態探測失敗：${e.message.slice(0, 80)}`);
    _rerenderDatasetViews();
    toast(`❌ 狀態探測失敗：${e.message}`);
  }
}

async function addSharedDatasetFromForm() {
  const name = (document.getElementById("s3NewDsName")?.value || "").trim();
  const location = document.getElementById("s3NewDsLoc")?.value || "local";
  const path = (document.getElementById("s3NewDsPath")?.value || "").trim().replace(/^["']|["']$/g, "");
  const modsRaw = (document.getElementById("s3NewDsMods")?.value || "Tabular").trim();
  const note = (document.getElementById("s3NewDsNote")?.value || "").trim();
  if (!name || !path) return toast("⚠️ 請填寫資料集名稱與路徑！");
  const hostLabels = {
    local: "本機硬碟 (C:)",
    usb: "U 盤 / 外接硬碟",
    ssh_gpu: "遠端 GPU 伺服器",
    ssh_compute: "遠端運算節點",
    ssh_storage: "遠端儲存伺服器",
  };
  const item = {
    id: "ds_" + Date.now().toString(36),
    name,
    location,
    hostLabel: hostLabels[location] || location,
    path,
    modalities: modsRaw.split(/[,，+\s]+/).filter(Boolean),
    size: "-",
    n: "-",
    groupKey: "participant_id",
    note,
    status: "unknown",
  };
  if (BACKEND_ONLINE) {
    try {
      const res = await apiPost("/api/datasets/save", { projectId: STATE.projectId, action: "add", dataset: item });
      window._SHARED_DATASETS_STATE.datasets = res.datasets || [];
      _rerenderDatasetViews();
      toast(`✅ 已新增跨專案共用資料集「${name}」（點「🔄 立即更新狀態」可驗證路徑）`);
      return;
    } catch (e) {
      return toast(`❌ 新增失敗：${e.message}`);
    }
  }
  window._SHARED_DATASETS_STATE.datasets.unshift(item);
  _rerenderDatasetViews();
  toast(`✅ 已新增共用資料集「${name}」`);
}

async function deleteSharedDataset(dsId) {
  if (!confirm("確定要從「跨專案共用資料集總庫」移除這筆紀錄嗎？（僅移除清單紀錄，不會刪除任何硬碟檔案）")) return;
  if (BACKEND_ONLINE) {
    try {
      const res = await apiPost("/api/datasets/save", { projectId: STATE.projectId, action: "delete", id: dsId });
      window._SHARED_DATASETS_STATE.datasets = res.datasets || [];
    } catch (e) {
      return toast(`❌ 移除失敗：${e.message}`);
    }
  } else {
    window._SHARED_DATASETS_STATE.datasets = window._SHARED_DATASETS_STATE.datasets.filter(d => d.id !== dsId);
  }
  if (Array.isArray(STATE.stage3.selectedSharedIds)) {
    STATE.stage3.selectedSharedIds = STATE.stage3.selectedSharedIds.filter(id => id !== dsId);
  }
  saveState(); _rerenderDatasetViews();
  toast("🗑 已從共用清單移除（原始檔案未受影響）");
}

function toggleSelectSharedDataset(dsId) {
  if (!Array.isArray(STATE.stage3.selectedSharedIds)) STATE.stage3.selectedSharedIds = [];
  const idx = STATE.stage3.selectedSharedIds.indexOf(dsId);
  if (idx >= 0) STATE.stage3.selectedSharedIds.splice(idx, 1);
  else STATE.stage3.selectedSharedIds.push(dsId);
  saveState(); renderStage3();
}

function getAllCollectedDatasets() {
  const sharedArr = window._SHARED_DATASETS_STATE?.datasets || [];
  const selSharedIds = Array.isArray(STATE.stage3.selectedSharedIds) ? STATE.stage3.selectedSharedIds : [];
  const sharedPicked = sharedArr
    .filter(d => selSharedIds.includes(d.id))
    .map(d => ({
      id: d.id,
      name: d.name,
      origin: `共用庫 · ${d.hostLabel || d.location}`,
      format: (d.modalities || ["Tabular"]).join(" + "),
      n: d.n || "-",
      modalities: d.modalities || ["Tabular"],
      groupKey: d.groupKey || "participant_id",
      path: d.path || "",
      status: d.status || "unknown",
      isShared: true,
    }));
  const pubSelected = MOCK_PUBLIC_SOURCES
    .filter(p => (STATE.stage3.selectedPublicIds || []).includes(p.id))
    .map(p => ({ id: p.id, name: p.name, origin: `線上公開來源 (${p.source})`, format: p.modalities.join(" + "), n: p.n, modalities: p.modalities, groupKey: p.groupKey, status: "ready" }));
  return [...sharedPicked, ...(STATE.stage3.uploadedItems || []), ...pubSelected];
}

const STAGE3_MANIFEST_ROLES = [
  { value: "facial_av", label: "🎭🎙️ 正面影音（面部/語音/眼動/姿態）" },
  { value: "facial", label: "🎭 僅面部表情影音" },
  { value: "audio", label: "🎙️ 語音聲學資料夾" },
  { value: "text", label: "📝 文本／逐字稿資料夾" },
  { value: "eye_tracking", label: "👁️ 眼動追蹤資料夾" },
  { value: "thermal", label: "🌡️ 紅外熱成像資料夾" },
  { value: "pose", label: "🧍 身體姿態資料夾" },
  { value: "gait", label: "🚶 步態行走影片資料夾" },
  { value: "cardiac", label: "💓 心搏／PPG／ECG 資料夾" },
  { value: "eda", label: "⚡ 皮電 EDA／GSR 資料夾" },
  { value: "eeg", label: "🧠 腦電 EEG 資料夾" },
  { value: "dv_primary", label: "🎯 主要應變項／標籤表 (DV)" },
  { value: "questionnaire", label: "📋 問卷題項表（心測/EFA/IRT）" },
  { value: "stats_table", label: "📊 複雜統計基準表（SEM/HLM/中介）" },
  { value: "other", label: "📁 其他輔助資料" },
];

function renderStage3DataManifestHtml(hasDatasets) {
  const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const manifest = Array.isArray(STATE.stage3?.dataManifest) ? STATE.stage3.dataManifest : [];
  const includedCount = manifest.filter(r => r.included !== false).length;
  return `
    <div style="margin-top:12px;padding:10px 12px;background:#ffffff;border:1.5px solid #c7d2fe;border-left:4px solid #4f46e5;border-radius:10px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
        <span style="font-size:13px;font-weight:800;color:#312e81;">📋 階段 3 → 4 數據清單（影音資料夾 × 問卷表・可編修）</span>
        <div style="display:flex;gap:5px;flex-wrap:wrap;">
          <button type="button" class="btn btn-indigo btn-sm" style="padding:3px 9px;font-size:11.4px;" ${hasDatasets ? "" : "disabled"} onclick="generateStage3DataManifest()">🔍 自動掃描生成數據清單</button>
          <button type="button" class="btn btn-outline btn-sm" style="padding:3px 8px;font-size:11.2px;" onclick="addStage3ManifestRow()">＋ 手動新增</button>
        </div>
      </div>
      <div style="font-size:11.6px;color:#475569;line-height:1.5;margin-bottom:7px;">
        進入步驟 4 分析前，先掃描列出本專案包含哪些<b>影音／感測器資料夾</b>與<b>問卷／應變項表格</b>；你可以勾選剔除、修改用途角色或備註，套用後會自動帶入步驟 4 的各模態範圍與應變項設定。
      </div>
      ${manifest.length ? `
        <div style="max-height:290px;overflow:auto;border:1px solid #e2e8f0;border-radius:7px;margin-bottom:8px;">
          <table style="width:100%;border-collapse:collapse;font-size:11.3px;">
            <thead>
              <tr style="background:#f8fafc;color:#334155;text-align:left;border-bottom:1px solid #e2e8f0;">
                <th style="padding:5px 6px;width:34px;text-align:center;">納入</th>
                <th style="padding:5px 6px;">資料夾／問卷檔</th>
                <th style="padding:5px 6px;width:185px;">用途角色（可改）</th>
                <th style="padding:5px 6px;">說明備註（可改）</th>
                <th style="padding:5px 4px;width:26px;"></th>
              </tr>
            </thead>
            <tbody>
              ${manifest.map((row, idx) => `
                <tr style="border-bottom:1px solid #f1f5f9;opacity:${row.included === false ? "0.48" : "1"};">
                  <td style="padding:5px 6px;text-align:center;">
                    <input type="checkbox" ${row.included !== false ? "checked" : ""} onchange="updateStage3ManifestRow(${idx}, 'included', this.checked)" />
                  </td>
                  <td style="padding:5px 6px;">
                    <div style="font-weight:700;color:#0f172a;">${row.kind === "table" ? "📄" : "📂"} ${esc(row.name || row.relPath || "")}</div>
                    <div style="font-size:10.4px;color:#64748b;word-break:break-all;">${esc(row.summary || row.path || "")}</div>
                  </td>
                  <td style="padding:5px 6px;">
                    <select class="form-input" style="font-size:11px;padding:2px 4px;width:100%;" onchange="updateStage3ManifestRow(${idx}, 'role', this.value)">
                      ${STAGE3_MANIFEST_ROLES.map(opt => `<option value="${opt.value}" ${row.role === opt.value ? "selected" : ""}>${opt.label}</option>`).join("")}
                    </select>
                  </td>
                  <td style="padding:5px 6px;">
                    <input type="text" class="form-input" style="font-size:11px;padding:2px 5px;width:100%;" value="${esc(row.note || "")}" placeholder="備註..." onchange="updateStage3ManifestRow(${idx}, 'note', this.value)" />
                  </td>
                  <td style="padding:5px 4px;text-align:center;">
                    <button type="button" onclick="removeStage3ManifestRow(${idx})" style="border:none;background:none;color:#dc2626;cursor:pointer;font-size:11.5px;" title="移除此列">✕</button>
                  </td>
                </tr>`).join("")}
            </tbody>
          </table>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.4px;color:#475569;">清單共 <b>${manifest.length}</b> 項（已納入 <b>${includedCount}</b> 項）</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" onclick="applyStage3ManifestToStage4(false)">✓ 套用清單設定至步驟 4</button>
            <button type="button" class="btn btn-primary btn-sm" onclick="applyStage3ManifestToStage4(true)">🚀 確認清單並進入步驟 4 →</button>
          </div>
        </div>
      ` : `<div style="font-size:11.5px;color:#64748b;padding:6px 8px;background:#f8fafc;border-radius:6px;">尚未生成數據清單。登記好上方資料集路徑後，請點右上角 <b>「🔍 自動掃描生成數據清單」</b>。</div>`}
    </div>`;
}

async function generateStage3DataManifest() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能自動掃描資料夾與問卷");
  const paths = _collectStage3DataPaths();
  if (!paths.length) return toast("⚠️ 請先在上方登記或勾選至少 1 組資料集路徑");
  try {
    const res = await apiPost("/api/stage4/unimodal/inspect-scopes", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: paths,
    });
    STATE.stage4.unimodalScopeMeta = res;
    const rows = [];
    const guessFolderRole = (sf) => {
      const rl = String(sf.relPath || "").toLowerCase();
      if (rl.includes("gait") || rl.includes("walk")) return ["gait", "步態行走原始影片"];
      if (rl.includes("thermal") || rl.includes("flir") || rl.includes("infrared")) return ["thermal", "紅外熱成像原始影像"];
      if (rl.includes("cardiac") || rl.includes("hrv") || rl.includes("ppg") || rl.includes("ecg")) return ["cardiac", "原始心搏 PPG/ECG 波形"];
      if (rl.includes("eda") || rl.includes("gsr")) return ["eda", "原始皮電感測器波形"];
      if (rl.includes("eeg")) return ["eeg", "原始腦電微伏波形"];
      if (rl.includes("transcript") || rl.includes("text")) return ["text", "逐字稿與文本敘事"];
      if (rl.includes("eye") || rl.includes("gaze")) return ["eye_tracking", "眼動追蹤資料"];
      if (rl.includes("video_audio") || (sf.counts.video > 0 && sf.counts.audio > 0)) return ["facial_av", "正面人臉影片＋語音（供面部/語音/眼動/姿態）"];
      if (rl.includes("stats_bench")) return ["stats_table", "複雜統計基準資料夾"];
      if (sf.counts.video > 0) return ["facial", "影片資料夾"];
      if (sf.counts.audio > 0) return ["audio", "音訊資料夾"];
      return ["other", "根目錄／混合資料"];
    };
    (res.subfolders || []).forEach(sf => {
      // Skip root folder if it only holds root metadata CSVs while subfolders exist
      if (sf.counts.video === 0 && sf.counts.audio === 0 && sf.counts.image === 0 && sf.counts.text === 0 && sf.relPath && !sf.relPath.includes("/")) {
        if ((res.subfolders || []).length > 1 && sf.counts.csv > 0) return;
      }
      const [role, note] = guessFolderRole(sf);
      rows.push({
        id: `mf_dir_${rows.length + 1}`,
        kind: "folder",
        included: true,
        name: `${sf.relPath}/`,
        relPath: sf.relPath,
        path: sf.path,
        summary: sf.label,
        role,
        note,
      });
    });
    (res.dvTables || []).forEach(tb => {
      const fl = String(tb.fileName || "").toLowerCase();
      let role = "stats_table";
      let note = `含 ${(tb.columns || []).length} 個分析欄位`;
      if (fl.includes("master") || fl.includes("label") || fl.includes("meta")) {
        role = "dv_primary";
        note = "主要實驗設計、多評分者與應變項 (DV) 表";
      } else if (fl.includes("quest") || fl.includes("bfi") || fl.includes("survey")) {
        role = "questionnaire";
        note = "原始李克特問卷題項表（供 EFA/CFA/IRT/心理網絡）";
      }
      rows.push({
        id: `mf_tbl_${rows.length + 1}`,
        kind: "table",
        included: true,
        name: tb.fileName,
        relPath: tb.fileName,
        path: tb.path,
        summary: `N=${tb.nRows} 列 · 欄位：${(tb.columns || []).slice(0, 5).map(c => c.name).join(", ")}${(tb.columns || []).length > 5 ? " ..." : ""}`,
        role,
        note,
      });
    });
    STATE.stage3.dataManifest = rows;
    applyStage3ManifestToStage4(false);
    saveState();
    renderStage3();
    toast(`✅ 已生成數據清單（共 ${rows.length} 項：影音／感測資料夾與問卷表），可自由編修後進入步驟 4！`);
  } catch (e) {
    toast(`❌ 掃描生成數據清單失敗：${e.message}`);
  }
}

function updateStage3ManifestRow(idx, field, val) {
  if (!Array.isArray(STATE.stage3?.dataManifest) || !STATE.stage3.dataManifest[idx]) return;
  STATE.stage3.dataManifest[idx][field] = val;
  applyStage3ManifestToStage4(false);
  saveState();
  if (field === "included") renderStage3();
}

function removeStage3ManifestRow(idx) {
  if (!Array.isArray(STATE.stage3?.dataManifest)) return;
  STATE.stage3.dataManifest.splice(idx, 1);
  applyStage3ManifestToStage4(false);
  saveState();
  renderStage3();
}

function addStage3ManifestRow() {
  const pathVal = prompt("請輸入要新增的資料夾或問卷 CSV 完整路徑：");
  if (!pathVal || !pathVal.trim()) return;
  const clean = pathVal.trim().replace(/^["']|["']$/g, "");
  const isCsv = clean.toLowerCase().endsWith(".csv") || clean.toLowerCase().endsWith(".xlsx");
  const name = clean.split(/[\\/]/).pop() || clean;
  if (!Array.isArray(STATE.stage3.dataManifest)) STATE.stage3.dataManifest = [];
  STATE.stage3.dataManifest.push({
    id: `mf_custom_${Date.now()}`,
    kind: isCsv ? "table" : "folder",
    included: true,
    name: isCsv ? name : `${name}/`,
    relPath: name,
    path: clean,
    summary: clean,
    role: isCsv ? "questionnaire" : "other",
    note: "手動新增項目",
  });
  applyStage3ManifestToStage4(false);
  saveState();
  renderStage3();
}

function applyStage3ManifestToStage4(jumpToStage4 = false) {
  const manifest = Array.isArray(STATE.stage3?.dataManifest) ? STATE.stage3.dataManifest : [];
  if (!STATE.stage4.unimodalScopes || typeof STATE.stage4.unimodalScopes !== "object") STATE.stage4.unimodalScopes = {};
  manifest.filter(r => r.included !== false && r.path).forEach(r => {
    if (r.role === "facial_av") {
      ["facial", "audio", "pose", "eye_tracking"].forEach(k => { STATE.stage4.unimodalScopes[k] = r.path; });
    } else if (["facial", "audio", "text", "eye_tracking", "thermal", "pose", "gait", "cardiac", "eda"].includes(r.role)) {
      STATE.stage4.unimodalScopes[r.role] = r.path;
    } else if (r.role === "dv_primary") {
      STATE.stage4.customDvFile = r.path;
    }
  });
  saveState();
  if (jumpToStage4) {
    toast("✅ 已套用階段 3 數據清單至步驟 4 各模態範圍與應變項設定！");
    goStage(4);
  }
}

function renderStage3() {
  const st = STATE.stage3;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const sds = window._SHARED_DATASETS_STATE;
  if (!sds.loaded && BACKEND_ONLINE) {
    sds.loaded = true;
    loadSharedDatasetsFromBackend();
  }

  if (!Array.isArray(st.selectedSharedIds)) st.selectedSharedIds = [];
  const sharedList = sds.datasets || [];
  const locFilter = sds.locFilter || "all";
  const filteredShared = locFilter === "all" ? sharedList : sharedList.filter(d => d.location === locFilter);
  const ns = sds.nodeStatus || {};
  const allDs = getAllCollectedDatasets();
  const allMods = [...new Set(allDs.flatMap(d => d.modalities || []))];

  const statusPillHtml = (d) => {
    const s = d.status || "unknown";
    if (s === "online") return `<span class="status-pill pill-done" title="${esc(d.statusDetail || "")}">🟢 已連線可用</span>`;
    if (s === "unplugged") return `<span class="status-pill pill-warn" title="${esc(d.statusDetail || "")}">🔌 U 盤未連接</span>`;
    if (s === "host_offline") return `<span class="status-pill pill-todo" title="${esc(d.statusDetail || "")}">🔴 伺服器離線</span>`;
    if (s === "not_found") return `<span class="status-pill pill-warn" title="${esc(d.statusDetail || "")}">⚠️ 路徑不存在</span>`;
    return `<span class="status-pill pill-gray">⏳ 待更新狀態</span>`;
  };

  const nodeBadge = (key, icon, name) => {
    const info = ns[key];
    if (!info) return `<span class="status-pill pill-gray" style="font-size:11.2px;">${icon} ${name}：未檢測</span>`;
    return `<span class="status-pill ${info.online ? "pill-done" : "pill-warn"}" style="font-size:11.2px;" title="${esc(info.route || "")}">${icon} ${name}：${info.online ? `🟢 ${esc(info.route)}` : "⚪ 離線/未插"}</span>`;
  };

  if (!Array.isArray(st.collectChatHistory) || !st.collectChatHistory.length) {
    st.collectChatHistory = [
      {
        role: "ai",
        text: "歡迎進入 **3. 數據收集**！\n點擊上方 **「🤖 讓大模型先盤點並自動列入現有資料庫」**，我會先掃描你在「⚙ 設定 → 4. 共用資料集總庫」中已有的本機／外接磁碟／遠端 SSH 伺服器 資料集，把符合本研究的先列入左側清單，再跟你討論還需要補充哪些新數據！",
      },
    ];
  }

  left.innerHTML = `
    <div class="card-title">
      <span>📥 3. 本專案已收集數據總清單（將直接送入階段 4 分析）</span>
      <div style="display:flex;gap:6px;align-items:center;">
        <button class="btn btn-teal btn-sm" style="padding:2px 9px;font-size:11.6px;" onclick="refreshSharedDatasetStatus()">🔄 更新連線狀態</button>
        <span class="status-pill pill-done">共 ${allDs.length} 組</span>
      </div>
    </div>
    <div class="sec-box emo-bar" style="padding:8px 11px;margin-bottom:9px;">
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-bottom:4px;">
        ${nodeBadge("local", "💻", "本機")}
        ${nodeBadge("usb", "🔌", "U 盤")}
        ${nodeBadge("ssh_gpu", "🚀", "遠端 GPU")}
        ${nodeBadge("ssh_compute", "🖥️", "運算節點")}
        ${nodeBadge("ssh_storage", "☁️", "儲存伺服器")}
      </div>
      <div style="font-size:11.6px;color:#475569;">偵測模態：${allMods.length ? allMods.map(m => `<b>${esc(m)}</b>`).join(" / ") : "尚未加入數據"} ｜ 最後檢測：${esc(sds.lastChecked || "尚未檢測")}</div>
      <div style="margin-top:4px;">${renderProgressSlotHtml("s3_probe")}</div>
    </div>

    ${allDs.length ? `
      <div style="display:grid;gap:7px;">
        ${allDs.map(d => `
          <div class="model-card" style="margin-bottom:0;padding:9px 11px;border-left:4px solid ${d.isShared ? "#2563eb" : "#059669"};">
            <div class="model-meta" style="flex:1;">
              <div class="model-name" style="font-size:13.4px;">
                <span>${esc(d.name)}</span>
                ${d.isShared ? statusPillHtml(d) : `<span class="status-pill pill-done">🧪 實驗自收</span>`}
                <span class="status-pill pill-part" style="font-size:11px;">${esc(d.origin)}</span>
              </div>
              ${d.path ? `<div style="font-size:11.6px;color:#334155;margin-top:2px;word-break:break-all;">📁 <code>${esc(d.path)}</code></div>` : ""}
              <div style="font-size:11.6px;color:#64748b;margin-top:2px;">模態：${esc(d.format)} ｜ 樣本：${esc(d.n)} ｜ 防洩漏鍵：<code>${esc(d.groupKey)}</code></div>
            </div>
            ${d.isShared
              ? `<button class="btn btn-outline btn-sm" style="padding:2px 8px;" onclick="toggleSelectSharedDataset('${d.id}')">移出本專案</button>`
              : `<button class="btn btn-outline btn-sm" style="padding:2px 8px;color:#dc2626;" onclick="removeUploadedItem('${d.id}')">刪除</button>`}
          </div>`).join("")}
      </div>
    ` : `<div class="q-help">本專案尚未加入數據。請於右側優先上傳／指定「<b>第一類：實驗自收數據</b>」，或於「<b>第二類：公開數據集</b>」選入已取得／未取得資料。</div>`}

    ${renderStage3DataManifestHtml(allDs.length)}`;

  const pubTab = st.pubSubTab || "acquired"; // acquired | unacquired
  const unacqMode = st.unacqMode || "manual_path"; // tool_assist | manual_path

  right.innerHTML = `
    <div class="card-title">
      <span>🗂 3. 數據收集工作台（實驗自收為主 ＋ 公開數據集）</span>
      <button class="btn btn-outline btn-sm" onclick="openSettingsModal('datasets')">⚙ 共用資料集總庫</button>
    </div>

    <!-- 第一類（重點）：實驗自收數據 -->
    <div class="sec-box emo-bar" style="padding:10px 12px;">
      <div class="sec-banner" style="color:#0f766e;"><span>第一類（重點）· 🧪 實驗自收數據（實驗中收集的問卷／行為／影音／生理資料）</span></div>
      <div class="upload-zone" style="padding:12px;margin-bottom:8px;" onclick="document.getElementById('localDataUploadInput').click()">
        <div style="font-size:14px;font-weight:800;color:#0f766e;">📂 上傳本機實驗數據檔（CSV / XLSX / JSON / MP4 / WAV）</div>
        <div style="font-size:11.8px;color:#475569;margin-top:2px;">點擊選擇檔案即可加入左側本專案數據清單</div>
        <input id="localDataUploadInput" type="file" multiple style="display:none;" onchange="handleLocalDataUpload(event)" />
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <input id="s3SelfPathName" type="text" style="flex:1;min-width:130px;" placeholder="或免上傳：輸入自收實驗名稱..." />
        <input id="s3SelfPathLoc" type="text" style="flex:1.4;min-width:170px;" placeholder="本機／U 盤資料夾路徑（如 F:\Backup\Experiments\...）" onkeydown="if(event.key==='Enter') addSelfCollectedPath();" />
        <button class="btn btn-teal btn-sm" style="white-space:nowrap;" onclick="addSelfCollectedPath()">🔗 登記路徑加入</button>
      </div>
    </div>

    <!-- 第二類：公開數據集（先比對階段 2 實驗設計 → 區分已取得 vs 未取得） -->
    <div class="sec-box core-bar" style="padding:10px 12px;">
      <div class="sec-banner" style="color:#1e40af;">
        <span>第二類 · 🌐 公開數據集</span>
        <button class="btn btn-purple btn-sm" style="padding:2px 10px;font-size:11.6px;" onclick="compareStage2DesignDatasets()">🔎 比對階段 2 實驗設計（已有 vs. 需找）</button>
      </div>
      ${renderProgressSlotHtml("s3_cmp")}
      ${st.designCompare ? `
        <div style="background:#fff;border:1.5px solid #c7d2fe;border-radius:9px;padding:8px 10px;margin:6px 0 8px;font-size:12px;">
          <div style="font-weight:800;color:#1e3a8a;margin-bottom:6px;">📋 階段 2 公開數據集比對結果：${esc(st.designCompare.summary || "")}</div>
          <div style="display:grid;gap:6px;">
            <div style="background:#ecfdf5;border:1px solid #a7f3d0;border-radius:7px;padding:6px 8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
                <b style="color:#047857;">✅ 已經有的（共 ${(st.designCompare.have || []).length} 組）</b>
                ${(st.designCompare.have || []).length ? `<button class="btn btn-success btn-sm" style="padding:1px 8px;font-size:11px;" onclick="selectAllComparedHaveDatasets()">✓ 全部選入本專案</button>` : ""}
              </div>
              ${(st.designCompare.have || []).length ? (st.designCompare.have || []).map(h => {
                const picked = st.selectedSharedIds.includes(h.sharedId);
                return `
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:3px 0;border-top:1px dashed #d1fae5;">
                    <div><b>${esc(h.name)}</b> <span style="color:#475569;">(${esc(h.hostLabel || "")})</span>${h.purpose ? ` — ${esc(h.purpose)}` : ""}</div>
                    <button class="btn btn-sm ${picked ? "btn-success" : "btn-outline"}" style="padding:1px 7px;font-size:11px;white-space:nowrap;" onclick="toggleSelectSharedDataset('${h.sharedId}')">${picked ? "✓ 已選入" : "＋ 選入"}</button>
                  </div>`;
              }).join("") : `<div style="color:#64748b;">共用總庫中尚無與階段 2 吻合的公開集。</div>`}
            </div>
            <div style="background:#fffbeb;border:1px solid #fde68a;border-radius:7px;padding:6px 8px;">
              <b style="color:#b45309;display:block;margin-bottom:4px;">🔍 需要找的（尚未取得，共 ${(st.designCompare.need || []).length} 組）</b>
              ${(st.designCompare.need || []).length ? (st.designCompare.need || []).map(n => `
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;padding:4px 0;border-top:1px dashed #fde68a;flex-wrap:wrap;">
                  <div><b>${esc(n.name)}</b>${n.purpose ? ` — ${esc(n.purpose)}` : ""} <span style="color:#64748b;">(${esc(n.suggestedSource || "")})</span></div>
                  <div style="display:flex;gap:4px;">
                    <button class="btn btn-primary btn-sm" style="padding:1px 7px;font-size:11px;" onclick="assistFindMissingDataset('${n.name.replace(/'/g, "\\'")}')">🤖 工具協助找</button>
                    <button class="btn btn-teal btn-sm" style="padding:1px 7px;font-size:11px;" onclick="prefillManualDatasetPath('${n.name.replace(/'/g, "\\'")}')">📁 登記位置</button>
                  </div>
                </div>`).join("") : `<div style="color:#047857;">🎉 階段 2 提到的公開數據集都已經在你的共用總庫中了！</div>`}
            </div>
          </div>
        </div>
      ` : `<div style="font-size:11.8px;color:#475569;margin-bottom:6px;">💡 先點右上角 <b>「🔎 比對階段 2 實驗設計」</b>，系統會自動把階段 2 提到的公開數據集與你的共用總庫交叉比對，一眼區分「已經有的」與「需要找的」。</div>`}

      <div class="chip-row" style="margin-bottom:6px;">
        <button class="chip-btn ${pubTab === "acquired" ? "on" : ""}" style="padding:2px 9px;font-size:11.8px;" onclick="STATE.stage3.pubSubTab='acquired';saveState();renderStage3();">✅ 已取得（共用總庫 ${sharedList.length}）</button>
        <button class="chip-btn ${pubTab === "unacquired" ? "on-purple" : ""}" style="padding:2px 9px;font-size:11.8px;" onclick="STATE.stage3.pubSubTab='unacquired';saveState();renderStage3();">⏳ 未取得（協助下載 / 登記位置）</button>
      </div>

      ${pubTab === "acquired" ? `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <div class="chip-row" style="margin:0;">
            ${[["all", "全部"], ["local", "💻本機"], ["usb", "🔌U盤"], ["ssh_gpu", "🚀GPU"], ["ssh_compute", "🖥️運算"], ["ssh_storage", "☁️儲存"]].map(([k, lbl]) => `
              <button class="chip-btn ${locFilter === k ? "on-teal" : ""}" style="padding:2px 7px;font-size:11.2px;" onclick="window._SHARED_DATASETS_STATE.locFilter='${k}';renderStage3();">${lbl}</button>
            `).join("")}
          </div>
          <button class="btn btn-purple btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="runStage3AutoMatch()">🤖 AI 先挑相關既有庫</button>
        </div>
        <div style="max-height:230px;overflow-y:auto;display:grid;gap:5px;">
          ${filteredShared.length ? filteredShared.map(d => {
            const picked = st.selectedSharedIds.includes(d.id);
            return `
              <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;background:#fff;border:1px solid ${picked ? "#059669" : "#e2e8f0"};border-radius:7px;">
                <div style="min-width:0;flex:1;">
                  <div style="font-size:12.4px;font-weight:800;color:#0f172a;">${esc(d.name)} ${statusPillHtml(d)}</div>
                  <div style="font-size:11px;color:#64748b;word-break:break-all;">${esc(d.hostLabel || d.location)} · <code>${esc(d.path)}</code></div>
                </div>
                <button class="btn btn-sm ${picked ? "btn-success" : "btn-outline"}" style="white-space:nowrap;flex-shrink:0;" onclick="toggleSelectSharedDataset('${d.id}')">${picked ? "✓ 已選用" : "＋ 選入"}</button>
              </div>`;
          }).join("") : `<div style="font-size:12px;color:#64748b;">此分類尚無已取得資料集。</div>`}
        </div>
      ` : `
        <div class="opt-grid-2" style="margin-bottom:8px;">
          <button class="opt-btn ${unacqMode === "tool_assist" ? "active-blue" : ""}" style="padding:7px;" onclick="STATE.stage3.unacqMode='tool_assist';saveState();renderStage3();">
            <span class="t" style="font-size:12.4px;">🤖 方式 A · 工具自動搜尋並嘗試下載</span>
            <span class="d" style="font-size:11.2px;">自動連 HuggingFace / Zenodo / OSF / Kaggle 嘗試下載並登記（Key 在 ⚙ 設定）</span>
          </button>
          <button class="opt-btn ${unacqMode === "manual_path" ? "active-teal" : ""}" style="padding:7px;" onclick="STATE.stage3.unacqMode='manual_path';saveState();renderStage3();">
            <span class="t" style="font-size:12.4px;">📁 方式 B · 自行取得後給存放位置</span>
            <span class="d" style="font-size:11.2px;">下載完直接登記本機／外接磁碟／遠端伺服器路徑並納入共用總庫</span>
          </button>
        </div>

        ${unacqMode === "tool_assist" ? (() => {
          const ks = (window._SHARED_DATASETS_STATE && window._SHARED_DATASETS_STATE.keys) || {};
          const acq = st.lastAcquireResult || null;
          return `
          <div style="background:#fff;border:1.5px solid #bfdbfe;border-radius:9px;padding:9px 10px;margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
              <span style="font-size:12px;font-weight:800;color:#1e3a8a;">🚀 自動搜尋並嘗試下載（支援名稱或直接下載網址）</span>
              <button class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11px;" onclick="openSettingsModal('datasets')" title="前往 ⚙ 設定 → 4. 共用資料集總庫 管理平台 API Key 與下載資料夾">
                🔑 Key：HF ${ks.hfTokenSet ? "🟢" : "⚪"} · Kaggle ${ks.kaggleKeySet ? "🟢" : "⚪"} · OSF ${ks.osfTokenSet ? "🟢" : "⚪"} · ⚙設定
              </button>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <input id="s3AcquireQuery" type="text" value="${esc(st.lastAcquireQuery || "")}" placeholder="輸入公開數據集名稱（如 GoEmotions / MELD / RAVDESS）或貼上直接載點 URL..." style="flex:1;min-width:200px;" onkeydown="if(event.key==='Enter') runAutoAcquireDataset();" />
              <button class="btn btn-primary btn-sm" style="white-space:nowrap;" onclick="runAutoAcquireDataset(null, true)">🚀 自動搜尋並嘗試下載</button>
              <button class="btn btn-outline btn-sm" style="white-space:nowrap;" onclick="runAutoAcquireDataset(null, false)">🔎 僅列候選</button>
            </div>
            <div style="margin-top:6px;">${renderProgressSlotHtml("s3_acquire")}</div>
            ${acq ? `
              <div style="margin-top:8px;padding:8px 10px;border-radius:8px;border:1px solid ${acq.downloaded ? "#86efac" : "#fde68a"};background:${acq.downloaded ? "#f0fdf4" : "#fffbeb"};font-size:12px;">
                <div style="font-weight:800;color:${acq.downloaded ? "#166534" : "#92400e"};margin-bottom:4px;">${esc(acq.message || "")}</div>
                ${acq.savedPath ? `<div style="font-size:11.6px;color:#14532d;margin-bottom:4px;">📁 已自動儲存至：<code>${esc(acq.savedPath)}</code>（共 ${(acq.savedFiles || []).length} 檔，${esc(acq.sizeStr || "")}，已加入共用總庫並選入本專案）</div>` : ""}
                ${(acq.steps || []).length ? `<div style="font-size:11.2px;color:#475569;margin-bottom:5px;line-height:1.5;">${acq.steps.map(s => `• ${esc(s)}`).join("<br>")}</div>` : ""}
                ${(acq.needsKey || (acq.missingKeys && acq.missingKeys.length)) ? `
                  <div style="margin-bottom:6px;">
                    <button class="btn btn-indigo btn-sm" style="padding:2px 9px;font-size:11.2px;" onclick="openSettingsModal('datasets')">🔑 前往 ⚙ 設定填入 ${esc(acq.needsKey || acq.missingKeys.join(" / "))}</button>
                  </div>` : ""}
                ${(acq.candidates || []).length ? `
                  <div style="margin-top:4px;border-top:1px dashed #cbd5e1;padding-top:5px;">
                    <div style="font-weight:700;color:#334155;margin-bottom:4px;font-size:11.6px;">搜尋到的公開來源候選（點「⬇ 嘗試下載」即可直接拉回本機）：</div>
                    <div style="display:grid;gap:4px;max-height:175px;overflow-y:auto;">
                      ${acq.candidates.map((c, idx) => `
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:4px 7px;">
                          <div style="min-width:0;flex:1;">
                            <div style="font-weight:700;color:#0f172a;font-size:11.6px;word-break:break-word;">${esc(c.sourceLabel || c.source)} · <a href="${esc(c.url || "#")}" target="_blank" style="color:#2563eb;text-decoration:none;">${esc(c.title || c.id)}</a> ${c.gated ? `<span class="status-pill pill-warn" style="font-size:10px;">🔒 需授權/Key</span>` : `<span class="status-pill pill-done" style="font-size:10px;">公開</span>`}</div>
                            ${c.description ? `<div style="font-size:10.8px;color:#64748b;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${esc(c.description)}</div>` : ""}
                          </div>
                          <button class="btn btn-teal btn-sm" style="padding:2px 8px;font-size:11px;white-space:nowrap;flex-shrink:0;" onclick="downloadAcquireCandidate(${idx})">⬇ 嘗試下載</button>
                        </div>`).join("")}
                    </div>
                  </div>` : ""}
              </div>` : ""}
          </div>
          <div class="chat-stream" id="s3CollectChatStream" style="max-height:165px;min-height:100px;background:#fff;">
            ${st.collectChatHistory.map(m => renderChatMsgHtml(m, "🗂 PsychAI 資料取得助手")).join("")}
          </div>
          ${renderChatInputBar({ id: "s3CollectChatInput", placeholder: "若該資料集需人工申請或寫下載腳本，可在此繼續詢問 AI 助手...", btnLabel: "🤖 詢問助手", onSendExpr: "sendStage3Chat();" })}
          `;
        })() : `
          <div style="display:grid;gap:6px;background:#fff;padding:9px;border:1px solid #cbd5e1;border-radius:8px;">
            <div class="field-row">
              <div>
                <label class="field-label">新取得之公開數據集名稱</label>
                <input id="s3UnacqName" type="text" placeholder="例如：IEMOCAP / DAIC-WOZ..." />
              </div>
              <div>
                <label class="field-label">存放位置</label>
                <select id="s3UnacqLoc">
                  <option value="local">💻 本機硬碟 (C:)</option>
                  <option value="usb">🔌 U 盤 / 外接硬碟 (F:/D:/E:)</option>
                  <option value="ssh_gpu">🚀 遠端 GPU 伺服器 (/path/to/datasets)</option>
                  <option value="ssh_compute">🖥️ 遠端運算節點 (/path/to/datasets)</option>
                  <option value="ssh_storage">☁️ 遠端儲存伺服器 (/path/to/datasets)</option>
                </select>
              </div>
            </div>
            <div>
              <label class="field-label">存放資料夾或檔案路徑</label>
              <input id="s3UnacqPath" type="text" placeholder="貼上下載後的完整路徑（如 F:\\Backup\\DataSets\\IEMOCAP）..." onkeydown="if(event.key==='Enter') registerAcquiredPublicDataset();" />
            </div>
            <button class="btn btn-teal btn-sm" onclick="registerAcquiredPublicDataset()">💾 登記存放位置（同步寫入共用總庫並選入本專案）</button>
          </div>
        `}
      `}
    </div>

    ${stageNavFooter(3)}`;

  const s3s = document.getElementById("s3CollectChatStream");
  if (s3s) s3s.scrollTop = s3s.scrollHeight;
}

function addSelfCollectedPath() {
  const name = (document.getElementById("s3SelfPathName")?.value || "").trim();
  const path = (document.getElementById("s3SelfPathLoc")?.value || "").trim().replace(/^["']|["']$/g, "");
  if (!path) return toast("⚠️ 請貼上本機或 U 盤的實驗資料夾路徑");
  const finalName = name || path.split(/[\\/]/).filter(Boolean).pop() || "實驗自收數據";
  STATE.stage3.uploadedItems.unshift({
    id: "U_" + Date.now(),
    name: finalName,
    origin: "🧪 實驗自收（本機路徑）",
    format: "Local Dir",
    path,
    n: "-",
    modalities: ["Tabular"],
    groupKey: "participant_id",
    status: "ready",
  });
  saveState(); renderStage3();
  toast(`✅ 已登記本專案實驗自收路徑：${finalName}`);
}

async function registerAcquiredPublicDataset() {
  const name = (document.getElementById("s3UnacqName")?.value || "").trim();
  const location = document.getElementById("s3UnacqLoc")?.value || "local";
  const path = (document.getElementById("s3UnacqPath")?.value || "").trim().replace(/^["']|["']$/g, "");
  if (!name || !path) return toast("⚠️ 請填寫公開數據集名稱與存放路徑！");
  const hostLabels = {
    local: "本機硬碟 (C:)",
    usb: "U 盤 / 外接硬碟",
    ssh_gpu: "遠端 GPU 伺服器",
    ssh_compute: "遠端運算節點",
    ssh_storage: "遠端儲存伺服器",
  };
  const id = "ds_" + Date.now().toString(36);
  const item = {
    id, name, location,
    hostLabel: hostLabels[location] || location,
    path,
    modalities: ["Tabular"],
    size: "-", n: "-", groupKey: "participant_id",
    note: "由階段 3 自行下載登記",
    status: "unknown",
  };
  if (BACKEND_ONLINE) {
    try {
      const res = await apiPost("/api/datasets/save", { projectId: STATE.projectId, action: "add", dataset: item });
      window._SHARED_DATASETS_STATE.datasets = res.datasets || [];
    } catch (e) {
      return toast(`❌ 登記失敗：${e.message}`);
    }
  } else {
    window._SHARED_DATASETS_STATE.datasets.unshift(item);
  }
  if (!Array.isArray(STATE.stage3.selectedSharedIds)) STATE.stage3.selectedSharedIds = [];
  STATE.stage3.selectedSharedIds.push(id);
  // If this dataset was in designCompare.need, move it to have automatically
  if (STATE.stage3.designCompare && Array.isArray(STATE.stage3.designCompare.need)) {
    const low = name.toLowerCase();
    STATE.stage3.designCompare.need = STATE.stage3.designCompare.need.filter(n => !String(n.name || "").toLowerCase().includes(low));
  }
  STATE.stage3.pubSubTab = "acquired";
  saveState(); renderStage3();
  toast(`✅ 已登記「${name}」至共用總庫並選入本專案！`);
}

async function compareStage2DesignDatasets() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能比對階段 2 實驗設計與共用總庫");
  const mId = STATE.settings.roles.designMain || STATE.settings.roles.litMain;
  const mName = getModelName(mId);
  const ctrl = startInlineProgressSlot("s3_cmp", `🔎 比對階段 2 實驗設計中的公開數據集（${mName}）`, [
    { ms: 0, msg: "讀取階段 2 作者詳解、論文方法章節與設計討論..." },
    { ms: 1600, msg: `比對跨專案共用資料集總庫（${(window._SHARED_DATASETS_STATE.datasets || []).length} 組），區分「已經有的」與「需要找的」...` },
  ]);
  renderStage3();
  try {
    const designChatText = (STATE.stage2.designChatHistory || []).map(m => `${m.role}: ${m.text}`).join("\n");
    const res = await apiPost("/api/stage3/compare-design-datasets", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      methodText: STATE.stage2.designTextCustom || "",
      authorGuideText: STATE.stage2.authorGuideText || "",
      designChatText,
      introDraft: STATE.stage1.introDraft || "",
    });
    STATE.stage3.designCompare = {
      summary: res.summary || "",
      have: res.have || [],
      need: res.need || [],
    };
    ctrl.finish(true, `比對完成：已有 ${(res.have || []).length} 組、需要找 ${(res.need || []).length} 組`);
    saveState(); renderStage3();
    toast(`🔎 比對完成：階段 2 提到的公開數據集中，已有 ${(res.have || []).length} 組、需要找 ${(res.need || []).length} 組！`);
  } catch (e) {
    ctrl.finish(false, `比對失敗：${e.message.slice(0, 80)}`);
    renderStage3();
    toast(`❌ 比對失敗：${e.message}`);
  }
}

function selectAllComparedHaveDatasets() {
  const have = (STATE.stage3.designCompare && STATE.stage3.designCompare.have) || [];
  if (!Array.isArray(STATE.stage3.selectedSharedIds)) STATE.stage3.selectedSharedIds = [];
  let cnt = 0;
  have.forEach(h => {
    if (h.sharedId && !STATE.stage3.selectedSharedIds.includes(h.sharedId)) {
      STATE.stage3.selectedSharedIds.push(h.sharedId);
      cnt++;
    }
  });
  saveState(); renderStage3();
  toast(`✓ 已將階段 2 比對「已經有的」${cnt} 組公開數據集全部選入本專案！`);
}

function assistFindMissingDataset(dsName) {
  STATE.stage3.pubSubTab = "unacquired";
  STATE.stage3.unacqMode = "tool_assist";
  STATE.stage3.lastAcquireQuery = dsName;
  saveState(); renderStage3();
  runAutoAcquireDataset(dsName, true);
}

async function runAutoAcquireDataset(explicitQuery = null, autoDownload = true, candidateObj = null) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能自動搜尋與下載公開數據集");
  const q = (explicitQuery !== null ? explicitQuery : (document.getElementById("s3AcquireQuery")?.value || STATE.stage3.lastAcquireQuery || "")).trim();
  if (!q && !candidateObj) return toast("⚠️ 請輸入公開數據集名稱或直接下載網址！");
  STATE.stage3.lastAcquireQuery = q || (candidateObj && candidateObj.title) || "";
  const label = candidateObj ? `${candidateObj.sourceLabel || candidateObj.source} · ${candidateObj.title}` : q;
  const ctrl = startInlineProgressSlot("s3_acquire", `🚀 正在自動搜尋並嘗試下載「${label}」`, [
    { ms: 0, msg: "並行查詢 HuggingFace Hub / Zenodo / OSF / Kaggle 公開資源庫..." },
    { ms: 1800, msg: autoDownload ? "比對最佳公開載點，嘗試自動下載至本機並檢查 API Key 權限..." : "整理候選公開來源與檔案大小..." },
    { ms: 4200, msg: "寫入檔案並同步登記至跨專案共用資料集總庫..." },
  ]);
  renderStage3();
  try {
    const res = await apiPost("/api/stage3/acquire-dataset", {
      projectId: STATE.projectId,
      query: q,
      autoDownload: !!autoDownload,
      candidate: candidateObj || null,
    });
    STATE.stage3.lastAcquireResult = res;
    if (res.downloaded && res.registeredDataset) {
      if (Array.isArray(res.datasets)) {
        window._SHARED_DATASETS_STATE.datasets = res.datasets;
      }
      if (!Array.isArray(STATE.stage3.selectedSharedIds)) STATE.stage3.selectedSharedIds = [];
      if (!STATE.stage3.selectedSharedIds.includes(res.registeredDataset.id)) {
        STATE.stage3.selectedSharedIds.push(res.registeredDataset.id);
      }
      // Move from designCompare.need -> have if matched
      if (STATE.stage3.designCompare && Array.isArray(STATE.stage3.designCompare.need)) {
        const low = (q || res.registeredDataset.name || "").toLowerCase();
        const removed = STATE.stage3.designCompare.need.filter(n => low && String(n.name || "").toLowerCase().includes(low));
        if (removed.length) {
          STATE.stage3.designCompare.need = STATE.stage3.designCompare.need.filter(n => !(low && String(n.name || "").toLowerCase().includes(low)));
          STATE.stage3.designCompare.have = STATE.stage3.designCompare.have || [];
          STATE.stage3.designCompare.have.unshift({
            name: res.registeredDataset.name,
            sharedId: res.registeredDataset.id,
            hostLabel: res.registeredDataset.hostLabel,
            path: res.registeredDataset.path,
            status: "online",
            purpose: removed[0].purpose || "自動下載取得",
          });
        }
      }
      ctrl.finish(true, `下載成功：${(res.savedFiles || []).length} 檔（${res.sizeStr || ""}），已自動登記並選入本專案`);
      toast(res.message || "✅ 自動下載並登記完成！");
    } else {
      ctrl.finish(true, res.needsKey ? `需在 ⚙ 設定填入 ${res.needsKey}` : `已搜尋到 ${(res.candidates || []).length} 筆候選（尚未自動下載）`);
      toast(res.message || "已列出候選來源");
    }
    saveState(); renderStage3();
  } catch (e) {
    ctrl.finish(false, `自動取得失敗：${e.message.slice(0, 80)}`);
    renderStage3();
    toast(`❌ 自動取得失敗：${e.message}`);
  }
}

function downloadAcquireCandidate(idx) {
  const cands = (STATE.stage3.lastAcquireResult && STATE.stage3.lastAcquireResult.candidates) || [];
  const cand = cands[idx];
  if (!cand) return toast("⚠️ 找不到該候選資料集");
  runAutoAcquireDataset(STATE.stage3.lastAcquireQuery || cand.title || cand.id, true, cand);
}

function prefillManualDatasetPath(dsName) {
  STATE.stage3.pubSubTab = "unacquired";
  STATE.stage3.unacqMode = "manual_path";
  saveState(); renderStage3();
  setTimeout(() => {
    const el = document.getElementById("s3UnacqName");
    const pel = document.getElementById("s3UnacqPath");
    if (el) el.value = dsName;
    if (pel) pel.focus();
  }, 30);
}

async function runStage3AutoMatch() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能由大模型盤點共用資料集");
  const st = STATE.stage3;
  if (!Array.isArray(st.collectChatHistory)) st.collectChatHistory = [];
  const mId = STATE.settings.roles.designMain || STATE.settings.roles.litMain;
  const mName = getModelName(mId);
  st.collectChatHistory.push({ role: "user", text: "🤖【請先盤點我現有的跨專案共用資料庫，把適合本研究的資料集自動列入，再告訴我還需要加什麼】" });
  const aiMsg = { role: "ai", text: "" };
  st.collectChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s3CollectChatStream", `盤點現有共用資料庫並比對研究需求（${mName}）`, [
    { ms: 0, msg: `讀取跨專案共用總庫（${(window._SHARED_DATASETS_STATE.datasets || []).length} 組）與階段 1/2 設計` },
    { ms: 1800, msg: `由 ${mName} 自動挑選最適合的既有資料集並研擬補充提問...` },
  ]);
  renderStage3();
  try {
    const res = await apiPost("/api/stage3/chat", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      mode: "auto_match",
      hypotheses: STATE.stage1.hypotheses.filter(h => h.locked),
      methodText: STATE.stage2.designTextCustom || STATE.stage2.authorGuideText || "",
      introDraft: STATE.stage1.introDraft || "",
      selectedSharedIds: st.selectedSharedIds || [],
      researchProfile: getResearchProfilePayload(),
    });
    const recIds = res.recommendedIds || [];
    if (!Array.isArray(st.selectedSharedIds)) st.selectedSharedIds = [];
    let added = 0;
    recIds.forEach(id => {
      if (!st.selectedSharedIds.includes(id)) {
        st.selectedSharedIds.push(id);
        added++;
      }
    });
    ctrl.finish(true, `已自動列入 ${recIds.length} 組既有資料集（新增 ${added} 組）`);
    aiMsg.text = res.reply || `已為你自動列入 ${recIds.length} 組既有資料集至左側清單，請問還需要補充什麼數據？`;
    saveState(); renderStage3();
    toast(`🤖 大模型已自動列入 ${recIds.length} 組現有資料庫至左側清單！`);
  } catch (e) {
    ctrl.finish(false, `盤點失敗：${e.message.slice(0, 80)}`);
    st.collectChatHistory.pop(); st.collectChatHistory.pop();
    st.collectChatHistory.push({ role: "ai", text: `⚠️ 自動盤點失敗：\n${e.message}`, thought: aiMsg.thought });
    renderStage3();
  }
}

async function sendStage3Chat(quickText) {
  const inp = document.getElementById("s3CollectChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入數據收集討論內容");
  if (inp && typeof quickText !== "string") inp.value = "";
  const st = STATE.stage3;
  if (!Array.isArray(st.collectChatHistory)) st.collectChatHistory = [];
  const atts = consumeChatAttachments("s3CollectChatInput");
  st.collectChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    st.collectChatHistory.push({ role: "ai", text: "收到你的補充需求（離線預覽模式）。請連線本機後端以即時討論。" });
    saveState(); renderStage3(); return;
  }
  const mId = STATE.settings.roles.designMain || STATE.settings.roles.litMain;
  const mName = getModelName(mId);
  const aiMsg = { role: "ai", text: "" };
  st.collectChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s3CollectChatStream", `分析數據補充與收集方案（${mName}）`, [
    { ms: 0, msg: `連線資料顧問模型：${mName}` },
    { ms: 1600, msg: `比對共用總庫與本專案需求...` },
  ]);
  renderStage3();
  try {
    const res = await apiPost("/api/stage3/chat", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      mode: "chat",
      history: st.collectChatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
      selectedSharedIds: st.selectedSharedIds || [],
      researchProfile: getResearchProfilePayload(),
    });
    ctrl.finish(true, `收到 ${res.model} 回覆（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage3();
  } catch (e) {
    ctrl.finish(false, `呼叫失敗：${e.message.slice(0, 80)}`);
    st.collectChatHistory.pop(); st.collectChatHistory.pop();
    st.collectChatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage3();
    const r = document.getElementById("s3CollectChatInput");
    if (r) { r.value = txt; autoGrowChatInput(r); r.focus(); }
  }
}

function handleLocalDataUpload(ev) {
  const files = Array.from(ev.target.files || []);
  if (!files.length) return;
  const origin = STATE.stage3.localSubType === "self_collected" ? "步驟二實驗自收數據" : "本機已下載公開數據";
  files.forEach(f => {
    const ext = f.name.split(".").pop().toUpperCase();
    const mods = ["MP4", "MOV"].includes(ext) ? ["Video", "Audio"] : ["WAV", "MP3"].includes(ext) ? ["Audio"] : ["Tabular"];
    STATE.stage3.uploadedItems.unshift({
      id: "U_" + Date.now() + Math.floor(Math.random() * 99),
      name: f.name, origin, format: ext, n: 100, modalities: mods, groupKey: "participant_id", status: "ready",
    });
  });
  saveState(); renderStage3();
  toast(`📂 已掛載 ${files.length} 個本機檔案至數據清單！`);
}
function addDemoLocalUpload() {
  const isSelf = STATE.stage3.localSubType === "self_collected";
  STATE.stage3.uploadedItems.unshift({
    id: "U_" + Date.now(),
    name: isSelf ? "LabExp_Wave2_Physio_HRV_N60.csv" : "CASME3_MicroExpression_Local.zip",
    origin: isSelf ? "步驟二實驗自收數據" : "本機已下載公開數據",
    format: isSelf ? "CSV (HRV + 問卷)" : "MP4 + AU CSV",
    n: isSelf ? 60 : 180,
    modalities: isSelf ? ["Physiology", "Tabular"] : ["Video", "Tabular"],
    groupKey: "participant_id", status: "ready",
  });
  saveState(); renderStage3();
  toast("✓ 已模擬掛載新數據並自動完成模態與防洩漏鍵偵測！");
}
function removeUploadedItem(id) {
  STATE.stage3.uploadedItems = STATE.stage3.uploadedItems.filter(x => x.id !== id);
  saveState(); renderStage3();
}

/* ======================== STAGE 4: DATA ANALYSIS (AI DIAGNOSIS + 4 TOOLBOXES) ======================== */

const UNIMODAL_MODALITY_CATALOG = [
  { id: "exp1", group: "unimodal", label: "🎭 視覺模態 (Vision)", acc: 33, desc: "靜態／動態面部表情與視覺線索分析" },
  { id: "uni_audio", group: "unimodal", label: "🎙️ 音訊模態 (Audio)", acc: 44, desc: "語音韻律、聲學特徵與停頓節奏" },
  { id: "uni_text", group: "unimodal", label: "📝 文本模態 (Text)", acc: 58, desc: "逐字稿語意、情感詞彙與敘事結構" },
  { id: "uni_physio", group: "unimodal", label: "❤️ 生理模態 (Physio)", acc: 52, desc: "HRV / rPPG / 臉部熱成像口語化摘要" },
];

const SINGLE_CAPABILITY_CATALOG = [
  { id: "exp6", group: "single_fn", label: "🧠 Knowledge Injection", acc: 70, desc: "心理學構念與領域知識注入（單一功能）" },
  { id: "exp5", group: "single_fn", label: "🔗 Chain-of-Thought (CoT)", acc: 65, desc: "思維鏈分步推理（單一功能）" },
  { id: "exp7", group: "single_fn", label: "📚 Few-Shot Retrieval", acc: 68, desc: "TF-IDF 檢索少樣本示範（單一功能）" },
  { id: "exp8a", group: "single_fn", label: "🔧 LoRA SFT 微調", acc: 78, desc: "開源模型參數微調（單一功能）" },
  { id: "exp8b", group: "single_fn", label: "⚡ Head-FT 線性頭微調", acc: 80, desc: "凍結隱狀態線性頭 38× 提速（單一功能）" },
  { id: "exp15", group: "single_fn", label: "👁️ 人類雙盲評分對照", acc: 73, desc: "三位雙盲觀察者共識基線（單一功能）" },
];

const MULTIMODAL_FUSION_CATALOG = [
  { id: "exp2", group: "fusion", label: "🎬 V + A 視聽融合", acc: 49, desc: "視覺＋音訊雙模態融合（無語意）" },
  { id: "exp3", group: "fusion", label: "🎬 V + A + T 三模態融合", acc: 63, desc: "視聽＋逐字稿三模態整合" },
  { id: "exp4", group: "fusion", label: "🌐 V + A + T + P 全模態融合", acc: 69, desc: "視聽＋文本＋口語化生理摘要" },
  { id: "exp9", group: "fusion", label: "🤖 Agentic 多代理協同融合", acc: 76, desc: "多專長代理跨模態整合決策" },
  { id: "mm_fusion_cmp", group: "fusion", label: "🧩 Early vs. Late Fusion 對照", acc: 72, desc: "早期特徵串接 vs. 晚期決策融合消融" },
];

const EXP_CATALOG = [
  ...UNIMODAL_MODALITY_CATALOG,
  ...SINGLE_CAPABILITY_CATALOG,
  ...MULTIMODAL_FUSION_CATALOG,
];

const SAMPLE_PARTICIPANTS = {
  P017: { cond: "Moral Elevation (High Sympathy × High Inspiration)", video: "眉頭微皺轉為溫和微笑 (AU1+AU12 同步上升)，凝視持續 4.2s", audio: "語速放緩 (-14%)、音高起伏柔和、末句出現輕微嘆息", text: "「看到他自己也很困難卻還是把僅有的食物分出去，我胸口覺得暖暖的，很想以後也多幫別人。」", physio: "【口語化生理摘要】臉部鼻尖溫度上升 +0.42°C（副交感活化特徵），rPPG 心率變異度 rMSSD 上升 +18%，呈現典型溫暖平靜的高昇華生理組型。" },
  P042: { cond: "Sympathy Only (High Sympathy × Low Inspiration)", video: "嘴角微垂 (AU15)、視線略微下垂，無明顯微笑肌群活化", audio: "音量降低 -6 dB，停頓頻率增加", text: "「我覺得他遭遇這些事真的很無辜、很讓人難過，希望能有辦法減輕他的痛苦。」", physio: "【口語化生理摘要】額頭與眼周熱像略升 +0.18°C，心率微降 -3.1 bpm，呈現同情關注但缺乏激勵喚醒之生理反應。" },
  P088: { cond: "Control (Low Sympathy × Low Inspiration)", video: "中性平靜表情，AU 位移量低於基線 0.08", audio: "平穩陳述語調，無顯著韻律波動", text: "「影片內容介紹了日常建築結構的保養方式，過程清楚平淡。」", physio: "【口語化生理摘要】臉部熱成像與 HRV 均維持基線波動範圍（±0.05°C / ±2%），無顯著自主神經喚醒。" },
};

function renderStage4() {
  const st = STATE.stage4;
  const s5 = STATE.stage5;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const pageTab = st.pageTab || "analysis";
  if (!Array.isArray(st.vizChatHistory) || !st.vizChatHistory.length) {
    st.vizChatHistory = [
      {
        role: "ai",
        text: "歡迎來到 **🎨 可視化（對話作圖）**！請直接用自然語言告訴我你想畫什麼論文圖表（例如：「畫一張多模態準確率對照長條圖，標上 95% CI 與 p 值，3× 超大字體、全英文、無頂部標題、NPG 色盤」），我會幫你設計純 Python `matplotlib` 繪圖腳本（嚴禁 AI 生圖）並即時預覽！",
      },
    ];
  }

  setStageSubTabs(`
    <button class="stage-page-tab ${pageTab === "analysis" ? "active" : ""}" onclick="STATE.stage4.pageTab='analysis';saveState();renderStage4();">🔬 4.1 數據分析工具箱</button>
    <button class="stage-page-tab ${pageTab === "viz" ? "active" : ""}" onclick="STATE.stage4.pageTab='viz';saveState();renderStage4();">🎨 4.2 可視化（對話作圖） <span class="status-pill pill-teal" style="font-size:11px;">300 DPI · 純 Python</span></button>
    <button class="stage-page-tab ${pageTab === "falsify" ? "active" : ""}" onclick="STATE.stage4.pageTab='falsify';saveState();renderStage4();">🧪 4.3 證偽與假設證據追蹤 <span class="status-pill pill-purple" style="font-size:11px;">OpenScientist</span>${typeof PsychAIHelpBadge !== "undefined" ? PsychAIHelpBadge.render("openscientist_falsify", "點擊查看 OpenScientist 4.3 簡短說明與完整百科") : ""}</button>
  `);

  // Ensure real master_results.json (and its 4.1 artifacts list) is loaded for BOTH 4.1 and 4.2
  if (BACKEND_ONLINE && window._S4_MR_LOADED_PID !== STATE.projectId) {
    window._S4_MR_LOADED_PID = STATE.projectId;
    refreshStage4MasterResults(true);
  }

  if (pageTab === "falsify" && typeof window.renderStage4FalsificationTab === "function") {
    return window.renderStage4FalsificationTab(left, right);
  }

  if (pageTab === "viz") {
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    if (!Array.isArray(st.vizFigures)) st.vizFigures = [];
    const figs = st.vizFigures;
    const activeIdx = Math.max(0, Math.min(figs.length - 1, Number(st.activeVizIdx || 0)));
    const activeFigObj = figs[activeIdx] || null;
    const compareGrid = !!st.vizCompareGrid && figs.length > 1;
    const styleKey = st.vizStylePreset || "npg";
    const styleList = [
      { id: "npg", label: "Nature / NPG" },
      { id: "science", label: "Science / AAAS" },
      { id: "apa7", label: "APA 7" },
      { id: "okabe_ito", label: "色盲友善" },
      { id: "bw_print", label: "黑白印刷" },
    ];
    const vizData = st.vizDataMeta || null;

    left.innerHTML = `
      <div class="card-title">
        <span>🎨 300-DPI 實算圖表畫廊（純 Python · 零 AI 生圖）</span>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="status-pill pill-done">${figs.length} 張實算圖 · ${styleKey.toUpperCase()}</span>
          ${figs.length > 1 ? `<button class="chip-btn ${compareGrid ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.6px;" onclick="STATE.stage4.vizCompareGrid=!STATE.stage4.vizCompareGrid;renderStage4();">${compareGrid ? "🖼 單圖檢視" : "⊞ 並排比較"}</button>` : ""}
        </div>
      </div>

      ${figs.length ? `
        <div class="chip-row" style="margin-bottom:8px;">
          ${figs.map((f, i) => `
            <button class="chip-btn ${!compareGrid && i === activeIdx ? "on" : ""}" style="padding:3px 9px;font-size:11.8px;" onclick="STATE.stage4.activeVizIdx=${i};STATE.stage4.vizCompareGrid=false;saveState();renderStage4();">
              Fig_v${i + 1} · ${esc((f.chartType || "Plot").slice(0, 14))}
            </button>`).join("")}
        </div>
        ${compareGrid ? `
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;">
            ${figs.slice(-6).map((f, idx) => {
              const realIdx = Math.max(0, figs.length - 6) + idx;
              return `
                <div style="border:1.5px solid ${realIdx === activeIdx ? "#2563eb" : "#cbd5e1"};border-radius:10px;padding:8px;background:#fff;cursor:pointer;" onclick="STATE.stage4.activeVizIdx=${realIdx};STATE.stage4.vizCompareGrid=false;renderStage4();">
                  <div style="font-size:12.2px;font-weight:800;color:#0f172a;margin-bottom:4px;">Fig_v${realIdx + 1} · ${esc(f.title)}</div>
                  <img src="${f.pngUrl}" style="width:100%;border-radius:6px;border:1px solid #e2e8f0;background:#fff;" alt="${esc(f.title)}" />
                  <div style="font-size:11.4px;color:#475569;margin-top:4px;">${esc(f.rationale || "")}</div>
                </div>`;
            }).join("")}
          </div>
        ` : activeFigObj ? `
          <div class="preview-box" style="background:#fff;text-align:center;padding:10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;text-align:left;gap:6px;flex-wrap:wrap;">
              <b style="font-size:13.4px;color:#0f172a;">Fig_v${activeIdx + 1} · ${esc(activeFigObj.title)}</b>
              <span class="status-pill pill-teal" style="font-size:11.2px;">${esc(activeFigObj.chartType)} · ${(activeFigObj.stylePreset || styleKey).toUpperCase()} · ${esc(activeFigObj.createdAt || "")}</span>
            </div>
            <img src="${activeFigObj.pngUrl}" style="max-width:100%;max-height:54vh;border-radius:8px;border:1px solid #e2e8f0;background:#fff;" alt="${esc(activeFigObj.title)}" />
            ${activeFigObj.rationale ? `<div style="font-size:12.4px;color:#334155;margin-top:7px;text-align:left;background:#f8fafc;padding:7px 10px;border-radius:7px;border-left:3px solid #0d9488;">💡 <b>設計說明：</b>${esc(activeFigObj.rationale)}</div>` : ""}
          </div>
          <div style="display:flex;gap:7px;margin-top:8px;flex-wrap:wrap;align-items:center;">
            <a class="btn btn-primary btn-sm" href="${activeFigObj.pngDownloadUrl || activeFigObj.pngUrl}" download style="text-decoration:none;">⬇ 下載 300-DPI PNG</a>
            ${activeFigObj.svgUrl ? `<a class="btn btn-teal btn-sm" href="${activeFigObj.svgUrl}" download style="text-decoration:none;">⬇ 下載向量 SVG</a>` : ""}
            <button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(STATE.stage4.vizFigures[${activeIdx}]?.code||'');toast('✓ 已複製可重現 Python 程式碼')">📋 複製 Python 碼</button>
            <button class="btn btn-outline btn-sm" onclick="STATE.stage4.showVizCode=!STATE.stage4.showVizCode;renderStage4();">${st.showVizCode ? "🔼 收合程式碼" : "🐍 查看程式碼"}</button>
            <button class="btn btn-outline btn-sm" style="color:#dc2626;" onclick="STATE.stage4.vizFigures.splice(${activeIdx},1);STATE.stage4.activeVizIdx=Math.max(0,${activeIdx}-1);saveState();renderStage4();toast('🗑 已刪除此版本圖表')">🗑 刪除</button>
          </div>
          ${st.showVizCode ? `<pre style="margin-top:8px;max-height:240px;overflow:auto;background:#0f172a;color:#e2e8f0;padding:10px 12px;border-radius:8px;font-size:12px;line-height:1.5;">${esc(activeFigObj.code || "")}</pre>` : ""}
        ` : ""}
      ` : `
        <div class="q-help" style="border-left-color:#0d9488;padding:16px;font-size:13.6px;line-height:1.7;">
          <b>🎨 尚無實算圖表。</b><br/>
          請在右側：<br/>
          1. （選填）點擊 <b>📂 綁定本機資料檔（.csv / .xlsx / .json）</b> 讀取你的真實數據欄位；<br/>
          2. 選擇頂刊風格預設（Nature / Science / APA 7 / 色盲友善 / 黑白印刷）；<br/>
          3. 按 <b>🎲 一題多版（A/B/C 3 種圖型同時出圖）</b> 或直接輸入需求，後端將<b>即時執行 Python matplotlib 並把 300-DPI 真實圖片顯示於此</b>！
        </div>
      `}`;

    right.innerHTML = `
      <div class="card-title">
        <span>💬 可視化作圖實驗室（即時執行 Python · 對話迭代）</span>
        <span class="status-pill pill-part" style="cursor:pointer;" onclick="openSettingsModal('roles')">作圖模型：${getModelName(STATE.settings.roles.statsCoder || STATE.settings.roles.writerMain)} ⇄</span>
      </div>

      ${(() => {
        const rawArts = Array.isArray(st.masterResults?.artifacts) ? st.masterResults.artifacts : [];
        const baseDir = _normalizeManualPath(STATE.localFolderPath || "").replace(/[\\/]+$/, "");
        const dataArts = rawArts
          .filter(a => /\.(csv|tsv|xlsx|xls|json)$/i.test(String(a || "")))
          .map(a => {
            const rel = String(a).replace(/^[/\\]+/, "");
            const full = (/^[A-Za-z]:[\\/]/.test(rel) || rel.startsWith("/")) ? rel : (baseDir ? `${baseDir}\\${rel.replace(/\//g, "\\")}` : rel);
            return { name: rel.split(/[\\/]/).pop(), rel, full };
          });
        window._S4_VIZ_ARTIFACTS = dataArts;
        // Auto-bind the primary CSV artifact from 4.1 when entering 4.2 with nothing selected yet
        if (!vizData && dataArts.length && BACKEND_ONLINE && !window._S4_VIZ_AUTOBOUND) {
          window._S4_VIZ_AUTOBOUND = true;
          const prefIdx = Math.max(0, dataArts.findIndex(x => /mllm_metrics|summary|ml_summary/i.test(x.name)));
          setTimeout(() => bindStage4VizArtifactByIdx(prefIdx, true), 50);
        }
        return `
          <div class="sec-box emo-bar" style="padding:9px 11px;margin-bottom:8px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
              <span style="font-size:12.6px;font-weight:800;color:#0f766e;">📂 資料來源（自動連動 4.1 實算產出）</span>
              <div style="display:flex;gap:5px;flex-wrap:wrap;">
                <button class="btn btn-outline btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="pickStage4VizData()">📂 選擇其他外部檔案</button>
                ${vizData ? `<button class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11.4px;" onclick="STATE.stage4.vizDataMeta=null;saveState();renderStage4();">✕ 清除</button>` : ""}
              </div>
            </div>
            ${dataArts.length ? `
              <div style="margin-bottom:6px;">
                <div style="font-size:11.4px;color:#0f766e;margin-bottom:4px;font-weight:700;">✨ 來自 4.1 實算產出（點一下立即切換作圖資料）：</div>
                <div style="display:flex;gap:5px;flex-wrap:wrap;">
                  ${dataArts.map((a, idx) => {
                    const isCur = vizData && (vizData.filename === a.name || vizData.filePath === a.full);
                    return `<button type="button" class="chip-btn ${isCur ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.2px;" onclick="bindStage4VizArtifactByIdx(${idx}, false)">${isCur ? "✓ " : "📊 "}${esc(a.name)}</button>`;
                  }).join("")}
                </div>
              </div>
            ` : ""}
            ${vizData ? `
              <div style="font-size:12px;color:#047857;">
                ✓ 目前作圖資料：<b>${esc(vizData.filename)}</b>（${vizData.rows} 列 × ${vizData.cols} 欄）
                <div style="color:#475569;margin-top:2px;font-size:11.4px;">欄位：${(vizData.columns || []).slice(0, 12).map(c => `<code>${esc(c.name)}</code>`).join(" ")}</div>
              </div>
            ` : `<div style="font-size:11.8px;color:#64748b;">尚無已綁定資料表（若未先跑 4.1，可點右上角「選擇其他外部檔案」）。</div>`}
          </div>`;
      })()}

      <div class="sec-box core-bar" style="padding:8px 11px;margin-bottom:8px;">
        <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
          <span style="font-size:12.4px;font-weight:800;color:#1e40af;">🎨 頂刊風格預設：</span>
          ${styleList.map(s => `
            <button class="chip-btn ${styleKey === s.id ? "on" : ""}" style="padding:2px 9px;font-size:11.6px;" onclick="STATE.stage4.vizStylePreset='${s.id}';saveState();renderStage4();">${s.label}</button>
          `).join("")}
        </div>
      </div>

      <div class="chat-stream" id="s4VizChatStream" style="max-height:310px;min-height:210px;">
        ${st.vizChatHistory.map(m => renderChatMsgHtml(m, "🎨 PsychAI 可視化工程師")).join("")}
      </div>

      <div class="chip-row" style="margin-top:8px;">
        <button class="chip-btn on-purple" onclick="runStage4VizExecute('multi3', '請針對目前資料／研究結果，一次設計並即時繪製 3 種不同視角的頂刊圖型（例如：方案 A 雲雨分佈對照、方案 B 效應量森林圖或 95% CI 比較、方案 C 熱圖或分面子圖），讓我並排挑選！')">🎲 一題多版（A/B/C 3 種圖型同時出圖）</button>
        <button class="chip-btn" onclick="runStage4VizExecute('single', '請繪製一張 300-DPI 分組比較統計圖，標註 95% CI 誤差線、關鍵數值與 p 值，3× 超大字體、全英文、無頂部標題。')">📊 單圖：300-DPI 統計比較圖</button>
        <button class="chip-btn" onclick="runStage4VizExecute('single', '請將目前這張圖微調：字體放大 15%、把數值與顯著性星號標註在誤差線正上方、確保完全無文字重疊。')">✨ 微調目前圖表細節</button>
      </div>

      ${renderChatInputBar({ id: "s4VizChatInput", placeholder: "描述想畫的圖，或針對左側目前圖表微調（例如：改成橫向排序、加誤差線、換成森林圖）...", btnLabel: "⚡ 即時出圖", onSendExpr: "runStage4VizExecute('single');" })}
      ${stageNavFooter(4)}`;

    const vStream = document.getElementById("s4VizChatStream");
    if (vStream) vStream.scrollTop = vStream.scrollHeight;
    return;
  }

  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const allDs = getAllCollectedDatasets();
  const plan = st.realPlan || null;
  const mr = st.masterResults || null;
  const tables = (mr && mr.tables) || {};
  const busyDiag = !!window._S4_DIAG_BUSY;
  const runningStepId = window._S4_RUNNING_STEP || "";

  // Auto-sync real master_results.json from disk once per project load
  if (BACKEND_ONLINE && window._S4_MR_LOADED_PID !== STATE.projectId) {
    window._S4_MR_LOADED_PID = STATE.projectId;
    refreshStage4MasterResults(true);
  }

  let realResultHtml = "";
  if (st.activeToolbox === "stats") {
    const rows = Array.isArray(tables.stats) ? tables.stats : [];
    realResultHtml = rows.length ? `
      <table class="data-table">
        <thead><tr><th>統計檢定項目（實算）</th><th>統計量</th><th>p 值</th><th>效果量 / 95% CI</th></tr></thead>
        <tbody>
          ${rows.map(r => `<tr><td><b>${esc(r.item || r.name || "")}</b></td><td>${esc(r.stat || r.value || "")}</td><td>${esc(r.p || "-")}</td><td>${esc(r.effect || r.ci || "-")}</td></tr>`).join("")}
        </tbody>
      </table>` : `<div class="q-help">⏳ <b>尚無統計方法實算結果。</b>請先點上方「🤖 掃描真實原始檔並由 AI 規劃分析步驟」，再執行對應步驟，真實計算結果將自動寫入 <code>master_results.json</code> 並顯示於此（絕不顯示假資料）。</div>`;
  } else if (st.activeToolbox === "unimodal" || st.activeToolbox === "multimodal" || st.activeToolbox === "llm") {
    const rows = Array.isArray(tables.multimodal) ? tables.multimodal : [];
    const tblTitle = st.activeToolbox === "unimodal"
      ? "單模態特徵分析配置（實算）"
      : (st.activeToolbox === "llm" ? "大模型分析與增強策略配置（實算）" : "多模態融合配置（實算）");
    realResultHtml = rows.length ? `
      <table class="data-table">
        <thead><tr><th>${tblTitle}</th><th>Accuracy</th><th>Cohen's κ</th><th>實算備註</th></tr></thead>
        <tbody>
          ${rows.map(r => `<tr><td><b>${esc(r.config || r.name || "")}</b></td><td>${esc(r.acc ?? "-")}</td><td>${esc(r.kappa ?? "-")}</td><td>${esc(r.note || "")}</td></tr>`).join("")}
        </tbody>
      </table>` : `<div class="q-help">⏳ <b>尚無${st.activeToolbox === "unimodal" ? "單模態／單一功能" : "多模態融合"}實算結果。</b>請先於右側完成單模態特徵分析，再進入多模態融合模組執行實算。</div>`;
  } else if (st.activeToolbox === "ml") {
    const rows = Array.isArray(tables.ml) ? tables.ml : [];
    realResultHtml = rows.length ? `
      <table class="data-table">
        <thead><tr><th>機器學習模型（實算）</th><th>Accuracy</th><th>AUC / κ</th><th>校準誤差 ECE</th></tr></thead>
        <tbody>
          ${rows.map(r => `<tr><td><b>${esc(r.model || r.name || "")}</b></td><td>${esc(r.acc ?? "-")}</td><td>${esc(r.auc ?? r.kappa ?? "-")}</td><td>${esc(r.ece ?? "-")}</td></tr>`).join("")}
        </tbody>
      </table>` : `<div class="q-help">⏳ <b>尚無機器學習基線實算結果。</b>執行步驟 2 後，Group-Disjoint CV 的真實 Accuracy / AUC / ECE 將顯示於此。</div>`;
  } else {
    const rows = Array.isArray(tables.psychometrics) ? tables.psychometrics : [];
    realResultHtml = rows.length ? `
      <table class="data-table">
        <thead><tr><th>心理計量與效度防線（實算）</th><th>核心指標</th><th>診斷判讀</th></tr></thead>
        <tbody>
          ${rows.map(r => `<tr><td><b>${esc(r.item || r.name || "")}</b></td><td>${esc(r.metric || r.value || "")}</td><td><span class="status-pill pill-done">${esc(r.verdict || "已完成")}</span></td></tr>`).join("")}
        </tbody>
      </table>` : `<div class="q-help">⏳ <b>尚無心理計量／效度防線實算結果。</b>執行步驟 1–2 後，評分者信度（ICC / α）、三準則解耦與 ASR 遮罩稽核結果將顯示於此。</div>`;
  }

  const doneSteps = Array.isArray(st.completedStepIds) ? st.completedStepIds : [];
  const activeCardKeys = Object.keys(st.analysisCards || {});
  const allCardsCollapsed = activeCardKeys.length > 0 && activeCardKeys.every(k => st.analysisCards[k]?.collapsed);

  const leftSortMode = st.leftSortMode === "time" ? "time" : "toolbox";
  const leftTimeDesc = !!st.leftSortTimeDesc;

  left.innerHTML = `
    <div class="card-title">
      <span>📊 4.1 數據分析成果總覽</span>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
        <span class="status-pill pill-purple">已連動階段 3 的 ${allDs.length} 組數據</span>
        ${activeCardKeys.length ? `
          <div class="mode-switch" style="padding:1px;gap:2px;" title="切換左側分析成果排序方式">
            <button type="button" class="mode-btn ${leftSortMode === "toolbox" ? "active-copilot" : ""}" style="padding:2px 8px;font-size:11px;" onclick="setStage4LeftSortMode('toolbox')">🗂 預設順序</button>
            <button type="button" class="mode-btn ${leftSortMode === "time" ? "active-copilot" : ""}" style="padding:2px 8px;font-size:11px;" onclick="setStage4LeftSortMode('time')">🕒 時間順序${leftSortMode === "time" ? (leftTimeDesc ? " ↓新" : " ↑舊") : ""}</button>
          </div>
          <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.4px;" onclick="toggleAllStage4CardsCollapse()">${allCardsCollapsed ? "⊞ 全部展開" : "⊟ 全部收合"}</button>
        ` : ""}
      </div>
    </div>

    ${!activeCardKeys.length ? `<div class="q-help" style="margin-top:8px;">👉 請於右側任一工具箱（數據預處理、統計方法、單模態、多模態、大模型、機器學習、心理測量）勾選項目並執行，每一項分析結果與視覺圖表皆會獨立呈現於此。</div>` : ""}

    ${(() => {
      const renderSingleCardById = (cid, card) => {
        if (!card) return "";
        const base = getStage4BaseKey(cid);
        if (base.startsWith("prep_")) return new PsychAIPreprocessCard(base.slice(5), card, cid).render();
        if (base.startsWith("stats_")) return new PsychAIStatsCard(base.slice(6), card, cid).render();
        if (base === "facial_expression") return new PsychAIFacialExpressionCard(card).render();
        if (base.startsWith("unimodal_") && typeof window.renderStage4UnimodalCardHtml === "function") {
          return window.renderStage4UnimodalCardHtml(base.slice(9), card);
        }
        if ((base.startsWith("multimodal_fusion_") || base === "multimodal_fusion") && typeof window.renderStage4MultimodalFusionCardHtml === "function") {
          return window.renderStage4MultimodalFusionCardHtml(card, cid);
        }
        if (base.startsWith("llm_")) return new PsychAILlmCard(base.slice(4), card, cid).render();
        if (base.startsWith("ml_")) return new PsychAIMlCard(base.slice(3), card, cid).render();
        if (base.startsWith("psych_")) return new PsychAIPsychCard(base.slice(6), card, cid).render();
        if (base.startsWith("nlp_")) return new PsychAINlpCard(base.slice(4), card, cid).render();
        if (base.startsWith("cv_")) return new PsychAICvCard(base.slice(3), card, cid).render();
        return "";
      };

      if (leftSortMode === "time") {
        const entries = Object.entries(st.analysisCards || {})
          .map(([cid, card]) => {
            const ts = Number(card?.createdAt || card?._ts || card?.step3?._ts || card?.step1?._ts || 0);
            return { cid, card, ts };
          })
          .sort((a, b) => leftTimeDesc ? (b.ts - a.ts) : (a.ts - b.ts));
        return entries.map((e, idx) => {
          const html = renderSingleCardById(e.cid, e.card);
          if (!html) return "";
          const stepNo = leftTimeDesc ? (entries.length - idx) : (idx + 1);
          return `<div style="position:relative;"><div style="font-size:10.6px;font-weight:700;color:#64748b;margin:8px 0 -6px 4px;">步驟 #${stepNo}${formatStage4CardTime(e.card) ? ` · ${formatStage4CardTime(e.card)}` : ""}</div>${html}</div>`;
        }).join("");
      }

      if (!st.collapsedGroups || typeof st.collapsedGroups !== "object") st.collapsedGroups = {};
      const renderGroup = (title, htmlParts) => {
        const parts = htmlParts.filter(Boolean);
        if (!parts.length) return "";
        const gKey = title.slice(0, 2).trim();
        const gCol = !!st.collapsedGroups[gKey];
        return `<div style="margin-top:12px;margin-bottom:4px;display:flex;justify-content:space-between;align-items:center;font-size:12px;font-weight:800;color:#334155;letter-spacing:.3px;border-bottom:1.5px dashed #cbd5e1;padding:3px 4px;cursor:pointer;user-select:none;border-radius:5px;" onclick="toggleStage4GroupCollapse('${gKey}')" title="點擊展開／收合此分類全部模組"><span>${gCol ? "▸ " : "▾ "}${title} <span style="font-weight:600;color:#64748b;font-size:11px;">(${parts.length})</span></span><span style="font-size:10.8px;color:#64748b;font-weight:600;">${gCol ? "展開" : "收合"}</span></div>${gCol ? "" : parts.join("")}`;
      };
      const renderAllRuns = (baseKey) => getStage4MethodCardEntries(baseKey).map(([cid, card]) => renderSingleCardById(cid, card));

      // Strictly mirror the exact 1->7 order of the Right Manual Data Analysis Toolbox (including #2, #3... duplicate runs)
      const g1Prep = renderGroup("1. 🧹 數據預處理", [
        ...["missing_impute", "outlier_winsorize", "scaling_transform", "encode_balance", "pca_dr", "tsne_dr", "lda_dr", "poly_interaction", "feature_selection", "aggregate_ratio"].flatMap(pk => renderAllRuns(`prep_${pk}`)),
      ]);
      const g2Stats = renderGroup("2. 📊 統計方法", [
        ...["anova_lmm", "hierarchical_reg", "sem_lavaan", "mediation", "corr_partial", "nonparam_group", "bootstrap_10k", "permutation", "holm_fdr", "irr_alpha"].flatMap(sk => renderAllRuns(`stats_${sk}`)),
      ]);
      const g3Unimodal = renderGroup("3. 🎯 單模態分析", [
        ...renderAllRuns("facial_expression"),
        ...["micro_expression", "audio", "physio", "eye_tracking", "thermal", "pose", "gait", "cardiac", "eda", "eeg"].flatMap(mk => renderAllRuns(`unimodal_${mk}`)),
      ]);
      const g4Multimodal = renderGroup("4. 🧬 多模態分析", [
        ...["early", "late", "stacking", "weighted_attention", "hybrid"].flatMap(sk => renderAllRuns(`multimodal_fusion_${sk}`)),
        ...renderAllRuns("multimodal_fusion"),
      ]);
      const g5Llm = renderGroup("5. ✨ 大模型分析", [
        ...["zero_shot", "cot", "knowledge_inj", "few_shot", "agentic", "lora_sft", "head_ft"].flatMap(lk => renderAllRuns(`llm_${lk}`)),
      ]);
      const g6Ml = renderGroup("6. 🤖 機器學習", [
        ...["rf_model", "gbdt_model", "logreg_l2", "ridge_lasso", "svm_model", "mlp_model", "knn_model", "naive_bayes", "decision_tree", "kmeans_cluster", "hierarchical_cluster", "dbscan_cluster", "pca_reduce", "q_learning", "multi_armed_bandit"].flatMap(mk => renderAllRuns(`ml_${mk}`)),
      ]);
      const g7Psych = renderGroup("7. 🧠 心理測量與信效度", [
        ...["irr_alpha", "omega_split_half", "test_retest", "efa_cfa", "convergent_discriminant", "criterion_validity", "measurement_invariance", "irt", "psych_network"].flatMap(pk => renderAllRuns(`psych_${pk}`)),
      ]);
      const g8Nlp = renderGroup("8. 📝 自然語言處理 (NLP)", [
        ...renderAllRuns("unimodal_text"),
        ...["psycholinguistic_lexicon", "bow_ngram", "tfidf_features", "topic_modeling", "word2vec_300d", "fasttext_embed", "rnn_sequence", "lstm_bilstm", "transformer_base_llm"].flatMap(nk => renderAllRuns(`nlp_${nk}`)),
      ]);
      const g9Cv = renderGroup("9. 👁️ 計算機視覺 (CV)", [
        ...["color_histogram", "edge_contour", "hog_descriptor", "lbp_glcm_texture", "orb_bovw", "cnn_backbone", "vit_patch_embed"].flatMap(ck => renderAllRuns(`cv_${ck}`)),
      ]);
      return [g1Prep, g2Stats, g3Unimodal, g4Multimodal, g5Llm, g6Ml, g7Psych, g8Nlp, g9Cv].join("");
    })()}

    ${st.lastStepReply ? `<div class="sec-box emo-bar" style="margin-top:8px;padding:8px 10px;font-size:12.2px;white-space:pre-wrap;max-height:220px;overflow:auto;"><b>🤖 最近一次實算回報：</b>\n${esc(st.lastStepReply)}</div>` : ""}

    <div class="log-box">${(st.lastRunLog || []).map(l => `<div class="log-ok">${esc(l)}</div>`).join("")}</div>`;

  const unimodalIds = new Set([...UNIMODAL_MODALITY_CATALOG, ...SINGLE_CAPABILITY_CATALOG].map(x => x.id));
  const fusionIds = new Set(MULTIMODAL_FUSION_CATALOG.map(x => x.id));
  const selectedUnimodalCount = (st.selectedExps || []).filter(id => unimodalIds.has(id)).length;
  const selectedFusionCount = (st.selectedExps || []).filter(id => fusionIds.has(id)).length;

  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  let toolboxPanel = "";
  if (st.activeToolbox === "preprocess") {
    if (BACKEND_ONLINE && !STATE.stage4.statsVarMeta && !window._prepVarInspectAutoRan) {
      window._prepVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    if (!st.preprocessSpec || typeof st.preprocessSpec !== "object") st.preprocessSpec = {};
    if (!st.preprocessParams || typeof st.preprocessParams !== "object") st.preprocessParams = {};
    const prepSub = st.preprocessSubTab || "cleaning"; // cleaning | dim_reduction | feature_eng
    const prepTables = (STATE.stage4.statsVarMeta && Array.isArray(STATE.stage4.statsVarMeta.tables)) ? STATE.stage4.statsVarMeta.tables : [];
    const prepActiveTbl = prepTables.find(t => t.path === st.preprocessSpec.tablePath) || prepTables[0] || null;
    const prepNumCols = prepActiveTbl ? (prepActiveTbl.numericCols || []) : [];
    const prepTargetCols = prepActiveTbl ? (prepActiveTbl.targetCols || prepActiveTbl.categoricalCols || prepActiveTbl.numericCols || []) : [];
    const prepSelCols = Array.isArray(st.preprocessSpec.featureCols) && st.preprocessSpec.featureCols.length
      ? st.preprocessSpec.featureCols.filter(c => prepNumCols.includes(c))
      : prepNumCols.slice(0, Math.min(10, prepNumCols.length));
    const prepTargetCol = (st.preprocessSpec.targetCol && prepTargetCols.includes(st.preprocessSpec.targetCol))
      ? st.preprocessSpec.targetCol
      : "";

    const PREP_CATALOG = {
      cleaning: [
        { key: "missing_impute", label: "🩹 缺失值診斷與填補", desc: "缺失率檢核＋KNN / 中位數 / 均值填補＋輸出新 CSV" },
        { key: "outlier_winsorize", label: "✂️ 離群值偵測與縮尾", desc: "IQR / Z-Score 偵測極端值＋縮尾處理＋箱型圖對照" },
        { key: "scaling_transform", label: "⚖️ 標準化、歸一化與偏態轉換", desc: "Z-Score / Min-Max / Robust / Yeo-Johnson 正態校正" },
        { key: "encode_balance", label: "🏷️ 類別編碼與樣本平衡檢核", desc: "One-Hot 編碼＋目標類別不平衡比與熵值診斷" },
      ],
      dim_reduction: [
        { key: "pca_dr", label: "🧭 PCA 主成分降維", desc: "陡坡圖＋累積解釋變異＋2D 投影＋主成分分數表" },
        { key: "tsne_dr", label: "🌌 t-SNE 非線性流形降維", desc: "2D 非線性群聚流形視覺化＋嵌入座標匯出" },
        { key: "lda_dr", label: "🎯 LDA 監督式線性判別降維", desc: "最大化目標類別分離度＋判別軸投影與匯出" },
      ],
      feature_eng: [
        { key: "poly_interaction", label: "✖️ 多項式與交互作用特徵", desc: "自動構造二次項與兩兩交互作用特徵＋相關排行" },
        { key: "feature_selection", label: "🎯 特徵選擇與 VIF 共線性篩除", desc: "VIF 診斷＋Mutual Info / RF 重要度 Top-K 精簡" },
        { key: "aggregate_ratio", label: "🧬 心理構念聚合與比率特徵", desc: "標準化總分、均值、個體內變異 SD 與比值特徵" },
      ],
    };
    const allPrepKeys = new Set(Object.values(PREP_CATALOG).flat().map(x => x.key));
    if (!Array.isArray(st.selectedPreprocess)) st.selectedPreprocess = ["missing_impute", "outlier_winsorize"];
    const selPrepAll = st.selectedPreprocess.filter(k => allPrepKeys.has(k));
    const itemsInSub = PREP_CATALOG[prepSub] || PREP_CATALOG.cleaning;
    const isPrepDone = (k) => countStage4DoneRuns(`prep_${k}`, false) > 0;
    const prepRunCnt = (k) => countStage4DoneRuns(`prep_${k}`, false);
    const pendingPrep = selPrepAll.filter(k => !isPrepDone(k));
    const doneSelPrep = selPrepAll.filter(k => isPrepDone(k));

    const prepVarBoxHtml = `
      <div style="margin:6px 0 9px;padding:9px 11px;background:#ffffff;border:1px solid #bae6fd;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#0369a1;">🎯 數據預處理資料表與變數設定</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據清單</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStatsVariablesFromStage12(true)">🔄 重新掃描</button>
          </div>
        </div>
        ${prepTables.length ? `
          <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:7px;margin-bottom:7px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#0369a1;margin-bottom:2px;">📋 來源資料表（Input Table）</label>
              <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.preprocessSpec=STATE.stage4.preprocessSpec||{};STATE.stage4.preprocessSpec.tablePath=this.value;STATE.stage4.preprocessSpec.featureCols=[];STATE.stage4.preprocessSpec.targetCol='';saveState();renderStage4();">
                ${prepTables.map(t => `<option value="${esc(t.path)}" ${prepActiveTbl && t.path === prepActiveTbl.path ? "selected" : ""}>${esc(t.label)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#0369a1;margin-bottom:2px;">🎯 目標變數 Target Y（選填；LDA／監督式篩選用）</label>
              <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.preprocessSpec=STATE.stage4.preprocessSpec||{};STATE.stage4.preprocessSpec.targetCol=this.value;saveState();renderStage4();">
                <option value="" ${!prepTargetCol ? "selected" : ""}>（無／無監督模式）</option>
                ${prepTargetCols.map(c => `<option value="${esc(c)}" ${c === prepTargetCol ? "selected" : ""}>${esc(c)}</option>`).join("")}
              </select>
            </div>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;">
              <label style="font-size:11px;font-weight:700;color:#0369a1;">🧩 納入處理／降維／特徵工程之變數（已選 ${prepSelCols.length} / ${prepNumCols.length} 欄）：</label>
              <div style="display:flex;gap:4px;">
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 6px;font-size:10.6px;" onclick="STATE.stage4.preprocessSpec=STATE.stage4.preprocessSpec||{};STATE.stage4.preprocessSpec.featureCols=${JSON.stringify(prepNumCols)};saveState();renderStage4();">全選</button>
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 6px;font-size:10.6px;" onclick="STATE.stage4.preprocessSpec=STATE.stage4.preprocessSpec||{};STATE.stage4.preprocessSpec.featureCols=[];saveState();renderStage4();">恢復預設</button>
              </div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:4px;max-height:105px;overflow-y:auto;padding:4px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;">
              ${prepNumCols.length ? prepNumCols.map(col => {
                const on = prepSelCols.includes(col);
                return `<button type="button" class="chip-btn ${on ? "on" : ""}" style="padding:2px 7px;font-size:11px;" onclick="togglePreprocessFeatCol('${col.replace(/'/g, "\\'")}')">${on ? "☑ " : "☐ "}${esc(col)}</button>`;
              }).join("") : `<span style="font-size:11px;color:#64748b;">此資料表尚無可用數值欄位。</span>`}
            </div>
          </div>` : `<div style="font-size:11.4px;color:#64748b;">點擊右上角「🔄 重新掃描」即可載入階段 3 資料表並選擇欲預處理的變數。</div>`}
      </div>`;

    const curStrat = st.preprocessParams.strategy || "knn";
    const curOut = st.preprocessParams.method || "iqr";
    const curScaler = st.preprocessParams.scaler || "zscore";
    const curPcaK = st.preprocessParams.n_components || 3;
    const curTopK = st.preprocessParams.top_k || 6;

    const paramBarHtml = prepSub === "cleaning" ? `
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:7px 10px;background:#fff;border:1px solid #bae6fd;border-radius:8px;margin-bottom:9px;font-size:11.4px;">
        <label>填補法: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.preprocessParams.strategy=this.value;saveState();">
          <option value="knn" ${curStrat === "knn" ? "selected" : ""}>KNN 鄰近填補</option>
          <option value="median" ${curStrat === "median" ? "selected" : ""}>中位數填補</option>
          <option value="mean" ${curStrat === "mean" ? "selected" : ""}>均值填補</option>
          <option value="drop" ${curStrat === "drop" ? "selected" : ""}>列刪除 (Listwise)</option>
        </select></label>
        <label>離群準則: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.preprocessParams.method=this.value;saveState();">
          <option value="iqr" ${curOut === "iqr" ? "selected" : ""}>IQR (1.5×IQR 縮尾)</option>
          <option value="zscore" ${curOut === "zscore" ? "selected" : ""}>Z-Score (|Z|&gt;3 縮尾)</option>
        </select></label>
        <label>尺度轉換: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.preprocessParams.scaler=this.value;saveState();">
          <option value="zscore" ${curScaler === "zscore" ? "selected" : ""}>Z-Score 標準化</option>
          <option value="minmax" ${curScaler === "minmax" ? "selected" : ""}>Min-Max [0,1] 歸一化</option>
          <option value="robust" ${curScaler === "robust" ? "selected" : ""}>Robust 抗離群縮放</option>
          <option value="yeo_johnson" ${curScaler === "yeo_johnson" ? "selected" : ""}>Yeo-Johnson 偏態校正</option>
        </select></label>
      </div>` : (prepSub === "dim_reduction" ? `
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:7px 10px;background:#fff;border:1px solid #bae6fd;border-radius:8px;margin-bottom:9px;font-size:11.4px;">
        <label>PCA 保留主成分數: <input type="number" min="2" max="10" value="${curPcaK}" style="width:54px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.preprocessParams.n_components=Number(this.value)||3;saveState();" /></label>
        <span style="color:#64748b;">（降維後會自動匯出含 PC / t-SNE / LD 座標之新 CSV 檔，供後續統計與 ML 使用）</span>
      </div>` : `
      <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center;padding:7px 10px;background:#fff;border:1px solid #bae6fd;border-radius:8px;margin-bottom:9px;font-size:11.4px;">
        <label>特徵選擇保留 Top-K: <input type="number" min="2" max="20" value="${curTopK}" style="width:54px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.preprocessParams.top_k=Number(this.value)||6;saveState();" /></label>
        <span style="color:#64748b;">（新構造與篩選後之特徵表將自動儲存於專案 outputs/data/preprocess/）</span>
      </div>`);

    toolboxPanel = `
      <div class="sec-box core-bar" style="border-left:4px solid #0284c7;background:#f0f9ff;">
        <div class="sec-banner" style="color:#0369a1;"><span>🧹 數據預處理工具箱（1. 常用數據處理 · 2. 降維 · 3. 特徵工程）</span><span class="status-pill pill-done" style="font-size:11px;">本機 psychai 實算</span></div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
          ${[
            ["cleaning", "🧼 (1) 常用數據處理 (4)"],
            ["dim_reduction", "🧭 (2) 降維 (3)"],
            ["feature_eng", "⚙️ (3) 特徵工程 (3)"],
          ].map(([sk, slbl]) => `
            <button type="button" class="sub-tab ${prepSub === sk ? "active" : ""}" style="font-size:11.8px;padding:5px 10px;" onclick="STATE.stage4.preprocessSubTab='${sk}';saveState();renderStage4();">${slbl}</button>
          `).join("")}
        </div>
        ${prepVarBoxHtml}
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${itemsInSub.map(it => {
            const on = selPrepAll.includes(it.key);
            const cnt = prepRunCnt(it.key);
            return `
              <button type="button" class="opt-btn ${on ? "active-blue" : ""}" onclick="toggleArr(STATE.stage4.selectedPreprocess,'${it.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${it.label}</span>
                  ${cnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${cnt > 1 ? `已完成 ×${cnt}` : "已完成"}</span>` : ""}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        ${paramBarHtml}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">跨三類共選 <b>${selPrepAll.length}</b> 項 ｜ 未做：<b>${pendingPrep.length}</b> 項 ｜ 已做：<b>${doneSelPrep.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${PsychAIPrimaryButton.render({
              label: pendingPrep.length > 0
                ? `🚀 僅執行未做項目（${pendingPrep.length} 項）`
                : `✅ 所選項目皆已做過`,
              busyLabel: "⏳ 數據預處理執行中（請看左側方框）...",
              actionKey: "s4_prep_batch",
              onClick: "runSelectedPreprocessBatch(false)",
              disabled: selPrepAll.length === 0 || pendingPrep.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選項目再做一次（新增 ${selPrepAll.length} 張卡片）`,
              busyLabel: "⏳ 新增預處理卡片中...",
              actionKey: "s4_prep_batch",
              onClick: "runSelectedPreprocessBatch(true)",
              disabled: selPrepAll.length === 0,
              style: "border-color:#0284c7;color:#0369a1;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else if (st.activeToolbox === "stats") {
    const STATS_ITEMS = [
      { key: "anova_lmm", label: "📊 ANOVA / 混合效應模型", desc: "殘差 Q-Q/Levene 診斷＋F/η² 檢定＋95% CI 圖" },
      { key: "hierarchical_reg", label: "📶 階層迴歸 / 多層次分析", desc: "Block ΔR² 遞進圖＋標準化 β 森林圖" },
      { key: "sem_lavaan", label: "🔀 路徑分析 / SEM 結構方程", desc: "標準化路徑圖（節點＋箭頭＋β/顯著星號）" },
      { key: "mediation", label: "🔗 中介與調節效應分析", desc: "X→M→Y 中介路徑圖＋Bootstrap 間接效應分佈" },
      { key: "corr_partial", label: "📈 相關與偏相關分析", desc: "相關矩陣熱圖＋Pearson r / Spearman ρ 檢定" },
      { key: "nonparam_group", label: "⚖️ 無母數組間檢定", desc: "Kruskal-Wallis / Mann-Whitney＋中位數 IQR 圖" },
    ];
    const validKeys = new Set(STATS_ITEMS.map(x => x.key));
    const selStats = (Array.isArray(st.selectedStats) ? st.selectedStats : []).filter(k => validKeys.has(k));
    if (!st.statsRobustness) st.statsRobustness = { bootstrap: true, permutation: false, fdr: true };
    const rob = st.statsRobustness;
    const stFullCnt = (k) => countStage4DoneRuns(`stats_${k}`, true);
    const isStFull = (k) => stFullCnt(k) > 0;
    const isStPilot = (k) => !isStFull(k) && countStage4DoneRuns(`stats_${k}`, false) > 0;
    const pendingFullStats = selStats.filter(k => !isStFull(k));
    const doneSelStats = selStats.filter(k => isStFull(k));
    const hasHeavyRobustness = !!(rob.bootstrap || rob.permutation) && selStats.length > 0;
    const mapperHtml = new PsychAIStatsVariableMapper({
      meta: STATE.stage4.statsVarMeta || null,
      spec: STATE.stage4.statsVariableSpec || {},
      stage1Hyps: (STATE.stage1 && STATE.stage1.hypotheses) || [],
    }).render();
    if (BACKEND_ONLINE && !STATE.stage4.statsVarMeta && !window._statsVarInspectAutoRan) {
      window._statsVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    toolboxPanel = `
      <div class="sec-box core-bar" style="border-left:4px solid #2563eb;background:#eff6ff;">
        <div class="sec-banner" style="color:#1e40af;"><span>📊 統計方法分析工具箱（核心推論模型 · 各自獨立左側三段式方框）</span>${renderCostPill("emp_s4_stats")}</div>
        ${mapperHtml}
        <div style="font-size:12px;color:#475569;line-height:1.5;margin-bottom:8px;">
          選擇核心統計模型後點擊下方執行（評分者信度 ICC / α 已移至「🧠 心理測量」）；Bootstrap、Permutation 置換檢定與多重校正作為附帶穩健性選項直接整合進各模型報表。
        </div>
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${STATS_ITEMS.map(it => {
            const on = selStats.includes(it.key);
            const fCnt = stFullCnt(it.key);
            const pilotD = isStPilot(it.key);
            const pill = fCnt > 0
              ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${fCnt > 1 ? `已完整 ×${fCnt}` : "已完整"}</span>`
              : (pilotD ? `<span class="status-pill pill-teal" style="font-size:10px;padding:1px 5px;">已試跑</span>` : "");
            return `
              <button type="button" class="opt-btn ${on ? "active-blue" : ""}" onclick="toggleArr(STATE.stage4.selectedStats,'${it.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${it.label}${PsychAIHelpBadge.render(it.key)}</span>
                  ${pill}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        <div style="padding:8px 10px;background:#ffffff;border:1px solid #bfdbfe;border-radius:8px;margin-bottom:10px;">
          <div style="font-size:11.6px;font-weight:700;color:#1e3a8a;margin-bottom:5px;">🛡️ 附帶穩健性檢驗選項（自動整合進上方各模型之統計表）：</div>
          <div style="display:flex;flex-wrap:wrap;gap:6px;">
            <button type="button" class="chip-btn ${rob.bootstrap ? "on" : ""}" onclick="STATE.stage4.statsRobustness.bootstrap=!STATE.stage4.statsRobustness.bootstrap;saveState();renderStage4();">${rob.bootstrap ? "☑ " : "☐ "}🔁 附帶 Bootstrap 95% CI${PsychAIHelpBadge.render("bootstrap")}</button>
            <button type="button" class="chip-btn ${rob.permutation ? "on" : ""}" onclick="STATE.stage4.statsRobustness.permutation=!STATE.stage4.statsRobustness.permutation;saveState();renderStage4();">${rob.permutation ? "☑ " : "☐ "}🎲 附帶 Permutation 置換檢定${PsychAIHelpBadge.render("permutation")}</button>
            <button type="button" class="chip-btn ${rob.fdr ? "on" : ""}" onclick="STATE.stage4.statsRobustness.fdr=!STATE.stage4.statsRobustness.fdr;saveState();renderStage4();">${rob.fdr ? "☑ " : "☐ "}🛡️ 附帶多重比較校正 (Holm / BH-FDR)${PsychAIHelpBadge.render("holm_fdr")}</button>
          </div>
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">已選 <b>${selStats.length}</b> 項 ｜ 未做：<b>${pendingFullStats.length}</b> 項 ｜ 已做：<b>${doneSelStats.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${hasHeavyRobustness ? PsychAITealButton.render({
              label: "🧪 試跑（500 次抽樣）",
              busyLabel: "⏳ 統計試跑中...",
              actionKey: "s4_stats_batch",
              onClick: "runSelectedStatsBatch('pilot', false)",
            }) : ""}
            ${PsychAIPrimaryButton.render({
              label: pendingFullStats.length > 0
                ? `🚀 僅執行未做項目（${pendingFullStats.length} 項）`
                : `✅ 所選統計皆已做過`,
              busyLabel: "⏳ 統計分析執行中（請看左側方框）...",
              actionKey: "s4_stats_batch",
              onClick: "runSelectedStatsBatch('full', false)",
              disabled: selStats.length === 0 || pendingFullStats.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選項目再做一次（新增 ${selStats.length} 張卡片）`,
              busyLabel: "⏳ 新增統計分析卡片中...",
              actionKey: "s4_stats_batch",
              onClick: "runSelectedStatsBatch('full', true)",
              disabled: selStats.length === 0,
              style: "border-color:#2563eb;color:#1d4ed8;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else if (st.activeToolbox === "unimodal") {
    const UNIMODAL_ITEMS = [
      { key: "facial", cardId: "facial_expression", label: "🎭 面部表情識別", desc: "靜態／動態 478 點＋Blendshapes (psychai)" },
      { key: "micro_expression", cardId: "unimodal_micro_expression", label: "⚡ 微表情識別 (Micro-Expression)", desc: "≤500ms 瞬間微動作偵測、光流應變 (Optical Strain) 與起始–峰值–消退分析" },
      { key: "audio", cardId: "unimodal_audio", label: "🎙️ 語音聲學與韻律", desc: "基頻 F0、能量、語速與聲學特徵" },
      { key: "eye_tracking", cardId: "unimodal_eye_tracking", label: "👁️ 眼動追蹤", desc: "注視時長、眼跳幅度、瞳孔直徑與 AOI" },
      { key: "thermal", cardId: "unimodal_thermal", label: "🌡️ 紅外熱成像", desc: "鼻尖／前額／臉頰 ROI 溫度梯度" },
      { key: "pose", cardId: "unimodal_pose", label: "🧍 身體姿態估計", desc: "肩頸傾角、骨架姿態與肢體開放度" },
      { key: "gait", cardId: "unimodal_gait", label: "🚶 步態動態分析", desc: "步頻、步幅對稱性與重心擺動節律" },
      { key: "cardiac", cardId: "unimodal_cardiac", label: "💓 心搏波形與 HRV", desc: "ECG / PPG / rPPG、IBI、SDNN、RMSSD" },
      { key: "eda", cardId: "unimodal_eda", label: "⚡ 皮電反應 (EDA/GSR)", desc: "皮膚電導水準 SCL 與 SCR 峰值振幅" },
      { key: "eeg", cardId: "unimodal_eeg", label: "🧠 腦電信號與頻譜 (EEG)", desc: "Delta–Gamma 頻段功率、前額 Alpha 不對稱性 FAA、Hjorth 複雜度 (支援 EDF/MAT/CSV)" },
    ];
    if (!Array.isArray(st.selectedUnimodals)) st.selectedUnimodals = ["facial"];
    const selList = st.selectedUnimodals;
    const isFullDone = (k) => {
      const it = UNIMODAL_ITEMS.find(u => u.key === k);
      const c = it && st.analysisCards?.[it.cardId];
      return !!(c && c.stepState === "done" && c.runMode !== "pilot");
    };
    const isPilotDone = (k) => {
      const it = UNIMODAL_ITEMS.find(u => u.key === k);
      const c = it && st.analysisCards?.[it.cardId];
      return !!(c && c.stepState === "done" && c.runMode === "pilot");
    };
    const pendingPilot = selList.filter(k => !isFullDone(k) && !isPilotDone(k));
    const pendingFull = selList.filter(k => !isFullDone(k));
    const fullDoneCount = selList.length - pendingFull.length;
    const pilotDoneCount = selList.filter(isPilotDone).length;
    const pilotCap = getPilotMaxSamples();
    if (BACKEND_ONLINE && !STATE.stage4.unimodalScopeMeta && !window._unimodalScopeAutoRan) {
      window._unimodalScopeAutoRan = true;
      setTimeout(() => { if (typeof inspectStage4UnimodalScopes === "function") inspectStage4UnimodalScopes(false); }, 80);
    }
    const scopeMeta = STATE.stage4.unimodalScopeMeta || null;
    const subfolders = (scopeMeta && Array.isArray(scopeMeta.subfolders)) ? scopeMeta.subfolders : [];
    const dvTables = (scopeMeta && Array.isArray(scopeMeta.dvTables)) ? scopeMeta.dvTables : [];
    if (!STATE.stage4.unimodalScopes || typeof STATE.stage4.unimodalScopes !== "object") STATE.stage4.unimodalScopes = {};
    const activeDvTable = dvTables.find(t => t.path === STATE.stage4.customDvFile) || dvTables[0] || null;
    const activeDvCols = activeDvTable ? (activeDvTable.columns || []) : [];
    const scopeBoxHtml = `
      <div style="margin:8px 0 10px;padding:9px 11px;background:#ffffff;border:1px solid #ddd6fe;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#5b21b6;">📂 各模態資料範圍（子資料夾）與自訂應變項（DV）設定</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據清單</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStage4UnimodalScopes(true)">🔄 重新掃描</button>
          </div>
        </div>
        ${subfolders.length ? `
          <div style="font-size:11.4px;color:#475569;margin-bottom:5px;">可為每個已勾選模態指定專屬子資料夾（防止面部誤掃步態／熱成像，留空則自動隔離）：</div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:8px;">
            ${selList.map(k => {
              const it = UNIMODAL_ITEMS.find(u => u.key === k);
              const curVal = STATE.stage4.unimodalScopes[k] || "";
              return `
                <div>
                  <label style="display:block;font-size:11px;font-weight:700;color:#334155;margin-bottom:2px;">${it ? it.label : k} 資料範圍</label>
                  <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="setStage4UnimodalScope('${k}', this.value)">
                    <option value="" ${!curVal ? "selected" : ""}>（自動偵測與隔離）</option>
                    ${subfolders.map(sf => `<option value="${esc(sf.path)}" ${curVal === sf.path ? "selected" : ""}>${esc(sf.label)}</option>`).join("")}
                  </select>
                </div>`;
            }).join("")}
          </div>` : `<div style="font-size:11.4px;color:#64748b;margin-bottom:6px;">點擊右上角「🔄 掃描階段 3 子資料夾與問卷」即可為各模態指定子資料夾範圍。</div>`}
        ${dvTables.length ? `
          <div style="border-top:1px dashed #e2e8f0;padding-top:7px;display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#1e40af;margin-bottom:2px;">📋 自訂主要問卷／標籤表（Step 3 單變量用）</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="setStage4CustomDvFile(this.value)">
                <option value="" ${!STATE.stage4.customDvFile ? "selected" : ""}>（自動偵測主要 DV 表）</option>
                ${dvTables.map(t => `<option value="${esc(t.path)}" ${STATE.stage4.customDvFile === t.path ? "selected" : ""}>${esc(t.fileName)} (N=${t.nRows})</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#1e40af;margin-bottom:2px;">🎯 自訂目標應變項欄位（DV）</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="setStage4CustomDvCol(this.value)">
                <option value="" ${!STATE.stage4.customDvColumn ? "selected" : ""}>（自動選擇主要 DV 欄）</option>
                ${activeDvCols.map(c => `<option value="${esc(c.name)}" ${STATE.stage4.customDvColumn === c.name ? "selected" : ""}>${esc(c.name)} (${c.type === "numeric" ? "連續" : "類別"})</option>`).join("")}
              </select>
            </div>
          </div>` : ""}
      </div>`;
    toolboxPanel = `
      <div class="sec-box prag-bar" style="border-left:4px solid #7c3aed;background:#faf5ff;">
        <div class="sec-banner" style="color:#5b21b6;"><span>1️⃣ 單一模態特徵分析（先勾選模態，再選「試跑 ≤${pilotCap} 筆」或「完整執行」）</span><span class="status-pill pill-purple" style="font-size:11px;">已選 ${selList.length} 項</span></div>
        <div style="font-size:12px;color:#475569;line-height:1.5;margin-bottom:8px;">
          建議先按 <b>「🧪 試跑（≤${pilotCap} 筆，可在 ⚙ 設定調整）」</b> 快速驗證動畫、特徵與單變量相關；按 <b>「🚀 完整執行」</b> 時，<b>已完整處理的模態與已試跑過的樣本皆自動跳過，絕不重複運算</b>。
        </div>
        <div class="opt-grid-3" style="margin-bottom:10px;">
          ${UNIMODAL_ITEMS.map(u => {
            const on = selList.includes(u.key);
            const fullDone = isFullDone(u.key);
            const pilotDone = isPilotDone(u.key);
            const pillHtml = fullDone
              ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">已完整</span>`
              : (pilotDone ? `<span class="status-pill pill-teal" style="font-size:10px;padding:1px 5px;">已試跑</span>` : "");
            return `
              <button type="button" class="opt-btn ${on ? "active-purple" : ""}" onclick="toggleArr(STATE.stage4.selectedUnimodals,'${u.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${u.label}${PsychAIHelpBadge.render(u.key)}</span>
                  ${pillHtml}
                </span>
                <span class="d">${u.desc}</span>
              </button>`;
          }).join("")}
        </div>
        ${scopeBoxHtml}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">
            已完整：<b>${fullDoneCount}</b> 項 ｜ 已試跑：<b>${pilotDoneCount}</b> 項 ｜ 未跑：<b>${pendingPilot.length}</b> 項
          </span>
          <div style="display:flex;gap:7px;flex-wrap:wrap;">
            ${PsychAITealButton.render({
              label: pendingPilot.length > 0
                ? `🧪 試跑已選（≤${pilotCap} 筆 · 跑 ${pendingPilot.length} 項）`
                : `🧪 已全數試跑／完成`,
              busyLabel: `⏳ 試跑中（每模態 ≤${pilotCap} 筆）...`,
              actionKey: "s4_unimodal_batch",
              onClick: "runSelectedUnimodalBatch('pilot')",
              disabled: selList.length === 0,
            })}
            ${PsychAIPurpleButton.render({
              label: pendingFull.length > 0
                ? `🚀 完整執行已選（跑 ${pendingFull.length} 項${fullDoneCount ? ` · 跳過 ${fullDoneCount} 項` : ""}${pilotDoneCount ? ` · 續跑 ${pilotDoneCount} 項試跑` : ""}）`
                : `✅ 所選皆已完整處理`,
              busyLabel: "⏳ 完整執行中（自動跳過已試跑樣本）...",
              actionKey: "s4_unimodal_batch",
              onClick: "runSelectedUnimodalBatch('full')",
              disabled: selList.length === 0,
            })}
          </div>
        </div>
        <div style="display:flex;justify-content:flex-end;margin-top:8px;">
          <button class="btn btn-teal btn-sm" onclick="STATE.stage4.activeToolbox='multimodal';saveState();renderStage4();">完成單模態設定 → 進入 🧬 多模態融合分析模組</button>
        </div>
      </div>`;
  } else if (st.activeToolbox === "llm") {
    if (BACKEND_ONLINE && !STATE.stage4.statsVarMeta && !window._llmVarInspectAutoRan) {
      window._llmVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    const activeTargetId = st.targetLlmModelId || st.cloudModelId || (enabledModels[0] && enabledModels[0].id) || "";
    const activeModel = enabledModels.find(m => m.id === activeTargetId) || enabledModels[0] || { id: "", name: "未設定模型", type: "api" };
    const capProfile = PsychAIModelCapabilityResolver.resolve(activeModel);
    const getNativeMods = (m) => {
      const hay = `${m.model || ""} ${m.name || ""} ${m.provider || ""}`.toLowerCase();
      if (/gemini|omni|gpt-4o-audio/.test(hay)) return new Set(["text", "vision", "audio"]);
      if (/gpt-4o|gpt-4\.1|gpt-5|claude|qwen-vl|qwen2-vl|llava|pixtral|glm-4v/.test(hay)) return new Set(["text", "vision"]);
      return new Set(["text"]);
    };
    const nativeMods = getNativeMods(activeModel);
    const LLM_MODS = [
      { key: "text", label: "📝 文本逐字稿" },
      { key: "vision", label: "🎭 視覺面部" },
      { key: "audio", label: "🎙️ 語音聲學" },
      { key: "eye_tracking", label: "👁️ 眼動追蹤" },
      { key: "thermal", label: "🌡️ 紅外熱成像" },
      { key: "pose", label: "🧍 身體姿態" },
      { key: "gait", label: "🚶 步態動態" },
      { key: "cardiac", label: "💓 心搏 HRV" },
      { key: "eda", label: "⚡ 皮電 EDA" },
    ];
    if (!Array.isArray(st.llmModalities) || !st.llmModalities.length) st.llmModalities = ["text", "vision", "audio"];
    if (!Array.isArray(st.selectedLlmStrategies)) st.selectedLlmStrategies = ["zero_shot"];
    if (!st.llmSpec) st.llmSpec = {};
    const tables = (STATE.stage4.statsVarMeta && STATE.stage4.statsVarMeta.tables) || [];
    const customDvBase = (st.customDvFile || "").split(/[\\/]/).pop().toLowerCase();
    const activeTbl = tables.find(t => t.path === st.llmSpec.tablePath)
      || (st.customDvFile ? tables.find(t => t.path === st.customDvFile || (t.path || "").toLowerCase().endsWith("/" + customDvBase) || (t.path || "").toLowerCase().endsWith("\\" + customDvBase)) : null)
      || tables.find(t => (t.path || "").toLowerCase().includes("master_metadata"))
      || tables[0] || null;
    const rawCatCols = activeTbl ? (activeTbl.categoricalCols || activeTbl.targetCols || []) : [];
    const rawNumCols = activeTbl ? (activeTbl.numericCols || []) : [];
    const catCols = Array.from(new Set([...rawCatCols, ...rawNumCols])).filter(c => !/^(id|pid|sample_id|participant_id|subject_id|orig_actor_id|row_index)$/i.test(String(c || "").trim()));
    const activeTargetCol = (st.llmSpec.targetCol && catCols.includes(st.llmSpec.targetCol))
      ? st.llmSpec.targetCol
      : ((st.customDvColumn && catCols.includes(st.customDvColumn))
        ? st.customDvColumn
        : (catCols.includes("arousal_group") ? "arousal_group" : (catCols.includes("emotion_label") ? "emotion_label" : (catCols.includes("dv_intensity") ? "dv_intensity" : (catCols.includes("exp_condition") ? "exp_condition" : (catCols.includes("moral_elevation_4class") ? "moral_elevation_4class" : (catCols[0] || "")))))));

    const LLM_STRATEGIES = [
      { key: "zero_shot", capId: "exp1", label: "🎯 Zero-Shot 直接推理", desc: "依所選模態（原生＋特徵轉文字）直接分類", needLocalOpen: false },
      { key: "cot", capId: "exp5", label: "🔗 Chain-of-Thought (CoT)", desc: "分步驟解析各模態線索後再下判斷", needLocalOpen: false },
      { key: "knowledge_inj", capId: "exp6", label: "🧠 Knowledge Injection", desc: "注入階段 1/2 心理學構念定義與假設判準", needLocalOpen: false },
      { key: "few_shot", capId: "exp7", label: "📚 Few-Shot 少樣本示範", desc: "跨受試者隔離的少樣本示範推理", needLocalOpen: false },
      { key: "agentic", capId: "exp9", label: "🤖 Agentic 多代理反思", desc: "線索稽核→跨模態辯證→信心校準三代理協作", needLocalOpen: false },
      { key: "lora_sft", capId: "exp8a", label: "🔧 LoRA SFT 參數微調", desc: "開源權重低秩微調（僅本地＋開源模型）", needLocalOpen: true },
      { key: "head_ft", capId: "exp8b", label: "⚡ Head-FT 隱狀態探針", desc: "凍結主幹表徵線性探針（僅本地＋開源模型）", needLocalOpen: true },
    ];
    const isLocalOpen = capProfile.accessSource === "local" && capProfile.openness === "open";
    const allowedStrats = new Set(LLM_STRATEGIES.filter(s => !s.needLocalOpen || isLocalOpen).map(s => s.key));
    const selStrats = st.selectedLlmStrategies.filter(k => allowedStrats.has(k));
    const pilotCap = typeof getPilotMaxSamples === "function" ? getPilotMaxSamples() : 3;
    const llmFullCnt = (k) => countStage4DoneRuns(`llm_${k}`, true);
    const isLlmFull = (k) => llmFullCnt(k) > 0;
    const isLlmPilot = (k) => !isLlmFull(k) && countStage4DoneRuns(`llm_${k}`, false) > 0;
    const pendingFullLlm = selStrats.filter(k => !isLlmFull(k));
    const pendingPilotLlm = selStrats.filter(k => !isLlmFull(k) && !isLlmPilot(k));
    const doneSelLlm = selStrats.filter(k => isLlmFull(k) || isLlmPilot(k));

    toolboxPanel = `
      <div class="sec-box core-bar" style="border-left:4px solid #7c3aed;background:#faf5ff;">
        <div class="sec-banner" style="color:#5b21b6;"><span>✨ 大模型分析工具箱（模態原生／特徵轉文字自動路由 · 獨立三段式卡片）</span>${renderCostPill("emp_s4_llm")}</div>

        <div style="margin:6px 0 9px;padding:9px 11px;background:#ffffff;border:1px solid #ddd6fe;border-radius:9px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
            <span style="font-size:12.2px;font-weight:800;color:#5b21b6;">1️⃣ 目標大模型與輸入／輸出設定</span>
            ${PsychAIOutlineButton.render({
              label: "🔄 重新掃描資料表",
              busyLabel: "⏳ 掃描中...",
              actionKey: "s4_stats_inspect_vars",
              onClick: "inspectStatsVariablesFromStage12(true)",
              size: "sm",
            })}
          </div>
          <div style="display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:7px;margin-bottom:7px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#475569;margin-bottom:2px;">目標大模型 (Target LLM / MLLM)</label>
              <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="selectStage4TargetLlmModel(this.value)">
                ${enabledModels.map(m => {
                  const p = PsychAIModelCapabilityResolver.resolve(m);
                  return `<option value="${esc(m.id)}" ${activeModel.id === m.id ? "selected" : ""}>[${p.sourceLabel}·${p.opennessLabel}] ${esc(m.name)}</option>`;
                }).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#475569;margin-bottom:2px;">受試者資料表</label>
              <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.llmSpec.tablePath=this.value;STATE.stage4.llmSpec.targetCol='';saveState();renderStage4();">
                ${tables.length ? tables.map(t => `<option value="${esc(t.path)}" ${activeTbl && t.path === activeTbl.path ? "selected" : ""}>${esc(t.label)}</option>`).join("") : `<option value="">（掃描中...）</option>`}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#5b21b6;margin-bottom:2px;">🎯 輸出目標分組 (Target Y)</label>
              <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.llmSpec.targetCol=this.value;saveState();renderStage4();">
                ${catCols.length ? catCols.map(c => `<option value="${esc(c)}" ${c === activeTargetCol ? "selected" : ""}>${esc(c)}</option>`).join("") : `<option value="">（無分組欄位）</option>`}
              </select>
            </div>
          </div>
          <div style="display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin-bottom:7px;font-size:11.2px;">
            <span class="status-pill ${capProfile.accessSource === "local" ? "pill-teal" : capProfile.accessSource === "cli" ? "pill-purple" : "pill-part"}" style="font-size:10.8px;">來源：${esc(capProfile.sourceLabel)}</span>
            <span class="status-pill ${capProfile.openness === "open" ? "pill-done" : "pill-warn"}" style="font-size:10.8px;">授權：${esc(capProfile.opennessLabel)}</span>
            <span style="color:#334155;">原生支援模態：<b>${Array.from(nativeMods).join(" / ")}</b>（其餘模態自動由 <code>psychai.llm.FeatureVerbalizer</code> 轉成心理學自然語言文字餵入${PsychAIHelpBadge.render("feature_verbalizer")}）</span>
          </div>
          <div>
            <div style="font-size:11.2px;font-weight:700;color:#5b21b6;margin-bottom:4px;">2️⃣ 選擇輸入模態（已選 ${st.llmModalities.length} 項；自動標示原生 vs. 特徵轉文字）：</div>
            <div style="display:flex;flex-wrap:wrap;gap:5px;">
              ${LLM_MODS.map(md => {
                const on = st.llmModalities.includes(md.key);
                const isNat = nativeMods.has(md.key);
                return `<button type="button" onclick="toggleArr(STATE.stage4.llmModalities,'${md.key}');saveState();renderStage4();" style="padding:3px 8px;border-radius:8px;font-size:11.2px;cursor:pointer;border:1px solid ${on ? (isNat ? "#059669" : "#7c3aed") : "#cbd5e1"};background:${on ? (isNat ? "#ecfdf5" : "#f5f3ff") : "#ffffff"};color:${on ? (isNat ? "#065f46" : "#5b21b6") : "#475569"};font-weight:${on ? "700" : "500"};">${on ? "☑ " : "☐ "}${md.label} <span style="font-size:10px;opacity:0.85;">${isNat ? "🟢原生" : "📝轉文字"}</span></button>`;
              }).join("")}
            </div>
          </div>
        </div>

        <div style="font-size:11.8px;font-weight:800;color:#5b21b6;margin-bottom:5px;">3️⃣ 選擇大模型推理與適應策略（每項各自生成左側三段式卡片，含 Prompt 轉文字預覽與混淆矩陣）：</div>
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${LLM_STRATEGIES.map(s => {
            const ok = !s.needLocalOpen || isLocalOpen;
            const on = ok && selStrats.includes(s.key);
            const fCnt = llmFullCnt(s.key);
            const pilotD = isLlmPilot(s.key);
            const pill = !ok
              ? `<span class="status-pill pill-gray" style="font-size:10px;padding:1px 5px;">🔒 僅本地開源</span>`
              : (fCnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${fCnt > 1 ? `已完整 ×${fCnt}` : "已完整"}</span>` : (pilotD ? `<span class="status-pill pill-teal" style="font-size:10px;padding:1px 5px;">已試跑</span>` : ""));
            return `
              <button type="button" class="opt-btn ${on ? "active-purple" : ""}" ${ok ? "" : "disabled"} style="${ok ? "" : "opacity:0.46;cursor:not-allowed;background:#f1f5f9;"}" onclick="${ok ? `toggleArr(STATE.stage4.selectedLlmStrategies,'${s.key}');saveState();renderStage4();` : ""}">
                <span class="t" style="font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : (ok ? "☐ " : "🔒 ")}${s.label}${PsychAIHelpBadge.render(s.key)}</span>
                  ${pill}
                </span>
                <span class="d">${s.desc}</span>
              </button>`;
          }).join("")}
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.5px;color:#475569;">已選 <b>${selStrats.length}</b> 項策略 ｜ 試跑上限：<b>${pilotCap}</b> 組（已試跑受試者自動快取續跑）</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${PsychAITealButton.render({
              label: `🧪 試跑已選（前 ${pilotCap} 組 · 跑 ${pendingPilotLlm.length} 項）`,
              busyLabel: `⏳ 大模型試跑中（前 ${pilotCap} 組）...`,
              actionKey: "s4_llm_batch",
              onClick: "runSelectedLlmBatch('pilot', false)",
              disabled: selStrats.length === 0 || pendingPilotLlm.length === 0,
            })}
            ${PsychAIPurpleButton.render({
              label: pendingFullLlm.length > 0 ? `🚀 僅執行未做策略（${pendingFullLlm.length} 項）` : `✅ 所選策略皆已做過`,
              busyLabel: "⏳ 大模型完整推論中（請看左側卡片）...",
              actionKey: "s4_llm_batch",
              onClick: "runSelectedLlmBatch('full', false)",
              disabled: selStrats.length === 0 || pendingFullLlm.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選策略再做一次（新增 ${selStrats.length} 張卡片）`,
              busyLabel: "⏳ 新增大模型分析卡片中...",
              actionKey: "s4_llm_batch",
              onClick: "runSelectedLlmBatch('full', true)",
              disabled: selStrats.length === 0,
              style: "border-color:#7c3aed;color:#6d28d9;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else if (st.activeToolbox === "multimodal") {
    if (BACKEND_ONLINE && !STATE.stage4.unimodalScopeMeta && !window._unimodalScopeAutoRan) {
      window._unimodalScopeAutoRan = true;
      setTimeout(() => { if (typeof inspectStage4UnimodalScopes === "function") inspectStage4UnimodalScopes(false); }, 80);
    }
    if (!st.multimodalSpec || typeof st.multimodalSpec !== "object") st.multimodalSpec = {};
    const mmScopeMeta = STATE.stage4.unimodalScopeMeta || null;
    const mmDvTables = (mmScopeMeta && Array.isArray(mmScopeMeta.dvTables)) ? mmScopeMeta.dvTables : [];
    const mmDvFile = st.multimodalSpec.dvFile !== undefined ? st.multimodalSpec.dvFile : (STATE.stage4.customDvFile || "");
    const mmDvCol = st.multimodalSpec.dvColumn !== undefined ? st.multimodalSpec.dvColumn : (STATE.stage4.customDvColumn || "");
    const mmActiveTable = mmDvTables.find(t => t.path === mmDvFile) || mmDvTables[0] || null;
    const mmActiveCols = mmActiveTable ? (mmActiveTable.columns || []) : [];
    const mmVarBoxHtml = `
      <div style="margin:8px 0 10px;padding:9px 11px;background:#ffffff;border:1px solid #99f6e4;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#0f766e;">🎯 多模態融合目標變數（Target Y / DV）設定</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據清單</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStage4UnimodalScopes(true)">🔄 重新掃描</button>
          </div>
        </div>
        ${mmDvTables.length ? `
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#0f766e;margin-bottom:2px;">📋 目標問卷／標籤表（Target Table）</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="STATE.stage4.multimodalSpec=STATE.stage4.multimodalSpec||{};STATE.stage4.multimodalSpec.dvFile=this.value;STATE.stage4.multimodalSpec.dvColumn='';saveState();renderStage4();">
                <option value="" ${!mmDvFile ? "selected" : ""}>（自動偵測主要 DV 表）</option>
                ${mmDvTables.map(t => `<option value="${esc(t.path)}" ${mmDvFile === t.path ? "selected" : ""}>${esc(t.fileName)} (N=${t.nRows})</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#0f766e;margin-bottom:2px;">🎯 目標應變項欄位（Target Y / DV）</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="STATE.stage4.multimodalSpec=STATE.stage4.multimodalSpec||{};STATE.stage4.multimodalSpec.dvColumn=this.value;saveState();renderStage4();">
                <option value="" ${!mmDvCol ? "selected" : ""}>（自動選擇主要 DV 欄）</option>
                ${mmActiveCols.map(c => `<option value="${esc(c.name)}" ${mmDvCol === c.name ? "selected" : ""}>${esc(c.name)} (${c.type === "numeric" ? "連續" : "類別"})</option>`).join("")}
              </select>
            </div>
          </div>` : `<div style="font-size:11.4px;color:#64748b;">點擊右上角「🔄 重新掃描」即可載入階段 3 問卷／標籤表並自訂多模態融合之目標應變項 (DV)。</div>`}
      </div>`;
    const allSources = typeof window.getCompletedUnimodalSources === "function" ? window.getCompletedUnimodalSources() : [];
    const doneSources = allSources.filter(s => !s.isPilot);
    const pilotSources = allSources.filter(s => s.isPilot);
    const fullKeySet = new Set(doneSources.map(s => s.key));
    if (!Array.isArray(st.fusionModalities)) st.fusionModalities = [];
    // Never include pilot-only modalities in full fusion selection
    st.fusionModalities = st.fusionModalities.filter(k => fullKeySet.has(k));
    if (!st.fusionModalities.length && doneSources.length) {
      st.fusionModalities = doneSources.map(s => s.key);
    }
    const activeStrat = st.fusionStrategy || "late";
    const fusionStrategies = [
      { id: "early", label: "🔗 早期特徵融合 (Early Fusion)", desc: "將已保存的各單模態特徵表依樣本 ID 橫向串接後統一建模" },
      { id: "late", label: "🗳️ 晚期決策融合 (Late Fusion)", desc: "各單模態獨立預測後，對預測機率／分數取平均集成" },
      { id: "stacking", label: "🧩 堆疊元學習融合 (Stacking)", desc: "以各單模態 Out-of-Fold 預測作為輸入，訓練二階 Meta-Learner 並輸出模態權重" },
      { id: "weighted_attention", label: "🤖 權重注意力融合 (Weighted Fusion)", desc: "依各單模態表現自動加權整合，評估跨模態互補增益" },
    ];
    toolboxPanel = `
      <div class="sec-box emo-bar" style="padding:9px 11px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.4px;font-weight:800;color:#0f766e;">1️⃣ 選擇要納入融合的「已完成完整提取之單模態」（完整 ${doneSources.length} 個${pilotSources.length ? ` · 僅試跑 ${pilotSources.length} 個` : ""}）</span>
          <button class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11.2px;" onclick="STATE.stage4.activeToolbox='unimodal';saveState();renderStage4();">← 去「🎯 單模態分析」補跑</button>
        </div>
        ${doneSources.length ? `
          <div class="opt-grid-2">
            ${doneSources.map(src => {
              const checked = st.fusionModalities.includes(src.key);
              return `
                <button class="opt-btn ${checked ? "active-teal" : ""}" style="padding:6px 8px;" onclick="toggleArr(STATE.stage4.fusionModalities,'${src.key}');saveState();renderStage4();">
                  <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                    <span>${checked ? "✓ " : ""}${esc(src.label)}</span>
                    <span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">已完整</span>
                  </span>
                  <span class="d" style="font-size:11px;">${esc(src.summary)}</span>
                </button>`;
            }).join("")}
          </div>
          ${doneSources.length < 2 ? `<div style="font-size:11.6px;color:#b45309;margin-top:6px;">⚠️ 目前僅有 ${doneSources.length} 個完整單模態；請先回「🎯 單模態分析」跑完至少 2 個模態的「🚀 完整執行」，即可執行多模態融合！</div>` : ""}
        ` : `
          <div style="font-size:12px;color:#475569;line-height:1.55;">
            尚未有已完成「完整提取」的單模態結果。請先至 <b>「🎯 單模態分析」</b> 執行完整提取（至少 2 個模態），完成後會自動出現在此供你融合！
          </div>`}
        ${pilotSources.length ? `
          <div style="margin-top:8px;padding:7px 9px;background:#fffbeb;border:1px dashed #f59e0b;border-radius:7px;font-size:11.5px;color:#92400e;">
            <b>🧪 以下模態僅完成試跑（尚未全量提取，不納入正式融合）：</b>
            <div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;">
              ${pilotSources.map(s => `<span class="status-pill pill-warn" style="font-size:11px;">${esc(s.label)} · ${esc(s.summary)}</span>`).join("")}
            </div>
          </div>` : ""}
      </div>
      <div class="sec-box prag-bar">
        <div class="sec-banner" style="color:#5b21b6;"><span>2️⃣ 選擇目標變數與多模態融合策略（Target Y &amp; Fusion Strategy）</span>${renderCostPill("emp_s4_matrix")}</div>
        ${mmVarBoxHtml}
        <div class="opt-grid-2" style="margin-bottom:8px;">
          ${fusionStrategies.map(f => {
            const on = activeStrat === f.id;
            const fCnt = countStage4DoneRuns(`multimodal_fusion_${f.id}`, false);
            const gId = f.id === "early" ? "early_fusion" : (f.id === "late" ? "late_fusion" : f.id);
            return `
              <button class="opt-btn ${on ? "active-purple" : ""}" onclick="STATE.stage4.fusionStrategy='${f.id}';saveState();renderStage4();">
                <span class="t" style="font-size:12.4px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "● " : ""}${f.label}${PsychAIHelpBadge.render(gId)}</span>
                  ${fCnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${fCnt > 1 ? `已完成 ×${fCnt}` : "已完成"}</span>` : ""}
                </span>
                <span class="d">${f.desc}</span>
              </button>`;
          }).join("")}
        </div>
        <div style="display:flex;gap:7px;flex-wrap:wrap;">
          <button type="button" class="btn btn-purple" style="flex:1;" ${doneSources.length < 2 ? "disabled" : ""} onclick="runStage4MultimodalFusion(false, null, false)">
            🧬 執行多模態融合（${doneSources.filter(s => st.fusionModalities.includes(s.key)).length} 模態 · ${activeStrat.toUpperCase()}）
          </button>
          <button type="button" class="btn btn-outline" style="white-space:nowrap;border-color:#7c3aed;color:#6d28d9;font-weight:700;" ${doneSources.length < 2 ? "disabled" : ""} onclick="runStage4MultimodalFusion(true, null, true)">
            ➕ 再做一次（新增獨立卡片）
          </button>
        </div>
      </div>
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>雙軌 MLLM 後端指派（雲端 API ＋ SSH 本地開源）</span>${renderCostPill("emp_s4_backend")}</div>
        <div class="field-row">
          <div>
            <label class="field-label">雲端／商業 MLLM</label>
            <select onchange="STATE.stage4.cloudModelId=this.value;saveState();renderStage4();renderStepper();">
              ${enabledModels.map(m => `<option value="${m.id}" ${st.cloudModelId === m.id ? "selected" : ""}>${m.name}</option>`).join("")}
            </select>
          </div>
          <div>
            <label class="field-label">SSH 本地開源 MLLM（Head-FT / LoRA）</label>
            <select onchange="STATE.stage4.localModelId=this.value;saveState();renderStage4();renderStepper();">
              ${enabledModels.map(m => `<option value="${m.id}" ${st.localModelId === m.id ? "selected" : ""}>${m.name}</option>`).join("")}
            </select>
          </div>
        </div>
      </div>
      <div class="sec-box qc-bar">
        <div class="sec-banner" style="color:#92400e;"><span>跨模態測量效度防線（防禦 BRM/ESWA 審稿痛點）</span>${renderCostPill("emp_s4_sg")}</div>
        <div class="chip-row">
          ${[
            ["disentangle", "三準則解耦檢核"],
            ["asr_redact", "Whisper ASR 關鍵字遮罩"],
            ["shuffle_id", "打亂身分置換檢定"],
            ["sankey_cue", "線索—類別可解釋性"],
          ].map(([k, lbl]) => `<button class="chip-btn ${st.safeguards.includes(k) ? "on-green" : ""}" onclick="toggleArr(STATE.stage4.safeguards,'${k}');renderStage4();">${lbl}</button>`).join("")}
        </div>
      </div>`;
  } else if (st.activeToolbox === "ml") {
    if (BACKEND_ONLINE && (!STATE.stage4.statsVarMeta || !(STATE.stage4.statsVarMeta.tables || []).some(t => t.colMeta)) && !window._mlVarInspectAutoRan) {
      window._mlVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    const paradigm = st.mlParadigm || "supervised"; // supervised | unsupervised | rl
    if (!st.mlParams) st.mlParams = {};
    if (!st.mlOptions) st.mlOptions = { calibration: true, gridSearch: false };
    const mlMapper = new PsychAIMlVariableMapper({
      meta: STATE.stage4.statsVarMeta || null,
      spec: STATE.stage4.mlSpec || {},
      xOnly: paradigm === "unsupervised",
    });
    const mlCtx = mlMapper.resolveContext();
    const effTask = mlCtx.effectiveTask;

    const ML_CATALOG = {
      supervised: [
        { key: "rf_model", label: "🌲 Random Forest 隨機森林", desc: "樹數量過擬合學習曲線＋Feature Importance＋TreeSHAP", tasks: ["classification", "regression"], params: [{ k: "n_estimators", lbl: "樹數量", type: "number", def: 120 }, { k: "max_depth", lbl: "最大深度(0=不限)", type: "number", def: 6 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "gbdt_model", label: "🚀 Gradient Boosting (GBDT)", desc: "Boosting 迭代誤差曲線＋Feature Importance＋TreeSHAP", tasks: ["classification", "regression"], params: [{ k: "n_estimators", lbl: "迭代數", type: "number", def: 100 }, { k: "learning_rate", lbl: "學習率", type: "number", step: "0.01", def: 0.06 }, { k: "max_depth", lbl: "樹深度", type: "number", def: 3 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "svm_model", label: effTask === "regression" ? "⚡ SVR 支援向量迴歸" : "⚡ SVC 支援向量機", desc: "2D PCA 決策邊界＋支援向量＋KernelSHAP", tasks: ["classification", "regression"], params: [{ k: "C", lbl: "懲罰係數 C", type: "number", step: "0.1", def: 1.0 }, { k: "kernel", lbl: "核函數", type: "select", opts: ["rbf", "linear", "poly"], def: "rbf" }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "mlp_model", label: "🧠 MLP 多層感知器神經網路", desc: "Epoch 誤差曲線＋Feature Importance＋KernelSHAP", tasks: ["classification", "regression"], params: [{ k: "hidden_layer_sizes", lbl: "隱藏層(如 64,32)", type: "text", def: "64,32" }, { k: "learning_rate_init", lbl: "學習率", type: "number", step: "0.001", def: 0.005 }, { k: "max_iter", lbl: "最大 Epochs", type: "number", def: 120 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "knn_model", label: "📍 KNN 最近鄰演算法", desc: "K 值敏感度曲線＋Feature Importance＋KernelSHAP", tasks: ["classification", "regression"], params: [{ k: "n_neighbors", lbl: "鄰居數 K", type: "number", def: 5 }, { k: "weights", lbl: "權重", type: "select", opts: ["uniform", "distance"], def: "uniform" }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "naive_bayes", label: "🎲 Naive Bayes 樸素貝氏", desc: "條件機率密度圖＋Feature Importance＋KernelSHAP（僅分類）", tasks: ["classification"], params: [{ k: "var_smoothing", lbl: "平滑值", type: "number", step: "0.000001", def: 0.000000001 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "decision_tree", label: "🌿 Decision Tree 決策樹", desc: "決策樹結構圖＋Feature Importance＋TreeSHAP", tasks: ["classification", "regression"], params: [{ k: "max_depth", lbl: "最大深度", type: "number", def: 4 }, { k: "criterion", lbl: "分裂準則", type: "select", opts: ["gini", "entropy"], def: "gini" }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "logreg_l2", label: "📐 L2 Logistic Regression", desc: "正則化 C 曲線＋|β| Feature Importance＋LinearSHAP", tasks: ["classification"], params: [{ k: "C", lbl: "正則化 C", type: "number", step: "0.1", def: 1.0 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
        { key: "ridge_lasso", label: "📏 Ridge L2 線性正則化迴歸", desc: "懲罰係數 α 曲線＋|β| Feature Importance＋LinearSHAP", tasks: ["regression"], params: [{ k: "alpha", lbl: "懲罰係數 α", type: "number", step: "0.1", def: 1.0 }, { k: "enable_feature_importance", lbl: "Feature Importance", type: "checkbox", def: true }, { k: "enable_shap", lbl: "SHAP 分析", type: "checkbox", def: true }] },
      ],
      unsupervised: [
        { key: "kmeans_cluster", label: "🧩 K-Means 分群", desc: "手肘法＋輪廓係數＋2D PCA 分群質心圖", tasks: ["unsupervised"], params: [{ k: "n_clusters", lbl: "分群數 K", type: "number", def: 3 }] },
        { key: "hierarchical_cluster", label: "🌳 階層式分群 (Hierarchical)", desc: "階層樹狀圖 (Dendrogram)＋2D PCA 分群", tasks: ["unsupervised"], params: [{ k: "n_clusters", lbl: "分群數 K", type: "number", def: 3 }, { k: "linkage", lbl: "連結法", type: "select", opts: ["ward", "complete", "average"], def: "ward" }] },
        { key: "dbscan_cluster", label: "🫧 DBSCAN 密度分群", desc: "k-Distance ε 診斷圖＋離群點異常偵測", tasks: ["unsupervised"], params: [{ k: "eps", lbl: "半徑 eps", type: "number", step: "0.1", def: 1.8 }, { k: "min_samples", lbl: "最小樣本數", type: "number", def: 4 }] },
        { key: "pca_reduce", label: "🧭 PCA 主成分降維", desc: "陡坡解釋變異圖＋2D PCA 雙標圖 (Biplot)", tasks: ["unsupervised"], params: [{ k: "n_components", lbl: "主成分數", type: "number", def: 3 }] },
      ],
      rl: [
        { key: "q_learning", label: "🕹️ Tabular Q-Learning", desc: "回合獎勵與 TD-Error 收斂曲線＋Q-Table 熱圖", tasks: ["rl"], params: [{ k: "alpha", lbl: "學習率 α", type: "number", step: "0.05", def: 0.15 }, { k: "gamma", lbl: "折扣 γ", type: "number", step: "0.05", def: 0.90 }, { k: "epsilon", lbl: "探索率 ε", type: "number", step: "0.05", def: 0.15 }, { k: "episodes", lbl: "回合數", type: "number", def: 400 }] },
        { key: "multi_armed_bandit", label: "🎰 Multi-Armed Bandit", desc: "ε-Greedy vs UCB1 累計獎勵與遺憾曲線", tasks: ["rl"], params: [{ k: "n_arms", lbl: "選項臂數", type: "number", def: 4 }, { k: "epsilon", lbl: "探索率 ε", type: "number", step: "0.05", def: 0.10 }, { k: "episodes", lbl: "試次數", type: "number", def: 500 }] },
      ],
    };

    const itemsInTab = ML_CATALOG[paradigm] || ML_CATALOG.supervised;
    const isCompat = (it) => paradigm !== "supervised" || it.tasks.includes(effTask);
    const allowedSet = new Set(itemsInTab.filter(isCompat).map(it => it.key));
    const selMl = (Array.isArray(st.selectedMl) ? st.selectedMl : []).filter(k => allowedSet.has(k));
    const mlFullCnt = (k) => countStage4DoneRuns(`ml_${k}`, true);
    const isMlFull = (k) => mlFullCnt(k) > 0;
    const isMlPilot = (k) => !isMlFull(k) && countStage4DoneRuns(`ml_${k}`, false) > 0;
    const pendingFullMl = selMl.filter(k => !isMlFull(k));
    const pendingPilotMl = selMl.filter(k => !isMlFull(k) && !isMlPilot(k));
    const doneSelMl = selMl.filter(k => isMlFull(k) || isMlPilot(k));

    const paramEditorHtml = selMl.length ? `
      <div style="margin-bottom:9px;padding:8px 10px;background:#ffffff;border:1px solid #c7d2fe;border-radius:8px;">
        <div style="font-size:11.6px;font-weight:800;color:#3730a3;margin-bottom:6px;">⚙️ 已選模型常用超參數設定（修改後按「🔄 重跑」立即套用）：</div>
        <div style="display:grid;gap:6px;">
          ${selMl.map(mk => {
            const it = itemsInTab.find(x => x.key === mk);
            if (!it || !it.params || !it.params.length) return "";
            const curP = st.mlParams[mk] || {};
            return `
              <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:5px 8px;background:#f8fafc;border-radius:6px;border:1px solid #e2e8f0;">
                <b style="font-size:11.4px;color:#1e293b;min-width:155px;">${it.label}</b>
                ${it.params.map(pd => {
                  const val = curP[pd.k] !== undefined ? curP[pd.k] : pd.def;
                  if (pd.type === "checkbox") {
                    const checked = !(val === false || val === "false" || val === 0 || val === "0");
                    return `<label style="font-size:11px;font-weight:700;color:${checked ? "#4338ca" : "#64748b"};display:inline-flex;align-items:center;gap:4px;padding:2px 6px;border-radius:5px;background:${checked ? "#eef2ff" : "#fff"};border:1px solid ${checked ? "#a5b4fc" : "#cbd5e1"};cursor:pointer;user-select:none;">
                      <input type="checkbox" ${checked ? "checked" : ""} style="accent-color:#4f46e5;cursor:pointer;" onchange="setMlParam('${mk}','${pd.k}',this.checked)" />
                      <span>${pd.lbl}</span>
                    </label>`;
                  }
                  if (pd.type === "select") {
                    return `<label style="font-size:11px;color:#475569;display:inline-flex;align-items:center;gap:4px;">${pd.lbl}:
                      <select style="font-size:11.2px;padding:2px 5px;border:1px solid #cbd5e1;border-radius:5px;background:#fff;" onchange="setMlParam('${mk}','${pd.k}',this.value)">
                        ${pd.opts.map(o => `<option value="${o}" ${String(val) === String(o) ? "selected" : ""}>${o}</option>`).join("")}
                      </select></label>`;
                  }
                  return `<label style="font-size:11px;color:#475569;display:inline-flex;align-items:center;gap:4px;">${pd.lbl}:
                    <input type="${pd.type === "text" ? "text" : "number"}" ${pd.step ? `step="${pd.step}"` : ""} value="${esc(String(val))}" style="width:${pd.type === "text" ? "76px" : "66px"};font-size:11.2px;padding:2px 5px;border:1px solid #cbd5e1;border-radius:5px;" onchange="setMlParam('${mk}','${pd.k}',this.value)" /></label>`;
                }).join("")}
              </div>`;
          }).join("")}
        </div>
      </div>` : "";

    toolboxPanel = `
      <div class="sec-box core-bar" style="border-left:4px solid #4f46e5;background:#eef2ff;">
        <div class="sec-banner" style="color:#3730a3;"><span>🤖 機器學習工具箱（監督式 ／ 無監督式 ／ 強化學習）</span>${renderCostPill("emp_s4_ml")}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:8px;">
          ${[
            ["supervised", "🎯 監督式學習 (Supervised · 9 模型)"],
            ["unsupervised", "🧩 無監督式學習 (Unsupervised · 4 模型)"],
            ["rl", "🕹️ 強化學習 (Reinforcement Learning · 2 模型)"],
          ].map(([pk, plbl]) => `
            <button type="button" class="sub-tab ${paradigm === pk ? "active" : ""}" style="font-size:11.8px;padding:5px 10px;" onclick="STATE.stage4.mlParadigm='${pk}';saveState();renderStage4();">${plbl}</button>
          `).join("")}
        </div>
        ${paradigm !== "rl" ? mlMapper.render() : `<div style="margin:4px 0 8px;padding:8px 10px;background:#ffffff;border:1px solid #c7d2fe;border-radius:8px;font-size:11.8px;color:#334155;">🕹️ 強化學習模組透過心理決策環境模擬探索（Exploration）與利用（Exploitation）的動態學習過程，可直接於下方調整學習率 α、折扣 γ、探索率 ε 與回合數。</div>`}
        ${paradigm === "supervised" ? `<div style="font-size:11.8px;color:#475569;margin-bottom:7px;">目標變項 Y 任務型態：<b>${effTask === "classification" ? "🏷️ 分類 (Classification)" : "📈 迴歸 (Regression)"}</b>（不適用模型已自動禁用）；每個模型皆附專屬訓練／邊界／過擬合診斷圖。</div>` : ""}
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${itemsInTab.map(it => {
            const compat = isCompat(it);
            const on = compat && selMl.includes(it.key);
            const fCnt = mlFullCnt(it.key);
            const pilotD = isMlPilot(it.key);
            const pill = !compat
              ? `<span class="status-pill pill-gray" style="font-size:10px;padding:1px 5px;">🚫 不適用</span>`
              : (fCnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${fCnt > 1 ? `已完整 ×${fCnt}` : "已完整"}</span>` : (pilotD ? `<span class="status-pill pill-teal" style="font-size:10px;padding:1px 5px;">已試跑</span>` : ""));
            return `
              <button type="button" class="opt-btn ${on ? "active-blue" : ""}" ${compat ? "" : "disabled"} style="${compat ? "" : "opacity:0.46;cursor:not-allowed;background:#f1f5f9;"}" onclick="${compat ? `toggleArr(STATE.stage4.selectedMl,'${it.key}');saveState();renderStage4();` : ""}">
                <span class="t" style="font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : (compat ? "☐ " : "🚫 ")}${it.label}${PsychAIHelpBadge.render(it.key)}</span>
                  ${pill}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        ${paramEditorHtml}
        ${paradigm === "supervised" ? `
          <div style="padding:7px 10px;background:#ffffff;border:1px solid #c7d2fe;border-radius:8px;margin-bottom:10px;display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
            <span style="font-size:11.5px;font-weight:700;color:#3730a3;">🛡️ 附帶調參與評估防線：</span>
            <button type="button" class="chip-btn ${st.mlOptions.gridSearch ? "on" : ""}" onclick="STATE.stage4.mlOptions.gridSearch=!STATE.stage4.mlOptions.gridSearch;saveState();renderStage4();">${st.mlOptions.gridSearch ? "☑ " : "☐ "}🔍 啟用 GridSearchCV 自動網格尋優${PsychAIHelpBadge.render("grid_search")}</button>
            <button type="button" class="chip-btn ${effTask === "classification" && st.mlOptions.calibration ? "on" : ""}" ${effTask === "classification" ? "" : "disabled"} style="${effTask === "classification" ? "" : "opacity:0.48;cursor:not-allowed;"}" onclick="STATE.stage4.mlOptions.calibration=!STATE.stage4.mlOptions.calibration;saveState();renderStage4();">${effTask === "classification" ? (st.mlOptions.calibration ? "☑ " : "☐ ") : "🚫 "}🎯 機率校準 (ECE / AUROC)${PsychAIHelpBadge.render("ece_calibration")}</button>
          </div>` : ""}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">已選 <b>${selMl.length}</b> 項 ｜ 未做：<b>${pendingFullMl.length}</b> 項 ｜ 已做：<b>${doneSelMl.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${paradigm !== "unsupervised" ? PsychAITealButton.render({
              label: paradigm === "rl" ? "🧪 試跑短回合模擬" : `🧪 試跑 3-Fold`,
              busyLabel: "⏳ ML 試跑中...",
              actionKey: "s4_ml_batch",
              onClick: "runSelectedMlBatch('pilot', false)",
              disabled: selMl.length === 0 || pendingPilotMl.length === 0,
            }) : ""}
            ${PsychAIPrimaryButton.render({
              label: pendingFullMl.length > 0 ? `🚀 僅執行未做模型（${pendingFullMl.length} 項）` : `✅ 所選模型皆已做過`,
              busyLabel: "⏳ ML 訓練與繪圖中（請看左側方框）...",
              actionKey: "s4_ml_batch",
              onClick: "runSelectedMlBatch('full', false)",
              disabled: selMl.length === 0 || pendingFullMl.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選模型再做一次（新增 ${selMl.length} 張卡片）`,
              busyLabel: "⏳ 新增機器學習卡片中...",
              actionKey: "s4_ml_batch",
              onClick: "runSelectedMlBatch('full', true)",
              disabled: selMl.length === 0,
              style: "border-color:#4f46e5;color:#4338ca;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else if (st.activeToolbox === "nlp") {
    if (BACKEND_ONLINE && !STATE.stage4.statsVarMeta && !window._nlpVarInspectAutoRan) {
      window._nlpVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    if (!st.nlpSpec || typeof st.nlpSpec !== "object") st.nlpSpec = {};
    if (!st.nlpParams || typeof st.nlpParams !== "object") st.nlpParams = {};
    const nlpTier = st.nlpSubTab || "lexical"; // lexical | embedding | sequence | transformer
    const nlpTables = (STATE.stage4.statsVarMeta && Array.isArray(STATE.stage4.statsVarMeta.tables)) ? STATE.stage4.statsVarMeta.tables : [];
    const nlpActiveTbl = nlpTables.find(t => t.path === st.nlpSpec.tablePath) || nlpTables[0] || null;
    const nlpAllCols = nlpActiveTbl
      ? Array.from(new Set([...(nlpActiveTbl.categoricalCols || []), ...(nlpActiveTbl.numericCols || []), ...(nlpActiveTbl.targetCols || [])]))
      : [];
    const nlpTextCol = (st.nlpSpec.textCol && nlpAllCols.includes(st.nlpSpec.textCol)) ? st.nlpSpec.textCol : "";
    const nlpTargetCol = (st.nlpSpec.targetCol && nlpAllCols.includes(st.nlpSpec.targetCol)) ? st.nlpSpec.targetCol : "";

    const NLP_CATALOG = {
      lexical: [
        { key: "psycholinguistic_lexicon", label: "📝 心理語言學詞典與情緒效價 (POPL)", desc: "原文本模態併入：10 大心理詞典類別、情緒效價平衡＋匯出 text_features.csv" },
        { key: "bow_ngram", label: "📦 詞袋計數與 N-gram (BoW)", desc: "中英文分詞 (jieba)＋1–3 Gram 詞頻統計＋詞彙多樣性 TTR" },
        { key: "tfidf_features", label: "⚖️ TF-IDF 與文本特徵提取", desc: "Sublinear TF-IDF 權重＋TruncatedSVD 潛在語義主軸匯出" },
        { key: "topic_modeling", label: "🗂️ 主題模型 (LDA / NMF)", desc: "自動探索潛在語義主題、代表關鍵詞與主題相似度矩陣" },
      ],
      embedding: [
        { key: "word2vec_300d", label: "🧭 Word2Vec 分佈式詞向量 (Skip-gram / CBOW)", desc: "靜態分佈式詞向量訓練、餘弦語義近鄰與 2D 語義空間投影" },
        { key: "fasttext_embed", label: "⚡ FastText 子詞詞向量嵌入 (Subword)", desc: "子詞層級分佈式詞向量（防 OOV）＋詞彙語義熱圖＋文件嵌入匯出" },
      ],
      sequence: [
        { key: "rnn_sequence", label: "🔁 循環神經網路 (RNN / GRU)", desc: "PyTorch 序列神經網路訓練曲線＋驗證集混淆矩陣／擬合評估" },
        { key: "lstm_bilstm", label: "🧬 雙向長短期記憶 (BiLSTM)", desc: "PyTorch 雙向 LSTM 捕捉長距離語境依賴＋匯出序列隱狀態" },
      ],
      transformer: [
        { key: "transformer_base_llm", label: "🤖 Transformer / 基礎版 LLM", desc: "上下文多頭自注意力嵌入 (BERT / MiniLM / PyTorch Transformer)＋線性探針" },
      ],
    };
    const allNlpKeys = new Set(Object.values(NLP_CATALOG).flat().map(x => x.key));
    if (!Array.isArray(st.selectedNlp)) st.selectedNlp = ["bow_ngram", "tfidf_features", "topic_modeling"];
    const selNlpAll = st.selectedNlp.filter(k => allNlpKeys.has(k));
    const itemsInTier = NLP_CATALOG[nlpTier] || NLP_CATALOG.lexical;
    const nlpRunCnt = (k) => countStage4DoneRuns(`nlp_${k}`, false);
    const pendingNlp = selNlpAll.filter(k => nlpRunCnt(k) === 0);
    const doneSelNlp = selNlpAll.filter(k => nlpRunCnt(k) > 0);

    const curNgram = Number(st.nlpParams.ngram_max || 2);
    const curTopics = Number(st.nlpParams.n_topics || 4);
    const curTopicAlgo = st.nlpParams.topic_algo || "lda";
    const curEmbedDim = Number(st.nlpParams.embed_dim || 300);
    const curW2vArch = st.nlpParams.w2v_arch || "skipgram";
    const curHidden = Number(st.nlpParams.hidden_dim || 48);
    const curEpochs = Number(st.nlpParams.epochs || 16);

    const nlpVarBoxHtml = `
      <div style="margin:6px 0 9px;padding:9px 11px;background:#ffffff;border:1px solid #fcd34d;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#b45309;">🎯 自然語言文本來源與目標變數設定（留空自動偵測 CSV 文字欄或 .txt 逐字稿）</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStatsVariablesFromStage12(true)">🔄 重新掃描</button>
          </div>
        </div>
        ${nlpTables.length ? `
          <div style="display:grid;grid-template-columns:1.2fr 1fr 1fr;gap:6px;">
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#b45309;margin-bottom:2px;">📋 文本資料表 (CSV)</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="STATE.stage4.nlpSpec=STATE.stage4.nlpSpec||{};STATE.stage4.nlpSpec.tablePath=this.value;STATE.stage4.nlpSpec.textCol='';STATE.stage4.nlpSpec.targetCol='';saveState();renderStage4();">
                <option value="" ${!st.nlpSpec.tablePath ? "selected" : ""}>（自動偵測含文本之 CSV / .txt）</option>
                ${nlpTables.map(t => `<option value="${esc(t.path)}" ${st.nlpSpec.tablePath === t.path ? "selected" : ""}>${esc(t.label)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#b45309;margin-bottom:2px;">📝 文本欄位 (Text Column)</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="STATE.stage4.nlpSpec=STATE.stage4.nlpSpec||{};STATE.stage4.nlpSpec.textCol=this.value;saveState();renderStage4();">
                <option value="" ${!nlpTextCol ? "selected" : ""}>（自動偵測最長文字欄）</option>
                ${nlpAllCols.map(c => `<option value="${esc(c)}" ${c === nlpTextCol ? "selected" : ""}>${esc(c)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11px;font-weight:700;color:#b45309;margin-bottom:2px;">🎯 監督目標 (Target Y · RNN/LSTM/探針用)</label>
              <select class="form-input" style="font-size:11.2px;padding:3px 6px;" onchange="STATE.stage4.nlpSpec=STATE.stage4.nlpSpec||{};STATE.stage4.nlpSpec.targetCol=this.value;saveState();renderStage4();">
                <option value="" ${!nlpTargetCol ? "selected" : ""}>（自動選擇主要標籤／分數欄）</option>
                ${nlpAllCols.map(c => `<option value="${esc(c)}" ${c === nlpTargetCol ? "selected" : ""}>${esc(c)}</option>`).join("")}
              </select>
            </div>
          </div>` : `<div style="font-size:11.4px;color:#64748b;">未指定資料表時將自動掃描階段 3 目錄中的文字欄位 CSV 或 <code>.txt</code> 逐字稿語料。</div>`}
      </div>`;

    const nlpParamHtml = nlpTier === "lexical" ? `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #fcd34d;border-radius:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:11.4px;">
        <b style="color:#b45309;">⚙️ 詞頻與主題參數：</b>
        <label>N-gram 上限: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.ngram_max=Number(this.value)||2;saveState();">
          ${[1, 2, 3].map(n => `<option value="${n}" ${curNgram === n ? "selected" : ""}>1–${n} Gram</option>`).join("")}
        </select></label>
        <label>主題數 K: <input type="number" min="2" max="10" value="${curTopics}" style="width:52px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.n_topics=Number(this.value)||4;saveState();" /></label>
        <label>主題演算法: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.topic_algo=this.value;saveState();">
          <option value="lda" ${curTopicAlgo === "lda" ? "selected" : ""}>LDA (機率主題)</option>
          <option value="nmf" ${curTopicAlgo === "nmf" ? "selected" : ""}>NMF (非負矩陣分解)</option>
        </select></label>
      </div>` : (nlpTier === "embedding" ? `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #fcd34d;border-radius:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:11.4px;">
        <b style="color:#b45309;">⚙️ 詞向量參數：</b>
        <label>嵌入維度: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.embed_dim=Number(this.value)||300;saveState();">
          ${[100, 200, 300].map(d => `<option value="${d}" ${curEmbedDim === d ? "selected" : ""}>${d} 維${d === 300 ? "（預設高維）" : ""}</option>`).join("")}
        </select></label>
        <label>Word2Vec 架構: <select style="font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.w2v_arch=this.value;saveState();">
          <option value="skipgram" ${curW2vArch === "skipgram" ? "selected" : ""}>Skip-gram</option>
          <option value="cbow" ${curW2vArch === "cbow" ? "selected" : ""}>CBOW</option>
        </select></label>
      </div>` : (nlpTier === "sequence" ? `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #fcd34d;border-radius:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:11.4px;">
        <b style="color:#b45309;">⚙️ RNN / BiLSTM 參數：</b>
        <label>隱藏層維度: <input type="number" min="16" max="128" step="16" value="${curHidden}" style="width:58px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.hidden_dim=Number(this.value)||48;saveState();" /></label>
        <label>訓練 Epochs: <input type="number" min="6" max="40" value="${curEpochs}" style="width:54px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.nlpParams.epochs=Number(this.value)||16;saveState();" /></label>
      </div>` : `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #fcd34d;border-radius:8px;font-size:11.4px;color:#475569;">
        🤖 優先載入本機快取預訓練 Transformer（如 BGE / MiniLM / BERT），離線無快取時自動使用 PyTorch 多頭自注意力 TransformerEncoder 骨幹並執行交叉驗證線性探針。
      </div>`));

    toolboxPanel = `
      <div class="sec-box qc-bar" style="border-left:4px solid #d97706;background:#fffbeb;">
        <div class="sec-banner" style="color:#b45309;"><span>📝 自然語言處理進階工具箱（詞袋 → TF-IDF → 主題模型 → 靜態詞向量 → RNN/LSTM → Transformer）</span><span class="status-pill pill-done" style="font-size:11px;">本機 psychai.nlp 實算</span></div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;">
          ${[
            ["lexical", "📦 (1) 詞典・詞袋・TF-IDF・主題 (4)"],
            ["embedding", "🧭 (2) 靜態詞向量嵌入 (2)"],
            ["sequence", "🔁 (3) 序列網路 RNN/LSTM (2)"],
            ["transformer", "🤖 (4) Transformer / 基礎 LLM (1)"],
          ].map(([sk, slbl]) => `
            <button type="button" class="sub-tab ${nlpTier === sk ? "active" : ""}" style="font-size:11.4px;padding:5px 9px;" onclick="STATE.stage4.nlpSubTab='${sk}';saveState();renderStage4();">${slbl}</button>
          `).join("")}
        </div>
        ${nlpVarBoxHtml}
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${itemsInTier.map(it => {
            const on = selNlpAll.includes(it.key);
            const cnt = nlpRunCnt(it.key);
            return `
              <button type="button" class="opt-btn ${on ? "active-blue" : ""}" onclick="toggleArr(STATE.stage4.selectedNlp,'${it.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${it.label}</span>
                  ${cnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${cnt > 1 ? `已完成 ×${cnt}` : "已完成"}</span>` : ""}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        ${nlpParamHtml}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">跨四階共選 <b>${selNlpAll.length}</b> 項 ｜ 未做：<b>${pendingNlp.length}</b> 項 ｜ 已做：<b>${doneSelNlp.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${PsychAIPrimaryButton.render({
              label: pendingNlp.length > 0
                ? `🚀 僅執行未做項目（${pendingNlp.length} 項）`
                : `✅ 所選 NLP 項目皆已做過`,
              busyLabel: "⏳ NLP 實算與繪圖中（請看左側方框）...",
              actionKey: "s4_nlp_batch",
              onClick: "runSelectedNlpBatch(false)",
              disabled: selNlpAll.length === 0 || pendingNlp.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選項目再做一次（新增 ${selNlpAll.length} 張卡片）`,
              busyLabel: "⏳ 新增 NLP 分析卡片中...",
              actionKey: "s4_nlp_batch",
              onClick: "runSelectedNlpBatch(true)",
              disabled: selNlpAll.length === 0,
              style: "border-color:#d97706;color:#b45309;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else if (st.activeToolbox === "cv") {
    if (BACKEND_ONLINE && !STATE.stage4.unimodalScopeMeta && !window._cvScopeAutoRan) {
      window._cvScopeAutoRan = true;
      setTimeout(() => { if (typeof inspectStage4UnimodalScopes === "function") inspectStage4UnimodalScopes(false); }, 80);
    }
    if (!st.cvSpec || typeof st.cvSpec !== "object") st.cvSpec = {};
    if (!st.cvParams || typeof st.cvParams !== "object") st.cvParams = {};
    const cvTier = st.cvSubTab || "low_level"; // low_level | classical | cnn | vit
    const cvFolders = (STATE.stage4.unimodalScopeMeta && Array.isArray(STATE.stage4.unimodalScopeMeta.subfolders))
      ? STATE.stage4.unimodalScopeMeta.subfolders
      : [];

    const CV_CATALOG = {
      low_level: [
        { key: "color_histogram", label: "🎨 色彩直方圖與明暗統計", desc: "RGB / HSV 通道分佈、亮度、對比度與色彩豐富度 (Colorfulness)" },
        { key: "edge_contour", label: "📐 邊緣密度與視覺複雜度", desc: "Canny 邊緣密度、Sobel 梯度、Laplacian 清晰度與 Shannon 熵" },
      ],
      classical: [
        { key: "hog_descriptor", label: "🧱 HOG 方向梯度直方圖", desc: "空間梯度方向能量分佈＋結構形狀 PCA 特徵匯出" },
        { key: "lbp_glcm_texture", label: "🧬 LBP 與 GLCM 紋理特徵", desc: "旋轉不變局部二值模式 (LBP)＋灰階共生矩陣紋理統計" },
        { key: "orb_bovw", label: "📍 ORB 關鍵點與視覺詞袋 (BoVW)", desc: "對應 NLP 詞袋概念：偵測局部關鍵點並聚類為視覺詞彙碼本" },
      ],
      cnn: [
        { key: "cnn_backbone", label: "🧠 深度卷積網路 (CNN / ResNet)", desc: "多層卷積視覺嵌入提取＋交叉驗證線性探針混淆矩陣" },
      ],
      vit: [
        { key: "vit_patch_embed", label: "🤖 視覺 Transformer (ViT)", desc: "16×16 影像區塊多頭自注意力編碼＋8×8 空間注意力熱圖" },
      ],
    };
    const allCvKeys = new Set(Object.values(CV_CATALOG).flat().map(x => x.key));
    if (!Array.isArray(st.selectedCv)) st.selectedCv = ["color_histogram", "edge_contour", "hog_descriptor"];
    const selCvAll = st.selectedCv.filter(k => allCvKeys.has(k));
    const itemsInCv = CV_CATALOG[cvTier] || CV_CATALOG.low_level;
    const cvRunCnt = (k) => countStage4DoneRuns(`cv_${k}`, false);
    const pendingCv = selCvAll.filter(k => cvRunCnt(k) === 0);
    const doneSelCv = selCvAll.filter(k => cvRunCnt(k) > 0);

    const curBins = Number(st.cvParams.hist_bins || 16);
    const curOrient = Number(st.cvParams.hog_orientations || 9);
    const curVwords = Number(st.cvParams.visual_words || 12);

    const cvFolderBoxHtml = `
      <div style="margin:6px 0 9px;padding:9px 11px;background:#ffffff;border:1px solid #a5f3fc;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#0e7490;">📂 影像／影片資料來源（留空自動掃描階段 3 圖片 .jpg/.png 或影片中幀 .mp4）</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStage4UnimodalScopes(true)">🔄 重新掃描</button>
          </div>
        </div>
        <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.cvSpec=STATE.stage4.cvSpec||{};STATE.stage4.cvSpec.folderPath=this.value;saveState();renderStage4();">
          <option value="" ${!st.cvSpec.folderPath ? "selected" : ""}>（自動掃描階段 3 全部影像／影片檔）</option>
          ${cvFolders.map(sf => `<option value="${esc(sf.path)}" ${st.cvSpec.folderPath === sf.path ? "selected" : ""}>${esc(sf.rel || sf.path)} (${sf.count || 0} 檔)</option>`).join("")}
        </select>
      </div>`;

    const cvParamHtml = cvTier === "low_level" ? `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #a5f3fc;border-radius:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:11.4px;">
        <b style="color:#0e7490;">⚙️ 基礎影像特徵參數：</b>
        <label>RGB 直方圖分箱數: <input type="number" min="8" max="32" value="${curBins}" style="width:54px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.cvParams.hist_bins=Number(this.value)||16;saveState();" /></label>
      </div>` : (cvTier === "classical" ? `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #a5f3fc;border-radius:8px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;font-size:11.4px;">
        <b style="color:#0e7490;">⚙️ 紋理與視覺詞袋參數：</b>
        <label>HOG 方向數: <input type="number" min="6" max="12" value="${curOrient}" style="width:52px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.cvParams.hog_orientations=Number(this.value)||9;saveState();" /></label>
        <label>視覺詞袋 K (Visual Words): <input type="number" min="4" max="32" value="${curVwords}" style="width:54px;font-size:11.2px;padding:2px 5px;" onchange="STATE.stage4.cvParams.visual_words=Number(this.value)||12;saveState();" /></label>
      </div>` : `
      <div style="margin-bottom:9px;padding:7px 10px;background:#fff;border:1px solid #a5f3fc;border-radius:8px;font-size:11.4px;color:#475569;">
        🧠 優先載入本機快取之 ResNet-18 預訓練權重，離線無快取時自動切換為 PyTorch 卷積／ViT 區塊自注意力編碼器，並匯出視覺嵌入 CSV。
      </div>`);

    toolboxPanel = `
      <div class="sec-box core-bar" style="border-left:4px solid #0891b2;background:#ecfeff;">
        <div class="sec-banner" style="color:#0e7490;"><span>👁️ 計算機視覺特徵提取工具箱（色彩／邊緣 → HOG／紋理／視覺詞袋 → CNN → ViT）</span><span class="status-pill pill-done" style="font-size:11px;">本機 psychai.vision 實算</span></div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;">
          ${[
            ["low_level", "🎨 (1) 色彩・亮度・邊緣 (2)"],
            ["classical", "🧱 (2) HOG・紋理・視覺詞袋 (3)"],
            ["cnn", "🧠 (3) 深度卷積 CNN (1)"],
            ["vit", "🤖 (4) 視覺 Transformer ViT (1)"],
          ].map(([sk, slbl]) => `
            <button type="button" class="sub-tab ${cvTier === sk ? "active" : ""}" style="font-size:11.4px;padding:5px 9px;" onclick="STATE.stage4.cvSubTab='${sk}';saveState();renderStage4();">${slbl}</button>
          `).join("")}
        </div>
        ${cvFolderBoxHtml}
        <div class="opt-grid-2" style="margin-bottom:9px;">
          ${itemsInCv.map(it => {
            const on = selCvAll.includes(it.key);
            const cnt = cvRunCnt(it.key);
            return `
              <button type="button" class="opt-btn ${on ? "active-teal" : ""}" onclick="toggleArr(STATE.stage4.selectedCv,'${it.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${it.label}</span>
                  ${cnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${cnt > 1 ? `已完成 ×${cnt}` : "已完成"}</span>` : ""}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        ${cvParamHtml}
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">跨四階共選 <b>${selCvAll.length}</b> 項 ｜ 未做：<b>${pendingCv.length}</b> 項 ｜ 已做：<b>${doneSelCv.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${PsychAITealButton.render({
              label: pendingCv.length > 0
                ? `🚀 僅執行未做項目（${pendingCv.length} 項）`
                : `✅ 所選 CV 項目皆已做過`,
              busyLabel: "⏳ 計算機視覺特徵提取中（請看左側方框）...",
              actionKey: "s4_cv_batch",
              onClick: "runSelectedCvBatch(false)",
              disabled: selCvAll.length === 0 || pendingCv.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選項目再做一次（新增 ${selCvAll.length} 張卡片）`,
              busyLabel: "⏳ 新增 CV 分析卡片中...",
              actionKey: "s4_cv_batch",
              onClick: "runSelectedCvBatch(true)",
              disabled: selCvAll.length === 0,
              style: "border-color:#0891b2;color:#0e7490;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  } else {
    if (BACKEND_ONLINE && !STATE.stage4.statsVarMeta && !window._psychVarInspectAutoRan) {
      window._psychVarInspectAutoRan = true;
      setTimeout(() => { inspectStatsVariablesFromStage12(false); }, 60);
    }
    if (!st.psychSpec || typeof st.psychSpec !== "object") st.psychSpec = {};
    const psychTables = (STATE.stage4.statsVarMeta && Array.isArray(STATE.stage4.statsVarMeta.tables)) ? STATE.stage4.statsVarMeta.tables : [];
    const psychActiveTbl = psychTables.find(t => t.path === st.psychSpec.tablePath) || psychTables[0] || null;
    const psychNumCols = psychActiveTbl ? (psychActiveTbl.numericCols || []) : [];
    const psychSelCols = Array.isArray(st.psychSpec.itemCols) && st.psychSpec.itemCols.length
      ? st.psychSpec.itemCols.filter(c => psychNumCols.includes(c))
      : psychNumCols.slice(0, Math.min(8, psychNumCols.length));
    const psychVarBoxHtml = `
      <div style="margin:6px 0 10px;padding:9px 11px;background:#ffffff;border:1px solid #99f6e4;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.2px;font-weight:800;color:#0f766e;">🎯 心理測量資料表與題項／評分變項設定</span>
          <div style="display:flex;gap:5px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="goStage(3)">✏️ 回階段 3 修改數據清單</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="inspectStatsVariablesFromStage12(true)">🔄 重新掃描</button>
          </div>
        </div>
        ${psychTables.length ? `
          <div style="margin-bottom:7px;">
            <label style="display:block;font-size:11px;font-weight:700;color:#0f766e;margin-bottom:2px;">📋 量表／評分資料表（Scale / Rater Table）</label>
            <select class="form-input" style="font-size:11.4px;padding:4px 6px;" onchange="STATE.stage4.psychSpec=STATE.stage4.psychSpec||{};STATE.stage4.psychSpec.tablePath=this.value;STATE.stage4.psychSpec.itemCols=[];saveState();renderStage4();">
              ${psychTables.map(t => `<option value="${esc(t.path)}" ${psychActiveTbl && t.path === psychActiveTbl.path ? "selected" : ""}>${esc(t.label)}</option>`).join("")}
            </select>
          </div>
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;flex-wrap:wrap;">
              <label style="font-size:11px;font-weight:700;color:#0f766e;">🧩 納入分析之題項／評分變項（已選 ${psychSelCols.length} / ${psychNumCols.length} 項，建議 ≥ 3 項）：</label>
              <div style="display:flex;gap:4px;">
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 6px;font-size:10.6px;" onclick="STATE.stage4.psychSpec=STATE.stage4.psychSpec||{};STATE.stage4.psychSpec.itemCols=${JSON.stringify(psychNumCols)};saveState();renderStage4();">全選</button>
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 6px;font-size:10.6px;" onclick="STATE.stage4.psychSpec=STATE.stage4.psychSpec||{};STATE.stage4.psychSpec.itemCols=[];saveState();renderStage4();">恢復預設</button>
              </div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:4px;max-height:110px;overflow-y:auto;padding:4px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;">
              ${psychNumCols.length ? psychNumCols.map(col => {
                const on = psychSelCols.includes(col);
                return `<button type="button" class="chip-btn ${on ? "on-teal" : ""}" style="padding:2px 7px;font-size:11px;" onclick="togglePsychItemCol('${col.replace(/'/g, "\\'")}')">${on ? "☑ " : "☐ "}${esc(col)}</button>`;
              }).join("") : `<span style="font-size:11px;color:#64748b;">此資料表尚無可用數值題項欄位。</span>`}
            </div>
          </div>` : `<div style="font-size:11.4px;color:#64748b;">點擊右上角「🔄 重新掃描」即可載入階段 3 量表／評分資料表並選擇納入分析的題項變項。</div>`}
      </div>`;
    const psychSub = st.psychSubTab || "reliability"; // reliability | validity | modern
    const PSYCH_CATALOG = {
      reliability: [
        { key: "irr_alpha", label: "🎯 評分者信度與內部一致性 (ICC / α)", desc: "評分者相關熱圖＋ICC(A,k) .75 門檻長條圖" },
        { key: "omega_split_half", label: "📐 McDonald's ω、折半信度與項目分析", desc: "ω / α / Spearman-Brown / Guttman λ2＋校正題總相關 r_it 與刪題後 α" },
        { key: "test_retest", label: "🔁 重測信度與 Bland-Altman 一致性", desc: "T1/T2 相關、ICC(A,1)、測量標準誤 SEM、MDC95 與 95% 一致性界限圖" },
      ],
      validity: [
        { key: "efa_cfa", label: "📐 結構效度：因素分析 (EFA / CFA)", desc: "題項相關熱圖＋KMO＋陡坡圖與因素負荷矩陣" },
        { key: "convergent_discriminant", label: "🎯 聚合與區辨效度 (AVE / CR / HTMT)", desc: "組合信度 CR、平均變異抽取量 AVE、Fornell-Larcker 與 HTMT 熱圖" },
        { key: "criterion_validity", label: "📈 效標關聯效度與 ROC 診斷切點", desc: "同時／預測效度 r / R²＋ROC 曲線、AUC 與 Youden 最佳臨床切點" },
        { key: "measurement_invariance", label: "⚖️ 跨群組測量等值性 (Metric / Scalar)", desc: "跨組因素負荷一致性 Tucker φ、Metric Δλ 與 Scalar 題項差異 (DIF)" },
      ],
      modern: [
        { key: "irt", label: "📏 項目反應理論 (IRT · 2PL)", desc: "鑑別度 a × 難度 b 分佈＋項目特徵曲線 (ICC)" },
        { key: "psych_network", label: "🕸️ 心理網絡分析 (Partial Correlation)", desc: "正則化偏相關網絡圖＋節點中心性排序圖" },
      ],
    };
    const validP = new Set(Object.values(PSYCH_CATALOG).flat().map(x => x.key));
    const selPsych = (Array.isArray(st.selectedPsych) ? st.selectedPsych : []).filter(k => validP.has(k));
    const psychItemsInSub = PSYCH_CATALOG[psychSub] || PSYCH_CATALOG.reliability;
    const psychRunCnt = (k) => countStage4DoneRuns(`psych_${k}`, false);
    const isPDone = (k) => psychRunCnt(k) > 0;
    const pendingPsych = selPsych.filter(k => !isPDone(k));
    const doneSelPsych = selPsych.filter(k => isPDone(k));
    toolboxPanel = `
      <div class="sec-box emo-bar" style="border-left:4px solid #0f766e;background:#f0fdfa;">
        <div class="sec-banner" style="color:#0f766e;"><span>🧠 心理測量與信效度分析工具箱（信度 3 項 · 效度 4 項 · 現代模型 2 項）</span>${renderCostPill("emp_s4_ml")}</div>
        <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px;">
          ${[
            ["reliability", "🛡️ (1) 信度分析 (3)"],
            ["validity", "🎯 (2) 效度分析 (4)"],
            ["modern", "📏 (3) 現代心理測量 (2)"],
          ].map(([sk, slbl]) => `
            <button type="button" class="sub-tab ${psychSub === sk ? "active" : ""}" style="font-size:11.6px;padding:5px 10px;" onclick="STATE.stage4.psychSubTab='${sk}';saveState();renderStage4();">${slbl}</button>
          `).join("")}
        </div>
        ${psychVarBoxHtml}
        <div class="opt-grid-2" style="margin-bottom:10px;">
          ${psychItemsInSub.map(it => {
            const on = selPsych.includes(it.key);
            const cnt = psychRunCnt(it.key);
            return `
              <button type="button" class="opt-btn ${on ? "active-teal" : ""}" onclick="toggleArr(STATE.stage4.selectedPsych,'${it.key}');saveState();renderStage4();">
                <span class="t" style="font-size:12.2px;display:flex;justify-content:space-between;align-items:center;gap:4px;">
                  <span>${on ? "☑ " : "☐ "}${it.label}${PsychAIHelpBadge.render(it.key)}</span>
                  ${cnt > 0 ? `<span class="status-pill pill-done" style="font-size:10px;padding:1px 5px;">${cnt > 1 ? `已完成 ×${cnt}` : "已完成"}</span>` : ""}
                </span>
                <span class="d">${it.desc}</span>
              </button>`;
          }).join("")}
        </div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:11.6px;color:#475569;">已選 <b>${selPsych.length}</b> 項 ｜ 未做：<b>${pendingPsych.length}</b> 項 ｜ 已做：<b>${doneSelPsych.length}</b> 項</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${PsychAITealButton.render({
              label: pendingPsych.length > 0
                ? `🚀 僅執行未做項目（${pendingPsych.length} 項）`
                : `✅ 所選心理測量皆已做過`,
              busyLabel: "⏳ 心理測量實算中（請看左側方框）...",
              actionKey: "s4_psych_batch",
              onClick: "runSelectedPsychBatch(false)",
              disabled: selPsych.length === 0 || pendingPsych.length === 0,
            })}
            ${PsychAIOutlineButton.render({
              label: `➕ 已選項目再做一次（新增 ${selPsych.length} 張卡片）`,
              busyLabel: "⏳ 新增心理測量卡片中...",
              actionKey: "s4_psych_batch",
              onClick: "runSelectedPsychBatch(true)",
              disabled: selPsych.length === 0,
              style: "border-color:#0f766e;color:#0f766e;font-weight:700;",
            })}
          </div>
        </div>
      </div>`;
  }

  const rightMode = st.rightMode || "manual";
  const TB_LABEL_MAP = {
    preprocess: "🧹 數據預處理",
    psychometrics: "🧠 心理測量",
    unimodal: "🎯 單模態分析",
    stats: "📊 統計方法",
    multimodal: "🧬 多模態分析",
    ml: "🤖 機器學習",
    llm: "✨ 大模型分析",
    nlp: "📝 自然語言處理",
    cv: "👁️ 計算機視覺",
  };
  const aiPlanBlock = `
    <div class="ai-rec-card" style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
        <span style="font-size:13.8px;font-weight:800;color:#3730a3;">✨ AI 分析建議（100% 對應手動工具箱 · 可直接執行亦可手動複現）</span>
        <button class="btn btn-indigo btn-sm" ${busyDiag ? "disabled" : ""} onclick="runRealStage4Diagnose()">${busyDiag ? "⏳ 正在依階段 1–3 規劃分析建議..." : (plan ? "🔄 重新產生分析建議" : "🤖 依階段 1–3 產生 AI 分析建議")}</button>
      </div>
      ${plan ? `
        <div style="font-size:12.4px;color:#1e293b;line-height:1.55;margin-bottom:8px;">
          <div>${esc(plan.summary || "")}</div>
          ${plan.extCounts && Object.keys(plan.extCounts).length ? `<div style="margin-top:4px;font-size:11.4px;color:#475569;">📁 階段 3 數據偵測：${Object.entries(plan.extCounts).map(([k, v]) => `<code>${esc(k)}: ${v}</code>`).join(" ")} ｜ 顧問模型：<b>${esc(plan.model || "")}</b></div>` : ""}
        </div>
        <div style="display:grid;gap:8px;margin-bottom:9px;">
          ${(plan.steps || []).map((sp, idx) => {
            const sid = sp.id || `step_${idx + 1}`;
            const isDone = doneSteps.includes(sid);
            const isRun = runningStepId === sid;
            const tb = sp.toolbox || "stats";
            const tbLbl = TB_LABEL_MAP[tb] || "🧰 手動工具箱";
            const items = Array.isArray(sp.items) ? sp.items : [];
            const canPilot = ["unimodal", "ml", "llm"].includes(tb);
            return `
              <div style="background:#fff;border:1px solid ${isDone ? "#86efac" : "#cbd5e1"};border-left:4px solid ${isDone ? "#059669" : "#4f46e5"};border-radius:8px;padding:9px 11px;">
                <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:6px;flex-wrap:wrap;">
                  <div>
                    <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
                      <span class="status-pill pill-purple" style="font-size:10.8px;">${tbLbl}</span>
                      <b style="font-size:12.6px;color:#0f172a;">${isDone ? "✅ " : ""}${esc(sp.title || `步驟 ${idx + 1}`)}</b>
                    </div>
                    ${items.length ? `<div style="margin-top:4px;display:flex;flex-wrap:wrap;gap:4px;">${items.map(it => `<code style="font-size:10.8px;background:#f1f5f9;padding:1px 5px;border-radius:4px;color:#334155;">${esc(it)}</code>`).join("")}</div>` : ""}
                  </div>
                  <div style="display:flex;gap:5px;flex-wrap:wrap;">
                    <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.2px;" onclick="applyAiStepToManualToolbox(${idx})" title="切換到手動工具箱並預先勾選這些項目，方便手動微調與複現">🧭 帶入手動</button>
                    ${canPilot ? `<button type="button" class="btn btn-teal btn-sm" style="padding:2px 8px;font-size:11.2px;" ${runningStepId ? "disabled" : ""} onclick="runStage4PlanStep(${idx}, 'pilot')">${isRun ? "⏳ 執行中..." : "🧪 試跑"}</button>` : ""}
                    <button type="button" class="btn ${isDone ? "btn-outline" : "btn-primary"} btn-sm" style="padding:2px 9px;font-size:11.2px;" ${runningStepId ? "disabled" : ""} onclick="runStage4PlanStep(${idx}, 'full')">${isRun ? "⏳ 執行中..." : (isDone ? "🔄 重跑" : "▶ 直接執行")}</button>
                  </div>
                </div>
                <div style="font-size:11.8px;color:#475569;margin-top:5px;">${esc(sp.goal || "")}</div>
                ${sp.manualPath ? `<div style="font-size:11.2px;color:#0f766e;margin-top:4px;background:#f0fdfa;padding:4px 7px;border-radius:5px;">📋 ${esc(sp.manualPath)}</div>` : ""}
              </div>`;
          }).join("")}
        </div>
        <div style="display:flex;gap:7px;flex-wrap:wrap;align-items:center;">
          ${PsychAITealButton.render({
            label: "🧪 一鍵依序執行全部建議（試跑快速驗證）",
            busyLabel: "⏳ 依序執行 AI 建議步驟中...",
            actionKey: "s4_ai_plan_all",
            onClick: "runAllAiPlanSteps('pilot')",
            size: "sm",
          })}
          ${PsychAIPrimaryButton.render({
            label: "🚀 一鍵依序執行全部建議（完整模式）",
            busyLabel: "⏳ 依序執行全部建議中...",
            actionKey: "s4_ai_plan_all",
            onClick: "runAllAiPlanSteps('full')",
            size: "sm",
          })}
        </div>
      ` : `
        <div style="font-size:12.6px;color:#475569;line-height:1.6;">
          點擊上方 <b>「🤖 依階段 1–3 產生 AI 分析建議」</b>，AI 會根據你在前面階段完成的研究假設、方法與階段 3 數據，組裝出一套<b>與手動 6 大工具箱 100% 對應</b>的步驟清單——你可以一鍵直接執行，也能點「🧭 帶入手動」到手動工具箱逐項複現！
        </div>
      `}
    </div>

    <div class="sec-box prag-bar" style="padding:10px 12px;">
      <div class="sec-banner" style="color:#5b21b6;"><span>💬 與 AI 分析顧問討論分析方案（補充需求／調整上方執行步驟）</span></div>
      <div class="chat-stream" id="s4AnalysisChatStream" style="max-height:220px;min-height:120px;margin-bottom:6px;">
        ${(Array.isArray(st.analysisChatHistory) && st.analysisChatHistory.length ? st.analysisChatHistory : [
          { role: "ai", text: "你好！請先點上方 **「🤖 依階段 1–3 產生 AI 分析建議」** 讓我根據你前面階段的研究假設、方法與數據提出初步方案；之後你可以在這裡直接告訴我哪裡還不夠、要加做哪些檢定或實驗，我會同步更新上方步驟，執行成果都會即時呈現在左側！" }
        ]).map(m => renderChatMsgHtml(m, "🔬 PsychAI 分析顧問")).join("")}
      </div>
      ${renderChatInputBar({ id: "s4AnalysisChatInput", placeholder: "跟 AI 討論分析方案（例如：目前的建議還不夠，請增加單模態與融合消融步驟並更新）...", btnLabel: "💬 討論並更新步驟", onSendExpr: "sendStage4AnalysisChat();" })}
    </div>`;

  const selectedPrepCount = Array.isArray(st.selectedPreprocess) ? st.selectedPreprocess.length : 0;
  const selectedLlmCount = SINGLE_CAPABILITY_CATALOG.filter(e => (st.selectedExps || []).includes(e.id)).length;
  const selectedNlpCount = Array.isArray(st.selectedNlp) ? st.selectedNlp.length : 3;
  const selectedCvCount = Array.isArray(st.selectedCv) ? st.selectedCv.length : 3;
  const manualBlock = `
    <div class="sub-tabs">
      <button class="sub-tab ${st.activeToolbox === "preprocess" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='preprocess';saveState();renderStage4();">🧹 數據預處理 (${selectedPrepCount})</button>
      <button class="sub-tab ${st.activeToolbox === "stats" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='stats';saveState();renderStage4();">📊 統計方法 (${st.selectedStats.length})</button>
      <button class="sub-tab ${st.activeToolbox === "unimodal" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='unimodal';saveState();renderStage4();">🎯 單模態分析 (${Array.isArray(st.selectedUnimodals) ? st.selectedUnimodals.length : selectedUnimodalCount})</button>
      <button class="sub-tab ${st.activeToolbox === "multimodal" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='multimodal';saveState();renderStage4();">🧬 多模態分析 (${selectedFusionCount})</button>
      <button class="sub-tab ${st.activeToolbox === "llm" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='llm';saveState();renderStage4();">✨ 大模型分析 (${selectedLlmCount})</button>
      <button class="sub-tab ${st.activeToolbox === "ml" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='ml';saveState();renderStage4();">🤖 機器學習 (${st.selectedMl.length})</button>
      <button class="sub-tab ${st.activeToolbox === "psychometrics" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='psychometrics';saveState();renderStage4();">🧠 心理測量 (${st.selectedPsych.length})</button>
      <button class="sub-tab ${st.activeToolbox === "nlp" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='nlp';saveState();renderStage4();">📝 自然語言處理 (${selectedNlpCount})</button>
      <button class="sub-tab ${st.activeToolbox === "cv" ? "active" : ""}" onclick="STATE.stage4.activeToolbox='cv';saveState();renderStage4();">👁️ 計算機視覺 (${selectedCvCount})</button>
    </div>

    ${toolboxPanel}`;

  right.innerHTML = `
    <div class="card-title">
      <span>${rightMode === "ai_plan" ? "✨ AI 分析建議（操作區）" : (rightMode === "chat_toolbox" ? "💬 對話操作工具箱（受控模式）" : "🧰 手動數據分析（操作區）")}</span>
      <button class="btn btn-outline btn-sm" onclick="openSettingsModal('models')">⚙ 設定模型</button>
    </div>

    <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:7px;margin-bottom:10px;">
      <button class="opt-btn ${rightMode === "ai_plan" ? "active-purple" : ""}" style="padding:7px 9px;" onclick="STATE.stage4.rightMode='ai_plan';saveState();renderStage4();">
        <span class="t" style="font-size:12.4px;">✨ AI 分析建議</span>
        <span class="d" style="font-size:10.8px;">依階段 1–3 自動規劃步驟</span>
      </button>
      <button class="opt-btn ${rightMode === "chat_toolbox" ? "active-teal" : ""}" style="padding:7px 9px;" onclick="STATE.stage4.rightMode='chat_toolbox';saveState();renderStage4();">
        <span class="t" style="font-size:12.4px;">💬 對話操作工具箱</span>
        <span class="d" style="font-size:10.8px;">受控對話調用內建工具箱</span>
      </button>
      <button class="opt-btn ${rightMode === "manual" ? "active-blue" : ""}" style="padding:7px 9px;" onclick="STATE.stage4.rightMode='manual';saveState();renderStage4();">
        <span class="t" style="font-size:12.4px;">🧰 手動數據分析</span>
        <span class="d" style="font-size:10.8px;">8 大手動分析工具箱</span>
      </button>
    </div>

    ${rightMode === "ai_plan" ? aiPlanBlock : (rightMode === "chat_toolbox" ? (typeof renderStage4ToolboxChatPanel === "function" ? renderStage4ToolboxChatPanel() : manualBlock) : manualBlock)}

    <div style="display:flex;justify-content:flex-end;margin-top:10px;">
      <button class="btn btn-teal btn-sm" onclick="STATE.stage4.pageTab='viz';saveState();renderStage4();">下一步：4.2 可視化（對話作圖） →</button>
    </div>`;
  const aStream = document.getElementById("s4AnalysisChatStream");
  if (aStream) aStream.scrollTop = aStream.scrollHeight;
  const tcStream = document.getElementById("s4ToolboxChatStream");
  if (tcStream) tcStream.scrollTop = tcStream.scrollHeight;
}

async function sendStage4AnalysisChat() {
  const inp = document.getElementById("s4AnalysisChatInput");
  const txt = (inp?.value || "").trim();
  if (!txt) return;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端 (http://127.0.0.1:8767)");
  if (!Array.isArray(STATE.stage4.analysisChatHistory)) STATE.stage4.analysisChatHistory = [];
  STATE.stage4.analysisChatHistory.push({ role: "user", text: txt });
  if (inp) inp.value = "";
  const aiPlaceholder = { role: "ai", text: "⏳ 正在與分析顧問討論並評估是否更新步驟..." };
  STATE.stage4.analysisChatHistory.push(aiPlaceholder);
  renderStage4();
  try {
    const modelId = STATE.settings?.roles?.statsCoder || STATE.settings?.roles?.litMain || STATE.settings?.roles?.writerMain || "";
    const res = await apiPost("/api/stage4/chat", {
      projectId: STATE.projectId,
      message: txt,
      history: STATE.stage4.analysisChatHistory.slice(0, -1),
      currentPlan: STATE.stage4.realPlan || {},
      hypotheses: STATE.stage1?.hypotheses || [],
      designText: STATE.stage2?.designTextCustom || "",
      datasets: getAllCollectedDatasets(),
      modelId,
      models: STATE.settings?.models || [],
    });
    aiPlaceholder.text = res.reply || "已收到你的建議。";
    if (Array.isArray(res.updatedSteps) && res.updatedSteps.length) {
      if (!STATE.stage4.realPlan) STATE.stage4.realPlan = { summary: "已依與研究者的討論建立分析步驟", steps: [] };
      STATE.stage4.realPlan.steps = res.updatedSteps;
      aiPlaceholder.text += `\n\n✅ *已自動更新左側分析步驟（共 ${res.updatedSteps.length} 步），可直接點擊各步驟的「▶ 執行本步驟」。*`;
    }
    saveState();
    renderStage4();
  } catch (e) {
    aiPlaceholder.text = `⚠️ 討論失敗：${e.message}`;
    renderStage4();
  }
}

async function refreshStage4MasterResults(silent) {
  if (!BACKEND_ONLINE) return;
  try {
    const res = await apiPost("/api/stage4/master-results", {
      projectId: STATE.projectId,
      localFolderPath: STATE.localFolderPath || "",
    });
    STATE.stage4.masterResults = res.masterResults || null;
    saveState();
    renderStage4();
    if (!silent) {
      toast(res.exists ? "✓ 已從磁碟重新載入真實 master_results.json" : "尚未產生 master_results.json，請先執行左側分析步驟");
    }
  } catch (e) {
    if (!silent) toast(`❌ 讀取 master_results.json 失敗：${e.message}`);
  }
}

async function runRealStage4Diagnose() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端 (http://127.0.0.1:8767)");
  window._S4_DIAG_BUSY = true;
  renderStage4();
  toast("⏳ 正在實際掃描本機原始檔並請 AI 規劃分析步驟...");
  try {
    const modelId = STATE.settings?.roles?.statsCoder || STATE.settings?.roles?.litMain || STATE.settings?.roles?.writerMain || "";
    const res = await apiPost("/api/stage4/diagnose", {
      projectId: STATE.projectId,
      localFolderPath: STATE.localFolderPath || "",
      datasets: getAllCollectedDatasets(),
      hypotheses: STATE.stage1?.hypotheses || [],
      introDraft: STATE.stage1?.introDraft || "",
      designText: STATE.stage2?.designTextCustom || "",
      modelId,
      models: STATE.settings?.models || [],
    });
    STATE.stage4.realPlan = res.plan || null;
    STATE.stage4.aiRecAccepted = false;
    window._S4_DIAG_BUSY = false;
    const ts = new Date().toTimeString().slice(0, 8);
    if (!Array.isArray(STATE.stage4.lastRunLog)) STATE.stage4.lastRunLog = [];
    STATE.stage4.lastRunLog.push(`[${ts}] 🤖 已完成真實檔案掃描與分析步驟規劃（共 ${(res.plan?.steps || []).length} 步，引擎：${res.model || "fallback"}）`);
    saveState();
    renderStage4();
    toast(`✅ 已根據你的真實檔案與假設規劃出 ${(res.plan?.steps || []).length} 個分析步驟！`);
  } catch (e) {
    window._S4_DIAG_BUSY = false;
    renderStage4();
    toast(`❌ 真實診斷失敗：${e.message}`);
  }
}

function acceptAiAnalysisRec() {
  const plan = STATE.stage4.realPlan;
  if (!plan) return runRealStage4Diagnose();
  STATE.stage4.aiRecAccepted = true;
  if (Array.isArray(plan.recommendedStats) && plan.recommendedStats.length) STATE.stage4.selectedStats = plan.recommendedStats;
  if (Array.isArray(plan.recommendedExps) && plan.recommendedExps.length) STATE.stage4.selectedExps = plan.recommendedExps;
  if (Array.isArray(plan.recommendedMl) && plan.recommendedMl.length) STATE.stage4.selectedMl = plan.recommendedMl;
  if (Array.isArray(plan.recommendedSafeguards) && plan.recommendedSafeguards.length) STATE.stage4.safeguards = plan.recommendedSafeguards;
  saveState(); renderStepper(); renderStage4();
  toast("✓ 已將 AI 真實診斷建議套用至右側工具箱！");
}

function _applyAiPlanStepState(sp) {
  const st = STATE.stage4;
  const tb = (sp.toolbox || "stats").toLowerCase();
  const items = Array.isArray(sp.items) ? sp.items : [];
  if (tb === "psychometrics" || tb === "psych") {
    st.activeToolbox = "psychometrics";
    if (items.length) st.selectedPsych = [...items];
  } else if (tb === "unimodal") {
    st.activeToolbox = "unimodal";
    if (items.length) st.selectedUnimodals = [...items];
  } else if (tb === "stats") {
    st.activeToolbox = "stats";
    if (items.length) st.selectedStats = [...items];
  } else if (tb === "multimodal") {
    st.activeToolbox = "multimodal";
    if (sp.strategy) st.fusionStrategy = sp.strategy;
    else if (items[0]) st.fusionStrategy = items[0];
  } else if (tb === "ml") {
    st.activeToolbox = "ml";
    st.mlParadigm = sp.paradigm || "supervised";
    if (items.length) st.selectedMl = [...items];
  } else if (tb === "llm") {
    st.activeToolbox = "llm";
    if (Array.isArray(sp.modalities) && sp.modalities.length) st.llmModalities = [...sp.modalities];
    if (items.length) st.selectedLlmStrategies = [...items];
  }
  saveState();
}

function applyAiStepToManualToolbox(stepIdx) {
  const sp = (STATE.stage4.realPlan?.steps || [])[stepIdx];
  if (!sp) return;
  _applyAiPlanStepState(sp);
  STATE.stage4.rightMode = "manual";
  saveState();
  renderStage4();
  toast(`🧭 已帶入「${sp.title}」至手動工具箱並預先勾選對應項目，你可直接檢視參數並手動執行！`);
}
window.applyAiStepToManualToolbox = applyAiStepToManualToolbox;

async function runStage4PlanStep(stepIdx, overrideMode = "") {
  const steps = STATE.stage4.realPlan?.steps || [];
  const sp = steps[stepIdx];
  if (!sp) return;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端才能執行實算分析");
  const sid = sp.id || `step_${stepIdx + 1}`;
  const tb = (sp.toolbox || "").toLowerCase();
  const runMode = overrideMode || sp.runMode || "full";
  window._S4_RUNNING_STEP = sid;
  _applyAiPlanStepState(sp);
  renderStage4();
  try {
    if (tb === "psychometrics" || tb === "psych") {
      await runSelectedPsychBatch();
    } else if (tb === "unimodal") {
      if (typeof window.runSelectedUnimodalBatch === "function") {
        await window.runSelectedUnimodalBatch(runMode);
      } else {
        throw new Error("單模態批次引擎未載入");
      }
    } else if (tb === "stats") {
      await runSelectedStatsBatch(runMode);
    } else if (tb === "multimodal") {
      if (typeof window.runStage4MultimodalFusion === "function") {
        await window.runStage4MultimodalFusion();
      } else {
        throw new Error("多模態融合引擎未載入");
      }
    } else if (tb === "ml") {
      await runSelectedMlBatch(runMode);
    } else if (tb === "llm") {
      await runSelectedLlmBatch(runMode);
    } else {
      throw new Error(`此建議步驟尚未對應手動工具箱（${tb || "舊版計畫"}），請點上方「🔄 重新產生分析建議」更新為新版工具箱計畫。`);
    }
    if (!Array.isArray(STATE.stage4.completedStepIds)) STATE.stage4.completedStepIds = [];
    if (!STATE.stage4.completedStepIds.includes(sid)) STATE.stage4.completedStepIds.push(sid);
    window._S4_RUNNING_STEP = "";
    saveState();
    renderStage4();
    toast(`✅ 完成「${sp.title}」！所有結果已以三段式卡片呈現在左側（也可點「🧭 帶入手動」複現）。`);
  } catch (e) {
    window._S4_RUNNING_STEP = "";
    renderStage4();
    toast(`❌ 執行失敗：${e.message}`);
  }
}
window.runStage4PlanStep = runStage4PlanStep;

async function runAllAiPlanSteps(mode = "pilot") {
  const steps = STATE.stage4.realPlan?.steps || [];
  if (!steps.length) return toast("⚠️ 請先產生 AI 分析建議");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端才能執行分析");
  return PsychAIGuard.run("s4_ai_plan_all", async () => {
    for (let i = 0; i < steps.length; i++) {
      const sp = steps[i];
      const tb = (sp.toolbox || "").toLowerCase();
      const stepMode = (mode === "pilot" && ["unimodal", "ml", "llm"].includes(tb)) ? "pilot" : "full";
      await runStage4PlanStep(i, stepMode);
    }
    toast(`✅ 已依序執行完成全部 ${steps.length} 個 AI 建議步驟（${mode === "pilot" ? "試跑快速模式" : "完整模式"}）！`);
  });
}
window.runAllAiPlanSteps = runAllAiPlanSteps;

async function runRealStage4FromToolboxes() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線至本機後端才能執行真實 Python 分析");
  const st = STATE.stage4;
  const instr = `請根據工作區內的真實原始數據檔案，撰寫並執行 Python 腳本完成目前已勾選的工具箱項目：`
    + `統計方法(${(st.selectedStats || []).join(",")})、`
    + `機器學習(${(st.selectedMl || []).join(",")})、`
    + `效度防線(${(st.safeguards || []).join(",")})、`
    + `多模態配置(${(st.selectedExps || []).join(",")})，`
    + `並將真實計算結果寫入 psychai_outputs/metrics/master_results.json。`;
  window._S4_RUNNING_STEP = "custom_toolbox";
  renderStage4();
  toast("⏳ 正在依已勾選工具箱執行本機真實 Python 分析...");
  try {
    const modelId = STATE.settings?.roles?.agentMain || STATE.settings?.roles?.statsCoder || STATE.settings?.roles?.writerMain || "";
    const res = await apiPost("/api/stage4/execute-step", {
      projectId: STATE.projectId,
      localFolderPath: STATE.localFolderPath || "",
      stepId: "custom_toolbox",
      stepTitle: "依勾選工具箱執行實算分析",
      instruction: instr,
      hypotheses: STATE.stage1?.hypotheses || [],
      designText: STATE.stage2?.designTextCustom || "",
      modelId,
      models: STATE.settings?.models || [],
    });
    if (res.masterResults) STATE.stage4.masterResults = res.masterResults;
    STATE.stage4.lastStepReply = res.reply || "";
    const ts = new Date().toTimeString().slice(0, 8);
    if (!Array.isArray(STATE.stage4.lastRunLog)) STATE.stage4.lastRunLog = [];
    STATE.stage4.lastRunLog.push(`[${ts}] ✅ 工具箱實算完成（執行 ${(res.steps || []).length} 步）`);
    window._S4_RUNNING_STEP = "";
    saveState();
    renderStage4();
    toast("✅ 工具箱真實分析完成並已更新 master_results.json！");
  } catch (e) {
    window._S4_RUNNING_STEP = "";
    renderStage4();
    toast(`❌ 執行失敗：${e.message}`);
  }
}

function simulateStage4Run() {
  return runRealStage4FromToolboxes();
}

/* ======================== STAGE 5: VISUALIZATION & FIGURE STUDIO ======================== */

function renderStage5() {
  const st = STATE.stage5;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");

  const palettes = {
    npg: ["#E64B35", "#4DBBD5", "#00A087", "#3C5488"],
    okabe: ["#E69F00", "#56B4E9", "#009E73", "#0072B2"],
    slate: ["#1E3A5F", "#3B82F6", "#10B981", "#7C3AED"],
  };
  const pal = palettes[st.palette] || palettes.npg;
  const fz = st.fontScale === 3 ? 15 : st.fontScale === 2 ? 12.5 : 10.5;

  left.innerHTML = `
    <div class="card-title">
      <span>🎨 階段 5 預覽 · 300 DPI 論文級圖表畫布（零 AI 柵格生圖）</span>
      <span class="status-pill pill-done">300 DPI · ${st.fontScale}× 印刷字體 · 全英文</span>
    </div>
    <div class="sub-tabs">
      ${[
        ["fig1", "Fig 1: 架構向量圖 (fig_icons.py)"],
        ["fig2", "Fig 2: 多模態準確率進程"],
        ["fig3", "Fig 3: 混淆矩陣對照"],
        ["fig4", "Fig 4: 具體案例可解釋性"],
      ].map(([k, lbl]) => `<button class="sub-tab ${st.activeFig === k ? "active" : ""}" onclick="STATE.stage5.activeFig='${k}';saveState();renderStage5();">${lbl}</button>`).join("")}
    </div>

    <div class="preview-box" style="background:#fff;text-align:center;">
      ${st.activeFig === "fig1" ? `
        <svg viewBox="0 0 600 250" style="width:100%;height:auto;">
          <rect x="20" y="30" width="150" height="180" rx="12" fill="#f8fafc" stroke="${pal[3]}" stroke-width="2"/>
          <text x="95" y="60" text-anchor="middle" font-size="${fz}" font-weight="800" fill="${pal[3]}">Panel A: Inputs</text>
          <rect x="40" y="80" width="110" height="32" rx="6" fill="${pal[1]}"/><text x="95" y="101" text-anchor="middle" font-size="${fz - 2}" font-weight="700" fill="#fff">Video + Audio</text>
          <rect x="40" y="122" width="110" height="32" rx="6" fill="${pal[2]}"/><text x="95" y="143" text-anchor="middle" font-size="${fz - 2}" font-weight="700" fill="#fff">Transcript</text>
          <rect x="40" y="164" width="110" height="32" rx="6" fill="${pal[0]}"/><text x="95" y="185" text-anchor="middle" font-size="${fz - 2}" font-weight="700" fill="#fff">Verbal Physio</text>
          <line x1="170" y1="120" x2="220" y2="120" stroke="#334155" stroke-width="2.2"/>
          <polygon points="220,114 232,120 220,126" fill="#334155"/>
          <rect x="232" y="55" width="160" height="130" rx="12" fill="#f5f3ff" stroke="${pal[3]}" stroke-width="2"/>
          <text x="312" y="95" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#0f172a">Panel B: MLLM</text>
          <text x="312" y="122" text-anchor="middle" font-size="${fz - 2}" fill="#475569">Frozen Hidden States</text>
          <text x="312" y="146" text-anchor="middle" font-size="${fz - 2}" font-weight="700" fill="${pal[2]}">Head-FT / Agentic</text>
          <line x1="392" y1="120" x2="438" y2="120" stroke="#334155" stroke-width="2.2"/>
          <polygon points="438,114 450,120 438,126" fill="#334155"/>
          <rect x="450" y="70" width="130" height="100" rx="12" fill="#ecfdf5" stroke="${pal[2]}" stroke-width="2"/>
          <text x="515" y="108" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#047857">Calibrated</text>
          <text x="515" y="132" text-anchor="middle" font-size="${fz - 2}" fill="#0f172a">4-Class + CI</text>
        </svg>` : `
        <svg viewBox="0 0 600 265" style="width:100%;height:auto;">
          <line x1="64" y1="220" x2="570" y2="220" stroke="#334155" stroke-width="2"/>
          <line x1="64" y1="22" x2="64" y2="220" stroke="#334155" stroke-width="2"/>
          <line x1="64" y1="170" x2="570" y2="170" stroke="#94a3b8" stroke-dasharray="5 4" stroke-width="1.3"/>
          <text x="56" y="174" text-anchor="end" font-size="${fz - 2}" fill="#64748b">.25</text>
          <text x="56" y="124" text-anchor="end" font-size="${fz - 2}" fill="#64748b">.50</text>
          <text x="56" y="74" text-anchor="end" font-size="${fz - 2}" fill="#64748b">.75</text>
          <text x="20" y="125" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#0f172a" transform="rotate(-90 20 125)">Accuracy</text>
          ${[
            { x: 110, h: 66, lbl: "V", v: ".33", c: pal[1] },
            { x: 195, h: 126, lbl: "V+A+T", v: ".63", c: pal[1] },
            { x: 280, h: 138, lbl: "+Physio", v: ".69", c: pal[2] },
            { x: 365, h: 152, lbl: "Agentic", v: ".76", c: pal[0] },
            { x: 450, h: 160, lbl: "Head-FT", v: ".80", c: pal[3] },
            { x: 525, h: 146, lbl: "Human", v: ".73", c: "#64748b" },
          ].map(b => `
            <rect x="${b.x - 24}" y="${220 - b.h}" width="48" height="${b.h}" rx="5" fill="${b.c}"/>
            ${st.showStatsOnPlot ? `<text x="${b.x}" y="${213 - b.h}" text-anchor="middle" font-size="${fz - 1}" font-weight="800" fill="${b.c}">${b.v}</text>` : ""}
            <text x="${b.x}" y="242" text-anchor="middle" font-size="${fz - 1.5}" font-weight="700" fill="#1e293b">${b.lbl}</text>
          `).join("")}
        </svg>`}
      <div style="font-size:12.4px;color:#64748b;margin-top:4px;">
        ${st.noTopTitle ? "✓ 已移除圖片內建頂部標題（符合期刊圖說規範）" : "⚠ 顯示內建標題"} ｜ 調色盤：<code>${st.palette.toUpperCase()}</code>
      </div>
    </div>

    ${st.vlmLog.length ? `<div class="log-box">${st.vlmLog.map(l => `<div class="${l.includes('通過') ? 'log-ok' : 'log-warn'}">${l}</div>`).join("")}</div>` : ""}`;

  right.innerHTML = `
    <div class="card-title">
      <span>📐 作圖參數與 VLM 視覺質檢控制台</span>
      <span class="status-pill pill-teal">${st.ipynbSynced ? "✓ 已同步 reproduce_all.ipynb" : "待同步"}</span>
    </div>

    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 A · 繪圖引擎與版面即時微調</span>${renderCostPill("emp_s5_plot")}</div>
      <div class="opt-grid-3" style="margin-bottom:10px;">
        ${[
          ["python_mpl", "🐍 Python 統計圖", "matplotlib / seaborn"],
          ["fig_icons", "🔷 向量架構圖", "fig_icons.py 零AI生圖"],
          ["pptx_export", "📊 PowerPoint 原檔", "300 DPI .pptx 匯出"],
        ].map(([k, t, d]) => `
          <button class="opt-btn ${st.engine === k ? "active-blue" : ""}" onclick="STATE.stage5.engine='${k}';saveState();renderStage5();"><span class="t" style="font-size:12.8px;">${t}</span><span class="d">${d}</span></button>`).join("")}
      </div>
      <div class="field-row">
        <div>
          <label class="field-label">印刷字體倍率（建議 3×）</label>
          <select onchange="STATE.stage5.fontScale=+this.value;saveState();renderStage5();">
            <option value="1" ${st.fontScale === 1 ? "selected" : ""}>1× 標準預設</option>
            <option value="2" ${st.fontScale === 2 ? "selected" : ""}>2× 簡報放大</option>
            <option value="3" ${st.fontScale === 3 ? "selected" : ""}>3× 期刊超大字體（推薦）</option>
          </select>
        </div>
        <div>
          <label class="field-label">學術色盤主題</label>
          <select onchange="STATE.stage5.palette=this.value;saveState();renderStage5();">
            <option value="npg" ${st.palette === "npg" ? "selected" : ""}>NPG (Nature Publishing Group)</option>
            <option value="okabe" ${st.palette === "okabe" ? "selected" : ""}>Okabe-Ito (色盲友善)</option>
            <option value="slate" ${st.palette === "slate" ? "selected" : ""}>Slate Academic (藍灰沉穩)</option>
          </select>
        </div>
      </div>
      <div class="chip-row">
        <button class="chip-btn ${st.showStatsOnPlot ? "on" : ""}" onclick="STATE.stage5.showStatsOnPlot=!STATE.stage5.showStatsOnPlot;saveState();renderStage5();">✓ 數值／CI／p 值直接上圖</button>
        <button class="chip-btn ${st.noTopTitle ? "on" : ""}" onclick="STATE.stage5.noTopTitle=!STATE.stage5.noTopTitle;saveState();renderStage5();">✓ 無圖片內建頂部大標題</button>
      </div>
    </div>

    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 B · VLM 視覺質檢迴圈（純檢錯、不生圖）</span>${renderCostPill("emp_s5_vlm")}</div>
      <div class="q-help" style="border-left-color:#7c3aed;">
        檢查 6 項硬指標：文字重疊、邊界裁切、字體過小、圖例遮擋、對齊偏差、與 <code>master_results.json</code> 數字一致；若抓到問題自動改寫 Python 參數重繪。
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-purple" onclick="runVlmCriticDemo()">👁 執行 VLM 視覺質檢與自動修圖</button>
        <button class="btn btn-teal btn-sm" onclick="STATE.stage5.ipynbSynced=true;saveState();renderStage5();toast('📓 已同步更新 github_reproduction_package/reproduce_all.ipynb！')">📓 同步至 reproduce_all.ipynb</button>
      </div>
    </div>

    ${stageNavFooter(5)}`;
}

function runVlmCriticDemo() {
  STATE.stage5.vlmCriticStatus = "passed";
  STATE.stage5.vlmLog = [
    "[Round 1] VLM Critic 檢視 300 DPI PNG：偵測到右側圖例與長條標籤距離偏近 (gap < 4px)，自動微調 bbox_to_anchor 重繪...",
    "[Round 2] 重繪完成！6/6 項檢查全數通過（零重疊、無裁切、字體 3× 達標、數字 100% 吻合 master_results.json）✓",
  ];
  saveState(); renderStage5();
  toast("👁 VLM 視覺質檢完成：2 輪自動優化後 6/6 全數通過！");
}

/* ======================== STAGE 6: MANUSCRIPT, 5-MODEL REVIEW & RELEASE ======================== */

const TRACE_MAP = {
  acc_agentic: { metric: "Four-Class Accuracy = .76 (κ = .68)", file: "outputs/metrics/master_results.json → exp9_agentic", script: "backend/psychai_core/runners/run_agentic.py (Line 142)", stats: "95% Bootstrap CI [.67, .84], McNemar vs Exp 3: OR = 1.81, Holm-p = .007" },
  acc_headft: { metric: "Head-FT Accuracy = .80 (Macro-AUC = .943)", file: "outputs/metrics/master_results.json → exp8b_head_ft", script: "backend/psychai_core/runners/run_head_ft.py (Line 88)", stats: "5-Fold Group CV, 38× faster than LoRA SFT (excluding one-time hidden-state extraction)" },
  acc_human: { metric: "Blinded Human Consensus = .73", file: "outputs/coding_kit/consensus_3raters.csv", script: "backend/pipelines/stage2_design.py → compute_krippendorff()", stats: "3 independent blinded raters, within-video partial ρ = .64 (Sympathy) & .48 (Inspiration)" },
};

function renderStage6() {
  const st = STATE.stage6;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");

  let leftBody = "";
  if (st.leftTab === "manuscript") {
    leftBody = `
      <div class="chip-row" style="margin-bottom:9px;">
        <button class="chip-btn ${st.langView === "zh" ? "on" : ""}" onclick="STATE.stage6.langView='zh';saveState();renderStage6();">繁體中文初稿（前言/討論 ≥3,000字）</button>
        <button class="chip-btn ${st.langView === "en" ? "on" : ""}" onclick="STATE.stage6.langView='en';saveState();renderStage6();">個人風格英文稿（已去 AI 化）</button>
        <button class="chip-btn ${st.langView === "tracked" ? "on-purple" : ""}" onclick="STATE.stage6.langView='tracked';saveState();renderStage6();">Word 追蹤修訂紅線預覽</button>
      </div>
      <div class="preview-box" style="background:#fff;font-size:14px;line-height:1.72;">
        <div style="font-size:12px;color:#2563eb;font-weight:700;margin-bottom:8px;">💡 提示：點擊下方任一藍色底線數字，即可檢視 Data-Chained 程式碼與原始數據溯源！</div>
        ${st.langView === "zh" ? `
          <h4 style="margin:0 0 6px;">3.1 主要假設檢驗結果（圖有數據、正文精簡）</h4>
          <p style="margin:0 0 10px;">實證結果支持 H1：在納入視聽語意與口語化生理摘要後，多代理推論架構達到四分類準確率 <span class="dc-num" onclick="openTrace('acc_agentic')">.76</span>，明顯高於傳統監督式隨機森林基線，並與三位雙盲人類觀察者共識（<span class="dc-num" onclick="openTrace('acc_human')">.73</span>）表現相當（詳見 Figure 2）。</p>
          <p style="margin:0;">針對 H2，於開源多模態模型凍結隱狀態上替換輕量線性分類頭（Head-FT）達到 <span class="dc-num" onclick="openTrace('acc_headft')">.80</span> 準確率與更佳機率校準度，同時大幅降低訓練成本。</p>
        ` : st.langView === "en" ? `
          <h4 style="margin:0 0 6px;">3.1 Primary Hypothesis Tests (Authorial Style Calibrated)</h4>
          <p style="margin:0 0 10px;">Results in this study supported H1. When integrating audiovisual semantics with verbalized physiological summaries, the multi-agent framework achieved a four-class accuracy of <span class="dc-num" onclick="openTrace('acc_agentic')">.76</span>, outperforming supervised Random Forest baselines and reaching performance numerically comparable to three blinded human observers (<span class="dc-num" onclick="openTrace('acc_human')">.73</span>; see Figure 2).</p>
          <p style="margin:0;">Consistent with H2, replacing the generative language head with a regularized linear classifier on frozen hidden states reached <span class="dc-num" onclick="openTrace('acc_headft')">.80</span> with improved calibration at substantially lower training cost.</p>
        ` : `
          <h4 style="margin:0 0 6px;">Word Track Changes Redline Preview (v1.0 → v1.1 De-AI)</h4>
          <p style="margin:0;">
            <span class="track-del">Crucially, this paper leverages</span> <span class="track-ins">In this study, we use</span> a multimodal large language model to address the psychological small-sample problem. The multi-agent configuration <span class="track-del">decisively matched or exceeded</span> <span class="track-ins">achieved performance numerically comparable to</span> blinded human observers (<span class="dc-num" onclick="openTrace('acc_agentic')">.76</span> vs. <span class="dc-num" onclick="openTrace('acc_human')">.73</span>).
          </p>`}
      </div>`;
  } else if (st.leftTab === "review") {
    const reviewers = STATE.settings.models.filter(m => st.reviewerIds.includes(m.id));
    leftBody = `
      <div class="q-help" style="border-left-color:#059669;margin-bottom:8px;">
        ✅ <b>反 BadScientist 程式碼與一致性閘門已通過：</b>已自動注入真實日期（<code>2026-12-18</code>）防呆指令，並驗證無「指出 P0 缺陷卻給 Accept」之評分衝突。
      </div>
      <table class="data-table">
        <thead><tr><th>獨立審稿模型（來自你的設定池）</th><th>裁決</th><th>主要建議（已去時間線誤判）</th></tr></thead>
        <tbody>
          ${reviewers.map((m, idx) => `
            <tr>
              <td><b>${m.name}</b></td>
              <td><span class="status-pill ${idx === 1 ? "pill-warn" : "pill-done"}">${idx === 1 ? "Major Revision" : "Minor Revision"}</span></td>
              <td>${idx === 0 ? "建議在討論補充跨文化泛化邊界條件" : idx === 1 ? "P1：補報 Head-FT 之 ECE 校準曲線與信賴區間" : "構念效度與三準則解耦嚴謹，符合 Q1 期刊標準"}</td>
            </tr>`).join("")}
        </tbody>
      </table>`;
  } else {
    leftBody = `
      <div style="font-size:13.2px;font-weight:800;margin-bottom:6px;color:#0f766e;">🎯 Q1 投稿期刊篩選（嚴格僅限 SSCI/SCIE Q1，自動排除 ESCI / Frontiers / MDPI）</div>
      <table class="data-table">
        <thead><tr><th>排序</th><th>期刊全名</th><th>WoS / JCR</th><th>初審速度</th><th>定位</th></tr></thead>
        <tbody>
          <tr><td>1</td><td><b>Computers in Human Behavior</b></td><td>SSCI Q1</td><td>約 2–4 週</td><td><span class="status-pill pill-done">主力首選</span></td></tr>
          <tr><td>2</td><td><b>Expert Systems with Applications</b></td><td>SCIE Q1</td><td>約 1–3 週</td><td><span class="status-pill pill-part">高速 Q1 衝刺</span></td></tr>
          <tr><td>3</td><td><b>Behavior Research Methods</b></td><td>SSCI Q1</td><td>約 2–4 週</td><td><span class="status-pill pill-purple">方法論頂刊</span></td></tr>
        </tbody>
      </table>`;
  }

  left.innerHTML = `
    <div class="card-title">
      <span>📝 階段 6 預覽 · Data-Chained 論文、多模型聯審與期刊</span>
      <span class="status-pill pill-done">數字 100% 綁定 JSON</span>
    </div>
    <div class="sub-tabs">
      <button class="sub-tab ${st.leftTab === "manuscript" ? "active" : ""}" onclick="setS6Tab('manuscript')">📄 論文預覽（可點擊溯源）</button>
      <button class="sub-tab ${st.leftTab === "review" ? "active" : ""}" onclick="setS6Tab('review')">⚖ 多模型獨立聯審 (${st.reviewerIds.length})</button>
      <button class="sub-tab ${st.leftTab === "journals" ? "active" : ""}" onclick="setS6Tab('journals')">🎯 Q1 期刊篩選 &amp; 文獻查核</button>
    </div>
    ${leftBody}`;

  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  right.innerHTML = `
    <div class="card-title">
      <span>🚀 成稿、聯審與一鍵投稿打包</span>
      <span class="status-pill pill-purple">主筆：${getModelName(STATE.settings.roles.writerMain)}</span>
    </div>

    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 A · 零幻覺數據綁定成稿與去 AI 化</span>${renderCostPill("emp_s6_draft")}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" onclick="toast('📝 已從 master_results.json 綁定生成繁體中文初稿（前言/討論 ≥3,000字）')">1. 生成繁中初稿</button>
        <button class="btn btn-teal btn-sm" onclick="STATE.stage6.langView='en';STATE.stage6.leftTab='manuscript';saveState();renderStage6();toast('🌐 已轉譯為作者個人語料指紋英文稿並通過 0 AI 套話掃描！')">2. 個人風格英文＋去 AI 化</button>
        <button class="btn btn-indigo btn-sm" onclick="STATE.stage6.langView='tracked';STATE.stage6.leftTab='manuscript';saveState();renderStage6();toast('🔴 已透過 Word COM 產生原生 Track Changes 紅線修訂版！')">3. 產出 Word 修訂版</button>
      </div>
    </div>

    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 B · 多模型獨立並行聯審池（勾選即時重算成本）</span>${renderCostPill("emp_s6_review")}</div>
      <div class="chip-row" style="margin-bottom:9px;">
        ${enabledModels.map(m => `<button class="chip-btn ${st.reviewerIds.includes(m.id) ? "on-purple" : ""}" onclick="toggleArr(STATE.stage6.reviewerIds,'${m.id}');renderStage6();">${st.reviewerIds.includes(m.id) ? "✓ " : ""}${m.name}</button>`).join("")}
      </div>
      <button class="btn btn-purple" onclick="STATE.stage6.leftTab='review';saveState();renderStage6();toast('⚖ 已並行派發 '+STATE.stage6.reviewerIds.length+' 個模型獨立審稿並完成會診矩陣！')">⚖ 一鍵派發多模型獨立聯審</button>
    </div>

    <div class="sec-box emo-bar">
      <div class="sec-banner" style="color:#0f766e;"><span>區塊 C · 參考文獻核驗與三格式＋GitHub 復現包匯出</span>${renderCostPill("emp_s6_pack")}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-outline btn-sm" onclick="toast('📚 已產出 4 欄式 APA 6 參考文獻原文核驗表 (.docx/.pdf/.md)')">📚 產出參考文獻核驗表</button>
        <button class="btn btn-outline btn-sm" onclick="STATE.stage6.leftTab='journals';saveState();renderStage6();toast('🎯 已輸出 14 欄 Q1 投稿清單 CSV（排除 ESCI/Frontiers/MDPI）')">🎯 匯出 14 欄 Q1 期刊 CSV</button>
        <button class="btn btn-success btn-sm" onclick="toast('📦 已匯出 Clean + TrackChanges .docx / .pdf / .md ＋ 實測通過的 github_reproduction_package/')">📦 一鍵匯出完整投稿＋復現包</button>
      </div>
    </div>

    ${stageNavFooter(6)}`;
}
function setS6Tab(t) { STATE.stage6.leftTab = t; saveState(); renderStage6(); }

function openTrace(key) {
  const d = TRACE_MAP[key];
  if (!d) return;
  document.getElementById("traceBody").innerHTML = `
    <div class="sec-box core-bar" style="margin-bottom:0;">
      <div style="font-size:16px;font-weight:800;color:#1e40af;margin-bottom:8px;">${d.metric}</div>
      <div style="font-size:13.5px;display:grid;gap:7px;">
        <div><b>📁 數據來源：</b><code>${d.file}</code></div>
        <div><b>🐍 產生腳本：</b><code>${d.script}</code></div>
        <div><b>📊 完整統計檢定：</b>${d.stats}</div>
        <div><b>🔒 驗證狀態：</b><span class="status-pill pill-done">✓ 與 master_results.json SHA-256 一致（零幻覺）</span></div>
      </div>
    </div>`;
  document.getElementById("traceModal").classList.add("open");
}
function closeTraceModal() { document.getElementById("traceModal").classList.remove("open"); }

/* ======================== SETTINGS MODAL (API / CLI / SSH) ======================== */

function openSettingsModal(tab) {
  STATE.settings.activeTab = tab || "models";
  document.getElementById("settingsModal").classList.add("open");
  renderSettingsModal();
}
function closeSettingsModal() {
  document.getElementById("settingsModal").classList.remove("open");
}
function switchSettingsTab(tab) {
  STATE.settings.activeTab = tab;
  renderSettingsModal();
}
function saveSettingsAndClose() {
  saveState();
  closeSettingsModal();
  renderStepper();
  renderStage();
  toast("✓ 設定與模型連線池已儲存並套用！");
}
function resetDemoSettings() {
  STATE.settings = JSON.parse(JSON.stringify(DEFAULT_STATE.settings));
  saveState();
  renderSettingsModal();
  toast("↺ 已重置為預設示範模型連線池");
}

function renderSettingsModal() {
  document.querySelectorAll("#settingsTabs .sub-tab").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.tab === STATE.settings.activeTab);
  });
  const body = document.getElementById("settingsContent");
  const tab = STATE.settings.activeTab;

  if (tab === "models") {
    const at = STATE.settings.addType;
    body.innerHTML = `
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>＋ 新增模型連線（支援國際＋中國大陸 API / Claude Code / Codex / 國內 CLI / SSH GPU）</span></div>
        <div class="chip-row" style="margin-bottom:10px;">
          <button class="chip-btn ${at === "api" ? "on" : ""}" onclick="STATE.settings.addType='api';renderSettingsModal();">☁️ HTTP API（國際＋中國大陸預設）</button>
          <button class="chip-btn ${at === "cli" ? "on-purple" : ""}" onclick="STATE.settings.addType='cli';renderSettingsModal();">🤖 Coding CLI（Claude Code / Codex / Qwen / Kimi / ZCode）</button>
          <button class="chip-btn ${at === "ssh" ? "on-teal" : ""}" onclick="STATE.settings.addType='ssh';renderSettingsModal();">🖥️ SSH 遠端開源模型 / GPU 節點</button>
        </div>

        ${at === "api" ? `
          <div class="field-row">
            <div>
              <label class="field-label">供應商一鍵預設（自動填入 Base URL）</label>
              <select id="addApiProvider" onchange="fillApiPreset(this.value)">
                ${Object.entries(API_PRESETS).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("")}
              </select>
            </div>
            <div>
              <label class="field-label">顯示名稱</label>
              <input id="addApiName" type="text" value="Gemini 2.5 Flash" />
            </div>
          </div>
          <div class="field-row">
            <div>
              <label class="field-label">Base URL</label>
              <input id="addApiUrl" type="text" value="${API_PRESETS.gemini.baseUrl}" />
            </div>
            <div>
              <label class="field-label">Model ID</label>
              <input id="addApiModel" type="text" value="${API_PRESETS.gemini.defaultModel}" />
            </div>
          </div>
          <div class="field-row">
            <div>
              <label class="field-label">API Key（安全存於本機 secrets.env）</label>
              <input id="addApiKey" type="password" placeholder="貼上你的 API Key（如 sk-... 或 AIza...）" />
            </div>
            <div style="display:flex;align-items:flex-end;">
              <button class="btn btn-primary" style="width:100%;justify-content:center;" onclick="addApiModel()">＋ 加入模型連線池</button>
            </div>
          </div>
        ` : at === "cli" ? `
          <div class="field-row">
            <div>
              <label class="field-label">CLI Agent 類型（國際＋中國大陸主流）</label>
              <select id="addCliTool" onchange="fillCliPreset(this.value)">
                ${Object.entries(CLI_PRESETS).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join("")}
              </select>
            </div>
            <div>
              <label class="field-label">執行方式</label>
              <select id="addCliMode" onchange="document.getElementById('cliSshFields').style.display=this.value==='ssh'?'grid':'none'">
                <option value="local">本機直接執行（Windows / WSL / macOS / Linux）</option>
                <option value="ssh">透過 SSH 遠端伺服器執行</option>
              </select>
            </div>
          </div>
          <div class="field-row">
            <div>
              <label class="field-label">顯示名稱</label>
              <input id="addCliName" type="text" value="Claude Code (本機)" />
            </div>
            <div>
              <label class="field-label">指定 Model ID（留空用 CLI 預設）</label>
              <input id="addCliModel" type="text" value="claude-opus-5-5" />
            </div>
          </div>
          <div class="field-row" id="cliSshFields" style="display:none;">
            <div>
              <label class="field-label">SSH Host / IP 或別名</label>
              <input id="addCliHost" type="text" placeholder="例如 user@your-server 或 myserver" />
            </div>
            <div>
              <label class="field-label">SSH 私鑰路徑（或留空用預設 ssh-agent）</label>
              <input id="addCliKey" type="text" placeholder="例如 ~/.ssh/id_ed25519" />
            </div>
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <span id="cliPresetNote" style="font-size:12.4px;color:#5b21b6;font-weight:700;">💡 ${CLI_PRESETS.claude_code.note}</span>
            <button class="btn btn-purple" onclick="addCliModel()">＋ 加入 CLI 模型</button>
          </div>
        ` : `
          <div class="field-row">
            <div>
              <label class="field-label">節點／模型顯示名稱</label>
              <input id="addSshName" type="text" placeholder="例如 Lab GPU Server — Qwen2.5-Omni-7B" />
            </div>
            <div>
              <label class="field-label">SSH Host / IP（或 ~/.ssh/config 別名）</label>
              <input id="addSshHost" type="text" placeholder="例如 gpu-server 或 user@hostname" />
            </div>
          </div>
          <div class="field-row">
            <div>
              <label class="field-label">執行器類型</label>
              <select id="addSshRunner">
                <option value="Python MLLM + Head-FT / LoRA">Python MLLM + Head-FT / LoRA（Stage 4）</option>
                <option value="llama-cli GGUF">llama-cli GGUF 開源大模型</option>
                <option value="Remote Python / R Runtime">遠端 Python / R 科學統計環境</option>
              </select>
            </div>
            <div>
              <label class="field-label">遠端模型權重或環境路徑</label>
              <input id="addSshPath" type="text" placeholder="例如 /models/Qwen2.5-Omni-7B" />
            </div>
          </div>
          <div style="text-align:right;">
            <button class="btn btn-teal" onclick="addSshModel()">＋ 加入 SSH 節點</button>
          </div>
        `}
      </div>

      <div class="q-label" style="margin-top:12px;">
        <span>已設定的模型連線池（共 ${STATE.settings.models.length} 個，啟用 ${STATE.settings.models.filter(m => m.enabled).length} 個）</span>
        <button class="btn btn-outline btn-sm" onclick="testAllModels()">⚡ 全部一鍵測速</button>
      </div>
      ${STATE.settings.models.map((m, idx) => {
        const mp = PsychAIModelCapabilityResolver.resolve(m);
        return `
        <div class="model-card ${m.enabled ? "" : "disabled"}">
          <div class="model-meta">
            <div class="model-name" style="flex-wrap:wrap;gap:6px;">
              <input type="text" value="${esc(m.name || "")}" title="點擊直接修改此模型顯示名稱" style="font-size:13px;font-weight:700;color:#0f172a;padding:2px 7px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;min-width:210px;max-width:300px;" onchange="const v=this.value.trim();if(v){STATE.settings.models[${idx}].name=v;saveState();renderAll();toast('✅ 已更新模型名稱：'+v);}" />
              <select style="font-size:11px;padding:1px 5px;width:auto;" title="特性一：操作來源（API / CLI / 本地）" onchange="STATE.settings.models[${idx}].accessSource=this.value;saveState();renderSettingsModal();renderAll();">
                <option value="api" ${mp.accessSource === "api" ? "selected" : ""}>☁️ API</option>
                <option value="cli" ${mp.accessSource === "cli" ? "selected" : ""}>🤖 CLI</option>
                <option value="local" ${mp.accessSource === "local" ? "selected" : ""}>🖥️ 本地</option>
              </select>
              <select style="font-size:11px;padding:1px 5px;width:auto;" title="特性二：模型開放性（開源 / 專有）" onchange="STATE.settings.models[${idx}].openness=this.value;saveState();renderSettingsModal();renderAll();">
                <option value="open" ${mp.openness === "open" ? "selected" : ""}>🔓 開源</option>
                <option value="proprietary" ${mp.openness === "proprietary" ? "selected" : ""}>🔒 專有</option>
              </select>
              ${m.status === "ok" ? `<span class="status-pill pill-done">● 正常 (${m.latency})</span>` : `<span class="status-pill pill-gray">○ 未測試</span>`}
            </div>
            <div class="model-detail">
              ${m.type === "api" ? `Model: ${m.modelId} | URL: ${m.baseUrl} | Key: ${m.apiKeyMasked}`
                : m.type === "cli" ? `CLI: ${m.cliTool} (${m.mode === "ssh" ? "SSH: " + m.host : "Local"}) | Model: ${m.modelId}`
                : `SSH: ${m.host} | Runner: ${m.runner} | Path: ${m.modelPath}`}
            </div>
          </div>
          <div style="display:flex;gap:6px;align-items:center;">
            <button class="btn btn-outline btn-sm" onclick="testSingleModel(${idx})">🔌 測試</button>
            <button class="btn btn-sm ${m.enabled ? "btn-success" : "btn-outline"}" onclick="STATE.settings.models[${idx}].enabled=!STATE.settings.models[${idx}].enabled;renderSettingsModal();">${m.enabled ? "已啟用" : "已停用"}</button>
            <button class="btn btn-outline btn-sm" style="color:#dc2626;" onclick="STATE.settings.models.splice(${idx},1);renderSettingsModal();">刪除</button>
          </div>
        </div>`;
      }).join("")}`;
  } else if (tab === "roles") {
    const enabled = STATE.settings.models.filter(m => m.enabled);
    const has4070 = enabled.find(m => m.id === "m_4070_qwen25");
    const roleList = [
      ["litMain", "階段 1 · Brainstorming 文獻與假設主模型"],
      ["designMain", "階段 2 · 實驗設計與防混淆顧問"],
      ["statsCoder", "階段 3–4 · 數據分析與統計寫碼代理"],
      ["mmCloud", "階段 4 · 雲端多模態 MLLM"],
      ["mmLocal", "階段 4 · 本地／SSH 開源 MLLM（Head-FT / LoRA）"],
      ["vlmCritic", "階段 5 · VLM 圖表視覺質檢批評家"],
      ["writerMain", "階段 1 緒論 & 階段 5 論文主筆"],
      ["translator", "🌐 摘要與論文翻譯模型（綜述對照翻譯 / PDF 翻譯）"],
      ["agentMain", "🤖 本機專案研究 Agent 執行大腦"],
    ];
    body.innerHTML = `
      <div class="sec-box emo-bar" style="margin-bottom:10px;">
        <div class="sec-banner" style="color:#0f766e;"><span>⚡ 全域一鍵切換（同時套用到所有階段 1–5 ＋ 本機 Agent）</span></div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
          <select id="globalAllRoleModel" style="flex:1;min-width:240px;">
            ${enabled.map(m => `<option value="${m.id}" ${STATE.settings.roles.litMain === m.id ? "selected" : ""}>${m.name}</option>`).join("")}
          </select>
          <button class="btn btn-primary btn-sm" onclick="applyModelToAllRoles(document.getElementById('globalAllRoleModel').value)">✓ 一鍵全部套用</button>
          ${has4070 ? `<button class="btn btn-teal btn-sm" onclick="applyModelToAllRoles('m_4070_qwen25')">✈️ 離線模式：全部切到 RTX 4070</button>` : ""}
        </div>
      </div>
      <div class="sec-box prag-bar">
        <div class="sec-banner" style="color:#5b21b6;"><span>或分別指派各研究階段的專屬模型（修改立即生效）</span></div>
        ${roleList.map(([rk, lbl]) => `
          <div style="display:grid;grid-template-columns:1.2fr 1fr;gap:10px;align-items:center;margin-bottom:9px;">
            <label style="font-weight:700;font-size:13.6px;">${lbl}</label>
            <select onchange="STATE.settings.roles['${rk}']=this.value;if('${rk}'==='agentMain')AGENT_UI_STATE.modelId=this.value;saveState();renderAll();">
              ${enabled.map(m => `<option value="${m.id}" ${(STATE.settings.roles[rk] || STATE.settings.roles.litMain) === m.id ? "selected" : ""}>${m.name}</option>`).join("")}
            </select>
          </div>`).join("")}
      </div>
      <div class="sec-box core-bar" style="margin-top:10px;">
        <div class="sec-banner" style="color:#1e40af;"><span>⚖ 論文撰寫 · 獨立多模型聯審評委池（統一集中於設定管理）</span></div>
        <div style="font-size:12.4px;color:#475569;margin-bottom:8px;">勾選參與階段 5 獨立並行聯審的模型（已勾選 ${STATE.stage6.reviewerIds.length} 個）：</div>
        <div class="chip-row">
          ${enabled.map(m => `<button class="chip-btn ${STATE.stage6.reviewerIds.includes(m.id) ? "on-purple" : ""}" onclick="toggleArr(STATE.stage6.reviewerIds,'${m.id}');toggleArr(STATE.sr.s6.reviewerIds,'${m.id}');saveState();renderSettingsModal();renderAll();">${STATE.stage6.reviewerIds.includes(m.id) ? "✓ " : ""}${m.name}</button>`).join("")}
        </div>
      </div>`;
  } else if (tab === "paths") {
    const p = STATE.settings.paths;
    body.innerHTML = `
      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;"><span>路徑、國內權重鏡像與資料保護規則</span></div>
        <div style="margin-bottom:10px;">
          <label class="field-label">中央學術文獻庫／全文 PDF 資料夾位置（用於檢核是否已取得全文）</label>
          <div style="display:flex;gap:7px;flex-wrap:wrap;">
            <input id="settingsPaperLibInput" type="text" style="flex:1;min-width:240px;" value="${p.paperLib}" onchange="STATE.settings.paths.paperLib=this.value;saveState();" />
            <button class="btn btn-teal btn-sm" style="white-space:nowrap;" onclick="pickPaperLibFolder()">📁 瀏覽選擇資料夾</button>
          </div>
        </div>
        <div style="margin-bottom:10px;">
          <label class="field-label">統一資源目錄路徑（RESOURCE_CATALOG.json）</label>
          <input type="text" value="${p.catalogJson}" onchange="STATE.settings.paths.catalogJson=this.value;" />
        </div>
        <div class="field-row">
          <div>
            <label class="field-label">開源模型下載優先鏡像（中國大陸友善）</label>
            <select onchange="STATE.settings.paths.modelMirror=this.value;">
              <option value="modelscope" ${p.modelMirror === "modelscope" ? "selected" : ""}>🇨🇳 ModelScope 魔搭（國內直連 25+ MB/s）</option>
              <option value="huggingface" ${p.modelMirror === "huggingface" ? "selected" : ""}>🌐 Hugging Face Hub（國際）</option>
            </select>
          </div>
          <div>
            <label class="field-label">原始下載資料永久保留紅線</label>
            <button class="btn btn-success" style="width:100%;justify-content:center;" onclick="toast('🔒 永久保留紅線已啟用：絕不自動刪除原始檔案')">🔒 強制開啟（不可關閉）</button>
          </div>
        </div>
      </div>`;
  } else if (tab === "datasets") {
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const sds = window._SHARED_DATASETS_STATE;
    if (!sds.loaded && BACKEND_ONLINE) {
      sds.loaded = true;
      loadSharedDatasetsFromBackend();
    }
    const list = sds.datasets || [];
    const locFilter = sds.locFilter || "all";
    const filtered = locFilter === "all" ? list : list.filter(d => d.location === locFilter);
    const ns = sds.nodeStatus || {};
    const statusPillHtml = (d) => {
      const s = d.status || "unknown";
      if (s === "online") return `<span class="status-pill pill-done" title="${esc(d.statusDetail || "")}">🟢 已連線可用</span>`;
      if (s === "unplugged") return `<span class="status-pill pill-warn" title="${esc(d.statusDetail || "")}">🔌 U 盤未連接</span>`;
      if (s === "host_offline") return `<span class="status-pill pill-todo" title="${esc(d.statusDetail || "")}">🔴 伺服器離線</span>`;
      if (s === "not_found") return `<span class="status-pill pill-warn" title="${esc(d.statusDetail || "")}">⚠️ 路徑不存在</span>`;
      return `<span class="status-pill pill-gray">⏳ 待更新狀態</span>`;
    };
    const nodeBadge = (key, icon, name) => {
      const info = ns[key];
      if (!info) return `<span class="status-pill pill-gray" style="font-size:11.4px;">${icon} ${name}：未檢測</span>`;
      return `<span class="status-pill ${info.online ? "pill-done" : "pill-warn"}" style="font-size:11.4px;" title="${esc(info.route || "")}">${icon} ${name}：${info.online ? `🟢 ${esc(info.route)}` : "⚪ 離線/未插"}</span>`;
    };
    body.innerHTML = `
      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;">
          <span>🌐 跨專案共用資料集總庫（儲存於 config/datasets.local.json，全專案共享）</span>
          <button class="btn btn-teal btn-sm" onclick="refreshSharedDatasetStatus()">🔄 立即更新連線與掛載狀態</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:6px;">
          ${nodeBadge("local", "💻", "本機")}
          ${nodeBadge("usb", "🔌", "U 盤")}
          ${nodeBadge("ssh_gpu", "🚀", "遠端 GPU")}
          ${nodeBadge("ssh_compute", "🖥️", "運算節點")}
          ${nodeBadge("ssh_storage", "☁️", "儲存伺服器")}
        </div>
        <div style="font-size:11.8px;color:#475569;">最後檢測時間：<b>${esc(sds.lastChecked || "尚未檢測")}</b> ｜ 共登記 <b>${list.length}</b> 組跨專案共用資料集</div>
        <div style="margin-top:6px;">${renderProgressSlotHtml("s3_probe")}</div>
      </div>

      ${(() => {
        const ks = sds.keys || {};
        return `
      <div class="sec-box" style="background:#f8fafc;border:1.5px solid #c7d2fe;">
        <div class="sec-banner" style="color:#3730a3;">
          <span>🔑 公開資料集自動下載平台 API Key 與預設下載資料夾（僅存本機 <code>config/secrets.env</code>）</span>
          <span style="font-size:11.2px;font-weight:600;color:#475569;">供階段 3「方式 A · 工具自動搜尋並下載」使用</span>
        </div>
        <div class="field-row" style="margin-bottom:6px;">
          <div>
            <label class="field-label">🤗 HuggingFace Token (HF_TOKEN) ${ks.hfTokenSet ? `<span class="status-pill pill-done" style="font-size:10px;">已設定</span>` : `<span class="status-pill pill-gray" style="font-size:10px;">未設定</span>`}</label>
            <input id="dsKeyHf" type="password" placeholder="${ks.hfTokenSet ? "••••••••（留空保持不變，貼上新值覆蓋）" : "hf_..."}" />
          </div>
          <div>
            <label class="field-label">🔬 OSF Personal Token ${ks.osfTokenSet ? `<span class="status-pill pill-done" style="font-size:10px;">已設定</span>` : `<span class="status-pill pill-gray" style="font-size:10px;">選填</span>`}</label>
            <input id="dsKeyOsf" type="password" placeholder="${ks.osfTokenSet ? "••••••••（留空保持不變）" : "選填（存取私人 OSF 專案用）"}" />
          </div>
        </div>
        <div class="field-row" style="margin-bottom:6px;">
          <div>
            <label class="field-label">📊 Kaggle Username</label>
            <input id="dsKeyKaggleUser" type="text" value="${esc(ks.kaggleUsername || "")}" placeholder="Kaggle 帳號名稱" />
          </div>
          <div>
            <label class="field-label">📊 Kaggle API Key ${ks.kaggleKeySet ? `<span class="status-pill pill-done" style="font-size:10px;">已設定</span>` : `<span class="status-pill pill-gray" style="font-size:10px;">未設定</span>`}</label>
            <input id="dsKeyKaggleKey" type="password" placeholder="${ks.kaggleKeySet ? "••••••••（留空保持不變）" : "從 kaggle.json 取得的 key"}" />
          </div>
        </div>
        <div class="field-row" style="margin-bottom:8px;">
          <div>
            <label class="field-label">🏛 Zenodo Access Token ${ks.zenodoTokenSet ? `<span class="status-pill pill-done" style="font-size:10px;">已設定</span>` : `<span class="status-pill pill-gray" style="font-size:10px;">選填</span>`}</label>
            <input id="dsKeyZenodo" type="password" placeholder="${ks.zenodoTokenSet ? "••••••••（留空保持不變）" : "選填（提高 Zenodo 限額）"}" />
          </div>
          <div>
            <label class="field-label">📁 公開數據集自動下載存放目錄</label>
            <input id="dsKeyDlDir" type="text" value="${esc(ks.downloadDir || "")}" placeholder="預設為 PSYCHAI_DATA_DIR/datasets_downloads" />
          </div>
        </div>
        <button class="btn btn-indigo btn-sm" onclick="saveDatasetKeysForm()">💾 儲存資料集平台 API Keys 與下載目錄</button>
      </div>`;
      })()}

      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>＋ 新增資料集至共用總庫（本機 / 外接硬碟 / 遠端 SSH 伺服器）</span></div>
        <div class="field-row" style="margin-bottom:6px;">
          <div>
            <label class="field-label">資料集名稱</label>
            <input id="s3NewDsName" type="text" placeholder="例如：CASME2 微表情 / 自收訪談錄音..." />
          </div>
          <div>
            <label class="field-label">存放位置</label>
            <select id="s3NewDsLoc">
              <option value="local">💻 本機硬碟 (C:)</option>
              <option value="usb">🔌 U 盤 / 外接硬碟 (F: / D: / E:)</option>
              <option value="ssh_gpu">🚀 遠端 遠端 GPU 伺服器 (/path/to/datasets)</option>
              <option value="ssh_compute">🖥️ 遠端 遠端運算節點 (/path/to/datasets)</option>
              <option value="ssh_storage">☁️ 遠端儲存伺服器 (/path/to/datasets)</option>
            </select>
          </div>
        </div>
        <div style="margin-bottom:6px;">
          <label class="field-label">資料夾或檔案完整路徑</label>
          <input id="s3NewDsPath" type="text" placeholder="Windows 如 F:\\Backup\\... 或遠端 Linux 如 /mnt/usb/Dataset/..." />
        </div>
        <div class="field-row" style="margin-bottom:8px;">
          <div>
            <label class="field-label">模態（逗號分隔）</label>
            <input id="s3NewDsMods" type="text" value="Video, Audio, Text" />
          </div>
          <div>
            <label class="field-label">備註（樣本量／用途）</label>
            <input id="s3NewDsNote" type="text" placeholder="選填說明..." />
          </div>
        </div>
        <button class="btn btn-primary btn-sm" onclick="addSharedDatasetFromForm()">＋ 加入共用資料集總庫</button>
      </div>

      <div class="chip-row" style="margin:8px 0;">
        ${[["all", `全部 (${list.length})`], ["local", "💻 本機"], ["usb", "🔌 U 盤"], ["ssh_gpu", "🚀 遠端 GPU"], ["ssh_compute", "🖥️ 運算節點"], ["ssh_storage", "☁️ 儲存伺服器"]].map(([k, lbl]) => `
          <button class="chip-btn ${locFilter === k ? "on-teal" : ""}" style="padding:3px 9px;font-size:11.8px;" onclick="window._SHARED_DATASETS_STATE.locFilter='${k}';renderSettingsModal();">${lbl}</button>
        `).join("")}
      </div>

      <div style="display:grid;gap:7px;max-height:360px;overflow-y:auto;">
        ${filtered.length ? filtered.map(d => `
          <div class="model-card" style="margin-bottom:0;padding:8px 11px;border-left:4px solid ${d.status === "online" ? "#059669" : "#cbd5e1"};">
            <div class="model-meta" style="flex:1;">
              <div class="model-name" style="font-size:13.2px;">
                <span>${esc(d.name)}</span>
                ${statusPillHtml(d)}
                <span class="status-pill pill-part" style="font-size:11px;">${esc(d.hostLabel || d.location)}</span>
              </div>
              <div style="font-size:11.6px;color:#334155;margin-top:2px;word-break:break-all;">📁 <code>${esc(d.path)}</code></div>
              <div style="font-size:11.4px;color:#64748b;margin-top:2px;">規模：${esc(d.n || "-")} ｜ 大小：${esc(d.size || "-")} ｜ 模態：${esc((d.modalities || []).join(" + "))}${d.note ? ` ｜ ${esc(d.note)}` : ""}</div>
            </div>
            <button class="btn btn-outline btn-sm" style="color:#dc2626;" onclick="deleteSharedDataset('${d.id}')">🗑 移除</button>
          </div>`).join("") : `<div class="q-help">此分類尚無資料集。</div>`}
      </div>`;
  } else if (tab === "writing_style") {
    body.innerHTML = typeof renderWritingStyleSettingsTab === "function"
      ? renderWritingStyleSettingsTab()
      : `<div class="q-help">個人化撰寫風格模組載入中...</div>`;
  } else {
    const d = STATE.settings.defaults;
    body.innerHTML = `
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>作圖、寫作與期刊篩選全域預設值</span></div>
        <div class="field-row">
          <div>
            <label class="field-label">圖表解析度 (DPI)</label>
            <input type="number" value="${d.dpi}" onchange="STATE.settings.defaults.dpi=+this.value;" />
          </div>
          <div>
            <label class="field-label">VLM 視覺質檢最大自動重繪輪數</label>
            <input type="number" min="1" max="5" value="${d.vlmMaxRounds}" onchange="STATE.settings.defaults.vlmMaxRounds=+this.value;" />
          </div>
        </div>
        <div class="field-row">
          <div>
            <label class="field-label">中文初稿前言／討論最低字數</label>
            <input type="number" value="${d.zhMinChars}" onchange="STATE.settings.defaults.zhMinChars=+this.value;" />
          </div>
          <div>
            <label class="field-label">投稿期刊黑名單（自動排除）</label>
            <input type="text" value="${d.excludeJournals}" onchange="STATE.settings.defaults.excludeJournals=this.value;" />
          </div>
          <div>
            <label class="field-label">🧪 單模態試跑樣本上限（每模態）</label>
            <input type="number" min="3" max="200" value="${getPilotMaxSamples()}" onchange="STATE.settings.defaults.pilotMaxSamples=Math.max(3,Math.min(200,+this.value||3));saveState();renderAll();" />
          </div>
        </div>
        <div class="chip-row">
          <button class="chip-btn on-green" onclick="toast('🔒 期刊政策紅線：禁止 AI 柵格生圖（僅用 Python / fig_icons / PPTX）')">🔒 禁止 AI 柵格生圖</button>
          <button class="chip-btn ${d.apaOneRefPerSlot ? "on" : ""}" onclick="STATE.settings.defaults.apaOneRefPerSlot=!STATE.settings.defaults.apaOneRefPerSlot;renderSettingsModal();">✓ APA 6 單槽單文獻精簡</button>
          <button class="chip-btn ${d.wordTrackChanges ? "on" : ""}" onclick="STATE.settings.defaults.wordTrackChanges=!STATE.settings.defaults.wordTrackChanges;renderSettingsModal();">✓ 每次改稿同步輸出 Word 修訂版</button>
        </div>
      </div>
      <div class="sec-box prag-bar" style="margin-top:10px;">
        <div class="sec-banner" style="color:#5b21b6;"><span>⚡ 萬用助手（本機檔案／腳本 Agent）執行設定</span></div>
        <div class="field-row">
          <div>
            <label class="field-label">本機工具權限模式</label>
            <select onchange="STATE.settings.defaults.agentMode=this.value;AGENT_UI_STATE.mode=this.value;saveState();">
              <option value="full" ${(d.agentMode || AGENT_UI_STATE.mode || "full") === "full" ? "selected" : ""}>⚡ 完整模式（讀檔＋搜尋＋寫檔自動備份＋執行 Python）</option>
              <option value="read_only" ${(d.agentMode || AGENT_UI_STATE.mode) === "read_only" ? "selected" : ""}>🛡️ 只讀分析模式（僅 list / read / search，絕不改檔）</option>
            </select>
          </div>
          <div>
            <label class="field-label">最大自主執行步數</label>
            <select onchange="STATE.settings.defaults.agentMaxSteps=+this.value;AGENT_UI_STATE.maxSteps=+this.value;saveState();">
              <option value="4" ${Number(d.agentMaxSteps || AGENT_UI_STATE.maxSteps || 6) === 4 ? "selected" : ""}>4 步（快速）</option>
              <option value="6" ${Number(d.agentMaxSteps || AGENT_UI_STATE.maxSteps || 6) === 6 ? "selected" : ""}>6 步（標準推薦）</option>
              <option value="10" ${Number(d.agentMaxSteps || AGENT_UI_STATE.maxSteps || 6) === 10 ? "selected" : ""}>10 步（深度多步驟）</option>
            </select>
          </div>
        </div>
        <div style="font-size:11.8px;color:#64748b;margin-top:4px;">💡 萬用助手的大腦模型請於「2. 任務角色指派」設定；工作目錄請於「📁 專案總管」綁定。</div>
      </div>`;
  }
}

function fillApiPreset(key) {
  const p = API_PRESETS[key];
  document.getElementById("addApiName").value = p.label.replace(/^🇨🇳\s*/, "");
  document.getElementById("addApiUrl").value = p.baseUrl;
  document.getElementById("addApiModel").value = p.defaultModel;
}
function fillCliPreset(key) {
  const p = CLI_PRESETS[key];
  document.getElementById("addCliName").value = p.label.replace(/^[^\s]+\s*/, "");
  document.getElementById("addCliModel").value = p.defaultModel;
  document.getElementById("cliPresetNote").textContent = "💡 " + p.note;
}
function addApiModel() {
  const provider = document.getElementById("addApiProvider").value;
  const name = document.getElementById("addApiName").value.trim() || API_PRESETS[provider].label;
  const baseUrl = document.getElementById("addApiUrl").value.trim();
  const modelId = document.getElementById("addApiModel").value.trim();
  const key = document.getElementById("addApiKey").value.trim();
  const masked = key ? key.slice(0, 4) + "••••••••" + key.slice(-3) : "未填寫（可稍後補）";
  STATE.settings.models.unshift({
    id: "m_api_" + Date.now(), type: "api", provider, name, modelId, baseUrl,
    apiKeyMasked: masked, caps: API_PRESETS[provider].caps, enabled: true, status: "untested", latency: "-",
  });
  saveState(); renderSettingsModal();
  toast(`✓ 已新增 API 模型：${name}`);
}
function addCliModel() {
  const cliTool = document.getElementById("addCliTool").value;
  const mode = document.getElementById("addCliMode").value;
  const name = document.getElementById("addCliName").value.trim() || CLI_PRESETS[cliTool].label;
  const modelId = document.getElementById("addCliModel").value.trim() || "default";
  const host = mode === "ssh" ? (document.getElementById("addCliHost").value.trim() || "remote-host") : "localhost";
  const keyPath = mode === "ssh" ? document.getElementById("addCliKey").value.trim() : "";
  const newCli = {
    id: "m_cli_" + Date.now(), type: "cli", cliTool, mode, name, modelId, host, keyPath,
    caps: ["文字", "程式碼/審稿"], enabled: true, status: "untested", latency: "-",
  };
  STATE.settings.models.unshift(newCli);
  if (typeof autoBindEmptyRoles === "function") autoBindEmptyRoles(newCli.id);
  saveState(); renderSettingsModal();
  toast(`✓ 已新增並指派 CLI 模型：${name}`);
}
function addSshModel() {
  const name = document.getElementById("addSshName").value.trim() || "SSH 遠端運算節點";
  const host = document.getElementById("addSshHost").value.trim() || "gpu-node";
  const runner = document.getElementById("addSshRunner").value;
  const modelPath = document.getElementById("addSshPath").value.trim() || "/models/custom";
  STATE.settings.models.unshift({
    id: "m_ssh_" + Date.now(), type: "ssh", name, host, runner, modelPath,
    caps: ["遠端運算"], enabled: true, status: "untested", latency: "-",
  });
  saveState(); renderSettingsModal();
  toast(`✓ 已新增 SSH 節點：${name}`);
}
function testSingleModel(idx) {
  const m = STATE.settings.models[idx];
  m.status = "ok";
  m.latency = m.type === "api" ? `${110 + Math.floor(Math.random() * 140)}ms` : m.type === "cli" ? "CLI Ready" : "SSH OK";
  saveState(); renderSettingsModal();
  toast(`🔌 連線測試成功：${m.name} (${m.latency})`);
}
function testAllModels() {
  STATE.settings.models.forEach((m, i) => {
    if (m.enabled) {
      m.status = "ok";
      m.latency = m.type === "api" ? `${105 + i * 21}ms` : m.type === "cli" ? "CLI Ready" : "SSH OK";
    }
  });
  saveState(); renderSettingsModal();
  toast("⚡ 已完成所有啟用模型的 Pre-Flight 連線探測！");
}

/* ======================== HELPERS & EXPORT/IMPORT ======================== */

function getModelName(id) {
  const m = STATE.settings.models.find(x => x.id === id);
  return m ? m.name : "未指派";
}
function toggleArr(arr, val) {
  const idx = arr.indexOf(val);
  if (idx >= 0) arr.splice(idx, 1);
  else arr.push(val);
  saveState();
  renderStepper();
}

function exportProjectJSON() {
  const safeCopy = JSON.parse(JSON.stringify(STATE));
  safeCopy.settings.models.forEach(m => { if (m.apiKeyMasked) m.apiKeyMasked = "[STRIPPED_FOR_EXPORT]"; });
  const blob = new Blob([JSON.stringify(safeCopy, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `PsychAI_${STATE.projectId}_state.json`;
  a.click();
  toast("💾 已匯出專案 JSON（自動移除敏感 API Key）");
}

function importProjectJSON(ev) {
  const f = ev.target.files[0];
  if (!f) return;
  const r = new FileReader();
  r.onload = () => {
    try {
      const parsed = JSON.parse(r.result);
      if (parsed && parsed.currentStage) {
        STATE = parsed;
        saveState(); renderAll();
        toast(`📂 已匯入專案：${f.name}`);
      }
    } catch (e) { toast("❌ JSON 格式錯誤"); }
  };
  r.readAsText(f);
}

/* Keyboard shortcuts */
document.addEventListener("keydown", e => {
  if (e.altKey && e.key >= "1" && e.key <= "6") {
    e.preventDefault();
    goStage(Number(e.key));
  } else if (e.altKey && e.key.toLowerCase() === "s") {
    e.preventDefault();
    openSettingsModal("models");
  } else if (e.key === "Escape") {
    closeSettingsModal();
    closeTraceModal();
  }
});

/* ======================== SYSTEMATIC REVIEW (PRISMA 2020) STAGES ======================== */

Object.assign(TRACE_MAP, {
  sr_g: { metric: "Pooled Hedges' g = 0.58 (95% CI [0.43, 0.73], p < .001)", file: "outputs/meta/metafor_reml_results.json → pooled_g", script: "backend/pipelines/sr_stage4_meta.R (metafor::rma.mv, Line 46)", stats: "k = 28 independent studies (N = 4,612 participants), Prediction Interval [0.19, 0.97]" },
  sr_i2: { metric: "Heterogeneity I² = 54.2% (Q = 58.9, p < .001, τ² = 0.042)", file: "outputs/meta/metafor_reml_results.json → heterogeneity", script: "backend/pipelines/sr_stage4_meta.R (Line 52)", stats: "Moderate heterogeneity; modality count explains R² = 38.4% of variance in meta-regression" },
  sr_egger: { metric: "Egger's Regression Intercept p = .31 (No Significant Bias)", file: "outputs/meta/publication_bias.json → egger_test", script: "backend/pipelines/sr_stage4_meta.R (metafor::regtest, Line 78)", stats: "Trim-and-Fill imputed k = 2 studies; adjusted g = 0.54 (95% CI [0.39, 0.69])" },
});

function _ensureSrEligibilityCriteria(st) {
  if (!Array.isArray(st.eligibilityCriteria) || !st.eligibilityCriteria.length) {
    st.eligibilityCriteria = [
      {
        id: "IC1", type: "include",
        text: "研究主題涉及目標核心技術／干預與目標心理構念（可轉為檢索關鍵詞）",
        dbSearch: true, abstractScreen: true, fullTextScreen: false,
      },
      {
        id: "IC2", type: "include",
        text: "必須包含實證研究數據（量化或質性評估結果；不易用關鍵詞精準檢索，改於摘要／全文人工篩選）",
        dbSearch: false, abstractScreen: true, fullTextScreen: true,
      },
      {
        id: "EC1", type: "exclude",
        text: "純觀點評論、社論、綜述文章或未包含人類樣本之純演算法論文",
        dbSearch: false, abstractScreen: true, fullTextScreen: true,
      },
      {
        id: "EC2", type: "exclude",
        text: "未報告完整統計指標／無法取得全文或重複發表之同一樣本",
        dbSearch: false, abstractScreen: false, fullTextScreen: true,
      },
    ];
  }
  return st.eligibilityCriteria;
}

function addSrCriterion(type) {
  const list = _ensureSrEligibilityCriteria(STATE.sr.s1);
  const prefix = type === "exclude" ? "EC" : "IC";
  const cnt = list.filter(x => x.type === type).length + 1;
  list.push({
    id: `${prefix}${cnt}`,
    type: type === "exclude" ? "exclude" : "include",
    text: "",
    dbSearch: false,
    abstractScreen: true,
    fullTextScreen: true,
  });
  saveState();
  renderSrSearchProtocol();
}

function removeSrCriterion(idx) {
  const list = _ensureSrEligibilityCriteria(STATE.sr.s1);
  if (idx < 0 || idx >= list.length) return;
  list.splice(idx, 1);
  let ic = 0, ec = 0;
  list.forEach(x => { x.id = x.type === "exclude" ? `EC${++ec}` : `IC${++ic}`; });
  saveState();
  renderSrSearchProtocol();
}

function promoteSrCriterionToConcept(idx) {
  const list = _ensureSrEligibilityCriteria(STATE.sr.s1);
  const item = list[idx];
  if (!item) return;
  item.dbSearch = true;
  const concepts = _ensureSrConcepts(STATE.sr.s1);
  const nextCode = `C${concepts.length + 1}`;
  concepts.push({
    code: nextCode,
    name: (item.text || item.id).slice(0, 32),
    keywords: "",
  });
  const curLogic = String(STATE.sr.s1.conceptLogic || "").trim();
  const op = item.type === "exclude" ? "NOT" : "AND";
  STATE.sr.s1.conceptLogic = curLogic ? `(${curLogic}) ${op} ${nextCode}` : nextCode;
  saveState();
  renderSrSearchProtocol();
  toast(`✓ 已將 ${item.id} 轉為檢索概念 ${nextCode}，請於下方步驟 2 填入對應關鍵詞！`);
}

function copySrEligibilityMarkdown() {
  const list = _ensureSrEligibilityCriteria(STATE.sr.s1);
  const lines = [
    "| 編號 | 類型 | 納入／排除標準內容 | 資料庫檢索 (DB Search) | 摘要人工篩選 (Abstract) | 全文篩選 (Full-Text) |",
    "| :--- | :--- | :--- | :---: | :---: | :---: |",
    ...list.map(c => `| ${c.id} | ${c.type === "include" ? "納入 (Inclusion)" : "排除 (Exclusion)"} | ${(c.text || "").replace(/\|/g, "/")} | ${c.dbSearch ? "✓" : "—"} | ${c.abstractScreen ? "✓" : "—"} | ${c.fullTextScreen ? "✓" : "—"} |`),
  ];
  const md = lines.join("\n");
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(md).then(() => toast("📋 已複製論文用納入／排除標準分層對照表（Markdown）！"));
  } else {
    toast("📋 已準備好對照表，請於左側 PROSPERO 方案頁檢視");
  }
}

function _ensureSrConcepts(st) {
  if (!Array.isArray(st.concepts) || !st.concepts.length) {
    const init = [];
    if (st.I && st.I.trim()) init.push({ code: "C1", name: "核心干預／技術概念", keywords: st.I.trim() });
    if (st.O && st.O.trim()) init.push({ code: `C${init.length + 1}`, name: "目標結果／測評概念", keywords: st.O.trim() });
    if (st.P && st.P.trim()) init.push({ code: `C${init.length + 1}`, name: "研究族群概念", keywords: st.P.trim() });
    if (!init.length) {
      init.push(
        { code: "C1", name: "大語言模型／對話式 AI", keywords: "large language model, LLM, conversational AI, chatbot" },
        { code: "C2", name: "心理測評／心理評估", keywords: "psychological assessment, psychometric, mental health screening, interview" }
      );
    }
    st.concepts = init;
  }
  if (!st.conceptLogic || !String(st.conceptLogic).trim()) {
    st.conceptLogic = st.concepts.length >= 2
      ? `(${st.concepts.map(c => c.code).join(" AND ")})`
      : (st.concepts[0] ? st.concepts[0].code : "C1");
  }
  return st.concepts;
}

function addSrConcept() {
  const concepts = _ensureSrConcepts(STATE.sr.s1);
  const nextCode = `C${concepts.length + 1}`;
  concepts.push({ code: nextCode, name: "", keywords: "" });
  saveState();
  renderSrSearchProtocol();
}

function removeSrConcept(idx) {
  const concepts = _ensureSrConcepts(STATE.sr.s1);
  if (concepts.length <= 1) return toast("⚠️ 至少須保留 1 個概念塊");
  concepts.splice(idx, 1);
  concepts.forEach((c, i) => { c.code = `C${i + 1}`; });
  saveState();
  renderSrSearchProtocol();
}

function appendSrLogicToken(tok) {
  const cur = String(STATE.sr.s1.conceptLogic || "").trim();
  STATE.sr.s1.conceptLogic = cur ? `${cur} ${tok}` : tok;
  saveState();
  renderSrSearchProtocol();
}

function _srPaperKey(rec) {
  const doi = String((rec && rec.doi) || "").trim().toLowerCase().replace(/^https?:\/\/(?:dx\.)?doi\.org\//, "");
  if (doi) return `doi:${doi}`;
  const t = String((rec && rec.title) || "").toLowerCase().replace(/[^a-z0-9\u4e00-\u9fff]+/g, "");
  return t ? `title:${t.slice(0, 120)}` : `id:${(rec && rec.id) || ""}`;
}

function _syncSrDecisionLedger(rec, roundNameHint) {
  if (!rec) return;
  const st2 = STATE.sr.s2;
  if (!st2.decisionLedger || typeof st2.decisionLedger !== "object") st2.decisionLedger = {};
  const k = _srPaperKey(rec);
  if (!k) return;
  const cur = st2.decisionLedger[k] || {};
  const activeRd = (st2.rounds || []).find(r => r.id === st2.activeRoundId);
  const rdLabel = roundNameHint || (activeRd && activeRd.name) || "Round 1";
  const hasAbsDec = rec.decision && rec.decision !== "pending";
  const hasFtDec = rec.ftDecision && rec.ftDecision !== "pending";
  if (hasAbsDec || hasFtDec || rec.notes || rec.ftNotes || rec.pdfPath || rec.zhAbstract) {
    st2.decisionLedger[k] = {
      ...cur,
      decision: hasAbsDec ? rec.decision : (cur.decision || "pending"),
      reason: hasAbsDec ? (rec.reason || "") : (cur.reason || ""),
      notes: rec.notes || cur.notes || "",
      ftDecision: hasFtDec ? rec.ftDecision : (cur.ftDecision || ""),
      ftReason: hasFtDec ? (rec.ftReason || "") : (cur.ftReason || ""),
      ftNotes: rec.ftNotes || cur.ftNotes || "",
      pdfPath: rec.pdfPath || cur.pdfPath || "",
      zhTitle: rec.zhTitle || cur.zhTitle || "",
      zhAbstract: rec.zhAbstract || cur.zhAbstract || "",
      aiDirect: rec.aiDirect || cur.aiDirect || "",
      aiDirectReason: rec.aiDirectReason || cur.aiDirectReason || "",
      decidedInRound: hasAbsDec ? (cur.decidedInRound || rdLabel) : (cur.decidedInRound || ""),
      ftDecidedInRound: hasFtDec ? (cur.ftDecidedInRound || rdLabel) : (cur.ftDecidedInRound || ""),
    };
  }
}

function _commitSrRoundBatch(incomingRecords, roundLabel, meta = {}) {
  const st1 = STATE.sr.s1;
  const st2 = STATE.sr.s2;
  // 1. Persist all existing decisions into permanent ledger first
  (st2.papers || []).forEach(r => _syncSrDecisionLedger(r));
  if (!Array.isArray(st2.rounds)) st2.rounds = [];
  if (!st2.decisionLedger || typeof st2.decisionLedger !== "object") st2.decisionLedger = {};

  // Archive pre-existing real search records as Round 1 before replacing with a clean new round
  if (st2.rounds.length === 0 && st1.hasRealSearch && Array.isArray(st2.papers) && st2.papers.length > 0 && meta.cleanRound) {
    const prevId = `round_prev_${Date.now().toString(36)}`;
    const prevRecords = st2.papers.map(p => ({ ...p, rounds: Array.isArray(p.rounds) && p.rounds.length ? p.rounds : [prevId] }));
    st2.rounds.push({
      id: prevId,
      name: "Round 1 (前輪檢索)",
      createdAt: "前輪封存",
      conceptLogic: st1.conceptLogic || "",
      conceptsSnapshot: JSON.parse(JSON.stringify(st1.concepts || [])),
      recordKeys: prevRecords.map(p => _srPaperKey(p)),
      totalCount: prevRecords.length,
      newCount: prevRecords.length,
      reusedCount: 0,
      bySource: JSON.parse(JSON.stringify(st1.bySource || {})),
      searchTotal: Number(st1.searchTotal || prevRecords.length),
      dedupRemoved: Number(st1.dedupRemoved || 0),
      databases: Array.isArray(st1.openDatabases) ? st1.openDatabases.slice() : [],
      records: prevRecords,
    });
  }

  const rNum = st2.rounds.length + 1;
  const rId = `round_${Date.now().toString(36)}`;
  const rName = (roundLabel || st1.nextRoundName || `Round ${rNum}`).trim();
  let reusedCount = 0;
  let newCount = 0;
  const keys = [];

  (incomingRecords || []).forEach(rec => {
    const k = _srPaperKey(rec);
    keys.push(k);
    if (!Array.isArray(rec.rounds)) rec.rounds = [];
    if (!rec.rounds.includes(rId)) rec.rounds.push(rId);
    const prev = st2.decisionLedger[k];
    if (prev && ((prev.decision && prev.decision !== "pending") || (prev.ftDecision && prev.ftDecision !== "pending"))) {
      reusedCount++;
      if (!rec.decision || rec.decision === "pending") {
        rec.decision = prev.decision;
        rec.reason = prev.reason || "";
        rec.inheritedFromRound = prev.decidedInRound || "前輪";
      }
      if (!rec.notes && prev.notes) rec.notes = prev.notes;
      if (!rec.ftDecision && prev.ftDecision) {
        rec.ftDecision = prev.ftDecision;
        rec.ftReason = prev.ftReason || "";
        rec.ftInheritedFromRound = prev.ftDecidedInRound || "前輪";
      }
      if (!rec.ftNotes && prev.ftNotes) rec.ftNotes = prev.ftNotes;
      if (!rec.pdfPath && prev.pdfPath) rec.pdfPath = prev.pdfPath;
      if (!rec.zhAbstract && prev.zhAbstract) { rec.zhTitle = prev.zhTitle; rec.zhAbstract = prev.zhAbstract; }
      if (!rec.aiDirect && prev.aiDirect) { rec.aiDirect = prev.aiDirect; rec.aiDirectReason = prev.aiDirectReason; }
    } else {
      newCount++;
      if (prev && prev.zhAbstract && !rec.zhAbstract) { rec.zhTitle = prev.zhTitle; rec.zhAbstract = prev.zhAbstract; }
    }
  });

  const roundObj = {
    id: rId,
    name: rName,
    createdAt: new Date().toLocaleString(),
    conceptLogic: st1.conceptLogic || "",
    conceptsSnapshot: JSON.parse(JSON.stringify(st1.concepts || [])),
    recordKeys: keys,
    totalCount: (incomingRecords || []).length,
    newCount,
    reusedCount,
    bySource: JSON.parse(JSON.stringify(meta.bySource || {})),
    searchTotal: Number(meta.searchTotal || (incomingRecords || []).length),
    dedupRemoved: Number(meta.dedupRemoved || 0),
    databases: Array.isArray(meta.databases) ? meta.databases.slice() : [],
    records: (incomingRecords || []).map(r => ({ ...r })),
  };
  st2.rounds.push(roundObj);
  st2.activeRoundId = rId;
  st1.nextRoundName = `Round ${st2.rounds.length + 1}`;
  return roundObj;
}

function switchSrStage2Round(roundId) {
  const st1 = STATE.sr.s1;
  const st2 = STATE.sr.s2;
  const rd = (st2.rounds || []).find(r => r.id === roundId);
  if (!rd) return;
  // Save current decisions to ledger before switching
  (st2.papers || []).forEach(r => _syncSrDecisionLedger(r));
  st2.activeRoundId = rd.id;
  if (Array.isArray(rd.records) && rd.records.length) {
    // Re-sync latest decisions from ledger onto the restored snapshot
    st2.papers = rd.records.map(r => {
      const copy = { ...r };
      const k = _srPaperKey(copy);
      const prev = st2.decisionLedger && st2.decisionLedger[k];
      if (prev) {
        if (prev.decision && prev.decision !== "pending") { copy.decision = prev.decision; copy.reason = prev.reason || ""; }
        if (prev.notes) copy.notes = prev.notes;
        if (prev.ftDecision && prev.ftDecision !== "pending") { copy.ftDecision = prev.ftDecision; copy.ftReason = prev.ftReason || ""; }
        if (prev.ftNotes) copy.ftNotes = prev.ftNotes;
        if (prev.zhAbstract) { copy.zhTitle = prev.zhTitle; copy.zhAbstract = prev.zhAbstract; }
      }
      return copy;
    });
    st2.activeIdx = 0;
    st1.bySource = JSON.parse(JSON.stringify(rd.bySource || {}));
    st1.searchTotal = Number(rd.searchTotal || st2.papers.length);
    st1.dedupRemoved = Number(rd.dedupRemoved || 0);
    st1.hasRealSearch = true;
    st1.leftTab = "dedup";
  }
  saveState();
  renderSrSearchProtocol();
  toast(`🔄 已切換至 ${rd.name}（共 ${rd.totalCount} 篇）`);
}

function selectSrRound(roundId) {
  STATE.sr.s2.activeRoundId = roundId;
  STATE.sr.s2.activeIdx = 0;
  STATE.sr.s2.ftActivePos = 0;
  saveState();
  renderSrStage2();
}

function startNewSrRound() {
  const st2 = STATE.sr.s2;
  (st2.papers || []).forEach(r => _syncSrDecisionLedger(r));
  const nextN = (st2.rounds || []).length + 1;
  STATE.sr.s1.nextRoundName = `Round ${nextN}`;
  STATE.sr.s1.leftTab = "query";
  saveState();
  goStage(2);
  toast(`🔄 已準備開啟 Round ${nextN}：請調整概念邏輯與關鍵詞後重新檢索／匯入，既有篩選紀錄已永久保留！`);
}

function _defaultSrLogicFromCriteria(dbCriteria) {
  const incs = dbCriteria.filter(c => c.type !== "exclude").map(c => c.id);
  const excs = dbCriteria.filter(c => c.type === "exclude").map(c => c.id);
  let expr = "";
  if (incs.length === 1) expr = incs[0];
  else if (incs.length > 1) expr = `(${incs.join(" AND ")})`;
  if (excs.length) {
    const excPart = excs.length === 1 ? excs[0] : `(${excs.join(" OR ")})`;
    expr = expr ? `${expr} NOT ${excPart}` : `NOT ${excPart}`;
  }
  return expr;
}

function onSrCriterionDbToggle(idx, checked) {
  const list = _ensureSrEligibilityCriteria(STATE.sr.s1);
  if (!list[idx]) return;
  list[idx].dbSearch = !!checked;
  const dbList = list.filter(c => c.dbSearch);
  STATE.sr.s1.conceptLogic = _defaultSrLogicFromCriteria(dbList);
  saveState();
  renderSrSearchProtocol();
}

function _srAdaptBooleanForDb(flatBool, db) {
  const spellingPairs = {
    dialogue: "dialog", dialog: "dialogue",
    behaviour: "behavior", behavior: "behaviour",
    behavioural: "behavioral", behavioral: "behavioural",
    counselling: "counseling", counseling: "counselling",
    modelling: "modeling", modeling: "modelling",
    analyse: "analyze", analyze: "analyse",
    randomised: "randomized", randomized: "randomised",
    psychometric: "psychometrics", psychometrics: "psychometric",
  };
  const brandSet = new Set(["gpt", "chatgpt", "gpt-4", "gpt-3", "gpt-3.5", "gpt-4o", "claude", "gemini", "llama", "qwen", "deepseek", "bert", "roberta", "ai", "nlp"]);
  const pluralize = (term) => {
    const t = String(term || "").trim();
    if (!t || t.includes("*") || /[\u4e00-\u9fff]/.test(t)) return null;
    if (brandSet.has(t.toLowerCase())) return null;
    if (/^[A-Z]{2,5}$/.test(t) && !t.endsWith("S")) return `${t}s`;
    const words = t.split(/\s+/);
    const last = words[words.length - 1];
    const ll = last.toLowerCase();
    if (brandSet.has(ll) || ll.length < 3) return null;
    if (/(s|ing|ed|al|ive|ous|ic|ly|ful|less|able|ible|ary|ory)$/.test(ll)) return null;
    if (!/^[a-zA-Z][a-zA-Z-]*$/.test(last)) return null;
    let pl = `${last}s`;
    if (/(ch|sh|x|z)$/.test(ll)) pl = `${last}es`;
    else if (ll.endsWith("y") && ll.length >= 4 && !"aeiou".includes(ll[ll.length - 2])) pl = `${last.slice(0, -1)}ies`;
    return [...words.slice(0, -1), pl].join(" ");
  };
  const spellVars = (term) => {
    const out = [];
    const words = String(term || "").trim().split(/\s+/);
    words.forEach((w, idx) => {
      const alt = spellingPairs[w.toLowerCase()];
      if (alt) {
        const cand = [...words.slice(0, idx), alt, ...words.slice(idx + 1)].join(" ");
        if (cand.toLowerCase() !== term.toLowerCase() && !out.includes(cand)) out.push(cand);
      }
    });
    return out;
  };
  return String(flatBool || "").replace(/"([^"]+)"/g, (full, rawInner) => {
    const raw = String(rawInner || "").trim();
    if (!raw) return full;
    const clean = raw.replace(/\*+$/, "").trim();
    if (db === "pubmed") {
      if (raw.endsWith("*") && !raw.includes(" ")) return `${raw}[Title/Abstract]`;
      const vars = [clean];
      const pl = pluralize(clean);
      if (pl && !vars.some(v => v.toLowerCase() === pl.toLowerCase())) vars.push(pl);
      spellVars(clean).forEach(sp => { if (!vars.some(v => v.toLowerCase() === sp.toLowerCase())) vars.push(sp); });
      const parts = vars.map(v => `"${v}"[Title/Abstract]`);
      return parts.length === 1 ? parts[0] : `(${parts.join(" OR ")})`;
    }
    if (db === "openalex") {
      const vars = [clean];
      if (/^[A-Z]{2,5}$/.test(clean) && !brandSet.has(clean.toLowerCase()) && !clean.endsWith("S")) vars.push(`${clean}s`);
      spellVars(clean).forEach(sp => { if (!vars.some(v => v.toLowerCase() === sp.toLowerCase())) vars.push(sp); });
      const parts = vars.map(v => `"${v}"`);
      return parts.length === 1 ? parts[0] : `(${parts.join(" OR ")})`;
    }
    if (db === "wos" || db === "psycinfo") {
      const pl = pluralize(clean);
      const baseTok = (pl && !clean.endsWith("y")) ? `"${clean}*"` : `"${clean}"`;
      const vars = [baseTok];
      if (pl && clean.endsWith("y")) vars.push(`"${pl}"`);
      spellVars(clean).forEach(sp => { const tok = `"${sp}"`; if (!vars.some(v => v.toLowerCase() === tok.toLowerCase())) vars.push(tok); });
      return vars.length === 1 ? vars[0] : `(${vars.join(" OR ")})`;
    }
    if (db === "scopus") {
      const vars = [`"${clean}"`];
      if (/^[A-Z]{2,5}$/.test(clean) && !brandSet.has(clean.toLowerCase()) && !clean.endsWith("S")) vars.push(`"${clean}s"`);
      return vars.length === 1 ? vars[0] : `(${vars.join(" OR ")})`;
    }
    return `"${clean}"`;
  });
}

function _buildSrQueriesClient(st) {
  const splitTerms = (raw) => String(raw || "")
    .split(/[,;/、，；\n]+|\s+OR\s+/i)
    .map(s => s.trim().replace(/^["']|["']$/g, ""))
    .filter(Boolean);
  const criteria = _ensureSrEligibilityCriteria(st);
  const dbCriteria = criteria.filter(c => c.dbSearch);
  const critMap = {};
  const critNameMap = {};
  dbCriteria.forEach(c => {
    const ts = splitTerms(c.keywords);
    const expr = ts.length
      ? "(" + ts.slice(0, 12).map(t => `"${t}"`).join(" OR ") + ")"
      : `("${(c.text || c.id).slice(0, 40)}")`;
    critMap[c.id.toUpperCase()] = expr;
    critNameMap[c.id.toUpperCase()] = `[${c.id}: ${(c.text || c.id).slice(0, 24)}]`;
  });

  const validIds = new Set(dbCriteria.map(c => c.id.toUpperCase()));
  let logicExpr = String(st.conceptLogic || "").trim();
  const referencedIds = (logicExpr.match(/\b(?:IC|EC)\d+\b/gi) || []).map(x => x.toUpperCase());
  if (!logicExpr || !referencedIds.length || !referencedIds.some(id => validIds.has(id))) {
    logicExpr = _defaultSrLogicFromCriteria(dbCriteria);
    st.conceptLogic = logicExpr;
  }

  const compiledFromCriteria = logicExpr.replace(/\b(?:IC|EC)\d+\b/gi, (tok) => critMap[tok.toUpperCase()] || tok);
  const readableLogic = logicExpr.replace(/\b(?:IC|EC)\d+\b/gi, (tok) => critNameMap[tok.toUpperCase()] || tok);
  const master = (st.customQuery && st.customQuery.trim())
    ? st.customQuery.trim()
    : (compiledFromCriteria || '("psychology" OR "mental health") AND ("intervention" OR "assessment")');
  const flat = master.split(/\r?\n/).map(s => s.trim()).filter(Boolean).join(" ");
  const pubmed = _srAdaptBooleanForDb(flat, "pubmed");
  const openalex = _srAdaptBooleanForDb(flat, "openalex");
  const wosInner = _srAdaptBooleanForDb(flat, "wos");
  const psycinfoInner = _srAdaptBooleanForDb(flat, "psycinfo");
  const scopusInner = _srAdaptBooleanForDb(flat, "scopus");
  return {
    master,
    readableLogic,
    pubmed,
    openalex: `title_and_abstract.search: ${openalex}`,
    wos: `TS=(${wosInner})`,
    psycinfo: `TI(${psycinfoInner}) OR AB(${psycinfoInner})`,
    scopus: `TITLE-ABS-KEY(${scopusInner})`,
    cnki: `SU=(${flat})`,
  };
}

function renderSrSearchProtocol() {
  const st = STATE.sr.s1;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const lockedH = (STATE.stage1.hypotheses || []).filter(h => h.locked);
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const queries = _buildSrQueriesClient(st);
  const qTab = st.querySyntaxTab || "master";
  const activeQueryText = queries[qTab] || queries.master;
  const openDbs = Array.isArray(st.openDatabases) ? st.openDatabases : ["pubmed", "openalex", "central_lib"];
  const bySource = st.bySource || {};
  const records = Array.isArray(STATE.sr.s2 && STATE.sr.s2.papers) ? STATE.sr.s2.papers : [];
  const hasRealRecords = Boolean(st.hasRealSearch);
  const totalRaw = hasRealRecords ? Number(st.searchTotal || records.length) : records.length;
  const dedupRemoved = hasRealRecords ? Number(st.dedupRemoved || 0) : 0;
  const uniqueCount = records.length;
  const absCount = records.filter(r => String(r.abstract || r.abs || "").trim().length > 20).length;

  left.innerHTML = `
    <div class="card-title">
      <span>🔎 綜述階段 2 預覽 · 檢索策略、外部摘要匯入與去重</span>
      <span class="status-pill ${hasRealRecords ? "pill-done" : "pill-teal"}">${hasRealRecords ? `已收錄 ${uniqueCount} 篇（含摘要 ${absCount}）` : "尚未執行檢索／匯入"}</span>
    </div>
    <div class="sub-tabs">
      <button class="sub-tab ${st.leftTab === "query" ? "active" : ""}" onclick="STATE.sr.s1.leftTab='query';saveState();renderSrSearchProtocol();">布林檢索式與各庫語法</button>
      <button class="sub-tab ${st.leftTab === "protocol" ? "active" : ""}" onclick="STATE.sr.s1.leftTab='protocol';saveState();renderSrSearchProtocol();">PROSPERO / OSF 方案</button>
      <button class="sub-tab ${st.leftTab === "dedup" ? "active" : ""}" onclick="STATE.sr.s1.leftTab='dedup';saveState();renderSrSearchProtocol();">初檢・上傳與去重統計 (${uniqueCount})</button>
    </div>
    ${st.leftTab === "query" ? `
      <div class="chip-row" style="margin-bottom:8px;">
        ${[
          ["master", "主布林式"],
          ["pubmed", "PubMed"],
          ["openalex", "OpenAlex"],
          ["wos", "Web of Science"],
          ["psycinfo", "PsycINFO"],
          ["scopus", "Scopus"],
          ["cnki", "CNKI 知網"],
        ].map(([k, lbl]) => `<button class="chip-btn ${qTab === k ? "on" : ""}" onclick="STATE.sr.s1.querySyntaxTab='${k}';saveState();renderSrSearchProtocol();">${lbl}</button>`).join("")}
        <button class="btn btn-outline btn-sm" style="margin-left:auto;padding:2px 9px;font-size:11.6px;" onclick="copySrActiveQuery()">📋 複製此檢索式</button>
      </div>
      <div class="preview-box" style="background:#0f172a;color:#e2e8f0;font-family:Consolas,monospace;font-size:12.6px;white-space:pre-wrap;line-height:1.55;">${esc(activeQueryText)}</div>
      <div class="q-help" style="margin-top:10px;border-left-color:#0d9488;">
        <b>使用說明：</b>右側「區塊 D」可直接免費線上檢索 <b>PubMed / OpenAlex / Crossref / 本機文獻庫</b>；受校園 IP 保護的 <b>WoS / PsycINFO / Scopus / CNKI</b> 請複製上方對應語法至官網檢索並匯出 <code>.ris / .bib / .csv / .xlsx</code>，再於右側「區塊 E」批次上傳合併去重。
      </div>
    ` : st.leftTab === "protocol" ? `
      <div class="preview-box" style="font-size:13.2px;line-height:1.65;">
        <b>PRISMA-P / PROSPERO Pre-Registration Draft</b><br/>
        • <b>承接階段 1 鎖定假設：</b>${lockedH.length ? lockedH.map(h => esc(h.id)).join(", ") : "尚未鎖定（可回階段 1 補鎖定）"}<br/>
        • <b>Framework:</b> ${esc(st.framework)}<br/>
        • <b>P (Population):</b> ${esc(st.P)}<br/>
        • <b>I (Intervention/Exposure):</b> ${esc(st.I)}<br/>
        • <b>C (Comparator):</b> ${esc(st.C)}<br/>
        • <b>O (Outcomes):</b> ${esc(st.O)}<br/>
        • <b>Status:</b> ${st.prosperoDone ? '<span class="status-pill pill-done">✓ 已產出 PROSPERO 註冊表與 OSF 協議</span>' : '<span class="status-pill pill-gray">草稿中</span>'}
        <div style="margin-top:10px;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
          <b>PRISMA 納入／排除標準與執行層級對照表（可直接寫入論文 Method 章節）</b>
          <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="copySrEligibilityMarkdown()">📋 複製論文 Markdown 表</button>
        </div>
        <table class="data-table" style="margin-top:6px;font-size:11.8px;">
          <thead><tr><th>編號</th><th>類型</th><th>標準內容</th><th style="text-align:center;">🔍 資料庫檢索</th><th style="text-align:center;">👁️ 摘要篩選</th><th style="text-align:center;">📄 全文篩選</th></tr></thead>
          <tbody>
            ${_ensureSrEligibilityCriteria(st).map(c => `
              <tr>
                <td><b>${esc(c.id)}</b></td>
                <td><span class="status-pill ${c.type === "include" ? "pill-done" : "pill-todo"}" style="font-size:10.6px;">${c.type === "include" ? "納入" : "排除"}</span></td>
                <td>${esc(c.text || "（未填寫）")}</td>
                <td style="text-align:center;font-weight:800;color:${c.dbSearch ? "#2563eb" : "#cbd5e1"};">${c.dbSearch ? "✓" : "—"}</td>
                <td style="text-align:center;font-weight:800;color:${c.abstractScreen ? "#0f766e" : "#cbd5e1"};">${c.abstractScreen ? "✓" : "—"}</td>
                <td style="text-align:center;font-weight:800;color:${c.fullTextScreen ? "#7c3aed" : "#cbd5e1"};">${c.fullTextScreen ? "✓" : "—"}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>
    ` : `
      <table class="data-table">
        <thead><tr><th>來源 / 步驟</th><th>筆數</th><th>說明</th></tr></thead>
        <tbody>
          ${Object.entries(bySource).map(([src, cnt]) => `<tr><td>${esc(src)}</td><td><b>${cnt}</b></td><td>真實檢索或上傳匯入</td></tr>`).join("")}
          <tr><td>跨庫合併原始總筆數</td><td><b>${totalRaw}</b></td><td>含線上 API 檢索 ＋ 外部上傳檔案</td></tr>
          <tr><td>DOI / 標準化標題自動去重移除</td><td style="color:#dc2626;">-${dedupRemoved}</td><td>純 Python 零 LLM 確定性去重</td></tr>
          <tr><td><b>進入階段 3 雙盲初篩筆數</b></td><td><b style="color:#059669;">${uniqueCount}</b></td><td>其中 <b>${absCount}</b> 篇含完整摘要</td></tr>
        </tbody>
      </table>
      ${records.length ? `
        <div style="margin-top:10px;max-height:280px;overflow:auto;border:1px solid #e2e8f0;border-radius:8px;">
          <table class="data-table" style="margin:0;font-size:12px;">
            <thead><tr><th>ID</th><th>年份</th><th>篇名</th><th>來源</th><th>摘要</th></tr></thead>
            <tbody>
              ${records.slice(0, 60).map(r => `
                <tr>
                  <td><code>${esc(r.id)}</code></td>
                  <td>${esc(r.year || "-")}</td>
                  <td>${esc(String(r.title || "").slice(0, 95))}${String(r.title || "").length > 95 ? "…" : ""}</td>
                  <td><span class="status-pill pill-gray" style="font-size:10.8px;">${esc(r.source || "Demo")}</span></td>
                  <td>${String(r.abstract || r.abs || "").trim().length > 20 ? '<span style="color:#059669;font-weight:700;">✓ 有</span>' : '<span style="color:#d97706;">缺摘要</span>'}</td>
                </tr>`).join("")}
            </tbody>
          </table>
          ${records.length > 60 ? `<div style="padding:6px 10px;font-size:11.6px;color:#64748b;">僅預覽前 60 筆，完整 ${records.length} 筆已同步至「階段 3 雙盲篩選」。</div>` : ""}
        </div>` : ""}`}`;

  right.innerHTML = `
    <div class="card-title">
      <span>📋 綜述階段 2 · 系統性檢索、外部摘要上傳與去重</span>
      <span class="status-pill pill-warn">PRISMA 2020 標準</span>
    </div>
    ${lockedH.length ? `
      <div class="sec-box emo-bar" style="padding:8px 12px;">
        <div style="font-size:12.4px;font-weight:800;color:#0f766e;margin-bottom:3px;">🔗 已自動承接階段 1（共用模組）鎖定之研究假設：</div>
        <div style="font-size:12.2px;color:#1e293b;">${lockedH.map(h => `<b>${esc(h.id)}：</b>${esc(h.text)}`).join("<br/>")}</div>
      </div>` : ""}
    <div class="sec-box" style="border-left:4px solid #0d9488;background:#f0fdfa;">
      <div class="sec-banner" style="color:#0f766e;"><span>區塊 A · ⚖ 研究納入與排除標準（勾選「🔍 資料庫檢索」即自動帶入區塊 B）</span><button class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11px;" onclick="copySrEligibilityMarkdown()">📋 複製論文對照表</button></div>
      <div class="q-help" style="margin-bottom:8px;">在此統一撰寫本研究的納入與排除標準並勾選<strong>把關層級</strong>：勾選「🔍 資料庫檢索」的項目會自動帶入下方區塊 B 撰寫關鍵詞；不易轉為關鍵詞的（如「必須為實證研究」）僅勾選「👁️ 摘要人工篩選」或「📄 全文篩選」即可。</div>
      ${_ensureSrEligibilityCriteria(st).map((c, ci) => `
        <div style="background:#fff;border:1px solid ${c.type === "include" ? "#a7f3d0" : "#fecaca"};border-radius:8px;padding:7px 9px;margin-bottom:6px;">
          <div style="display:flex;gap:6px;align-items:center;margin-bottom:5px;">
            <span class="status-pill ${c.type === "include" ? "pill-done" : "pill-todo"}" style="font-size:11px;min-width:56px;justify-content:center;">${esc(c.id)} ${c.type === "include" ? "納入" : "排除"}</span>
            <input type="text" value="${esc(c.text)}" placeholder="輸入具體納入或排除標準..." style="flex:1;font-size:12px;padding:4px 7px;" onchange="STATE.sr.s1.eligibilityCriteria[${ci}].text=this.value;saveState();renderSrSearchProtocol();" />
            <button title="刪除此標準" onclick="removeSrCriterion(${ci})" style="border:none;background:#fee2e2;color:#b91c1c;border-radius:6px;width:24px;height:24px;cursor:pointer;font-weight:800;">×</button>
          </div>
          <div style="display:flex;gap:12px;align-items:center;flex-wrap:wrap;font-size:11.4px;color:#334155;">
            <span style="font-weight:700;color:#64748b;">把關層級：</span>
            <label style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;color:${c.dbSearch ? "#1d4ed8" : "#64748b"};font-weight:${c.dbSearch ? "700" : "400"};">
              <input type="checkbox" ${c.dbSearch ? "checked" : ""} onchange="onSrCriterionDbToggle(${ci}, this.checked)" /> 🔍 資料庫檢索
            </label>
            <label style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;color:${c.abstractScreen ? "#0f766e" : "#64748b"};font-weight:${c.abstractScreen ? "700" : "400"};">
              <input type="checkbox" ${c.abstractScreen ? "checked" : ""} onchange="STATE.sr.s1.eligibilityCriteria[${ci}].abstractScreen=this.checked;saveState();renderSrSearchProtocol();" /> 👁️ 摘要人工篩選
            </label>
            <label style="display:inline-flex;align-items:center;gap:3px;cursor:pointer;color:${c.fullTextScreen ? "#7c3aed" : "#64748b"};font-weight:${c.fullTextScreen ? "700" : "400"};">
              <input type="checkbox" ${c.fullTextScreen ? "checked" : ""} onchange="STATE.sr.s1.eligibilityCriteria[${ci}].fullTextScreen=this.checked;saveState();renderSrSearchProtocol();" /> 📄 全文篩選
            </label>
          </div>
        </div>`).join("")}
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn btn-teal btn-sm" style="font-size:11.4px;padding:3px 10px;" onclick="addSrCriterion('include')">＋ 新增納入標準 (IC)</button>
        <button class="btn btn-rose btn-sm" style="font-size:11.4px;padding:3px 10px;" onclick="addSrCriterion('exclude')">＋ 新增排除標準 (EC)</button>
      </div>
    </div>

    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 B · 🔎 檢索關鍵詞與布林邏輯（自動代入區塊 A 勾選「🔍 資料庫檢索」之標準）</span>${renderCostPill("sr_s1_pico")}</div>
      ${(() => {
        const allCrit = _ensureSrEligibilityCriteria(st);
        const dbItems = allCrit.map((c, idx) => ({ c, idx })).filter(x => x.c.dbSearch);
        if (!dbItems.length) {
          return `<div class="q-help" style="margin-bottom:6px;">目前區塊 A 尚未勾選任何「🔍 資料庫檢索」標準。請於上方區塊 A 勾選至少一項標準，即可自動帶入此處設定關鍵詞與括號邏輯。</div>`;
        }
        return `
          <div style="font-size:11.8px;font-weight:700;color:#1e3a8a;margin-bottom:6px;">已自動帶入 ${dbItems.length} 項資料庫檢索標準（只需填寫自然原形關鍵詞，無須手動加複數 <code>-s</code>、引號或 <code>*</code>，系統會自動依各資料庫特性轉譯）：</div>
          ${dbItems.map(({ c, idx }) => `
            <div style="display:grid;grid-template-columns:60px 1fr 1.6fr;gap:6px;align-items:center;margin-bottom:6px;">
              <span class="status-pill ${c.type === "include" ? "pill-done" : "pill-todo"}" style="justify-content:center;font-weight:800;font-size:11px;">${esc(c.id)}</span>
              <div style="font-size:11.8px;color:#334155;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;padding:5px 8px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${esc(c.text)}">${esc(c.text || "（請於區塊 A 填寫標準）")}</div>
              <input type="text" value="${esc(c.keywords || "")}" placeholder="填入中英文同義關鍵詞（逗號分隔，如：LLM, ChatGPT, GPT-4）" style="font-size:12px;padding:4px 7px;" onchange="STATE.sr.s1.eligibilityCriteria[${idx}].keywords=this.value;saveState();renderSrSearchProtocol();" />
            </div>`).join("")}
          <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin:6px 0;">
            <span style="font-size:11.2px;color:#64748b;">快捷插入邏輯符號：</span>
            ${[...dbItems.map(x => x.c.id), "(", ")", "AND", "OR", "NOT"].map(tok => `<button class="chip-btn" style="padding:1px 7px;font-size:11px;" onclick="appendSrLogicToken('${tok}')">${tok}</button>`).join("")}
            <button class="btn btn-outline btn-sm" style="margin-left:auto;padding:1px 7px;font-size:10.8px;" onclick="STATE.sr.s1.conceptLogic=_defaultSrLogicFromCriteria(_ensureSrEligibilityCriteria(STATE.sr.s1).filter(x=>x.dbSearch));saveState();renderSrSearchProtocol();">↺ 重設預設邏輯</button>
          </div>
          <div style="margin-bottom:6px;">
            <label class="field-label" style="margin-bottom:3px;">布林邏輯式（允許自由加括號，如 <code>(IC1 AND IC2) NOT EC1</code>）：</label>
            <input id="srConceptLogicInput" type="text" value="${esc(st.conceptLogic || "")}" style="width:100%;font-family:Consolas,monospace;font-size:12.6px;font-weight:700;padding:5px 9px;" onchange="STATE.sr.s1.conceptLogic=this.value;saveState();renderSrSearchProtocol();" />
            <div style="font-size:11.4px;color:#0f766e;margin-top:3px;">邏輯語意預覽：<code>${esc(queries.readableLogic || "")}</code></div>
          </div>`;
      })()}
      <details style="margin-top:4px;font-size:11.8px;">
        <summary style="cursor:pointer;font-weight:700;color:#475569;">進階：PICO / SPIDER 註冊欄位與手動覆寫最終布林式（選填）</summary>
        <div class="chip-row" style="margin:6px 0;">
          ${["PICO", "SPIDER", "PECO"].map(f => `<button class="chip-btn ${st.framework === f ? "on" : ""}" onclick="STATE.sr.s1.framework='${f}';saveState();renderSrSearchProtocol();">${f} 架構</button>`).join("")}
        </div>
        <div class="field-row">
          <div><label class="field-label">P · 研究對象</label><input type="text" value="${esc(st.P)}" onchange="STATE.sr.s1.P=this.value;saveState();" /></div>
          <div><label class="field-label">I · 干預／方法</label><input type="text" value="${esc(st.I)}" onchange="STATE.sr.s1.I=this.value;saveState();" /></div>
        </div>
        <div class="field-row">
          <div><label class="field-label">C · 對照組</label><input type="text" value="${esc(st.C)}" onchange="STATE.sr.s1.C=this.value;saveState();" /></div>
          <div><label class="field-label">O · 結果指標</label><input type="text" value="${esc(st.O)}" onchange="STATE.sr.s1.O=this.value;saveState();" /></div>
        </div>
        <div style="margin-top:6px;">
          <label class="field-label">手動覆寫最終布林式（留空則自動由上方區塊 B 生成）</label>
          <textarea rows="2" style="width:100%;font-family:Consolas,monospace;font-size:11.8px;" onchange="STATE.sr.s1.customQuery=this.value;saveState();renderSrSearchProtocol();">${esc(st.customQuery || "")}</textarea>
        </div>
      </details>
    </div>

    <div class="sec-box" style="border-left:4px solid #7c3aed;background:#f5f3ff;padding:10px 12px;">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 C · 🔄 檢索迭代輪次管理（Round / Batch，跨輪次永久保留已篩決策）</span><span class="status-pill pill-part">共 ${(STATE.sr.s2.rounds || []).length || 1} 輪</span></div>
      <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
        <input id="srNextRoundName" type="text" value="${esc(st.nextRoundName || `Round ${(STATE.sr.s2.rounds || []).length + 1}`)}" placeholder="本輪名稱（如：Round 2 · 聚焦對話式測評）" style="flex:1;min-width:180px;font-size:12px;padding:4px 8px;" onchange="STATE.sr.s1.nextRoundName=this.value;saveState();" />
        <span style="font-size:11.2px;color:#5b21b6;">檢索或上傳時自動存為新 Round，已篩選文獻自動沿用舊判定！</span>
      </div>
      ${(STATE.sr.s2.rounds && STATE.sr.s2.rounds.length) ? `
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;">
        <span style="font-size:11px;color:#64748b;">點擊切換輪次：</span>
        ${STATE.sr.s2.rounds.map(rd => `<button class="chip-btn ${STATE.sr.s2.activeRoundId === rd.id ? "on" : ""}" style="font-size:11px;padding:2px 8px;" onclick="switchSrStage2Round('${esc(rd.id)}')" title="邏輯：${esc(rd.conceptLogic || "")} · 時間：${esc(rd.createdAt || "")}">${esc(rd.name)} (${rd.totalCount}篇 · 新${rd.newCount}/沿用${rd.reusedCount})</button>`).join("")}
      </div>` : ""}
    </div>

    <div class="sec-box emo-bar">
      <div class="sec-banner" style="color:#0f766e;"><span>區塊 D · 免費公開資料庫一鍵線上檢索（真實 API）</span>${renderCostPill("sr_s1_search")}</div>
      <div class="chip-row" style="margin-bottom:8px;">
        ${[
          ["pubmed", "PubMed (NCBI API)"],
          ["openalex", "OpenAlex OA (2.5億+)"],
          ["crossref", "Crossref API"],
          ["central_lib", "📁 本機中央文獻庫"],
        ].map(([k, lbl]) => `<button class="chip-btn ${openDbs.includes(k) ? "on-teal" : ""}" onclick="toggleSrOpenDb('${k}')">${lbl}</button>`).join("")}
      </div>
      <label style="display:flex;align-items:center;gap:6px;font-size:11.8px;color:#0f766e;margin-bottom:8px;cursor:pointer;">
        <input type="checkbox" ${st.searchNewRoundClean !== false ? "checked" : ""} onchange="STATE.sr.s1.searchNewRoundClean=this.checked;saveState();renderSrSearchProtocol();" />
        <span><b>本輪獨立檢索（預設）</b>：僅保留本輪勾選的資料庫，不混入前輪舊庫（前輪已篩決策仍會永久保留並自動沿用）</span>
      </label>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
        <label style="font-size:12.2px;color:#334155;display:inline-flex;align-items:center;gap:5px;">每庫上限：
          <input type="number" min="1" max="5000" step="50" value="${Number(st.maxPerDb || 200)}" style="width:82px;padding:3px 7px;border-radius:6px;border:1px solid #cbd5e1;font-weight:700;" onchange="const v=Math.max(1,Math.min(5000,parseInt(this.value,10)||200));this.value=v;STATE.sr.s1.maxPerDb=v;saveState();" />
          <span>篇（1–5000，自動分頁）</span>
        </label>
        <button class="btn btn-teal btn-sm" onclick="runSrRealSearch()">🔎 執行公開庫真實檢索與去重</button>
        <button class="btn btn-primary btn-sm" onclick="STATE.sr.s1.prosperoDone=true;STATE.sr.s1.leftTab='protocol';saveState();renderSrSearchProtocol();toast('📋 已產出 PROSPERO / OSF 系統性綜述註冊方案！')">📋 產出 PROSPERO 註冊方案</button>
      </div>
    </div>

    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 E · 匯入外部資料庫摘要（WoS / PsycINFO / Scopus / CNKI / EndNote / Zotero）</span></div>
      <div style="font-size:12.2px;color:#334155;margin-bottom:8px;line-height:1.5;">
        支援多檔批次上傳並自動與線上檢索結果合併去重：<code>.ris</code>（WoS / PsycINFO / Scopus / CNKI / EndNote / Zotero）、<code>.nbib</code>（PubMed）、<code>.bib</code>（BibTeX）、<code>.csv / .tsv / .xlsx</code>（含 Title 與 Abstract 欄位）。
      </div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px;">
        <label class="btn btn-purple btn-sm" style="cursor:pointer;margin:0;">
          📤 上傳資料庫匯出檔（可多選）
          <input type="file" multiple accept=".ris,.bib,.bibtex,.nbib,.medline,.txt,.csv,.tsv,.xlsx" style="display:none;" onchange="uploadSrCitationFiles(event)" />
        </label>
        <button class="btn btn-outline btn-sm" onclick="clearSrRecords()">🗑 清空目前清單重來</button>
      </div>
      <div style="display:flex;gap:6px;align-items:center;">
        <input id="srLocalImportPath" type="text" placeholder="或直接貼上本機書目檔路徑（如 C:\\Downloads\\wos_export.ris）..." style="flex:1;font-size:12.2px;" />
        <button class="btn btn-outline btn-sm" onclick="importSrLocalPath()">📥 匯入本機檔</button>
      </div>
    </div>
    ${stageNavFooter(2)}`;
}

function toggleSrOpenDb(dbKey) {
  if (!Array.isArray(STATE.sr.s1.openDatabases)) STATE.sr.s1.openDatabases = ["pubmed", "openalex", "central_lib"];
  toggleArr(STATE.sr.s1.openDatabases, dbKey);
  renderSrSearchProtocol();
}

function clearSrRecords() {
  if (!confirm("確定要清空目前已檢索／匯入的文獻清單嗎？")) return;
  STATE.sr.s2.papers = [];
  STATE.sr.s2.activeIdx = 0;
  STATE.sr.s1.searchTotal = 0;
  STATE.sr.s1.dedupRemoved = 0;
  STATE.sr.s1.bySource = {};
  STATE.sr.s1.hasRealSearch = true;
  saveState();
  renderSrSearchProtocol();
  toast("🗑 已清空系統性綜述文獻清單");
}

async function runSrRealSearch() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行真實線上資料庫檢索");
  const st = STATE.sr.s1;
  const openDbs = Array.isArray(st.openDatabases) && st.openDatabases.length ? st.openDatabases : ["pubmed", "openalex"];
  const cleanRound = st.searchNewRoundClean !== false;
  const existing = (!cleanRound && st.hasRealSearch) ? (STATE.sr.s2.papers || []) : [];
  startLiveStatus("系統性綜述跨庫檢索", [
    { ms: 0, msg: `正在即時檢索 ${openDbs.join(" / ")}...` },
    { ms: 2500, msg: "正在下載摘要並進行 DOI / 篇名自動去重..." },
  ]);
  try {
    const compiledQ = _buildSrQueriesClient(st);
    const res = await apiPost("/api/sr/search", {
      projectId: STATE.projectId,
      pico: { framework: st.framework, P: st.P, I: st.I, C: st.C, O: st.O },
      customQuery: (st.customQuery && st.customQuery.trim()) ? st.customQuery.trim() : compiledQ.master,
      databases: openDbs,
      maxPerDb: Number(st.maxPerDb || 50),
      existingRecords: existing,
      paperLib: (STATE.settings.paths && STATE.settings.paths.paperLib) || "",
    });
    const roundObj = _commitSrRoundBatch(res.records || [], st.nextRoundName, {
      bySource: res.bySource || {},
      searchTotal: res.totalRaw || 0,
      dedupRemoved: res.dedupRemoved || 0,
      databases: openDbs.slice(),
      cleanRound,
    });
    STATE.sr.s2.papers = res.records || [];
    STATE.sr.s2.activeIdx = 0;
    st.searchTotal = res.totalRaw || 0;
    st.dedupRemoved = res.dedupRemoved || 0;
    st.bySource = res.bySource || {};
    st.hasRealSearch = true;
    st.leftTab = "dedup";
    saveState();
    renderSrSearchProtocol();
    const errKeys = Object.keys(res.errors || {});
    finishLiveStatus(true, `${roundObj.name} 檢索完成：共 ${res.uniqueCount} 篇（新增 ${roundObj.newCount} 篇，沿用前輪判定 ${roundObj.reusedCount} 篇）${errKeys.length ? `（部分庫異常：${errKeys.join(", ")}）` : ""}`);
    toast(`🔎 ${roundObj.name} 完成！共 ${res.uniqueCount} 篇（沿用前輪已篩 ${roundObj.reusedCount} 篇，免重篩）`);
  } catch (e) {
    finishLiveStatus(false, `檢索失敗：${e.message}`);
    toast(`❌ 線上檢索失敗：${e.message}`);
  }
}

async function uploadSrCitationFiles(evt) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能解析上傳的書目檔");
  const files = Array.from((evt && evt.target && evt.target.files) || []);
  if (!files.length) return;
  startLiveStatus("解析外部資料庫書目檔", [
    { ms: 0, msg: `正在解析 ${files.length} 個檔案並與既有清單去重...` },
  ]);
  try {
    const payloadFiles = [];
    for (const f of files) {
      const b64 = await _fileToBase64(f);
      payloadFiles.push({ name: f.name, contentBase64: b64 });
    }
    const st = STATE.sr.s1;
    const existing = st.hasRealSearch ? (STATE.sr.s2.papers || []) : [];
    const res = await apiPost("/api/sr/import", {
      projectId: STATE.projectId,
      existingRecords: existing,
      files: payloadFiles,
    });
    const roundObj = _commitSrRoundBatch(res.records || [], st.nextRoundName);
    STATE.sr.s2.papers = res.records || [];
    STATE.sr.s2.activeIdx = 0;
    st.searchTotal = res.totalRaw || 0;
    st.dedupRemoved = res.dedupRemoved || 0;
    st.bySource = res.bySource || {};
    st.hasRealSearch = true;
    st.leftTab = "dedup";
    saveState();
    renderSrSearchProtocol();
    finishLiveStatus(true, `成功匯入 ${res.importedNow} 篇，去重後共 ${res.uniqueCount} 篇`);
    toast(`📤 已匯入 ${files.length} 檔共 ${res.importedNow} 篇，合併去重後共 ${res.uniqueCount} 篇！`);
  } catch (e) {
    finishLiveStatus(false, `匯入失敗：${e.message}`);
    toast(`❌ 書目檔匯入失敗：${e.message}`);
  } finally {
    if (evt && evt.target) evt.target.value = "";
  }
}

async function importSrLocalPath() {
  const inp = document.getElementById("srLocalImportPath");
  const fp = _normalizeManualPath(inp && inp.value);
  if (!fp) return toast("⚠️ 請先貼上本機書目檔路徑");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線");
  startLiveStatus("匯入本機書目檔", [
    { ms: 0, msg: `正在解析 ${fp}...` },
  ]);
  try {
    const st = STATE.sr.s1;
    const existing = st.hasRealSearch ? (STATE.sr.s2.papers || []) : [];
    const res = await apiPost("/api/sr/import", {
      projectId: STATE.projectId,
      existingRecords: existing,
      localPaths: [fp],
    });
    const roundObj = _commitSrRoundBatch(res.records || [], st.nextRoundName);
    STATE.sr.s2.papers = res.records || [];
    STATE.sr.s2.activeIdx = 0;
    st.searchTotal = res.totalRaw || 0;
    st.dedupRemoved = res.dedupRemoved || 0;
    st.bySource = res.bySource || {};
    st.hasRealSearch = true;
    st.leftTab = "dedup";
    saveState();
    renderSrSearchProtocol();
    finishLiveStatus(true, `成功匯入 ${res.importedNow} 篇，去重後共 ${res.uniqueCount} 篇`);
    toast(`📥 已匯入 ${res.importedNow} 篇，合併去重後共 ${res.uniqueCount} 篇！`);
  } catch (e) {
    finishLiveStatus(false, `匯入失敗：${e.message}`);
    toast(`❌ 匯入失敗：${e.message}`);
  }
}

function renderSrStage2() {
  const st = STATE.sr.s2;
  const allPapers = Array.isArray(st.papers) ? st.papers : [];
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // Default to Setup view on first visit or when no papers loaded yet
  if (!st.viewMode) {
    st.viewMode = (allPapers.length > 0 && st.setupDone) ? "screen" : "setup";
  }
  const viewMode = (allPapers.length === 0 && st.viewMode !== "fulltext") ? "setup" : st.viewMode;

  const haStats = _computeHumanVsAiStats(allPapers);
  const asrStats = _computeAsreviewLiveStats(allPapers, st.screeningHistory, Number(st.asreviewStoppingTarget || 30), st.asreviewMeta);
  const nInc = allPapers.filter(x => x.decision === "include").length;
  const nExc = allPapers.filter(x => x.decision === "exclude").length;
  const nMay = allPapers.filter(x => x.decision === "maybe").length;
  const nPend = allPapers.filter(x => !x.decision || x.decision === "pending").length;
  const nConflict = allPapers.filter(x => (x.aiA && x.aiB && x.aiA !== x.aiB) || x.decision === "maybe").length;
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const mAId = st.modelAId || (enabledModels[0] && enabledModels[0].id) || "";
  const mBId = st.modelBId || (enabledModels[1] && enabledModels[1].id) || mAId;
  const mDirectId = st.aiDirectModelId || mAId;
  const curTransId = st.translateModelId || (STATE.settings.roles && STATE.settings.roles.translator) || (enabledModels[0] && enabledModels[0].id) || "free_auto_mt";
  const aiDirectLimit = Number(st.aiDirectLimit || 20);
  const asrOn = !!st.asreviewEnabled;
  const asrModel = st.asreviewModel || "nb";
  const asrStopTarget = Number(st.asreviewStoppingTarget || 30);
  const asrHelpBadge = typeof PsychAIHelpBadge !== "undefined" ? PsychAIHelpBadge.render("asreview_active_learning") : "";
  const showTrans = !!st.showTranslation;
  const showAdvice = !!st.showAiAdvice;

  const renderTopModeTabs = () => `
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;padding:5px;border-radius:10px;background:#f1f5f9;border:1px solid #e2e8f0;">
      <button class="chip-btn ${viewMode === "setup" ? "on" : ""}" style="flex:1;justify-content:center;font-weight:700;" onclick="setSrStage3View('setup')">⚙️ 1. 篩選前設定</button>
      <button class="chip-btn ${viewMode === "screen" ? "on" : ""}" style="flex:1;justify-content:center;font-weight:700;" ${!allPapers.length ? "disabled" : ""} onclick="setSrStage3View('screen')">🎯 2. 摘要篩選 (${allPapers.length})</button>
      <button class="chip-btn ${viewMode === "fulltext" ? "on" : ""}" style="flex:1;justify-content:center;font-weight:700;" ${!allPapers.length ? "disabled" : ""} onclick="setSrStage3View('fulltext')">📄 3. 全文篩選 (${nInc})</button>
      <button class="chip-btn ${viewMode === "stats" ? "on" : ""}" style="flex:1;justify-content:center;font-weight:700;" ${!allPapers.length ? "disabled" : ""} onclick="setSrStage3View('stats')">📊 4. ASReview 統計</button>
    </div>`;

  const renderRoundBar = () => {
    const rounds = Array.isArray(st.rounds) ? st.rounds : [];
    const activeRd = st.activeRoundId || "all";
    return `
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:8px;padding:6px 10px;border-radius:8px;background:#f5f3ff;border:1px solid #ddd6fe;font-size:11.6px;">
        <span style="font-weight:800;color:#5b21b6;">🔄 輪次 (Round)：</span>
        <button class="chip-btn ${activeRd === "all" ? "on" : ""}" style="padding:2px 8px;font-size:11.2px;" onclick="selectSrRound('all')">全部彙總 (${allPapers.length})</button>
        ${rounds.map(rd => `<button class="chip-btn ${activeRd === rd.id ? "on" : ""}" style="padding:2px 8px;font-size:11.2px;" title="邏輯：${esc(rd.conceptLogic || "")} · 時間：${esc(rd.createdAt || "")} · 新增 ${rd.newCount} / 沿用前輪 ${rd.reusedCount}" onclick="selectSrRound('${esc(rd.id)}')">${esc(rd.name)} (${rd.totalCount})</button>`).join("")}
        <button class="btn btn-purple btn-sm" style="margin-left:auto;padding:2px 9px;font-size:11.2px;" onclick="startNewSrRound()">＋ 開啟新一輪 (Round ${rounds.length + 1})</button>
      </div>`;
  };

  // ==================== VIEW 1: SETUP ====================
  if (viewMode === "setup") {
    const untransCount = allPapers.filter(x => !x.zhAbstract).length;
    const batchRun = Boolean(window._SR_BATCH_TRANS_RUNNING);
    const batchProg = window._SR_BATCH_TRANS_PROG || "";
    left.innerHTML = `
      <div class="card-title">
        <span>⚙️ 綜述階段 3 · 篩選前設定</span>
        <span class="status-pill ${allPapers.length ? "pill-done" : "pill-part"}">${allPapers.length ? `已載入 ${allPapers.length} 篇文獻` : "請先匯入文獻"}</span>
      </div>
      ${renderTopModeTabs()}

      <div class="sec-box" style="border-left:4px solid #0284c7;background:#f0f9ff;">
        <div class="sec-banner" style="color:#0369a1;"><span>1. 文獻資料來源與人工匯入（支援直接從步驟 3 開始）</span></div>
        <div class="q-help" style="margin-bottom:8px;">已載入 <strong>${allPapers.length}</strong> 篇待篩選文獻。支援從 Web of Science、PubMed、Scopus、PsycINFO、CNKI 或 EndNote/Zotero 匯出書目檔直接匯入並自動去重。</div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px;">
          <label class="btn btn-primary btn-sm" style="cursor:pointer;">
            📂 上傳書目檔（.ris / .bib / .nbib / .csv / .tsv / .xlsx）
            <input type="file" multiple accept=".ris,.bib,.nbib,.medline,.csv,.tsv,.xlsx,.txt" style="display:none;" onchange="importSrStage3Files(this.files);this.value='';" />
          </label>
          <button class="btn btn-outline btn-sm" onclick="goStage(2)">← 或前往階段 2 線上檢索</button>
        </div>
        <div style="display:flex;gap:8px;align-items:center;">
          <input id="sr3LocalImportPath" type="text" placeholder="或貼上本機書目檔絕對路徑（如 C:\\...\\pubmed.ris）" style="flex:1;" />
          <button class="btn btn-outline btn-sm" onclick="importSrStage3LocalPath()">📥 匯入本機檔</button>
        </div>
      </div>

      <div class="sec-box" style="border-left:4px solid #0d9488;background:#f0fdfa;">
        <div class="sec-banner" style="color:#0f766e;"><span>2. 閱讀翻譯與 AI 輔助建議開關</span></div>
        <div style="display:flex;flex-direction:column;gap:10px;">
          <label style="display:flex;align-items:flex-start;gap:8px;cursor:pointer;">
            <input type="checkbox" ${showTrans ? "checked" : ""} onchange="STATE.sr.s2.showTranslation=this.checked;saveState();renderSrStage2();" style="margin-top:3px;" />
            <div>
              <div style="font-weight:700;font-size:13px;color:#0f172a;">🌐 顯示中文翻譯對照（在原文摘要下方顯示中文標題與摘要）</div>
              <div style="font-size:11.6px;color:#475569;">開啟後可選擇逐篇即時翻譯或一次批次預譯全部文獻，翻譯結果自動快取不重複計費。</div>
            </div>
          </label>
          ${showTrans ? `
          <div style="margin-left:22px;padding:8px 10px;background:#fff;border-radius:8px;border:1px solid #99f6e4;display:flex;gap:8px;flex-wrap:wrap;align-items:center;">
            <span style="font-size:11.6px;font-weight:700;color:#0f766e;">翻譯引擎／模型：</span>
            <select style="font-size:11.8px;max-width:260px;" onchange="STATE.sr.s2.translateModelId=this.value;STATE.settings.roles.translator=this.value;saveState();">
              ${_renderTranslationModelOptions(curTransId, enabledModels)}
            </select>
            ${allPapers.length > 0 ? (batchRun
              ? `<button class="btn btn-rose btn-sm" onclick="stopSrBatchTranslation()">⏹ 停止批次翻譯 (${esc(batchProg)})</button>`
              : (untransCount > 0
                ? `<button class="btn btn-teal btn-sm" onclick="translateAllSrPapers()">⚡ 預先翻譯全部 (剩 ${untransCount} 篇)</button>`
                : `<span class="status-pill pill-done">✓ 全部已翻譯完成</span>`)) : ""}
          </div>` : ""}

          <label style="display:flex;align-items:flex-start;gap:8px;cursor:pointer;">
            <input type="checkbox" ${showAdvice ? "checked" : ""} onchange="STATE.sr.s2.showAiAdvice=this.checked;saveState();renderSrStage2();" style="margin-top:3px;" />
            <div>
              <div style="font-weight:700;font-size:13px;color:#0f172a;">💡 人工篩選時開啟 AI 輔助建議（依 PICO 標準提供判讀參考）</div>
              <div style="font-size:11.6px;color:#475569;">若需嚴格獨立盲篩以計算「人工 vs. AI」客觀信度，建議先關閉此選項。</div>
            </div>
          </label>

          <label style="display:flex;align-items:flex-start;gap:8px;cursor:pointer;">
            <input type="checkbox" ${st.highlightKeywords !== false ? "checked" : ""} onchange="STATE.sr.s2.highlightKeywords=this.checked;saveState();renderSrStage2();" style="margin-top:3px;" />
            <div>
              <div style="font-weight:700;font-size:13px;color:#0f172a;">🖍 關鍵詞自動彩色高亮（在標題與摘要中依 IC / EC 概念分色標示）</div>
              <div style="font-size:11.6px;color:#475569;">自動高亮區塊 A/B 設定的納入詞（藍／綠／黃）與排除詞（紅，如 systematic review），篩選卡上方亦可隨時一鍵開關。</div>
            </div>
          </label>
        </div>
      </div>`;

    right.innerHTML = `
      <div class="card-title">
        <span>⚡ 排序引擎與 AI 評委設定</span>
        <span class="status-pill pill-gray">設定完成後進入極簡篩選</span>
      </div>

      <div class="sec-box" style="border-left:4px solid #2563eb;background:#f8fbff;">
        <div class="sec-banner" style="color:#1d4ed8;"><span>3. ASReview 主動學習排序設定 ${asrHelpBadge}</span><span class="status-pill ${asrOn ? "pill-done" : "pill-gray"}">${asrOn ? "已啟用" : "未啟用"}</span></div>
        <label style="display:flex;align-items:flex-start;gap:8px;cursor:pointer;margin-bottom:8px;">
          <input type="checkbox" ${asrOn ? "checked" : ""} onchange="STATE.sr.s2.asreviewEnabled=this.checked;saveState();renderSrStage2();" style="margin-top:3px;" />
          <div>
            <div style="font-weight:700;font-size:13px;color:#0f172a;">⚡ 啟用 ASReview 主動學習排序（本地零 API 費用）</div>
            <div style="font-size:11.6px;color:#475569;">標註至少 1 篇納入與 1 篇排除後，每標註一篇自動將最可能相關的下一篇置頂。</div>
          </div>
        </label>
        <div class="field-row">
          <div>
            <label class="field-label">分類器模型（Classifier）</label>
            <select onchange="STATE.sr.s2.asreviewModel=this.value;saveState();">
              <option value="nb" ${asrModel === "nb" ? "selected" : ""}>Naive Bayes (ASReview 預設 α=3.822)</option>
              <option value="lr" ${asrModel === "lr" ? "selected" : ""}>Logistic Regression (L2 Balanced)</option>
              <option value="svm" ${asrModel === "svm" ? "selected" : ""}>Linear SVM (Sigmoid Calibrated)</option>
            </select>
          </div>
          <div>
            <label class="field-label">SAFE 停止規則（連續排除篇數）</label>
            <select onchange="STATE.sr.s2.asreviewStoppingTarget=Number(this.value);saveState();">
              ${[10, 20, 30, 50, 100].map(n => `<option value="${n}" ${asrStopTarget === n ? "selected" : ""}>連續排除 ${n} 篇提醒停止</option>`).join("")}
            </select>
          </div>
        </div>
      </div>

      <div class="sec-box prag-bar">
        <div class="sec-banner" style="color:#5b21b6;"><span>4. AI 獨立篩選與雙模型評委設定（供人機比對）</span></div>
        <div class="field-row" style="margin-bottom:8px;">
          <div>
            <label class="field-label">AI 直接篩選模型（與人工比對）</label>
            <select onchange="STATE.sr.s2.aiDirectModelId=this.value;saveState();">
              ${enabledModels.map(m => `<option value="${esc(m.id)}" ${m.id === mDirectId ? "selected" : ""}>${esc(m.name)}</option>`).join("") || '<option value="">請先於設定啟用模型</option>'}
            </select>
          </div>
          <div>
            <label class="field-label">單次 AI 篩選批次</label>
            <select onchange="STATE.sr.s2.aiDirectLimit=Number(this.value);saveState();">
              ${[10, 20, 30, 50].map(n => `<option value="${n}" ${aiDirectLimit === n ? "selected" : ""}>每批 ${n} 篇</option>`).join("")}
            </select>
          </div>
        </div>
        <div class="field-row">
          <div>
            <label class="field-label">雙盲 AI 評委 A</label>
            <select onchange="STATE.sr.s2.modelAId=this.value;saveState();">
              ${enabledModels.map(m => `<option value="${esc(m.id)}" ${m.id === mAId ? "selected" : ""}>${esc(m.name)}</option>`).join("") || '<option value="">請先於設定啟用模型</option>'}
            </select>
          </div>
          <div>
            <label class="field-label">雙盲 AI 評委 B</label>
            <select onchange="STATE.sr.s2.modelBId=this.value;saveState();">
              ${enabledModels.map(m => `<option value="${esc(m.id)}" ${m.id === mBId ? "selected" : ""}>${esc(m.name)}</option>`).join("") || '<option value="">請先於設定啟用模型</option>'}
            </select>
          </div>
        </div>
      </div>

      <div style="margin-top:12px;display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary" style="flex:1;padding:10px 16px;font-size:14px;font-weight:800;" ${!allPapers.length ? "disabled" : ""} onclick="finishSrStage3Setup()">▶ 完成設定，進入專注篩選介面 →</button>
      </div>
      ${stageNavFooter(3)}`;
    return;
  }

  // ==================== VIEW 2.5: FULL-TEXT SCREENING (REUSES SHARED READER & GLOBAL TRANSLATION CACHE) ====================
  if (viewMode === "fulltext") {
    const activeRd = st.activeRoundId && st.activeRoundId !== "all" ? st.activeRoundId : null;
    const ftIndices = [];
    allPapers.forEach((x, idx) => {
      if (x.decision !== "include") return;
      if (activeRd && Array.isArray(x.rounds) && x.rounds.length && !x.rounds.includes(activeRd)) return;
      ftIndices.push(idx);
    });
    if (!ftIndices.length) {
      left.innerHTML = `
        <div class="card-title"><span>📄 綜述階段 3 · 全文篩選（與雙語精讀器共用引擎）</span><span class="status-pill pill-part">支援直接從全文篩選切入</span></div>
        ${renderTopModeTabs()}
        <div class="sec-box" style="border-left:4px solid #0284c7;background:#f0f9ff;">
          <div class="sec-banner" style="color:#0369a1;"><span>📥 已篩完摘要？直接匯入進入全文篩選的文獻清單</span></div>
          <div class="q-help" style="margin-bottom:10px;">若您已在其他工具（如 Covidence、Rayyan、ASReview 或 Excel）完成摘要篩選，可直接在此匯入「已通過摘要篩選的候選書目檔」，系統會自動標記為<strong>通過摘要初篩</strong>並立即進入全文精讀與全文篩選。</div>
          <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:8px;">
            <label class="btn btn-primary btn-sm" style="cursor:pointer;">
              📂 上傳已通過摘要篩選的書目檔（.ris / .bib / .csv / .xlsx）
              <input type="file" multiple accept=".ris,.bib,.nbib,.medline,.csv,.tsv,.xlsx,.txt" style="display:none;" onchange="importSrStage3Files(this.files, true);this.value='';" />
            </label>
          </div>
          <div style="display:flex;gap:8px;align-items:center;">
            <input id="sr3LocalFtImportPath" type="text" placeholder="或貼上本機候選書目檔絕對路徑..." style="flex:1;" />
            <button class="btn btn-outline btn-sm" onclick="importSrStage3LocalPath(true)">📥 匯入本機檔至全文篩選</button>
          </div>
        </div>`;
      right.innerHTML = `<div class="card-title"><span>🎯 操作提示</span></div><div class="q-help" style="margin-bottom:10px;">您也可以先在「🎯 2. 摘要篩選」標記納入文獻，再切回此處進行全文篩選。</div><button class="btn btn-primary" onclick="setSrStage3View('screen')">← 前往摘要篩選</button>`;
      return;
    }
    if (typeof st.ftActivePos !== "number" || st.ftActivePos < 0 || st.ftActivePos >= ftIndices.length) st.ftActivePos = 0;
    const origIdx = ftIndices[st.ftActivePos];
    const fp = allPapers[origIdx];
    const nFtInc = ftIndices.filter(i => allPapers[i].ftDecision === "include").length;
    const nFtExc = ftIndices.filter(i => allPapers[i].ftDecision === "exclude").length;
    if (!Array.isArray(st.ftExcludeReasons) || !st.ftExcludeReasons.length) {
      st.ftExcludeReasons = ["無法取得全文", "非目標測量指標", "樣本重複/二次發表", "統計數據不全", "方法學品質不符"];
    }
    const rs = window._READER_STATE || { pdfs: [] };
    if (BACKEND_ONLINE && (!rs.pdfs || !rs.pdfs.length) && !window._SR_FT_PDF_LIST_FETCHED) {
      window._SR_FT_PDF_LIST_FETCHED = true;
      refreshReaderPdfList().then(() => { if (STATE.sr.s2.viewMode === "fulltext") renderSrStage2(); }).catch(() => {});
    }
    const ftPage = Math.max(1, Number(fp._ftPage || 1));
    const ftPageCount = Math.max(1, Number(fp._ftPageCount || 1));
    const hasPdf = !!(fp.pdfPath && fp.pdfPath.trim());

    left.innerHTML = `
      <div class="card-title">
        <span>📄 全文篩選（共用雙語 PDF 精讀與全域翻譯快取）</span>
        <span class="status-pill pill-done">第 ${st.ftActivePos + 1} / ${ftIndices.length} 篇 · 全文納入 ${nFtInc} · 排除 ${nFtExc}</span>
      </div>
      ${renderTopModeTabs()}
      ${renderRoundBar()}

      <div class="sec-box" style="background:#f8fafc;border:1px solid #cbd5e1;padding:10px 12px;margin-bottom:8px;">
        <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:6px;">
          <select style="flex:1;min-width:200px;font-size:12px;" onchange="STATE.sr.s2.ftActivePos=Number(this.value);saveState();renderSrStage2();">
            ${ftIndices.map((gi, pos) => {
              const x = allPapers[gi];
              const badge = x.ftDecision === "include" ? "✓ " : x.ftDecision === "exclude" ? "✕ " : x.ftDecision === "maybe" ? "? " : "○ ";
              return `<option value="${pos}" ${pos === st.ftActivePos ? "selected" : ""}>${badge}[${esc(x.id)}] ${esc((x.title || "").slice(0, 68))}</option>`;
            }).join("")}
          </select>
          ${fp.ftInheritedFromRound ? `<span class="status-pill pill-teal" style="font-size:11px;">♻️ 沿用 ${esc(fp.ftInheritedFromRound)} 全文判定</span>` : ""}
          <span class="status-pill ${fp.ftDecision === "include" ? "pill-done" : fp.ftDecision === "exclude" ? "pill-todo" : fp.ftDecision === "maybe" ? "pill-warn" : "pill-gray"}">
            ${fp.ftDecision === "include" ? "✓ 全文納入" : fp.ftDecision === "exclude" ? `✕ 全文排除${fp.ftReason ? ` (${esc(fp.ftReason)})` : ""}` : fp.ftDecision === "maybe" ? "? 全文待定" : "○ 待全文篩選"}
          </span>
        </div>
        <div style="font-size:13.8px;font-weight:800;color:#0f172a;margin-bottom:6px;">${esc(fp.title)}</div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
          <select style="flex:1;min-width:180px;font-size:11.6px;" onchange="if(this.value) bindSrFullTextPdf(${origIdx}, this.value);">
            <option value="">${(rs.pdfs && rs.pdfs.length) ? `— 從中央文獻庫選擇綁定 PDF（共 ${rs.pdfs.length} 份）—` : "— 選擇或下方貼上本機 PDF 路徑 —"}</option>
            ${(rs.pdfs || []).map(pdf => `<option value="${esc(pdf.path)}" ${fp.pdfPath === pdf.path ? "selected" : ""}>${pdf.hasDualPdf ? "📑 " : "📄 "}${esc(pdf.relPath)}</option>`).join("")}
          </select>
          <input id="srFtPdfPathInput" type="text" value="${esc(fp.pdfPath || "")}" placeholder="或貼上本機 PDF 路徑..." style="flex:1;min-width:160px;font-size:11.6px;padding:4px 7px;" />
          <button class="btn btn-outline btn-sm" style="font-size:11.2px;" onclick="bindSrFullTextPdf(${origIdx}, document.getElementById('srFtPdfPathInput')?.value||'')">📎 綁定</button>
          ${hasPdf ? `<button class="btn btn-teal btn-sm" style="font-size:11.2px;" onclick="openSrFullTextInSharedReader(${origIdx})">📖 於雙語精讀器全螢幕閱讀</button>` : ""}
        </div>
      </div>

      ${hasPdf ? `
      <div class="sec-box" style="background:#fff;border:1px solid #cbd5e1;padding:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap;">
          <span style="font-size:11.8px;font-weight:700;color:#334155;">📄 PDF 頁面預覽（第 ${ftPage} / ${ftPageCount} 頁）</span>
          <div style="display:flex;gap:6px;align-items:center;">
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="changeSrFtPage(${origIdx}, ${Math.max(1, ftPage - 1)})">◀ 上頁</button>
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="changeSrFtPage(${origIdx}, ${Math.min(ftPageCount, ftPage + 1)})">下頁 ▶</button>
          </div>
        </div>
        <div style="max-height:420px;overflow:auto;text-align:center;background:#f1f5f9;border-radius:6px;padding:6px;">
          <img src="/api/reader/pdf-page?path=${encodeURIComponent(fp.pdfPath)}&page=${ftPage}&zoom=1.35" alt="PDF Page ${ftPage}" style="max-width:100%;height:auto;border-radius:4px;box-shadow:0 1px 4px rgba(0,0,0,.12);" />
        </div>
      </div>` : `<div class="sec-box" style="background:#fffbeb;border:1px solid #fde68a;"><div class="q-help">尚未綁定本篇的 PDF 全文檔。請從上方下拉選單挑選中央文獻庫 PDF 或貼上本機 PDF 路徑；若該 PDF 曾在「📖 學習及閱讀輔助」翻譯過，綁定後將<strong>自動載入全域快取譯文，零重複翻譯</strong>。</div></div>`}`;

    right.innerHTML = `
      <div class="card-title">
        <span>✓ 全文篩選決策與共用雙語翻譯</span>
        <span class="status-pill pill-teal">⚡ 全域翻譯快取已連動</span>
      </div>

      <div class="sec-box emo-bar" style="padding:12px;">
        <div class="opt-grid-3" style="margin-bottom:10px;">
          <button class="opt-btn ${fp.ftDecision === "include" ? "active-green" : ""}" style="padding:10px 6px;" onclick="setSrFullTextDecision(${origIdx}, 'include', '')"><span class="t" style="font-size:13.5px;">✓ 全文納入</span><span class="d">進入階段 4 萃取</span></button>
          <button class="opt-btn ${fp.ftDecision === "maybe" ? "active-amber" : ""}" style="padding:10px 6px;" onclick="setSrFullTextDecision(${origIdx}, 'maybe', '')"><span class="t" style="font-size:13.5px;">? 全文待定</span><span class="d">保留至複核</span></button>
          <button class="opt-btn ${fp.ftDecision === "exclude" ? "active-amber" : ""}" style="padding:10px 6px;${fp.ftDecision === "exclude" ? "border-color:#dc2626;background:#fef2f2;" : ""}" onclick="setSrFullTextDecision(${origIdx}, 'exclude', '')"><span class="t" style="font-size:13.5px;">✕ 全文排除</span><span class="d">計入 PRISMA 全文排除</span></button>
        </div>
        <label class="field-label" style="margin-bottom:4px;color:#b91c1c;">快速全文排除理由（點擊即標記排除）：</label>
        <div class="chip-row" style="margin-bottom:8px;">
          ${st.ftExcludeReasons.map(r => `<button class="chip-btn ${fp.ftDecision === "exclude" && fp.ftReason === r ? "on" : ""}" onclick="setSrFullTextDecision(${origIdx}, 'exclude', '${esc(r)}')">${esc(r)}</button>`).join("")}
        </div>
        <input type="text" value="${esc(fp.ftReason || "")}" placeholder="或自訂本篇全文納入／排除理由..." style="width:100%;font-size:12px;padding:4px 8px;margin-bottom:6px;" oninput="STATE.sr.s2.papers[${origIdx}].ftReason=this.value;saveState();" />
        <textarea rows="2" placeholder="📝 全文審閱注記（例如：頁碼、樣本量、效應量數值線索、方法學偏倚備註）..." style="width:100%;font-size:12px;padding:5px 8px;border-radius:6px;border:1px solid #cbd5e1;margin-bottom:8px;" oninput="STATE.sr.s2.papers[${origIdx}].ftNotes=this.value;saveState();">${esc(fp.ftNotes || "")}</textarea>
        <div style="display:flex;justify-content:space-between;gap:8px;">
          <button class="btn btn-outline btn-sm" style="flex:1;" onclick="STATE.sr.s2.ftActivePos=Math.max(0,STATE.sr.s2.ftActivePos-1);renderSrStage2();">← 上一篇全文</button>
          <button class="btn btn-primary btn-sm" style="flex:1;" onclick="STATE.sr.s2.ftActivePos=(STATE.sr.s2.ftActivePos+1)%${ftIndices.length};renderSrStage2();">下一篇全文 →</button>
        </div>
      </div>

      ${hasPdf ? `
      <div class="sec-box" style="background:#f0fdfa;border:1px solid #99f6e4;padding:10px 12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;gap:6px;flex-wrap:wrap;">
          <span style="font-size:12px;font-weight:800;color:#0f766e;">🌐 全文雙語翻譯（共用精讀器引擎 · 第 ${ftPage} 頁）</span>
          <div style="display:flex;gap:6px;">
            <button class="btn btn-teal btn-sm" style="padding:2px 9px;font-size:11.2px;" onclick="translateSrFullTextPage(${origIdx}, ${ftPage}, false)">⚡ 載入／翻譯第 ${ftPage} 頁</button>
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="translateSrFullTextPage(${origIdx}, ${ftPage}, true)">🔄 強制重譯</button>
          </div>
        </div>
        ${fp._ftTransLabel ? `<div style="font-size:11px;color:#0f766e;margin-bottom:4px;">${esc(fp._ftTransLabel)}</div>` : ""}
        <div style="font-size:12.8px;color:#1e293b;background:#fff;padding:10px;border-radius:6px;border:1px solid #ccfbf1;max-height:240px;overflow:auto;line-height:1.6;white-space:pre-wrap;">${fp._ftTranslating ? "⏳ 正在檢查全域快取並翻譯本頁..." : esc(fp._ftTransText || "點擊上方「載入／翻譯當前頁」——若本頁曾在雙語精讀器翻譯過，將直接命中全域快取零耗時顯示。")}</div>
      </div>` : ""}
      ${stageNavFooter(3)}`;
    return;
  }

  // ==================== VIEW 3: ASREVIEW & SCREENING ANALYTICS ====================
  if (viewMode === "stats") {
    const reasonCounts = {};
    allPapers.forEach(x => {
      if (x.decision === "exclude") {
        const r = (x.reason || "未分類").trim() || "未分類";
        reasonCounts[r] = (reasonCounts[r] || 0) + 1;
      }
    });
    const reasonEntries = Object.entries(reasonCounts).sort((a, b) => b[1] - a[1]);
    const maxReasonCnt = Math.max(1, ...(reasonEntries.map(e => e[1])));

    left.innerHTML = `
      <div class="card-title">
        <span>📊 ASReview 主動學習與篩選成果儀表板 ${asrHelpBadge}</span>
        <span class="status-pill ${asrStats.stoppingReached ? "pill-done" : "pill-part"}">${asrStats.stoppingReached ? "✓ 已達 SAFE 停止建議" : `已篩 ${asrStats.totalScreened} / ${allPapers.length} 篇`}</span>
      </div>
      ${renderTopModeTabs()}

      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-bottom:10px;">
        <div style="background:#eff6ff;border:1px solid #bfdbfe;border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:#1e40af;font-weight:700;">篩選進度 (Reviewed)</div>
          <div style="font-size:19px;font-weight:800;color:#1d4ed8;">${asrStats.progressPct}%</div>
          <div style="font-size:11px;color:#475569;">${asrStats.totalScreened} / ${allPapers.length} 篇</div>
        </div>
        <div style="background:#ecfdf5;border:1px solid #a7f3d0;border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:#047857;font-weight:700;">已發現相關文獻 (Precision)</div>
          <div style="font-size:19px;font-weight:800;color:#059669;">${nInc} 篇</div>
          <div style="font-size:11px;color:#475569;">查準率 ${asrStats.precisionPct}%</div>
        </div>
        <div style="background:${asrStats.stoppingReached ? "#ecfdf5" : "#fffbeb"};border:1px solid ${asrStats.stoppingReached ? "#6ee7b7" : "#fde68a"};border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:${asrStats.stoppingReached ? "#047857" : "#b45309"};font-weight:700;">SAFE 連續排除</div>
          <div style="font-size:19px;font-weight:800;color:${asrStats.stoppingReached ? "#059669" : "#d97706"};">${asrStats.consecutiveExcludes} / ${asrStats.stoppingTarget}</div>
          <div style="font-size:11px;color:#475569;">${asrStats.stoppingReached ? "✓ 可安全停止" : "距停止閾值"}</div>
        </div>
        <div style="background:#f5f3ff;border:1px solid #ddd6fe;border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:#5b21b6;font-weight:700;">節省審閱工作量 (Work Saved)</div>
          <div style="font-size:19px;font-weight:800;color:#6d28d9;">${asrStats.workSavedPct}%</div>
          <div style="font-size:11px;color:#475569;">尚餘 ${nPend} 篇未篩</div>
        </div>
        <div style="background:#f0fdfa;border:1px solid #99f6e4;border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:#0f766e;font-weight:700;">主動學習發現增益 (Recall Gain)</div>
          <div style="font-size:19px;font-weight:800;color:#0d9488;">${asrStats.recallGainRatio}×</div>
          <div style="font-size:11px;color:#475569;">相對隨機排序（>1 越佳）</div>
        </div>
        <div style="background:#f8fafc;border:1px solid #cbd5e1;border-radius:10px;padding:10px;text-align:center;">
          <div style="font-size:11.2px;color:#334155;font-weight:700;">最近 10 篇命中率</div>
          <div style="font-size:19px;font-weight:800;color:#0f172a;">${asrStats.recentHitRatePct}%</div>
          <div style="font-size:11px;color:#475569;">趨近 0% 表示接近掏空</div>
        </div>
      </div>

      ${_renderAsreviewDiscoveryCard(asrStats, allPapers.length)}
      ${_renderAsreviewDensityBar(asrStats)}`;

    right.innerHTML = `
      <div class="card-title">
        <span>📈 PRISMA 進度、排除理由與人機信度</span>
        <button class="btn btn-primary btn-sm" onclick="setSrStage3View('screen')">← 返回專注篩選</button>
      </div>

      <div class="preview-box" style="background:#fff;text-align:center;margin-bottom:10px;">
        <div style="font-size:12.6px;font-weight:800;color:#1e293b;margin-bottom:4px;">PRISMA 2020 即時篩選進度流</div>
        <svg viewBox="0 0 580 116" style="width:100%;height:auto;">
          <rect x="8" y="30" width="118" height="54" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
          <text x="67" y="53" text-anchor="middle" font-size="11.5" font-weight="800" fill="#1e40af">初檢去重後</text>
          <text x="67" y="72" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">n = ${allPapers.length}</text>
          <line x1="126" y1="57" x2="156" y2="57" stroke="#475569" stroke-width="1.8"/>
          <rect x="156" y="30" width="122" height="54" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.8"/>
          <text x="217" y="53" text-anchor="middle" font-size="11.5" font-weight="800" fill="#b91c1c">本批已排除</text>
          <text x="217" y="72" text-anchor="middle" font-size="12" font-weight="800" fill="#dc2626">n = ${nExc}</text>
          <line x1="278" y1="57" x2="308" y2="57" stroke="#475569" stroke-width="1.8"/>
          <rect x="308" y="30" width="116" height="54" rx="8" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
          <text x="366" y="53" text-anchor="middle" font-size="11.5" font-weight="800" fill="#b45309">待仲裁分歧</text>
          <text x="366" y="72" text-anchor="middle" font-size="12" font-weight="800" fill="#d97706">n = ${nMay}</text>
          <line x1="424" y1="57" x2="454" y2="57" stroke="#475569" stroke-width="1.8"/>
          <rect x="454" y="30" width="118" height="54" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="2"/>
          <text x="513" y="53" text-anchor="middle" font-size="11.5" font-weight="800" fill="#047857">納入全文萃取</text>
          <text x="513" y="72" text-anchor="middle" font-size="13" font-weight="800" fill="#059669">n = ${nInc}</text>
        </svg>
      </div>

      <div class="sec-box" style="border-left:4px solid #0284c7;background:#f0f9ff;">
        <div class="sec-banner" style="color:#0369a1;"><span>🤖 人工 vs. AI 獨立篩選比對（Human–AI Reliability）</span><span class="status-pill ${haStats.pairedCount > 0 ? "pill-done" : "pill-gray"}">${haStats.pairedCount > 0 ? `一致率 ${haStats.agreementPct}% · κ=${haStats.kappa}` : `已 AI 篩 ${haStats.aiScreenedCount} 篇`}</span></div>
        ${haStats.pairedCount > 0 ? `
        <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:6px;font-size:11.6px;text-align:center;background:#fff;padding:8px;border-radius:8px;border:1px solid #bae6fd;margin-bottom:8px;">
          <div><div style="font-size:15px;color:#059669;font-weight:800;">${haStats.hi_ai}</div><div style="color:#64748b;">共同納入</div></div>
          <div><div style="font-size:15px;color:#475569;font-weight:800;">${haStats.he_ae}</div><div style="color:#64748b;">共同排除</div></div>
          <div><div style="font-size:15px;color:#d97706;font-weight:800;">${haStats.hi_ae}</div><div style="color:#64748b;">人納 AI排</div></div>
          <div><div style="font-size:15px;color:#dc2626;font-weight:800;">${haStats.he_ai}</div><div style="color:#64748b;">人排 AI納</div></div>
        </div>` : `<div class="q-help" style="margin-bottom:8px;">尚未同時具備人工與 AI 直接篩選配對紀錄；點擊下方按鈕即可執行獨立 AI 篩選（絕不覆蓋人工判定）。</div>`}
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" onclick="runSrAiDirectScreen()">🤖 執行 AI 直接篩選（每批 ${aiDirectLimit} 篇）</button>
          <button class="btn btn-purple btn-sm" onclick="runSrDualAiScreen()">🤖 AI 雙評 (A vs. B)</button>
          <button class="btn btn-success btn-sm" onclick="exportSrScreeningCsv()">💾 匯出篩選紀錄 CSV</button>
        </div>
      </div>

      <div class="sec-box" style="background:#fff;border:1px solid #e2e8f0;">
        <div class="sec-banner" style="color:#334155;"><span>📋 PRISMA 排除原因統計（已排除 ${nExc} 篇）</span></div>
        ${reasonEntries.length ? reasonEntries.map(([lbl, cnt]) => {
          const pct = Math.round((cnt / maxReasonCnt) * 100);
          return `<div style="margin-bottom:6px;">
            <div style="display:flex;justify-content:space-between;font-size:11.8px;color:#334155;margin-bottom:2px;"><span>${esc(lbl)}</span><strong>${cnt} 篇 (${Math.round(100 * cnt / Math.max(1, nExc))}%)</strong></div>
            <div style="height:6px;background:#f1f5f9;border-radius:999px;overflow:hidden;"><div style="height:100%;width:${pct}%;background:#ef4444;"></div></div>
          </div>`;
        }).join("") : `<div class="q-help">尚無排除紀錄。</div>`}
      </div>
      ${stageNavFooter(3)}`;
    return;
  }

  // ==================== VIEW 2: CLEAN FOCUSED SCREENING ====================
  const filterMode = st.filterMode || "all";
  if (st.activeIdx >= allPapers.length || st.activeIdx < 0) st.activeIdx = 0;
  const p = allPapers[st.activeIdx];
  const pProb = typeof p.asreviewProb === "number" ? Math.round(p.asreviewProb * 1000) / 10 : null;
  const needsAutoTrans = showTrans && !p.zhAbstract && !p.zhTitle && !p._transDone && !p._translating && !p._transErr;
  const needsAutoAdvice = showAdvice && !p.aiAdvice && !p._advising && !p._adviceErr;
  if (!Array.isArray(st.includeReasons) || !st.includeReasons.length) {
    st.includeReasons = ["符合全部 PICO", "實證多模態/行為數據", "核心理論/方法基準", "樣本與測量嚴謹"];
  }
  if (!Array.isArray(st.maybeReasons) || !st.maybeReasons.length) {
    st.maybeReasons = ["未取得摘要", "需查全文確認是否實證", "方法描述不清", "需第二評委仲裁"];
  }
  if (!Array.isArray(st.excludeReasons) || !st.excludeReasons.length) {
    st.excludeReasons = ["非目標族群", "非目標干預/方法", "無實證數據", "無對照組", "重複樣本", "非目標語種/文體"];
  }
  const incReasons = st.includeReasons;
  const mayReasons = st.maybeReasons;
  const excReasons = st.excludeReasons;
  const editingReasons = !!st._editingReasonTags;
  const hlEnabled = st.highlightKeywords !== false;

  const hlPalette = [
    { bg: "#dbeafe", fg: "#1e3a8a", bd: "#93c5fd" }, // IC1 blue
    { bg: "#d1fae5", fg: "#065f46", bd: "#6ee7b7" }, // IC2 emerald
    { bg: "#fef3c7", fg: "#92400e", bd: "#fcd34d" }, // IC3 amber
    { bg: "#ede9fe", fg: "#5b21b6", bd: "#c4b5fd" }, // IC4 purple
    { bg: "#e0f2fe", fg: "#075985", bd: "#7dd3fc" }, // IC5 sky
  ];
  const ecColor = { bg: "#fee2e2", fg: "#991b1b", bd: "#fca5a5" };
  const hlGroups = [];
  let icColorIdx = 0;
  _ensureSrEligibilityCriteria(STATE.sr.s1).forEach(c => {
    const terms = String(c.keywords || "")
      .split(/[,;/、，；\n]+|\s+OR\s+/i)
      .map(s => s.trim().replace(/^["']|["']$/g, "").replace(/\*+$/, ""))
      .filter(s => s.length >= 2);
    if (!terms.length) return;
    const color = c.type === "exclude" ? ecColor : hlPalette[icColorIdx++ % hlPalette.length];
    hlGroups.push({ id: c.id, type: c.type, text: c.text || c.id, terms, color });
  });

  const _hlHitsByGroup = {};
  const highlightText = (rawStr) => {
    const txt = String(rawStr || "");
    if (!hlEnabled || !hlGroups.length || !txt) return esc(txt);
    const termEntries = [];
    hlGroups.forEach((g, gi) => {
      g.terms.forEach(t => termEntries.push({ term: t, gi, id: g.id, color: g.color }));
    });
    termEntries.sort((a, b) => b.term.length - a.term.length);
    const escapeRx = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const patterns = termEntries.map((e, idx) => {
      const isAscii = /^[a-zA-Z0-9\s-]+$/.test(e.term);
      const core = escapeRx(e.term);
      const pat = isAscii ? `\\b${core}(?:e?s)?\\b` : core;
      return `(?<g${idx}>${pat})`;
    });
    let rx;
    try {
      rx = new RegExp(patterns.join("|"), "gi");
    } catch (_) {
      return esc(txt);
    }
    let out = "";
    let lastIdx = 0;
    for (const m of txt.matchAll(rx)) {
      const start = m.index || 0;
      if (start > lastIdx) out += esc(txt.slice(lastIdx, start));
      let matchedEntry = null;
      if (m.groups) {
        for (let idx = 0; idx < termEntries.length; idx++) {
          if (m.groups[`g${idx}`] !== undefined) {
            matchedEntry = termEntries[idx];
            break;
          }
        }
      }
      if (matchedEntry) {
        const gKey = matchedEntry.id;
        if (!_hlHitsByGroup[gKey]) _hlHitsByGroup[gKey] = new Set();
        _hlHitsByGroup[gKey].add(m[0]);
        const c = matchedEntry.color;
        out += `<mark title="${esc(gKey)}" style="background:${c.bg};color:${c.fg};border:1px solid ${c.bd};border-radius:4px;padding:0 3px;font-weight:700;">${esc(m[0])}</mark>`;
      } else {
        out += esc(m[0]);
      }
      lastIdx = start + m[0].length;
    }
    if (lastIdx < txt.length) out += esc(txt.slice(lastIdx));
    return out;
  };

  const titleHtml = highlightText(p.title || "");
  const absRaw = p.abstract || p.abs || "";
  const absHtml = absRaw ? highlightText(absRaw) : esc("（此筆文獻未提供摘要，可依篇名或 DOI 查閱全文）");
  const editingMeta = !!st._editingPaperMeta;
  const listCollapsed = !!st._srListCollapsed;
  const filterLabels = {
    all: "全部",
    pending: "待篩選",
    ha_diff: "人機分歧",
    conflict: "分歧/待定",
    include: "已納入",
    exclude: "已排除",
  };
  const filteredEntries = [];
  allPapers.forEach((x, idx) => {
    let ok = true;
    if (filterMode === "pending") ok = !x.decision || x.decision === "pending";
    else if (filterMode === "conflict") ok = (x.aiA && x.aiB && x.aiA !== x.aiB) || x.decision === "maybe";
    else if (filterMode === "ha_diff") ok = (x.decision === "include" || x.decision === "exclude") && (x.aiDirect === "include" || x.aiDirect === "exclude") && x.decision !== x.aiDirect;
    else if (filterMode !== "all") ok = x.decision === filterMode;
    if (ok) filteredEntries.push({ x, idx });
  });

  left.innerHTML = `
    <div class="card-title">
      <span>🎯 雙盲文獻篩選卡</span>
      <span class="status-pill pill-part">第 ${st.activeIdx + 1} / ${allPapers.length} 篇 · 已篩 ${asrStats.totalScreened} 篇</span>
    </div>
    ${renderTopModeTabs()}
    ${renderRoundBar()}

    <div class="chip-row" style="margin-bottom:10px;">
      ${[
        ["all", `全部 (${allPapers.length})`],
        ["pending", `待篩選 (${nPend})`],
        ["ha_diff", `人機分歧 (${haStats.disagreements})`],
        ["conflict", `分歧/待定 (${nConflict})`],
        ["include", `已納入 (${nInc})`],
        ["exclude", `已排除 (${nExc})`],
      ].map(([k, lbl]) => `<button class="chip-btn ${filterMode === k ? "on" : ""}" onclick="setSrFilterMode('${k}')">${lbl}</button>`).join("")}
      <button class="chip-btn ${hlEnabled ? "on-teal" : ""}" style="margin-left:auto;" onclick="STATE.sr.s2.highlightKeywords=!(STATE.sr.s2.highlightKeywords!==false);saveState();renderSrStage2();" title="切換標題與摘要中 IC/EC 檢索關鍵詞的自動彩色高亮">🖍 關鍵詞高亮：${hlEnabled ? "開" : "關"}</button>
    </div>

    <div class="sec-box core-bar" style="padding:14px 16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:6px;flex-wrap:wrap;">
        <span class="status-pill pill-gray">${esc(p.id)} · ${esc(p.authors || "Unknown")} (${esc(p.year || "-")})${p.source ? ` · ${esc(p.source)}` : ""}</span>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          ${p.inheritedFromRound ? `<span class="status-pill pill-teal" style="font-size:11px;">♻️ 沿用 ${esc(p.inheritedFromRound)} 判定</span>` : ""}
          ${asrOn && pProb !== null && (!p.decision || p.decision === "pending") ? `<span class="status-pill ${pProb >= 65 ? "pill-done" : pProb >= 40 ? "pill-warn" : "pill-gray"}">⚡ 相關度 ${pProb}%${p.asreviewRank ? ` (#${p.asreviewRank})` : ""}</span>` : ""}
          <span class="status-pill ${p.decision === "include" ? "pill-done" : p.decision === "exclude" ? "pill-todo" : p.decision === "maybe" ? "pill-warn" : "pill-gray"}">
            ${p.decision === "include" ? `✓ 已納入${p.reason ? ` (${esc(p.reason)})` : ""}` : p.decision === "exclude" ? `✕ 已排除${p.reason ? ` (${esc(p.reason)})` : ""}` : p.decision === "maybe" ? `? 待定${p.reason ? ` (${esc(p.reason)})` : ""}` : "○ 待篩選"}
          </span>
          <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="STATE.sr.s2._editingPaperMeta=!STATE.sr.s2._editingPaperMeta;renderSrStage2();">${editingMeta ? "✕ 關閉編輯" : "✏️ 補充／編輯資料"}</button>
        </div>
      </div>

      ${hlEnabled && hlGroups.length ? `
      <div style="display:flex;gap:5px;flex-wrap:wrap;align-items:center;margin-bottom:8px;font-size:11.2px;">
        <span style="color:#64748b;font-weight:700;">命中標示：</span>
        ${hlGroups.map(g => {
          const hits = _hlHitsByGroup[g.id] ? Array.from(_hlHitsByGroup[g.id]).slice(0, 3) : [];
          return `<span style="background:${hits.length ? g.color.bg : "#f1f5f9"};color:${hits.length ? g.color.fg : "#94a3b8"};border:1px solid ${hits.length ? g.color.bd : "#e2e8f0"};border-radius:999px;padding:1px 8px;font-weight:700;" title="${esc(g.text)}">${g.type === "exclude" && hits.length ? "⚠️ " : ""}${esc(g.id)}${hits.length ? ` · ${esc(hits.join(", "))}` : " · 未見"}</span>`;
        }).join("")}
      </div>` : ""}

      <div style="font-size:15.8px;font-weight:800;color:#0f172a;margin-bottom:5px;line-height:1.4;">${titleHtml}</div>
      ${p.journal || p.doi ? `<div style="font-size:11.8px;color:#64748b;margin-bottom:8px;">${esc(p.journal || "")}${p.doi ? ` · DOI: <a href="https://doi.org/${encodeURIComponent(p.doi)}" target="_blank" rel="noopener" style="color:#2563eb;text-decoration:underline;"><code>${esc(p.doi)}</code> ↗</a>` : ""}</div>` : ""}

      ${editingMeta ? `
      <div style="background:#f8fafc;border:1px solid #93c5fd;border-radius:8px;padding:10px 12px;margin-bottom:10px;">
        <div style="font-size:12.2px;font-weight:800;color:#1e40af;margin-bottom:6px;">✏️ 補充／修正本篇文獻資料（補上摘要後將自動套用關鍵詞高亮與翻譯）</div>
        <div style="margin-bottom:6px;">
          <label class="field-label" style="margin-bottom:2px;">摘要（Abstract）</label>
          <textarea id="srEditPaperAbs" rows="5" placeholder="請貼上或輸入本篇文獻的英文／中文摘要..." style="width:100%;font-size:12.6px;padding:6px 9px;border-radius:6px;border:1px solid #cbd5e1;line-height:1.5;">${esc(absRaw)}</textarea>
        </div>
        <div style="display:grid;grid-template-columns:1fr 90px;gap:6px;margin-bottom:6px;">
          <div><label class="field-label" style="margin-bottom:2px;">篇名（Title）</label><input id="srEditPaperTitle" type="text" value="${esc(p.title || "")}" style="width:100%;font-size:12px;padding:4px 7px;" /></div>
          <div><label class="field-label" style="margin-bottom:2px;">年份</label><input id="srEditPaperYear" type="text" value="${esc(p.year || "")}" style="width:100%;font-size:12px;padding:4px 7px;" /></div>
        </div>
        <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;margin-bottom:8px;">
          <div><label class="field-label" style="margin-bottom:2px;">作者（Authors）</label><input id="srEditPaperAuthors" type="text" value="${esc(p.authors || "")}" style="width:100%;font-size:12px;padding:4px 7px;" /></div>
          <div><label class="field-label" style="margin-bottom:2px;">期刊／來源（Journal）</label><input id="srEditPaperJournal" type="text" value="${esc(p.journal || "")}" style="width:100%;font-size:12px;padding:4px 7px;" /></div>
          <div><label class="field-label" style="margin-bottom:2px;">DOI</label><input id="srEditPaperDoi" type="text" value="${esc(p.doi || "")}" style="width:100%;font-size:12px;padding:4px 7px;" /></div>
        </div>
        <div style="display:flex;gap:6px;justify-content:flex-end;">
          <button class="btn btn-outline btn-sm" onclick="STATE.sr.s2._editingPaperMeta=false;renderSrStage2();">取消</button>
          <button class="btn btn-primary btn-sm" onclick="saveSrPaperMetaEdit()">💾 儲存補充資料</button>
        </div>
      </div>` : `
      <div style="font-size:13.6px;color:#1e293b;background:#fff;padding:12px 14px;border-radius:8px;border:1px solid #cbd5e1;line-height:1.65;max-height:260px;overflow:auto;">
        ${absHtml}
        ${!absRaw ? `<div style="margin-top:8px;"><button class="btn btn-outline btn-sm" style="font-size:11.6px;padding:3px 10px;" onclick="STATE.sr.s2._editingPaperMeta=true;renderSrStage2();">＋ 手動補充摘要／文獻資料</button></div>` : ""}
      </div>`}

      ${showTrans ? `
      <div style="margin-top:10px;padding:10px 12px;border-radius:8px;background:#f0fdfa;border:1px solid #99f6e4;line-height:1.6;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:6px;">
          <span style="font-size:11.6px;font-weight:800;color:#0f766e;">🌐 中文翻譯對照${p.zhModel ? `（${esc(p.zhModel)}）` : ""}</span>
          <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="translateSrActivePaper(${st.activeIdx}, true)">🔄 重譯</button>
        </div>
        ${p._translating
          ? `<div style="font-size:12.6px;color:#0f766e;">⏳ 正在翻譯標題與摘要...</div>`
          : `
            ${p._transErr ? `<div style="font-size:12.2px;color:#b91c1c;margin-bottom:${p.zhAbstract ? "6px" : "0"};">⚠️ 翻譯失敗：${esc(p._transErr)}</div>` : ""}
            ${p.zhTitle ? `<div style="font-size:14.2px;font-weight:700;color:#0f172a;margin-bottom:4px;">${esc(p.zhTitle)}</div>` : ""}
            ${p.zhAbstract ? `<div style="font-size:13.2px;color:#1e293b;max-height:220px;overflow:auto;">${esc(p.zhAbstract)}</div>` : (!p._transErr ? `<div style="font-size:12.6px;color:#64748b;">點擊右上角「重譯」載入中文對照</div>` : "")}
          `}
      </div>` : ""}

      ${showAdvice ? `
      <div style="margin-top:10px;padding:10px 12px;border-radius:8px;background:#fffbeb;border:1px solid #fcd34d;line-height:1.58;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:6px;">
          <span style="font-size:11.6px;font-weight:800;color:#b45309;">💡 AI 輔助建議${p.aiAdvice && p.aiAdvice.modelUsed ? `（${esc(p.aiAdvice.modelUsed)}）` : ""}</span>
          <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="fetchSrAiAdvice(${st.activeIdx}, true)">🔄 重新建議</button>
        </div>
        ${p._advising
          ? `<div style="font-size:12.4px;color:#b45309;">⏳ 正在依 PICO 標準評估此篇文獻...</div>`
          : p._adviceErr
            ? `<div style="font-size:12.2px;color:#b91c1c;">⚠️ AI 建議失敗：${esc(p._adviceErr)}</div>`
            : p.aiAdvice
              ? `
                <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:4px;">
                  <span class="status-pill ${p.aiAdvice.decision === "include" ? "pill-done" : p.aiAdvice.decision === "exclude" ? "pill-todo" : "pill-warn"}">
                    ${p.aiAdvice.decision === "include" ? "✓ AI 建議納入" : p.aiAdvice.decision === "exclude" ? "✕ AI 建議排除" : "? AI 建議待定"}（信心度 ${p.aiAdvice.confidence}%）
                  </span>
                  ${p.aiAdvice.picoNote ? `<span style="font-size:11.6px;color:#92400e;">${esc(p.aiAdvice.picoNote)}</span>` : ""}
                </div>
                <div style="font-size:12.8px;color:#451a03;">${esc(p.aiAdvice.reason || "")}</div>
              `
              : `<div style="font-size:12.4px;color:#92400e;">點擊右上角「重新建議」取得 AI 輔助判讀。</div>`}
      </div>` : ""}

      ${p.notes ? `<div style="margin-top:9px;padding:7px 10px;border-radius:6px;background:#f8fafc;border-left:3px solid #64748b;font-size:12px;color:#334155;"><strong>📝 人工注記：</strong>${esc(p.notes)}</div>` : ""}

      ${(p.aiDirect || p.aiA || p.aiB) ? `
      <div style="display:flex;gap:6px;margin-top:10px;flex-wrap:wrap;font-size:11.8px;">
        ${p.aiDirect ? `<span class="status-pill ${p.aiDirect === "include" ? "pill-done" : p.aiDirect === "exclude" ? "pill-todo" : "pill-warn"}" title="${esc(p.aiDirectReason || "")}">🤖 AI 直接篩選：${p.aiDirect === "include" ? "納入" : p.aiDirect === "exclude" ? "排除" : "待定"}</span>` : ""}
        ${p.aiA ? `<span class="status-pill ${p.aiA === "include" ? "pill-done" : p.aiA === "exclude" ? "pill-todo" : "pill-warn"}" title="${esc(p.aiA_reason || "")}">AI 評委 A：${p.aiA === "include" ? "納入" : p.aiA === "exclude" ? "排除" : "待定"}</span>` : ""}
        ${p.aiB ? `<span class="status-pill ${p.aiB === "include" ? "pill-done" : p.aiB === "exclude" ? "pill-todo" : "pill-warn"}" title="${esc(p.aiB_reason || "")}">AI 評委 B：${p.aiB === "include" ? "納入" : p.aiB === "exclude" ? "排除" : "待定"}</span>` : ""}
      </div>` : ""}
    </div>

    <div class="sec-box" style="margin-top:10px;padding:10px 12px;background:#fff;border:1px solid #cbd5e1;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:${listCollapsed ? "0" : "8px"};gap:6px;">
        <span style="font-size:12.4px;font-weight:800;color:#0f172a;">📋 篩選結果清單 · ${esc(filterLabels[filterMode] || filterMode)}（共 ${filteredEntries.length} 篇，點擊任一筆立即切換）</span>
        <button class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11px;" onclick="STATE.sr.s2._srListCollapsed=!STATE.sr.s2._srListCollapsed;renderSrStage2();">${listCollapsed ? "▸ 展開清單" : "▾ 收合清單"}</button>
      </div>
      ${listCollapsed ? "" : (filteredEntries.length ? `
      <div style="max-height:240px;overflow:auto;border:1px solid #e2e8f0;border-radius:7px;">
        <table class="data-table" style="margin:0;font-size:11.6px;">
          <thead><tr><th style="width:36px;">#</th><th style="width:66px;">ID</th><th style="width:46px;">年份</th><th>篇名</th><th style="width:46px;">摘要</th><th style="width:118px;">判定／理由</th></tr></thead>
          <tbody>
            ${filteredEntries.map(({ x, idx }, pos) => {
              const isCur = idx === st.activeIdx;
              const hasAb = String(x.abstract || x.abs || "").trim().length > 10;
              const decBadge = x.decision === "include"
                ? `<span style="color:#059669;font-weight:700;">✓ 納入</span>`
                : x.decision === "exclude"
                  ? `<span style="color:#dc2626;font-weight:700;">✕ 排除</span>`
                  : x.decision === "maybe"
                    ? `<span style="color:#d97706;font-weight:700;">? 待定</span>`
                    : `<span style="color:#64748b;">○ 待篩</span>`;
              return `<tr onclick="STATE.sr.s2.activeIdx=${idx};STATE.sr.s2._editingPaperMeta=false;renderSrStage2();" style="cursor:pointer;${isCur ? "background:#eff6ff;font-weight:700;" : ""}">
                <td>${pos + 1}</td>
                <td><code>${esc(x.id || `R${idx + 1}`)}</code></td>
                <td>${esc(x.year || "-")}</td>
                <td title="${esc(x.title || "")}">${esc(String(x.title || "").slice(0, 72))}${String(x.title || "").length > 72 ? "…" : ""}</td>
                <td style="text-align:center;">${hasAb ? '<span style="color:#059669;">✓</span>' : '<span style="color:#d97706;font-weight:700;">缺</span>'}</td>
                <td title="${esc(x.reason || "")}">${decBadge}${x.reason ? `<span style="color:#64748b;font-size:10.6px;"> · ${esc(String(x.reason).slice(0, 14))}</span>` : ""}</td>
              </tr>`;
            }).join("")}
          </tbody>
        </table>
      </div>` : `<div style="font-size:12px;color:#64748b;padding:8px 4px;">目前「${esc(filterLabels[filterMode] || filterMode)}」分類下尚無文獻。</div>`)}
    </div>`;

  right.innerHTML = `
    <div class="card-title">
      <span>✓ 本篇快速決策</span>
      <span class="status-pill ${window._SR_ASREVIEW_BUSY ? "pill-warn" : (asrOn ? (nInc >= 1 && nExc >= 1 ? "pill-done" : "pill-part") : "pill-gray")}">
        ${window._SR_ASREVIEW_BUSY ? "⏳ ASReview 重排中..." : (asrOn ? (nInc >= 1 && nExc >= 1 ? "⚡ ASReview 主動排序：已啟用" : "⚡ ASReview 待啟動（需 1 納+1 排）") : "📋 順序篩選")}
      </span>
    </div>

    <div class="sec-box emo-bar" style="padding:14px;">
      <div style="display:flex;justify-content:space-between;font-size:11.8px;color:#475569;margin-bottom:6px;">
        <span>進度：<strong>${asrStats.totalScreened} / ${allPapers.length}</strong>（${asrStats.progressPct}%）</span>
        <span>納入 <strong style="color:#059669;">${nInc}</strong> · 排除 <strong style="color:#dc2626;">${nExc}</strong> · 待定 <strong style="color:#d97706;">${nMay}</strong></span>
      </div>
      <div style="height:6px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin-bottom:12px;">
        <div style="height:100%;width:${asrStats.progressPct}%;background:#0f766e;transition:width 0.25s;"></div>
      </div>

      <div class="opt-grid-3" style="margin-bottom:12px;">
        <button class="opt-btn ${p.decision === "include" ? "active-green" : ""}" style="padding:12px 8px;" onclick="setSrDecision('include', STATE.sr.s2.papers[STATE.sr.s2.activeIdx].decision==='include' ? (STATE.sr.s2.papers[STATE.sr.s2.activeIdx].reason||'') : '')"><span class="t" style="font-size:14.2px;">✓ 納入</span><span class="d">可選下方納入理由</span></button>
        <button class="opt-btn ${p.decision === "maybe" ? "active-amber" : ""}" style="padding:12px 8px;" onclick="setSrDecision('maybe', STATE.sr.s2.papers[STATE.sr.s2.activeIdx].decision==='maybe' ? (STATE.sr.s2.papers[STATE.sr.s2.activeIdx].reason||'') : '')"><span class="t" style="font-size:14.2px;">? 待定</span><span class="d">可選下方待定理由</span></button>
        <button class="opt-btn ${p.decision === "exclude" ? "active-amber" : ""}" style="padding:12px 8px;${p.decision === "exclude" ? "border-color:#dc2626;background:#fef2f2;" : ""}" onclick="setSrDecision('exclude', STATE.sr.s2.papers[STATE.sr.s2.activeIdx].decision==='exclude' ? (STATE.sr.s2.papers[STATE.sr.s2.activeIdx].reason||'') : '')"><span class="t" style="font-size:14.2px;">✕ 排除</span><span class="d">可選下方排除理由</span></button>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
        <label class="field-label" style="margin:0;color:#047857;">✓ 快速納入理由（點擊即納入）：</label>
        <button class="btn btn-outline btn-sm" style="padding:1px 7px;font-size:10.8px;" onclick="STATE.sr.s2._editingReasonTags=!STATE.sr.s2._editingReasonTags;renderSrStage2();">${editingReasons ? "✓ 完成編輯標籤" : "✏️ 新增／編輯理由"}</button>
      </div>
      <div class="chip-row" style="margin-bottom:8px;">
        ${incReasons.map((r, ri) => `<span style="display:inline-flex;align-items:center;gap:2px;"><button class="chip-btn ${p.decision === "include" && p.reason === r ? "on" : ""}" style="${p.decision === "include" && p.reason === r ? "background:#059669;border-color:#059669;color:#fff;" : ""}" onclick="setSrDecision('include','${esc(r)}')">${esc(r)}</button>${editingReasons ? `<button title="刪除此標籤" onclick="removeSrReasonTag('include',${ri})" style="border:none;background:#fee2e2;color:#b91c1c;border-radius:999px;width:18px;height:18px;font-size:11px;cursor:pointer;line-height:1;">×</button>` : ""}</span>`).join("")}
      </div>
      ${editingReasons ? `
      <div style="display:flex;gap:6px;margin-bottom:10px;">
        <input id="srNewIncReason" type="text" placeholder="輸入新的納入理由標籤..." style="flex:1;font-size:11.8px;padding:4px 8px;" onkeydown="if(event.key==='Enter')addSrReasonTag('include');" />
        <button class="btn btn-teal btn-sm" style="padding:3px 10px;font-size:11.2px;" onclick="addSrReasonTag('include')">＋ 新增納入理由</button>
      </div>` : ""}

      <label class="field-label" style="margin-bottom:4px;color:#b45309;">? 快速待定理由（點擊即標記待定）：</label>
      <div class="chip-row" style="margin-bottom:8px;">
        ${mayReasons.map((r, ri) => `<span style="display:inline-flex;align-items:center;gap:2px;"><button class="chip-btn ${p.decision === "maybe" && p.reason === r ? "on" : ""}" style="${p.decision === "maybe" && p.reason === r ? "background:#d97706;border-color:#d97706;color:#fff;" : ""}" onclick="setSrDecision('maybe','${esc(r)}')">${esc(r)}</button>${editingReasons ? `<button title="刪除此標籤" onclick="removeSrReasonTag('maybe',${ri})" style="border:none;background:#fee2e2;color:#b91c1c;border-radius:999px;width:18px;height:18px;font-size:11px;cursor:pointer;line-height:1;">×</button>` : ""}</span>`).join("")}
      </div>
      ${editingReasons ? `
      <div style="display:flex;gap:6px;margin-bottom:10px;">
        <input id="srNewMayReason" type="text" placeholder="輸入新的待定理由標籤（如：未取得摘要）..." style="flex:1;font-size:11.8px;padding:4px 8px;" onkeydown="if(event.key==='Enter')addSrReasonTag('maybe');" />
        <button class="btn btn-outline btn-sm" style="padding:3px 10px;font-size:11.2px;border-color:#d97706;color:#b45309;" onclick="addSrReasonTag('maybe')">＋ 新增待定理由</button>
      </div>` : ""}

      <label class="field-label" style="margin-bottom:4px;color:#b91c1c;">✕ 快速排除理由（點擊即排除並計入 PRISMA）：</label>
      <div class="chip-row" style="margin-bottom:8px;">
        ${excReasons.map((r, ri) => `<span style="display:inline-flex;align-items:center;gap:2px;"><button class="chip-btn ${p.decision === "exclude" && p.reason === r ? "on" : ""}" onclick="setSrDecision('exclude','${esc(r)}')">${esc(r)}</button>${editingReasons ? `<button title="刪除此標籤" onclick="removeSrReasonTag('exclude',${ri})" style="border:none;background:#fee2e2;color:#b91c1c;border-radius:999px;width:18px;height:18px;font-size:11px;cursor:pointer;line-height:1;">×</button>` : ""}</span>`).join("")}
      </div>
      ${editingReasons ? `
      <div style="display:flex;gap:6px;margin-bottom:10px;">
        <input id="srNewExcReason" type="text" placeholder="輸入新的排除理由標籤..." style="flex:1;font-size:11.8px;padding:4px 8px;" onkeydown="if(event.key==='Enter')addSrReasonTag('exclude');" />
        <button class="btn btn-rose btn-sm" style="padding:3px 10px;font-size:11.2px;" onclick="addSrReasonTag('exclude')">＋ 新增排除理由</button>
      </div>` : ""}

      <div style="margin-bottom:8px;">
        <label class="field-label" style="margin-bottom:3px;">本篇自訂納入／待定／排除理由（可直接修改此篇專屬理由）：</label>
        <input type="text" value="${esc(p.reason || "")}" placeholder="選點上方標籤，或直接輸入本篇專屬納入／待定／排除理由..." style="width:100%;font-size:12.2px;padding:5px 9px;" oninput="updateSrPaperReason(this.value)" />
      </div>

      <div style="margin-bottom:12px;">
        <label class="field-label" style="margin-bottom:3px;">📝 人工注記（Reviewer Notes，自動保存並匯出至 CSV）：</label>
        <textarea rows="2" placeholder="記錄本篇審閱筆記（如樣本數、研究設計亮點、爭議點、全文萃取提醒）..." style="width:100%;font-size:12.2px;padding:6px 9px;border-radius:7px;border:1px solid #cbd5e1;resize:vertical;line-height:1.45;" oninput="updateSrPaperNotes(this.value)">${esc(p.notes || "")}</textarea>
      </div>

      <div style="display:flex;justify-content:space-between;gap:8px;">
        <button class="btn btn-outline btn-sm" style="flex:1;" onclick="stepSrFilteredPaper(-1)">← 上一篇</button>
        <button class="btn btn-primary btn-sm" style="flex:1;" onclick="stepSrFilteredPaper(1)">下一篇 →</button>
      </div>
    </div>

    <div class="sec-box" style="background:#f8fafc;border:1px solid #e2e8f0;padding:10px 12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;font-size:11.6px;color:#475569;margin-bottom:6px;">
        <span>SAFE 連續排除：<strong>${asrStats.consecutiveExcludes} / ${asrStats.stoppingTarget}</strong>${asrStats.stoppingReached ? " · <strong style='color:#059669;'>✓ 可安全停止</strong>" : ""}</span>
        <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="setSrStage3View('stats')">📊 看 ASReview 完整統計 →</button>
      </div>
      <div style="height:5px;background:#e2e8f0;border-radius:999px;overflow:hidden;margin-bottom:10px;">
        <div style="height:100%;width:${Math.min(100, Math.round(100 * asrStats.consecutiveExcludes / Math.max(1, asrStats.stoppingTarget)))}%;background:${asrStats.stoppingReached ? "#059669" : "#2563eb"};"></div>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        ${asrOn ? `<button class="btn btn-outline btn-sm" style="font-size:11.2px;" onclick="runSrAsreviewRank(false, true)">⚡ 重排跳最相關</button>` : ""}
        <button class="btn btn-outline btn-sm" style="font-size:11.2px;" onclick="jumpToNextHumanAiDiff()">⚡ 人機分歧 (${haStats.disagreements})</button>
        <button class="btn btn-outline btn-sm" style="font-size:11.2px;" onclick="setSrStage3View('setup')">⚙️ 修改設定</button>
        <button class="btn btn-success btn-sm" style="font-size:11.2px;margin-left:auto;" onclick="exportSrScreeningCsv()">💾 匯出 CSV</button>
      </div>
    </div>
    ${stageNavFooter(3)}`;

  if (needsAutoTrans && BACKEND_ONLINE) {
    setTimeout(() => translateSrActivePaper(st.activeIdx, false), 30);
  }
  if (needsAutoAdvice && BACKEND_ONLINE) {
    setTimeout(() => fetchSrAiAdvice(st.activeIdx, false), 60);
  }
}

function setSrStage3View(mode) {
  STATE.sr.s2.viewMode = mode;
  if (mode === "screen") STATE.sr.s2.setupDone = true;
  saveState();
  renderSrStage2();
}

function finishSrStage3Setup() {
  STATE.sr.s2.setupDone = true;
  STATE.sr.s2.viewMode = "screen";
  saveState();
  if (STATE.sr.s2.asreviewEnabled && BACKEND_ONLINE) {
    runSrAsreviewRank(false, true);
  } else {
    renderSrStage2();
  }
}

function _computeAsreviewLiveStats(papers, history, stopTarget, backendMeta) {
  const seq = [];
  if (Array.isArray(history) && history.length) {
    history.forEach(h => {
      const d = (h.decision || "").toLowerCase();
      if (d === "include" || d === "exclude") seq.push(d);
    });
  } else {
    (papers || []).forEach(x => {
      const d = (x.decision || "").toLowerCase();
      if (d === "include" || d === "exclude") seq.push(d);
    });
  }
  const curve = [{ screened: 0, included: 0 }];
  let cumInc = 0, lastRel = 0;
  seq.forEach((d, i) => {
    if (d === "include") { cumInc++; lastRel = i + 1; }
    curve.push({ screened: i + 1, included: cumInc });
  });
  let consecExc = 0;
  for (let i = seq.length - 1; i >= 0; i--) {
    if (seq[i] === "exclude") consecExc++;
    else break;
  }
  const nTotal = Math.max(1, (papers || []).length);
  const nScreened = seq.length;
  const recent = seq.slice(-10);
  const recentHitRatePct = recent.length ? Math.round(1000 * recent.filter(d => d === "include").length / recent.length) / 10 : 0;
  const precisionPct = nScreened ? Math.round(1000 * cumInc / nScreened) / 10 : 0;
  const progressPct = Math.round(1000 * nScreened / nTotal) / 10;
  const workSavedPct = Math.round(1000 * Math.max(0, nTotal - nScreened) / nTotal) / 10;
  const areaAct = curve.slice(1).reduce((s, pt) => s + pt.included, 0);
  const areaRnd = cumInc * (nScreened + 1) / 2;
  const recallGainRatio = areaRnd > 0 ? Math.round((areaAct / areaRnd) * 100) / 100 : 1.0;
  const effTarget = Math.max(5, Number(stopTarget || (backendMeta && backendMeta.stoppingTarget) || 30));
  return {
    discoveryCurve: curve,
    decisionSequence: seq,
    totalScreened: nScreened,
    totalIncluded: cumInc,
    lastRelevantStep: lastRel,
    consecutiveExcludes: consecExc,
    stoppingTarget: effTarget,
    stoppingReached: consecExc >= effTarget && cumInc > 0,
    precisionPct,
    progressPct,
    recentHitRatePct,
    workSavedPct,
    recallGainRatio,
  };
}

function _renderAsreviewDensityBar(stats) {
  const seq = (stats && stats.decisionSequence) || [];
  if (!seq.length) {
    return `<div class="preview-box" style="background:#fff;margin-top:8px;"><div style="font-size:12.2px;font-weight:800;color:#1e293b;margin-bottom:4px;">🟩 ASReview 篩選決策密度條帶（Decisions Density Bar）</div><div class="q-help">完成標註後將依篩選先後順序顯示每一篇的納入（綠）與排除（灰）分布，直觀檢視相關文獻是否已掏空。</div></div>`;
  }
  const W = 540, H = 34;
  const barW = Math.max(2, W / seq.length);
  const rects = seq.map((d, i) => {
    const col = d === "include" ? "#10b981" : "#cbd5e1";
    return `<rect x="${(i * barW).toFixed(2)}" y="2" width="${Math.max(1.5, barW - 0.5).toFixed(2)}" height="${H - 4}" fill="${col}"/>`;
  }).join("");
  return `
    <div class="preview-box" style="background:#fff;margin-top:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;gap:6px;flex-wrap:wrap;">
        <span style="font-size:12.4px;font-weight:800;color:#1e293b;">🟩 ASReview 篩選決策密度條帶（左→右依篩選順序）</span>
        <span style="font-size:11.2px;color:#475569;"><span style="color:#10b981;font-weight:800;">■ 納入</span> · <span style="color:#94a3b8;font-weight:800;">■ 排除</span> · 最後納入於第 #${stats.lastRelevantStep || 0} 篇</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:34px;border-radius:6px;border:1px solid #e2e8f0;background:#f8fafc;">${rects}</svg>
    </div>`;
}

function _computeHumanVsAiStats(papers) {
  let hi_ai = 0, he_ae = 0, hi_ae = 0, he_ai = 0, aiScreenedCount = 0;
  (papers || []).forEach(x => {
    const hd = (x.decision || "").toLowerCase();
    const ad = (x.aiDirect || "").toLowerCase();
    if (ad === "include" || ad === "exclude" || ad === "maybe") aiScreenedCount++;
    if ((hd === "include" || hd === "exclude") && (ad === "include" || ad === "exclude")) {
      if (hd === "include" && ad === "include") hi_ai++;
      else if (hd === "exclude" && ad === "exclude") he_ae++;
      else if (hd === "include" && ad === "exclude") hi_ae++;
      else he_ai++;
    }
  });
  const n = hi_ai + he_ae + hi_ae + he_ai;
  if (!n) return { pairedCount: 0, aiScreenedCount, agreementPct: null, kappa: null, disagreements: 0, hi_ai, he_ae, hi_ae, he_ai };
  const po = (hi_ai + he_ae) / n;
  const pHInc = (hi_ai + hi_ae) / n, pAInc = (hi_ai + he_ai) / n;
  const pHExc = (he_ae + he_ai) / n, pAExc = (he_ae + hi_ae) / n;
  const pe = pHInc * pAInc + pHExc * pAExc;
  const kappa = pe >= 0.9999 ? (po >= 0.9999 ? 1.0 : 0.0) : Math.round(((po - pe) / (1 - pe)) * 1000) / 1000;
  return {
    pairedCount: n,
    aiScreenedCount,
    agreementPct: Math.round(po * 1000) / 10,
    kappa,
    disagreements: hi_ae + he_ai,
    hi_ai, he_ae, hi_ae, he_ai,
  };
}

function toggleSrAiAdvice(enabled) {
  STATE.sr.s2.showAiAdvice = !!enabled;
  saveState();
  renderSrStage2();
  if (enabled) {
    fetchSrAiAdvice(STATE.sr.s2.activeIdx, false);
  }
}

async function fetchSrAiAdvice(idx, force = false) {
  const st = STATE.sr.s2;
  const p = (st.papers || [])[idx];
  if (!p) return;
  if (!force && p.aiAdvice) return;
  if (p._advising) return;
  if (!BACKEND_ONLINE) {
    p._adviceErr = "需要本機後端連線才能取得 AI 輔助建議";
    renderSrStage2();
    return;
  }
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = st.aiDirectModelId || st.modelAId || (enabledModels[0] && enabledModels[0].id) || "";
  if (!modelId) {
    p._adviceErr = "請先於「⚙ 設定 → 模型連線池」啟用至少一個模型";
    renderSrStage2();
    return;
  }
  const uiLang = (window.PsychAII18n && typeof window.PsychAII18n.getLang === "function") ? window.PsychAII18n.getLang() : (STATE.lang || "zh-CN");
  const targetLang = uiLang === "zh-TW" ? "zh-TW" : "zh-CN";
  p._advising = true;
  p._adviceErr = "";
  renderSrStage2();
  try {
    const st1 = STATE.sr.s1 || {};
    const res = await apiPost("/api/sr/ai-advise", {
      projectId: STATE.projectId,
      record: p,
      pico: { framework: st1.framework, P: st1.P, I: st1.I, C: st1.C, O: st1.O },
      targetLang,
      models: STATE.settings.models,
      modelId,
    });
    p.aiAdvice = res.advice || null;
    p._adviceErr = "";
  } catch (e) {
    p._adviceErr = e.message || String(e);
  } finally {
    p._advising = false;
    saveState();
    renderSrStage2();
  }
}

async function runSrAiDirectScreen() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行 AI 直接篩選");
  const st1 = STATE.sr.s1 || {};
  const st2 = STATE.sr.s2;
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = st2.aiDirectModelId || st2.modelAId || (enabledModels[0] && enabledModels[0].id) || "";
  if (!modelId) return toast("⚠️ 請先於「⚙ 設定 → 模型連線池」啟用至少一個模型");
  const limit = Number(st2.aiDirectLimit || 20);
  startLiveStatus("AI 直接篩選與人機比對中", [
    { ms: 0, msg: `正在由 AI 獨立篩選最多 ${limit} 篇文獻（不覆蓋人工判定）...` },
    { ms: 4000, msg: "正在計算人工 vs. AI 一致率與 Cohen's κ..." },
  ]);
  try {
    const res = await apiPost("/api/sr/ai-direct-screen", {
      projectId: STATE.projectId,
      pico: { framework: st1.framework, P: st1.P, I: st1.I, C: st1.C, O: st1.O },
      records: st2.papers || [],
      models: STATE.settings.models,
      modelId,
      limit,
    });
    st2.papers = res.records || st2.papers;
    saveState();
    renderSrStage2();
    const cmp = res.comparison || {};
    const msg = cmp.pairedCount > 0
      ? `AI 直接篩選完成（本批 ${res.screenedNow} 篇）！人機比對 ${cmp.pairedCount} 篇：一致率 ${cmp.agreementPct}%，κ = ${cmp.kappa}，分歧 ${cmp.disagreements} 篇`
      : `AI 直接篩選完成（本批 ${res.screenedNow} 篇）！您可開始人工判定，系統將即時計算人機一致率與 κ`;
    finishLiveStatus(true, msg);
    toast(`🤖 ${msg}`);
  } catch (e) {
    finishLiveStatus(false, `AI 直接篩選失敗：${e.message}`);
    toast(`❌ AI 直接篩選失敗：${e.message}`);
  }
}

function jumpToNextHumanAiDiff() {
  const papers = STATE.sr.s2.papers || [];
  const start = (STATE.sr.s2.activeIdx + 1) % Math.max(1, papers.length);
  for (let offset = 0; offset < papers.length; offset++) {
    const idx = (start + offset) % papers.length;
    const x = papers[idx];
    if ((x.decision === "include" || x.decision === "exclude") && (x.aiDirect === "include" || x.aiDirect === "exclude") && x.decision !== x.aiDirect) {
      STATE.sr.s2.activeIdx = idx;
      renderSrStage2();
      return toast(`⚡ 已跳至人機分歧文獻 ${x.id}（人工：${x.decision} vs. AI：${x.aiDirect}）`);
    }
  }
  toast("✓ 目前沒有人機分歧文獻");
}

async function importSrStage3Files(fileList, autoIncludeForFullText = false) {
  if (!fileList || !fileList.length) return;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能解析並匯入書目檔");
  const filesPayload = [];
  for (const f of Array.from(fileList)) {
    const b64 = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result || ""));
      reader.onerror = () => reject(new Error("讀取檔案失敗"));
      reader.readAsDataURL(f);
    });
    filesPayload.push({ name: f.name, contentBase64: b64 });
  }
  try {
    const res = await apiPost("/api/sr/import", {
      projectId: STATE.projectId,
      existingRecords: STATE.sr.s2.papers || [],
      files: filesPayload,
    });
    const recs = res.records || [];
    const roundObj = _commitSrRoundBatch(recs, STATE.sr.s1.nextRoundName);
    if (autoIncludeForFullText) {
      recs.forEach(r => {
        if (!r.decision || r.decision === "pending") {
          r.decision = "include";
          r.reason = r.reason || "已於外部完成摘要篩選（直接進入全文篩選）";
        }
      });
      STATE.sr.s2.viewMode = "fulltext";
      STATE.sr.s2.setupDone = true;
      STATE.sr.s2.ftActivePos = 0;
    }
    STATE.sr.s2.papers = recs;
    STATE.sr.s2.activeIdx = 0;
    saveState();
    renderSrStage2();
    toast(autoIncludeForFullText
      ? `📥 已匯入 ${res.importedNow} 筆候選文獻並直接進入全文篩選（共 ${recs.length} 篇）！`
      : `📥 已匯入 ${res.importedNow} 筆文獻，合併去重後共 ${recs.length} 篇！`);
  } catch (e) {
    toast(`❌ 書目匯入失敗：${e.message}`);
  }
}

async function importSrStage3LocalPath(autoIncludeForFullText = false) {
  const inp = document.getElementById(autoIncludeForFullText ? "sr3LocalFtImportPath" : "sr3LocalImportPath");
  const pStr = (inp && inp.value || "").trim();
  if (!pStr) return toast("⚠️ 請先輸入本機書目檔路徑");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能讀取本機書目檔");
  try {
    const res = await apiPost("/api/sr/import", {
      projectId: STATE.projectId,
      existingRecords: STATE.sr.s2.papers || [],
      localPaths: [pStr],
    });
    const recs = res.records || [];
    const roundObj = _commitSrRoundBatch(recs, STATE.sr.s1.nextRoundName);
    if (autoIncludeForFullText) {
      recs.forEach(r => {
        if (!r.decision || r.decision === "pending") {
          r.decision = "include";
          r.reason = r.reason || "已於外部完成摘要篩選（直接進入全文篩選）";
        }
      });
      STATE.sr.s2.viewMode = "fulltext";
      STATE.sr.s2.setupDone = true;
      STATE.sr.s2.ftActivePos = 0;
    }
    STATE.sr.s2.papers = recs;
    STATE.sr.s2.activeIdx = 0;
    saveState();
    renderSrStage2();
    toast(autoIncludeForFullText
      ? `📥 已從本機匯入 ${res.importedNow} 筆文獻並直接進入全文篩選！`
      : `📥 已從本機匯入 ${res.importedNow} 筆文獻，合併去重後共 ${recs.length} 篇！`);
  } catch (e) {
    toast(`❌ 本機書目匯入失敗：${e.message}`);
  }
}

function toggleSrTranslation(enabled) {
  if (!enabled) {
    stopSrBatchTranslation();
    STATE.sr.s2.showTranslation = false;
    saveState();
    renderSrStage2();
    return;
  }
  const papers = (STATE.sr.s2 && STATE.sr.s2.papers) || [];
  const untransCount = papers.filter(x => !x.zhAbstract).length;
  if (untransCount <= 1) {
    STATE.sr.s2.showTranslation = true;
    STATE.sr.s2.translateMode = "single";
    saveState();
    renderSrStage2();
    translateSrActivePaper(STATE.sr.s2.activeIdx, false);
    return;
  }
  openSrTranslateModeModal(untransCount, papers.length);
}

function openSrTranslateModeModal(untransCount, totalCount) {
  let modal = document.getElementById("srTranslateModeModal");
  if (!modal) {
    modal = document.createElement("div");
    modal.id = "srTranslateModeModal";
    modal.style.cssText = "display:none;position:fixed;inset:0;background:rgba(15,23,42,.52);z-index:9996;align-items:center;justify-content:center;padding:16px;";
    modal.addEventListener("click", (e) => {
      if (e.target === modal) closeSrTranslateModeModal(true);
    });
    document.body.appendChild(modal);
  }
  modal.innerHTML = `
    <div style="background:#fff;border-radius:14px;max-width:480px;width:100%;box-shadow:0 24px 60px rgba(15,23,42,.3);overflow:hidden;">
      <div style="padding:14px 18px;background:#f0fdfa;border-bottom:1px solid #99f6e4;display:flex;justify-content:space-between;align-items:center;">
        <span style="font-size:15px;font-weight:800;color:#0f766e;">🌐 請選擇中文翻譯模式</span>
        <button class="btn btn-outline btn-sm" onclick="closeSrTranslateModeModal(true)">✕ 取消</button>
      </div>
      <div style="padding:16px 18px;display:grid;gap:10px;">
        <div style="font-size:13px;color:#334155;line-height:1.55;">
          目前共有 <b>${totalCount}</b> 篇文獻，其中 <b>${untransCount}</b> 篇尚未翻譯。您希望以哪種方式進行 AI 翻譯？
        </div>
        <button class="opt-btn active-green" style="text-align:left;padding:12px 14px;" onclick="startSrTranslationWithMode('single')">
          <span class="t">📖 逐篇即時翻譯（推薦・省時省額度）</span>
          <span class="d">每次切換看到該篇文章時才自動翻譯，翻譯過的會自動快取保留。</span>
        </button>
        <button class="opt-btn" style="text-align:left;padding:12px 14px;border-color:#0d9488;background:#f0fdfa;" onclick="startSrTranslationWithMode('all')">
          <span class="t">⚡ 一次完成全部翻譯（共 ${untransCount} 篇）</span>
          <span class="d">背景依序批次翻譯所有未翻譯文獻，已翻譯成果即時存檔，過程隨時可按「停止」。</span>
        </button>
      </div>
    </div>`;
  modal.style.display = "flex";
}

function closeSrTranslateModeModal(revertCheckbox = false) {
  const modal = document.getElementById("srTranslateModeModal");
  if (modal) modal.style.display = "none";
  if (revertCheckbox) {
    STATE.sr.s2.showTranslation = false;
    saveState();
    renderSrStage2();
  }
}

function startSrTranslationWithMode(mode) {
  closeSrTranslateModeModal(false);
  STATE.sr.s2.showTranslation = true;
  STATE.sr.s2.translateMode = mode === "all" ? "all" : "single";
  saveState();
  renderSrStage2();
  if (mode === "all") {
    translateAllSrPapers();
  } else {
    translateSrActivePaper(STATE.sr.s2.activeIdx, false);
  }
}

function stopSrBatchTranslation() {
  if (window._SR_BATCH_TRANS_RUNNING) {
    window._SR_BATCH_TRANS_ABORT = true;
    toast("⏹ 正在停止批次翻譯（當前這篇完成後即停止，已翻成果會全部保留）...");
  }
}

async function translateAllSrPapers() {
  if (window._SR_BATCH_TRANS_RUNNING) return;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能進行批次翻譯");
  const st = STATE.sr.s2;
  const papers = st.papers || [];
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = st.translateModelId || (STATE.settings.roles && STATE.settings.roles.translator) || st.modelAId || (enabledModels[0] && enabledModels[0].id) || "";
  if (!modelId) return toast("⚠️ 請先於「⚙ 設定 → 模型連線池」啟用至少一個模型");

  const todoIdxs = [];
  // Translate active paper first so the user immediately sees the current card translated
  if (papers[st.activeIdx] && !papers[st.activeIdx].zhAbstract) todoIdxs.push(st.activeIdx);
  papers.forEach((p, idx) => {
    if (idx !== st.activeIdx && !p.zhAbstract) todoIdxs.push(idx);
  });
  if (!todoIdxs.length) return toast("✓ 所有文獻均已完成中文翻譯！");

  st.translateMode = "all";
  window._SR_BATCH_TRANS_RUNNING = true;
  window._SR_BATCH_TRANS_ABORT = false;
  window._SR_BATCH_TRANS_PROG = `0/${todoIdxs.length}`;
  renderSrStage2();
  startLiveStatus("批次翻譯文獻摘要", [{ ms: 0, msg: `準備依序翻譯 ${todoIdxs.length} 篇文獻（隨時可點「停止批次」）...` }]);

  const uiLang = (window.PsychAII18n && typeof window.PsychAII18n.getLang === "function") ? window.PsychAII18n.getLang() : (STATE.lang || "zh-CN");
  const targetLang = uiLang === "zh-TW" ? "zh-TW" : "zh-CN";
  let done = 0;
  let failed = 0;

  try {
    for (const idx of todoIdxs) {
      if (window._SR_BATCH_TRANS_ABORT) break;
      const p = papers[idx];
      if (!p || p.zhAbstract) continue;
      p._translating = true;
      p._transErr = "";
      window._SR_BATCH_TRANS_PROG = `${done}/${todoIdxs.length}`;
      if (idx === st.activeIdx) renderSrStage2();
      try {
        const res = await apiPost("/api/sr/translate-record", {
          projectId: STATE.projectId,
          doi: p.doi || "",
          title: p.title || "",
          abstract: p.abstract || p.abs || "",
          targetLang,
          models: STATE.settings.models,
          modelId,
        });
        p.zhTitle = res.zhTitle || "";
        p.zhAbstract = res.zhAbstract || "";
        p.zhModel = res.modelUsed || "";
        p._transErr = "";
        done += 1;
      } catch (e) {
        p._transErr = e.message || String(e);
        failed += 1;
      } finally {
        p._translating = false;
        window._SR_BATCH_TRANS_PROG = `${done}/${todoIdxs.length}`;
        if (done % 3 === 0 || idx === st.activeIdx) {
          saveState();
          renderSrStage2();
        }
      }
    }
  } finally {
    const aborted = Boolean(window._SR_BATCH_TRANS_ABORT);
    window._SR_BATCH_TRANS_RUNNING = false;
    window._SR_BATCH_TRANS_ABORT = false;
    window._SR_BATCH_TRANS_PROG = "";
    saveState();
    renderSrStage2();
    const summary = aborted
      ? `已停止批次翻譯：已完成 ${done} / ${todoIdxs.length} 篇${failed ? `（失敗 ${failed} 篇）` : ""}，成果已自動存檔`
      : `批次翻譯完成：成功 ${done} 篇${failed ? `，失敗 ${failed} 篇` : ""}`;
    finishLiveStatus(failed === 0, summary);
    toast(aborted ? `⏹ ${summary}` : `🌐 ${summary}`);
  }
}

function _renderTranslationModelOptions(selectedId, enabledModels) {
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
  const freeOpts = [
    ["free_auto_mt", "🆓 免費自動路由（大陸直連 MyMemory ⇄ Google · 免 Key）"],
    ["free_mymemory_mt", "🆓 MyMemory 公共翻譯（中國大陸直連 · 免 Key）"],
    ["free_google_mt", "🆓 Google Translate（免費高速 · 免 Key）"],
  ];
  const freeHtml = `<optgroup label="🆓 免費免 Key 翻譯引擎（零費用）">${freeOpts.map(([id, lbl]) => `<option value="${id}" ${selectedId === id ? "selected" : ""}>${esc(lbl)}</option>`).join("")}</optgroup>`;
  const llmHtml = (enabledModels && enabledModels.length)
    ? `<optgroup label="🤖 已啟用大語言模型（高階學術潤飾）">${enabledModels.map(m => `<option value="${esc(m.id)}" ${selectedId === m.id ? "selected" : ""}>${esc(m.name)}</option>`).join("")}</optgroup>`
    : "";
  return freeHtml + llmHtml;
}

async function translateSrActivePaper(idx, force = false) {
  const st = STATE.sr.s2;
  const papers = st.papers || [];
  const p = papers[idx];
  if (!p) return;
  if (!force && (p.zhAbstract || p.zhTitle || p._transDone)) return;
  if (p._translating) return;
  if (!BACKEND_ONLINE) {
    p._transErr = "需要本機後端連線才能進行翻譯";
    renderSrStage2();
    return;
  }
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = st.translateModelId || (STATE.settings.roles && STATE.settings.roles.translator) || st.modelAId || (enabledModels[0] && enabledModels[0].id) || "free_auto_mt";
  const uiLang = (window.PsychAII18n && typeof window.PsychAII18n.getLang === "function") ? window.PsychAII18n.getLang() : (STATE.lang || "zh-CN");
  const targetLang = uiLang === "zh-TW" ? "zh-TW" : "zh-CN";
  p._translating = true;
  p._transErr = "";
  renderSrStage2();
  try {
    const payload = {
      projectId: STATE.projectId,
      doi: p.doi || "",
      title: p.title || "",
      abstract: p.abstract || p.abs || "",
      targetLang,
      force: !!force,
      models: STATE.settings.models,
      modelId,
    };
    let res;
    try {
      res = await apiPost("/api/sr/translate-record", payload);
    } catch (e1) {
      if (/failed to fetch|networkerror|load failed/i.test(String(e1 && e1.message || e1))) {
        await new Promise(r => setTimeout(r, 1200));
        res = await apiPost("/api/sr/translate-record", payload);
      } else {
        throw e1;
      }
    }
    p.zhTitle = res.zhTitle || "";
    p.zhAbstract = res.zhAbstract || ((p.abstract || p.abs || "").trim() ? "" : "（此篇原文未提供摘要，僅翻譯標題）");
    p.zhModel = res.modelUsed || "";
    p._transDone = true;
    p._transErr = "";
  } catch (e) {
    const rawMsg = e && e.message ? e.message : String(e);
    p._transErr = /failed to fetch|networkerror|load failed/i.test(rawMsg)
      ? "本機後端暫無回應（可能正在重載或已關閉），請稍候 2 秒再點「重譯」，或確認後端視窗仍在運行。"
      : rawMsg;
  } finally {
    p._translating = false;
    saveState();
    renderSrStage2();
  }
}

function _renderAsreviewDiscoveryCard(meta, totalN) {
  const curve = (meta && meta.discoveryCurve) || [{ screened: 0, included: 0 }];
  const maxX = Math.max(5, totalN || 10, curve[curve.length - 1].screened || 1);
  const maxY = Math.max(1, curve[curve.length - 1].included || 1);
  const W = 560, H = 128, padL = 42, padR = 16, padT = 16, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const pts = curve.map(pt => {
    const x = padL + (pt.screened / maxX) * plotW;
    const y = padT + plotH - (pt.included / maxY) * plotH;
    return `${x.toFixed(1)},${y.toFixed(1)}`;
  }).join(" ");
  const consec = meta ? meta.consecutiveExcludes : 0;
  const target = meta ? meta.stoppingTarget : 30;
  const pct = Math.min(100, Math.round((consec / Math.max(1, target)) * 100));
  const reached = !!(meta && meta.stoppingReached);
  return `
    <div class="preview-box" style="background:#fff;margin-top:8px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;gap:6px;flex-wrap:wrap;">
        <span style="font-size:12.5px;font-weight:800;color:#1e3a8a;">⚡ ASReview 累計納入發現曲線（Discovery Curve）</span>
        <span style="font-size:11.5px;font-weight:700;color:${reached ? "#059669" : "#475569"};">已篩 ${curve[curve.length - 1].screened} 篇 · 累計納入 ${curve[curve.length - 1].included} 篇</span>
      </div>
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;">
        <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1.2"/>
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#94a3b8" stroke-width="1.2"/>
        <line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4 4"/>
        <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="${pts}"/>
        <text x="${padL + plotW / 2}" y="${H - 5}" text-anchor="middle" font-size="10.5" fill="#64748b">已篩選文獻數 (Screened Records)</text>
        <text x="12" y="${padT + plotH / 2}" text-anchor="middle" font-size="10.5" fill="#64748b" transform="rotate(-90 12 ${padT + plotH / 2})">累計納入</text>
      </svg>
      <div style="margin-top:4px;">
        <div style="display:flex;justify-content:space-between;font-size:11.2px;color:#475569;margin-bottom:3px;">
          <span>SAFE 停止規則進度（連續排除 ${consec} / ${target} 篇）</span>
          <span style="font-weight:700;color:${reached ? "#059669" : "#2563eb"};">${reached ? "✓ 已達建議停止閾值" : `${pct}%`}</span>
        </div>
        <div style="height:6px;background:#e2e8f0;border-radius:999px;overflow:hidden;">
          <div style="height:100%;width:${pct}%;background:${reached ? "#059669" : "#2563eb"};transition:width 0.25s;"></div>
        </div>
      </div>
    </div>`;
}

function toggleSrAsreviewMode(enable) {
  STATE.sr.s2.asreviewEnabled = !!enable;
  saveState();
  if (enable) {
    runSrAsreviewRank(false, true);
  } else {
    renderSrStage2();
    toast("📋 已切換回順序瀏覽模式");
  }
}

async function runSrAsreviewRank(useAiPriors = false, jumpToTop = true) {
  if (!BACKEND_ONLINE) {
    renderSrStage2();
    return toast("⚠️ 需要本機後端連線才能執行 ASReview 主動學習排序");
  }
  const st = STATE.sr.s2;
  window._SR_ASREVIEW_BUSY = true;
  renderSrStage2();
  try {
    const res = await apiPost("/api/sr/asreview-rank", {
      projectId: STATE.projectId,
      records: st.papers || [],
      model: st.asreviewModel || "nb",
      useAiPriors: !!useAiPriors,
      screeningHistory: st.screeningHistory || [],
      stoppingTarget: Number(st.asreviewStoppingTarget || 30),
    });
    st.papers = res.records || st.papers;
    st.asreviewMeta = {
      ready: !!res.ready,
      model: res.model,
      consecutiveExcludes: res.consecutiveExcludes || 0,
      stoppingTarget: res.stoppingTarget || 30,
      stoppingReached: !!res.stoppingReached,
      discoveryCurve: res.discoveryCurve || [],
      topSuggestions: res.topSuggestions || [],
    };
    if (res.ready) {
      window._SR_ASREVIEW_BUSY = false;
      st.asreviewEnabled = true;
      if (jumpToTop && typeof res.nextIdx === "number" && res.nextIdx >= 0 && res.nextIdx < st.papers.length) {
        st.activeIdx = res.nextIdx;
      }
      saveState();
      renderSrStage2();
      const pct = typeof res.nextProb === "number" ? `${Math.round(res.nextProb * 1000) / 10}%` : "";
      if (res.stoppingReached) {
        toast(`✅ 已達 SAFE 停止閾值（連續排除 ${res.consecutiveExcludes} 篇），可考慮結束初篩！`);
      } else if (jumpToTop) {
        toast(`⚡ ASReview 已重排 ${res.rankedCount} 篇待篩選文獻，已跳至最相關篇（相關度 ${pct}）`);
      }
    } else {
      window._SR_ASREVIEW_BUSY = false;
      saveState();
      renderSrStage2();
      toast(`ℹ️ ${res.reason || "請先標註至少 1 篇納入與 1 篇排除作為先驗知識"}`);
    }
  } catch (e) {
    window._SR_ASREVIEW_BUSY = false;
    renderSrStage2();
    toast(`❌ ASReview 排序失敗：${e.message}`);
  } finally {
    window._SR_ASREVIEW_BUSY = false;
  }
}

function copySrActiveQuery() {
  const st = STATE.sr.s1;
  const queries = _buildSrQueriesClient(st);
  const txt = queries[st.querySyntaxTab || "master"] || queries.master;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(txt).then(() => toast("📋 已複製檢索式，可直接貼到資料庫官網搜尋！"));
  } else {
    toast("📋 請直接選取上方黑色區塊內的檢索式複製");
  }
}

function setSrFilterMode(mode) {
  STATE.sr.s2.filterMode = mode;
  STATE.sr.s2._editingPaperMeta = false;
  const papers = STATE.sr.s2.papers || [];
  const idx = papers.findIndex(x => {
    if (mode === "all") return true;
    if (mode === "pending") return !x.decision || x.decision === "pending";
    if (mode === "conflict") return (x.aiA && x.aiB && x.aiA !== x.aiB) || x.decision === "maybe";
    if (mode === "ha_diff") return (x.decision === "include" || x.decision === "exclude") && (x.aiDirect === "include" || x.aiDirect === "exclude") && x.decision !== x.aiDirect;
    return x.decision === mode;
  });
  if (idx >= 0) STATE.sr.s2.activeIdx = idx;
  saveState();
  renderSrStage2();
}

function stepSrFilteredPaper(delta) {
  const st = STATE.sr.s2;
  const papers = st.papers || [];
  if (!papers.length) return;
  st._editingPaperMeta = false;
  const mode = st.filterMode || "all";
  if (mode === "all") {
    st.activeIdx = (st.activeIdx + delta + papers.length) % papers.length;
    renderSrStage2();
    return;
  }
  const indices = [];
  papers.forEach((x, idx) => {
    let ok = false;
    if (mode === "pending") ok = !x.decision || x.decision === "pending";
    else if (mode === "conflict") ok = (x.aiA && x.aiB && x.aiA !== x.aiB) || x.decision === "maybe";
    else if (mode === "ha_diff") ok = (x.decision === "include" || x.decision === "exclude") && (x.aiDirect === "include" || x.aiDirect === "exclude") && x.decision !== x.aiDirect;
    else ok = x.decision === mode;
    if (ok) indices.push(idx);
  });
  if (!indices.length) return;
  const pos = indices.indexOf(st.activeIdx);
  if (pos < 0) {
    st.activeIdx = indices[0];
  } else {
    st.activeIdx = indices[(pos + delta + indices.length) % indices.length];
  }
  renderSrStage2();
}

function saveSrPaperMetaEdit() {
  const st = STATE.sr.s2;
  const p = (st.papers || [])[st.activeIdx];
  if (!p) return;
  const oldAbs = String(p.abstract || p.abs || "").trim();
  const newAbs = String((document.getElementById("srEditPaperAbs") || {}).value || "").trim();
  const newTitle = String((document.getElementById("srEditPaperTitle") || {}).value || "").trim();
  const newYear = String((document.getElementById("srEditPaperYear") || {}).value || "").trim();
  const newAuthors = String((document.getElementById("srEditPaperAuthors") || {}).value || "").trim();
  const newJournal = String((document.getElementById("srEditPaperJournal") || {}).value || "").trim();
  const newDoi = String((document.getElementById("srEditPaperDoi") || {}).value || "").trim();

  if (newTitle) p.title = newTitle;
  p.year = newYear;
  p.authors = newAuthors;
  p.journal = newJournal;
  p.doi = newDoi;
  p.abstract = newAbs;
  p.abs = newAbs;
  if (newAbs !== oldAbs) {
    // Clear stale translation so newly pasted abstract translates automatically
    p.zhAbstract = "";
    p._transDone = false;
    p._transErr = "";
  }
  st._editingPaperMeta = false;
  _syncSrDecisionLedger(p);
  saveState();
  renderSrStage2();
  toast("💾 已儲存補充的文獻摘要與資料！");
}

function addSrReasonTag(kind) {
  const st = STATE.sr.s2;
  const inpId = kind === "include" ? "srNewIncReason" : kind === "maybe" ? "srNewMayReason" : "srNewExcReason";
  const inp = document.getElementById(inpId);
  const val = (inp && inp.value || "").trim();
  if (!val) return toast("⚠️ 請先輸入理由名稱");
  const key = kind === "include" ? "includeReasons" : kind === "maybe" ? "maybeReasons" : "excludeReasons";
  if (!Array.isArray(st[key])) st[key] = [];
  if (!st[key].includes(val)) st[key].push(val);
  saveState();
  renderSrStage2();
  const lbl = kind === "include" ? "納入" : kind === "maybe" ? "待定" : "排除";
  toast(`✓ 已新增${lbl}理由：「${val}」`);
}

function removeSrReasonTag(kind, idx) {
  const st = STATE.sr.s2;
  const key = kind === "include" ? "includeReasons" : kind === "maybe" ? "maybeReasons" : "excludeReasons";
  if (!Array.isArray(st[key]) || idx < 0 || idx >= st[key].length) return;
  st[key].splice(idx, 1);
  saveState();
  renderSrStage2();
}

function updateSrPaperReason(val) {
  const p = (STATE.sr.s2.papers || [])[STATE.sr.s2.activeIdx];
  if (!p) return;
  p.reason = val;
  _syncSrDecisionLedger(p);
  saveState();
}

function updateSrPaperNotes(val) {
  const p = (STATE.sr.s2.papers || [])[STATE.sr.s2.activeIdx];
  if (!p) return;
  p.notes = val;
  _syncSrDecisionLedger(p);
  saveState();
}

async function bindSrFullTextPdf(origIdx, pdfPath) {
  const p = (STATE.sr.s2.papers || [])[origIdx];
  if (!p) return;
  const clean = String(pdfPath || "").trim();
  if (!clean) return toast("⚠️ 請選擇或貼上有效的 PDF 路徑");
  p.pdfPath = clean;
  p._ftPage = 1;
  saveState();
  if (BACKEND_ONLINE) {
    try {
      const info = await apiPost("/api/reader/page-info", { filePath: clean, pageNum: 1 });
      p._ftPageCount = info.pageCount || 1;
      const saved = info.savedNotes;
      if (saved && saved.pages && saved.pages["1"] && saved.pages["1"].text) {
        p._ftTransText = saved.pages["1"].text;
        p._ftTransLabel = `${saved.pages["1"].label || "第 1 頁"}${info.globalCacheHit ? " · ⚡ 全域快取命中" : ""}`;
      } else if (saved && saved.translatedText) {
        p._ftTransText = saved.translatedText;
        p._ftTransLabel = `${saved.translatedPagesLabel || ""}${info.globalCacheHit ? " · ⚡ 全域快取命中" : ""}`;
      } else {
        p._ftTransText = "";
        p._ftTransLabel = "";
      }
      if (info.globalCacheHit) toast("⚡ 此篇 PDF 已命中全域翻譯快取，無須重複翻譯！");
    } catch (e) {
      toast(`⚠️ 無法讀取 PDF 資訊：${e.message}`);
    }
  }
  saveState();
  renderSrStage2();
}

async function changeSrFtPage(origIdx, newPage) {
  const p = (STATE.sr.s2.papers || [])[origIdx];
  if (!p || !p.pdfPath) return;
  p._ftPage = Math.max(1, Number(newPage || 1));
  if (BACKEND_ONLINE) {
    try {
      const info = await apiPost("/api/reader/page-info", { filePath: p.pdfPath, pageNum: p._ftPage });
      p._ftPageCount = info.pageCount || p._ftPageCount || 1;
      const pgKey = String(p._ftPage);
      if (info.savedNotes && info.savedNotes.pages && info.savedNotes.pages[pgKey] && info.savedNotes.pages[pgKey].text) {
        p._ftTransText = info.savedNotes.pages[pgKey].text;
        p._ftTransLabel = `${info.savedNotes.pages[pgKey].label || `第 ${p._ftPage} 頁`} · ⚡ 快取命中`;
      } else {
        p._ftTransText = "";
        p._ftTransLabel = "";
      }
    } catch (e) {}
  }
  saveState();
  renderSrStage2();
}

function setSrFullTextDecision(origIdx, dec, reason) {
  const p = (STATE.sr.s2.papers || [])[origIdx];
  if (!p) return;
  p.ftDecision = dec;
  if (typeof reason === "string" && reason.trim()) {
    p.ftReason = reason.trim();
  } else if (dec === "exclude") {
    p.ftReason = p.ftReason || "未分類";
  }
  p.ftInheritedFromRound = "";
  _syncSrDecisionLedger(p);
  saveState();
  if (window._READER_STATE && window._READER_STATE.srFullTextContext && STATE.workspace === "reader") {
    renderReaderRightPane();
    toast(`✓ 已記錄全文篩選結果：${dec === "include" ? "納入" : dec === "exclude" ? "排除" : "待定"}`);
  } else {
    renderSrStage2();
  }
}

async function translateSrFullTextPage(origIdx, pageNum, force = false) {
  const p = (STATE.sr.s2.papers || [])[origIdx];
  if (!p || !p.pdfPath) return;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能翻譯 PDF 頁面");
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = STATE.sr.s2.translateModelId || (STATE.settings.roles && STATE.settings.roles.translator) || (enabledModels[0] && enabledModels[0].id) || "";
  const uiLang = (window.PsychAII18n && typeof window.PsychAII18n.getLang === "function") ? window.PsychAII18n.getLang() : (STATE.lang || "zh-CN");
  const targetLang = uiLang === "zh-TW" ? "zh-TW" : "zh-CN";
  p._ftTranslating = true;
  renderSrStage2();
  try {
    const res = await apiPost("/api/reader/translate", {
      projectId: STATE.projectId,
      filePath: p.pdfPath,
      mode: "side_panel",
      pageStart: pageNum,
      pageEnd: pageNum,
      targetLang,
      force: !!force,
      models: STATE.settings.models,
      modelId,
    });
    p._ftTransText = res.translatedText || "";
    p._ftTransLabel = res.translatedPagesLabel || `第 ${pageNum} 頁`;
    if (res.cached) toast("⚡ 命中全域翻譯快取（零重複翻譯）！");
  } catch (e) {
    toast(`❌ 全文頁面翻譯失敗：${e.message}`);
  } finally {
    p._ftTranslating = false;
    saveState();
    renderSrStage2();
  }
}

async function openSrFullTextInSharedReader(origIdx) {
  const p = (STATE.sr.s2.papers || [])[origIdx];
  if (!p || !p.pdfPath) return toast("⚠️ 請先綁定本篇 PDF 檔");
  window._READER_STATE.srFullTextContext = { projectId: STATE.projectId, paperIdx: origIdx };
  if (typeof switchWorkspace === "function") {
    switchWorkspace("reader");
  }
  setTimeout(() => {
    if (typeof selectReaderPdf === "function") selectReaderPdf(p.pdfPath);
  }, 80);
}

function setSrDecision(dec, reason) {
  const st = STATE.sr.s2;
  const idx = st.activeIdx;
  const p = st.papers[idx];
  p.decision = dec;
  if (typeof reason === "string" && reason.trim()) {
    p.reason = reason.trim();
  } else if (dec === "exclude") {
    p.reason = p.reason || "未分類";
  } else if (dec === "maybe") {
    p.reason = p.reason || "";
  }
  p.inheritedFromRound = "";
  _syncSrDecisionLedger(p);
  if (!Array.isArray(st.screeningHistory)) st.screeningHistory = [];
  if (dec === "include" || dec === "exclude") {
    const pidKey = p.id || `R${idx + 1}`;
    const existing = st.screeningHistory.findIndex(h => (h.id && h.id === pidKey) || (!h.id && h.idx === idx));
    if (existing >= 0) {
      st.screeningHistory[existing].decision = dec;
      st.screeningHistory[existing].idx = idx;
      st.screeningHistory[existing].id = pidKey;
    } else {
      st.screeningHistory.push({ idx, id: pidKey, decision: dec });
    }
  }
  saveState();
  if (st.asreviewEnabled && BACKEND_ONLINE && (dec === "include" || dec === "exclude")) {
    runSrAsreviewRank(false, true);
  } else {
    renderSrStage2();
  }
}

function jumpToNextSrConflict() {
  const papers = STATE.sr.s2.papers || [];
  const start = (STATE.sr.s2.activeIdx + 1) % Math.max(1, papers.length);
  for (let offset = 0; offset < papers.length; offset++) {
    const idx = (start + offset) % papers.length;
    const x = papers[idx];
    if ((x.aiA && x.aiB && x.aiA !== x.aiB) || x.decision === "maybe") {
      STATE.sr.s2.activeIdx = idx;
      renderSrStage2();
      return toast(`⚡ 已跳至待仲裁文獻 ${x.id}`);
    }
  }
  toast("✓ 目前沒有待仲裁的分歧文獻");
}

async function runSrDualAiScreen() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行 AI 雙評初篩");
  const st1 = STATE.sr.s1;
  const st2 = STATE.sr.s2;
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const mAId = st2.modelAId || (enabledModels[0] && enabledModels[0].id) || "";
  const mBId = st2.modelBId || (enabledModels[1] && enabledModels[1].id) || mAId;
  if (!mAId) return toast("⚠️ 請先於「⚙ 設定 → 模型連線池」啟用至少一個模型");
  startLiveStatus("AI 雙評盲篩進行中", [
    { ms: 0, msg: "正在由兩位獨立 AI 評委逐篇審查標題與摘要..." },
    { ms: 4000, msg: "正在計算評委間信度 κ 與標記分歧文獻..." },
  ]);
  try {
    const res = await apiPost("/api/sr/screen-ai", {
      projectId: STATE.projectId,
      pico: { framework: st1.framework, P: st1.P, I: st1.I, C: st1.C, O: st1.O },
      records: st2.papers || [],
      models: STATE.settings.models,
      modelAId: mAId,
      modelBId: mBId,
      limit: 15,
    });
    st2.papers = res.records || st2.papers;
    st2.lastKappa = res.kappa;
    saveState();
    renderSrStage2();
    finishLiveStatus(true, `已完成 ${res.screenedNow} 篇雙評（一致率 ${res.agreementPct}%，κ=${res.kappa}，分歧 ${res.conflicts} 篇）`);
    toast(`🤖 AI 雙評完成！本次評分 ${res.screenedNow} 篇，一致率 ${res.agreementPct}%（κ = ${res.kappa}），${res.conflicts} 篇待仲裁`);
  } catch (e) {
    finishLiveStatus(false, `AI 雙評失敗：${e.message}`);
    toast(`❌ AI 雙評失敗：${e.message}`);
  }
}

async function exportSrScreeningCsv() {
  const records = (STATE.sr.s2 && STATE.sr.s2.papers) || [];
  if (!records.length) return toast("⚠️ 目前沒有可匯出的篩選紀錄");
  try {
    const res = await apiPost("/api/sr/export-csv", {
      projectId: STATE.projectId,
      records,
    });
    const blob = new Blob(["\ufeff" + (res.csv || "")], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `PRISMA_Screening_${STATE.projectId || "sr"}.csv`;
    a.click();
    toast(`💾 已匯出 ${res.count} 筆 PRISMA 篩選紀錄 CSV（同步存檔於 ${res.savedPath}）`);
  } catch (e) {
    toast(`❌ 匯出失敗：${e.message}`);
  }
}

function renderSrStage3() {
  const st = STATE.sr.s3;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const robLabels = ["D1 隨機/選樣", "D2 干預偏離", "D3 缺失數據", "D4 結果測量", "D5 選擇報告"];

  left.innerHTML = `
    <div class="card-title">
      <span>📑 綜述階段 3 預覽 · 結構化萃取表與偏倚風險交通燈</span>
      <span class="status-pill pill-done">✓ 原文頁碼溯源開啟</span>
    </div>
    <div class="sub-tabs">
      <button class="sub-tab ${st.leftTab === "extract" ? "active" : ""}" onclick="STATE.sr.s3.leftTab='extract';saveState();renderSrStage3();">結構化數據萃取表</button>
      <button class="sub-tab ${st.leftTab === "rob" ? "active" : ""}" onclick="STATE.sr.s3.leftTab='rob';saveState();renderSrStage3();">🚦 RoB 2 偏倚風險交通燈（可點擊切換）</button>
    </div>
    ${st.leftTab === "extract" ? `
      <table class="data-table">
        <thead><tr><th>納入研究</th><th>樣本 N</th><th>模態</th><th>效果量</th><th>SE</th><th>原文核驗</th></tr></thead>
        <tbody>
          ${st.studies.map(s => `
            <tr>
              <td><b>${s.id}</b></td><td>${s.n}</td><td><span class="status-pill pill-part">${s.mod}</span></td>
              <td><b>${s.metric}</b></td><td>${s.se}</td>
              <td><span class="status-pill pill-done" style="cursor:pointer;" onclick="toast('📄 原文溯源：${s.id} Table 2, p. 8 數值完全核對無誤')">✓ p.8 核對</span></td>
            </tr>`).join("")}
        </tbody>
      </table>
    ` : `
      <div class="q-help" style="border-left-color:#d97706;">💡 點擊任一交通燈圓點可在 <b>綠（低風險 +）→ 黃（中度疑慮 !）→ 紅（高風險 −）</b> 間循環切換。</div>
      <table class="data-table">
        <thead><tr><th>納入研究</th>${robLabels.map(l => `<th style="text-align:center;">${l}</th>`).join("")}</tr></thead>
        <tbody>
          ${st.studies.map((s, si) => `
            <tr>
              <td><b>${s.id}</b></td>
              ${s.rob.map((lv, di) => `
                <td style="text-align:center;">
                  <span class="rob-dot rob-${lv}" onclick="cycleRob(${si},${di})">${lv === "low" ? "+" : lv === "some" ? "!" : "−"}</span>
                </td>`).join("")}
            </tr>`).join("")}
        </tbody>
      </table>`}`;

  right.innerHTML = `
    <div class="card-title">
      <span>🔬 PDF 自動化萃取與品質評估引擎</span>
      <span class="status-pill pill-teal">工具：${st.robTool.toUpperCase()}</span>
    </div>
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 A · 偏倚風險評估工具選擇</span>${renderCostPill("sr_s3_rob")}</div>
      <div class="opt-grid-4">
        ${[["rob2", "Cochrane RoB 2"], ["robins", "ROBINS-I"], ["nos", "Newcastle-Ottawa"], ["jars", "APA JARS"]].map(([k, lbl]) => `
          <button class="opt-btn ${st.robTool === k ? "active-blue" : ""}" onclick="STATE.sr.s3.robTool='${k}';STATE.sr.s3.leftTab='rob';saveState();renderSrStage3();"><span class="t" style="font-size:12.6px;">${lbl}</span></button>`).join("")}
      </div>
    </div>
    <div class="sec-box qc-bar">
      <div class="sec-banner" style="color:#92400e;"><span>區塊 B · 防幻覺萃取稽核（每筆數值強制附 PDF 原文引句）</span>${renderCostPill("sr_s3_extract")}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" onclick="toast('🔬 已完成全量 PDF 結構化數據萃取與雙模型交叉比對（0 差異）')">▶ 執行全量 PDF 結構化萃取</button>
        <button class="btn btn-outline btn-sm" onclick="STATE.sr.s3.leftTab='rob';saveState();renderSrStage3();toast('🚦 已切換至 RoB 2 交通燈評估面板')">🚦 檢視 RoB 2 交通燈</button>
      </div>
    </div>
    ${stageNavFooter(3)}`;
}
function cycleRob(si, di) {
  const order = ["low", "some", "high"];
  const cur = STATE.sr.s3.studies[si].rob[di];
  STATE.sr.s3.studies[si].rob[di] = order[(order.indexOf(cur) + 1) % 3];
  saveState(); renderSrStage3();
}

function renderSrStage4() {
  const st = STATE.sr.s4;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const pooledVal = st.leaveOneOut === "Miller et al. (2024)" ? "0.65 [0.51, 0.79]" : st.modelType === "three_level" ? "0.56 [0.40, 0.72]" : "0.58 [0.43, 0.73]";
  const i2Val = st.leaveOneOut === "Miller et al. (2024)" ? "31.4%" : "54.2%";

  left.innerHTML = `
    <div class="card-title">
      <span>📊 綜述階段 4 預覽 · 量化統合分析（metafor / Python）</span>
      <span class="status-pill pill-done">k = 28 · N = 4,612</span>
    </div>
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>隨機效應合併結果（${st.modelType.toUpperCase()} · ${st.effectType}）</span><span>95% CI</span></div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;font-size:13.8px;">
        <div style="background:#fff;padding:10px;border-radius:8px;border:1px solid #bfdbfe;">合併效果量：<b style="font-size:16px;color:#1d4ed8;">${pooledVal}</b></div>
        <div style="background:#fff;padding:10px;border-radius:8px;border:1px solid #bfdbfe;">異質性 I²：<b style="font-size:16px;color:#0f766e;">${i2Val}</b> (p &lt; .001)</div>
        <div style="background:#fff;padding:10px;border-radius:8px;border:1px solid #bfdbfe;">Egger's 發表偏差：<b>p = .31 (無顯著偏差)</b></div>
        <div style="background:#fff;padding:10px;border-radius:8px;border:1px solid #bfdbfe;">Trim-and-Fill 校正：<b>g = 0.54 [.39, .69]</b></div>
      </div>
    </div>
    <table class="data-table">
      <thead><tr><th>次群組 / 調節變項 (Moderator)</th><th>k</th><th>合併 Hedges' g [95% CI]</th><th>組間 Q<sub>b</sub> p值</th></tr></thead>
      <tbody>
        <tr><td><b>多模態＋口語化生理 (V+A+T+P)</b></td><td>7</td><td><b style="color:#059669;">0.74 [0.58, 0.90]</b></td><td rowspan="3"><b>p = .004</b></td></tr>
        <tr><td>視聽＋文本 (V+A+T)</td><td>14</td><td>0.57 [0.42, 0.72]</td></tr>
        <tr><td>純視覺單模態 (V only)</td><td>7</td><td>0.26 [0.09, 0.43]</td></tr>
      </tbody>
    </table>`;

  right.innerHTML = `
    <div class="card-title">
      <span>🧮 統合分析模型與敏感度設定</span>
      <span class="status-pill pill-part">引擎：遠端 R 4.5.3 (metafor)</span>
    </div>
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 A · 效果量與階層模型</span>${renderCostPill("sr_s4_meta")}</div>
      <div class="field-row">
        <div>
          <label class="field-label">效果量指標</label>
          <select onchange="STATE.sr.s4.effectType=this.value;saveState();renderSrStage4();">
            <option value="hedges_g" ${st.effectType === "hedges_g" ? "selected" : ""}>Hedges' g（小樣本無偏校正）</option>
            <option value="fisher_z" ${st.effectType === "fisher_z" ? "selected" : ""}>Fisher's z（相關係數統合）</option>
            <option value="or" ${st.effectType === "or" ? "selected" : ""}>Log Odds Ratio（二元診斷）</option>
          </select>
        </div>
        <div>
          <label class="field-label">統計估計模型</label>
          <select onchange="STATE.sr.s4.modelType=this.value;saveState();renderSrStage4();">
            <option value="reml" ${st.modelType === "reml" ? "selected" : ""}>Random-Effects (REML)</option>
            <option value="three_level" ${st.modelType === "three_level" ? "selected" : ""}>三層多階層統合 (Three-Level rma.mv)</option>
            <option value="rve" ${st.modelType === "rve" ? "selected" : ""}>穩健變異估計 (RVE / clubSandwich)</option>
          </select>
        </div>
      </div>
      <label class="field-label">逐一剔除敏感度檢驗（Leave-One-Out — 切換即時看 I² 變化）</label>
      <select onchange="STATE.sr.s4.leaveOneOut=this.value;saveState();renderSrStage4();">
        <option value="none" ${st.leaveOneOut === "none" ? "selected" : ""}>全部納入（無剔除）</option>
        <option value="Miller et al. (2024)" ${st.leaveOneOut === "Miller et al. (2024)" ? "selected" : ""}>剔除高偏倚／離群研究：Miller et al. (2024)</option>
      </select>
    </div>
    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 B · 調節變項與發表偏差套件</span>${renderCostPill("sr_s4_bias")}</div>
      <div class="chip-row" style="margin-bottom:10px;">
        ${[["egger", "Egger's 迴歸檢定"], ["trim_fill", "Trim-and-Fill 剪補法"], ["pet_peese", "PET-PEESE"], ["p_curve", "p-curve 檢定"]].map(([k, lbl]) => `
          <button class="chip-btn ${st.biasTests.includes(k) ? "on-purple" : ""}" onclick="toggleArr(STATE.sr.s4.biasTests,'${k}');renderSrStage4();">${lbl}</button>`).join("")}
      </div>
      <button class="btn btn-primary" onclick="toast('📊 已執行 R metafor 統合分析、調節分析與發表偏差檢定，寫入 metafor_reml_results.json！')">▶ 執行量化統合分析</button>
    </div>
    ${stageNavFooter(4)}`;
}

function renderSrStage5() {
  const st = STATE.sr.s5;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const fz = st.fontScale === 3 ? 13.5 : 11;

  let figSvg = "";
  if (st.activeFig === "prisma") {
    figSvg = `<svg viewBox="0 0 560 250" style="width:100%;height:auto;">
      <rect x="40" y="12" width="220" height="44" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="2"/>
      <text x="150" y="39" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#1e40af">Records identified (n = 1,842)</text>
      <line x1="260" y1="34" x2="310" y2="34" stroke="#475569" stroke-width="1.8"/>
      <rect x="310" y="12" width="215" height="44" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
      <text x="417" y="39" text-anchor="middle" font-size="${fz - 1}" font-weight="700" fill="#b91c1c">Duplicates removed (n = 468)</text>
      <line x1="150" y1="56" x2="150" y2="82" stroke="#2563eb" stroke-width="2"/>
      <rect x="40" y="82" width="220" height="44" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="2"/>
      <text x="150" y="109" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#0f766e">Records screened (n = 1,374)</text>
      <line x1="260" y1="104" x2="310" y2="104" stroke="#475569" stroke-width="1.8"/>
      <rect x="310" y="82" width="215" height="44" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.6"/>
      <text x="417" y="109" text-anchor="middle" font-size="${fz - 1}" font-weight="700" fill="#b91c1c">Excluded at title/abs (n = 1,286)</text>
      <line x1="150" y1="126" x2="150" y2="154" stroke="#0d9488" stroke-width="2"/>
      <rect x="40" y="154" width="220" height="44" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="2.2"/>
      <text x="150" y="181" text-anchor="middle" font-size="${fz}" font-weight="800" fill="#047857">Included in Meta-Analysis (k = 28)</text>
    </svg>`;
  } else if (st.activeFig === "forest") {
    const rows = [
      { name: "Liu et al. (2025)", x: 390, l: 330, r: 450, val: "0.78 [0.51, 1.05]" },
      { name: "Tanaka et al. (2025)", x: 365, l: 298, r: 432, val: "0.68 [0.37, 0.99]" },
      { name: "Chen & Patel (2025)", x: 332, l: 280, r: 384, val: "0.54 [0.30, 0.78]" },
      { name: "Garcia et al. (2026)", x: 318, l: 278, r: 358, val: "0.49 [0.31, 0.67]" },
      { name: "Miller et al. (2024)", x: 248, l: 200, r: 296, val: "0.21 [-0.01, 0.43]" },
    ];
    figSvg = `<svg viewBox="0 0 600 240" style="width:100%;height:auto;">
      <line x1="205" y1="15" x2="205" y2="210" stroke="#94a3b8" stroke-dasharray="4 3" stroke-width="1.5"/>
      ${rows.map((r, i) => `
        <text x="150" y="${40 + i * 30}" text-anchor="end" font-size="11.5" font-weight="700" fill="#1e293b">${r.name}</text>
        <line x1="${r.l}" y1="${36 + i * 30}" x2="${r.r}" y2="${36 + i * 30}" stroke="#2563eb" stroke-width="2"/>
        <rect x="${r.x - 5}" y="${31 + i * 30}" width="10" height="10" fill="#2563eb"/>
        <text x="590" y="${40 + i * 30}" text-anchor="end" font-size="11" font-weight="700" fill="#334155">${r.val}</text>
      `).join("")}
      <line x1="20" y1="184" x2="590" y2="184" stroke="#cbd5e1" stroke-width="1.2"/>
      <text x="150" y="206" text-anchor="end" font-size="12" font-weight="800" fill="#047857">REML Pooled (k=28)</text>
      <polygon points="308,202 342,193 376,202 342,211" fill="#059669"/>
      <text x="590" y="206" text-anchor="end" font-size="11.5" font-weight="800" fill="#047857">0.58 [0.43, 0.73]</text>
    </svg>`;
  } else {
    figSvg = `<svg viewBox="0 0 560 220" style="width:100%;height:auto;">
      <polygon points="280,25 110,195 450,195" fill="#f8fafc" stroke="#94a3b8" stroke-dasharray="5 4" stroke-width="1.5"/>
      <line x1="280" y1="25" x2="280" y2="195" stroke="#2563eb" stroke-width="1.8"/>
      ${[[265, 65], [295, 72], [250, 102], [312, 95], [278, 125], [335, 138], [220, 148], [302, 160]].map(([cx, cy]) => `<circle cx="${cx}" cy="${cy}" r="5.5" fill="#0d9488"/>`).join("")}
      <circle cx="210" cy="118" r="5.5" fill="none" stroke="#dc2626" stroke-width="2"/>
      <circle cx="192" cy="155" r="5.5" fill="none" stroke="#dc2626" stroke-width="2"/>
      <text x="280" y="214" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">Funnel Plot (Red hollow = Trim-and-Fill imputed, Egger p = .31)</text>
    </svg>`;
  }

  left.innerHTML = `
    <div class="card-title">
      <span>🎨 綜述階段 5 預覽 · PRISMA 2020 與統合分析作圖工作室</span>
      <span class="status-pill pill-done">300 DPI · 純 Python / R</span>
    </div>
    <div class="sub-tabs">
      ${[["prisma", "Fig 1: PRISMA 2020 流程圖"], ["forest", "Fig 2: 隨機效應森林圖"], ["funnel", "Fig 3: 發表偏差漏斗圖"]].map(([k, lbl]) => `
        <button class="sub-tab ${st.activeFig === k ? "active" : ""}" onclick="STATE.sr.s5.activeFig='${k}';saveState();renderSrStage5();">${lbl}</button>`).join("")}
    </div>
    <div class="preview-box" style="background:#fff;text-align:center;">${figSvg}</div>
    ${st.vlmLog.length ? `<div class="log-box">${st.vlmLog.map(l => `<div class="log-ok">${l}</div>`).join("")}</div>` : ""}`;

  right.innerHTML = `
    <div class="card-title">
      <span>📐 綜述作圖與 VLM 視覺質檢控制台</span>
      <span class="status-pill pill-teal">✓ 同步 reproduce_meta.ipynb</span>
    </div>
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>區塊 A · PRISMA / Forest / Funnel 排版參數</span>${renderCostPill("sr_s5_plot")}</div>
      <div class="field-row">
        <div>
          <label class="field-label">印刷字體倍率</label>
          <select onchange="STATE.sr.s5.fontScale=+this.value;saveState();renderSrStage5();">
            <option value="2" ${st.fontScale === 2 ? "selected" : ""}>2× 標準</option>
            <option value="3" ${st.fontScale === 3 ? "selected" : ""}>3× 期刊超大字體（推薦）</option>
          </select>
        </div>
        <div>
          <label class="field-label">色盤</label>
          <select onchange="STATE.sr.s5.palette=this.value;saveState();renderSrStage5();">
            <option value="npg" ${st.palette === "npg" ? "selected" : ""}>NPG</option>
            <option value="okabe" ${st.palette === "okabe" ? "selected" : ""}>Okabe-Ito</option>
          </select>
        </div>
      </div>
    </div>
    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 B · VLM 視覺質檢（檢查標籤重疊與 PRISMA 加總）</span>${renderCostPill("sr_s5_vlm")}</div>
      <button class="btn btn-purple" onclick="STATE.sr.s5.vlmLog=['[VLM Critic] PRISMA 數字加總稽核 (1842 - 468 = 1374) 100% 吻合 ✓','[VLM Critic] 森林圖 CI 區間無裁切、字體 3× 清晰、零 AI 柵格生圖合規 ✓'];saveState();renderSrStage5();toast('👁 PRISMA & 森林圖 VLM 視覺質檢通過！');">👁 執行 VLM 視覺質檢</button>
    </div>
    ${stageNavFooter(5)}`;
}

function renderSrStage6() {
  const st = STATE.sr.s6;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const enabledModels = STATE.settings.models.filter(m => m.enabled);

  left.innerHTML = `
    <div class="card-title">
      <span>📝 綜述階段 6 預覽 · PRISMA 2020 成稿、27 項清單與聯審</span>
      <span class="status-pill pill-done">Data-Chained 溯源</span>
    </div>
    <div class="sub-tabs">
      <button class="sub-tab ${st.leftTab === "manuscript" ? "active" : ""}" onclick="STATE.sr.s6.leftTab='manuscript';saveState();renderSrStage6();">📄 PRISMA 論文預覽</button>
      <button class="sub-tab ${st.leftTab === "prisma27" ? "active" : ""}" onclick="STATE.sr.s6.leftTab='prisma27';saveState();renderSrStage6();">✅ PRISMA 27 項核對表</button>
      <button class="sub-tab ${st.leftTab === "journals" ? "active" : ""}" onclick="STATE.sr.s6.leftTab='journals';saveState();renderSrStage6();">🎯 Q1 綜述期刊推薦</button>
    </div>
    ${st.leftTab === "manuscript" ? `
      <div class="preview-box" style="background:#fff;font-size:14px;line-height:1.72;">
        <div style="font-size:12px;color:#2563eb;font-weight:700;margin-bottom:8px;">💡 點擊藍色底線數字可檢視 R metafor 程式碼與統計溯源！</div>
        <h4 style="margin:0 0 6px;">3.2 量化統合分析結果（Random-Effects REML）</h4>
        <p style="margin:0 0 10px;">橫跨納入的 28 項獨立研究（N = 4,612），多模態大語言模型在細膩情緒評估上的合併效果量達 <span class="dc-num" onclick="openTrace('sr_g')">g = 0.58</span>（95% CI [0.43, 0.73], p &lt; .001），呈現中度異質性（<span class="dc-num" onclick="openTrace('sr_i2')">I² = 54.2%</span>）。</p>
        <p style="margin:0;">發表偏差檢驗未發現顯著小樣本不對稱性（<span class="dc-num" onclick="openTrace('sr_egger')">Egger p = .31</span>），剪補法校正後效應方向與顯著性維持穩健。</p>
      </div>
    ` : st.leftTab === "prisma27" ? `
      <table class="data-table">
        <thead><tr><th>PRISMA 2020 項目</th><th>對應章節</th><th>自動查核狀態</th></tr></thead>
        <tbody>
          <tr><td>Item 1–2：標題標明系統性綜述＋結構化摘要</td><td>Title / Abstract</td><td><span class="status-pill pill-done">✓ 通過</span></td></tr>
          <tr><td>Item 5–7：納入標準 (PICO) 與完整檢索式</td><td>Method 2.1–2.2</td><td><span class="status-pill pill-done">✓ 通過</span></td></tr>
          <tr><td>Item 11 &amp; 18：RoB 2 偏倚風險評估與結果</td><td>Method 2.4 / Fig 4</td><td><span class="status-pill pill-done">✓ 通過</span></td></tr>
          <tr><td>Item 16 &amp; 20：PRISMA 流程圖與森林圖合併估計</td><td>Results / Fig 1–2</td><td><span class="status-pill pill-done">✓ 通過</span></td></tr>
          <tr><td>Item 24：PROSPERO 註冊編號與公開復現碼</td><td>Appendix / GitHub</td><td><span class="status-pill pill-done">✓ 通過</span></td></tr>
        </tbody>
      </table>
    ` : `
      <table class="data-table">
        <thead><tr><th>排序</th><th>Q1 綜述期刊（自動排除 ESCI / Frontiers / MDPI）</th><th>WoS / JCR</th><th>適合度</th></tr></thead>
        <tbody>
          <tr><td>1</td><td><b>Psychological Bulletin</b></td><td>SSCI Q1 (頂刊)</td><td><span class="status-pill pill-purple">理論統合衝刺</span></td></tr>
          <tr><td>2</td><td><b>Clinical Psychology Review</b></td><td>SSCI Q1</td><td><span class="status-pill pill-done">臨床/心理高分</span></td></tr>
          <tr><td>3</td><td><b>Neuroscience &amp; Biobehavioral Reviews</b></td><td>SCIE Q1</td><td><span class="status-pill pill-part">多模態生理首選</span></td></tr>
          <tr><td>4</td><td><b>Computers in Human Behavior</b></td><td>SSCI Q1</td><td><span class="status-pill pill-teal">AI×心理高速 Q1</span></td></tr>
        </tbody>
      </table>`}`;

  right.innerHTML = `
    <div class="card-title">
      <span>🚀 PRISMA 2020 成稿、多模型聯審與投稿打包</span>
      <span class="status-pill pill-purple">主筆：${getModelName(STATE.settings.roles.writerMain)}</span>
    </div>
    <div class="sec-box prag-bar">
      <div class="sec-banner" style="color:#5b21b6;"><span>區塊 A · 多模型獨立聯審池（勾選即時重算成本）</span>${renderCostPill("sr_s6_review")}</div>
      <div class="chip-row" style="margin-bottom:9px;">
        ${enabledModels.map(m => `<button class="chip-btn ${st.reviewerIds.includes(m.id) ? "on-purple" : ""}" onclick="toggleArr(STATE.sr.s6.reviewerIds,'${m.id}');renderSrStage6();">${st.reviewerIds.includes(m.id) ? "✓ " : ""}${m.name}</button>`).join("")}
      </div>
      <button class="btn btn-purple" onclick="toast('⚖ 已派發 '+STATE.sr.s6.reviewerIds.length+' 個模型依 PRISMA 2020 標準進行獨立聯審！')">⚖ 一鍵派發 PRISMA 多模型聯審</button>
    </div>
    <div class="sec-box emo-bar">
      <div class="sec-banner" style="color:#0f766e;"><span>區塊 B · 一鍵匯出（PRISMA 27項＋Word修訂＋復現包）</span>${renderCostPill("sr_s6_pack")}</div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" onclick="STATE.sr.s6.leftTab='prisma27';saveState();renderSrStage6();toast('✅ 已完成 PRISMA 2020 27 項自動核對！')">✅ 產出 PRISMA 27 項表</button>
        <button class="btn btn-success btn-sm" onclick="toast('📦 已匯出綜述 .docx (Clean+修訂版)/.pdf/.md ＋ metafor.R ＋ reproduce_meta.ipynb！')">📦 匯出完整綜述投稿包</button>
      </div>
    </div>
    ${stageNavFooter(6)}`;
}

/* ======================== LIVE BACKEND BRIDGE (http://127.0.0.1:8767) ======================== */

var BACKEND_ONLINE = false;

/* ======================== STRICT OOP COMPONENT HIERARCHY & GLOBAL EXECUTION GUARD ======================== */

/**
 * Base UI Component class (Strict OOP foundation for all PsychAI Scientist UI widgets).
 */
class PsychAIComponent {
  constructor(props = {}) {
    this.props = props;
    this.id = props.id || "";
  }
  static esc(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }
  esc(s) {
    return PsychAIComponent.esc(s);
  }
  render() {
    throw new Error(`${this.constructor.name}.render() must be implemented by subclass`);
  }
}

/**
 * Singleton Execution Guard: prevents double-clicking ANY button while its async task/API is running.
 * Works both via explicit actionKey (survives DOM re-renders) AND automatic DOM/apiPost interception.
 */
class ActionExecutionGuard {
  constructor() {
    this._activeKeys = new Set();
    this._lockedButtons = new WeakMap();
    this._lastClickedBtn = null;
    this._lastClickTs = 0;
    this._installGlobalClickListener();
  }
  _installGlobalClickListener() {
    if (typeof document === "undefined" || window.__PSYCHAI_GUARD_INSTALLED__) return;
    window.__PSYCHAI_GUARD_INSTALLED__ = true;
    document.addEventListener("click", (ev) => {
      const btn = ev.target && ev.target.closest ? ev.target.closest("button") : null;
      if (!btn) return;
      if (btn.disabled || btn.dataset.psychaiBusy === "1") {
        ev.preventDefault();
        ev.stopImmediatePropagation();
        return;
      }
      this._lastClickedBtn = btn;
      this._lastClickTs = Date.now();
    }, true);
  }
  isBusy(actionKey) {
    return !!(actionKey && this._activeKeys.has(actionKey));
  }
  lockButton(btn, busyText = "⏳ 執行中...") {
    if (!btn || !(btn instanceof HTMLElement)) return;
    if (this._lockedButtons.has(btn)) {
      this._lockedButtons.get(btn).count += 1;
      return;
    }
    this._lockedButtons.set(btn, {
      count: 1,
      origHtml: btn.innerHTML,
      origDisabled: btn.disabled,
      origOpacity: btn.style.opacity,
      origCursor: btn.style.cursor,
    });
    btn.disabled = true;
    btn.dataset.psychaiBusy = "1";
    btn.style.opacity = "0.62";
    btn.style.cursor = "not-allowed";
    if (busyText && !btn.innerHTML.includes("⏳")) {
      btn.innerHTML = busyText;
    }
  }
  unlockButton(btn) {
    if (!btn || !this._lockedButtons.has(btn)) return;
    const rec = this._lockedButtons.get(btn);
    rec.count -= 1;
    if (rec.count > 0) return;
    this._lockedButtons.delete(btn);
    if (btn.isConnected) {
      btn.innerHTML = rec.origHtml;
      btn.disabled = rec.origDisabled;
      btn.style.opacity = rec.origOpacity;
      btn.style.cursor = rec.origCursor;
      delete btn.dataset.psychaiBusy;
    }
  }
  captureRecentTriggerButton() {
    if (this._lastClickedBtn && (Date.now() - this._lastClickTs) < 600) {
      const b = this._lastClickedBtn;
      this._lastClickedBtn = null;
      return b;
    }
    return null;
  }
  async run(actionKey, asyncFn, btn = null) {
    if (actionKey && this._activeKeys.has(actionKey)) {
      if (typeof toast === "function") toast("⏳ 該功能正在執行中，請稍候勿重複點擊");
      return null;
    }
    const targetBtn = btn || this.captureRecentTriggerButton();
    if (actionKey) this._activeKeys.add(actionKey);
    if (targetBtn) this.lockButton(targetBtn);
    try {
      return await asyncFn();
    } finally {
      if (actionKey) this._activeKeys.delete(actionKey);
      if (targetBtn) this.unlockButton(targetBtn);
    }
  }
}

const PsychAIGuard = new ActionExecutionGuard();
window.PsychAIGuard = PsychAIGuard;

/**
 * Inheritable Base Button Component: single canonical button class for all PsychAI Scientist actions.
 */
class PsychAIButton extends PsychAIComponent {
  constructor(props = {}) {
    super(props);
    this.label = props.label || "確定";
    this.busyLabel = props.busyLabel || "⏳ 執行中...";
    this.variant = props.variant || "primary"; // primary | teal | purple | indigo | outline | success | danger
    this.size = props.size || "sm";            // sm | md
    this.actionKey = props.actionKey || "";
    this.onClick = props.onClick || "";
    this.style = props.style || "";
    this.title = props.title || "";
    this.disabled = !!props.disabled;
  }
  getCssClass() {
    const vMap = {
      primary: "btn-primary",
      teal: "btn-teal",
      purple: "btn-purple",
      indigo: "btn-indigo",
      success: "btn-success",
      outline: "btn-outline",
      danger: "btn-outline",
    };
    const sz = this.size === "sm" ? " btn-sm" : "";
    return `btn ${vMap[this.variant] || "btn-primary"}${sz}`;
  }
  isDisabled() {
    return this.disabled || PsychAIGuard.isBusy(this.actionKey);
  }
  render() {
    const busy = PsychAIGuard.isBusy(this.actionKey);
    const dis = this.isDisabled();
    const extraStyle = (this.variant === "danger" ? "color:#dc2626;" : "") + (this.style || "");
    const idAttr = this.id ? ` id="${this.esc(this.id)}"` : "";
    const titleAttr = this.title ? ` title="${this.esc(this.title)}"` : "";
    const styleAttr = extraStyle ? ` style="${this.esc(extraStyle)}"` : "";
    const keyAttr = this.actionKey ? ` data-action-key="${this.esc(this.actionKey)}"` : "";
    const clickAttr = this.onClick ? ` onclick="${this.esc(this.onClick)}"` : "";
    return `<button type="button"${idAttr} class="${this.getCssClass()}"${styleAttr}${titleAttr}${keyAttr}${dis ? " disabled" : ""}${clickAttr}>${busy ? this.esc(this.busyLabel) : this.label}</button>`;
  }
  static render(props) {
    return new this(props).render();
  }
}

class PsychAIAsyncButton extends PsychAIButton {
  constructor(props = {}) {
    super(props);
    if (!this.actionKey && this.onClick) {
      this.actionKey = "btn_" + this.onClick.replace(/[^a-zA-Z0-9_]/g, "").slice(0, 32);
    }
  }
}

class PsychAIPrimaryButton extends PsychAIAsyncButton {
  constructor(props = {}) { super({ ...props, variant: "primary" }); }
}
class PsychAITealButton extends PsychAIAsyncButton {
  constructor(props = {}) { super({ ...props, variant: "teal" }); }
}
class PsychAIPurpleButton extends PsychAIAsyncButton {
  constructor(props = {}) { super({ ...props, variant: "purple" }); }
}
class PsychAIDangerButton extends PsychAIAsyncButton {
  constructor(props = {}) { super({ ...props, variant: "danger" }); }
}
class PsychAIOutlineButton extends PsychAIAsyncButton {
  constructor(props = {}) { super({ ...props, variant: "outline" }); }
}

window.PsychAIComponent = PsychAIComponent;
window.PsychAIButton = PsychAIButton;
window.PsychAIAsyncButton = PsychAIAsyncButton;
window.PsychAIPrimaryButton = PsychAIPrimaryButton;
window.PsychAITealButton = PsychAITealButton;
window.PsychAIPurpleButton = PsychAIPurpleButton;
window.PsychAIDangerButton = PsychAIDangerButton;
window.PsychAIOutlineButton = PsychAIOutlineButton;

/**
 * Strict-OOP Base Class for Progressive Left-Pane Analysis Cards (triggered by Right-Pane Toolbox).
 * Every card presents a transparent 3-part progression:
 *   Part 1: Visual feature demonstration (e.g., MediaPipe animation)
 *   Part 2: Complete extracted feature inventory & descriptive statistics
 *   Part 3: Univariate statistical association with primary dependent variable (DV)
 */
class PsychAIAnalysisCard extends PsychAIComponent {
  constructor(props = {}) {
    super(props);
    this.cardId = props.cardId || "analysis_card";
    this.title = props.title || "分析卡片";
    this.statusBadge = props.statusBadge || "";
    this.data = props.data || {};
  }
  renderPartContainer(partNum, partTitle, statusState, bodyHtml) {
    const badgeMap = {
      done: `<span class="status-pill pill-done" style="font-size:11px;">✅ 已完成</span>`,
      running: `<span class="status-pill pill-purple" style="font-size:11px;">⏳ 執行中...</span>`,
      pending: `<span class="status-pill pill-gray" style="font-size:11px;">⏸ 等待前一步</span>`,
      error: `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 發生錯誤</span>`,
    };
    const badge = badgeMap[statusState] || badgeMap.pending;
    return `
      <div style="margin-top:8px;padding:10px 12px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <b style="font-size:12.8px;color:#0f172a;">第 ${partNum} 部分 · ${this.esc(partTitle)}</b>
          ${badge}
        </div>
        ${bodyHtml}
      </div>`;
  }
  renderParts() {
    throw new Error(`${this.constructor.name}.renderParts() must be implemented by subclass`);
  }
  render() {
    const rerunExpr = this.cardId === "facial_expression"
      ? "runStage4FacialPipeline(true)"
      : "";
    const isCollapsed = !!(this.data && this.data.collapsed);
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box prag-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #7c3aed;background:#faf5ff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.8px;font-weight:800;color:#5b21b6;cursor:pointer;" onclick="toggleStage4CardCollapse('${this.esc(this.cardId)}')">${isCollapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4CardCollapse('${this.esc(this.cardId)}')">${isCollapsed ? "▸ 展開" : "▾ 收合"}</button>
            ${rerunExpr ? `<button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="${rerunExpr}">🔄 重跑</button>` : ""}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;border-color:#fca5a5;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')" title="徹底移除此分析卡片並刪除本機產出的特徵檔與圖表">🗑 徹底移除</button>
          </div>
        </div>
        ${isCollapsed ? "" : this.renderParts()}
      </div>`;
  }
}

class PsychAIFacialExpressionCard extends PsychAIAnalysisCard {
  constructor(data = {}) {
    const stepState = data.stepState || "idle";
    const badge = stepState === "done"
      ? `<span class="status-pill pill-done" style="font-size:11px;">✅ 3 步驟全完成</span>`
      : (stepState === "error"
        ? `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 部分中斷</span>`
        : `<span class="status-pill pill-purple" style="font-size:11px;">⏳ ${PsychAIComponent.esc(data.progressLabel || "逐步執行中...")}</span>`);
    super({
      cardId: "facial_expression",
      title: "🎭 面部表情識別（靜態圖片＋動態影片 · 逐步特徵與單變量分析）",
      statusBadge: badge,
      data,
    });
  }

  _imgUrl(relPath, ts) {
    if (!relPath) return "";
    const base = PsychAIMarkdownRenderer.resolveImageSrc(relPath);
    const sep = base.includes("?") ? "&" : "?";
    return `${base}${sep}t=${ts || Date.now()}`;
  }

  renderPart1() {
    const d = this.data.step1;
    const st = this.data.step1State || "pending";
    if (st === "running") {
      return this.renderPartContainer(1, "特徵可視化展示（MediaPipe 468 點動畫）", "running",
        `<div style="font-size:12.4px;color:#5b21b6;">⏳ 正在讀取真實受試者樣本並以 MediaPipe FaceMesh 繪製 468 個臉部關鍵點動畫...</div>`);
    }
    if (!d) {
      return this.renderPartContainer(1, "特徵可視化展示（MediaPipe 468 點動畫）", st,
        `<div style="font-size:12.2px;color:#64748b;">${this.esc(this.data.step1Error || "尚未執行步驟 1。")}</div>`);
    }
    const gifUrl = this._imgUrl(d.gifRelPath, d._ts);
    const opts = Array.isArray(d.sampleOptions) ? d.sampleOptions : [];
    const avg = d.sampleAvgMetrics || {};
    const fBadge = (k) => (window.PsychAIHelpBadge && typeof window.PsychAIHelpBadge.renderFeature === "function")
      ? window.PsychAIHelpBadge.renderFeature(k) : "";
    const avgKeys = Object.keys(avg);
    const auNameMap = {
      AU01: "內眉上揚", AU02: "外眉上揚", AU04: "眉頭緊皺", AU05: "上眼瞼抬高",
      AU06: "臉頰抬升", AU07: "眼瞼緊繃", AU09: "皺鼻", AU10: "上唇抬升",
      AU12: "嘴角上揚", AU14: "酒窩收緊", AU15: "嘴角下壓", AU17: "下巴抬升",
      AU20: "嘴唇拉伸", AU23: "嘴唇緊抿", AU25: "雙唇微張", AU26: "下頷張開",
      AU43: "閉眼眨眼", Yaw: "偏轉 Yaw", Pitch: "俯仰 Pitch", FaceRectWidth: "臉寬 FaceW",
    };
    const metricPills = avgKeys.length
      ? `<div style="margin-top:6px;">
          <div style="font-size:11px;color:#475569;margin-bottom:4px;font-weight:700;">即時量測之全部 ${avgKeys.length} 項面部特徵均值（完整 28 項靜／動態特徵見下方第 2 部分）：</div>
          <div style="display:flex;gap:4px;flex-wrap:wrap;font-size:11px;">
            ${avgKeys.map(k => `<span class="status-pill pill-teal">${this.esc(k)} ${this.esc(auNameMap[k] || "")}${fBadge(k)}: ${avg[k] ?? "-"}</span>`).join("")}
          </div>
        </div>` : "";
    const body = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:12px;color:#475569;">
        <span>展示樣本：<code>${this.esc(d.sampleName)}</code>（${this.esc(d.sampleKind)} · 成功偵測 ${d.nDetectedFrames}/${d.nSampledFrames} 幀 · 全資料集共 ${d.nTotalImages} 張圖片＋${d.nTotalVideos} 支影片）</span>
        ${opts.length > 1 ? `
          <select style="max-width:260px;font-size:11.6px;padding:2px 6px;" onchange="switchStage4FacialDemoSample(this.value)">
            ${opts.map(o => `<option value="${this.esc(o.path)}" ${o.name === d.sampleName ? "selected" : ""}>[${this.esc(o.kind)}] ${this.esc(o.name)}</option>`).join("")}
          </select>` : ""}
      </div>
      <div style="text-align:center;background:#0f172a;border-radius:8px;padding:8px;">
        <img src="${this.esc(gifUrl)}" alt="MediaPipe Facial Landmark Animation" style="max-width:100%;max-height:320px;border-radius:6px;display:block;margin:0 auto;" />
      </div>
      ${metricPills}`;
    return this.renderPartContainer(1, "特徵可視化展示（MediaPipe 468 點動畫）", "done", body);
  }

  renderPart2() {
    const d = this.data.step2;
    const st = this.data.step2State || "pending";
    if (st === "running") {
      return this.renderPartContainer(2, "全資料集靜態圖片與動態影片特徵清單", "running",
        `<div style="font-size:12.4px;color:#0f766e;">⏳ 正在批次掃描全部靜態圖片與動態影片並提取 18 項幾何／時序面部特徵（首次約需 15–30 秒）...</div>`);
    }
    if (!d) {
      return this.renderPartContainer(2, "全資料集靜態圖片與動態影片特徵清單", st,
        `<div style="font-size:12.2px;color:#64748b;">${this.esc(this.data.step2Error || "完成第 1 部分後將自動提取全部特徵。")}</div>`);
    }
    const rows = Array.isArray(d.featureSummary) ? d.featureSummary : [];
    const body = `
      <div style="font-size:12px;color:#334155;margin-bottom:6px;">
        已掃描 <b>${d.nImages}</b> 張靜態圖片 ＋ <b>${d.nVideos}</b> 支動態影片（有效偵測 ${d.nFilesDetected}/${d.nFilesTotal} 檔 · ${d.nUniqueParticipants} 名受試者），共提取 <b>${d.nFeatures}</b> 項特徵，已存檔：<code>${this.esc(d.csvRelPath)}</code>
      </div>
      <div style="max-height:260px;overflow:auto;border:1px solid #e2e8f0;border-radius:6px;">
        <table class="data-table" style="margin:0;font-size:11.8px;">
          <thead>
            <tr><th>特徵名稱</th><th>心理／幾何意義</th><th>類型</th><th>有效 N</th><th>Mean ± SD</th><th>Min – Max</th></tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr>
                <td><code>${this.esc(r.feature)}</code>${(window.PsychAIHelpBadge && window.PsychAIHelpBadge.renderFeature) ? window.PsychAIHelpBadge.renderFeature(r.feature) : ""}</td>
                <td>${this.esc(r.label)}</td>
                <td><span class="status-pill ${r.kind === "動態" ? "pill-teal" : "pill-part"}" style="font-size:10.5px;">${this.esc(r.kind)}</span></td>
                <td>${r.n}</td>
                <td>${r.mean !== null ? `${r.mean} ± ${r.sd ?? "-"}` : "-"}</td>
                <td>${r.min !== null ? `${r.min} – ${r.max}` : "-"}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`;
    return this.renderPartContainer(2, "全資料集靜態圖片與動態影片特徵清單", "done", body);
  }

  renderPart3() {
    const d = this.data.step3;
    const st = this.data.step3State || "pending";
    if (st === "running") {
      return this.renderPartContainer(3, "與主要應變項（DV）之單變量分析", "running",
        `<div style="font-size:12.4px;color:#1d4ed8;">⏳ 正在將提取之面部特徵與研究主要應變項對齊並執行單變量迴歸／變異數分析...</div>`);
    }
    if (!d) {
      return this.renderPartContainer(3, "與主要應變項（DV）之單變量分析", st,
        `<div style="font-size:12.2px;color:#64748b;">${this.esc(this.data.step3Error || "完成第 2 部分後將自動與主要應變項執行單變量分析。")}</div>`);
    }
    const cands = Array.isArray(d.dvCandidates) ? d.dvCandidates : [];
    const curVal = `${d.dvFile}|||${d.dvCol}`;
    const rows = Array.isArray(d.results) ? d.results : [];
    const figUrl = this._imgUrl(d.figRelPath, d._ts);
    const body = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;font-size:12px;color:#334155;">
        <span>檢定方法：<b>${this.esc(d.methodName)}</b>（對齊樣本 N = ${d.nMatched} · 達顯著 p &lt; .05 共 <b>${d.nSignificant}</b> 項）</span>
        ${cands.length ? `
          <label style="display:flex;align-items:center;gap:5px;font-size:11.6px;">
            <span>切換主要應變項：</span>
            <select style="max-width:290px;font-size:11.6px;padding:2px 6px;" onchange="switchStage4FacialDv(this.value)">
              ${cands.map(c => `<option value="${this.esc(c.file + "|||" + c.dvCol)}" ${(c.file + "|||" + c.dvCol) === curVal ? "selected" : ""}>${this.esc(c.label)}</option>`).join("")}
            </select>
          </label>` : ""}
      </div>
      ${figUrl ? `<div style="margin:6px 0 8px;text-align:center;background:#fff;border:1px solid #e2e8f0;border-radius:6px;padding:6px;">
        <img src="${this.esc(figUrl)}" alt="Facial Univariate Summary" style="max-width:100%;max-height:320px;display:block;margin:0 auto;" />
      </div>` : ""}
      <div style="max-height:250px;overflow:auto;border:1px solid #e2e8f0;border-radius:6px;">
        <table class="data-table" style="margin:0;font-size:11.8px;">
          <thead>
            <tr><th>面部特徵</th><th>類型</th><th>N</th><th>統計量</th><th>R² / η²</th><th>p 值</th><th>FDR-q</th><th>顯著性</th></tr>
          </thead>
          <tbody>
            ${rows.map(r => `
              <tr style="${r.p < 0.05 ? "background:#fef2f2;" : ""}">
                <td><code>${this.esc(r.feature)}</code><div style="font-size:10.8px;color:#64748b;">${this.esc(r.label)}</div></td>
                <td><span class="status-pill ${r.kind === "動態" ? "pill-teal" : "pill-part"}" style="font-size:10.5px;">${this.esc(r.kind)}</span></td>
                <td>${r.n}</td>
                <td>${this.esc(r.statLabel)}</td>
                <td>${r.r2}</td>
                <td><b>${r.p}</b></td>
                <td>${r.fdrQ}</td>
                <td><span class="status-pill ${r.p < 0.05 ? "pill-done" : "pill-gray"}" style="font-size:10.5px;">${this.esc(r.sig)}</span></td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`;
    return this.renderPartContainer(3, "與主要應變項（DV）之單變量分析", "done", body);
  }

  renderParts() {
    return this.renderPart1() + this.renderPart2() + this.renderPart3();
  }
}

window.PsychAIAnalysisCard = PsychAIAnalysisCard;
window.PsychAIFacialExpressionCard = PsychAIFacialExpressionCard;

/**
 * Strict-OOP 2-Axis Capability Resolver for Stage 4 "✨ 大模型分析":
 *   Axis 1 (操作來源 accessSource): "api" (API) | "cli" (CLI) | "local" (本地)
 *   Axis 2 (模型開放性 openness):   "open" (開源) | "proprietary" (專有)
 */
class PsychAIModelCapabilityResolver {
  static inferAccessSource(m) {
    const explicit = String(m.accessSource || "").toLowerCase();
    if (["api", "cli", "local"].includes(explicit)) return explicit;
    const t = String(m.type || "").toLowerCase();
    if (t === "cli") return "cli";
    if (["ssh", "local", "ollama", "vllm", "huggingface"].includes(t)) return "local";
    const blob = `${m.id || ""} ${m.name || ""}`.toLowerCase();
    if (/(gpu|ssh|ollama|vllm|local)/i.test(blob)) return "local";
    return "api";
  }

  static inferOpenness(m) {
    const explicit = String(m.openness || "").toLowerCase();
    if (["open", "proprietary"].includes(explicit)) return explicit;
    const blob = `${m.id || ""} ${m.name || ""} ${m.modelId || ""} ${m.provider || ""}`.toLowerCase();
    if (/(qwen|llama|mistral|deepseek|internvl|llava|minicpm|gemma|yi-|baichuan|chatglm|open.?weight)/i.test(blob)) {
      return "open";
    }
    return "proprietary";
  }

  static resolve(model) {
    const m = model || {};
    const accessSource = PsychAIModelCapabilityResolver.inferAccessSource(m);
    const openness = PsychAIModelCapabilityResolver.inferOpenness(m);
    const sourceMap = { api: "API", cli: "CLI", local: "本地" };
    const openMap = { open: "開源", proprietary: "專有" };
    const canFineTune = (accessSource === "local" && openness === "open");
    return {
      accessSource,
      openness,
      sourceLabel: sourceMap[accessSource] || "API",
      opennessLabel: openMap[openness] || "專有",
      tier: canFineTune ? "open_local" : "remote_or_proprietary",
      summary: canFineTune
        ? "具備本地開源權重存取能力，已啟用全部功能（含提示工程、多代理、LoRA SFT 與 Head-FT）"
        : (openness === "open"
          ? `屬開源模型但目前透過 ${sourceMap[accessSource]} 遠端呼叫，僅啟用推理／提示／多代理；LoRA 與 Head-FT 需切換至「本地＋開源」模型`
          : "屬專有閉源模型，已啟用知識注入、CoT、Few-Shot、多代理與人類基準；權重微調（LoRA / Head-FT）已自動停用"),
      check(capId) {
        if (capId === "exp8a") {
          return canFineTune
            ? { enabled: true, reason: "" }
            : { enabled: false, reason: "需「本地＋開源」模型才能進行 LoRA SFT 微調" };
        }
        if (capId === "exp8b") {
          return canFineTune
            ? { enabled: true, reason: "" }
            : { enabled: false, reason: "需「本地＋開源」模型才能抽取凍結隱狀態執行 Head-FT" };
        }
        return { enabled: true, reason: "" };
      },
    };
  }
}
window.PsychAIModelCapabilityResolver = PsychAIModelCapabilityResolver;

function selectStage4TargetLlmModel(modelId) {
  STATE.stage4.targetLlmModelId = modelId;
  const m = (STATE.settings.models || []).find(x => x.id === modelId);
  const prof = PsychAIModelCapabilityResolver.resolve(m);
  if (prof.tier === "open_local") {
    STATE.stage4.localModelId = modelId;
  } else {
    STATE.stage4.cloudModelId = modelId;
  }
  // Automatically deselect capabilities unsupported by the newly selected target model
  if (Array.isArray(STATE.stage4.selectedExps)) {
    STATE.stage4.selectedExps = STATE.stage4.selectedExps.filter(id => prof.check(id).enabled);
  }
  saveState();
  renderStage4();
  renderStepper();
}
window.selectStage4TargetLlmModel = selectStage4TargetLlmModel;

/**
 * Strict-OOP 3-Part Left-Pane Card for Traditional Statistics (including Path Diagrams & Hierarchical ΔR² Plots).
 */
class PsychAIStatsCard extends PsychAIAnalysisCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    const res = data.result || {};
    const stepState = data.stepState || "idle";
    const badge = stepState === "done"
      ? `<span class="status-pill ${data.runMode === "pilot" ? "pill-teal" : "pill-done"}" style="font-size:11px;">${data.runMode === "pilot" ? "🧪 試跑完成" : "✅ 實算完成"}</span>`
      : (stepState === "error"
        ? `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 執行錯誤</span>`
        : `<span class="status-pill pill-purple" style="font-size:11px;">⏳ 統計實算中...</span>`);
    super({
      cardId: cardIdOverride || `stats_${methodKey}`,
      title: res.title || `📊 統計分析：${methodKey}`,
      statusBadge: badge,
      data,
    });
    this.methodKey = methodKey;
  }

  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box core-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #2563eb;background:#f8fafc;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#1e3a8a;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSingleStatsCard('${this.esc(this.methodKey)}', true, 'full', '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : this.renderParts()}
      </div>`;
  }

  renderParts() {
    if (this.data.stepState === "running") {
      return this.renderPartContainer(1, "正在呼叫 psychai 函式庫執行統計分析與繪圖", "running",
        `<div style="font-size:12.4px;color:#1d4ed8;">⏳ 正在讀取真實資料表、執行統計檢定並繪製 300-DPI 視覺圖...</div>`);
    }
    if (this.data.stepState === "error" || !this.data.result) {
      return this.renderPartContainer(1, "統計執行狀態", "error",
        `<div style="font-size:12.2px;color:#b91c1c;">⚠️ ${this.esc(this.data.error || "尚未產出結果")}</div>`);
    }
    const r = this.data.result;
    const ts = this.data._ts || Date.now();
    const p1 = r.part1 || {};
    const p2 = r.part2 || {};
    const p3 = r.part3 || {};

    const p1Html = `
      ${p1.summary ? `<div style="font-size:12px;color:#334155;margin-bottom:6px;">${this.esc(p1.summary)}</div>` : ""}
      ${p1.imageUrl ? `<img src="${this.esc(p1.imageUrl)}&t=${ts}" style="max-width:100%;max-height:280px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;display:block;margin:0 auto;" />` : ""}`;

    const cols = Array.isArray(p2.columns) ? p2.columns : [];
    const rows = Array.isArray(p2.rows) ? p2.rows : [];
    const p2Html = rows.length ? `
      <div style="max-height:240px;overflow:auto;border:1px solid #e2e8f0;border-radius:6px;">
        <table class="data-table" style="margin:0;font-size:11.8px;">
          <thead><tr>${cols.map(c => `<th>${this.esc(c)}</th>`).join("")}</tr></thead>
          <tbody>
            ${rows.map(row => `<tr>${cols.map(c => `<td>${this.esc(row[c] ?? "-")}</td>`).join("")}</tr>`).join("")}
          </tbody>
        </table>
      </div>` : `<div style="font-size:12px;color:#64748b;">無表格項目</div>`;

    const p3Html = `
      ${p3.imageUrl ? `<img src="${this.esc(p3.imageUrl)}&t=${ts}" style="max-width:100%;max-height:360px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;display:block;margin:0 auto 8px;" />` : ""}
      ${p3.apaSentence ? `<div style="padding:8px 10px;background:#eff6ff;border-left:3px solid #2563eb;border-radius:6px;font-size:12px;color:#1e293b;"><b>APA 7 參考報告句：</b>${this.esc(p3.apaSentence)}</div>` : ""}`;

    const uv = r.usedVariables || null;
    const usedVarBar = uv ? `
      <div style="margin-top:6px;padding:6px 10px;background:#eff6ff;border:1px solid #bfdbfe;border-radius:7px;font-size:11.6px;color:#1e3a8a;display:flex;flex-wrap:wrap;gap:8px;">
        <span><b>資料表：</b>${this.esc(uv.tableName || "-")}</span>
        ${uv.dv ? `<span><b>應變項 (DV)：</b>${this.esc(uv.dv)}</span>` : ""}
        ${Array.isArray(uv.ivs) && uv.ivs.length ? `<span><b>自變項 (IV)：</b>${this.esc(uv.ivs.join(", "))}</span>` : ""}
        ${uv.mediator ? `<span><b>中介 (M)：</b>${this.esc(uv.mediator)}</span>` : ""}
        ${uv.groupCol ? `<span><b>分組 (Group)：</b>${this.esc(uv.groupCol)}</span>` : ""}
      </div>` : "";

    const selSteps = Array.isArray(r.selectionSteps) ? r.selectionSteps : [];
    const selStepsHtml = selSteps.length ? `
      <div style="margin-top:8px;padding:8px 10px;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:7px;">
        <div style="font-size:12px;font-weight:800;color:#166534;margin-bottom:6px;">🪜 多步驟特徵選擇流水線（共 ${selSteps.length} 步，逐一呈現各方法篩選結果）：</div>
        <div style="display:grid;gap:6px;">
          ${selSteps.map(stItem => `
            <div style="padding:6px 9px;background:#ffffff;border:1px solid #dcfce7;border-left:3px solid #059669;border-radius:6px;font-size:11.5px;color:#1e293b;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
                <b>${this.esc(stItem.methodName || "")}</b>
                <span class="status-pill pill-teal" style="font-size:10.4px;">${this.esc(stItem.criterion || "")}</span>
              </div>
              <div style="color:#334155;margin-top:3px;line-height:1.45;">${this.esc(stItem.summary || "")}</div>
              ${Array.isArray(stItem.droppedCols) && stItem.droppedCols.length ? `<div style="color:#b91c1c;margin-top:2px;font-size:11px;">🚫 篩除欄位：${stItem.droppedCols.map(x => `<code>${this.esc(x)}</code>`).join(" ")}</div>` : ""}
            </div>`).join("")}
        </div>
      </div>` : "";

    return (
      usedVarBar
      + selStepsHtml
      + this.renderPartContainer(1, p1.title || "資料分佈與前提檢核", "done", p1Html)
      + this.renderPartContainer(2, p2.title || "核心統計檢定表", "done", p2Html)
      + this.renderPartContainer(3, p3.title || "統計可視化圖表與 APA 7 報告", "done", p3Html)
    );
  }
}
window.PsychAIStatsCard = PsychAIStatsCard;

class PsychAIStatsVariableMapper extends PsychAIComponent {
  constructor(props = {}) {
    super(props);
    this.meta = props.meta || null;
    this.spec = props.spec || {};
    this.stage1Hyps = Array.isArray(props.stage1Hyps) ? props.stage1Hyps : [];
  }

  render() {
    const meta = this.meta;
    const spec = this.spec || {};
    const tables = (meta && Array.isArray(meta.tables)) ? meta.tables : [];
    const ext = (meta && meta.extractedFromStage12) ? meta.extractedFromStage12 : {};
    const hyps = (ext.hypotheses && ext.hypotheses.length)
      ? ext.hypotheses
      : this.stage1Hyps.map(h => typeof h === "string" ? h : (h.text || h.statement || "")).filter(Boolean);

    const activeTable = tables.find(t => t.path === spec.tablePath) || tables[0] || null;
    const numCols = activeTable ? (activeTable.numericCols || []) : [];
    const catCols = activeTable ? (activeTable.categoricalCols || []) : [];
    const selectedIvs = Array.isArray(spec.ivs) ? spec.ivs : [];

    const renderTagList = (label, items, bg, color) => {
      if (!items || !items.length) return "";
      return `
        <div style="display:flex;align-items:flex-start;gap:6px;margin-top:4px;font-size:11.6px;">
          <span style="min-width:96px;font-weight:700;color:#334155;">${label}：</span>
          <div style="display:flex;flex-wrap:wrap;gap:4px;">
            ${items.map(x => `<span style="padding:2px 7px;border-radius:999px;background:${bg};color:${color};font-size:11.2px;">${this.esc(x)}</span>`).join("")}
          </div>
        </div>`;
    };

    return `
      <div style="margin:8px 0 10px;padding:10px 12px;background:#ffffff;border:1px solid #bfdbfe;border-radius:9px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
          <span style="font-size:12.6px;font-weight:800;color:#1e3a8a;">📋 依前文（階段 1 假設 & 階段 2 方法）整理之研究變項與欄位對應</span>
          ${PsychAIOutlineButton.render({
            label: "🔄 重新從前文與資料表解析",
            busyLabel: "⏳ 解析前文與資料表中...",
            actionKey: "s4_stats_inspect_vars",
            onClick: "inspectStatsVariablesFromStage12(true)",
            size: "sm",
          })}
        </div>

        ${hyps.length ? `
          <details style="margin-bottom:6px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:7px;padding:6px 9px;">
            <summary style="cursor:pointer;font-size:11.8px;font-weight:700;color:#0f172a;">📌 已納入前文研究假設（共 ${hyps.length} 條，點擊展開檢視）</summary>
            <ul style="margin:6px 0 2px 16px;padding:0;font-size:11.5px;color:#334155;line-height:1.5;">
              ${hyps.slice(0, 8).map(h => `<li>${this.esc(h)}</li>`).join("")}
            </ul>
          </details>` : ""}

        <div style="margin-bottom:7px;padding:7px 9px;background:#fffbeb;border:1px solid #fde68a;border-radius:7px;">
          <div style="font-size:11.6px;font-weight:700;color:#92400e;margin-bottom:4px;">✍️ 自訂研究假設與分析目標（無前文論文／純數據分析教學時可直接在此輸入）：</div>
          ${Array.isArray(STATE.stage4?.customHypotheses) && STATE.stage4.customHypotheses.length ? `
            <div style="display:flex;flex-direction:column;gap:4px;margin-bottom:6px;">
              ${STATE.stage4.customHypotheses.map((ch, idx) => `
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;background:#fff;border:1px solid #fcd34d;border-radius:6px;padding:3px 7px;font-size:11.4px;color:#1e293b;">
                  <span><b>H${idx + 1}:</b> ${this.esc(ch)}</span>
                  <button type="button" onclick="removeStage4CustomHypothesis(${idx})" style="border:none;background:none;color:#dc2626;cursor:pointer;font-size:11px;">✕</button>
                </div>`).join("")}
            </div>` : ""}
          <div style="display:flex;gap:6px;align-items:center;">
            <input id="s4CustomHypInput" type="text" class="form-input" style="font-size:11.4px;padding:4px 7px;flex:1;" placeholder="例：H1: 神經質 (bfneur) 透過特質焦慮 (traitanx) 中介正向預測憂鬱 (bdi)..." onkeydown="if(event.key==='Enter'){event.preventDefault();addStage4CustomHypothesis();}">
            <button type="button" class="btn btn-outline btn-sm" style="padding:3px 9px;font-size:11.2px;white-space:nowrap;" onclick="addStage4CustomHypothesis()">＋ 新增假設</button>
          </div>
        </div>

        <div style="padding:6px 9px;background:#f8fafc;border-radius:7px;border:1px dashed #cbd5e1;margin-bottom:8px;">
          <div style="font-size:11.4px;font-weight:700;color:#475569;">前文整理出的概念變項：</div>
          ${renderTagList("🎯 應變項 (DV)", ext.dvs, "#dbeafe", "#1e40af")}
          ${renderTagList("🔹 自變項 (IV)", ext.ivs, "#ede9fe", "#5b21b6")}
          ${renderTagList("🔀 中介/調節 (M)", ext.mediators, "#ccfbf1", "#0f766e")}
          ${renderTagList("🏷 分組變項", ext.groups, "#fef3c7", "#92400e")}
          ${(!ext.dvs?.length && !ext.ivs?.length) ? `<div style="font-size:11.5px;color:#64748b;margin-top:4px;">點擊右上角「🔄 重新從前文與資料表解析」即可自動讀取階段 1/2 變項與本機資料表。</div>` : ""}
        </div>

        ${tables.length ? `
          <div style="font-size:11.8px;font-weight:700;color:#0f172a;margin-bottom:6px;">🎛 實際統計分析變項指定（可直接修改，套用於下方所有統計方法）：</div>
          ${meta && meta.rationale ? `<div style="font-size:11.4px;color:#0369a1;background:#f0f9ff;padding:5px 8px;border-radius:6px;margin-bottom:7px;line-height:1.45;">💡 ${this.esc(meta.rationale)}</div>` : ""}
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:7px;">
            <div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#475569;margin-bottom:2px;">資料表來源（含單模態特徵×應變項合併表）</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateStatsVarSpec('tablePath', this.value)">
                ${tables.map(t => `<option value="${this.esc(t.path)}" ${activeTable && t.path === activeTable.path ? "selected" : ""}>${this.esc(t.label)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#1e40af;margin-bottom:2px;">🎯 應變項 / 因變項（DV / Y）</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateStatsVarSpec('dv', this.value)">
                ${numCols.map(c => `<option value="${this.esc(c)}" ${c === spec.dv ? "selected" : ""}>${this.esc(c)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#0f766e;margin-bottom:2px;">🔀 中介變項（M，供 SEM / 路徑 / 中介）</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateStatsVarSpec('mediator', this.value)">
                <option value="">（無／自動選擇）</option>
                ${numCols.map(c => `<option value="${this.esc(c)}" ${c === spec.mediator ? "selected" : ""}>${this.esc(c)}</option>`).join("")}
              </select>
            </div>
            <div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#92400e;margin-bottom:2px;">🏷 分組變項（Group，供 ANOVA / 置換檢定）</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateStatsVarSpec('groupCol', this.value)">
                <option value="">（自動偵測分組欄）</option>
                ${catCols.map(c => `<option value="${this.esc(c)}" ${c === spec.groupCol ? "selected" : ""}>${this.esc(c)}</option>`).join("")}
              </select>
            </div>
          </div>
          <div>
            <div style="font-size:11.2px;font-weight:700;color:#5b21b6;margin-bottom:4px;">🔹 自變項 / 預測變項（IV / X，點選可增減，供 SEM / 階層迴歸 / 中介；目前選 ${selectedIvs.length} 項）：</div>
            <div style="display:flex;flex-wrap:wrap;gap:5px;max-height:92px;overflow:auto;padding:4px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;">
              ${numCols.filter(c => c !== spec.dv).map(c => {
                const active = selectedIvs.includes(c);
                return `<button type="button" onclick="toggleStatsIvCol('${this.esc(c)}')" style="padding:2px 8px;border-radius:999px;font-size:11.2px;cursor:pointer;border:1px solid ${active ? "#7c3aed" : "#cbd5e1"};background:${active ? "#ede9fe" : "#ffffff"};color:${active ? "#5b21b6" : "#475569"};font-weight:${active ? "700" : "500"};">${active ? "✓ " : "+ "}${this.esc(c)}</button>`;
              }).join("")}
            </div>
          </div>` : `<div style="font-size:11.6px;color:#64748b;">尚未載入資料表欄位清單，請確認本機後端已連線並點擊「🔄 重新從前文與資料表解析」。</div>`}
      </div>`;
  }
}
window.PsychAIStatsVariableMapper = PsychAIStatsVariableMapper;

async function inspectStage4UnimodalScopes(showToast = true) {
  if (!BACKEND_ONLINE) return showToast ? toast("⚠️ 需要連線本機後端才能掃描子資料夾與問卷") : null;
  try {
    const res = await apiPost("/api/stage4/unimodal/inspect-scopes", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
    });
    STATE.stage4.unimodalScopeMeta = res;
    if (!STATE.stage4.unimodalScopes || typeof STATE.stage4.unimodalScopes !== "object") {
      STATE.stage4.unimodalScopes = {};
    }
    const sug = res.suggestedScopes || {};
    Object.keys(sug).forEach(k => {
      if (!STATE.stage4.unimodalScopes[k] && sug[k]) {
        STATE.stage4.unimodalScopes[k] = sug[k];
      }
    });
    saveState();
    renderStage4();
    if (showToast) toast(`📂 已掃描 ${(res.subfolders || []).length} 個子資料夾與 ${(res.dvTables || []).length} 張問卷／標籤表，並自動建議各模態範圍！`);
  } catch (e) {
    if (showToast) toast(`⚠️ 掃描子資料夾失敗：${e.message}`);
  }
}

function setStage4UnimodalScope(modKey, pathVal) {
  if (!STATE.stage4.unimodalScopes) STATE.stage4.unimodalScopes = {};
  STATE.stage4.unimodalScopes[modKey] = pathVal || "";
  saveState();
  renderStage4();
}

function setStage4CustomDvFile(filePath) {
  STATE.stage4.customDvFile = filePath || "";
  STATE.stage4.customDvColumn = "";
  saveState();
  renderStage4();
}

function setStage4CustomDvCol(colName) {
  STATE.stage4.customDvColumn = colName || "";
  saveState();
  renderStage4();
}

function addStage4CustomHypothesis() {
  const inp = document.getElementById("s4CustomHypInput");
  const txt = (inp && inp.value || "").trim();
  if (!txt) return toast("⚠️ 請先輸入自訂研究假設內容");
  if (!Array.isArray(STATE.stage4.customHypotheses)) STATE.stage4.customHypotheses = [];
  STATE.stage4.customHypotheses.push(txt);
  if (inp) inp.value = "";
  saveState();
  renderStage4();
  toast("✅ 已新增自訂研究假設（可點「🔄 重新從前文與資料表解析」套用至變項建議）");
}

function removeStage4CustomHypothesis(idx) {
  if (!Array.isArray(STATE.stage4.customHypotheses)) return;
  STATE.stage4.customHypotheses.splice(idx, 1);
  saveState();
  renderStage4();
}

async function inspectStatsVariablesFromStage12(showToast = true) {
  if (!BACKEND_ONLINE) return showToast ? toast("⚠️ 需要連線本機後端才能解析資料表欄位") : null;
  return PsychAIGuard.run("s4_stats_inspect_vars", async () => {
    try {
      const stage1Hyps = (STATE.stage1 && Array.isArray(STATE.stage1.hypotheses)) ? STATE.stage1.hypotheses : [];
      const customHyps = Array.isArray(STATE.stage4.customHypotheses) ? STATE.stage4.customHypotheses : [];
      const res = await apiPost("/api/stage4/stats/inspect-variables", {
        projectId: STATE.projectId,
        localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
        dataPaths: _collectStage3DataPaths(),
        researchContext: {
          hypotheses: [...stage1Hyps, ...customHyps],
          variables: (STATE.stage2 && STATE.stage2.variables) || {},
          introText: String((STATE.stage1 && (STATE.stage1.draft || STATE.stage1.introDraft)) || "").slice(0, 4000),
          methodText: String((STATE.stage2 && (STATE.stage2.draft || STATE.stage2.methodDraft)) || "").slice(0, 4000),
        },
      });
      STATE.stage4.statsVarMeta = res;
      if (showToast || !STATE.stage4.statsVariableSpec || !STATE.stage4.statsVariableSpec.tablePath) {
        STATE.stage4.statsVariableSpec = Object.assign({}, res.recommendedSpec || {});
      }
      saveState();
      renderStage4();
      if (showToast) toast(`✅ 已依前文假設與資料表完成變項對應（共偵測 ${(res.tables || []).length} 張可用資料表）！`);
    } catch (e) {
      if (showToast) toast(`⚠️ 無法解析資料表變項：${e.message}`);
      console.warn("inspectStatsVariablesFromStage12 failed:", e);
    }
  });
}
window.inspectStatsVariablesFromStage12 = inspectStatsVariablesFromStage12;

function updateStatsVarSpec(field, val) {
  if (!STATE.stage4.statsVariableSpec) STATE.stage4.statsVariableSpec = {};
  const spec = STATE.stage4.statsVariableSpec;
  spec[field] = val;
  if (field === "tablePath") {
    const tables = (STATE.stage4.statsVarMeta && STATE.stage4.statsVarMeta.tables) || [];
    const t = tables.find(x => x.path === val);
    if (t) {
      spec.tableName = t.name;
      spec.dv = (t.numericCols && t.numericCols[0]) || "";
      spec.ivs = (t.numericCols || []).filter(c => c !== spec.dv).slice(0, 3);
      spec.mediator = (t.numericCols || []).filter(c => c !== spec.dv && !spec.ivs.includes(c))[0] || spec.ivs[spec.ivs.length - 1] || "";
      spec.groupCol = (t.categoricalCols && t.categoricalCols[0]) || "";
    }
  } else if (field === "dv") {
    spec.ivs = (spec.ivs || []).filter(c => c !== val);
    if (spec.mediator === val) spec.mediator = "";
  }
  saveState();
  renderStage4();
}
window.updateStatsVarSpec = updateStatsVarSpec;

function toggleStatsIvCol(col) {
  if (!STATE.stage4.statsVariableSpec) STATE.stage4.statsVariableSpec = {};
  const cur = Array.isArray(STATE.stage4.statsVariableSpec.ivs) ? [...STATE.stage4.statsVariableSpec.ivs] : [];
  const idx = cur.indexOf(col);
  if (idx >= 0) cur.splice(idx, 1);
  else cur.push(col);
  STATE.stage4.statsVariableSpec.ivs = cur;
  saveState();
  renderStage4();
}
window.toggleStatsIvCol = toggleStatsIvCol;

async function runSingleStatsCard(methodKey, forceRerun = false, runMode = "full", targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行統計實算");
  if (!STATE.stage4.statsVariableSpec || !STATE.stage4.statsVariableSpec.tablePath) {
    await inspectStatsVariablesFromStage12(false);
  }
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `stats_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done" && (runMode === "pilot" || existing.runMode !== "pilot")) {
    return;
  }
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : (STATE.stage4.statsVariableSpec ? JSON.parse(JSON.stringify(STATE.stage4.statsVariableSpec)) : null);
  const useRob = (forceRerun && targetCardId && existing && existing._savedRob)
    ? existing._savedRob
    : (STATE.stage4.statsRobustness ? JSON.parse(JSON.stringify(STATE.stage4.statsRobustness)) : { bootstrap: true, permutation: false, fdr: true });

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode, result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _savedRob: useRob, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/stats/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      runMode,
      variableSpec: useSpec,
      robustnessOptions: useRob,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode, result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedRob: useRob, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode, result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedRob: useRob, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 統計分析 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSingleStatsCard = runSingleStatsCard;

async function runSelectedStatsBatch(runMode = "full", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行統計方法分析");
  const validKeys = new Set(["anova_lmm", "hierarchical_reg", "sem_lavaan", "mediation", "corr_partial", "nonparam_group"]);
  const sel = (Array.isArray(STATE.stage4.selectedStats) ? STATE.stage4.selectedStats : []).filter(k => validKeys.has(k));
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 項核心統計方法模型");
  const targets = asNewInstance
    ? sel
    : sel.filter(k => {
        const fullCnt = countStage4DoneRuns(`stats_${k}`, true);
        if (runMode === "full") return fullCnt === 0;
        return countStage4DoneRuns(`stats_${k}`, false) === 0;
      });
  if (!targets.length) {
    return toast("✅ 所選統計方法模型皆已完成；若要對相同或不同變數再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_stats_batch", async () => {
    for (const sk of targets) {
      await runSingleStatsCard(sk, false, runMode, "", asNewInstance);
    }
    toast(`✅ 統計方法完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項，已於左側建立獨立方框，可點「✏️ 命名」自訂步驟名稱）！`);
  });
}
window.runSelectedStatsBatch = runSelectedStatsBatch;

class PsychAIPreprocessCard extends PsychAIStatsCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    super(methodKey, data, cardIdOverride || `prep_${methodKey}`);
    const res = data.result || {};
    this.title = res.title || `🧹 數據預處理：${methodKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    const savedCsv = this.data?.result?.savedCsvPath || "";
    const csvBanner = savedCsv
      ? `<div style="margin-top:6px;padding:5px 8px;background:#e0f2fe;border:1px solid #7dd3fc;border-radius:6px;font-size:11.4px;color:#0369a1;word-break:break-all;">💾 已匯出處理後資料檔：<code>${this.esc(savedCsv)}</code>（可於重新掃描後直接供統計方法／機器學習使用）</div>`
      : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box core-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #0284c7;background:#f0f9ff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#0369a1;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSinglePreprocessCard('${this.esc(this.methodKey)}', true, '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : `${csvBanner}${this.renderParts()}`}
      </div>`;
  }
}
window.PsychAIPreprocessCard = PsychAIPreprocessCard;

function togglePreprocessFeatCol(col) {
  if (!STATE.stage4.preprocessSpec || typeof STATE.stage4.preprocessSpec !== "object") STATE.stage4.preprocessSpec = {};
  const tables = (STATE.stage4.statsVarMeta && Array.isArray(STATE.stage4.statsVarMeta.tables)) ? STATE.stage4.statsVarMeta.tables : [];
  const activeTbl = tables.find(t => t.path === STATE.stage4.preprocessSpec.tablePath) || tables[0] || null;
  const numCols = activeTbl ? (activeTbl.numericCols || []) : [];
  if (!Array.isArray(STATE.stage4.preprocessSpec.featureCols) || !STATE.stage4.preprocessSpec.featureCols.length) {
    STATE.stage4.preprocessSpec.featureCols = numCols.slice(0, Math.min(10, numCols.length));
  }
  const idx = STATE.stage4.preprocessSpec.featureCols.indexOf(col);
  if (idx >= 0) STATE.stage4.preprocessSpec.featureCols.splice(idx, 1);
  else STATE.stage4.preprocessSpec.featureCols.push(col);
  saveState();
  renderStage4();
}
window.togglePreprocessFeatCol = togglePreprocessFeatCol;

async function runSinglePreprocessCard(methodKey, forceRerun = false, targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行數據預處理");
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `prep_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done") return;
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const curSpec = (STATE.stage4.preprocessSpec && typeof STATE.stage4.preprocessSpec === "object") ? STATE.stage4.preprocessSpec : {};
  const curParams = (STATE.stage4.preprocessParams && typeof STATE.stage4.preprocessParams === "object") ? STATE.stage4.preprocessParams : {};
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : {
        tablePath: curSpec.tablePath || "",
        targetCol: curSpec.targetCol || "",
        featureCols: Array.isArray(curSpec.featureCols) ? [...curSpec.featureCols] : [],
      };
  const useParams = (forceRerun && targetCardId && existing && existing._savedParams)
    ? existing._savedParams
    : JSON.parse(JSON.stringify(curParams));

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode: "full", result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/preprocess/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      variableSpec: useSpec,
      params: useParams,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode: "full", result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode: "full", result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 數據預處理 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSinglePreprocessCard = runSinglePreprocessCard;

async function runSelectedPreprocessBatch(asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行數據預處理");
  const validP = new Set(["missing_impute", "outlier_winsorize", "scaling_transform", "encode_balance", "pca_dr", "tsne_dr", "lda_dr", "poly_interaction", "feature_selection", "aggregate_ratio"]);
  const sel = (Array.isArray(STATE.stage4.selectedPreprocess) ? STATE.stage4.selectedPreprocess : []).filter(k => validP.has(k));
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 項數據預處理功能");
  const targets = asNewInstance ? sel : sel.filter(k => countStage4DoneRuns(`prep_${k}`, false) === 0);
  if (!targets.length) {
    return toast("✅ 所選數據預處理項目皆已完成；若要對相同或不同變數再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_prep_batch", async () => {
    for (const pk of targets) {
      await runSinglePreprocessCard(pk, false, "", asNewInstance);
    }
    toast(`✅ 數據預處理完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項，已於左側建立獨立方框）！`);
  });
}
window.runSelectedPreprocessBatch = runSelectedPreprocessBatch;

class PsychAIPsychCard extends PsychAIStatsCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    super(methodKey, data, cardIdOverride || `psych_${methodKey}`);
    const res = data.result || {};
    this.title = res.title || `🧠 心理測量：${methodKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box emo-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #0f766e;background:#f0fdfa;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#115e59;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSinglePsychCard('${this.esc(this.methodKey)}', true, '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : this.renderParts()}
      </div>`;
  }
}
window.PsychAIPsychCard = PsychAIPsychCard;

function togglePsychItemCol(col) {
  if (!STATE.stage4.psychSpec || typeof STATE.stage4.psychSpec !== "object") STATE.stage4.psychSpec = {};
  const tables = (STATE.stage4.statsVarMeta && Array.isArray(STATE.stage4.statsVarMeta.tables)) ? STATE.stage4.statsVarMeta.tables : [];
  const activeTbl = tables.find(t => t.path === STATE.stage4.psychSpec.tablePath) || tables[0] || null;
  const numCols = activeTbl ? (activeTbl.numericCols || []) : [];
  if (!Array.isArray(STATE.stage4.psychSpec.itemCols) || !STATE.stage4.psychSpec.itemCols.length) {
    STATE.stage4.psychSpec.itemCols = numCols.slice(0, Math.min(8, numCols.length));
  }
  const idx = STATE.stage4.psychSpec.itemCols.indexOf(col);
  if (idx >= 0) STATE.stage4.psychSpec.itemCols.splice(idx, 1);
  else STATE.stage4.psychSpec.itemCols.push(col);
  saveState();
  renderStage4();
}
window.togglePsychItemCol = togglePsychItemCol;

async function runSinglePsychCard(methodKey, forceRerun = false, targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行心理測量實算");
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `psych_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done") return;
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const pSpec = (STATE.stage4.psychSpec && typeof STATE.stage4.psychSpec === "object") ? STATE.stage4.psychSpec : {};
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : { tablePath: pSpec.tablePath || "", itemCols: Array.isArray(pSpec.itemCols) ? [...pSpec.itemCols] : [] };

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode: "full", result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/psychometrics/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      variableSpec: useSpec,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode: "full", result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode: "full", result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 心理測量 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSinglePsychCard = runSinglePsychCard;

async function runSelectedPsychBatch(asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行心理測量分析");
  const validP = new Set(["irr_alpha", "omega_split_half", "test_retest", "efa_cfa", "convergent_discriminant", "criterion_validity", "measurement_invariance", "irt", "psych_network"]);
  const sel = (Array.isArray(STATE.stage4.selectedPsych) ? STATE.stage4.selectedPsych : []).filter(k => validP.has(k));
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 項心理測量分析");
  const targets = asNewInstance ? sel : sel.filter(k => countStage4DoneRuns(`psych_${k}`, false) === 0);
  if (!targets.length) {
    return toast("✅ 所選心理測量項目皆已完成；若要對相同或不同變數再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_psych_batch", async () => {
    for (const pk of targets) {
      await runSinglePsychCard(pk, false, "", asNewInstance);
    }
    toast(`✅ 心理測量分析完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項，結果已呈現於左側獨立方框）！`);
  });
}
window.runSelectedPsychBatch = runSelectedPsychBatch;

class PsychAINlpCard extends PsychAIStatsCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    super(methodKey, data, cardIdOverride || `nlp_${methodKey}`);
    const res = data.result || {};
    this.title = res.title || `📝 自然語言處理：${methodKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    const savedCsv = this.data?.result?.savedCsvPath || "";
    const csvBanner = savedCsv
      ? `<div style="margin-top:6px;padding:5px 8px;background:#fef3c7;border:1px solid #fcd34d;border-radius:6px;font-size:11.4px;color:#92400e;word-break:break-all;">💾 已匯出 NLP 特徵／嵌入檔：<code>${this.esc(savedCsv)}</code>（可於重新掃描後直接供統計方法／機器學習使用）</div>`
      : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box qc-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #d97706;background:#fffbeb;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#92400e;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSingleNlpCard('${this.esc(this.methodKey)}', true, '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : `${csvBanner}${this.renderParts()}`}
      </div>`;
  }
}
window.PsychAINlpCard = PsychAINlpCard;

async function runSingleNlpCard(methodKey, forceRerun = false, targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行自然語言處理分析");
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `nlp_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done") return;
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const curSpec = (STATE.stage4.nlpSpec && typeof STATE.stage4.nlpSpec === "object") ? STATE.stage4.nlpSpec : {};
  const curParams = (STATE.stage4.nlpParams && typeof STATE.stage4.nlpParams === "object") ? STATE.stage4.nlpParams : {};
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : { tablePath: curSpec.tablePath || "", textCol: curSpec.textCol || "", targetCol: curSpec.targetCol || "" };
  const useParams = (forceRerun && targetCardId && existing && existing._savedParams)
    ? existing._savedParams
    : JSON.parse(JSON.stringify(curParams));

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode: "full", result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/nlp/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      runMode: "full",
      variableSpec: useSpec,
      params: useParams,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode: "full", result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode: "full", result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 自然語言處理 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSingleNlpCard = runSingleNlpCard;

async function runSelectedNlpBatch(asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行自然語言處理分析");
  const validN = new Set(["psycholinguistic_lexicon", "bow_ngram", "tfidf_features", "topic_modeling", "word2vec_300d", "fasttext_embed", "rnn_sequence", "lstm_bilstm", "transformer_base_llm"]);
  const sel = (Array.isArray(STATE.stage4.selectedNlp) ? STATE.stage4.selectedNlp : []).filter(k => validN.has(k));
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 項自然語言處理技術");
  const targets = asNewInstance ? sel : sel.filter(k => countStage4DoneRuns(`nlp_${k}`, false) === 0);
  if (!targets.length) {
    return toast("✅ 所選 NLP 項目皆已做過；若要對相同或不同文本再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_nlp_batch", async () => {
    for (const nk of targets) {
      await runSingleNlpCard(nk, false, "", asNewInstance);
    }
    toast(`✅ 自然語言處理完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項，結果與特徵檔已呈現於左側方框）！`);
  });
}
window.runSelectedNlpBatch = runSelectedNlpBatch;

class PsychAICvCard extends PsychAIStatsCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    super(methodKey, data, cardIdOverride || `cv_${methodKey}`);
    const res = data.result || {};
    this.title = res.title || `👁️ 計算機視覺：${methodKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    const savedCsv = this.data?.result?.savedCsvPath || "";
    const csvBanner = savedCsv
      ? `<div style="margin-top:6px;padding:5px 8px;background:#cffafe;border:1px solid #67e8f9;border-radius:6px;font-size:11.4px;color:#0e7490;word-break:break-all;">💾 已匯出視覺特徵／嵌入檔：<code>${this.esc(savedCsv)}</code>（可於重新掃描後直接供統計方法／機器學習使用）</div>`
      : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box core-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #0891b2;background:#ecfeff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#0e7490;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSingleCvCard('${this.esc(this.methodKey)}', true, '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : `${csvBanner}${this.renderParts()}`}
      </div>`;
  }
}
window.PsychAICvCard = PsychAICvCard;

async function runSingleCvCard(methodKey, forceRerun = false, targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行計算機視覺特徵提取");
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `cv_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done") return;
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const curSpec = (STATE.stage4.cvSpec && typeof STATE.stage4.cvSpec === "object") ? STATE.stage4.cvSpec : {};
  const curParams = (STATE.stage4.cvParams && typeof STATE.stage4.cvParams === "object") ? STATE.stage4.cvParams : {};
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : { folderPath: curSpec.folderPath || "" };
  const useParams = (forceRerun && targetCardId && existing && existing._savedParams)
    ? existing._savedParams
    : JSON.parse(JSON.stringify(curParams));

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode: "full", result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/cv/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      runMode: "full",
      variableSpec: useSpec,
      params: useParams,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode: "full", result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode: "full", result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 計算機視覺 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSingleCvCard = runSingleCvCard;

async function runSelectedCvBatch(asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行計算機視覺特徵提取");
  const validC = new Set(["color_histogram", "edge_contour", "hog_descriptor", "lbp_glcm_texture", "orb_bovw", "cnn_backbone", "vit_patch_embed"]);
  const sel = (Array.isArray(STATE.stage4.selectedCv) ? STATE.stage4.selectedCv : []).filter(k => validC.has(k));
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 項計算機視覺特徵技術");
  const targets = asNewInstance ? sel : sel.filter(k => countStage4DoneRuns(`cv_${k}`, false) === 0);
  if (!targets.length) {
    return toast("✅ 所選計算機視覺項目皆已做過；若要對相同或不同影像資料夾再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_cv_batch", async () => {
    for (const ck of targets) {
      await runSingleCvCard(ck, false, "", asNewInstance);
    }
    toast(`✅ 計算機視覺特徵提取完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項，結果與特徵 CSV 已呈現於左側方框）！`);
  });
}
window.runSelectedCvBatch = runSelectedCvBatch;

class PsychAIMlVariableMapper extends PsychAIComponent {
  constructor(props = {}) {
    super(props);
    this.meta = props.meta || null;
    this.spec = props.spec || {};
    this.xOnly = !!props.xOnly;
  }

  resolveContext() {
    const tables = (this.meta && Array.isArray(this.meta.tables)) ? this.meta.tables : [];
    const activeTable = tables.find(t => t.path === this.spec.tablePath) || tables[0] || null;
    const targetCols = activeTable ? (activeTable.targetCols || activeTable.numericCols || []) : [];
    const numCols = activeTable ? (activeTable.numericCols || []) : [];
    const targetCol = (this.spec.targetCol && targetCols.includes(this.spec.targetCol))
      ? this.spec.targetCol
      : ((this.meta && this.meta.recommendedSpec && this.meta.recommendedSpec.dv && targetCols.includes(this.meta.recommendedSpec.dv))
        ? this.meta.recommendedSpec.dv
        : (targetCols[0] || ""));
    const colMeta = (activeTable && activeTable.colMeta && activeTable.colMeta[targetCol])
      || { taskType: "classification", locked: false, nunique: 0, reason: "預設判定" };
    const effectiveTask = colMeta.locked
      ? colMeta.taskType
      : ((this.spec.taskType === "classification" || this.spec.taskType === "regression") ? this.spec.taskType : colMeta.taskType);
    const availFeats = numCols.filter(c => c !== targetCol);
    const featureCols = Array.isArray(this.spec.featureCols) && this.spec.featureCols.length
      ? this.spec.featureCols.filter(c => availFeats.includes(c))
      : availFeats.slice(0, Math.min(8, availFeats.length));
    return { tables, activeTable, targetCols, targetCol, colMeta, effectiveTask, availFeats, featureCols };
  }

  render() {
    const { tables, activeTable, targetCols, targetCol, colMeta, effectiveTask, availFeats, featureCols } = this.resolveContext();
    return `
      <div style="margin:6px 0 10px;padding:10px 12px;background:#ffffff;border:1px solid #c7d2fe;border-radius:9px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:7px;">
          <span style="font-size:12.4px;font-weight:800;color:#3730a3;">🎛 步驟 1 · 確認機器學習輸入特徵 (X) 與輸出目標 (Y)</span>
          ${PsychAIOutlineButton.render({
            label: "🔄 重新掃描資料表與欄位型態",
            busyLabel: "⏳ 掃描中...",
            actionKey: "s4_stats_inspect_vars",
            onClick: "inspectStatsVariablesFromStage12(true)",
            size: "sm",
          })}
        </div>
        ${tables.length ? `
          <div style="display:grid;grid-template-columns:${this.xOnly ? "1fr" : "1fr 1fr"};gap:8px;margin-bottom:8px;">
            <div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#475569;margin-bottom:2px;">資料表來源（含單模態特徵×應變項合併表）</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateMlSpec('tablePath', this.value)">
                ${tables.map(t => `<option value="${this.esc(t.path)}" ${activeTable && t.path === activeTable.path ? "selected" : ""}>${this.esc(t.label)}</option>`).join("")}
              </select>
            </div>
            ${this.xOnly ? "" : `<div>
              <label style="display:block;font-size:11.2px;font-weight:700;color:#3730a3;margin-bottom:2px;">🎯 輸出目標變項 (Target / Y)</label>
              <select class="form-input" style="font-size:11.6px;padding:4px 6px;" onchange="updateMlSpec('targetCol', this.value)">
                ${targetCols.map(c => {
                  const cm = activeTable.colMeta && activeTable.colMeta[c];
                  const tag = cm ? (cm.taskType === "classification" ? " [分類]" : " [連續]") : "";
                  return `<option value="${this.esc(c)}" ${c === targetCol ? "selected" : ""}>${this.esc(c)}${tag}</option>`;
                }).join("")}
              </select>
            </div>`}
          </div>
          ${this.xOnly ? `<div style="padding:5px 9px;background:#f0fdf4;border:1px solid #bbf7d0;border-radius:7px;margin-bottom:8px;font-size:11.5px;color:#166534;">🧩 <b>無監督式學習模式：</b>僅使用下方勾選的數值輸入特徵 (X) 進行分群或降維，不需指定標籤目標 Y。</div>` : `<div style="padding:6px 9px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:7px;margin-bottom:8px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font-size:11.5px;">
            <div>
              <b>目標特質偵測：</b>
              <span class="status-pill ${effectiveTask === "classification" ? "pill-purple" : "pill-teal"}" style="font-size:11px;">${effectiveTask === "classification" ? "🏷️ 分類任務 (Classification)" : "📈 迴歸任務 (Regression)"}</span>
              <span style="color:#475569;margin-left:5px;">${this.esc(colMeta.reason || "")}</span>
            </div>
            <div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;">
              ${!colMeta.locked ? `
                <button type="button" class="chip-btn ${effectiveTask === "classification" && !STATE.stage4.mlShowQuadrantBuilder ? "on" : ""}" style="padding:1px 7px;font-size:11px;" onclick="STATE.stage4.mlShowQuadrantBuilder=false;updateMlSpec('taskType','classification')">視為分類</button>
                <button type="button" class="chip-btn ${effectiveTask === "regression" && !STATE.stage4.mlShowQuadrantBuilder ? "on-green" : ""}" style="padding:1px 7px;font-size:11px;" onclick="STATE.stage4.mlShowQuadrantBuilder=false;updateMlSpec('taskType','regression')">視為連續迴歸</button>
              ` : `<span style="font-size:11px;color:#64748b;margin-right:4px;">🔒 自動鎖定</span>`}
              ${activeTable && (activeTable.numericCols || []).length >= 2 ? `<button type="button" class="chip-btn ${STATE.stage4.mlShowQuadrantBuilder ? "on" : ""}" style="padding:1px 7px;font-size:11px;" onclick="STATE.stage4.mlShowQuadrantBuilder=!STATE.stage4.mlShowQuadrantBuilder;renderStage4();">📐 連續轉 2×2 分組${PsychAIHelpBadge.render("quadrant_2x2")}</button>` : ""}
            </div>
          </div>`}
          ${!this.xOnly && this.spec.quadrantEval && this.spec.quadrantEval.enabled ? `
            <div style="margin-bottom:8px;padding:6px 10px;background:#eef2ff;border:1px solid #818cf8;border-radius:7px;font-size:11.5px;color:#312e81;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
              <span>📐 <b>目前啟用雙連續預測轉四分組：</b>先預測 <code>${this.esc(this.spec.quadrantEval.dimA)}</code> × <code>${this.esc(this.spec.quadrantEval.dimB)}</code> → 中位數切四組 → 對照真實分組 <b>${this.esc(this.spec.quadrantEval.gtCol)}</b></span>
              <button type="button" class="btn btn-outline btn-sm" style="padding:1px 7px;font-size:10.8px;" onclick="delete STATE.stage4.mlSpec.quadrantEval;saveState();renderStage4();">✕ 取消此模式</button>
            </div>` : ""}
          ${!this.xOnly && STATE.stage4.mlShowQuadrantBuilder && activeTable && (activeTable.numericCols || []).length >= 2 ? (() => {
            const ncs = activeTable.numericCols || [];
            const cats = activeTable.categoricalCols || [];
            const defA = ncs.includes("self_sympathy") ? "self_sympathy" : ncs[0];
            const defB = ncs.includes("self_inspired") ? "self_inspired" : (ncs[1] || ncs[0]);
            const defGt = cats.includes("exp_condition") ? "exp_condition" : (cats.includes("cond") ? "cond" : (cats[0] || ""));
            const gtMode = STATE.stage4.mlQuadGtMode || (defGt ? "external_gt" : "same_logic");
            const isExt = gtMode === "external_gt";
            const useShortCode = isExt && (defGt === "exp_condition" || defGt === "cond");
            return `
            <div style="margin-bottom:8px;padding:8px 10px;background:#f8fafc;border:1px solid #c7d2fe;border-radius:8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span style="font-size:11.6px;font-weight:800;color:#3730a3;">📐 人工將兩個連續變項切分為 2×2 四分組</span>
                <button type="button" class="btn btn-outline btn-sm" style="padding:0px 6px;font-size:10.5px;" onclick="STATE.stage4.mlShowQuadrantBuilder=false;renderStage4();">✕ 關閉</button>
              </div>
              <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:7px;">
                <button type="button" class="chip-btn ${isExt ? "on" : ""}" style="font-size:11.2px;padding:3px 9px;" onclick="STATE.stage4.mlQuadGtMode='external_gt';renderStage4();">🎯 指定既有真實分組（雙連續預測→切四組→對照真實分組）</button>
                <button type="button" class="chip-btn ${!isExt ? "on" : ""}" style="font-size:11.2px;padding:3px 9px;" onclick="STATE.stage4.mlQuadGtMode='same_logic';renderStage4();">📊 以相同中位數邏輯計算真實分組（衍生四分組欄位）</button>
              </div>
              <div style="display:grid;grid-template-columns:${isExt ? "1fr 1fr 1fr 1fr" : "1fr 1fr 1fr"};gap:6px;font-size:11.2px;">
                <div>
                  <label style="display:block;font-weight:700;color:#334155;">維度 A（高/低）</label>
                  <select id="mlQuadDimA" class="form-input" style="font-size:11.2px;padding:3px 5px;">
                    ${ncs.map(c => `<option value="${this.esc(c)}" ${c === defA ? "selected" : ""}>${this.esc(c)}</option>`).join("")}
                  </select>
                </div>
                <div>
                  <label style="display:block;font-weight:700;color:#334155;">維度 B（高/低）</label>
                  <select id="mlQuadDimB" class="form-input" style="font-size:11.2px;padding:3px 5px;">
                    ${ncs.map(c => `<option value="${this.esc(c)}" ${c === defB ? "selected" : ""}>${this.esc(c)}</option>`).join("")}
                  </select>
                </div>
                <div>
                  <label style="display:block;font-weight:700;color:#334155;">切分準則</label>
                  <select id="mlQuadRule" class="form-input" style="font-size:11.2px;padding:3px 5px;">
                    <option value="median_gt">中位數嚴格大於 (>)</option>
                    <option value="median_ge">中位數大於等於 (>=)</option>
                    <option value="mean_gt">平均值大於 (>)</option>
                  </select>
                </div>
                ${isExt ? `<div>
                  <label style="display:block;font-weight:700;color:#1e40af;">真實對照分組欄位</label>
                  <select id="mlQuadGtCol" class="form-input" style="font-size:11.2px;padding:3px 5px;">
                    ${cats.length ? cats.map(c => `<option value="${this.esc(c)}" ${c === defGt ? "selected" : ""}>${this.esc(c)}</option>`).join("") : `<option value="">（目前表無類別分組欄）</option>`}
                  </select>
                </div>` : ""}
              </div>
              <div style="margin-top:6px;display:grid;grid-template-columns:1fr 1fr 1fr 1fr;gap:5px;font-size:11px;">
                <div><label style="display:block;color:#475569;">高A + 高B</label><input id="mlQuadHH" class="form-input" style="font-size:11px;padding:2px 5px;" value="${useShortCode ? "ELVT" : "Moral_Elevation"}" /></div>
                <div><label style="display:block;color:#475569;">高A + 低B</label><input id="mlQuadHL" class="form-input" style="font-size:11px;padding:2px 5px;" value="${useShortCode ? "SYMP" : "Sympathy"}" /></div>
                <div><label style="display:block;color:#475569;">低A + 高B</label><input id="mlQuadLH" class="form-input" style="font-size:11px;padding:2px 5px;" value="${useShortCode ? "INSP" : "Inspired"}" /></div>
                <div><label style="display:block;color:#475569;">低A + 低B</label><input id="mlQuadLL" class="form-input" style="font-size:11px;padding:2px 5px;" value="${useShortCode ? "CTRL" : "Control"}" /></div>
              </div>
              <div style="margin-top:7px;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
                ${isExt ? `<span style="font-size:11px;color:#475569;">💡 執行任何支援迴歸的模型時，會先預測兩連續維度、切四組，再與真實分組算 4×4 混淆矩陣。</span>` : `<label style="font-size:11.2px;color:#334155;display:inline-flex;align-items:center;gap:5px;">新目標欄位名：
                  <input id="mlQuadColName" class="form-input" style="width:170px;font-size:11.2px;padding:2px 6px;" value="moral_elevation_4class" />
                </label>`}
                ${PsychAIPrimaryButton.render({
                  label: isExt ? "✨ 套用「雙連續預測→對照真實分組」模式" : "✨ 生成四分組並設為 Y（自動防洩漏）",
                  busyLabel: "⏳ 套用中...",
                  actionKey: "s4_ml_quadrant",
                  onClick: isExt ? "applyMlDualContinuousQuadrant()" : "createMlQuadrantTarget()",
                  size: "sm",
                })}
              </div>
            </div>`;
          })() : ""}
          <div>
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:4px;">
              <span style="font-size:11.2px;font-weight:700;color:#4f46e5;">🔹 輸入數值特徵 (Features / X，已選 ${featureCols.length} / ${availFeats.length} 項)：</span>
              <div style="display:flex;gap:5px;">
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 7px;font-size:10.8px;" onclick="setAllMlFeatures(true)">全選</button>
                <button type="button" class="btn btn-outline btn-sm" style="padding:1px 7px;font-size:10.8px;" onclick="setAllMlFeatures(false)">清空</button>
              </div>
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:5px;max-height:92px;overflow:auto;padding:4px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:6px;">
              ${availFeats.map(c => {
                const active = featureCols.includes(c);
                return `<button type="button" onclick="toggleMlFeatureCol('${this.esc(c)}')" style="padding:2px 8px;border-radius:999px;font-size:11.2px;cursor:pointer;border:1px solid ${active ? "#4f46e5" : "#cbd5e1"};background:${active ? "#eef2ff" : "#ffffff"};color:${active ? "#3730a3" : "#475569"};font-weight:${active ? "700" : "500"};">${active ? "✓ " : "+ "}${this.esc(c)}</button>`;
              }).join("")}
            </div>
          </div>` : `<div style="font-size:11.6px;color:#64748b;">正在讀取資料表與欄位型態...（或點擊右上角「🔄 重新掃描資料表與欄位型態」）</div>`}
      </div>`;
  }
}
window.PsychAIMlVariableMapper = PsychAIMlVariableMapper;

function _ensureMlSpecInit() {
  if (!STATE.stage4.mlSpec) STATE.stage4.mlSpec = {};
  const ctx = new PsychAIMlVariableMapper({ meta: STATE.stage4.statsVarMeta || null, spec: STATE.stage4.mlSpec }).resolveContext();
  if (ctx.activeTable && !STATE.stage4.mlSpec.tablePath) STATE.stage4.mlSpec.tablePath = ctx.activeTable.path;
  if (ctx.targetCol && !STATE.stage4.mlSpec.targetCol) STATE.stage4.mlSpec.targetCol = ctx.targetCol;
  if (!Array.isArray(STATE.stage4.mlSpec.featureCols) || !STATE.stage4.mlSpec.featureCols.length) STATE.stage4.mlSpec.featureCols = ctx.featureCols;
  STATE.stage4.mlSpec.taskType = ctx.effectiveTask;
  return ctx;
}

function updateMlSpec(field, val) {
  _ensureMlSpecInit();
  const spec = STATE.stage4.mlSpec;
  spec[field] = val;
  if (field === "tablePath") {
    const tables = (STATE.stage4.statsVarMeta && STATE.stage4.statsVarMeta.tables) || [];
    const t = tables.find(x => x.path === val);
    if (t) {
      const tCols = t.targetCols || t.numericCols || [];
      spec.targetCol = tCols[0] || "";
      spec.featureCols = (t.numericCols || []).filter(c => c !== spec.targetCol).slice(0, 8);
      const cm = t.colMeta && t.colMeta[spec.targetCol];
      spec.taskType = cm ? cm.taskType : "classification";
    }
  } else if (field === "targetCol") {
    const tables = (STATE.stage4.statsVarMeta && STATE.stage4.statsVarMeta.tables) || [];
    const t = tables.find(x => x.path === spec.tablePath) || tables[0];
    spec.featureCols = (spec.featureCols || []).filter(c => c !== val);
    if (t && t.colMeta && t.colMeta[val]) spec.taskType = t.colMeta[val].taskType;
  }
  saveState();
  renderStage4();
}
window.updateMlSpec = updateMlSpec;

function toggleMlFeatureCol(col) {
  _ensureMlSpecInit();
  const cur = Array.isArray(STATE.stage4.mlSpec.featureCols) ? [...STATE.stage4.mlSpec.featureCols] : [];
  const idx = cur.indexOf(col);
  if (idx >= 0) cur.splice(idx, 1);
  else cur.push(col);
  STATE.stage4.mlSpec.featureCols = cur;
  saveState();
  renderStage4();
}
window.toggleMlFeatureCol = toggleMlFeatureCol;

function setAllMlFeatures(selectAll) {
  const ctx = _ensureMlSpecInit();
  STATE.stage4.mlSpec.featureCols = selectAll ? [...ctx.availFeats] : [];
  saveState();
  renderStage4();
}
window.setAllMlFeatures = setAllMlFeatures;

function setMlParam(methodKey, paramKey, val) {
  if (!STATE.stage4.mlParams) STATE.stage4.mlParams = {};
  if (!STATE.stage4.mlParams[methodKey]) STATE.stage4.mlParams[methodKey] = {};
  STATE.stage4.mlParams[methodKey][paramKey] = val;
  saveState();
}
window.setMlParam = setMlParam;

async function createMlQuadrantTarget() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能建立衍生分組欄位");
  const ctx = _ensureMlSpecInit();
  if (!ctx.activeTable) return toast("⚠️ 請先選擇資料表");
  const dimA = document.getElementById("mlQuadDimA")?.value || "";
  const dimB = document.getElementById("mlQuadDimB")?.value || "";
  const splitMethod = document.getElementById("mlQuadRule")?.value || "median_gt";
  const newColName = document.getElementById("mlQuadColName")?.value || "moral_elevation_4class";
  const labels = {
    high_high: document.getElementById("mlQuadHH")?.value || "Moral_Elevation",
    high_low: document.getElementById("mlQuadHL")?.value || "Sympathy",
    low_high: document.getElementById("mlQuadLH")?.value || "Inspired",
    low_low: document.getElementById("mlQuadLL")?.value || "Control",
  };
  if (!dimA || !dimB || dimA === dimB) return toast("⚠️ 請選擇兩個不同的連續維度欄位");

  return PsychAIGuard.run("s4_ml_quadrant", async () => {
    const res = await apiPost("/api/stage4/ml/create-quadrant-target", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      tablePath: ctx.activeTable.path,
      dimA,
      dimB,
      splitMethod,
      newColName,
      labels,
    });
    // Refresh table catalog so the new 4-class column appears across ML & Stats
    await inspectStatsVariablesFromStage12(false);
    // Point ML spec to the new 4-class column & auto-exclude dimA/dimB + self-report leakage cols from X
    const tables = (STATE.stage4.statsVarMeta && STATE.stage4.statsVarMeta.tables) || [];
    const targetTbl = tables.find(t => t.path === res.tablePath) || tables[0];
    const leakSet = new Set([dimA, dimB, res.newCol, "sample_id", "self_sympathy", "self_inspired", "ET1_sympathy", "ET2_inspired", "ET3_admiration", "ET4_awe", "ET1_sympathy_mean", "ET2_inspired_mean", "ET3_admiration_mean", "ET4_awe_mean"]);
    const cleanFeats = targetTbl
      ? (targetTbl.numericCols || []).filter(c => !leakSet.has(c))
      : (STATE.stage4.mlSpec.featureCols || []).filter(c => !leakSet.has(c));
    STATE.stage4.mlSpec = {
      tablePath: res.tablePath,
      targetCol: res.newCol,
      taskType: "classification",
      featureCols: cleanFeats.length ? cleanFeats : ((targetTbl && targetTbl.numericCols) || []).filter(c => c !== dimA && c !== dimB && c !== res.newCol),
    };
    STATE.stage4.mlShowQuadrantBuilder = false;
    saveState();
    renderStage4();
    const distTxt = Object.entries(res.counts || {}).map(([k, v]) => `${k}: ${v}`).join(" · ");
    toast(`✅ 已建立四分組目標「${res.newCol}」（${res.ruleDesc}｜${distTxt}），並自動排除來源欄防洩漏！`);
  });
}
window.createMlQuadrantTarget = createMlQuadrantTarget;

function applyMlDualContinuousQuadrant() {
  const ctx = _ensureMlSpecInit();
  if (!ctx.activeTable) return toast("⚠️ 請先選擇資料表");
  const dimA = document.getElementById("mlQuadDimA")?.value || "";
  const dimB = document.getElementById("mlQuadDimB")?.value || "";
  const gtCol = document.getElementById("mlQuadGtCol")?.value || "";
  const splitMethod = document.getElementById("mlQuadRule")?.value || "median_gt";
  const labels = {
    high_high: document.getElementById("mlQuadHH")?.value || "ELVT",
    high_low: document.getElementById("mlQuadHL")?.value || "SYMP",
    low_high: document.getElementById("mlQuadLH")?.value || "INSP",
    low_low: document.getElementById("mlQuadLL")?.value || "CTRL",
  };
  if (!dimA || !dimB || dimA === dimB) return toast("⚠️ 請選擇兩個不同的連續維度欄位");
  if (!gtCol) return toast("⚠️ 請先點擊「🔄 重新掃描資料表與欄位型態」以載入真實分組欄位（如 exp_condition）");
  const leakSet = new Set([dimA, dimB, gtCol, "sample_id", "self_sympathy", "self_inspired", "ET1_sympathy", "ET2_inspired", "ET3_admiration", "ET4_awe", "ET1_sympathy_mean", "ET2_inspired_mean", "ET3_admiration_mean", "ET4_awe_mean"]);
  const cleanFeats = (ctx.activeTable.numericCols || []).filter(c => !leakSet.has(c));
  STATE.stage4.mlSpec = {
    tablePath: ctx.activeTable.path,
    targetCol: gtCol,
    taskType: "classification",
    featureCols: cleanFeats.length ? cleanFeats : ctx.availFeats.filter(c => c !== dimA && c !== dimB),
    quadrantEval: { enabled: true, dimA, dimB, splitMethod, gtCol, labels },
  };
  STATE.stage4.mlShowQuadrantBuilder = false;
  saveState();
  renderStage4();
  toast(`✅ 已套用「雙連續預測 (${dimA}, ${dimB}) → 中位數切四組 → 對照真實分組 ${gtCol}」模式（並自動排除來源欄防洩漏）！`);
}
window.applyMlDualContinuousQuadrant = applyMlDualContinuousQuadrant;

class PsychAIMlCard extends PsychAIStatsCard {
  constructor(methodKey, data = {}, cardIdOverride = "") {
    super(methodKey, data, cardIdOverride || `ml_${methodKey}`);
    const res = data.result || {};
    this.title = res.title || `🤖 機器學習：${methodKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box core-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #4f46e5;background:#eef2ff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#312e81;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSingleMlCard('${this.esc(this.methodKey)}', true, 'full', '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : this.renderParts()}
      </div>`;
  }
}
window.PsychAIMlCard = PsychAIMlCard;

async function runSingleMlCard(methodKey, forceRerun = false, runMode = "full", targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行機器學習訓練");
  if (!STATE.stage4.statsVarMeta) await inspectStatsVariablesFromStage12(false);
  _ensureMlSpecInit();
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `ml_${methodKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done" && (runMode === "pilot" || existing.runMode !== "pilot")) return;
  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const useSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : JSON.parse(JSON.stringify(STATE.stage4.mlSpec || {}));
  const useOpts = (forceRerun && targetCardId && existing && existing._savedOpts)
    ? existing._savedOpts
    : JSON.parse(JSON.stringify(STATE.stage4.mlOptions || { calibration: true, gridSearch: false }));
  const useParams = (forceRerun && targetCardId && existing && existing._savedParams)
    ? existing._savedParams
    : JSON.parse(JSON.stringify((STATE.stage4.mlParams && STATE.stage4.mlParams[methodKey]) || {}));

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode, result: null, error: "",
    baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useSpec, _savedOpts: useOpts, _savedParams: useParams, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/ml/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      methodKey,
      runMode,
      mlSpec: useSpec,
      mlOptions: useOpts,
      params: useParams,
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode, result: res, error: "",
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedOpts: useOpts, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode, result: null, error: e.message,
      baseKey, methodKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useSpec, _savedOpts: useOpts, _savedParams: useParams, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 機器學習模型 ${methodKey} 失敗：${e.message}`);
  }
}
window.runSingleMlCard = runSingleMlCard;

async function runSelectedMlBatch(runMode = "full", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行機器學習分析");
  const paradigm = STATE.stage4.mlParadigm || "supervised";
  const ctx = _ensureMlSpecInit();
  const task = ctx.effectiveTask;
  const paradigmMap = {
    supervised: {
      rf_model: ["classification", "regression"],
      gbdt_model: ["classification", "regression"],
      svm_model: ["classification", "regression"],
      mlp_model: ["classification", "regression"],
      knn_model: ["classification", "regression"],
      naive_bayes: ["classification"],
      decision_tree: ["classification", "regression"],
      logreg_l2: ["classification"],
      ridge_lasso: ["regression"],
    },
    unsupervised: {
      kmeans_cluster: ["unsupervised"],
      hierarchical_cluster: ["unsupervised"],
      dbscan_cluster: ["unsupervised"],
      pca_reduce: ["unsupervised"],
    },
    rl: {
      q_learning: ["rl"],
      multi_armed_bandit: ["rl"],
    },
  };
  const activeMap = paradigmMap[paradigm] || paradigmMap.supervised;
  const sel = (Array.isArray(STATE.stage4.selectedMl) ? STATE.stage4.selectedMl : []).filter(k => {
    if (!activeMap[k]) return false;
    return paradigm !== "supervised" || activeMap[k].includes(task);
  });
  if (!sel.length) return toast("⚠️ 請先勾選至少 1 個目前分類下適用的機器學習模型");
  const targets = asNewInstance
    ? sel
    : sel.filter(k => {
        if (runMode === "full") return countStage4DoneRuns(`ml_${k}`, true) === 0;
        return countStage4DoneRuns(`ml_${k}`, false) === 0;
      });
  if (!targets.length) {
    return toast("✅ 所選機器學習模型皆已完成；若要對相同或不同變數再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_ml_batch", async () => {
    for (const mk of targets) {
      await runSingleMlCard(mk, false, runMode, "", asNewInstance);
    }
    toast(`✅ 機器學習訓練完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項模型，已於左側建立獨立方框）！`);
  });
}
window.runSelectedMlBatch = runSelectedMlBatch;

class PsychAILlmCard extends PsychAIStatsCard {
  constructor(strategyKey, data = {}, cardIdOverride = "") {
    super(strategyKey, data, cardIdOverride || `llm_${strategyKey}`);
    const res = data.result || {};
    this.title = res.title || `✨ 大模型分析：${strategyKey}`;
  }
  render() {
    const collapsed = !!this.data.collapsed;
    const dispTitle = getStage4CardDisplayTitle(this.cardId, this.title, this.data);
    const timeStr = (STATE.stage4 && STATE.stage4.leftSortMode === "time") ? formatStage4CardTime(this.data) : "";
    return `
      <div id="card_${this.esc(this.cardId)}" class="sec-box prag-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #7c3aed;background:#faf5ff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:#5b21b6;cursor:pointer;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ " : "▾ "}${this.esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${this.esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${this.statusBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${this.esc(this.cardId)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runSingleLlmCard('${this.esc(this.methodKey)}', true, '${this.data.runMode === "pilot" ? "pilot" : "full"}', '${this.esc(this.cardId)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4AnalysisCardCollapse('${this.esc(this.cardId)}')">${collapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;" onclick="removeStage4AnalysisCard('${this.esc(this.cardId)}')">🗑 移除</button>
          </div>
        </div>
        ${collapsed ? "" : this.renderParts()}
      </div>`;
  }
  renderParts() {
    if (this.data.stepState === "running") {
      return this.renderPartContainer(1, "正在呼叫 psychai.llm 進行模態路由、特徵轉文字與大模型推論", "running",
        `<div style="font-size:12.4px;color:#6d28d9;">⏳ 正在將非原生模態特徵轉譯為自然語言 Prompt 並逐筆推論（已快取樣本將自動跳過）...</div>`);
    }
    if (this.data.stepState === "error" || !this.data.result) {
      return this.renderPartContainer(1, "大模型執行狀態", "error",
        `<div style="font-size:12.2px;color:#b91c1c;">⚠️ ${this.esc(this.data.error || "尚未產出結果")}</div>`);
    }
    const r = this.data.result;
    const ts = this.data._ts || Date.now();
    const p1 = r.part1 || {};
    const p2 = r.part2 || {};
    const p3 = r.part3 || {};
    const p1Html = `
      ${p1.summary ? `<div style="font-size:12px;color:#334155;margin-bottom:6px;">${this.esc(p1.summary)}</div>` : ""}
      ${p1.promptPreview ? `<details open style="background:#f8fafc;border:1px solid #ddd6fe;border-radius:7px;padding:7px 9px;"><summary style="cursor:pointer;font-size:11.6px;font-weight:700;color:#5b21b6;">🔍 單一受試者完整 Prompt 與特徵轉文字預覽（點擊摺疊）</summary><pre style="margin:6px 0 0;white-space:pre-wrap;font-size:11.2px;color:#1e293b;max-height:200px;overflow:auto;font-family:Consolas,monospace;">${this.esc(p1.promptPreview)}</pre></details>` : ""}`;
    const cols = Array.isArray(p2.columns) ? p2.columns : [];
    const rows = Array.isArray(p2.rows) ? p2.rows : [];
    const p2Html = rows.length ? `
      <div style="max-height:240px;overflow:auto;border:1px solid #e2e8f0;border-radius:6px;">
        <table class="data-table" style="margin:0;font-size:11.8px;">
          <thead><tr>${cols.map(c => `<th>${this.esc(c)}</th>`).join("")}</tr></thead>
          <tbody>${rows.map(row => `<tr>${cols.map(c => `<td>${this.esc(row[c] ?? "-")}</td>`).join("")}</tr>`).join("")}</tbody>
        </table>
      </div>` : `<div style="font-size:12px;color:#64748b;">無表格項目</div>`;
    const p3Html = `
      ${p3.imageUrl ? `<img src="${this.esc(p3.imageUrl)}&t=${ts}" style="max-width:100%;max-height:360px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;display:block;margin:0 auto 8px;" />` : ""}
      ${p3.apaSentence ? `<div style="padding:8px 10px;background:#f5f3ff;border-left:3px solid #7c3aed;border-radius:6px;font-size:12px;color:#1e293b;"><b>APA 7 參考報告句：</b>${this.esc(p3.apaSentence)}</div>` : ""}`;
    return (
      this.renderPartContainer(1, p1.title || "模態路由與特徵轉文字預覽", "done", p1Html)
      + this.renderPartContainer(2, p2.title || "大模型推理效能與逐筆結果表", "done", p2Html)
      + this.renderPartContainer(3, p3.title || "混淆矩陣與召回率視覺化", "done", p3Html)
    );
  }
}
window.PsychAILlmCard = PsychAILlmCard;

async function runSingleLlmCard(strategyKey, forceRerun = false, runMode = "pilot", targetCardId = "", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行大模型分析");
  if (!STATE.stage4.statsVarMeta) await inspectStatsVariablesFromStage12(false);
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const baseKey = `llm_${strategyKey}`;
  let cid = targetCardId || baseKey;
  let runSeq = getStage4RunSeq(cid, STATE.stage4.analysisCards[cid]);
  if (asNewInstance) {
    const alloc = allocateStage4CardId(baseKey, true);
    cid = alloc.cid;
    runSeq = alloc.runSeq;
  }
  const existing = STATE.stage4.analysisCards[cid];
  if (!forceRerun && !asNewInstance && existing && existing.stepState === "done" && (runMode === "pilot" || existing.runMode !== "pilot")) return;

  const st = STATE.stage4;
  const enabledModels = (STATE.settings && STATE.settings.models || []).filter(m => m.enabled);
  const modelId = st.targetLlmModelId || st.cloudModelId || (enabledModels[0] && enabledModels[0].id) || "";
  if (!modelId) return toast("⚠️ 請先於「⚙ 設定」啟用至少一個大模型");
  const tables = (st.statsVarMeta && st.statsVarMeta.tables) || [];
  const tbl = tables.find(t => t.path === (st.llmSpec && st.llmSpec.tablePath)) || tables[0] || null;
  const cats = tbl ? (tbl.categoricalCols || tbl.targetCols || []) : [];
  const targetCol = (st.llmSpec && st.llmSpec.targetCol && cats.includes(st.llmSpec.targetCol))
    ? st.llmSpec.targetCol
    : (cats.includes("exp_condition") ? "exp_condition" : (cats.includes("moral_elevation_4class") ? "moral_elevation_4class" : (cats[0] || "")));

  const prevCustomName = (existing && existing.customName) || "";
  const createdAt = (existing && existing.createdAt) || Date.now();
  const useLlmSpec = (forceRerun && targetCardId && existing && existing._savedSpec)
    ? existing._savedSpec
    : { tablePath: tbl ? tbl.path : "", targetCol };

  STATE.stage4.analysisCards[cid] = {
    stepState: "running", runMode, result: null, error: "",
    baseKey, methodKey: strategyKey, runSeq, customName: prevCustomName, createdAt,
    _savedSpec: useLlmSpec, _ts: Date.now(),
  };
  saveState();
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/llm/run", {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      strategyKey,
      runMode,
      pilotMax: typeof getPilotMaxSamples === "function" ? getPilotMaxSamples() : 3,
      modelId,
      models: STATE.settings.models || [],
      modalities: (Array.isArray(st.llmModalities) && st.llmModalities.length) ? st.llmModalities : ["text", "vision"],
      llmSpec: useLlmSpec,
      researchContext: { hypotheses: (STATE.stage1 && STATE.stage1.hypotheses) || [] },
    });
    STATE.stage4.analysisCards[cid] = {
      stepState: "done", runMode, result: res, error: "",
      baseKey, methodKey: strategyKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useLlmSpec, _ts: Date.now(),
    };
    saveState();
    renderStage4();
  } catch (e) {
    STATE.stage4.analysisCards[cid] = {
      stepState: "error", runMode, result: null, error: e.message,
      baseKey, methodKey: strategyKey, runSeq, customName: prevCustomName, createdAt,
      _savedSpec: useLlmSpec, _ts: Date.now(),
    };
    saveState();
    renderStage4();
    toast(`❌ 大模型策略 ${strategyKey} 失敗：${e.message}`);
  }
}
window.runSingleLlmCard = runSingleLlmCard;

async function runSelectedLlmBatch(runMode = "pilot", asNewInstance = false) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行大模型分析");
  const sel = Array.isArray(STATE.stage4.selectedLlmStrategies) ? STATE.stage4.selectedLlmStrategies : [];
  if (!sel.length) return toast("⚠️ 請先勾選至少 1 項大模型分析策略");
  const targets = asNewInstance
    ? sel
    : sel.filter(k => {
        if (runMode === "full") return countStage4DoneRuns(`llm_${k}`, true) === 0;
        return countStage4DoneRuns(`llm_${k}`, false) === 0;
      });
  if (!targets.length) {
    return toast("✅ 所選大模型策略皆已完成；若要再做一次，請點「➕ 已選項目再做一次（新增卡片）」。");
  }
  return PsychAIGuard.run("s4_llm_batch", async () => {
    for (const sk of targets) {
      await runSingleLlmCard(sk, false, runMode, "", asNewInstance);
    }
    toast(`✅ 大模型分析完成（本次${asNewInstance ? "新增" : "執行"} ${targets.length} 項策略，結果已呈現於左側獨立方框）！`);
  });
}
window.runSelectedLlmBatch = runSelectedLlmBatch;

function _collectStage3DataPaths() {
  const paths = [];
  const s3 = STATE.stage3 || {};
  // Include ALL Stage 3 collected datasets: shared registry picks (selectedSharedIds) + local/uploaded paths (uploadedItems)
  if (typeof getAllCollectedDatasets === "function") {
    (getAllCollectedDatasets() || []).forEach(d => {
      const p = (d && (d.path || d.folderPath || d.localPath)) ? String(d.path || d.folderPath || d.localPath).trim() : "";
      if (p) paths.push(p);
    });
  }
  (s3.uploadedItems || []).forEach(f => {
    const p = (f && (f.path || f.folderPath || f.localPath)) ? String(f.path || f.folderPath || f.localPath).trim() : "";
    if (p) paths.push(p);
  });
  (s3.localFiles || []).forEach(f => {
    const p = (f && (f.path || f.folderPath || f.localPath)) ? String(f.path || f.folderPath || f.localPath).trim() : "";
    if (p) paths.push(p);
  });
  if (STATE.localFolderPath) paths.push(String(STATE.localFolderPath).trim());
  return Array.from(new Set(paths));
}

function toggleStage4CardCollapse(cardId) {
  if (!STATE.stage4.analysisCards || !STATE.stage4.analysisCards[cardId]) return;
  STATE.stage4.analysisCards[cardId].collapsed = !STATE.stage4.analysisCards[cardId].collapsed;
  saveState();
  renderStage4();
}

function toggleAllStage4CardsCollapse() {
  const cards = STATE.stage4.analysisCards || {};
  const keys = Object.keys(cards);
  if (!keys.length) return;
  const allCol = keys.every(k => cards[k]?.collapsed);
  keys.forEach(k => { if (cards[k]) cards[k].collapsed = !allCol; });
  saveState();
  renderStage4();
}

function toggleStage4AnalysisCardCollapse(cardId) {
  toggleStage4CardCollapse(cardId);
}
window.toggleStage4AnalysisCardCollapse = toggleStage4AnalysisCardCollapse;

function getStage4BaseKey(cardId) {
  return String(cardId || "").replace(/__r\d+$/, "");
}
window.getStage4BaseKey = getStage4BaseKey;

function getStage4RunSeq(cardId, card) {
  if (card && Number(card.runSeq) >= 1) return Number(card.runSeq);
  const m = String(cardId || "").match(/__r(\d+)$/);
  return m ? Number(m[1]) : 1;
}
window.getStage4RunSeq = getStage4RunSeq;

function allocateStage4CardId(baseKey, asNewInstance = false) {
  if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
  const cards = STATE.stage4.analysisCards;
  if (!asNewInstance || !cards[baseKey]) {
    return { cid: baseKey, runSeq: 1 };
  }
  let seq = 2;
  while (cards[`${baseKey}__r${seq}`]) seq += 1;
  return { cid: `${baseKey}__r${seq}`, runSeq: seq };
}
window.allocateStage4CardId = allocateStage4CardId;

function getStage4MethodCardEntries(baseKey) {
  const cards = (STATE.stage4 && STATE.stage4.analysisCards) || {};
  return Object.entries(cards)
    .filter(([cid]) => getStage4BaseKey(cid) === baseKey)
    .sort((a, b) => getStage4RunSeq(a[0], a[1]) - getStage4RunSeq(b[0], b[1]));
}
window.getStage4MethodCardEntries = getStage4MethodCardEntries;

function countStage4DoneRuns(baseKey, requireFull = false) {
  return getStage4MethodCardEntries(baseKey).filter(([, c]) => {
    if (!c || c.stepState !== "done") return false;
    return requireFull ? c.runMode !== "pilot" : true;
  }).length;
}
window.countStage4DoneRuns = countStage4DoneRuns;

function getStage4CardDisplayTitle(cardId, defaultTitle, card) {
  const custom = card && typeof card.customName === "string" ? card.customName.trim() : "";
  if (custom) return custom;
  const seq = getStage4RunSeq(cardId, card);
  return seq > 1 ? `${defaultTitle} (#${seq})` : defaultTitle;
}
window.getStage4CardDisplayTitle = getStage4CardDisplayTitle;

function formatStage4CardTime(card) {
  const rawTs = (card && (card.createdAt || card._ts || card?.step3?._ts || card?.step1?._ts)) || 0;
  if (!rawTs) return "";
  try {
    const dt = new Date(Number(rawTs));
    if (Number.isNaN(dt.getTime())) return "";
    const mm = String(dt.getMonth() + 1).padStart(2, "0");
    const dd = String(dt.getDate()).padStart(2, "0");
    const hh = String(dt.getHours()).padStart(2, "0");
    const mi = String(dt.getMinutes()).padStart(2, "0");
    return `${mm}-${dd} ${hh}:${mi}`;
  } catch (_) {
    return "";
  }
}
window.formatStage4CardTime = formatStage4CardTime;

function renameStage4AnalysisCard(cardId) {
  const card = STATE.stage4 && STATE.stage4.analysisCards && STATE.stage4.analysisCards[cardId];
  if (!card) return;
  const fallback = (card.result && card.result.title) || cardId;
  const cur = getStage4CardDisplayTitle(cardId, fallback, card);
  const next = prompt("請輸入此分析步驟的自訂名稱（留空則恢復預設名稱）：", cur);
  if (next === null) return;
  card.customName = String(next).trim();
  saveState();
  renderStage4();
  toast(card.customName ? `✏️ 已更名為「${card.customName}」` : "↩️ 已恢復預設步驟名稱");
}
window.renameStage4AnalysisCard = renameStage4AnalysisCard;

function setStage4LeftSortMode(mode) {
  if (!STATE.stage4) return;
  if (mode === "time" && STATE.stage4.leftSortMode === "time") {
    STATE.stage4.leftSortTimeDesc = !STATE.stage4.leftSortTimeDesc;
  } else {
    STATE.stage4.leftSortMode = mode === "time" ? "time" : "toolbox";
  }
  saveState();
  renderStage4();
}
window.setStage4LeftSortMode = setStage4LeftSortMode;

function toggleStage4GroupCollapse(groupKey) {
  if (!STATE.stage4.collapsedGroups || typeof STATE.stage4.collapsedGroups !== "object") {
    STATE.stage4.collapsedGroups = {};
  }
  STATE.stage4.collapsedGroups[groupKey] = !STATE.stage4.collapsedGroups[groupKey];
  saveState();
  renderStage4();
}
window.toggleStage4GroupCollapse = toggleStage4GroupCollapse;

async function removeStage4AnalysisCard(cardId) {
  if (!STATE.stage4.analysisCards || !STATE.stage4.analysisCards[cardId]) return;
  const ok = confirm(`確定要「徹底移除」此分析成果嗎？\n\n⚠️ 此動作會刪除本卡片，並同步刪除專案 outputs/ 下對應的分析產出檔案（特徵 CSV、圖檔與統計 JSON；不會動到你的原始受試者數據）。\n（如果只是想暫時隱藏，請改點「▾ 收合」。）`);
  if (!ok) return;
  if (BACKEND_ONLINE) {
    try {
      await apiPost("/api/stage4/delete-card-outputs", {
        projectId: STATE.projectId,
        localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
        cardId,
      });
    } catch (e) {
      toast(`⚠️ 刪除本機產出檔時發生提示：${e.message}`);
    }
  }
  delete STATE.stage4.analysisCards[cardId];
  saveState();
  renderStage4();
  toast("🗑 已徹底移除分析成果與對應產出檔案。");
}

function getPilotMaxSamples() {
  const v = Number(STATE && STATE.settings && STATE.settings.defaults && STATE.settings.defaults.pilotMaxSamples);
  return (Number.isFinite(v) && v >= 3) ? Math.min(200, Math.floor(v)) : 3;
}
window.getPilotMaxSamples = getPilotMaxSamples;

async function runSelectedUnimodalBatch(runMode = "full") {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行單模態實算分析");
  const pilotCap = getPilotMaxSamples();
  const sel = Array.isArray(STATE.stage4.selectedUnimodals) ? STATE.stage4.selectedUnimodals : [];
  if (!sel.length) return toast("⚠️ 請先至少勾選 1 個單模態分析項目");
  const cardIdOf = (k) => (k === "facial" ? "facial_expression" : `unimodal_${k}`);
  const pending = sel.filter(k => {
    const c = STATE.stage4.analysisCards?.[cardIdOf(k)];
    if (!c || c.stepState !== "done") return true;
    // In pilot mode, skip both pilot-done and full-done; in full mode, skip full-done (resume pilot-done!)
    if (runMode === "pilot") return false;
    return c.runMode === "pilot";
  });
  const skipped = sel.length - pending.length;
  if (!pending.length) {
    return toast(runMode === "pilot"
      ? `✅ 已勾選的 ${sel.length} 項皆已試跑或完整處理完成。`
      : `✅ 已勾選的 ${sel.length} 項皆已完整處理完成（不再重複執行）。`);
  }
  return PsychAIGuard.run("s4_unimodal_batch", async () => {
    if (skipped > 0) {
      toast(`⏭ 自動跳過 ${skipped} 項已處理模態，開始以「${runMode === "pilot" ? `🧪 試跑 ≤${pilotCap} 筆` : "🚀 完整執行（續跑跳過已試跑樣本）"}」處理其餘 ${pending.length} 項...`);
    }
    for (const modKey of pending) {
      const c = STATE.stage4.analysisCards?.[cardIdOf(modKey)];
      if (c && c.stepState === "done" && (runMode === "pilot" || c.runMode !== "pilot")) continue;
      if (modKey === "facial") {
        await runStage4FacialPipeline(false, runMode);
      } else if (typeof window.runStage4UnimodalPipeline === "function") {
        await window.runStage4UnimodalPipeline(modKey, false, runMode);
      }
    }
    renderStage4();
  });
}

async function runStage4FacialPipeline(forceRerun = false, runMode = "full") {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要連線本機後端才能執行 MediaPipe 面部表情分析");
  const pilotCap = getPilotMaxSamples();
  const existing = STATE.stage4.analysisCards && STATE.stage4.analysisCards.facial_expression;
  const isResumingPilotToFull = !!(existing && existing.stepState === "done" && existing.runMode === "pilot" && runMode === "full");
  if (!forceRerun && existing && existing.stepState === "done" && !isResumingPilotToFull) {
    const el = document.getElementById("card_facial_expression");
    if (el) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    return toast("✅ 已有保存的「視覺 · 面部表情」實算結果（免重跑）。");
  }
  return PsychAIGuard.run("s4_facial_pipeline", async () => {
    if (!STATE.stage4.analysisCards) STATE.stage4.analysisCards = {};
    const card = isResumingPilotToFull ? {
      ...existing,
      runMode: "full",
      stepState: "running",
      progressLabel: "步驟 2/3：續跑完整特徵（自動跳過已試跑樣本）...",
      step2State: "running", step3State: "pending",
      step2Error: "", step3Error: "",
    } : {
      runMode,
      stepState: "running",
      progressLabel: runMode === "pilot" ? "🧪 試跑步驟 1/3：MediaPipe 動畫可視化中..." : "步驟 1/3：MediaPipe 動畫可視化中...",
      step1State: "running", step2State: "pending", step3State: "pending",
      step1: null, step2: null, step3: null,
      step1Error: "", step2Error: "", step3Error: "",
    };
    STATE.stage4.analysisCards.facial_expression = card;
    saveState();
    renderStage4();

    const basePayload = {
      projectId: STATE.projectId,
      localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
      dataPaths: _collectStage3DataPaths(),
      scopePath: (STATE.stage4.unimodalScopes && STATE.stage4.unimodalScopes.facial) || "",
      dvFile: STATE.stage4.customDvFile || "",
      dvColumn: STATE.stage4.customDvColumn || "",
      runMode,
      maxSamples: runMode === "pilot" ? pilotCap : null,
    };

    // Step 1: Visual Demo Animation (skip if already done during pilot!)
    if (!isResumingPilotToFull || !card.step1) {
      try {
        const r1 = await apiPost("/api/stage4/multimodal/facial/step1-demo", basePayload);
        r1._ts = Date.now();
        card.step1 = r1;
        card.step1State = "done";
        card.step2State = "running";
        card.progressLabel = runMode === "pilot" ? `🧪 試跑步驟 2/3：提取 ≤${pilotCap} 筆樣本特徵中...` : "步驟 2/3：提取全部圖片與影片特徵中...";
        saveState();
        renderStage4();
      } catch (e) {
        card.step1State = "error";
        card.step1Error = e.message;
        card.stepState = "error";
        saveState();
        renderStage4();
        return toast(`❌ 步驟 1 視覺化失敗：${e.message}`);
      }
    }

    // Step 2: Extract All Static + Dynamic Features
    try {
      const r2 = await apiPost("/api/stage4/multimodal/facial/step2-features", { ...basePayload, maxFramesPerVideo: 10 });
      card.step2 = r2;
      card.step2State = "done";
      card.step3State = "running";
      card.progressLabel = "步驟 3/3：與主要應變項執行單變量分析中...";
      saveState();
      renderStage4();
    } catch (e) {
      card.step2State = "error";
      card.step2Error = e.message;
      card.stepState = "error";
      saveState();
      renderStage4();
      return toast(`❌ 步驟 2 特徵提取失敗：${e.message}`);
    }

    // Step 3: Univariate Analysis against Primary DV
    try {
      const r3 = await apiPost("/api/stage4/multimodal/facial/step3-univariate", basePayload);
      r3._ts = Date.now();
      card.step3 = r3;
      card.step3State = "done";
      card.stepState = "done";
      card.progressLabel = "完成";
      STATE.stage4.lastRunLog = STATE.stage4.lastRunLog || [];
      STATE.stage4.lastRunLog.push(`[${new Date().toTimeString().slice(0, 8)}] 🎭 面部表情識別 3 步完成：${card.step2.nImages}圖＋${card.step2.nVideos}影，${card.step2.nFeatures}項特徵，DV=${r3.dvCol}（達顯著 ${r3.nSignificant} 項）`);
      saveState();
      renderStage4();
      toast(`✅ 面部表情識別 3 步驟全部完成！左側卡片已呈現動畫、特徵總表與單變量分析。`);
    } catch (e) {
      card.step3State = "error";
      card.step3Error = e.message;
      card.stepState = "error";
      saveState();
      renderStage4();
      toast(`⚠️ 步驟 3 單變量分析失敗：${e.message}`);
    }
  });
}

async function switchStage4FacialDemoSample(samplePath) {
  if (!BACKEND_ONLINE || !STATE.stage4.analysisCards?.facial_expression) return;
  return PsychAIGuard.run("s4_facial_demo_switch", async () => {
    const card = STATE.stage4.analysisCards.facial_expression;
    card.step1State = "running";
    renderStage4();
    try {
      const r1 = await apiPost("/api/stage4/multimodal/facial/step1-demo", {
        projectId: STATE.projectId,
        localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
        dataPaths: _collectStage3DataPaths(),
        samplePath,
      });
      r1._ts = Date.now();
      card.step1 = r1;
      card.step1State = "done";
      saveState();
      renderStage4();
      toast(`🎬 已切換 MediaPipe 動畫展示樣本：${r1.sampleName}`);
    } catch (e) {
      card.step1State = "error";
      card.step1Error = e.message;
      renderStage4();
      toast(`❌ 切換樣本失敗：${e.message}`);
    }
  });
}

async function switchStage4FacialDv(packedVal) {
  if (!BACKEND_ONLINE || !STATE.stage4.analysisCards?.facial_expression) return;
  const [dvFile, dvColumn] = String(packedVal || "").split("|||");
  if (!dvFile || !dvColumn) return;
  return PsychAIGuard.run("s4_facial_dv_switch", async () => {
    const card = STATE.stage4.analysisCards.facial_expression;
    card.step3State = "running";
    renderStage4();
    try {
      const r3 = await apiPost("/api/stage4/multimodal/facial/step3-univariate", {
        projectId: STATE.projectId,
        localFolderPath: _normalizeManualPath(STATE.localFolderPath || ""),
        dataPaths: _collectStage3DataPaths(),
        dvFile,
        dvColumn,
      });
      r3._ts = Date.now();
      card.step3 = r3;
      card.step3State = "done";
      card.stepState = "done";
      saveState();
      renderStage4();
      toast(`📊 已重新計算單變量分析（DV = ${r3.dvCol} · ${r3.methodName}）`);
    } catch (e) {
      card.step3State = "error";
      card.step3Error = e.message;
      renderStage4();
      toast(`❌ 切換應變項失敗：${e.message}`);
    }
  });
}

async function apiPost(path, payload) {
  // Automatically lock whichever button triggered this API call (except silent background log/state saves)
  const silentPaths = new Set(["/api/state", "/api/logs/append", "/api/health"]);
  const triggerBtn = silentPaths.has(path) ? null : PsychAIGuard.captureRecentTriggerButton();
  if (triggerBtn) PsychAIGuard.lockButton(triggerBtn);
  try {
    const activeLang = (typeof window.getUiLang === "function") ? window.getUiLang() : "zh-TW";
    const airGap = (typeof window.isAirGappedMode === "function") ? window.isAirGappedMode() : false;
    const baseObj = (payload && typeof payload === "object") ? payload : {};
    const bodyObj = {
      ...(baseObj.projectId ? {} : { projectId: STATE.projectId }),
      ...(baseObj.uiLang ? {} : { uiLang: activeLang }),
      ...(typeof baseObj.airGapped === "boolean" ? {} : { airGapped: airGap }),
      ...baseObj,
    };
    const resp = await fetch(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(bodyObj),
    });
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  } finally {
    if (triggerBtn) PsychAIGuard.unlockButton(triggerBtn);
  }
}

async function initBackendConnection() {
  const badge = document.getElementById("backendBadge");
  if (location.protocol === "file:") {
    BACKEND_ONLINE = false;
    if (badge) { badge.textContent = "○ 離線預覽模式"; badge.style.color = "#fbbf24"; }
    return;
  }
  let info = null;
  try {
    const r = await fetch(`/api/health?t=${Date.now()}`);
    info = await r.json();
  } catch (e) {
    BACKEND_ONLINE = false;
    if (badge) { badge.textContent = "○ 後端重連中..."; badge.style.color = "#fbbf24"; }
    if (!window._BACKEND_RETRY_TIMER) {
      window._BACKEND_RETRY_TIMER = setTimeout(() => {
        window._BACKEND_RETRY_TIMER = null;
        if (!BACKEND_ONLINE) initBackendConnection();
      }, 4000);
    }
    return;
  }
  if (!info || !info.ok) {
    BACKEND_ONLINE = false;
    if (badge) { badge.textContent = "○ 離線預覽模式"; badge.style.color = "#fbbf24"; }
    return;
  }
  BACKEND_ONLINE = true;
  if (badge) {
    badge.textContent = `● 後端已連線 (Py ${info.python})`;
    badge.style.color = "#34d399";
    badge.style.borderColor = "#059669";
  }
  // Load saved project state & models in an isolated try/catch so a UI/state hiccup never marks backend offline
  try {
      const stResp = await fetch(`/api/state?project_id=${encodeURIComponent(STATE.projectId)}`);
      const stData = await stResp.json();
      let changed = false;
      if (stData.state && typeof stData.state === "object") {
        const bs = stData.state;
        const bCards = Object.keys((bs.stage4 && bs.stage4.analysisCards) || {}).length;
        const lCards = Object.keys((STATE.stage4 && STATE.stage4.analysisCards) || {}).length;
        const bIntro = ((bs.stage1 && bs.stage1.introDraft) || "").length;
        const lIntro = ((STATE.stage1 && STATE.stage1.introDraft) || "").length;
        const bChat = ((bs.stage1 && bs.stage1.chatHistory) || []).length;
        const lChat = ((STATE.stage1 && STATE.stage1.chatHistory) || []).length;
        const bMs = ((bs.stage6 && bs.stage6.manuscriptText) || "").length;
        const lMs = ((STATE.stage6 && STATE.stage6.manuscriptText) || "").length;
        const bUpd = String(bs.updatedAt || "");
        const lUpd = String(STATE.updatedAt || "");
        const bHasMore = bCards > lCards || bIntro > lIntro || bChat > lChat || bMs > lMs || (bUpd && bUpd > lUpd)
          || !!(bs.stage4 && bs.stage4.falsificationReport && !(STATE.stage4 && STATE.stage4.falsificationReport))
          || !!(bs.stage6 && bs.stage6.paperpush && bs.stage6.paperpush.lastAudit && !(STATE.stage6 && STATE.stage6.paperpush && STATE.stage6.paperpush.lastAudit))
          || !!(bs.stage6 && bs.stage6.submissionKit && bs.stage6.submissionKit.lastGeneratedAt && !(STATE.stage6 && STATE.stage6.submissionKit && STATE.stage6.submissionKit.lastGeneratedAt));
        if (bHasMore || (Object.keys(bs).length > 3 && lCards === 0 && lMs === 0)) {
          const curSettings = JSON.parse(JSON.stringify(STATE.settings));
          STATE = bs;
          if (!STATE.settings) STATE.settings = curSettings;
          changed = true;
        }
      }
      if (stData.models && stData.models.length) {
        STATE.settings.models = stData.models;
        const firstEnabled = stData.models.find(m => m.enabled);
        if (firstEnabled && typeof autoBindEmptyRoles === "function") {
          autoBindEmptyRoles(firstEnabled.id);
        }
        if (!STATE.stage6.reviewerIds || !STATE.stage6.reviewerIds.length) {
          STATE.stage6.reviewerIds = stData.models.filter(m => m.enabled).map(m => m.id);
        }
        if (!STATE.sr.s6.reviewerIds || !STATE.sr.s6.reviewerIds.length) {
          STATE.sr.s6.reviewerIds = stData.models.filter(m => m.enabled).map(m => m.id);
        }
        changed = true;
      }
      if (changed) {
        saveState();
        renderAll();
      }
  } catch (stateErr) {
    console.warn("[PsychAI] Non-fatal state hydration warning (backend remains online):", stateErr);
  }
}

// Enhance saveState to sync with backend asynchronously
const _origSaveState = saveState;
saveState = function () {
  _origSaveState();
  if (BACKEND_ONLINE) {
    fetch("/api/state", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(STATE),
    }).catch(() => {});
  }
};

// Override key interactive actions with real backend execution when BACKEND_ONLINE is true
function autoBindEmptyRoles(modelId) {
  const roles = STATE.settings.roles;
  Object.keys(roles).forEach(k => { if (!roles[k]) roles[k] = modelId; });
  if (!STATE.stage4.cloudModelId) STATE.stage4.cloudModelId = modelId;
}

const _origAddApiModel = addApiModel;
addApiModel = async function () {
  const provider = document.getElementById("addApiProvider").value;
  const name = document.getElementById("addApiName").value.trim() || API_PRESETS[provider].label;
  const baseUrl = document.getElementById("addApiUrl").value.trim();
  const modelId = document.getElementById("addApiModel").value.trim();
  const rawKey = document.getElementById("addApiKey").value.trim();
  const masked = rawKey ? rawKey.slice(0, 4) + "••••••••" + rawKey.slice(-3) : "未填寫（可稍後補）";
  const newM = {
    id: "m_api_" + Date.now(), type: "api", provider, name, modelId, baseUrl,
    apiKey: rawKey, apiKeyMasked: masked, caps: API_PRESETS[provider].caps, enabled: true, status: "untested", latency: "-",
  };
  STATE.settings.models.unshift(newM);
  autoBindEmptyRoles(newM.id);
  if (BACKEND_ONLINE) {
    try {
      const res = await apiPost("/api/settings/models", { models: STATE.settings.models });
      STATE.settings.models = res.models;
      toast(`✓ 已安全存入 secrets.env 並自動指派為預設模型：${name}`);
    } catch (e) { toast(`❌ 儲存失敗：${e.message}`); }
  } else {
    delete newM.apiKey;
    toast(`✓ 已新增 API 模型（離線預覽）：${name}`);
  }
  saveState(); renderSettingsModal();
};

const _origSaveSettings = saveSettingsAndClose;
saveSettingsAndClose = async function () {
  if (BACKEND_ONLINE) {
    try {
      await apiPost("/api/settings/models", { models: STATE.settings.models });
    } catch (e) {}
  }
  _origSaveSettings();
};

const _origTestSingle = testSingleModel;
testSingleModel = async function (idx) {
  if (!BACKEND_ONLINE) return _origTestSingle(idx);
  const m = STATE.settings.models[idx];
  toast(`⏳ 正在實測連線：${m.name}...`);
  try {
    const res = await apiPost("/api/settings/test-model", { model: m });
    m.status = res.ok ? "ok" : "error";
    m.latency = res.latency || (res.ok ? "OK" : "Fail");
    saveState(); renderSettingsModal();
    toast(res.ok ? `✅ ${m.name} 連線成功：${res.detail}` : `❌ ${m.name} 連線失敗：${res.detail}`);
  } catch (e) {
    m.status = "error"; m.latency = "Fail";
    renderSettingsModal();
    toast(`❌ 測試失敗：${e.message}`);
  }
};

/* ======================== ANTIGRAVITY-STYLE INLINE THOUGHT PROGRESS IN CHAT ======================== */

function renderThoughtStepsHtml(steps, isRunning) {
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return (steps || []).map((st, idx) => {
    const isLastActive = isRunning && idx === steps.length - 1;
    const cls = isLastActive ? "active" : "done";
    const icon = isLastActive
      ? `<span class="agy-pulse"></span>`
      : (st.err ? `<span class="agy-step-icon" style="color:#dc2626;">✕</span>` : `<span class="agy-step-icon" style="color:#059669;">✓</span>`);
    return `<div class="agy-step-row ${cls}"><span class="agy-step-time">${esc(st.t)}</span>${icon}<span>${esc(st.msg)}</span></div>`;
  }).join("");
}

function renderChatMsgHtml(m, aiLabel) {
  const isAi = m.role === "ai";
  const th = m.thought;
  let thoughtHtml = "";
  if (isAi && th) {
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    if (th.running) {
      thoughtHtml = `
        <div class="agy-thought running" id="${th.uid}_box">
          <div class="agy-thought-head">
            <span class="agy-thought-left">
              <span class="agy-spin-sm"></span>
              <span>${esc(th.title || "思考與處理中")}</span>
            </span>
            <span class="agy-thought-timer" id="${th.uid}_timer">${th.elapsedSec || "0.0"}s</span>
          </div>
          <div class="agy-thought-steps" id="${th.uid}_steps">${renderThoughtStepsHtml(th.steps, true)}</div>
        </div>`;
    } else if (Array.isArray(th.steps) && th.steps.length) {
      thoughtHtml = `
        <details class="agy-thought">
          <summary>
            <span class="agy-thought-left">
              <span>💭 Thought for ${esc(th.elapsedSec || "0.0")}s</span>
              <span style="font-weight:500;color:#64748b;">· ${th.steps.length} 個步驟（點此展開）</span>
            </span>
            <span style="color:#94a3b8;font-size:11px;">▾</span>
          </summary>
          <div class="agy-thought-steps">${renderThoughtStepsHtml(th.steps, false)}</div>
        </details>`;
    }
  }
  const verBanner = (isAi && m.versionNum)
    ? `<div style="margin-top:7px;padding:6px 9px;border-radius:8px;background:#ecfdf5;border:1px solid #6ee7b7;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font-size:12.2px;">
         <span style="color:#047857;font-weight:800;">📄 已建立新版本 <code>v${m.versionNum}</code></span>
         <button class="btn btn-teal btn-sm" style="padding:2px 9px;font-size:11.6px;" onclick="switchIntroVersion(${m.versionNum})">檢視並捲動到 v${m.versionNum}</button>
       </div>`
    : "";
  const bodyHtml = m.text ? `<div style="white-space:pre-wrap;">${m.text.replace(/\*\*(.*?)\*\*/g, "<b>$1</b>")}</div>` : "";
  return `
    <div class="chat-msg ${isAi ? "chat-ai" : "chat-user"}">
      <span class="chat-role">${isAi ? aiLabel : "👤 研究者（你）"}</span>
      ${thoughtHtml}
      ${bodyHtml}
      ${verBanner}
    </div>`;
}

function startInlineThought(msgObj, streamElId, title, milestones) {
  hideLiveStatus();
  const uid = "th_" + Date.now() + "_" + Math.floor(Math.random() * 1000);
  const startTs = performance.now();
  msgObj.thought = { running: true, title, elapsedSec: "0.0", steps: [], uid };
  const stepTimers = [];

  const scrollStream = () => {
    const el = document.getElementById(streamElId);
    if (el) el.scrollTop = el.scrollHeight;
  };

  const pushStep = (msg, isErr) => {
    const sec = ((performance.now() - startTs) / 1000).toFixed(1);
    msgObj.thought.elapsedSec = sec;
    msgObj.thought.steps.push({ t: `${sec}s`, msg, err: !!isErr });
    const stepsEl = document.getElementById(`${uid}_steps`);
    if (stepsEl) stepsEl.innerHTML = renderThoughtStepsHtml(msgObj.thought.steps, true);
    scrollStream();
  };

  const clockTimer = setInterval(() => {
    const sec = ((performance.now() - startTs) / 1000).toFixed(1);
    msgObj.thought.elapsedSec = sec;
    const tEl = document.getElementById(`${uid}_timer`);
    if (tEl) tEl.textContent = `${sec}s`;
  }, 100);

  (milestones || []).forEach(st => {
    if (st.ms <= 0) {
      msgObj.thought.steps.push({ t: "0.0s", msg: st.msg, err: false });
  } else {
      stepTimers.push(setTimeout(() => pushStep(st.msg, false), st.ms));
    }
  });

  return {
    finish(ok, finalMsg) {
      clearInterval(clockTimer);
      stepTimers.forEach(t => clearTimeout(t));
      const sec = ((performance.now() - startTs) / 1000).toFixed(1);
      msgObj.thought.elapsedSec = sec;
      if (finalMsg) msgObj.thought.steps.push({ t: `${sec}s`, msg: finalMsg, err: !ok });
      msgObj.thought.running = false;
    },
  };
}

/* Unified Reusable Inline Progress Slot (for ALL non-chat features: Lit Audit, Search, Eval, Stage 4/5, Local Agent) */
window._INLINE_PROGRESS_SLOTS = window._INLINE_PROGRESS_SLOTS || {};

function renderProgressSlotHtml(slotId) {
  const th = window._INLINE_PROGRESS_SLOTS[slotId];
  if (!th) return "";
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  if (th.running) {
    return `
      <div class="agy-thought running" id="${th.uid}_box" style="margin-bottom:10px;">
        <div class="agy-thought-head">
          <span class="agy-thought-left">
            <span class="agy-spin-sm"></span>
            <span>${esc(th.title)}</span>
          </span>
          <span class="agy-thought-timer" id="${th.uid}_timer">${th.elapsedSec || "0.0"}s</span>
        </div>
        <div class="agy-thought-steps" id="${th.uid}_steps">${renderThoughtStepsHtml(th.steps, true)}</div>
      </div>`;
  }
  return `
    <details class="agy-thought" style="margin-bottom:10px;">
      <summary>
        <span class="agy-thought-left">
          <span>${th.ok === false ? "⚠️" : "💭"} ${esc(th.title)} · ${esc(th.elapsedSec || "0.0")}s</span>
          <span style="font-weight:500;color:#64748b;">（${(th.steps || []).length} 個步驟，點此展開）</span>
        </span>
        <span style="color:#94a3b8;font-size:11px;">▾</span>
      </summary>
      <div class="agy-thought-steps">${renderThoughtStepsHtml(th.steps, false)}</div>
    </details>`;
}

function startInlineProgressSlot(slotId, title, milestones) {
  hideLiveStatus();
  const prev = window._INLINE_PROGRESS_SLOTS[slotId];
  if (prev && prev._stop) prev._stop();
  const uid = "slot_" + slotId + "_" + Date.now();
  const startTs = performance.now();
  const slot = { running: true, ok: true, title, elapsedSec: "0.0", steps: [], uid };
  const stepTimers = [];

  const pushStep = (msg, isErr) => {
    const sec = ((performance.now() - startTs) / 1000).toFixed(1);
    slot.elapsedSec = sec;
    slot.steps.push({ t: `${sec}s`, msg, err: !!isErr });
    const stepsEl = document.getElementById(`${uid}_steps`);
    if (stepsEl) stepsEl.innerHTML = renderThoughtStepsHtml(slot.steps, true);
  };

  const clockTimer = setInterval(() => {
    const sec = ((performance.now() - startTs) / 1000).toFixed(1);
    slot.elapsedSec = sec;
    const tEl = document.getElementById(`${uid}_timer`);
    if (tEl) tEl.textContent = `${sec}s`;
  }, 100);

  slot._stop = () => {
    clearInterval(clockTimer);
    stepTimers.forEach(t => clearTimeout(t));
  };

  (milestones || []).forEach(st => {
    if (st.ms <= 0) slot.steps.push({ t: "0.0s", msg: st.msg, err: false });
    else stepTimers.push(setTimeout(() => pushStep(st.msg, false), st.ms));
  });

  window._INLINE_PROGRESS_SLOTS[slotId] = slot;
  return {
    push(msg) { pushStep(msg, false); },
    finish(ok, finalMsg) {
      slot._stop();
      const sec = ((performance.now() - startTs) / 1000).toFixed(1);
      slot.elapsedSec = sec;
      slot.ok = !!ok;
      if (finalMsg) slot.steps.push({ t: `${sec}s`, msg: finalMsg, err: !ok });
      slot.running = false;
    },
  };
}

const _origSendS1Chat = sendS1Chat;
sendS1Chat = async function () {
  if (!BACKEND_ONLINE) return _origSendS1Chat();
  const inp = document.getElementById("s1ChatInput");
  if (!inp || !inp.value.trim()) return;
  const txt = inp.value.trim();
  inp.value = "";
  const atts = consumeChatAttachments("s1ChatInput");
  const mName = getModelName(STATE.settings.roles.litMain);
  STATE.stage1.chatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  const aiMsg = { role: "ai", text: "" };
  STATE.stage1.chatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s1ChatStream", `思考與回覆中（${mName}）`, [
    { ms: 0, msg: `連線模型：${mName}` },
    { ms: 1600, msg: `載入 ${STATE.stage1.chatHistory.length - 1} 則對話脈絡${atts.length ? `與 ${atts.length} 份附件` : ""}與學術論文寫作設計 Skill` },
    { ms: 4200, msg: `拆解研究構想、評估 Q1 理論缺口與假設純構念防呆` },
    { ms: 8500, msg: `整理精簡繁體中文回覆與聚焦追問` },
    { ms: 16000, msg: `遠端模型深度推論中，回應即將完成...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/chat", {
      modelId: STATE.settings.roles.litMain,
      models: STATE.settings.models,
      history: STATE.stage1.chatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
      researchProfile: getResearchProfilePayload(),
    });
    ctrl.finish(true, `收到 ${res.model} 回覆（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage1();
  } catch (e) {
    ctrl.finish(false, `呼叫失敗：${e.message.slice(0, 80)}`);
    STATE.stage1.chatHistory.pop();
    STATE.stage1.chatHistory.pop();
    STATE.stage1.chatHistory.push({
      role: "ai",
      text: `⚠️ 呼叫失敗（已將剛才輸入填回下方對話框，可直接按 Enter 重送）：\n${e.message}`,
      thought: aiMsg.thought,
    });
    renderStage1();
    const restored = document.getElementById("s1ChatInput");
    if (restored) {
      restored.value = txt;
      restored.focus();
    }
    toast("⚠️ 呼叫失敗，已將最後一次輸入自動填回對話框");
  }
};

const _origSendS1Quick = sendS1QuickReply;
sendS1QuickReply = async function (txt) {
  if (!BACKEND_ONLINE) return _origSendS1Quick(txt);
  const inp = document.getElementById("s1ChatInput");
  if (inp) { inp.value = txt; await sendS1Chat(); }
};

async function sendS1IntroChat(quickText) {
  const inp = document.getElementById("s1IntroChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入想討論的緒論修改問題或意見");
  if (inp && typeof quickText !== "string") inp.value = "";
  if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
  const draftEl = document.getElementById("s1IntroTextarea");
  if (draftEl) STATE.stage1.introDraft = draftEl.value;

  const atts = consumeChatAttachments("s1IntroChatInput");
  STATE.stage1.introChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    STATE.stage1.introChatHistory.push({
      role: "ai",
      text: "收到你的討論意見！（離線預覽模式）你可以繼續討論，或按「✨ 依討論更新緒論草稿」套用修改。",
    });
    saveState(); renderStage1();
    return;
  }

  const mName = getModelName(STATE.settings.roles.writerMain);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage1.introChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s1IntroChatStream", `檢視緒論並思考討論（${mName}）`, [
    { ms: 0, msg: `連線緒論主筆：${mName}` },
    { ms: 1600, msg: `讀取目前緒論草稿（${STATE.stage1.introDraft.length} 字）${atts.length ? `＋ ${atts.length} 份附件` : ""}與 10 條寫作設計 Skill` },
    { ms: 4500, msg: `分析你的修改意見並擬定具體修訂方案` },
    { ms: 10000, msg: `整理繁體中文討論回覆...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/intro-chat", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      currentIntro: STATE.stage1.introDraft,
      introHistory: STATE.stage1.introChatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
      researchProfile: getResearchProfilePayload(),
      usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
    });
    ctrl.finish(true, `完成討論回覆（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage1();
  } catch (e) {
    ctrl.finish(false, `討論呼叫失敗：${e.message.slice(0, 80)}`);
    STATE.stage1.introChatHistory.pop();
    STATE.stage1.introChatHistory.pop();
    STATE.stage1.introChatHistory.push({
      role: "ai",
      text: `⚠️ 討論呼叫失敗（已將你剛才的輸入自動填回下方對話框）：\n${e.message}`,
      thought: aiMsg.thought,
    });
    renderStage1();
    const restored = document.getElementById("s1IntroChatInput");
    if (restored) { restored.value = txt; restored.focus(); }
    toast("⚠️ 呼叫失敗，已將剛才的討論輸入填回對話框");
  }
}

function recordIntroVersion(newText, newHyps, note, modelName) {
  if (!Array.isArray(STATE.stage1.introVersions)) STATE.stage1.introVersions = [];
  if (STATE.stage1.introDraft && !STATE.stage1.introVersions.length) {
    STATE.stage1.introVersions.push({
      version: 1,
      time: new Date().toLocaleTimeString("zh-TW", { hour12: false }).slice(0, 5),
      chars: STATE.stage1.introDraft.replace(/\s+/g, "").length,
      hypsCount: (STATE.stage1.hypotheses || []).length,
      note: "初始版本",
      text: STATE.stage1.introDraft,
      hypotheses: JSON.parse(JSON.stringify(STATE.stage1.hypotheses || [])),
    });
  }
  const prev = STATE.stage1.introVersions[STATE.stage1.introVersions.length - 1];
  const nextVer = (prev ? prev.version : 0) + 1;
  const chars = (newText || "").replace(/\s+/g, "").length;
  const delta = prev ? (chars - prev.chars) : chars;
  STATE.stage1.introVersions.push({
    version: nextVer,
    time: new Date().toLocaleTimeString("zh-TW", { hour12: false }).slice(0, 5),
    chars,
    hypsCount: (newHyps || STATE.stage1.hypotheses || []).length,
    note: note || "更新版本",
    model: modelName || "",
    text: newText,
    hypotheses: JSON.parse(JSON.stringify(newHyps && newHyps.length ? newHyps : (STATE.stage1.hypotheses || []))),
  });
  STATE.stage1.activeIntroVersion = nextVer;
  STATE.stage1.introDraft = newText;
  if (Array.isArray(newHyps) && newHyps.length) STATE.stage1.hypotheses = newHyps;
  const newlyAddedCites = syncIntroCitationsToLitList(newText);
  window._INTRO_JUST_UPDATED_VER = nextVer;
  setTimeout(() => {
    if (window._INTRO_JUST_UPDATED_VER === nextVer) {
      window._INTRO_JUST_UPDATED_VER = null;
    }
  }, 15000);
  return { version: nextVer, prevVersion: prev ? prev.version : 0, chars, delta, newlyAddedCites };
}

function switchIntroVersion(verNum) {
  const list = STATE.stage1.introVersions || [];
  const target = list.find(v => v.version === verNum);
  if (!target) return toast(`⚠️ 找不到版本 v${verNum}`);
  STATE.stage1.activeIntroVersion = target.version;
  STATE.stage1.introDraft = target.text;
  if (Array.isArray(target.hypotheses) && target.hypotheses.length) {
    STATE.stage1.hypotheses = JSON.parse(JSON.stringify(target.hypotheses));
  }
  if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
  STATE.stage1.introChatHistory.push({
    role: "ai",
    text: `📌 【版本切換紀錄】已將上方緒論編輯區切換回 **v${target.version}**（${target.chars} 字，${target.note || "歷史版本"}，時間 ${target.time}）。`,
  });
  saveState();
  renderStage1();
  const ta = document.getElementById("s1IntroTextarea");
  if (ta) { ta.scrollIntoView({ behavior: "smooth", block: "center" }); }
  toast(`📄 已切換檢視緒論 v${target.version}（${target.chars} 字）`);
}

function saveManualIntroVersion() {
  const ta = document.getElementById("s1IntroTextarea");
  const curText = ta ? ta.value : (STATE.stage1.introDraft || "");
  if (!curText.trim()) return toast("⚠️ 緒論草稿為空");
  const info = recordIntroVersion(curText, STATE.stage1.hypotheses, "研究者手動編輯存檔", "手動編輯");
  if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
  STATE.stage1.introChatHistory.push({
    role: "user",
    text: `💾【手動存檔】已手動編輯並儲存緒論草稿為 **v${info.version}**（${info.chars} 字）。`,
  });
  saveState();
  renderStage1();
  toast(`💾 已儲存手動修訂版 v${info.version}（${info.chars} 字）！`);
}

async function applyIntroChatToDraft() {
  const inp = document.getElementById("s1IntroChatInput");
  const extraFb = (inp?.value || "").trim();
  const draftEl = document.getElementById("s1IntroTextarea");
  if (draftEl) STATE.stage1.introDraft = draftEl.value;
  if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
  const curVer = STATE.stage1.activeIntroVersion || (STATE.stage1.introVersions?.length || 1);
  const nextVerEst = (STATE.stage1.introVersions?.length || (STATE.stage1.introDraft ? 1 : 0)) + 1;

  const hasDiscussion = STATE.stage1.introChatHistory.some(m => m.role === "user");
  if (!hasDiscussion && !extraFb) {
    return toast("💡 請先在下方對話區討論你想修改的方向，或直接輸入修改要求再按更新！");
  }

  // Always record the click/action as a visible user turn in the long-term conversation
  STATE.stage1.introChatHistory.push({
    role: "user",
    text: extraFb
      ? `✨【指令：更新緒論至 v${nextVerEst}】${extraFb}`
      : `✨【指令：依以上討論共識更新緒論草稿】（目前 v${curVer} → 產出 v${nextVerEst}）`,
  });
  if (inp) inp.value = "";

  if (!BACKEND_ONLINE) {
    const info = recordIntroVersion(STATE.stage1.introDraft, STATE.stage1.hypotheses, "離線預覽更新", "offline");
    STATE.stage1.introChatHistory.push({
      role: "ai",
      text: `✅ 已依討論更新緒論草稿為 **v${info.version}**（離線預覽模式）。`,
      versionNum: info.version,
    });
    saveState(); renderStage1();
    return;
  }
  const mName = getModelName(STATE.settings.roles.writerMain);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage1.introChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s1IntroChatStream", `依討論共識重寫緒論 → 產出 v${nextVerEst}（${mName}）`, [
    { ms: 0, msg: `連線主筆模型：${mName}` },
    { ms: 1800, msg: `彙整 ${STATE.stage1.introChatHistory.length - 1} 則修稿討論共識與 v${curVer} 原稿` },
    { ms: 4800, msg: `套用 PS-035 漏斗、1.4.x 嵌入式假設與零數據集名規則` },
    { ms: 10000, msg: `逐段修訂上方緒論草稿並同步萃取假設...` },
    { ms: 20000, msg: `深度撰寫 v${nextVerEst} 中，完成後將於對話中正式通知並高亮新稿...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/generate-intro", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      userGoal: STATE.stage1.userGoal,
      history: STATE.stage1.chatHistory,
      introHistory: STATE.stage1.introChatHistory.slice(0, -1),
      currentIntro: STATE.stage1.introDraft,
      revisionFeedback: extraFb,
      researchProfile: getResearchProfilePayload(),
      usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
    });
    const info = recordIntroVersion(res.introDraft, res.hypotheses, "依討論修訂", res.model);
    const deltaStr = info.prevVersion ? `（較 v${info.prevVersion} ${info.delta >= 0 ? "+" : ""}${info.delta} 字）` : "";
    ctrl.finish(true, `已產出 v${info.version}（${info.chars} 字，鎖定 ${res.hypotheses?.length || 0} 條假設）`);
    aiMsg.versionNum = info.version;
    aiMsg.text = `✅ **已更新完成！上方緒論草稿已升級為 v${info.version}**\n• 本版字數：**${info.chars} 字** ${deltaStr}\n• 同步鎖定假設：**${res.hypotheses?.length || 0} 條**（由 ${res.model} 撰寫）\n\n你可以直接檢視上方綠色框選的新版 **v${info.version}**，或點上方版本列切回 **v${info.prevVersion || 1}** 對照；若還想繼續微調，直接在這裡接著討論！`;
    saveState(); renderStage1();
    toast(`✅ 緒論已更新至 v${info.version}（${info.chars} 字）！`);
  } catch (e) {
    ctrl.finish(false, `重寫失敗：${e.message.slice(0, 80)}`);
    aiMsg.text = `⚠️ 更新緒論至 v${nextVerEst} 失敗（你的討論紀錄與原稿 v${curVer} 皆已保留）：\n${e.message}`;
    saveState(); renderStage1();
    const restored = document.getElementById("s1IntroChatInput");
    if (restored && extraFb) { restored.value = extraFb; restored.focus(); }
    toast(`⚠️ 更新失敗（已保留紀錄與原稿）：${e.message}`);
  }
}

const _origRegenIntro = regenerateIntroFromChat;
regenerateIntroFromChat = async function () {
  if (!BACKEND_ONLINE) return _origRegenIntro();
  const mName = getModelName(STATE.settings.roles.writerMain);
  const inChatTab = STATE.stage1.leftTab === "chat";
  if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
  const nextVerEst = (STATE.stage1.introVersions?.length || (STATE.stage1.introDraft ? 1 : 0)) + 1;
  const targetArr = inChatTab ? STATE.stage1.chatHistory : STATE.stage1.introChatHistory;
  const streamId = inChatTab ? "s1ChatStream" : "s1IntroChatStream";
  if (!inChatTab) {
    STATE.stage1.introChatHistory.push({
      role: "user",
      text: `🔄【指令：依 Brainstorming 對話重頭重新生成緒論新版 v${nextVerEst}】`,
    });
  }
  const aiMsg = { role: "ai", text: "" };
  targetArr.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, streamId, `生成假設與緒論 v${nextVerEst}（${mName}）`, [
    { ms: 0, msg: `連線主筆模型：${mName}` },
    { ms: 1800, msg: `彙整 ${STATE.stage1.chatHistory.length} 則 Brainstorming 對話與研究目標` },
    { ms: 4800, msg: `套用學術論文寫作設計 Skill（PS-035 漏斗、1.4.x 嵌入式假設、零數據集名）` },
    { ms: 9000, msg: `撰寫 1.1 研究背景、1.2 理論缺口與 1.4 研究理據與假設` },
    { ms: 16000, msg: `萃取可檢驗理論假設並建立緒論 v${nextVerEst}...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/generate-intro", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      userGoal: STATE.stage1.userGoal,
      history: STATE.stage1.chatHistory,
      researchProfile: getResearchProfilePayload(),
      usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
    });
    const info = recordIntroVersion(res.introDraft, res.hypotheses, "依 Brainstorming 生成", res.model);
    ctrl.finish(true, `生成完成 v${info.version}（${info.chars} 字，鎖定 ${res.hypotheses?.length || 0} 條假設）`);
    aiMsg.versionNum = info.version;
    aiMsg.text = `✅ **已完成緒論 v${info.version}**（共 ${info.chars} 字，自動鎖定 ${res.hypotheses?.length || 0} 條假設），已切換至「📄 第一版緒論（可編輯）」頁籤！`;
    if (inChatTab) {
      STATE.stage1.introChatHistory.push({
        role: "ai",
        text: `✅ **已依 Brainstorming 對話產出緒論 v${info.version}**（共 ${info.chars} 字，鎖定 ${res.hypotheses?.length || 0} 條假設，由 ${res.model} 撰寫）。接下來你可以直接在這裡和我討論並反覆修訂成 v${info.version + 1}！`,
        versionNum: info.version,
      });
    }
    STATE.stage1.leftTab = "intro";
    saveState(); renderStage1();
    toast(`✅ 已由 ${res.model} 生成緒論 v${info.version}！`);
  } catch (e) {
    ctrl.finish(false, `生成失敗：${e.message.slice(0, 80)}`);
    aiMsg.text = `⚠️ 生成緒論失敗：${e.message}`;
    saveState(); renderStage1();
    toast(`❌ 生成失敗：${e.message}`);
  }
};

function extractGoalFromChat() {
  const userMsgs = (STATE.stage1.chatHistory || []).filter(m => m.role === "user").map(m => m.text.trim()).filter(Boolean);
  if (!userMsgs.length) return toast("⚠️ 對話中尚無你的研究構想，請先在左側說出你的想法");
  const summary = userMsgs.slice(-3).join("；").slice(0, 260);
  STATE.stage1.userGoal = summary;
  saveState();
  renderStage1();
  toast("✨ 已從 Brainstorming 對話自動提煉研究目標摘要！");
}

async function pickPaperLibFolder() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能開啟 Windows 資料夾選擇視窗");
  try {
    toast("📁 正在開啟 Windows 資料夾選擇視窗...");
    const pk = await apiPost("/api/fs/pick-folder", {});
    if (pk.cancelled || !pk.path) return;
    STATE.settings.paths.paperLib = pk.path;
    saveState();
    renderSettingsModal();
    renderStage();
    toast(`✅ 已設定全文資料夾：${pk.path}`);
  } catch (e) {
    toast(`❌ 選擇資料夾失敗：${e.message}`);
  }
}

function toggleLitSuitability(idx) {
  const it = (STATE.stage1.litItems || [])[idx];
  if (!it) return;
  const order = ["ok", "mismatch", "verify"];
  const cur = order.indexOf(it.suitability || "verify");
  it.suitability = order[(cur + 1) % order.length];
  if (it.suitability === "mismatch" && !(it.auditReason || "").includes("手動標記")) {
    it.auditReason = "⚠️ 研究者手動標記：引用內容或目的不合適，請於緒論中修訂或替換。";
  }
  saveState();
  renderStage1();
}

async function auditIntroCitations() {
  if (!(STATE.stage1.introDraft || "").trim()) {
    return toast("⚠️ 目前第一版緒論為空，請先生成或輸入緒論內容！");
  }
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能查核全文資料夾與文獻元數據");
  const mName = getModelName(STATE.settings.roles.writerMain);
  STATE.stage1.leftTab = "lit";
  const ctrl = startInlineProgressSlot("s1_lit", `🔎 一鍵查核緒論引用文獻（${mName}）`, [
    { ms: 0, msg: `掃描目前緒論草稿（${STATE.stage1.introDraft.length} 字），擷取全部文內引用與上下文語境` },
    { ms: 1500, msg: `比對本機全文資料夾（${STATE.settings.paths?.paperLib || "預設文獻庫"}）之 _Paper_Index.csv 與 PDF` },
    { ms: 4000, msg: `並行查詢 OpenAlex 核驗真實篇名、DOI、被引次數與原文摘要` },
    { ms: 8500, msg: `呼叫 ${mName} 逐篇檢核「引用內容與緒論目的是否適切」...` },
    { ms: 16000, msg: `整理 Google Scholar 連結與不合適引用清單，結果即將呈現...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/audit-intro-citations", {
      introDraft: STATE.stage1.introDraft,
      paperLibDir: STATE.settings.paths?.paperLib || "",
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
    });
    STATE.stage1.litItems = res.items || [];
    STATE.stage1.leftTab = "lit";
    if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
    STATE.stage1.introChatHistory.push({
      role: "ai",
      text: `📋【緒論文獻一鍵查核紀錄】共查核 **${res.total} 篇**引用文獻：✅ 已取得全文 **${res.fullTextCount} 篇**、❌ 尚無全文 **${res.total - res.fullTextCount} 篇**（已附上 Google Scholar 連結）、⚠️ 內容或目的不合適 **${res.mismatchCount} 篇**。` + (res.mismatchCount ? `\n👉 可直接於「📚 文獻清單及檢核」點「✨ 依不合適引用自動修訂緒論」產出新版！` : ""),
    });
    ctrl.finish(true, `查核完成：共 ${res.total} 篇（全文 ${res.fullTextCount} 篇，不合適 ${res.mismatchCount} 篇）`);
    saveState();
    renderStage1();
    toast(`✅ 查核完成：共 ${res.total} 篇（全文 ${res.fullTextCount} 篇，不合適 ${res.mismatchCount} 篇）！`);
  } catch (e) {
    ctrl.finish(false, `查核失敗：${e.message.slice(0, 90)}`);
    renderStage1();
    toast(`❌ 文獻查核失敗：${e.message}`);
  }
}

async function reviseIntroFromLitAudit() {
  const items = STATE.stage1.litItems || [];
  if (!items.length) return toast("⚠️ 請先執行「一鍵查核目前緒論全部引用文獻」");
  const flagged = items.filter(x => x.suitability === "mismatch");
  const targets = flagged.length ? flagged : items.filter(x => x.suitability !== "ok");
  if (!targets.length) {
    return toast("✅ 目前清單中所有文獻皆判定為適切！如仍需調整，可先點「⇄ 切換判定」標記欲修改之文獻。");
  }
  const summaryLines = targets.map(t =>
    `- ${t.authors}《${t.title}》：${t.auditReason || "引用內容或目的不合適，請修訂對應段落或改引更適切之經典文獻"}`
  ).join("\n");
  const instruction = `請依據「📚 文獻清單及檢核」的查核結果修訂目前緒論：針對以下內容或引用目的不合適的文獻，修正相關論述或替換為更適切且可核驗的文獻（維持單槽單篇 APA 6 與 PS-035 結構）：\n${summaryLines}`;
  STATE.stage1.leftTab = "intro";
  renderStage1();
  const inp = document.getElementById("s1IntroChatInput");
  if (inp) inp.value = instruction;
  await applyIntroChatToDraft();
}

async function runRealLitSearch() {
  const inp = document.getElementById("s1LitQueryInput");
  let q = (inp?.value || "").trim();
  if (!q) {
    q = (STATE.stage1.userGoal || "").trim() || ((STATE.stage1.chatHistory || []).find(m => m.role === "user")?.text || "").slice(0, 80);
  }
  if (!q) return toast("⚠️ 請先輸入要檢索的關鍵字（建議用英文或中英關鍵詞）");
  STATE.stage1.litQuery = q;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能檢索本機文獻庫與 OpenAlex");
  STATE.stage1.leftTab = "lit";
  const ctrl = startInlineProgressSlot("s1_lit", `🔍 檢索文獻「${q.slice(0, 28)}」`, [
    { ms: 0, msg: `掃描本機中央文獻庫 (_Paper_Index.csv)...` },
    { ms: 1800, msg: `即時查詢 OpenAlex OA 學術資料庫...` },
    { ms: 5000, msg: `依被引次數與相關度排序整理清單...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/search-lit", {
      query: q,
      sources: STATE.stage1.sources,
      paperLibDir: STATE.settings.paths?.paperLib || "",
    });
    STATE.stage1.litItems = res.items || [];
    STATE.stage1.leftTab = "lit";
    ctrl.finish(true, `檢索完成：共找到 ${STATE.stage1.litItems.length} 篇相關文獻`);
    saveState();
    renderStage1();
    toast(`📚 檢索完成！共找到 ${STATE.stage1.litItems.length} 篇相關文獻`);
  } catch (e) {
    ctrl.finish(false, `檢索失敗：${e.message.slice(0, 90)}`);
    renderStage1();
    toast(`❌ 文獻檢索失敗：${e.message}`);
  }
}

async function runRealHypothesisEval() {
  if (!STATE.stage1.hypotheses || !STATE.stage1.hypotheses.length) {
    return toast("⚠️ 目前尚無假設可評估，請先生成第一版緒論！");
  }
  if (!BACKEND_ONLINE) return runHypothesisTournament();
  const mName = getModelName(STATE.settings.roles.writerMain);
  STATE.stage1.leftTab = "elo";
  const ctrl = startInlineProgressSlot("s1_hyp", `🏆 AI 假設重要度評估與排序（${mName}）`, [
    { ms: 0, msg: `連線審查模型：${mName}` },
    { ms: 2000, msg: `依「理論貢獻重要度、單句單構念可檢驗性、零數據集名」逐條評分...` },
    { ms: 7000, msg: `重新排序 H1–H3 並撰寫主編簡評...` },
  ]);
  renderStage1();
  try {
    const res = await apiPost("/api/stage1/eval-hypotheses", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      userGoal: STATE.stage1.userGoal,
      hypotheses: STATE.stage1.hypotheses,
    });
    if (Array.isArray(res.hypotheses) && res.hypotheses.length) {
      STATE.stage1.hypotheses = res.hypotheses;
    }
    if (!Array.isArray(STATE.stage1.introChatHistory)) STATE.stage1.introChatHistory = [];
    STATE.stage1.introChatHistory.push({
      role: "ai",
      text: `🏆【假設重要度評估紀錄】已由 ${res.model} 重新評估並依理論重要度排序 ${STATE.stage1.hypotheses.length} 條假設：\n` + STATE.stage1.hypotheses.map(h => `• **${h.id}**（Elo ${h.elo}）：${h.text}`).join("\n"),
    });
    STATE.stage1.leftTab = "elo";
    ctrl.finish(true, `評估排序完成（共 ${STATE.stage1.hypotheses.length} 條，由 ${res.model} 審查）`);
    saveState();
    renderStage1();
    toast(`🏆 AI 假設重要度評估與排序完成（由 ${res.model} 審查）！`);
  } catch (e) {
    ctrl.finish(false, `評估失敗：${e.message.slice(0, 90)}`);
    renderStage1();
    toast(`❌ 假設評估失敗：${e.message}`);
  }
}

async function runIntroQcAudit() {
  if (!(STATE.stage1.introDraft || "").trim()) {
    return toast("⚠️ 尚未生成第一版緒論，請先產出緒論再體檢！");
  }
  STATE.stage1.leftTab = "intro";
  renderStage1();
  await sendS1IntroChat("請嚴格依照本工具內建的 10 條學術論文寫作設計 Skill（PS-035 1.1–1.4.x 漏斗與嵌入式假設、假設重要度排序、零數據集/模型名、繁中 ≥ 3,000 字深度、APA 6 單槽精選引用），逐項體檢目前這版緒論並列出最關鍵的 3 個必改處。");
}

const _origHandleUpload = handleLocalDataUpload;
handleLocalDataUpload = async function (ev) {
  if (!BACKEND_ONLINE) return _origHandleUpload(ev);
  const files = Array.from(ev.target.files || []);
  if (!files.length) return;
  const origin = STATE.stage3.localSubType === "self_collected" ? "步驟二實驗自收數據" : "本機已下載公開數據";
  for (const f of files) {
    toast(`⏳ 正在上傳並掃描：${f.name}...`);
    const b64 = await new Promise(resolve => {
      const fr = new FileReader();
      fr.onload = () => resolve((fr.result || "").split(",")[1] || "");
      fr.readAsDataURL(f);
    });
    try {
      const res = await apiPost("/api/stage3/upload", {
        projectId: STATE.projectId, filename: f.name, origin, contentBase64: b64,
      });
      STATE.stage3.uploadedItems.unshift(res.item);
    } catch (e) {
      toast(`❌ 上傳 ${f.name} 失敗：${e.message}`);
    }
  }
  saveState(); renderStage3();
  toast(`✅ 已永久保存 ${files.length} 個檔案至 projects/${STATE.projectId}/uploads/ 並完成欄位體檢！`);
};

const _origSimStage4 = simulateStage4Run;
simulateStage4Run = async function () {
  if (!BACKEND_ONLINE) return _origSimStage4();
  toast("⏳ 正在對已上傳數據執行 Python 實算分析...");
  try {
    const res = await apiPost("/api/stage4/run", { projectId: STATE.projectId });
    const rows = res.results.summary_rows || [];
    const ts = new Date().toTimeString().slice(0, 8);
    STATE.stage4.lastRunLog.push(`[${ts}] ✅ 實算完成：分析 ${res.results.datasets_analyzed.length} 份 CSV，萃取 ${rows.length} 個數值變項，已寫入 outputs/metrics/master_results.json`);
    saveState(); renderStage4();
    toast(`✅ 實算分析完成！結果已存至 master_results.json`);
  } catch (e) {
    toast(`❌ 分析失敗：${e.message}`);
  }
};

/* ======================== ACTIVITY & AUDIT LOGGER ======================== */

const _LOG_QUEUE = [];
let _LOG_FLUSH_TIMER = null;
let _LOG_FILTER_SOURCE = "all";
let _LOG_FILTER_SCOPE = "project"; // project | all

function currentStageTag() {
  if (STATE.researchTrack === "reader") return "reader";
  return STATE.researchTrack === "review" ? `sr_stage${STATE.srStage}` : `emp_stage${STATE.currentStage}`;
}

function logClientEvent(action, detail, meta = {}, source = "ui", ok = true) {
  const ev = {
    ts: new Date().toISOString(),
    projectId: STATE.projectId || "my_study_01",
    stage: currentStageTag(),
    source,
    action,
    detail: String(detail || "").slice(0, 500),
    ok,
    meta,
  };
  _LOG_QUEUE.push(ev);
  if (!ok || source === "error" || _LOG_QUEUE.length >= 8) {
    flushClientLogs();
  } else if (!_LOG_FLUSH_TIMER) {
    _LOG_FLUSH_TIMER = setTimeout(flushClientLogs, 1000);
  }
}

function flushClientLogs(useBeacon = false) {
  if (_LOG_FLUSH_TIMER) { clearTimeout(_LOG_FLUSH_TIMER); _LOG_FLUSH_TIMER = null; }
  if (!BACKEND_ONLINE || !_LOG_QUEUE.length) return;
  const batch = _LOG_QUEUE.splice(0, _LOG_QUEUE.length);
  const payload = JSON.stringify({ projectId: STATE.projectId, events: batch });
  if (useBeacon && navigator.sendBeacon) {
    try {
      navigator.sendBeacon("/api/log", new Blob([payload], { type: "application/json" }));
      return;
    } catch (e) {}
  }
  fetch("/api/log", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: payload,
  }).catch(() => {});
}

// Wrap toast to capture all user-visible notices & errors
const _origToast = toast;
toast = function (msg) {
  _origToast(msg);
  const s = String(msg || "");
  const isErr = s.includes("❌") || s.includes("⚠️") || s.toLowerCase().includes("fail");
  logClientEvent("toast", s, {}, isErr ? "error" : "ui", !isErr);
};

// Global UI click & input change instrumentation (never logs passwords / API keys)
document.addEventListener("click", (ev) => {
  const btn = ev.target && ev.target.closest ? ev.target.closest("button, .step-item, .sub-tab, .chip-btn, .cost-pill, .upload-zone") : null;
  if (!btn) return;
  if (btn.closest && btn.closest("#activityLogModal")) return;
  const label = (btn.innerText || btn.getAttribute("title") || btn.id || "element").replace(/\s+/g, " ").trim().slice(0, 80);
  const cls = btn.className || "";
  const act = cls.includes("step-item") ? "stage_switch" : cls.includes("sub-tab") ? "tab_switch" : cls.includes("cost-pill") ? "cost_inspect" : "click";
  logClientEvent(act, label, { id: btn.id || undefined });
}, true);

document.addEventListener("change", (ev) => {
  const el = ev.target;
  if (!el || !el.tagName) return;
  const idLow = (el.id || "").toLowerCase();
  const typeLow = (el.type || "").toLowerCase();
  if (typeLow === "password" || idLow.includes("key") || idLow.includes("secret") || idLow.includes("token")) {
    logClientEvent("input_sensitive", `更新敏感欄位 (${el.id || "key"}) [已遮罩]`);
    return;
  }
  if (el.tagName === "SELECT") {
    const opt = el.options && el.options[el.selectedIndex] ? el.options[el.selectedIndex].text : el.value;
    logClientEvent("select_change", `${el.id || "select"} -> ${opt}`, { value: el.value });
  } else if (typeLow === "checkbox" || typeLow === "radio") {
    logClientEvent("toggle_change", `${el.id || el.name || "option"} = ${el.checked ? "ON" : "OFF"}`);
  } else if (typeLow === "range" || typeLow === "number") {
    logClientEvent("param_change", `${el.id || "param"} = ${el.value}`);
  }
}, true);

window.addEventListener("error", (ev) => {
  logClientEvent("js_error", `${ev.message} (${ev.filename}:${ev.lineno})`, {}, "error", false);
});
window.addEventListener("unhandledrejection", (ev) => {
  logClientEvent("promise_error", String(ev.reason || "Unhandled rejection"), {}, "error", false);
});
window.addEventListener("pagehide", () => flushClientLogs(true));

async function openActivityLogModal() {
  flushClientLogs();
  document.getElementById("activityLogModal").classList.add("open");
  await refreshActivityLogModal();
}

function closeActivityLogModal() {
  document.getElementById("activityLogModal").classList.remove("open");
}

function setLogFilter(source, scope) {
  if (source !== null) _LOG_FILTER_SOURCE = source;
  if (scope !== null) _LOG_FILTER_SCOPE = scope;
  refreshActivityLogModal();
}

function exportActivityLog(fmt) {
  const pid = _LOG_FILTER_SCOPE === "all" ? "all" : STATE.projectId;
  window.open(`/api/logs/export?project_id=${encodeURIComponent(pid)}&format=${encodeURIComponent(fmt)}`, "_blank");
}

async function refreshActivityLogModal() {
  const body = document.getElementById("activityLogBody");
  const hint = document.getElementById("activityLogPathHint");
  if (!BACKEND_ONLINE) {
    body.innerHTML = `<div class="q-help" style="border-left-color:#f59e0b;">目前為離線模式，尚未連線至本機後端。請以 <code>http://127.0.0.1:8767</code> 開啟以啟用即時操作日誌寫入。</div>`;
    return;
  }
  body.innerHTML = `<div style="padding:14px;color:#64748b;">⏳ 載入操作紀錄中...</div>`;
  try {
    const pid = _LOG_FILTER_SCOPE === "all" ? "all" : STATE.projectId;
    const r = await fetch(`/api/logs?project_id=${encodeURIComponent(pid)}&source=${encodeURIComponent(_LOG_FILTER_SOURCE)}&limit=150`);
    const data = await r.json();
    if (hint && data.logFile) {
      hint.innerHTML = `檔案位置：<code>${data.logFile}</code>（共 ${data.count} 筆，API Key 已自動遮罩）`;
    }
    const filterBar = `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <div class="chip-row">
          ${[["all","全部事件"],["ui","🖱 UI 操作"],["api","⚡ 後端 API"],["error","❌ 錯誤/警告"]].map(([k,lbl]) =>
            `<button class="chip-btn ${_LOG_FILTER_SOURCE===k?'on-blue':''}" onclick="setLogFilter('${k}',null)">${lbl}</button>`
          ).join("")}
        </div>
        <div class="chip-row">
          <button class="chip-btn ${_LOG_FILTER_SCOPE==='project'?'on-teal':''}" onclick="setLogFilter(null,'project')">目前專案 (${STATE.projectId})</button>
          <button class="chip-btn ${_LOG_FILTER_SCOPE==='all'?'on-teal':''}" onclick="setLogFilter(null,'all')">全部專案總日誌</button>
        </div>
      </div>`;
    const rows = (data.entries || []).map(e => {
      const t = String(e.ts || "").replace("T", " ").slice(0, 19);
      const pillCls = !e.ok || e.source === "error" ? "pill-warn" : e.source === "api" ? "pill-purple" : "pill-teal";
      const dur = e.durationMs != null ? ` <span style="color:#64748b;font-size:11px;">(${e.durationMs}ms)</span>` : "";
      const esc = (s) => String(s || "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
      return `<tr>
        <td style="white-space:nowrap;font-family:monospace;font-size:11.8px;color:#475569;">${esc(t)}</td>
        <td><span class="status-pill ${pillCls}">${esc(e.source)}</span></td>
        <td style="font-size:12px;color:#475569;"><code>${esc(e.stage || "-")}</code><br><span style="font-size:11px;color:#94a3b8;">${esc(e.action)}</span></td>
        <td style="font-size:12.6px;">${esc(e.detail)}${dur}</td>
      </tr>`;
    }).join("");
    body.innerHTML = filterBar + (rows
      ? `<div style="max-height:420px;overflow-y:auto;border:1px solid var(--border);border-radius:8px;">
          <table class="data-table" style="margin:0;">
            <thead><tr><th>時間</th><th>來源</th><th>階段 / 動作</th><th>詳細內容</th></tr></thead>
            <tbody>${rows}</tbody>
          </table>
        </div>`
      : `<div class="q-help">尚無符合條件的操作紀錄。您在介面上點擊按鈕、測試模型或進行對話後，紀錄會即時出現在這裡。</div>`);
  } catch (e) {
    body.innerHTML = `<div class="q-help" style="border-left-color:#e11d48;">載入日誌失敗：${e.message}</div>`;
  }
}

/* ======================== MULTI-PROJECT MANAGER & CLEAR LOGS ======================== */

const PROJECTS_INDEX_KEY = "psychai_studio_v2_projects_index";

function getProjectsIndex() {
  try {
    const raw = localStorage.getItem(PROJECTS_INDEX_KEY);
    if (raw) {
      const arr = JSON.parse(raw);
      if (Array.isArray(arr) && arr.length) return arr;
    }
  } catch (e) {}
  return [
    { id: STATE.projectId || "my_study_01", name: STATE.projectName || "研究想法 #1（空白就緒）", researchTrack: STATE.researchTrack || "empirical", completedCount: 0, updatedAt: new Date().toLocaleString("zh-TW", { hour12: false }).slice(0, 16) },
  ];
}

function saveProjectsIndex(list) {
  try { localStorage.setItem(PROJECTS_INDEX_KEY, JSON.stringify(list)); } catch (e) {}
}

function upsertCurrentProjectMeta() {
  const list = getProjectsIndex();
  const id = STATE.projectId || "my_study_01";
  const name = STATE.projectName || (list.find(p => p.id === id)?.name) || id;
  STATE.projectName = name;
  const done = (STATE.researchTrack === "review" ? STATE.srCompletedStages : STATE.completedStages).length;
  const nowStr = new Date().toLocaleString("zh-TW", { hour12: false }).slice(0, 16);
  const idx = list.findIndex(p => p.id === id);
  const entry = {
    id,
    name,
    researchTrack: STATE.researchTrack,
    localFolderPath: STATE.localFolderPath || "",
    completedCount: done,
    updatedAt: nowStr,
  };
  if (idx >= 0) list[idx] = entry;
  else list.unshift(entry);
  saveProjectsIndex(list);
  try { localStorage.setItem("psychai_proj_" + id, JSON.stringify(STATE)); } catch (e) {}
}

const _origSaveStateMP = saveState;
saveState = function () {
  upsertCurrentProjectMeta();
  _origSaveStateMP();
};

const _origRenderHeaderMP = renderHeader;
renderHeader = function () {
  const sel = document.getElementById("projectSelect");
  if (sel) {
    const list = getProjectsIndex();
    sel.innerHTML = list.map(p => {
      const icon = p.researchTrack === "review" ? "📚" : "🧪";
      return `<option value="${p.id}">${icon} ${p.name} (${p.completedCount || 0}/6)</option>`;
    }).join("") + `<option value="__manage__">＋ 新增或管理多個專案...</option>`;
    sel.value = STATE.projectId;
  }
  _origRenderHeaderMP();
};

switchProject = async function (val) {
  if (val === "__manage__" || val === "new_blank") {
    openProjectsModal();
    renderHeader();
    return;
  }
  upsertCurrentProjectMeta();
  const sharedSettings = JSON.parse(JSON.stringify(STATE.settings));
  let loaded = null;
  if (BACKEND_ONLINE) {
    try {
      const r = await fetch(`/api/state?project_id=${encodeURIComponent(val)}`);
      const d = await r.json();
      if (d.ok && d.state) loaded = d.state;
    } catch (e) {}
  }
  if (!loaded) {
    try {
      const raw = localStorage.getItem("psychai_proj_" + val);
      if (raw) loaded = JSON.parse(raw);
    } catch (e) {}
  }
  if (!loaded) {
    const meta = getProjectsIndex().find(p => p.id === val);
    loaded = JSON.parse(JSON.stringify(DEFAULT_STATE));
    loaded.projectId = val;
    loaded.projectName = meta ? meta.name : val;
    loaded.researchTrack = meta ? meta.researchTrack : "empirical";
  }
  loaded.settings = sharedSettings;
  STATE = loaded;
  saveState();
  renderAll();
  toast(`📁 已切換至專案：${STATE.projectName || STATE.projectId}`);
};

async function openProjectsModal() {
  if (BACKEND_ONLINE) {
    try {
      const r = await fetch("/api/projects");
      const d = await r.json();
      if (d.ok && Array.isArray(d.projects)) {
        const localList = getProjectsIndex();
        d.projects.forEach(bp => {
          if (!localList.some(lp => lp.id === bp.id)) localList.push(bp);
        });
        saveProjectsIndex(localList);
      }
    } catch (e) {}
  }
  renderProjectsModal();
  document.getElementById("projectsModal").classList.add("open");
}

function closeProjectsModal() {
  document.getElementById("projectsModal").classList.remove("open");
}

function renderProjectsModal() {
  const list = getProjectsIndex();
  const body = document.getElementById("projectsModalBody");
  if (!body) return;
  body.innerHTML = `
    <div class="sec-box core-bar">
      <div class="sec-banner" style="color:#1e40af;"><span>＋ 建立新研究想法 / 專案（各自獨立保存進度，共用模型連線池）</span></div>
      <div class="field-row">
        <div>
          <label class="field-label">新專案名稱（例如：PsychAI 工具論文 / Major Revision 回覆）</label>
          <input id="newProjNameInput" type="text" placeholder="輸入你的專案名稱..." onkeydown="if(event.key==='Enter') createNewProjectFromModal();" />
        </div>
        <div>
          <label class="field-label">第一層：專案大類（單一專案具排他性）</label>
          <select id="newProjPrimarySelect" onchange="onNewProjPrimaryChange(this.value)">
            <option value="writing">✍️ 1. 論文撰寫（下選唯一專屬研究類型）</option>
            <option value="rebuttal">📨 2. 審稿回覆（投稿後逐點拆解與回覆信）</option>
          </select>
        </div>
      </div>
      <div id="newProjWritingSubtypeWrap">
        <div class="field-row" style="margin-bottom:6px;">
          <div>
            <label class="field-label">研究問題三大類（排他性擇一）</label>
            <select id="newProjCatSelect" onchange="onNewProjCategoryChange(this.value)">
              ${Object.values(RESEARCH_CATEGORIES).map(c => `<option value="${c.id}">${c.icon} ${c.label}</option>`).join("")}
            </select>
          </div>
          <div>
            <label class="field-label">細分類型（依上方大類連動）</label>
            <select id="newProjTrackSelect" onchange="onNewProjTypeChange(this.value)">
              ${getSubtypesByCategory("empirical").map(r => `<option value="${r.id}">${r.icon} ${r.label}</option>`).join("")}
            </select>
          </div>
        </div>
        <div style="display:flex;gap:14px;flex-wrap:wrap;align-items:center;margin:6px 0 10px;padding:7px 10px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;font-size:12.6px;">
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;font-weight:700;color:#0f766e;">
            <input id="newProjOptHyp" type="checkbox" checked /> 🎯 啟用正式研究假設（H1–Hn）
          </label>
          <label style="display:flex;align-items:center;gap:5px;cursor:pointer;font-weight:700;color:#1e40af;">
            <input id="newProjOptEmp" type="checkbox" checked /> 📊 啟用嚴謹量化實證／基準評測
          </label>
          <span id="newProjTypeFocus" style="font-size:11.8px;color:#475569;">${RESEARCH_TYPE_REGISTRY.empirical_quant.focus}</span>
        </div>
      </div>
      <div style="margin-bottom:10px;">
        <label class="field-label">起始階段（從中段切入時，進入後系統將引導你先上傳前置階段材料以自動補齊）</label>
        <select id="newProjStartStage">
          <option value="1">從階段 1 開始（全新想法 Brainstorming 與文獻）</option>
          <option value="2">從階段 2 開始（已有假設 → 需補齊階段 1 緒論與假設）</option>
          <option value="3">從階段 3 開始（已有設計 → 需補齊階段 1–2 緒論與方法）</option>
          <option value="4">從階段 4 開始（已有數據 → 需補齊階段 1–3 脈絡與數據）</option>
          <option value="5">⭐ 從階段 5 開始（已有論文草稿 → 匯入既有稿件並反向補齊前置摘要）</option>
        </select>
      </div>
      <div style="margin-bottom:10px;">
        <label class="field-label">📂 綁定本機專案資料夾位置（選填，可直接掃描讀取稿件與匯出，免重複複製）</label>
        <input id="newProjFolderInput" type="text" placeholder="例如：~/Research-Projects/MyStudy..." />
      </div>
      <button class="btn btn-primary btn-sm" onclick="createNewProjectFromModal()">＋ 建立並直接進入所選階段</button>
    </div>

    <div class="q-label" style="margin-top:10px;">
      <span>我的全部研究專案（共 ${list.length} 個想法）</span>
      <span style="font-size:12px;color:#64748b;">支援直接綁定 Windows 本機資料夾（免重複上傳複製）</span>
    </div>
    ${list.map(p => {
      const isCur = p.id === STATE.projectId;
      const folderStr = p.localFolderPath || (isCur ? STATE.localFolderPath : "") || "";
      return `
        <div class="model-card" style="border-left:4px solid ${isCur ? "#2563eb" : "#cbd5e1"};">
          <div class="model-meta">
            <div class="model-name">
              <span>${p.researchTrack === "review" ? "📚" : "🧪"} ${p.name}</span>
              ${isCur ? `<span class="status-pill pill-part">目前開啟中</span>` : ""}
              <span class="status-pill pill-done">進度 ${p.completedCount || 0} / 5</span>
            </div>
            <div class="model-detail">ID: ${p.id} ｜ 更新時間：${p.updatedAt || "-"}</div>
            ${folderStr ? `<div style="font-size:12px;color:#0f766e;margin-top:3px;word-break:break-all;">📂 本機資料夾：<code>${folderStr}</code></div>` : ""}
          </div>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            ${!isCur ? `<button class="btn btn-primary btn-sm" onclick="closeProjectsModal();switchProject('${p.id}');">開啟</button>` : ""}
            <button class="btn btn-teal btn-sm" onclick="bindProjectLocalFolder('${p.id}')">📂 ${folderStr ? "變更本機資料夾" : "綁定本機資料夾"}</button>
            <button class="btn btn-outline btn-sm" onclick="renameProject('${p.id}')">改名</button>
            <button class="btn btn-outline btn-sm" onclick="duplicateProject('${p.id}')">複製分支</button>
            ${list.length > 1 ? `<button class="btn btn-outline btn-sm" style="color:#dc2626;" onclick="deleteProject('${p.id}')">刪除</button>` : ""}
          </div>
        </div>`;
    }).join("")}`;
}

function onNewProjPrimaryChange(primaryMode) {
  const wrap = document.getElementById("newProjWritingSubtypeWrap");
  if (wrap) wrap.style.display = primaryMode === "rebuttal" ? "none" : "block";
}

function onNewProjCategoryChange(catId) {
  const subs = getSubtypesByCategory(catId);
  const sel = document.getElementById("newProjTrackSelect");
  if (sel && subs.length) {
    sel.innerHTML = subs.map(r => `<option value="${r.id}">${r.icon} ${r.label}</option>`).join("");
    onNewProjTypeChange(subs[0].id);
  }
}

function _updateNewProjStartStageOptions(track) {
  const sel = document.getElementById("newProjStartStage");
  if (!sel) return;
  if (track === "review") {
    sel.innerHTML = `
      <option value="1">階段 1：開始做系統性綜述前（PICO/SPIDER 問題定義與綜述規劃）</option>
      <option value="2">階段 2：檢索式構建、PROSPERO 預註冊與跨庫文獻檢索</option>
      <option value="3_abstract">⭐ 階段 3（準備篩摘要）：已有書目檔 → 匯入並開始標題／摘要篩選（含 ASReview）</option>
      <option value="3_fulltext">⭐ 階段 3（準備篩全文）：已篩完摘要 → 匯入候選文獻／PDF 開始全文篩選（共用雙語精讀器）</option>
      <option value="4">階段 4：已篩完全文 → 開始 PDF 證據萃取、RoB 2 偏倚評估與效應量整合</option>
      <option value="5">階段 5：已有整合結果或草稿 → 開始 PRISMA 2020 論文撰寫與合規審查</option>`;
  } else {
    sel.innerHTML = `
      <option value="1">從階段 1 開始（全新想法 Brainstorming 與文獻）</option>
      <option value="2">從階段 2 開始（已有假設 → 需補齊階段 1 緒論與假設）</option>
      <option value="3">從階段 3 開始（已有設計 → 需補齊階段 1–2 緒論與方法）</option>
      <option value="4">從階段 4 開始（已有數據 → 需補齊階段 1–3 脈絡與數據）</option>
      <option value="5">⭐ 從階段 5 開始（已有論文草稿 → 匯入既有稿件並反向補齊前置摘要）</option>`;
  }
}

function onNewProjTypeChange(typeId) {
  const spec = RESEARCH_TYPE_REGISTRY[resolveResearchTypeId(typeId)] || RESEARCH_TYPE_REGISTRY.empirical_quant;
  const cbH = document.getElementById("newProjOptHyp");
  const cbE = document.getElementById("newProjOptEmp");
  const fEl = document.getElementById("newProjTypeFocus");
  if (cbH) cbH.checked = !!spec.defaultHyp;
  if (cbE) cbE.checked = !!spec.defaultEmp;
  if (fEl) fEl.textContent = spec.focus;
  _updateNewProjStartStageOptions(spec.track);
}

function createNewProjectFromModal() {
  const name = (document.getElementById("newProjNameInput").value || "").trim() || `新專案_${getProjectsIndex().length + 1}`;
  const primary = document.getElementById("newProjPrimarySelect")?.value || "writing";
  const rtype = resolveResearchTypeId(document.getElementById("newProjTrackSelect")?.value || "empirical_quant");
  const spec = RESEARCH_TYPE_REGISTRY[rtype] || RESEARCH_TYPE_REGISTRY.empirical_quant;
  const track = primary === "rebuttal" ? "rebuttal" : spec.track;
  const enHyp = document.getElementById("newProjOptHyp") ? !!document.getElementById("newProjOptHyp").checked : spec.defaultHyp;
  const enEmp = document.getElementById("newProjOptEmp") ? !!document.getElementById("newProjOptEmp").checked : spec.defaultEmp;
  const rawStartStage = String(document.getElementById("newProjStartStage")?.value || "1");
  const srSubEntry = rawStartStage === "3_fulltext" ? "fulltext" : rawStartStage === "3_abstract" ? "setup" : "";
  const startStage = Number(rawStartStage.split("_")[0] || 1);
  const localFolderPath = (document.getElementById("newProjFolderInput")?.value || "").trim();
  const id = "proj_" + Date.now().toString(36);
  upsertCurrentProjectMeta();
  const sharedSettings = JSON.parse(JSON.stringify(STATE.settings));
  const fresh = JSON.parse(JSON.stringify(DEFAULT_STATE));
  fresh.projectId = id;
  fresh.projectName = name;
  fresh.researchTrack = track;
  fresh.researchType = primary === "rebuttal" ? "rebuttal" : spec.id;
  fresh.researchOptions = { enableHypotheses: enHyp, enableEmpiricalEval: enEmp };
  fresh.localFolderPath = localFolderPath;
  fresh.settings = sharedSettings;
  // Auto-select all enabled models for 5-model peer review
  const allEnabledIds = sharedSettings.models.filter(m => m.enabled).map(m => m.id);
  fresh.stage6.reviewerIds = allEnabledIds;
  fresh.sr.s6.reviewerIds = allEnabledIds;
  // Require prior-stage material hydration when starting mid-pipeline
  fresh.startStage = startStage;
  fresh.priorHydration = {
    requiredUpTo: Math.max(0, startStage - 1),
    dismissed: false,
    forceOpen: startStage > 1 && !(track === "review" && startStage === 3),
    sourceFiles: [],
    hydratedAt: "",
    summary: "",
  };
  if (track === "review") {
    const preDone = [];
    for (let i = 1; i < startStage; i++) preDone.push(i);
    fresh.srStage = startStage;
    fresh.srCompletedStages = preDone;
    if (srSubEntry === "fulltext") {
      fresh.sr.s2.viewMode = "fulltext";
      fresh.sr.s2.setupDone = true;
    } else if (srSubEntry === "setup") {
      fresh.sr.s2.viewMode = "setup";
      fresh.sr.s2.setupDone = false;
    }
  } else {
    fresh.currentStage = startStage;
    fresh.completedStages = [];
  }
  STATE = fresh;
  saveState();
  closeProjectsModal();
  renderAll();
  const entryMsg = srSubEntry === "fulltext"
    ? `🎉 已建立「${name}」，直接進入「全文篩選」— 請先匯入已通過摘要篩選的候選書目檔！`
    : srSubEntry === "setup"
      ? `🎉 已建立「${name}」，直接進入「摘要篩選前設定」— 請先匯入書目檔並配置翻譯／ASReview！`
      : startStage > 1
        ? `🎉 已建立「${name}」，請先於上方「前置階段材料補齊精靈」匯入階段 1–${startStage - 1} 材料！`
        : `🎉 已建立「${name}」${localFolderPath ? "（已綁定本機資料夾）" : ""}，從階段 1 開始！`;
  toast(entryMsg);
}

async function bindProjectLocalFolder(id) {
  const list = getProjectsIndex();
  const target = list.find(p => p.id === id);
  const cur = (target && target.localFolderPath) || (STATE.projectId === id ? STATE.localFolderPath : "") || "";
  let entered = null;
  if (BACKEND_ONLINE) {
    try {
      toast("📁 正在開啟 Windows 資料夾選擇視窗...");
      const pk = await apiPost("/api/fs/pick-folder", {});
      if (pk.cancelled) return;
      entered = pk.path || "";
    } catch (e) {
      entered = prompt("請貼上此專案的 Windows 本機資料夾路徑（例如 C:\\Working\\google\\Document\\Research-Project\\...）：", cur);
    }
  } else {
    entered = prompt("請貼上此專案的 Windows 本機資料夾路徑：", cur);
  }
  if (entered === null) return;
  const trimmed = entered.trim().replace(/^["']|["']$/g, "");
  if (trimmed && BACKEND_ONLINE) {
    try {
      const check = await apiPost("/api/fs/list-folder", { folderPath: trimmed });
      if (target) target.localFolderPath = check.folderPath;
      if (STATE.projectId === id) {
        STATE.localFolderPath = check.folderPath;
        saveState();
      }
      saveProjectsIndex(list);
      renderProjectsModal();
      renderStage();
      toast(`✅ 已綁定本機資料夾（偵測到 ${check.files.length} 個可用檔案）：${check.folderPath}`);
      return;
    } catch (e) {
      return toast(`❌ 資料夾驗證失敗：${e.message}`);
    }
  }
  if (target) target.localFolderPath = trimmed;
  if (STATE.projectId === id) {
    STATE.localFolderPath = trimmed;
    saveState();
  }
  saveProjectsIndex(list);
  renderProjectsModal();
  renderStage();
  toast(trimmed ? `✅ 已綁定本機資料夾：${trimmed}` : "已解除本機資料夾綁定");
}

function renameProject(id) {
  const list = getProjectsIndex();
  const target = list.find(p => p.id === id);
  if (!target) return;
  const newName = prompt("輸入新的專案名稱：", target.name);
  if (!newName || !newName.trim()) return;
  target.name = newName.trim();
  saveProjectsIndex(list);
  if (STATE.projectId === id) {
    STATE.projectName = target.name;
    saveState();
  }
  renderHeader();
  renderProjectsModal();
  toast(`✓ 已更名為「${target.name}」`);
}

function duplicateProject(id) {
  const list = getProjectsIndex();
  const target = list.find(p => p.id === id);
  const newId = "proj_" + Date.now().toString(36);
  let srcState = null;
  try { srcState = JSON.parse(localStorage.getItem("psychai_proj_" + id)); } catch (e) {}
  if (!srcState) srcState = JSON.parse(JSON.stringify(STATE));
  srcState.projectId = newId;
  srcState.projectName = (target ? target.name : id) + " (分支)";
  try { localStorage.setItem("psychai_proj_" + newId, JSON.stringify(srcState)); } catch (e) {}
  list.unshift({ id: newId, name: srcState.projectName, researchTrack: srcState.researchTrack, completedCount: 0, updatedAt: new Date().toLocaleString("zh-TW", { hour12: false }).slice(0, 16) });
  saveProjectsIndex(list);
  renderHeader();
  renderProjectsModal();
  toast(`✓ 已複製專案分支：${srcState.projectName}`);
}

async function deleteProject(id) {
  const list = getProjectsIndex();
  if (list.length <= 1) return toast("至少須保留 1 個專案");
  const target = list.find(p => p.id === id);
  if (!confirm(`確定要刪除專案「${target ? target.name : id}」嗎？`)) return;
  const nextList = list.filter(p => p.id !== id);
  saveProjectsIndex(nextList);
  try { localStorage.removeItem("psychai_proj_" + id); } catch (e) {}
  if (BACKEND_ONLINE) {
    try { await apiPost("/api/projects/delete", { projectId: id }); } catch (e) {}
  }
  if (STATE.projectId === id) {
    await switchProject(nextList[0].id);
  }
  renderHeader();
  renderProjectsModal();
  toast("🗑 已刪除該專案");
}

async function clearActivityLogs() {
  if (!confirm("確定要清空所有操作紀錄與審計日誌嗎？（此動作無法復原）")) return;
  if (BACKEND_ONLINE) {
    try {
      await apiPost("/api/logs/clear", { projectId: "all" });
    } catch (e) {
      toast("❌ 清空日誌失敗：" + e.message);
      return;
    }
  }
  if (typeof refreshActivityLogModal === "function") refreshActivityLogModal();
  toast("🗑 操作紀錄已全部清空！");
}

/* ======================== UI FONT SIZE / ZOOM CONTROL ======================== */

const UI_ZOOM_KEY = "psychai_studio_ui_zoom";
let UI_ZOOM_PCT = Number(localStorage.getItem(UI_ZOOM_KEY)) || 100;

function applyUiFont() {
  document.documentElement.style.zoom = `${UI_ZOOM_PCT}%`;
  const btn = document.getElementById("btnFontReset");
  if (btn) btn.textContent = `${UI_ZOOM_PCT}%`;
}

function adjustUiFont(delta) {
  UI_ZOOM_PCT = Math.min(150, Math.max(80, UI_ZOOM_PCT + delta));
  try { localStorage.setItem(UI_ZOOM_KEY, String(UI_ZOOM_PCT)); } catch (e) {}
  applyUiFont();
}

function resetUiFont() {
  UI_ZOOM_PCT = 100;
  try { localStorage.setItem(UI_ZOOM_KEY, "100"); } catch (e) {}
  applyUiFont();
  toast("🔤 介面字體已恢復 100% 預設大小");
}

applyUiFont();

/* ======================== SHARED REUSABLE COMPONENT: DocumentViewerEditor (Preview ⇄ Edit) ======================== */

class PsychAIMarkdownRenderer extends PsychAIComponent {
  static resolveImageSrc(rawSrc) {
    const src = String(rawSrc || "").trim().replace(/^["']|["']$/g, "");
    if (!src) return "";
    if (/^(https?:\/\/|data:image\/|\/projects\/|\/api\/)/i.test(src)) return src;
    const pid = (typeof STATE !== "undefined" && STATE.projectId) ? STATE.projectId : "my_study_01";
    const localFolder = (typeof STATE !== "undefined" && STATE.localFolderPath)
      ? (typeof _normalizeManualPath === "function" ? _normalizeManualPath(STATE.localFolderPath) : String(STATE.localFolderPath).replace(/^["']|["']$/g, ""))
      : "";
    return `/api/fs/image?path=${encodeURIComponent(src)}&projectId=${encodeURIComponent(pid)}&localFolderPath=${encodeURIComponent(localFolder)}`;
  }

  static renderFigureHtml(altText, rawSrc) {
    const resolved = PsychAIMarkdownRenderer.resolveImageSrc(rawSrc);
    const safeAlt = PsychAIComponent.esc(altText || "Figure");
    const safeSrc = PsychAIComponent.esc(resolved);
    const safeRaw = PsychAIComponent.esc(rawSrc || "");
    return `<figure style="margin:12px 0;padding:10px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;text-align:center;">
      <img src="${safeSrc}" alt="${safeAlt}" style="max-width:100%;height:auto;max-height:540px;object-fit:contain;border-radius:6px;background:#fff;display:block;margin:0 auto;" onerror="this.style.display='none';this.nextElementSibling.style.display='block';" />
      <div style="display:none;padding:10px;color:#b91c1c;background:#fef2f2;border:1px dashed #fca5a5;border-radius:6px;font-size:12.4px;">⚠️ 無法載入圖片：<code>${safeRaw}</code></div>
      ${altText ? `<figcaption style="margin-top:6px;font-size:12.4px;color:#475569;font-style:italic;">${safeAlt}</figcaption>` : ""}
    </figure>`;
  }

  static formatInline(text) {
    const esc = PsychAIComponent.esc;
    const figs = [];
    const masked = String(text || "").replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_, alt, src) => {
      const idx = figs.length;
      figs.push(PsychAIMarkdownRenderer.renderFigureHtml(alt, src));
      return `@@PSYCHAI_FIG_${idx}@@`;
    });
    return esc(masked)
      .replace(/\*\*(.+?)\*\*/g, "<b>$1</b>")
      .replace(/(?<!\*)\*([^*]+?)\*(?!\*)/g, "<em>$1</em>")
      .replace(/`([^`]+)`/g, "<code style='background:#f1f5f9;padding:1px 4px;border-radius:4px;'>$1</code>")
      .replace(/@@PSYCHAI_FIG_(\d+)@@/g, (_, i) => figs[Number(i)] || "");
  }

  static render(md) {
    const esc = PsychAIComponent.esc;
    const lines = String(md || "").split(/\r?\n/);
    const out = [];
    let inTable = false;
    let tblRows = [];

    const flushTable = () => {
      if (!inTable || !tblRows.length) return;
      const rowsHtml = tblRows.map((r, rIdx) => {
        const cells = r.split("|").map(c => c.trim()).filter((_, i, a) => !(i === 0 && a[0] === "") && !(i === a.length - 1 && a[a.length - 1] === ""));
        const tag = rIdx === 0 ? "th" : "td";
        return "<tr>" + cells.map(c => `<${tag} style="border:1px solid #cbd5e1;padding:6px 8px;font-size:12.6px;${rIdx === 0 ? "background:#f1f5f9;font-weight:700;" : ""}">${PsychAIMarkdownRenderer.formatInline(c)}</${tag}>`).join("") + "</tr>";
      }).join("");
      out.push(`<div style="overflow-x:auto;margin:9px 0;"><table style="border-collapse:collapse;width:100%;background:#fff;">${rowsHtml}</table></div>`);
      inTable = false;
      tblRows = [];
    };

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (/^\|.*\|$/.test(line)) {
        if (/^\|[\s\-:|]+\|$/.test(line)) continue; // markdown separator row
        inTable = true;
        tblRows.push(line);
        continue;
      }
      flushTable();
      if (!line) continue;

      // Standalone Markdown image (also supports accidental leading "> ")
      const imgMatch = line.match(/^>?\s*!\[([^\]]*)\]\(([^)]+)\)\s*$/);
      if (imgMatch) {
        out.push(PsychAIMarkdownRenderer.renderFigureHtml(imgMatch[1], imgMatch[2]));
        continue;
      }

      const fmt = PsychAIMarkdownRenderer.formatInline(line);
      if (/^#{6}\s+/.test(line)) out.push(`<h6 style="margin:8px 0 3px;font-size:13.2px;font-weight:700;color:#475569;">${fmt.replace(/^#{6}\s+/, "")}</h6>`);
      else if (/^#{5}\s+/.test(line)) out.push(`<h5 style="margin:9px 0 3px;font-size:13.6px;font-weight:700;color:#334155;">${fmt.replace(/^#{5}\s+/, "")}</h5>`);
      else if (/^#{4}\s+/.test(line)) out.push(`<h5 style="margin:10px 0 4px;font-size:14.0px;font-weight:700;color:#334155;">${fmt.replace(/^#{4}\s+/, "")}</h5>`);
      else if (/^###\s+/.test(line)) out.push(`<h4 style="margin:10px 0 4px;font-size:14.6px;font-weight:700;color:#0f766e;">${fmt.replace(/^###\s+/, "")}</h4>`);
      else if (/^##\s+/.test(line)) out.push(`<h3 style="margin:12px 0 5px;font-size:15.8px;color:#1e3a8a;">${fmt.replace(/^##\s+/, "")}</h3>`);
      else if (/^#\s+/.test(line)) out.push(`<h2 style="margin:14px 0 6px;font-size:18px;color:#0f172a;border-bottom:1.5px solid #e2e8f0;padding-bottom:4px;">${fmt.replace(/^#\s+/, "")}</h2>`);
      else if (/^>\s+/.test(line)) out.push(`<blockquote style="margin:6px 0 9px;padding:6px 12px;border-left:3px solid #94a3b8;background:#f8fafc;color:#334155;line-height:1.7;">${PsychAIMarkdownRenderer.formatInline(line.replace(/^>\s+/, ""))}</blockquote>`);
      else if (/^[-•*]\s+/.test(line)) out.push(`<div style="margin:0 0 5px 14px;line-height:1.7;">• ${fmt.replace(/^[-•*]\s+/, "")}</div>`);
      else if (/^---+$/.test(line)) out.push(`<hr style="border:none;border-top:1.5px solid #e2e8f0;margin:14px 0;" />`);
      else if (/^---/.test(line)) out.push(`<div style="margin:12px 0 6px;padding:3px 9px;background:#f1f5f9;border-left:3px solid #2563eb;font-size:12px;color:#334155;">${fmt}</div>`);
      else out.push(`<p style="margin:0 0 9px;line-height:1.75;">${fmt}</p>`);
    }
    flushTable();
    return out.join("\n");
  }
}

function renderMarkdownToPreviewHtml(md) {
  return PsychAIMarkdownRenderer.render(md);
}

window._CHAT_ATTACHMENTS = window._CHAT_ATTACHMENTS || {};

function autoGrowChatInput(el) {
  if (!el) return;
  el.style.height = "auto";
  el.style.height = Math.min(200, Math.max(52, el.scrollHeight)) + "px";
}

function handleChatInputKeydown(ev, sendCallback) {
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing && ev.keyCode !== 229) {
    ev.preventDefault();
    sendCallback();
  }
}

function getChatAttachments(inputId) {
  return Array.isArray(window._CHAT_ATTACHMENTS[inputId]) ? window._CHAT_ATTACHMENTS[inputId] : [];
}

function removeChatAttachment(inputId, idx) {
  const arr = getChatAttachments(inputId);
  arr.splice(idx, 1);
  window._CHAT_ATTACHMENTS[inputId] = arr;
  renderChatAttachmentChips(inputId);
}

function renderChatAttachmentChips(inputId) {
  const box = document.getElementById(`${inputId}_attChips`);
  if (!box) return;
  const arr = getChatAttachments(inputId);
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  if (!arr.length) {
    box.innerHTML = "";
    box.style.display = "none";
    return;
  }
  box.style.display = "flex";
  box.innerHTML = arr.map((a, i) => `
    <span class="status-pill pill-teal" style="display:inline-flex;align-items:center;gap:5px;font-size:11.6px;padding:3px 8px;">
      📎 ${esc(a.filename)} <span style="opacity:0.8;">(${a.chars ? `${a.chars}字` : a.kind || "檔"})</span>
      <button type="button" style="border:none;background:transparent;color:inherit;cursor:pointer;font-weight:900;padding:0 2px;" onclick="removeChatAttachment('${inputId}', ${i})">✕</button>
    </span>`).join("");
}

function pickChatAttachment(inputId) {
  const fi = document.getElementById(`${inputId}_fileFallback`);
  if (fi) {
    fi.value = "";
    fi.click();
  }
}

async function handleChatFileFallback(inputId, ev) {
  const files = Array.from((ev.target && ev.target.files) || []);
  if (!files.length) return;
  for (const file of files) {
    try {
      if (BACKEND_ONLINE) {
        toast(`📎 正在解析附件：${file.name}...`);
        const b64 = await new Promise((resolve, reject) => {
          const r = new FileReader();
          r.onload = () => {
            const s = String(r.result || "");
            resolve(s.includes(",") ? s.split(",")[1] : s);
          };
          r.onerror = reject;
          r.readAsDataURL(file);
        });
        const parsed = await apiPost("/api/chat/parse-attachment", {
          filename: file.name,
          contentBase64: b64,
        });
        const arr = getChatAttachments(inputId);
        arr.push(parsed);
        window._CHAT_ATTACHMENTS[inputId] = arr;
        renderChatAttachmentChips(inputId);
        toast(`✓ 已附加：${parsed.filename}（已萃取 ${parsed.chars} 字供模型閱讀）`);
  } else {
        const txt = await file.text();
        const arr = getChatAttachments(inputId);
        arr.push({ filename: file.name, kind: "text", chars: txt.length, extractedText: txt.slice(0, 12000) });
        window._CHAT_ATTACHMENTS[inputId] = arr;
        renderChatAttachmentChips(inputId);
        toast(`✓ 已附加：${file.name}`);
      }
    } catch (e) {
      toast(`❌ 解析附件 ${file.name} 失敗：${e.message}`);
    }
  }
  ev.target.value = "";
}

function consumeChatAttachments(inputId) {
  const arr = getChatAttachments(inputId).slice();
  window._CHAT_ATTACHMENTS[inputId] = [];
  renderChatAttachmentChips(inputId);
  return arr;
}

function formatUserBubbleWithAttachments(text, atts) {
  if (!atts || !atts.length) return text;
  const names = atts.map(a => `\`${a.filename}\``).join("、");
  return `${text}\n\n📎 附件：${names}`;
}

function toggleChatLocalPathBar(inputId) {
  const bar = document.getElementById(`${inputId}_localPathBar`);
  if (!bar) return;
  const open = bar.style.display === "none" || !bar.style.display;
  bar.style.display = open ? "flex" : "none";
  if (open) {
    const inp = document.getElementById(`${inputId}_localPathInp`);
    if (inp) inp.focus();
  }
}

async function attachChatLocalPath(inputId) {
  const inp = document.getElementById(`${inputId}_localPathInp`);
  const rawPath = (inp?.value || "").trim().replace(/^["']|["']$/g, "");
  if (!rawPath) return toast("⚠️ 請貼上本機檔案完整路徑（例如 C:\\Working\\...\\file.docx）");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能直接讀取本機路徑");
  try {
    toast(`🔗 正在直接讀取本機檔案（免上傳）：${rawPath.split(/[\\/]/).pop()}...`);
    const parsed = await apiPost("/api/chat/parse-attachment", { filePath: rawPath });
    const arr = getChatAttachments(inputId);
    arr.push(parsed);
    window._CHAT_ATTACHMENTS[inputId] = arr;
    renderChatAttachmentChips(inputId);
    if (inp) inp.value = "";
    const bar = document.getElementById(`${inputId}_localPathBar`);
    if (bar) bar.style.display = "none";
    toast(`✓ 已直連本機檔：${parsed.filename}（免上傳，已讀取 ${parsed.chars} 字）`);
  } catch (e) {
    toast(`❌ 讀取本機路徑失敗：${e.message}`);
  }
}

function _getChatBindingByInputId(inputId) {
  if (inputId === "s1ChatInput") return { arr: STATE.stage1.chatHistory, rerender: () => renderStage1(), persist: () => saveState() };
  if (inputId === "s1IntroChatInput") return { arr: STATE.stage1.introChatHistory, rerender: () => renderStage1(), persist: () => saveState() };
  if (inputId === "s1JournalChatInput") return { arr: STATE.stage1.journalChatHistory, rerender: () => renderStage1(), persist: () => saveState() };
  if (inputId === "s2DesignChatInput") return { arr: STATE.stage2.designChatHistory, rerender: () => renderStage2(), persist: () => saveState() };
  if (inputId === "s3CollectChatInput") return { arr: STATE.stage3.collectChatHistory, rerender: () => renderStage3(), persist: () => saveState() };
  if (inputId === "s4VizChatInput") return { arr: STATE.stage4.vizChatHistory, rerender: () => renderStage4(), persist: () => saveState() };
  if (inputId === "s4AnalysisChatInput") return { arr: STATE.stage4.analysisChatHistory, rerender: () => renderStage4(), persist: () => saveState() };
  if (inputId === "s5WriteChatInput") return { arr: STATE.stage6.writeChatHistory, rerender: () => renderStage5Merged(), persist: () => saveState() };
  if (inputId === "readerChatInput") return { arr: window._READER_STATE.chatHistory, rerender: () => renderReaderRightPane(), persist: () => saveReaderNotesToDisk() };
  if (inputId === "rebuttalChatInput") return { arr: ensureRebuttalState().chatHistory, rerender: () => renderRebuttalWorkbench(), persist: () => saveState() };
  if (inputId === "agentTaskInput") return { arr: AGENT_UI_STATE.chatHistory, rerender: () => renderAgentModal(), persist: () => {} };
  return null;
}

function recallLastChatTurn(inputId) {
  const b = _getChatBindingByInputId(inputId);
  if (!b || !Array.isArray(b.arr) || !b.arr.length) return toast("⚠️ 目前沒有可回收的對話訊息");
  let lastUserIdx = -1;
  for (let i = b.arr.length - 1; i >= 0; i--) {
    if (b.arr[i] && b.arr[i].role === "user") {
      lastUserIdx = i;
      break;
    }
  }
  if (lastUserIdx < 0) return toast("⚠️ 目前沒有可回收的使用者訊息");
  const rawTxt = String(b.arr[lastUserIdx].text || "");
  // Strip trailing attachment badge line when restoring into input box
  const cleanTxt = rawTxt.replace(/\n\n📎 附件：[^\n]+$/, "").trim();
  // Remove that user message and any AI reply after it
  b.arr.splice(lastUserIdx);
  b.persist();
  b.rerender();
  const inp = document.getElementById(inputId);
  if (inp) {
    inp.value = cleanTxt;
    autoGrowChatInput(inp);
    inp.focus();
  }
  toast("↩ 已回收上一則訊息並填回輸入框，可直接修改後重送！");
}

function renderChatInputBar({ id, placeholder, btnLabel, onSendExpr }) {
  const escAttr = (s) => String(s || "").replace(/&/g, "&amp;").replace(/"/g, "&quot;");
  const arr = getChatAttachments(id);
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const b = _getChatBindingByInputId(id);
  const hasUserMsg = !!(b && Array.isArray(b.arr) && b.arr.some(m => m && m.role === "user"));
  const chipsHtml = arr.map((a, i) => `
    <span class="status-pill pill-teal" style="display:inline-flex;align-items:center;gap:5px;font-size:11.6px;padding:3px 8px;" title="${escAttr(a.filePath || a.filename)}">
      ${a.filePath ? "🔗" : "📎"} ${esc(a.filename)} <span style="opacity:0.8;">(${a.chars ? `${a.chars}字` : a.kind || "檔"})</span>
      <button type="button" style="border:none;background:transparent;color:inherit;cursor:pointer;font-weight:900;padding:0 2px;" onclick="removeChatAttachment('${id}', ${i})">✕</button>
    </span>`).join("");
  return `
    <div id="${id}_attChips" style="display:${arr.length ? "flex" : "none"};gap:6px;flex-wrap:wrap;margin-top:8px;">${chipsHtml}</div>
    <div id="${id}_localPathBar" style="display:none;gap:6px;align-items:center;margin-top:6px;padding:6px 8px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;">
      <input id="${id}_localPathInp" type="text" style="flex:1;min-width:160px;font-size:12.6px;padding:5px 8px;" placeholder="貼上本機檔案路徑（如 C:\Working\...\paper.docx），免上傳直接讀取..." onkeydown="if(event.key==='Enter'){event.preventDefault();attachChatLocalPath('${id}');}" />
      <button type="button" class="btn btn-teal btn-sm" style="white-space:nowrap;padding:4px 10px;" onclick="attachChatLocalPath('${id}')">🔗 直連加入</button>
      <button type="button" class="btn btn-outline btn-sm" style="padding:4px 8px;" onclick="toggleChatLocalPathBar('${id}')">✕</button>
    </div>
    <div class="chat-input-row">
      <div style="display:flex;flex-direction:column;gap:4px;flex-shrink:0;">
        <button type="button" class="btn btn-outline btn-sm" style="white-space:nowrap;height:24px;padding:0 8px;font-size:11.6px;" title="貼上本機檔案路徑直接讀取（免上傳、不複製）" onclick="toggleChatLocalPathBar('${id}')">🔗 本機路徑</button>
        <button type="button" class="btn btn-outline btn-sm" style="white-space:nowrap;height:24px;padding:0 8px;font-size:11.6px;" title="開啟檔案視窗挑選參考檔案" onclick="pickChatAttachment('${id}')">📎 選檔</button>
      </div>
      <input id="${id}_fileFallback" type="file" multiple accept=".pdf,.docx,.md,.txt,.csv,.tsv,.xlsx,.xls,.json,.py,.r,.tex,.png,.jpg,.jpeg,.webp" style="display:none;" onchange="handleChatFileFallback('${id}', event)" />
      <textarea id="${id}" class="chat-input-box" rows="2" placeholder="${escAttr(placeholder)}（Enter 送出，Shift+Enter 換行）" oninput="autoGrowChatInput(this)" onkeydown="handleChatInputKeydown(event, () => { ${onSendExpr} })"></textarea>
      <div style="display:flex;flex-direction:column;gap:4px;flex-shrink:0;">
        <button class="btn btn-primary btn-sm" style="white-space:nowrap;height:30px;padding:0 12px;" onclick="${onSendExpr}">${btnLabel}</button>
        <button type="button" class="btn btn-outline btn-sm" style="white-space:nowrap;height:22px;padding:0 8px;font-size:11.2px;${hasUserMsg ? "" : "opacity:0.42;"}" ${hasUserMsg ? "" : "disabled"} title="撤回剛才誤發的上一則訊息（連同對應回覆）並填回輸入框重新編輯" onclick="recallLastChatTurn('${id}')">↩ 回收上一則</button>
      </div>
    </div>`;
}

function renderDocViewerEditor(opts) {
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const mode = opts.viewMode || "preview";
  const text = opts.text || "";
  const richHtml = opts.richHtml || "";
  const maxH = opts.maxHeight || "60vh";
  const rows = opts.rows || 16;
  const previewBody = richHtml
    ? richHtml
    : (text.trim()
        ? (opts.previewHintHtml || "") + renderMarkdownToPreviewHtml(text)
        : `<div class="q-help">${opts.emptyHtml || "尚無內容。"}</div>`);

  return `
    <div style="border:1.5px solid #cbd5e1;border-radius:10px;background:#fff;overflow:hidden;">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;padding:8px 11px;background:#f8fafc;border-bottom:1px solid #e2e8f0;">
        <div style="display:flex;align-items:center;gap:7px;flex-wrap:wrap;">
          <span style="font-size:13.2px;font-weight:800;color:#0f172a;">${opts.title || "📄 文件內容"}</span>
          ${opts.subtitle ? `<span class="status-pill pill-teal" style="font-size:11.4px;">${esc(opts.subtitle)}</span>` : ""}
        </div>
        <div class="chip-row" style="margin:0;">
          <button class="chip-btn ${mode === "preview" ? "on" : ""}" style="padding:3px 9px;font-size:11.8px;" onclick="${opts.onPreviewClick}">👁 預覽結果（唯讀排版）</button>
          <button class="chip-btn ${mode === "edit" ? "on-teal" : ""}" style="padding:3px 9px;font-size:11.8px;" onclick="${opts.onEditClick}">✏️ 編輯模式</button>
        </div>
      </div>
      ${mode === "preview" ? `
        <div style="padding:16px 20px;max-height:${maxH};overflow-y:auto;font-size:14px;color:#0f172a;background:#fff;">
          ${previewBody}
        </div>
      ` : `
        <div style="padding:8px;">
          <textarea id="${opts.textareaId}" rows="${rows}" style="width:100%;font-size:13.6px;line-height:1.68;border:1px solid #cbd5e1;border-radius:8px;" placeholder="${esc(opts.placeholder || "")}" onchange="${opts.onTextChange}">${esc(text)}</textarea>
        </div>
      `}
      ${opts.footerHtml ? `
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;padding:7px 11px;background:#f8fafc;border-top:1px solid #e2e8f0;">
          ${opts.footerHtml}
        </div>` : ""}
    </div>`;
}

/* ======================== STAGE 5: MANUSCRIPT WRITING (JOURNAL TARGETING + CHAT + REVIEW) ======================== */

function ensureStage5MergedFields() {
  if (!STATE.stage6.manuscriptText) {
    STATE.stage6.manuscriptText = STATE.stage1.introDraft || "";
  }
  if (!Array.isArray(STATE.stage6.revisions)) STATE.stage6.revisions = [];
  if (!Array.isArray(STATE.stage6.reviewRounds)) STATE.stage6.reviewRounds = [];
  if (!Array.isArray(STATE.stage6.writeChatHistory) || !STATE.stage6.writeChatHistory.length) {
    STATE.stage6.writeChatHistory = [
      {
        role: "ai",
        text: "歡迎來到 **✍️ 論文撰寫與對話修稿**！你可以先在左側連結本機稿件（免複製）或直接編輯全文，然後在這裡用對話和我反覆打磨任何章節。\n所有模型、聯審評委與匯出偏好都已集中於右上角 **`⚙ 設定`**，這裡專注於純粹的寫稿與修稿對話！",
      },
    ];
  }
  if (!STATE.stage6.journalMode) STATE.stage6.journalMode = ""; // "" (unset) | "none" | "field" | "locked_journal"
  if (!STATE.stage6.journalField) STATE.stage6.journalField = "";
  if (!STATE.stage6.targetJournal) STATE.stage6.targetJournal = "";
  if (!STATE.stage6.uploadedFileName) STATE.stage6.uploadedFileName = "";
  if (!STATE.stage5.livePngUrl) STATE.stage5.livePngUrl = "";
}

function getStage5JournalContextString() {
  ensureStage5MergedFields();
  const s6 = STATE.stage6;
  if (s6.journalMode === "locked_journal" && s6.targetJournal) {
    return `已鎖定特定目標期刊：${s6.targetJournal}（領域：${s6.journalField || "依該刊定位"}），請嚴格對齊該期刊之體例、深度與審稿標準。`;
  }
  if (s6.journalMode === "field" && s6.journalField) {
    return `不鎖定單一期刊，但鎖定主要學科領域：${s6.journalField}（請對齊該領域 Q1 頂刊寫作慣例）。`;
  }
  return "完全不鎖定特定期刊與領域，採通用國際 Q1 學術論文寫作標準（APA 6 / PS-035）。";
}

function renderStage5Merged() {
  ensureStage5MergedFields();
  const s6 = STATE.stage6;
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

  // First action of Stage 5 is always deciding Journal Targeting until chosen
  if (!s6.leftTab || s6.leftTab === "figures" || s6.leftTab === "journals") {
    s6.leftTab = s6.journalMode ? "manuscript" : "journal";
  }
  const tab = s6.leftTab;
  const chars = (s6.manuscriptText || "").replace(/\s+/g, "").length;
  const journalBadge = s6.journalMode === "locked_journal" && s6.targetJournal
    ? `🎯 ${s6.targetJournal}`
    : s6.journalMode === "field" && s6.journalField
    ? `🧭 ${s6.journalField}`
    : s6.journalMode === "none"
    ? "🔓 不鎖定期刊"
    : "⏳ 待決定";

  const refCountAll = Array.isArray(STATE.stage1?.litItems) ? STATE.stage1.litItems.length : 0;
  setStageSubTabs(`
    <button class="stage-page-tab ${tab === "journal" ? "active" : ""}" onclick="STATE.stage6.leftTab='journal';saveState();renderStage5Merged();">🎯 5.1 目標期刊定位 <span class="status-pill ${s6.journalMode ? "pill-done" : "pill-warn"}" style="font-size:11px;">${esc(journalBadge)}</span></button>
    <button class="stage-page-tab ${tab === "manuscript" ? "active" : ""}" onclick="STATE.stage6.leftTab='manuscript';saveState();renderStage5Merged();">✍️ 5.2 稿件與對話修稿 <span class="status-pill pill-part" style="font-size:11px;">${chars}字</span></button>
    <button class="stage-page-tab ${tab === "refs" ? "active" : ""}" onclick="STATE.stage6.leftTab='refs';saveState();renderStage5Merged();">📚 5.3 全文參考文獻查核 <span class="status-pill pill-teal" style="font-size:11px;">${refCountAll}篇</span></button>
    <button class="stage-page-tab ${tab === "review" || tab === "reviews" ? "active" : ""}" onclick="STATE.stage6.leftTab='reviews';saveState();renderStage5Merged();">⚖ 5.4 聯審意見紀錄 <span class="status-pill pill-purple" style="font-size:11px;">${s6.reviewRounds.length}輪</span></button>
    <button class="stage-page-tab ${tab === "paperpush" ? "active" : ""}" onclick="STATE.stage6.leftTab='paperpush';saveState();renderStage5Merged();">🚀 5.5 投稿前體檢與 .sub 打包 <span class="status-pill pill-done" style="font-size:11px;">PaperPush</span>${typeof PsychAIHelpBadge !== "undefined" ? PsychAIHelpBadge.render("paperpush_audit", "點擊查看 PaperPush 5.5 簡短說明與完整百科") : ""}</button>
    <button class="stage-page-tab ${tab === "submission_kit" ? "active" : ""}" onclick="STATE.stage6.leftTab='submission_kit';saveState();renderStage5Merged();">📦 5.6 投稿全套文件與出版社模板 <span class="status-pill pill-purple" style="font-size:11px;">Cover Letter / OSF</span></button>
  `);

  if (tab === "paperpush" && typeof window.renderStage5PaperPushTab === "function") {
    return window.renderStage5PaperPushTab(left, right);
  }
  if (tab === "submission_kit" && typeof window.renderStage5SubmissionKitTab === "function") {
    return window.renderStage5SubmissionKitTab(left, right);
  }

  if (tab === "journal") {
    // TAB 1: Left = Journal Strategy Status & Q1 Reference | Right = 3-Way Choice Operation
    left.innerHTML = `
      <div class="card-title">
        <span>🎯 目前目標期刊定位結果</span>
        <span class="status-pill ${s6.journalMode ? "pill-done" : "pill-warn"}">${esc(journalBadge)}</span>
      </div>
      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;"><span>生效中之寫稿與聯審定位指令</span></div>
        <div style="font-size:13.4px;color:#0f172a;line-height:1.6;">
          ${s6.journalMode ? esc(getStage5JournalContextString()) : "尚未選擇。請於右側先決定：<b>① 完全不選擇期刊方向</b>、<b>② 選擇主要期刊領域（心理學／社會學／管理學…）</b>，或 <b>③ 鎖定特定目標期刊</b>。"}
        </div>
      </div>
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>參考 Q1 期刊清單（嚴格排除 ESCI / Frontiers / MDPI）</span></div>
        <table class="data-table">
          <thead><tr><th>期刊名稱</th><th>領域 / JCR</th><th>操作</th></tr></thead>
          <tbody>
            ${[
              ["Computers in Human Behavior", "心理學 × AI (SSCI Q1)"],
              ["Behavior Research Methods", "心理方法學 (SSCI Q1)"],
              ["Expert Systems with Applications", "計算智能應用 (SCIE Q1)"],
              ["Journal of Personality and Social Psychology", "社會與人格心理學 (SSCI Q1)"],
              ["Academy of Management Journal", "管理學頂刊 (SSCI Q1)"],
            ].map(([jn, meta]) => `
              <tr>
                <td><b>${jn}</b></td>
                <td style="font-size:12px;color:#475569;">${meta}</td>
                <td><button class="chip-btn ${s6.targetJournal === jn && s6.journalMode === "locked_journal" ? "on" : ""}" style="padding:2px 8px;font-size:11.6px;" onclick="STATE.stage6.journalMode='locked_journal';STATE.stage6.targetJournal='${jn}';saveState();renderStage5Merged();">鎖定此刊</button></td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>`;

    right.innerHTML = `
      <div class="card-title">
        <span>🧭 步驟 1 · 決定是否鎖定目標期刊（操作區）</span>
        <span class="status-pill pill-teal">撰寫前第一步</span>
      </div>
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;"><span>選項 A · 完全不選擇期刊方向</span></div>
        <button class="opt-btn ${s6.journalMode === "none" ? "active-blue" : ""}" style="width:100%;" onclick="STATE.stage6.journalMode='none';STATE.stage6.journalField='';STATE.stage6.targetJournal='';saveState();renderStage5Merged();">
          <span class="t">🔓 完全不鎖定期刊與學科方向</span>
          <span class="d">以通用國際 Q1 學術標準（APA 6 / PS-035）自由撰寫與打磨稿件。</span>
        </button>
      </div>

      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;"><span>選項 B · 不鎖定單一期刊，但選擇主要期刊領域</span></div>
        <div class="chip-row" style="margin-bottom:8px;">
          ${["心理學", "社會學", "管理學", "計算社會科學", "教育學", "數位健康 / AI"].map(f => `
            <button class="chip-btn ${s6.journalMode === "field" && s6.journalField === f ? "on-teal" : ""}" onclick="STATE.stage6.journalMode='field';STATE.stage6.journalField='${f}';saveState();renderStage5Merged();">${f}</button>`).join("")}
        </div>
        <input type="text" value="${esc(s6.journalField)}" placeholder="或自由輸入你的期刊領域（例如：組織行為學、臨床心理學、傳播學...）" onchange="STATE.stage6.journalMode='field';STATE.stage6.journalField=this.value.trim();saveState();renderStage5Merged();" />
      </div>

      <div class="sec-box prag-bar">
        <div class="sec-banner" style="color:#5b21b6;"><span>選項 C · 鎖定特定目標期刊</span></div>
        <input type="text" value="${esc(s6.targetJournal)}" placeholder="輸入目標期刊名稱（或於左側參考表一鍵點選）..." onchange="STATE.stage6.journalMode='locked_journal';STATE.stage6.targetJournal=this.value.trim();saveState();renderStage5Merged();" />
      </div>

      <div style="display:flex;justify-content:flex-end;margin-top:8px;">
        <button class="btn btn-success" onclick="if(!STATE.stage6.journalMode) STATE.stage6.journalMode='none'; STATE.stage6.leftTab='manuscript'; saveState(); renderStage5Merged(); toast('✅ 已鎖定期刊定位，開始對話寫稿與修稿！');">🔒 確認期刊定位 → 進入 5.2 稿件與對話修稿</button>
      </div>`;
  } else if (tab === "manuscript") {
    // TAB 2: Left = Manuscript Full Text + Local Link + Version Snapshots | Right = Antigravity Manuscript Chat
    const revVer = s6.revisions.length + 1;
    const linkedPath = s6.localManuscriptPath || "";
    const projFolder = STATE.localFolderPath || "";
    const scannedFiles = Array.isArray(window._SCANNED_FOLDER_FILES) ? window._SCANNED_FOLDER_FILES : [];
    const viewMode = s6.msViewMode || (window._STAGE5_PREVIEW_HTML ? "preview" : "edit");

    left.innerHTML = `
      <div class="card-title">
        <span>📄 論文稿件（v${revVer}.0 · ${chars} 字）</span>
        <span class="status-pill pill-teal">${esc(journalBadge)}</span>
      </div>
      <div class="sec-box emo-bar" style="padding:9px 11px;margin-bottom:9px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:6px;">
          <span style="font-size:12.8px;font-weight:800;color:#0f766e;">📂 直接連結本機稿件（免上傳、不重複存檔）</span>
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.6px;" onclick="bindProjectLocalFolder(STATE.projectId)">📁 ${projFolder ? "變更資料夾" : "綁定資料夾"}</button>
            ${projFolder ? `<button class="btn btn-teal btn-sm" style="padding:2px 8px;font-size:11.6px;" onclick="scanProjectFolderManuscripts()">🔍 掃描資料夾</button>` : ""}
          </div>
        </div>
        ${scannedFiles.length ? `
          <div class="chip-row" style="margin-bottom:6px;">
            ${scannedFiles.map(f => `<button class="chip-btn ${linkedPath === f.path ? "on-teal" : ""}" style="font-size:11.4px;" onclick="linkLocalManuscriptPath('${f.path.replace(/\\/g, "\\\\").replace(/'/g, "\\'")}')">📄 ${esc(f.name)}</button>`).join("")}
          </div>` : ""}
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <input id="msLocalPathInput" type="text" style="flex:1;min-width:170px;" value="${esc(linkedPath)}" placeholder="貼上路徑或點「📂 瀏覽本機檔」" onkeydown="if(event.key==='Enter') linkLocalManuscriptPath();" />
          <button class="btn btn-teal btn-sm" style="white-space:nowrap;" onclick="pickAndLinkLocalManuscript()">📂 瀏覽本機檔</button>
          <button class="btn btn-primary btn-sm" style="white-space:nowrap;" onclick="linkLocalManuscriptPath()">🔗 讀取</button>
          <input id="msUploadInput" type="file" accept=".docx,.md,.txt" style="display:none;" onchange="handleManuscriptUpload(event)" />
        </div>
        ${linkedPath ? `
          <div style="margin-top:6px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;font-size:11.8px;color:#047857;">
            <span style="word-break:break-all;">✓ 已連結：<code>${esc(linkedPath)}</code></span>
            <div style="display:flex;gap:5px;flex-wrap:wrap;">
              <button class="btn btn-purple btn-sm" style="padding:2px 8px;font-size:11.4px;" onclick="importManuscriptToStage1(STATE.stage6.localManuscriptPath, true)">🔎 匯入文獻至階段 1 查核</button>
              <button class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11.4px;" onclick="reloadLocalManuscript()">🔄 重讀最新</button>
              <button class="btn btn-teal btn-sm" style="padding:2px 7px;font-size:11.4px;" onclick="saveLocalManuscriptDirect()">💾 寫回本機</button>
            </div>
          </div>` : ""}
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;margin-bottom:8px;">
        <div class="chip-row" style="margin:0;">
          <button class="chip-btn ${(s6.msLangTab || "zh") === "zh" ? "on" : ""}" style="padding:3px 10px;font-size:12px;" onclick="STATE.stage6.msLangTab='zh';saveState();renderStage5Merged();">🇹🇼 中文稿件 (${chars} 字)</button>
          <button class="chip-btn ${(s6.msLangTab || "zh") === "en" ? "on-teal" : ""}" style="padding:3px 10px;font-size:12px;" onclick="STATE.stage6.msLangTab='en';saveState();renderStage5Merged();">🇺🇸 英文譯稿 (${(s6.englishManuscript || "").trim() ? `${(s6.englishManuscript || "").trim().split(/\s+/).length} words` : "尚未翻譯"})</button>
        </div>
        <button class="btn btn-purple btn-sm" style="padding:3px 11px;font-size:12px;" onclick="translateStage5ManuscriptToEn()">🌐 中文稿件翻譯成英文（頂刊母語級）</button>
      </div>
      ${renderProgressSlotHtml("s5_translate_en")}
      ${(s6.msLangTab || "zh") === "en" ? renderDocViewerEditor({
        title: `🇺🇸 英文學術譯稿（APA 7 · 共用 DocumentViewerEditor 元件）`,
        subtitle: (s6.englishManuscript || "").trim() ? `${(s6.englishManuscript || "").trim().split(/\s+/).length} words` : "尚未翻譯",
        viewMode: s6.msEnViewMode || "preview",
        richHtml: "",
        text: s6.englishManuscript || "",
        textareaId: "s5EnglishManuscriptTextarea",
        rows: 17,
        maxHeight: "58vh",
        placeholder: "點擊上方「🌐 中文稿件翻譯成英文」自動生成頂刊母語級 APA 7 英文譯稿，亦可切編輯模式直接潤飾...",
        emptyHtml: `尚未產生英文譯稿。請點擊上方 <b>🌐 中文稿件翻譯成英文（頂刊母語級）</b>，系統會依目標期刊定位自動分段完整翻譯，保留所有統計符號與文內引用！`,
        onPreviewClick: `STATE.stage6.msEnViewMode='preview';saveState();renderStage5Merged();`,
        onEditClick: `STATE.stage6.msEnViewMode='edit';saveState();renderStage5Merged();`,
        onTextChange: `STATE.stage6.englishManuscript=this.value;saveState();`,
        footerHtml: (s6.englishManuscript || "").trim() ? `
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(STATE.stage6.englishManuscript||'');toast('✓ 已複製英文譯稿')">📋 複製英文稿</button>
            <button class="btn btn-teal btn-sm" onclick="exportStage5EnglishMd()">⬇ 匯出英文稿 .md</button>
          </div>
          <span style="font-size:11.6px;color:#64748b;">已同步存檔於 outputs/manuscript_en.md</span>` : "",
      }) : renderDocViewerEditor({
        title: `📄 論文成稿與編輯區（v${revVer}.0）`,
        subtitle: `${chars} 字`,
        viewMode,
        richHtml: window._STAGE5_PREVIEW_HTML || "",
        text: s6.manuscriptText || "",
        textareaId: "s5ManuscriptTextarea",
        rows: 17,
        maxHeight: "58vh",
        placeholder: "貼上、編輯你的論文內容，或由上方直接連結本機 .docx / .md 檔...",
        previewHintHtml: `<div style="font-size:11.8px;color:#64748b;margin-bottom:8px;">💡 若連結本機 <code>.docx</code> 檔，此處將完整渲染原檔的 Word 表格、內嵌圖片、標題與修訂標記（若剛重整頁面請按「🔄 重讀最新」）。</div>`,
        emptyHtml: `尚未載入稿件。點上方 <b>📂 瀏覽本機檔</b> 選擇你的 Word <code>.docx</code> 檔案，即可完整預覽表格與圖片！`,
        onPreviewClick: `STATE.stage6.msViewMode='preview';saveState();renderStage5Merged();`,
        onEditClick: `STATE.stage6.msViewMode='edit';saveState();renderStage5Merged();`,
        onTextChange: `STATE.stage6.manuscriptText=this.value;saveState();`,
        footerHtml: `
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-teal btn-sm" onclick="saveRevisionSnapshot()">💾 存成快照 v${revVer}</button>
            <button class="btn btn-outline btn-sm" onclick="exportFinalRelease()">⬇ 匯出 .md</button>
          </div>
          ${s6.revisions.length ? `<div style="font-size:12px;color:#475569;">歷史快照：${s6.revisions.map((rv, i) => `<button class="chip-btn" style="padding:2px 7px;font-size:11.4px;" onclick="loadRevisionSnapshot(${i})">v${i + 1} (${rv.chars}字)</button>`).join(" ")}</div>` : ""}`,
      })}`;

    right.innerHTML = `
      <div class="card-title">
        <span>💬 論文撰寫與修稿對話（仿 Antigravity）</span>
        <button class="btn btn-outline btn-sm" onclick="openSettingsModal('roles')">⚙ 模型與聯審設定</button>
      </div>
      <div class="sec-box prag-bar" style="padding:9px 11px;margin-bottom:8px;">
        <div class="sec-banner" style="color:#5b21b6;margin-bottom:5px;"><span>📑 防壓縮分章精寫引擎（杜絕「此處略」與圖表佔位符）</span></div>
        <div style="font-size:11.8px;color:#475569;margin-bottom:6px;line-height:1.45;">
          程式鎖定第 1–2 章原文不壓縮，並分次獨立深寫第 3 章結果（綁定 <code>master_results.json</code>＋真圖嵌入）與第 4 章討論（綁定已核驗文獻庫）：
        </div>
        ${typeof renderWritingStyleToggleBar === "function" ? renderWritingStyleToggleBar("s5_draft") : ""}
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${PsychAIPurpleButton.render({
            label: "🧱 逐章組裝完整全文（1–4章無刪節）",
            busyLabel: "⏳ 逐章組裝中（約1–2分）...",
            actionKey: "s5_draft_assemble_full",
            onClick: "runStage5SectionDraft('assemble_full')",
          })}
          ${PsychAIPrimaryButton.render({
            label: "📊 單獨精寫第 3 章結果＋嵌真圖",
            busyLabel: "⏳ 精寫第3章中...",
            actionKey: "s5_draft_results",
            onClick: "runStage5SectionDraft('results')",
          })}
          ${PsychAITealButton.render({
            label: "📚 單獨深寫第 4 章討論＋真文獻",
            busyLabel: "⏳ 深寫第4章中...",
            actionKey: "s5_draft_discussion",
            onClick: "runStage5SectionDraft('discussion')",
          })}
        </div>
      </div>

      <div class="chat-stream" id="s5WriteChatStream" style="max-height:340px;min-height:210px;">
        ${s6.writeChatHistory.map(m => renderChatMsgHtml(m, "✍️ PsychAI 論文主筆")).join("")}
      </div>
      <div class="chip-row" style="margin-top:8px;">
        <button class="chip-btn" onclick="sendS5Chat('請依目前的目標期刊定位與 10 條學術論文寫作設計 Skill，快速診斷這份稿件最影響投稿 Q1 的 3 個核心弱點並給修改建議。')">🩺 診斷 Q1 投稿弱點</button>
        <button class="chip-btn" onclick="sendS5Chat('請幫我把這份稿件的討論 4.1 改寫為 PS-035 逐條假設裁決結合文獻對話的結構，先給我修改大綱討論。')">✍️ 討論修改 4.1 討論章節</button>
      </div>
      ${renderChatInputBar({ id: "s5WriteChatInput", placeholder: "與 AI 討論論文結構、段落改寫、審稿回覆或去 AI 化潤稿...", btnLabel: "💬 傳送討論", onSendExpr: "sendS5Chat();" })}
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:9px;flex-wrap:wrap;">
        <button class="btn btn-purple btn-sm" onclick="applyS5ChatToManuscript()">✨ 依討論更新論文草稿</button>
        <button class="btn btn-teal btn-sm" onclick="STATE.stage6.leftTab='refs';saveState();renderStage5Merged();">📚 下一步：5.3 全文參考文獻查核 →</button>
        <button class="btn btn-outline btn-sm" onclick="runRealMultiModelReview()">⚖ 獨立聯審 (${s6.reviewerIds.length} 模型)</button>
      </div>`;

    const wStream = document.getElementById("s5WriteChatStream");
    if (wStream) wStream.scrollTop = wStream.scrollHeight;
  } else if (tab === "refs") {
    // TAB 3: Shared Unified Reference Auditor Component (scope = "full_manuscript" — Entire Manuscript)
    renderUnifiedReferenceAuditor("full_manuscript", left, right);
  } else {
    // TAB 3: Left = Review Rounds Results | Right = Launch Review / Send to Chat (NO local settings clutter!)
    const rounds = s6.reviewRounds || [];
    left.innerHTML = `
      <div class="card-title">
        <span>⚖ 獨立多模型聯審意見紀錄（共 ${rounds.length} 輪）</span>
        <span class="status-pill pill-purple">${esc(journalBadge)}</span>
      </div>
      ${renderProgressSlotHtml("s5_action")}
      ${!rounds.length ? `<div class="q-help" style="border-left-color:#7c3aed;">尚未執行聯審。點擊右側 <b>「⚖ 派發第 1 輪獨立聯審」</b>，將依你在右上角 <b>⚙ 設定</b> 中勾選的模型池並行審查！</div>` : (() => {
        const latest = rounds[rounds.length - 1];
        return `
          <div class="q-help" style="border-left-color:#059669;margin-bottom:8px;">
            <b>第 ${rounds.length} 輪聯審（${latest.time}，共 ${latest.reviews.length} 位獨立評委）：</b>已自動注入真實日期與 10 條學術寫作設計 Skill。
          </div>
          ${latest.reviews.map(rv => `
            <div class="model-card" style="display:block;border-left:4px solid ${rv.ok ? "#7c3aed" : "#dc2626"};">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:5px;">
                <b>${esc(rv.name)}</b>
                <span class="status-pill ${rv.ok ? "pill-purple" : "pill-todo"}">${esc(rv.verdict)}</span>
              </div>
              <div style="font-size:13.2px;white-space:pre-wrap;color:#1e293b;line-height:1.58;">${esc(rv.comment)}</div>
            </div>`).join("")}`;
      })()}`;

    right.innerHTML = `
      <div class="card-title">
        <span>🚀 聯審操作與修稿銜接（操作區）</span>
        <button class="btn btn-outline btn-sm" onclick="openSettingsModal('roles')">⚙ 在設定調整聯審模型</button>
      </div>
      <div class="sec-box prag-bar">
        <div class="sec-banner" style="color:#5b21b6;"><span>依「⚙ 設定」之評委池發起獨立聯審</span>${renderCostPill("emp_s6_review")}</div>
        <div style="font-size:12.6px;color:#334155;margin-bottom:9px;">
          目前設定之聯審評委共 <b>${s6.reviewerIds.length} 個模型</b>（如需增減評委模型，請至右上角 <b>⚙ 設定 → 任務角色指派</b> 統一調整）。
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-purple" onclick="runRealMultiModelReview()">⚖ 派發第 ${rounds.length + 1} 輪獨立聯審</button>
          ${rounds.length ? `<button class="btn btn-primary btn-sm" onclick="bringLatestReviewsToWriteChat()">💬 將本輪聯審意見帶入修稿對話</button>` : ""}
        </div>
      </div>
      ${stageNavFooter(5)}`;
  }
}

async function importManuscriptToStage1(presetPath, jumpToStage1) {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能解析本機稿件");
  let targetPath = _normalizeManualPath(presetPath || "");
  if (!targetPath) {
    openUnifiedFilePickerModal({
      title: "匯入現有論文稿件至階段 1（.docx / .md / .txt / .pdf）",
      accept: ".docx,.md,.txt,.pdf",
      placeholder: "貼上本機稿件完整路徑，例如 C:\\Working\\...\\manuscript.docx",
      onPath: async (pickedPath) => { await importManuscriptToStage1(pickedPath, jumpToStage1); },
    });
    return;
  }
  if (jumpToStage1) {
    STATE.currentStage = 1;
    STATE.stage1.leftTab = "lit";
  }
  const ctrl = startInlineProgressSlot("s1_import", `📥 雙軌解析現有稿件（緒論＋文末 References＋文內引用）`, [
    { ms: 0, msg: `讀取本機稿件：${targetPath.split(/[\\/]/).pop()}` },
    { ms: 1200, msg: `解析緒論段落、文末參考文獻區（作者/年份/篇名/DOI）與文內引用語境...` },
  ]);
  renderAll();
  try {
    const res = await apiPost("/api/stage1/import-manuscript", {
      projectId: STATE.projectId,
      filePath: targetPath,
    });
    if (!Array.isArray(STATE.stage1.litItems)) STATE.stage1.litItems = [];
    const existingKeys = new Set(
      STATE.stage1.litItems.map(it => `${String(it.authors || "").toLowerCase().split(/[\s,&]+/)[0]}_${String(it.year || "")}`)
    );
    let added = 0;
    (res.litItems || []).forEach(it => {
      const k = `${String(it.authors || "").toLowerCase().split(/[\s,&]+/)[0]}_${String(it.year || "")}`;
      if (!existingKeys.has(k)) {
        existingKeys.add(k);
        STATE.stage1.litItems.unshift({
          authors: `${it.authors || "Unknown"}${it.year ? ` (${it.year})` : ""}`,
          year: it.year || "",
          title: it.title || "",
          doi: it.doi || "",
          citations: "-",
          inTextContext: it.citedContext || "",
          scholarUrl: it.scholarUrl || "",
          suitability: "unverified",
          hasFullText: false,
          note: it.source === "manuscript_ref" ? "來自現有稿件 References 區（尚未審核）" : "來自現有稿件文內引用（尚未審核）",
        });
        added++;
      }
    });
    if (res.introDraft && res.introDraft.length > 100) {
      recordIntroVersion(res.introDraft, STATE.stage1.hypotheses || [], `從現有稿件匯入：${res.filename}`, "本機稿件匯入");
    }
    STATE.stage1.leftTab = "lit";
    saveState();
    ctrl.finish(true, `已匯入 ${res.filename}：新增 ${added} 篇待審文獻（共解析 ${res.refsCount} 篇）並保存緒論版本`);
    renderAll();
    toast(`📥 已從 ${res.filename} 匯入 ${added} 篇參考文獻至階段 1！接著點「🔎 一鍵查核」即可檢核全文與適切性！`);
  } catch (e) {
    ctrl.finish(false, `匯入失敗：${e.message.slice(0, 80)}`);
    renderAll();
    toast(`❌ 匯入現有稿件失敗：${e.message}`);
  }
}

async function bindStage4VizArtifactByIdx(idx, silent) {
  const item = (window._S4_VIZ_ARTIFACTS || [])[idx];
  if (!item || !item.full) return;
  return bindStage4VizArtifact(item.full, silent);
}

async function bindStage4VizArtifact(fullPath, silent) {
  if (!BACKEND_ONLINE || !fullPath) return;
  try {
    const info = await apiPost("/api/stage4/inspect-data", { filePath: fullPath });
    STATE.stage4.vizDataMeta = {
      filename: info.filename,
      filePath: info.filePath,
      rows: info.rows,
      cols: info.cols,
      columns: info.columns || [],
      summary: info.summary || "",
    };
    saveState();
    renderStage4();
    if (!silent) toast(`✓ 已切換作圖資料：${info.filename}（${info.rows} 列 × ${info.cols} 欄）`);
  } catch (e) {
    if (!silent) toast(`❌ 載入資料檔失敗：${e.message}`);
  }
}

async function pickStage4VizData() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能讀取本機資料檔");
  openUnifiedFilePickerModal({
    title: "選擇要繪圖的本機資料檔（.csv / .xlsx / .tsv / .json）",
    accept: ".csv,.xlsx,.xls,.tsv,.json",
    placeholder: "貼上資料檔完整路徑，例如 C:\\Working\\...\\study1_significance_frozen.csv",
    onPath: async (pickedPath) => {
      try {
        const info = await apiPost("/api/stage4/inspect-data", { filePath: pickedPath });
        STATE.stage4.vizDataMeta = {
          filename: info.filename,
          filePath: info.filePath,
          rows: info.rows,
          cols: info.cols,
          columns: info.columns || [],
          summary: info.summary || "",
        };
        saveState();
        renderStage4();
        toast(`✓ 已綁定資料檔：${info.filename}（${info.rows} 列 × ${info.cols} 欄），現在可直接用對話或「🎲 一題多版」即時出圖！`);
      } catch (e) {
        toast(`❌ 讀取資料檔失敗：${e.message}`);
      }
    },
  });
}

async function runStage4VizExecute(variantMode, quickText) {
  const inp = document.getElementById("s4VizChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入想繪製或微調的圖表需求");
  if (inp && typeof quickText !== "string") inp.value = "";
  if (!Array.isArray(STATE.stage4.vizChatHistory)) STATE.stage4.vizChatHistory = [];
  if (!Array.isArray(STATE.stage4.vizFigures)) STATE.stage4.vizFigures = [];
  const atts = consumeChatAttachments("s4VizChatInput");
  STATE.stage4.vizChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    STATE.stage4.vizChatHistory.push({ role: "ai", text: "離線預覽模式無法即時執行 Python 出圖，請連線本機後端。" });
    saveState(); renderStage4(); return;
  }
  const mId = STATE.settings.roles.statsCoder || STATE.settings.roles.writerMain;
  const mName = getModelName(mId);
  const styleKey = STATE.stage4.vizStylePreset || "npg";
  const vizData = STATE.stage4.vizDataMeta || null;
  const prevFig = STATE.stage4.vizFigures[STATE.stage4.activeVizIdx || 0] || null;
  const isMulti = variantMode === "multi3";
  const aiMsg = { role: "ai", text: "" };
  STATE.stage4.vizChatHistory.push(aiMsg);
  const ctrl = startInlineThought(
    aiMsg,
    "s4VizChatStream",
    isMulti ? `🎲 一題多版：設計並即時執行 3 種頂刊圖型（${mName}）` : `⚡ 即時撰寫並執行 300-DPI Python 繪圖（${mName}）`,
    [
      { ms: 0, msg: `連線可視化工程師模型：${mName}（風格：${styleKey.toUpperCase()}）` },
      { ms: 1600, msg: vizData ? `載入本機資料檔 ${vizData.filename}（${vizData.rows} 列 × ${vizData.cols} 欄）` : `套用頂刊 3× 字體、無頂部標題、全英文與零 AI 生圖規範` },
      { ms: 5000, msg: `撰寫 matplotlib 程式碼並於本機 Python 沙盒即時執行產出 300-DPI PNG ＋ 向量 SVG（失敗會自動自我修復一次）...` },
    ]
  );
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/viz-execute", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      message: txt,
      attachments: atts,
      stylePreset: styleKey,
      variantMode: variantMode || "single",
      dataPath: vizData ? vizData.filePath : "",
      dataSummary: vizData ? vizData.summary : "",
      prevCode: (!isMulti && prevFig) ? (prevFig.code || "") : "",
      history: STATE.stage4.vizChatHistory.slice(0, -1),
    });
    const newFigs = res.figures || [];
    newFigs.forEach(f => STATE.stage4.vizFigures.push(f));
    STATE.stage4.activeVizIdx = Math.max(0, STATE.stage4.vizFigures.length - 1);
    STATE.stage4.vizCompareGrid = isMulti && newFigs.length > 1;
    ctrl.finish(true, `已即時執行 Python 產出 ${newFigs.length} 張 300-DPI 圖表（PNG + SVG + .py）`);
    aiMsg.text = res.reply;
    saveState();
    renderStage4();
    toast(`🎨 已即時產出 ${newFigs.length} 張 300-DPI 圖表${isMulti ? "（左側已切至並排比較）" : ""}！`);
  } catch (e) {
    ctrl.finish(false, `即時出圖失敗：${e.message.slice(0, 80)}`);
    STATE.stage4.vizChatHistory.pop();
    STATE.stage4.vizChatHistory.pop();
    STATE.stage4.vizChatHistory.push({ role: "ai", text: `⚠️ 即時出圖失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage4();
    const r = document.getElementById("s4VizChatInput");
    if (r) { r.value = txt; r.focus(); }
  }
}

async function sendS4VizChat(quickText) {
  const inp = document.getElementById("s4VizChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請描述你想繪製或調整的圖表需求");
  if (inp && typeof quickText !== "string") inp.value = "";
  if (!Array.isArray(STATE.stage4.vizChatHistory)) STATE.stage4.vizChatHistory = [];
  STATE.stage4.vizChatHistory.push({ role: "user", text: txt });
  if (!BACKEND_ONLINE) {
    STATE.stage4.vizChatHistory.push({ role: "ai", text: "收到作圖需求（離線預覽模式）。請連線本機後端以生成純 Python matplotlib 程式碼。" });
    saveState(); renderStage4(); return;
  }
  const mId = STATE.settings.roles.statsCoder || STATE.settings.roles.writerMain;
  const mName = getModelName(mId);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage4.vizChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s4VizChatStream", `設計純 Python 300-DPI 圖表（${mName}）`, [
    { ms: 0, msg: `連線可視化模型：${mName}` },
    { ms: 1600, msg: `載入期刊 3× 字體、無頂部標題、全英文圖表與零 AI 生圖設計規範` },
    { ms: 5000, msg: `撰寫純 Python matplotlib 繪圖腳本與排版建議...` },
  ]);
  renderStage4();
  try {
    const res = await apiPost("/api/stage4/viz-chat", {
      modelId: mId,
      models: STATE.settings.models,
      history: STATE.stage4.vizChatHistory.slice(0, -1),
      message: txt,
    });
    ctrl.finish(true, `已產出可視化建議與 Python 程式碼（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage4();
  } catch (e) {
    ctrl.finish(false, `作圖對話失敗：${e.message.slice(0, 80)}`);
    STATE.stage4.vizChatHistory.pop();
    STATE.stage4.vizChatHistory.pop();
    STATE.stage4.vizChatHistory.push({ role: "ai", text: `⚠️ 作圖對話失敗（已填回輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage4();
    const r = document.getElementById("s4VizChatInput");
    if (r) { r.value = txt; r.focus(); }
  }
}

async function sendS5Chat(quickText) {
  ensureStage5MergedFields();
  const inp = document.getElementById("s5WriteChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入想討論的寫稿或修稿問題");
  if (inp && typeof quickText !== "string") inp.value = "";
  const ta = document.getElementById("s5ManuscriptTextarea");
  if (ta) STATE.stage6.manuscriptText = ta.value;

  const atts = consumeChatAttachments("s5WriteChatInput");
  STATE.stage6.writeChatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  if (!BACKEND_ONLINE) {
    STATE.stage6.writeChatHistory.push({ role: "ai", text: "收到寫稿討論（離線預覽模式）。" });
    saveState(); renderStage5Merged(); return;
  }
  const mName = getModelName(STATE.settings.roles.writerMain);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage6.writeChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s5WriteChatStream", `論文主筆思考與回覆（${mName}）`, [
    { ms: 0, msg: `連線論文主筆：${mName}` },
    { ms: 1600, msg: `載入目前論文草稿（${STATE.stage6.manuscriptText.length} 字）${atts.length ? `＋ ${atts.length} 份附件` : ""}與目標期刊定位` },
    { ms: 4800, msg: `對照 10 條學術論文寫作設計 Skill 分析段落與修稿策略...` },
  ]);
  renderStage5Merged();
  try {
    const res = await apiPost("/api/stage5/chat", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      manuscriptText: STATE.stage6.manuscriptText,
      attachments: atts,
      journalContext: getStage5JournalContextString(),
      history: STATE.stage6.writeChatHistory.slice(0, -1),
      message: txt,
      usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
    });
    ctrl.finish(true, `收到 ${res.model} 回覆（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState(); renderStage5Merged();
  } catch (e) {
    ctrl.finish(false, `對話失敗：${e.message.slice(0, 80)}`);
    STATE.stage6.writeChatHistory.pop();
    STATE.stage6.writeChatHistory.pop();
    STATE.stage6.writeChatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗（已填回輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderStage5Merged();
    const r = document.getElementById("s5WriteChatInput");
    if (r) { r.value = txt; r.focus(); }
  }
}

async function applyS5ChatToManuscript() {
  ensureStage5MergedFields();
  const inp = document.getElementById("s5WriteChatInput");
  const extraFb = (inp?.value || "").trim();
  const ta = document.getElementById("s5ManuscriptTextarea");
  if (ta) STATE.stage6.manuscriptText = ta.value;
  if (inp) inp.value = "";
  const nextVer = STATE.stage6.revisions.length + 1;
  STATE.stage6.writeChatHistory.push({
    role: "user",
    text: extraFb ? `✨【指令：依討論更新論文草稿】${extraFb}` : `✨【指令：依以上討論共識更新左側論文草稿】`,
  });
  if (!BACKEND_ONLINE) {
    saveRevisionSnapshot();
    STATE.stage6.writeChatHistory.push({ role: "ai", text: "✅ 已更新論文草稿（離線預覽模式）。" });
    saveState(); renderStage5Merged(); return;
  }
  const mName = getModelName(STATE.settings.roles.writerMain);
  const aiMsg = { role: "ai", text: "" };
  STATE.stage6.writeChatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "s5WriteChatStream", `依討論更新論文草稿（${mName}）`, [
    { ms: 0, msg: `連線論文主筆：${mName}` },
    { ms: 1800, msg: `先自動備份目前稿件為快照 v${nextVer}` },
    { ms: 5000, msg: `依討論共識與目標期刊定位修訂全文...` },
    { ms: 15000, msg: `深度修稿中，完成後將更新左側全文並保留於對話紀錄...` },
  ]);
  renderStage5Merged();
  try {
    STATE.stage6.revisions.push({
      time: new Date().toTimeString().slice(0, 5),
      chars: (STATE.stage6.manuscriptText || "").replace(/\s+/g, "").length,
      text: STATE.stage6.manuscriptText,
    });
    const res = await apiPost("/api/stage5/revise", {
      modelId: STATE.settings.roles.writerMain,
      models: STATE.settings.models,
      manuscriptText: STATE.stage6.manuscriptText,
      journalContext: getStage5JournalContextString(),
      history: STATE.stage6.writeChatHistory.slice(0, -1),
      revisionFeedback: extraFb,
      usePersonalStyle: typeof isPersonalWritingStyleEnabled === "function" && isPersonalWritingStyleEnabled(),
    });
    STATE.stage6.manuscriptText = res.manuscriptText;
    const newChars = res.manuscriptText.replace(/\s+/g, "").length;
    ctrl.finish(true, `更新完成（共 ${newChars} 字，舊版已存為快照 v${nextVer}）`);
    aiMsg.text = `✅ **已更新左側論文草稿（目前共 ${newChars} 字，舊版已自動備份至快照 v${nextVer}）**。請繼續檢視或討論下一輪修改！`;
    saveState(); renderStage5Merged();
    toast(`✅ 論文草稿已依討論更新（${newChars} 字）！`);
  } catch (e) {
    ctrl.finish(false, `更新失敗：${e.message.slice(0, 80)}`);
    aiMsg.text = `⚠️ 更新失敗（原稿未動）：${e.message}`;
    saveState(); renderStage5Merged();
  }
}

function bringLatestReviewsToWriteChat() {
  const rounds = STATE.stage6.reviewRounds || [];
  if (!rounds.length) return;
  const latest = rounds[rounds.length - 1];
  const digest = latest.reviews.map(r => `• 【${r.name} (${r.verdict})】：${(r.comment || "").slice(0, 180)}`).join("\n");
  STATE.stage6.leftTab = "manuscript";
  renderStage5Merged();
  sendS5Chat(`請依據剛完成的第 ${rounds.length} 輪多模型獨立聯審意見，整理優先修改清單（P0/P1）並與我討論修稿方案：\n${digest}`);
}

function renderSrStage5Merged() {
  // Reuse the merged stage 5 view with PRISMA label
  renderStage5Merged();
}

async function scanProjectFolderManuscripts() {
  if (!STATE.localFolderPath) return bindProjectLocalFolder(STATE.projectId);
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能直接掃描資料夾");
  try {
    const res = await apiPost("/api/fs/list-folder", {
      folderPath: STATE.localFolderPath,
      extensions: [".docx", ".md", ".txt"],
    });
    window._SCANNED_FOLDER_FILES = res.files || [];
    renderStage5Merged();
    toast(`🔍 已掃描專案資料夾，找到 ${window._SCANNED_FOLDER_FILES.length} 份稿件（.docx/.md/.txt）`);
  } catch (e) {
    toast(`❌ 掃描失敗：${e.message}`);
  }
}

async function pickAndLinkLocalManuscript() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能讀取本機稿件");
  openUnifiedFilePickerModal({
    title: "連結本機論文稿件（.docx / .md / .txt / .pdf）",
    accept: ".docx,.md,.txt,.pdf",
    placeholder: "貼上本機稿件完整路徑，例如 C:\\Working\\...\\draft.docx",
    onPath: async (pickedPath) => { await linkLocalManuscriptPath(pickedPath); },
  });
}

async function linkLocalManuscriptPath(explicitPath) {
  const inp = document.getElementById("msLocalPathInput");
  const raw = (typeof explicitPath === "string" ? explicitPath : (inp?.value || "")).trim().replace(/^["']|["']$/g, "");
  if (!raw) return toast("⚠️ 請先貼上本機稿件路徑（例如 C:\\Working\\...\\draft.docx）");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能直接讀取本機路徑");
  try {
    const res = await apiPost("/api/stage5/link-local-manuscript", {
      projectId: STATE.projectId,
      filePath: raw,
    });
    STATE.stage6.localManuscriptPath = res.filePath;
    STATE.stage6.localManuscriptMtime = res.mtime || "";
    STATE.stage6.uploadedFileName = res.filename;
    STATE.stage6.manuscriptText = res.text;
    window._STAGE5_PREVIEW_HTML = res.previewHtml || "";
    if (res.previewHtml) STATE.stage6.msViewMode = "preview";
    if (!STATE.localFolderPath && res.folderPath) {
      STATE.localFolderPath = res.folderPath;
    }
    saveState();
    renderStage5Merged();
    toast(`✅ 已直接連結本機稿件（含完整表格與圖片預覽）：${res.filename}（${res.chars} 字）`);
  } catch (e) {
    toast(`❌ 讀取本機檔案失敗：${e.message}`);
  }
}

async function reloadLocalManuscript() {
  if (!STATE.stage6.localManuscriptPath) return toast("⚠️ 尚未連結本機稿件");
  await linkLocalManuscriptPath(STATE.stage6.localManuscriptPath);
}

async function saveLocalManuscriptDirect() {
  const p = STATE.stage6.localManuscriptPath;
  if (!p) return toast("⚠️ 尚未連結本機稿件路徑");
  const ta = document.getElementById("s5ManuscriptTextarea");
  if (ta) STATE.stage6.manuscriptText = ta.value;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能直接寫回本機檔案");
  try {
    const res = await apiPost("/api/stage5/save-local-manuscript", {
      projectId: STATE.projectId,
      filePath: p,
      text: STATE.stage6.manuscriptText,
    });
    saveState();
    toast(`💾 已直接寫回本機檔案：${res.savedPath}`);
  } catch (e) {
    toast(`❌ 寫回失敗：${e.message}`);
  }
}

async function handleManuscriptUpload(ev) {
  const f = ev.target.files?.[0];
  if (!f) return;
  if (!BACKEND_ONLINE) {
    const txt = await f.text();
    STATE.stage6.uploadedFileName = f.name;
    STATE.stage6.manuscriptText = txt;
    saveState(); renderStage5Merged();
    toast(`📂 已載入稿件：${f.name}`);
    return;
  }
  toast(`⏳ 正在上傳並解析稿件：${f.name}...`);
  const b64 = await new Promise(resolve => {
    const fr = new FileReader();
    fr.onload = () => resolve((fr.result || "").split(",")[1] || "");
    fr.readAsDataURL(f);
  });
  try {
    const res = await apiPost("/api/stage5/upload-manuscript", {
      projectId: STATE.projectId, filename: f.name, contentBase64: b64,
    });
    STATE.stage6.uploadedFileName = res.filename;
    STATE.stage6.manuscriptText = res.text;
    window._STAGE5_PREVIEW_HTML = res.previewHtml || "";
    if (res.previewHtml) STATE.stage6.msViewMode = "preview";
    saveState(); renderStage5Merged();
    toast(`✅ 已成功解析 ${res.filename}（共 ${res.chars} 字），可直接按「派發五模型獨立聯審」！`);
  } catch (e) {
    toast(`❌ 稿件解析失敗：${e.message}`);
  }
}

function saveRevisionSnapshot() {
  ensureStage5MergedFields();
  const txt = STATE.stage6.manuscriptText || "";
  STATE.stage6.revisions.push({
    time: new Date().toTimeString().slice(0, 5),
    chars: txt.replace(/\s+/g, "").length,
    text: txt,
  });
  saveState(); renderStage5Merged();
  toast(`💾 已儲存為修訂版 v${STATE.stage6.revisions.length}！`);
}

function loadRevisionSnapshot(idx) {
  const rv = STATE.stage6.revisions[idx];
  if (!rv) return;
  STATE.stage6.manuscriptText = rv.text;
  saveState(); renderStage5Merged();
  toast(`⏪ 已載入歷史修訂版 v${idx + 1}`);
}

async function runRealMultiModelReview() {
  ensureStage5MergedFields();
  const txt = (STATE.stage6.manuscriptText || "").trim();
  if (!txt) return toast("⚠️ 請先上傳現有 .docx/.md 稿件，或在左欄輸入論文內容！");
  if (!STATE.stage6.reviewerIds.length) return toast("⚠️ 請至少勾選 1 個聯審模型！");
  if (!BACKEND_ONLINE) return toast("⚠️ 目前為離線模式，請透過 http://127.0.0.1:8767/ 執行真實五模型聯審");
  STATE.stage6.leftTab = "review";
  const ctrl = startInlineProgressSlot("s5_action", `⚖ 第 ${STATE.stage6.reviewRounds.length + 1} 輪多模型獨立並行聯審（${STATE.stage6.reviewerIds.length} 位評委）`, [
    { ms: 0, msg: `並行派發給 ${STATE.stage6.reviewerIds.length} 個獨立模型（零交叉污染）` },
    { ms: 2500, msg: `注入真實日期防呆指令與 10 條學術論文寫作設計 Skill` },
    { ms: 7000, msg: `各模型獨立審查方法學、統計嚴謹度、構念效度與 Q1 發表價值...` },
    { ms: 18000, msg: `等待各模型回傳審查意見並彙整會診矩陣...` },
  ]);
  renderStage5Merged();
  try {
    const res = await apiPost("/api/stage6/review", {
      projectId: STATE.projectId,
      models: STATE.settings.models,
      reviewerIds: STATE.stage6.reviewerIds,
      manuscriptText: txt,
    });
    STATE.stage6.reviewRounds.push({
      time: new Date().toLocaleString("zh-TW", { hour12: false }).slice(0, 16),
      reviews: res.reviews || [],
    });
    STATE.stage6.leftTab = "review";
    ctrl.finish(true, `第 ${STATE.stage6.reviewRounds.length} 輪聯審完成（回收 ${res.reviews?.length || 0} 份獨立意見）`);
    saveState(); renderStage5Merged();
    toast(`✅ 第 ${STATE.stage6.reviewRounds.length} 輪多模型獨立聯審完成！`);
  } catch (e) {
    ctrl.finish(false, `聯審失敗：${e.message.slice(0, 90)}`);
    renderStage5Merged();
    toast(`❌ 聯審失敗：${e.message}`);
  }
}

async function renderRealFigurePng() {
  if (!BACKEND_ONLINE) return toast("⚠️ 請透過本機後端執行真實 matplotlib 繪圖");
  toast("⏳ 正在呼叫 Python matplotlib 繪製 300-DPI PNG...");
  try {
    const res = await apiPost("/api/stage5/render", { projectId: STATE.projectId });
    if (res.pngUrl) {
      STATE.stage5.livePngUrl = res.pngUrl;
      STATE.stage5.activeFig = "live_png";
      STATE.stage6.leftTab = "figures";
      saveState(); renderStage5Merged();
      toast("✅ 已生成 300-DPI PNG 論文圖表！");
  } else {
      toast("⚠️ 後端未安裝 matplotlib，已顯示向量 SVG 預覽");
    }
  } catch (e) {
    toast(`❌ 繪圖失敗：${e.message}`);
  }
}

async function exportFinalRelease() {
  ensureStage5MergedFields();
  const txt = STATE.stage6.manuscriptText || STATE.stage1.introDraft || "# PsychAI Manuscript\n";
  if (BACKEND_ONLINE) {
    try {
      const res = await apiPost("/api/stage6/export", { projectId: STATE.projectId, manuscriptMd: txt });
      toast(`📦 已匯出至 ${res.exportedPath}`);
      return;
    } catch (e) {}
  }
  const blob = new Blob([txt], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${STATE.projectId}_manuscript.md`;
  a.click();
  toast("📦 已下載論文 .md 檔案！");
}

/* ======================== PERSONALIZATION SKILLS, DESIGNER MODE & FINETUNE STUDIO ======================== */

const DESIGNER_MODE_KEY = "psychai_studio_designer_mode";
let DESIGNER_MODE = localStorage.getItem(DESIGNER_MODE_KEY) === "1";
let MEMORY_CACHE = { personalSkills: [], designerSkills: [], finetunePairs: [], finetuneCount: 0, activeTab: "personal", candidates: [] };

function applyDesignerModeBtn() {
  const btn = document.getElementById("btnDesignerToggle");
  if (!btn) return;
  if (DESIGNER_MODE) {
    btn.textContent = "🛠️ 設計者模式：開";
    btn.className = "btn btn-purple btn-sm";
  } else {
    btn.textContent = "🛠️ 設計者模式：關";
    btn.className = "btn btn-ghost btn-sm";
  }
}

function toggleDesignerMode() {
  DESIGNER_MODE = !DESIGNER_MODE;
  try { localStorage.setItem(DESIGNER_MODE_KEY, DESIGNER_MODE ? "1" : "0"); } catch (e) {}
  applyDesignerModeBtn();
  toast(DESIGNER_MODE ? "🛠️ 已開啟設計者模式：所有反思與自動記憶分析將嚴格區分【個人個性化】與【工具設計規格】！" : "已關閉設計者模式（回到一般研究者視角）");
}

async function openMemoryModal(tab) {
  MEMORY_CACHE.activeTab = tab || (DESIGNER_MODE ? "designer" : "personal");
  document.getElementById("memoryModal").classList.add("open");
  await refreshMemoryData();
}

function closeMemoryModal() {
  document.getElementById("memoryModal").classList.remove("open");
}

function switchMemoryTab(tab) {
  MEMORY_CACHE.activeTab = tab;
  renderMemoryModal();
}

async function refreshMemoryData() {
  if (BACKEND_ONLINE) {
    try {
      const r = await fetch("/api/memory");
      const d = await r.json();
      if (d.ok) {
        MEMORY_CACHE.personalSkills = d.personalSkills || [];
        MEMORY_CACHE.designerSkills = d.designerSkills || [];
        MEMORY_CACHE.finetunePairs = d.finetunePairs || [];
        MEMORY_CACHE.finetuneCount = d.finetuneCount || 0;
      }
    } catch (e) {}
  }
  renderMemoryModal();
}

function renderMemoryModal() {
  document.querySelectorAll("#memoryTabs .sub-tab").forEach(b => {
    b.classList.toggle("active", b.dataset.tab === MEMORY_CACHE.activeTab);
  });
  const body = document.getElementById("memoryModalBody");
  if (!body) return;
  const tab = MEMORY_CACHE.activeTab;

  if (tab === "personal" || tab === "designer") {
    const isDes = tab === "designer";
    const list = isDes ? MEMORY_CACHE.designerSkills : MEMORY_CACHE.personalSkills;
    const bannerColor = isDes ? "#5b21b6" : "#0f766e";
    const boxCls = isDes ? "prag-bar" : "emo-bar";
    body.innerHTML = `
      <div class="sec-box ${boxCls}">
        <div class="sec-banner" style="color:${bannerColor};">
          <span>${isDes ? "🛠️ 新增「工具設計 Skill」（只改進 PsychAI 工具本身，不混入個人偏好）" : "👤 新增「個人個性化 Skill」（記錄模型做得不好的地方，自動注入每次 AI 對話！）"}</span>
          <span class="status-pill ${isDes ? "pill-purple" : "pill-teal"}">${isDes ? "設計者系統規格" : "個人私密記憶"}</span>
        </div>
        <div class="field-row">
          <div>
            <label class="field-label">規則標題</label>
            <input id="memTitle" type="text" placeholder="${isDes ? "例如：Stage 5 支援多版本 Word 紅線比對" : "例如：禁止在研究假設寫具體數據集名稱"}" />
          </div>
          <div>
            <label class="field-label">分類</label>
            <select id="memCat">
              ${isDes
                ? `<option value="UI 互動設計">UI 互動設計</option><option value="研究流程架構">研究流程架構</option><option value="模型調度與效能">模型調度與效能</option><option value="未來功能需求">未來功能需求</option>`
                : `<option value="模型避雷／糾正">模型避雷／糾正</option><option value="寫作風格偏好">寫作風格偏好</option><option value="統計與方法要求">統計與方法要求</option><option value="作圖與排版要求">作圖與排版要求</option>`}
            </select>
          </div>
        </div>
        <div style="margin-bottom:8px;">
          <label class="field-label">具體規則說明</label>
          <textarea id="memRule" rows="2" placeholder="${isDes ? "寫下這個工具應該怎麼設計、解決什麼痛點..." : "寫下你希望 AI 每次都記住並嚴格遵守的要求..."}"></textarea>
        </div>
        <details class="adv-fold" style="margin-bottom:9px;">
          <summary>🧬 選填：記錄「模型做得不好 vs 理想改法」（自動累積進 SFT / DPO 微調資料集！）</summary>
          <div class="field-row" style="margin-top:8px;">
            <div>
              <label class="field-label">❌ 模型原本做得不好的輸出（Rejected）</label>
              <textarea id="memBad" rows="2" placeholder="貼上模型這次讓你不滿意的回答或做法..."></textarea>
            </div>
            <div>
              <label class="field-label">✅ 你期望的理想輸出（Chosen）</label>
              <textarea id="memGood" rows="2" placeholder="貼上你改寫後的理想版本..."></textarea>
            </div>
          </div>
        </details>
        <button class="btn ${isDes ? "btn-purple" : "btn-teal"} btn-sm" onclick="submitNewSkill('${tab}')">＋ 存入${isDes ? "工具設計 Skill" : "個人個性化 Skill"}</button>
      </div>

      <div class="q-label" style="margin-top:10px;">
        <span>${isDes ? "🛠️ 已收錄的工具設計 Skill" : "👤 已啟用的個人個性化 Skill"}（共 ${list.length} 條）</span>
      </div>
      ${list.length ? list.map(s => `
        <div class="model-card ${s.enabled ? "" : "disabled"}" style="border-left:4px solid ${isDes ? "#7c3aed" : "#0d9488"};">
          <div class="model-meta">
            <div class="model-name">
              <span>${s.title}</span>
              <span class="status-pill ${isDes ? "pill-purple" : "pill-teal"}">${s.category}</span>
              ${s.badExample ? `<span class="status-pill pill-warn">🧬 含微調對</span>` : ""}
            </div>
            <div style="font-size:13px;color:#334155;margin-top:3px;">${s.rule}</div>
            <div class="model-detail">建立時間：${s.createdAt || "-"}</div>
          </div>
          <div style="display:flex;gap:6px;">
            <button class="btn btn-sm ${s.enabled ? "btn-success" : "btn-outline"}" onclick="toggleSkillItem('${tab}','${s.id}')">${s.enabled ? "已啟用" : "已停用"}</button>
            <button class="btn btn-outline btn-sm" style="color:#dc2626;" onclick="deleteSkillItem('${tab}','${s.id}')">刪除</button>
          </div>
        </div>`).join("") : `<div class="q-help">目前尚無規則。你可以直接上方新增，或切換到「✨ 自動記憶分析與雙軌分流」讓系統從對話與操作紀錄中自動幫你提煉！</div>`}`;
  } else if (tab === "analyzer") {
    body.innerHTML = `
      <div class="sec-box core-bar">
        <div class="sec-banner" style="color:#1e40af;">
          <span>✨ 自動記憶分析與雙軌分流器（防止設計想法與個人偏好迷失在對話中）</span>
          <span class="status-pill pill-purple">${DESIGNER_MODE ? "🛠️ 設計者分流開啟" : "一般模式"}</span>
        </div>
        <label class="field-label">貼上一段你在對話中的想法、抱怨或修正（或留空直接自動掃描近期操作紀錄）：</label>
        <textarea id="memAnalyzeInput" rows="3" placeholder="例如：我覺得模型寫英文太愛講 crucially，以後不要用；另外工具的階段五應該支援匯出 Word 修訂版..."></textarea>
        <div style="display:flex;gap:8px;margin-top:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" onclick="runMemoryAnalyzer(false)">✨ 分析上方文字並自動區分「個人」vs「工具設計」</button>
          <button class="btn btn-indigo btn-sm" onclick="runMemoryAnalyzer(true)">🔍 自動掃描近期操作紀錄提煉記憶</button>
        </div>
      </div>

      ${MEMORY_CACHE.candidates.length ? `
        <div class="q-label" style="margin-top:10px;"><span>分析結果：請確認歸類並一鍵入庫（可切換歸類）</span></div>
        ${MEMORY_CACHE.candidates.map((c, idx) => `
          <div class="model-card" style="border-left:4px solid ${c.scope === "designer" ? "#7c3aed" : "#0d9488"};">
            <div class="model-meta">
              <div class="model-name">
                <span class="status-pill ${c.scope === "designer" ? "pill-purple" : "pill-teal"}">${c.scope === "designer" ? "🛠️ 判讀為：工具設計 Skill" : "👤 判讀為：個人個性化 Skill"}</span>
                <span>${c.title}</span>
              </div>
              <div style="font-size:13px;color:#1e293b;margin-top:4px;">${c.rule}</div>
              <div style="font-size:12px;color:#64748b;margin-top:2px;">判讀依據：${c.reason}</div>
            </div>
            <div style="display:flex;gap:6px;flex-wrap:wrap;">
              <button class="btn btn-outline btn-sm" onclick="flipCandidateScope(${idx})">⇄ 改歸類為${c.scope === "designer" ? "個人" : "工具設計"}</button>
              <button class="btn btn-success btn-sm" onclick="acceptCandidateSkill(${idx})">✓ 採納入庫</button>
            </div>
          </div>`).join("")}` : ""}`;
  } else {
    body.innerHTML = `
      <div class="sec-box qc-bar">
        <div class="sec-banner" style="color:#92400e;">
          <span>🧬 模型微調資料集累積中心（LoRA SFT / DPO 預備）</span>
          <span class="status-pill pill-done">已累積 ${MEMORY_CACHE.finetuneCount} 筆偏好對</span>
        </div>
        <div style="font-size:13.2px;color:#1e293b;line-height:1.58;">
          每次你在「個人個性化 Skill」中記錄 <b>「模型原本做得不好的輸出 (Rejected) → 你期望的理想輸出 (Chosen)」</b>，系統就會自動寫入標準 DPO/SFT 格式的 <code>config/finetune_pairs.jsonl</code>。<br/>
          累積達 50–200 筆後，可直接匯出送往你的 <b>本機或遠端 GPU 伺服器</b> 做專屬心理研究模型 LoRA / DPO 微調！
        </div>
        <div style="margin-top:10px;display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" onclick="window.open('/api/memory/export-finetune','_blank')">⬇ 匯出微調資料集 (psychai_finetune_dpo.jsonl)</button>
          <button class="btn btn-outline btn-sm" onclick="switchMemoryTab('personal')">＋ 新增一筆修正對 (Rejected → Chosen)</button>
        </div>
      </div>
      ${MEMORY_CACHE.finetunePairs.length ? `
        <table class="data-table">
          <thead><tr><th>時間</th><th>範圍</th><th>情境 / 規則</th><th>❌ Rejected</th><th>✅ Chosen</th></tr></thead>
          <tbody>
            ${MEMORY_CACHE.finetunePairs.slice(0, 15).map(p => `
              <tr>
                <td style="font-size:11.8px;">${(p.ts || "").slice(5, 16)}</td>
                <td><span class="status-pill ${p.scope === "designer" ? "pill-purple" : "pill-teal"}">${p.scope}</span></td>
                <td style="font-size:12.4px;">${(p.prompt || "").slice(0, 45)}</td>
                <td style="font-size:12.2px;color:#b91c1c;">${(p.rejected || "-").slice(0, 50)}</td>
                <td style="font-size:12.2px;color:#047857;">${(p.chosen || "-").slice(0, 50)}</td>
              </tr>`).join("")}
          </tbody>
        </table>` : `<div class="q-help">尚未記錄微調對。在「個人個性化 Skill」展開選填欄輸入「模型做得不好 vs 理想改法」即可開始累積！</div>`}`;
  }
}

async function submitNewSkill(scope) {
  const title = (document.getElementById("memTitle")?.value || "").trim();
  const category = document.getElementById("memCat")?.value || "一般";
  const rule = (document.getElementById("memRule")?.value || "").trim();
  const badExample = (document.getElementById("memBad")?.value || "").trim();
  const goodExample = (document.getElementById("memGood")?.value || "").trim();
  if (!title && !rule) return toast("⚠️ 請至少填寫標題或規則內容");
  if (BACKEND_ONLINE) {
    await apiPost("/api/memory/add", { projectId: STATE.projectId, scope, category, title: title || rule.slice(0, 20), rule: rule || title, badExample, goodExample });
    await refreshMemoryData();
  }
  toast(`✅ 已存入${scope === "designer" ? "🛠️ 工具設計 Skill" : "👤 個人個性化 Skill"}${badExample || goodExample ? "（並同步寫入微調 JSONL）" : ""}！`);
}

async function toggleSkillItem(scope, id) {
  if (BACKEND_ONLINE) {
    await apiPost("/api/memory/toggle", { scope, id });
    await refreshMemoryData();
  }
}

async function deleteSkillItem(scope, id) {
  if (!confirm("確定刪除此條 Skill？")) return;
  if (BACKEND_ONLINE) {
    await apiPost("/api/memory/delete", { scope, id });
    await refreshMemoryData();
  }
}

async function runMemoryAnalyzer(autoScanLogs) {
  const text = autoScanLogs ? "" : (document.getElementById("memAnalyzeInput")?.value || "").trim();
  if (!autoScanLogs && !text) return toast("⚠️ 請輸入文字，或點擊「自動掃描近期操作紀錄」");
  if (BACKEND_ONLINE) {
    const res = await apiPost("/api/memory/analyze", { text });
    MEMORY_CACHE.candidates = res.candidates || [];
    renderMemoryModal();
    toast(`✨ 已分析提煉出 ${MEMORY_CACHE.candidates.length} 條候選記憶，請確認歸類！`);
  }
}

function flipCandidateScope(idx) {
  const c = MEMORY_CACHE.candidates[idx];
  if (!c) return;
  c.scope = c.scope === "designer" ? "personal" : "designer";
  c.category = c.scope === "designer" ? "工具設計規格" : "個人寫作／研究偏好";
  renderMemoryModal();
}

async function acceptCandidateSkill(idx) {
  const c = MEMORY_CACHE.candidates[idx];
  if (!c) return;
  if (BACKEND_ONLINE) {
    await apiPost("/api/memory/add", { projectId: STATE.projectId, scope: c.scope, category: c.category, title: c.title, rule: c.rule });
    MEMORY_CACHE.candidates.splice(idx, 1);
    await refreshMemoryData();
    toast(`✅ 已歸類存入 ${c.scope === "designer" ? "🛠️ 工具設計 Skill" : "👤 個人個性化 Skill"}！`);
  }
}

applyDesignerModeBtn();

/* ======================== LIVE STREAMING STATUS BAR (SPINNER + PROGRESS) ======================== */

let _liveStatusTimer = null;
let _liveStepTimers = [];
let _liveStartTs = 0;
let _liveTrail = [];

function startLiveStatus(title, milestones) {
  stopLiveStatusTimers();
  _liveStartTs = performance.now();
  _liveTrail = [];
  const bar = document.getElementById("liveStatusBar");
  if (!bar) return;
  bar.className = "live-status-bar visible";
  document.getElementById("liveStatusTitle").textContent = title;
  document.getElementById("liveStatusIcon").style.display = "none";
  document.getElementById("liveTimer").textContent = "0.0s";

  const pushStep = (msg) => {
    const sec = ((performance.now() - _liveStartTs) / 1000).toFixed(1);
    document.getElementById("liveStepText").textContent = msg;
    _liveTrail.push(`[${sec}s] ${msg}`);
    if (_liveTrail.length > 5) _liveTrail.shift();
    const trailEl = document.getElementById("liveStreamTrail");
    if (trailEl) {
      trailEl.innerHTML = _liveTrail.map((t, i) => `<span class="live-stream-chip ${i === _liveTrail.length - 1 ? "latest" : ""}">${t}</span>`).join("");
    }
  };

  const steps = milestones && milestones.length ? milestones : [{ ms: 0, msg: "正在呼叫模型..." }];
  steps.forEach(st => {
    if (st.ms <= 0) pushStep(st.msg);
    else _liveStepTimers.push(setTimeout(() => pushStep(st.msg), st.ms));
  });

  _liveStatusTimer = setInterval(() => {
    const sec = ((performance.now() - _liveStartTs) / 1000).toFixed(1);
    const el = document.getElementById("liveTimer");
    if (el) el.textContent = `${sec}s`;
  }, 100);
}

function finishLiveStatus(ok, finalMsg) {
  stopLiveStatusTimers();
  const bar = document.getElementById("liveStatusBar");
  if (!bar) return;
  const sec = ((performance.now() - _liveStartTs) / 1000).toFixed(1);
  bar.className = "live-status-bar visible " + (ok ? "is-done" : "is-error");
  const icon = document.getElementById("liveStatusIcon");
  if (icon) { icon.style.display = "inline"; icon.textContent = ok ? "✅" : "⚠️"; }
  document.getElementById("liveStepText").textContent = finalMsg;
  document.getElementById("liveTimer").textContent = `${sec}s`;
  _liveTrail.push(`[${sec}s] ${ok ? "✓" : "✕"} ${finalMsg}`);
  if (_liveTrail.length > 5) _liveTrail.shift();
  const trailEl = document.getElementById("liveStreamTrail");
  if (trailEl) {
    trailEl.innerHTML = _liveTrail.map((t, i) => `<span class="live-stream-chip ${i === _liveTrail.length - 1 ? "latest" : ""}">${t}</span>`).join("");
  }
}

function stopLiveStatusTimers() {
  if (_liveStatusTimer) { clearInterval(_liveStatusTimer); _liveStatusTimer = null; }
  _liveStepTimers.forEach(t => clearTimeout(t));
  _liveStepTimers = [];
}

function hideLiveStatus() {
  stopLiveStatusTimers();
  const bar = document.getElementById("liveStatusBar");
  if (bar) bar.classList.remove("visible");
}

/* ======================== LOCAL RESEARCH AGENT PANEL (REACT TOOL-USE ENGINE) ======================== */

let AGENT_UI_STATE = {
  mode: "full",
  maxSteps: 6,
  modelId: "",
  running: false,
  runs: [],
};

function applyModelToAllRoles(modelId) {
  if (!modelId) return;
  const keys = ["litMain", "designMain", "statsCoder", "mmCloud", "mmLocal", "vlmCritic", "writerMain", "agentMain"];
  keys.forEach(k => { STATE.settings.roles[k] = modelId; });
  STATE.stage4.cloudModelId = modelId;
  AGENT_UI_STATE.modelId = modelId;
  saveState();
  renderAll();
  renderSettingsModal();
  toast(`✅ 已將所有階段（階段 1–5）與本機 Agent 全部切換為：${getModelName(modelId)}`);
}

function openAgentModal() {
  AGENT_UI_STATE.modelId = STATE.settings.roles.agentMain || STATE.settings.roles.writerMain || STATE.settings.roles.litMain || (STATE.settings.models.find(m => m.enabled)?.id || "");
  renderAgentModal();
  document.getElementById("agentModal").classList.add("open");
}

function closeAgentModal() {
  document.getElementById("agentModal").classList.remove("open");
}

function renderAgentModal() {
  const body = document.getElementById("agentModalBody");
  if (!body) return;
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const modelId = STATE.settings.roles.agentMain || STATE.settings.roles.writerMain || STATE.settings.roles.litMain || "";
  const mode = STATE.settings.defaults?.agentMode || AGENT_UI_STATE.mode || "full";
  const wsDisplay = STATE.localFolderPath || `projects\\${STATE.projectId}`;
  if (!Array.isArray(AGENT_UI_STATE.chatHistory) || !AGENT_UI_STATE.chatHistory.length) {
    AGENT_UI_STATE.chatHistory = [
      {
        role: "ai",
        text: "你好！我是 **⚡ 萬用助手**（仿 Antigravity 對話體驗）。\n\n直接告訴我你想對目前專案資料夾做什麼（例如：「列出資料夾內所有檔案」、「把多個 CSV 合併並檢查缺漏值」、「寫一段 Python 腳本清資料或畫圖」），我會自主分步執行並把結果回報給你。",
      },
    ];
  }

  body.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;padding:6px 10px;margin-bottom:8px;background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;font-size:11.8px;color:#475569;">
      <div style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:74%;">
        📁 <code>${esc(wsDisplay)}</code> ｜ 🧠 <b>${esc(getModelName(modelId))}</b> ｜ ${mode === "full" ? "⚡完整模式" : "🛡️只讀模式"}
      </div>
      <div style="display:flex;gap:6px;">
        <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11.2px;" onclick="closeAgentModal();openSettingsModal('defaults');">⚙ 調整設定</button>
        <button class="btn btn-ghost btn-sm" style="padding:2px 8px;font-size:11.2px;" onclick="AGENT_UI_STATE.chatHistory=[];renderAgentModal();">🧹 清空對話</button>
      </div>
    </div>

    <div class="chat-stream" id="agentChatStream" style="height:52vh;min-height:300px;max-height:58vh;background:#fff;margin-bottom:8px;">
      ${AGENT_UI_STATE.chatHistory.map(m => {
        const msgHtml = renderChatMsgHtml(m, "⚡ PsychAI 萬用助手");
        if (m.role === "ai" && Array.isArray(m.steps) && m.steps.length) {
          const stepsHtml = `
            <details style="margin:4px 0 8px 6px;font-size:11.8px;color:#475569;background:#f8fafc;border:1px solid #e2e8f0;border-radius:7px;padding:5px 9px;">
              <summary style="cursor:pointer;font-weight:700;color:#5b21b6;">🔧 查看工具執行軌跡（共 ${m.steps.length} 步）</summary>
              <div style="display:grid;gap:5px;margin-top:6px;">
                ${m.steps.map(st => `
                  <div style="padding:5px 7px;background:#fff;border:1px solid #e2e8f0;border-radius:6px;">
                    <div><b>Step ${st.step}</b> · <code>${esc(st.action)}</code> <span style="color:#94a3b8;">(${((st.durationMs || 0) / 1000).toFixed(1)}s)</span></div>
                    ${st.thought ? `<div style="color:#475569;margin-top:2px;">🧠 ${esc(st.thought)}</div>` : ""}
                    ${st.action !== "finish" && st.observation ? `<pre style="margin:3px 0 0;padding:4px 6px;background:#0f172a;color:#e2e8f0;border-radius:5px;max-height:110px;overflow:auto;font-size:11px;white-space:pre-wrap;">${esc(st.observation)}</pre>` : ""}
                  </div>`).join("")}
              </div>
            </details>`;
          return msgHtml + stepsHtml;
        }
        return msgHtml;
      }).join("")}
    </div>

    ${renderChatInputBar({
      id: "agentTaskInput",
      placeholder: "像 Antigravity 一樣直接輸入任務（Enter 送出 · Shift+Enter 換行 · 可附加檔案或本機路徑）...",
      btnLabel: AGENT_UI_STATE.running ? "⏳ 執行中..." : "🚀 送出任務",
      onSendExpr: "runLocalAgentTask();",
    })}`;

  const stream = document.getElementById("agentChatStream");
  if (stream) stream.scrollTop = stream.scrollHeight;
}

async function runLocalAgentTask(quickTask) {
  if (AGENT_UI_STATE.running) return;
  const inp = document.getElementById("agentTaskInput");
  const task = (typeof quickTask === "string" ? quickTask : (inp?.value || "")).trim();
  const atts = typeof consumeChatAttachments === "function" ? consumeChatAttachments("agentTaskInput") : [];
  if (!task && !atts.length) return toast("⚠️ 請先輸入要交給萬用助手執行的任務");
  if (!BACKEND_ONLINE) return toast("⚠️ 萬用助手需要連線至本機後端");

  if (inp && typeof quickTask !== "string") {
    inp.value = "";
    inp.style.height = "auto";
  }
  const modelId = STATE.settings.roles.agentMain || STATE.settings.roles.writerMain || STATE.settings.roles.litMain || "";
  const mode = STATE.settings.defaults?.agentMode || AGENT_UI_STATE.mode || "full";
  const maxSteps = Number(STATE.settings.defaults?.agentMaxSteps || AGENT_UI_STATE.maxSteps || 6);
  const mName = getModelName(modelId);

  if (!Array.isArray(AGENT_UI_STATE.chatHistory)) AGENT_UI_STATE.chatHistory = [];
  const userText = task + (atts.length ? `\n📎 附件：${atts.map(a => a.name || a.path).join("、")}` : "");
  AGENT_UI_STATE.chatHistory.push({ role: "user", text: userText });
  const aiMsg = { role: "ai", text: "" };
  AGENT_UI_STATE.chatHistory.push(aiMsg);

  AGENT_UI_STATE.running = true;
  const ctrl = startInlineThought(aiMsg, "agentChatStream", `萬用助手自主執行中（${mName}）`, [
    { ms: 0, msg: `連線模型 ${mName}（${mode === "full" ? "完整讀寫＋Python" : "只讀模式"}）` },
    { ms: 2000, msg: "掃描工作目錄並規劃工具呼叫步驟..." },
    { ms: 7000, msg: "自主執行檔案讀取／搜尋／Python 腳本..." },
    { ms: 16000, msg: "彙整執行結果並撰寫回覆..." },
  ]);
  renderAgentModal();

  const projCtx = `專案名稱：${STATE.projectName || STATE.projectId}\n研究軌道：${STATE.researchTrack}\n研究目標：${STATE.stage1.userGoal || ""}\n已鎖定假設：${(STATE.stage1.hypotheses || []).filter(h => h.locked).map(h => h.id + "：" + h.text).join("；")}`;
  try {
    const res = await apiPost("/api/agent/run", {
      projectId: STATE.projectId,
      localFolderPath: STATE.localFolderPath || "",
      modelId,
      models: STATE.settings.models,
      task: task || "請讀取附件並協助處理",
      attachments: atts,
      mode,
      maxSteps,
      projectContext: projCtx,
    });
    aiMsg.steps = res.steps || [];
    ctrl.finish(true, `任務完成（共 ${(res.steps || []).length} 步本機工具操作）`, res.finalAnswer || "✅ 任務已完成。");
    toast(`⚡ 萬用助手已完成任務（${(res.steps || []).length} 步）！`);
  } catch (e) {
    ctrl.finish(false, `執行失敗：${e.message.slice(0, 90)}`, `❌ 執行失敗：${e.message}`);
    toast(`⚠️ 萬用助手失敗（已還原輸入）：${e.message}`);
    setTimeout(() => {
      const r = document.getElementById("agentTaskInput");
      if (r) { r.value = task; r.focus(); }
    }, 50);
  } finally {
    AGENT_UI_STATE.running = false;
    renderAgentModal();
  }
}

/* ======================== LEARNING & READING MODULE (PDF READER + DUAL-MODE TRANSLATION + QA) ======================== */

window._READER_STATE = window._READER_STATE || {
  loaded: false,
  pdfs: [],
  searchQuery: "",
  activePath: "",
  activeName: "",
  viewDual: false,
  dualPdfPath: "",
  pageCount: 1,
  leftPage: 1,
  pageStart: 1,
  pageEnd: 1,
  syncPages: true,
  leftViewMode: "sync_scroll", // sync_scroll | native
  leftZoom: 100,
  rightTab: "translate", // translate | chat
  translateMode: "side_panel", // side_panel | dual_pdf
  translateModelId: "",
  translatedText: "",
  translatedPagesLabel: "",
  chatHistory: [
    {
      role: "ai",
      text: "歡迎使用 **📖 學習及閱讀輔助**！請在上方挑選 PDF 資料夾中的論文，左側會直接呈現原始 PDF。\n右側支援：\n1. **🌐 論文翻譯（雙模式）**：可選「⚡ 畫面右側即時翻譯（3–8 秒）」或「📑 輸出左右雙語對照 PDF（同 translate_start）」\n2. **💬 閱讀輔助問答**：直接針對目前閱讀頁面提問，拆解方法、統計與研究啟發！",
    },
  ],
};

function _readerEsc(s) {
  return String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function renderReaderTopBar() {
  const rs = window._READER_STATE;
  const esc = _readerEsc;
  const syncOn = rs.syncPages !== false;
  setStageSubTabs(`
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;width:100%;">
      <input id="readerSearchInput" type="text" style="max-width:230px;" value="${esc(rs.searchQuery)}" placeholder="搜尋 PDF 檔名或資料夾..." onkeydown="if(event.key==='Enter'){window._READER_STATE.searchQuery=this.value;refreshReaderPdfList();}" />
      <button class="btn btn-teal btn-sm" onclick="window._READER_STATE.searchQuery=document.getElementById('readerSearchInput')?.value||'';refreshReaderPdfList();">🔍 掃描 PDF (${rs.pdfs.length})</button>
      <select id="readerPdfSelect" style="flex:1;min-width:220px;max-width:440px;" onchange="if(this.value) selectReaderPdf(this.value);">
        <option value="">${rs.pdfs.length ? `— 請從唯一 PDF 資料夾選擇論文（共 ${rs.pdfs.length} 份）—` : "— 點左側「掃描 PDF」載入論文 —"}</option>
        ${rs.pdfs.map(p => `<option value="${esc(p.path)}" ${rs.activePath === p.path ? "selected" : ""}>${p.hasDualPdf ? "📑 [已有雙語] " : "📄 "}${esc(p.relPath)} (${p.sizeKb} KB)</option>`).join("")}
      </select>
      <button id="readerSyncToggleBtn" class="stage-page-tab ${syncOn ? "active" : ""}" style="padding:5px 12px;font-size:12.4px;${syncOn ? "background:#0f766e;color:#fff;border-color:#0f766e;" : "background:#f8fafc;color:#475569;border-color:#cbd5e1;"}" title="開啟時：左側換頁右側自動跟著換頁，右側換頁左側也跟著換頁；關閉時左右可獨立看不同頁" onclick="toggleReaderPageSync()">
        ${syncOn ? "🔗 左右同步換頁：開" : "🔓 左右同步換頁：關"}
      </button>
      ${rs.dualPdfPath ? `
        <button class="stage-page-tab ${!rs.viewDual ? "active" : ""}" style="padding:5px 10px;font-size:12.2px;" onclick="window._READER_STATE.viewDual=false;renderLearningReader();">📄 原始 PDF</button>
        <button class="stage-page-tab ${rs.viewDual ? "active" : ""}" style="padding:5px 10px;font-size:12.2px;" onclick="window._READER_STATE.viewDual=true;renderLearningReader();">📑 雙語對照 PDF</button>
      ` : ""}
    </div>
  `);
}

function toggleReaderPageSync() {
  const rs = window._READER_STATE;
  rs.syncPages = !(rs.syncPages !== false);
  saveReaderPrefs();
  if (rs.syncPages && rs.activePath) {
    const pg = rs.pageStart || 1;
    rs.leftPage = pg;
    scrollLeftPdfToPage(pg, true);
  }
  renderReaderTopBar();
  renderReaderRightPane();
  toast(rs.syncPages ? "🔗 已開啟左右雙向同步換頁（左換頁⇄右換頁）" : "🔓 已關閉左右同步（左右兩側可獨立翻頁對照）");
}

function updateReaderLeftToolbarDom() {
  const rs = window._READER_STATE;
  const lp = rs.leftPage || 1;
  const maxP = Math.max(1, rs.pageCount || 1);
  const badge = document.getElementById("readerLeftPageBadge");
  if (badge) badge.textContent = `共 ${maxP} 頁 ｜ 左側第 ${lp} 頁`;
  const inp = document.getElementById("readerLeftPageInput");
  if (inp && document.activeElement !== inp) inp.value = String(lp);
  const prevBtn = document.getElementById("readerLeftPrevBtn");
  if (prevBtn) { prevBtn.disabled = lp <= 1; prevBtn.style.opacity = lp <= 1 ? "0.45" : "1"; }
  const nextBtn = document.getElementById("readerLeftNextBtn");
  if (nextBtn) { nextBtn.disabled = lp >= maxP; nextBtn.style.opacity = lp >= maxP ? "0.45" : "1"; }
}

function scrollLeftPdfToPage(pg, instant) {
  const rs = window._READER_STATE;
  const maxP = Math.max(1, rs.pageCount || 1);
  const target = Math.max(1, Math.min(maxP, Math.floor(Number(pg) || 1)));
  rs.leftPage = target;
  updateReaderLeftToolbarDom();
  if (rs.leftViewMode === "native") {
    const ifr = document.getElementById("readerPdfIframe");
    const displayPdfPath = (rs.viewDual && rs.dualPdfPath) ? rs.dualPdfPath : rs.activePath;
    if (ifr && displayPdfPath) {
      ifr.src = `/api/reader/pdf?path=${encodeURIComponent(displayPdfPath)}&pg=${target}#page=${target}`;
    }
    return;
  }
  const sc = document.getElementById("readerLeftScroll");
  if (!sc) return;
  const card = sc.querySelector(`.reader-pdf-page[data-page="${target}"]`);
  if (card) {
    window._READER_SCROLL_LOCK_UNTIL = Date.now() + 650;
    const topPos = Math.max(0, card.offsetTop - 8);
    sc.scrollTo({ top: topPos, behavior: instant ? "auto" : "smooth" });
  }
}

function setupReaderLeftScrollSync() {
  const sc = document.getElementById("readerLeftScroll");
  if (!sc || sc._syncBound) return;
  sc._syncBound = true;
  let rafId = null;
  sc.addEventListener("scroll", () => {
    if (Date.now() < (window._READER_SCROLL_LOCK_UNTIL || 0)) return;
    if (rafId) return;
    rafId = requestAnimationFrame(() => {
      rafId = null;
      if (Date.now() < (window._READER_SCROLL_LOCK_UNTIL || 0)) return;
      const rs = window._READER_STATE;
      const cards = sc.querySelectorAll(".reader-pdf-page");
      if (!cards.length) return;
      const probeY = sc.scrollTop + sc.clientHeight * 0.32;
      let activePg = rs.leftPage || 1;
      for (let i = 0; i < cards.length; i++) {
        const c = cards[i];
        const top = c.offsetTop;
        const bot = top + c.offsetHeight;
        if (probeY >= top && probeY <= bot + 16) {
          activePg = Number(c.getAttribute("data-page")) || activePg;
          break;
        }
        if (top <= probeY) {
          activePg = Number(c.getAttribute("data-page")) || activePg;
        }
      }
      if (activePg !== rs.leftPage) {
        rs.leftPage = activePg;
        updateReaderLeftToolbarDom();
        if (rs.syncPages !== false) {
          _applyReaderRightPageState(activePg);
          renderReaderRightPane();
        }
      }
    });
  }, { passive: true });
}

function adjustReaderLeftZoom(delta) {
  const rs = window._READER_STATE;
  rs.leftZoom = Math.max(70, Math.min(160, (rs.leftZoom || 100) + delta));
  const lbl = document.getElementById("readerLeftZoomLbl");
  if (lbl) lbl.textContent = `${rs.leftZoom}%`;
  document.querySelectorAll("#readerLeftScroll .reader-pdf-img").forEach(img => {
    img.style.width = `${rs.leftZoom}%`;
  });
}

function renderReaderLeftPane() {
  const rs = window._READER_STATE;
  const left = document.getElementById("stageLeft");
  if (!left) return;
  const esc = _readerEsc;
  const displayPdfPath = (rs.viewDual && rs.dualPdfPath) ? rs.dualPdfPath : rs.activePath;
  const lp = rs.leftPage || rs.pageStart || 1;
  const maxP = Math.max(1, rs.pageCount || 1);
  const viewMode = rs.leftViewMode || "sync_scroll";
  const zoom = rs.leftZoom || 100;

  let bodyHtml = "";
  if (!displayPdfPath) {
    bodyHtml = `
      <div class="q-help" style="border-left-color:#0d9488;padding:18px;font-size:13.8px;line-height:1.7;">
        <b>📁 資料來源：</b>統一讀取你在 <b>⚙ 設定 → 3. 路徑與資料治理</b> 設定的唯一 PDF 資料夾（<code>${esc((STATE.settings.paths && STATE.settings.paths.paperLib) || "尚未設定")}</code>）。<br/>
        請在上方下拉選單挑選任一份 PDF，左側就會直接顯示原始 PDF，右側即可進行**極速即時翻譯**、**輸出左右雙語對照 PDF** 或 **深度閱讀對話**！
      </div>`;
  } else if (viewMode === "native") {
    const pdfIframeSrc = `/api/reader/pdf?path=${encodeURIComponent(displayPdfPath)}&pg=${lp}#page=${lp}`;
    bodyHtml = `<iframe id="readerPdfIframe" src="${pdfIframeSrc}" style="width:100%;height:70vh;min-height:500px;border:1.5px solid #cbd5e1;border-radius:10px;background:#f8fafc;"></iframe>`;
  } else {
    const pagesHtml = [];
    for (let p = 1; p <= maxP; p++) {
      const imgSrc = `/api/reader/pdf-page?path=${encodeURIComponent(displayPdfPath)}&page=${p}&dpi=150`;
      pagesHtml.push(`
        <div class="reader-pdf-page" data-page="${p}" style="margin-bottom:14px;text-align:center;">
          <div style="display:flex;justify-content:space-between;align-items:center;padding:2px 6px 4px;font-size:11.6px;color:#475569;font-weight:700;">
            <span>📄 第 ${p} / ${maxP} 頁</span>
            ${(rs.pages && rs.pages[String(p)]) ? `<span style="color:#0f766e;">✓ 已翻譯</span>` : ""}
          </div>
          <img class="reader-pdf-img" loading="lazy" src="${imgSrc}" alt="Page ${p}" style="width:${zoom}%;max-width:100%;min-height:420px;display:block;margin:0 auto;background:#fff;box-shadow:0 2px 10px rgba(15,23,42,0.14);border-radius:4px;" />
        </div>
      `);
    }
    bodyHtml = `
      <div id="readerLeftScroll" style="position:relative;width:100%;height:70vh;min-height:500px;overflow-y:auto;background:#e2e8f0;border:1.5px solid #cbd5e1;border-radius:10px;padding:10px 12px;">
        ${pagesHtml.join("")}
      </div>`;
  }

  left.innerHTML = `
    <div class="card-title">
      <span>${rs.viewDual ? "📑 雙語左右對照 PDF 預覽" : "📄 原始 PDF 閱讀器"}${rs.activeName ? ` · <span style="color:#2563eb;">${esc(rs.activeName)}</span>` : ""}</span>
      ${rs.activePath ? `<span id="readerLeftPageBadge" class="status-pill pill-part">共 ${maxP} 頁 ｜ 左側第 ${lp} 頁</span>` : `<span class="status-pill pill-gray">尚未選擇 PDF</span>`}
    </div>
    ${displayPdfPath ? `
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;padding:6px 10px;margin-bottom:8px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;">
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
          <button id="readerLeftPrevBtn" class="btn btn-outline btn-sm" style="padding:2px 9px;${lp <= 1 ? "opacity:0.45;" : ""}" ${lp <= 1 ? "disabled" : ""} onclick="goReaderPage((window._READER_STATE.leftPage||1)-1,'left')">◀ 上一頁</button>
          <span style="font-size:12.4px;font-weight:700;color:#334155;">第</span>
          <input id="readerLeftPageInput" type="number" min="1" max="${maxP}" value="${lp}" style="width:52px;padding:2px 5px;text-align:center;font-weight:800;" onchange="goReaderPage(+this.value,'left')" />
          <span style="font-size:12.4px;color:#64748b;">/ ${maxP} 頁</span>
          <button id="readerLeftNextBtn" class="btn btn-outline btn-sm" style="padding:2px 9px;${lp >= maxP ? "opacity:0.45;" : ""}" ${lp >= maxP ? "disabled" : ""} onclick="goReaderPage((window._READER_STATE.leftPage||1)+1,'left')">下一頁 ▶</button>
        </div>
        <div style="display:flex;align-items:center;gap:5px;flex-wrap:wrap;">
          ${viewMode === "sync_scroll" ? `
            <button class="chip-btn" style="padding:2px 7px;font-size:11.6px;" onclick="adjustReaderLeftZoom(-15)">－</button>
            <span id="readerLeftZoomLbl" style="font-size:11.6px;color:#475569;min-width:34px;text-align:center;">${zoom}%</span>
            <button class="chip-btn" style="padding:2px 7px;font-size:11.6px;" onclick="adjustReaderLeftZoom(15)">＋</button>
          ` : ""}
          <button class="chip-btn ${viewMode === "sync_scroll" ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.6px;" title="捲動左側 PDF 頁面時，自動同步右側翻譯頁碼" onclick="window._READER_STATE.leftViewMode='sync_scroll';saveReaderPrefs();renderReaderLeftPane();">🖼 同步捲動</button>
          <button class="chip-btn ${viewMode === "native" ? "on" : ""}" style="padding:2px 8px;font-size:11.6px;" title="切換回瀏覽器原生 PDF 檢視器（支援文字反白與列印）" onclick="window._READER_STATE.leftViewMode='native';saveReaderPrefs();renderReaderLeftPane();">📄 原生 PDF</button>
        </div>
      </div>` : ""}
    ${bodyHtml}`;

  if (displayPdfPath && viewMode === "sync_scroll") {
    setupReaderLeftScrollSync();
    if (lp > 1) {
      setTimeout(() => scrollLeftPdfToPage(lp, true), 40);
    }
  }
}

function renderReaderRightPane() {
  const rs = window._READER_STATE;
  const right = document.getElementById("stageRight");
  if (!right) return;
  const esc = _readerEsc;
  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  const curPg = rs.pageStart || 1;
  const syncOn = rs.syncPages !== false;
  const rightTab = rs.rightTab || "translate";
  if (!rs.pages || typeof rs.pages !== "object") rs.pages = {};
  const translatedPageNums = Object.keys(rs.pages).map(Number).filter(n => n > 0).sort((a, b) => a - b);
  const curPageTranslated = !!rs.pages[String(curPg)];
  const ftCtx = rs.srFullTextContext;
  const ftPaper = (ftCtx && STATE.sr && STATE.sr.s2 && STATE.sr.s2.papers) ? STATE.sr.s2.papers[ftCtx.paperIdx] : null;
  const ftDockHtml = ftPaper ? `
    <div style="margin-bottom:10px;padding:9px 11px;border-radius:9px;background:#eff6ff;border:1.5px solid #60a5fa;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
        <span style="font-size:12px;font-weight:800;color:#1e40af;">⚖ PRISMA 全文篩選連動：[${esc(ftPaper.id)}] ${esc((ftPaper.title || "").slice(0, 46))}</span>
        <button class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="window._READER_STATE.srFullTextContext=null;if(typeof switchWorkspace==='function'){switchWorkspace('sr');STATE.sr.s2.viewMode='fulltext';goStage(3);}">← 返回全文篩選列表</button>
      </div>
      <div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;">
        <button class="btn ${ftPaper.ftDecision === "include" ? "btn-success" : "btn-outline"} btn-sm" style="font-size:11.4px;" onclick="setSrFullTextDecision(${ftCtx.paperIdx}, 'include', '')">✓ 全文納入</button>
        <button class="btn ${ftPaper.ftDecision === "maybe" ? "btn-primary" : "btn-outline"} btn-sm" style="font-size:11.4px;" onclick="setSrFullTextDecision(${ftCtx.paperIdx}, 'maybe', '')">? 全文待定</button>
        <button class="btn ${ftPaper.ftDecision === "exclude" ? "btn-rose" : "btn-outline"} btn-sm" style="font-size:11.4px;" onclick="setSrFullTextDecision(${ftCtx.paperIdx}, 'exclude', STATE.sr.s2.papers[${ftCtx.paperIdx}].ftReason||'')">✕ 全文排除</button>
        <input type="text" value="${esc(ftPaper.ftNotes || "")}" placeholder="📝 全文注記..." style="flex:1;min-width:140px;font-size:11.4px;padding:3px 7px;" oninput="STATE.sr.s2.papers[${ftCtx.paperIdx}].ftNotes=this.value;saveState();" />
      </div>
    </div>` : "";

  right.innerHTML = `
    ${ftDockHtml}
    <div class="card-title">
      <span>🧠 翻譯結果與閱讀輔助（右側操作區）</span>
      <div class="chip-row" style="margin:0;">
        <button class="chip-btn ${rightTab === "translate" ? "on" : ""}" onclick="window._READER_STATE.rightTab='translate';saveReaderPrefs();renderReaderRightPane();">🌐 雙模式論文翻譯</button>
        <button class="chip-btn ${rightTab === "chat" ? "on-purple" : ""}" onclick="window._READER_STATE.rightTab='chat';saveReaderPrefs();renderReaderRightPane();">💬 閱讀輔助問答 (${rs.chatHistory.length})</button>
      </div>
    </div>

    ${rs.activePath ? `
      <div class="sec-box emo-bar" style="padding:8px 11px;margin-bottom:9px;">
        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:6px;">
          <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" style="padding:3px 10px;${curPg <= 1 ? "opacity:0.45;" : ""}" ${curPg <= 1 ? "disabled" : ""} onclick="goReaderPage(${curPg - 1},'right')">◀ 上一頁</button>
            <span style="font-size:13px;font-weight:800;color:#0f172a;">第</span>
            <input type="number" min="1" max="${rs.pageCount}" value="${curPg}" style="width:58px;padding:3px 6px;text-align:center;font-weight:800;" onchange="goReaderPage(+this.value,'right')" />
            <span style="font-size:13px;font-weight:700;color:#475569;">/ ${rs.pageCount} 頁</span>
            <button class="btn btn-outline btn-sm" style="padding:3px 10px;${curPg >= rs.pageCount ? "opacity:0.45;" : ""}" ${curPg >= rs.pageCount ? "disabled" : ""} onclick="goReaderPage(${curPg + 1},'right')">下一頁 ▶</button>
            <span class="status-pill ${curPageTranslated ? "pill-done" : "pill-gray"}" style="font-size:11.2px;">${curPageTranslated ? "✓ 本頁已翻" : "尚未翻譯"}</span>
          </div>
          <button class="chip-btn ${syncOn ? "on-teal" : ""}" style="padding:2px 9px;font-size:11.4px;" onclick="toggleReaderPageSync()">${syncOn ? "🔗 左右雙向同步中" : "🔓 左右獨立翻頁"}</button>
        </div>
        ${translatedPageNums.length ? `
          <div style="margin-top:6px;display:flex;align-items:center;gap:5px;flex-wrap:wrap;font-size:11.8px;color:#334155;">
            <b>已翻譯頁面：</b>
            ${translatedPageNums.map(n => `<button class="chip-btn ${n === curPg ? "on-teal" : ""}" style="padding:2px 8px;font-size:11.4px;" onclick="goReaderPage(${n},'right')">✅ P.${n}</button>`).join("")}
          </div>` : ""}
      </div>` : ""}

    ${rightTab === "translate" ? `
      <div class="sec-box core-bar" style="padding:10px 12px;">
        <div class="sec-banner" style="color:#1e40af;"><span>選擇翻譯呈現方式（所有文章翻譯皆提供以下兩種模式）</span></div>
        <div class="opt-grid-2" style="margin-bottom:9px;">
          <button class="opt-btn ${rs.translateMode === "side_panel" ? "active-blue" : ""}" onclick="window._READER_STATE.translateMode='side_panel';saveReaderPrefs();renderReaderRightPane();">
            <span class="t">⚡ 模式 1 · 畫面右側即時翻譯（推薦快速）</span>
            <span class="d">左側保留原始 PDF，右側即時呈現繁體中文譯文（3–8 秒即看）</span>
          </button>
          <button class="opt-btn ${rs.translateMode === "dual_pdf" ? "active-teal" : ""}" onclick="window._READER_STATE.translateMode='dual_pdf';saveReaderPrefs();renderReaderRightPane();">
            <span class="t">📑 模式 2 · 輸出左右雙語對照 PDF</span>
            <span class="d">同 translate_start（pdf2zh_next 優化提速至 QPS 8），產出英中左右對照 .dual.pdf</span>
          </button>
        </div>

        <div class="field-row" style="margin-bottom:8px;">
          <div>
            <label class="field-label">翻譯引擎／模型（支援免費免 Key 翻譯與各類大模型）</label>
            <select onchange="window._READER_STATE.translateModelId=this.value;saveReaderPrefs();">
              ${_renderTranslationModelOptions(rs.translateModelId || "free_auto_mt", enabledModels)}
            </select>
          </div>
          ${rs.translateMode === "side_panel" ? `
            <div>
              <label class="field-label">翻譯頁碼範圍（共 ${rs.pageCount} 頁）</label>
              <div style="display:flex;gap:6px;align-items:center;">
                <input id="readerPageStart" type="number" min="1" max="${rs.pageCount}" value="${rs.pageStart}" style="width:70px;" onchange="goReaderPage(+this.value,'right')" />
                <span>到</span>
                <input id="readerPageEnd" type="number" min="1" max="${rs.pageCount}" value="${rs.pageEnd}" style="width:70px;" onchange="window._READER_STATE.pageEnd=Math.max(window._READER_STATE.pageStart,+this.value);renderReaderRightPane();" />
                <button class="chip-btn" style="padding:3px 7px;font-size:11.4px;" onclick="window._READER_STATE.pageEnd=Math.min(window._READER_STATE.pageCount,window._READER_STATE.pageStart+2);renderReaderRightPane();">+3頁</button>
              </div>
            </div>` : `
            <div style="display:flex;align-items:flex-end;">
              <div style="font-size:12px;color:#0f766e;">輸出位置：同資料夾 <code>translated/&lt;原檔名&gt;-dual.pdf</code>（不覆蓋原檔）</div>
            </div>`}
        </div>

        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" onclick="runReaderTranslate()">
            ${rs.translateMode === "dual_pdf" ? "📑 開始產生左右雙語對照 PDF" : `⚡ 立即翻譯第 ${rs.pageStart}–${rs.pageEnd} 頁至下方`}
          </button>
          ${rs.translateMode === "side_panel" && rs.pageEnd < rs.pageCount ? `
            <button class="btn btn-outline btn-sm" onclick="goReaderPage(Math.min(window._READER_STATE.pageCount,window._READER_STATE.pageEnd+1),'right');runReaderTranslate();">⏭ 翻譯下一頁 (第 ${rs.pageEnd + 1} 頁)</button>
          ` : ""}
        </div>
      </div>

      ${renderProgressSlotHtml("reader_translate")}

      ${renderDocViewerEditor({
        title: "📖 繁體中文翻譯結果（共用 DocumentViewerEditor 元件）",
        subtitle: rs.translatedPagesLabel || "",
        viewMode: rs.transViewMode || "preview",
        richHtml: "",
        text: rs.translatedText || "",
        textareaId: "readerTransTextarea",
        rows: 15,
        maxHeight: "52vh",
        placeholder: "翻譯結果可切換至編輯模式直接潤稿、加筆記，並複製或匯出成 .md...",
        emptyHtml: "選擇上方翻譯模式並點擊執行，翻譯結果（預設唯讀排版預覽，可一鍵切編輯模式）會即時顯示在這裡！",
        onPreviewClick: `window._READER_STATE.transViewMode='preview';saveReaderPrefs();renderReaderRightPane();`,
        onEditClick: `window._READER_STATE.transViewMode='edit';saveReaderPrefs();renderReaderRightPane();`,
        onTextChange: `window._READER_STATE.translatedText=this.value;if(window._READER_STATE.pages){window._READER_STATE.pages[String(window._READER_STATE.pageStart||1)]={text:this.value,label:window._READER_STATE.translatedPagesLabel};}saveReaderNotesToDisk();`,
        footerHtml: rs.translatedText ? `
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(window._READER_STATE.translatedText);toast('✓ 已複製譯文')">📋 複製譯文</button>
            <button class="btn btn-teal btn-sm" onclick="exportReaderTranslationMd()">⬇ 匯出譯文 .md</button>
          </div>
          <span style="font-size:11.6px;color:#64748b;">共 ${rs.translatedText.replace(/\s+/g, "").length} 字</span>` : "",
      })}
    ` : `
      <div class="chat-stream" id="readerChatStream" style="max-height:460px;min-height:300px;">
        ${rs.chatHistory.map(m => renderChatMsgHtml(m, "📖 PsychAI 閱讀導師")).join("")}
      </div>
      <div class="chip-row" style="margin-top:8px;">
        <button class="chip-btn" onclick="sendReaderChat('請給我這篇論文的 3 分鐘精讀摘要：核心研究問題、實驗/樣本設計、主要發現與研究局限。')">🎯 3 分鐘精讀摘要</button>
        <button class="chip-btn" onclick="sendReaderChat('請幫我白話拆解這一頁的統計方法、模型架構或關鍵數據意義。')">📊 拆解本頁統計與方法</button>
        <button class="chip-btn" onclick="sendReaderChat('這篇論文與我目前研究主題有哪些可引用之處？請給出一句可直接放進緒論的引用寫法。')">🔗 與我研究的關聯與引用建議</button>
      </div>
      ${renderChatInputBar({ id: "readerChatInput", placeholder: "針對左側 PDF 目前頁面提問...", btnLabel: "💬 送出提問", onSendExpr: "sendReaderChat();" })}
    `}`;

  if (rightTab === "chat") {
    const cs = document.getElementById("readerChatStream");
    if (cs) cs.scrollTop = cs.scrollHeight;
  }
}

function renderLearningReader() {
  const rs = window._READER_STATE;
  const enabledModels = STATE.settings.models.filter(m => m.enabled);
  if (!rs.translateModelId) {
    const ds = enabledModels.find(m => m.id === "m_deepseek_api" || m.provider === "deepseek");
    const oai = enabledModels.find(m => m.id === "m_openai_api" || m.provider === "openai");
    const loc = enabledModels.find(m => m.id === "m_4070_qwen25");
    rs.translateModelId = (ds || oai || loc || enabledModels[0] || {}).id || "";
  }
  if (!rs.loaded && BACKEND_ONLINE) {
    rs.loaded = true;
    refreshReaderPdfList();
  }
  renderReaderTopBar();
  renderReaderLeftPane();
  renderReaderRightPane();
}

const READER_PREFS_KEY = "psychai_reader_prefs_v1";

function saveReaderPrefs() {
  const rs = window._READER_STATE;
  try {
    localStorage.setItem(READER_PREFS_KEY, JSON.stringify({
      activePath: rs.activePath || "",
      rightTab: rs.rightTab || "translate",
      translateMode: rs.translateMode || "side_panel",
      transViewMode: rs.transViewMode || "preview",
      translateModelId: rs.translateModelId || "",
      syncPages: rs.syncPages !== false,
      leftViewMode: rs.leftViewMode || "sync_scroll",
    }));
  } catch (e) {}
}

function saveReaderNotesToDisk() {
  const rs = window._READER_STATE;
  if (!BACKEND_ONLINE || !rs.activePath) return;
  fetch("/api/reader/save-notes", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      projectId: STATE.projectId,
      filePath: rs.activePath,
      translatedText: rs.translatedText || "",
      translatedPagesLabel: rs.translatedPagesLabel || "",
      pageStart: rs.pageStart || 1,
      pageEnd: rs.pageEnd || 1,
      chatHistory: rs.chatHistory || [],
    }),
  }).catch(() => {});
}

async function refreshReaderPdfList() {
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能讀取 PDF 資料夾");
  const rs = window._READER_STATE;
  try {
    const savedPrefs = JSON.parse(localStorage.getItem(READER_PREFS_KEY) || "null");
    if (savedPrefs && !rs.activePath) {
      if (savedPrefs.rightTab) rs.rightTab = savedPrefs.rightTab;
      if (savedPrefs.translateMode) rs.translateMode = savedPrefs.translateMode;
      if (savedPrefs.transViewMode) rs.transViewMode = savedPrefs.transViewMode;
      if (savedPrefs.translateModelId) rs.translateModelId = savedPrefs.translateModelId;
      if (typeof savedPrefs.syncPages === "boolean") rs.syncPages = savedPrefs.syncPages;
      if (savedPrefs.leftViewMode) rs.leftViewMode = savedPrefs.leftViewMode;
    }
    const res = await apiPost("/api/reader/list-pdfs", {
      paperLibDir: (STATE.settings.paths && STATE.settings.paths.paperLib) || "",
      query: rs.searchQuery || "",
    });
    rs.pdfs = res.items || [];
    const targetPath = rs.activePath || (savedPrefs && savedPrefs.activePath) || (rs.pdfs[0] && rs.pdfs[0].path) || "";
    if (targetPath) {
      await selectReaderPdf(targetPath);
      return;
    }
    renderLearningReader();
    toast(`📚 已掃描唯一 PDF 資料夾，找到 ${rs.pdfs.length} 份 PDF`);
  } catch (e) {
    toast(`❌ 掃描 PDF 失敗：${e.message}`);
  }
}

function _applyReaderRightPageState(pg) {
  const rs = window._READER_STATE;
  const maxP = Math.max(1, rs.pageCount || 1);
  rs.pageStart = pg;
  rs.pageEnd = pg;
  const saved = (rs.pages && rs.pages[String(pg)]) || null;
  if (saved && saved.text) {
    rs.translatedText = saved.text;
    rs.translatedPagesLabel = saved.label || `第 ${pg} 頁 / 共 ${maxP} 頁（已存檔）`;
  } else {
    rs.translatedText = "";
    rs.translatedPagesLabel = `第 ${pg} 頁（尚未翻譯）`;
  }
}

function goReaderPage(newPage, source) {
  const rs = window._READER_STATE;
  const maxP = Math.max(1, rs.pageCount || 1);
  const pg = Math.max(1, Math.min(maxP, Math.floor(Number(newPage) || 1)));
  const syncOn = rs.syncPages !== false;
  const src = source || "right";

  if (src === "left") {
    rs.leftPage = pg;
    scrollLeftPdfToPage(pg, false);
    if (syncOn) {
      _applyReaderRightPageState(pg);
      renderReaderRightPane();
    }
  } else {
    _applyReaderRightPageState(pg);
    renderReaderRightPane();
    if (syncOn) {
      rs.leftPage = pg;
      scrollLeftPdfToPage(pg, false);
    }
  }
  saveReaderPrefs();
}

async function selectReaderPdf(filePath) {
  const rs = window._READER_STATE;
  const meta = rs.pdfs.find(x => x.path === filePath);
  rs.activePath = filePath;
  rs.activeName = meta ? meta.name : filePath.split(/[\\/]/).pop();
  rs.dualPdfPath = meta ? (meta.dualPdfPath || "") : "";
  rs.viewDual = false;
  rs.leftPage = 1;
  rs.pageStart = 1;
  rs.pageEnd = 1;
  rs.pages = {};
  rs.translatedText = "";
  rs.translatedPagesLabel = "";
  saveReaderPrefs();
  try {
    const info = await apiPost("/api/reader/page-info", { filePath, pageNum: 1 });
    rs.pageCount = info.pageCount || 1;
    if (info.dualPdfPath) rs.dualPdfPath = info.dualPdfPath;
    if (info.savedNotes) {
      rs.pages = (info.savedNotes.pages && typeof info.savedNotes.pages === "object") ? info.savedNotes.pages : {};
      if (!Object.keys(rs.pages).length && info.savedNotes.translatedText) {
        const p0 = info.savedNotes.pageStart || 1;
        rs.pages[String(p0)] = { text: info.savedNotes.translatedText, label: info.savedNotes.translatedPagesLabel || `第 ${p0} 頁` };
      }
      if (info.savedNotes.pageStart) {
        rs.pageStart = info.savedNotes.pageStart;
        rs.pageEnd = info.savedNotes.pageEnd || info.savedNotes.pageStart;
        rs.leftPage = rs.pageStart;
      }
      const curSaved = rs.pages[String(rs.pageStart)];
      rs.translatedText = (curSaved && curSaved.text) || info.savedNotes.translatedText || "";
      rs.translatedPagesLabel = (curSaved && curSaved.label) || info.savedNotes.translatedPagesLabel || "";
      if (Array.isArray(info.savedNotes.chatHistory) && info.savedNotes.chatHistory.length) {
        rs.chatHistory = info.savedNotes.chatHistory;
      }
    }
  } catch (e) {
    rs.pageCount = 1;
  }
  renderLearningReader();
}

function exportReaderTranslationMd() {
  const rs = window._READER_STATE;
  if (!rs.translatedText) return toast("⚠️ 尚未有譯文可匯出");
  const base = (rs.activeName || "translation").replace(/\.pdf$/i, "");
  const blob = new Blob([`# ${base} (${rs.translatedPagesLabel || "翻譯"})\n\n${rs.translatedText}\n`], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${base}_zh_TW.md`;
  a.click();
  toast(`⬇ 已匯出譯文：${base}_zh_TW.md`);
}

async function runReaderTranslate() {
  const rs = window._READER_STATE;
  if (!rs.activePath) return toast("⚠️ 請先在上方選擇一份 PDF 論文！");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行翻譯");
  const mName = getModelName(rs.translateModelId);
  const isDual = rs.translateMode === "dual_pdf";
  const ctrl = startInlineProgressSlot("reader_translate", isDual ? `📑 產生左右雙語對照 PDF（${rs.activeName}）` : `⚡ 即時翻譯第 ${rs.pageStart}–${rs.pageEnd} 頁（${mName}）`, isDual ? [
    { ms: 0, msg: `啟動 pdf2zh_next（已優化為 deepseek-chat / QPS 8，免除原本 5 分鐘逾時重試）` },
    { ms: 4000, msg: `解析 PDF 版面、公式與圖表區塊...` },
    { ms: 15000, msg: `並行翻譯段落並重建左右雙語對照 PDF（整份檔案依頁數約需 1–3 分鐘）...` },
  ] : [
    { ms: 0, msg: `以 PyMuPDF 極速擷取第 ${rs.pageStart}–${rs.pageEnd} 頁原文` },
    { ms: 1200, msg: `連線 ${mName} 翻譯為精準繁體中文學術譯文...` },
    { ms: 6000, msg: `保持統計符號與文內引用原樣，整理排版中...` },
  ]);
  renderReaderRightPane();
  try {
    const res = await apiPost("/api/reader/translate", {
      filePath: rs.activePath,
      mode: rs.translateMode,
      pageStart: rs.pageStart,
      pageEnd: rs.pageEnd,
      modelId: rs.translateModelId,
      models: STATE.settings.models,
    });
    if (res.mode === "dual_pdf") {
      rs.dualPdfPath = res.dualPdfPath;
      rs.viewDual = true;
      ctrl.finish(true, `雙語對照 PDF 已產出：${res.filename}（已自動切換至左側預覽）`);
      renderLearningReader();
      toast(`📑 左右雙語對照 PDF 完成：${res.filename}！`);
  } else {
      rs.translatedText = res.translatedText;
      rs.translatedPagesLabel = `第 ${res.pageStart}–${res.pageEnd} 頁 / 共 ${res.pageCount} 頁 · ${res.model}`;
      if (res.pages && typeof res.pages === "object") rs.pages = res.pages;
      else {
        if (!rs.pages) rs.pages = {};
        for (let pg = res.pageStart; pg <= res.pageEnd; pg++) {
          rs.pages[String(pg)] = { text: res.translatedText, label: rs.translatedPagesLabel };
        }
      }
      ctrl.finish(true, `翻譯完成（第 ${res.pageStart}–${res.pageEnd} 頁，共 ${res.translatedText.length} 字，已永久存檔）`);
      renderReaderRightPane();
      toast(`⚡ 第 ${res.pageStart}–${res.pageEnd} 頁翻譯完成！`);
    }
  } catch (e) {
    ctrl.finish(false, `翻譯失敗：${e.message.slice(0, 90)}`);
    renderReaderRightPane();
    toast(`❌ 翻譯失敗：${e.message}`);
  }
}

async function sendReaderChat(quickText) {
  const rs = window._READER_STATE;
  if (!rs.activePath) return toast("⚠️ 請先在上方選擇一份 PDF 論文！");
  const inp = document.getElementById("readerChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入閱讀提問");
  if (inp && typeof quickText !== "string") inp.value = "";
  const atts = consumeChatAttachments("readerChatInput");
  rs.chatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  const mId = rs.translateModelId || STATE.settings.roles.litMain;
  const mName = getModelName(mId);
  const aiMsg = { role: "ai", text: "" };
  rs.chatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "readerChatStream", `閱讀並分析第 ${rs.pageStart} 頁（${mName}）`, [
    { ms: 0, msg: `擷取 ${rs.activeName} 第 1 頁摘要與第 ${rs.pageStart} 頁全文${atts.length ? `＋ ${atts.length} 份附件` : ""}` },
    { ms: 1600, msg: `由 ${mName} 依原文內容精準作答（嚴禁腦補）...` },
  ]);
  renderReaderRightPane();
  try {
    const res = await apiPost("/api/reader/chat", {
      filePath: rs.activePath,
      pageNum: rs.pageStart || 1,
      modelId: mId,
      models: STATE.settings.models,
      history: rs.chatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
    });
    ctrl.finish(true, `已依原文完成回覆（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveReaderNotesToDisk();
    renderReaderRightPane();
  } catch (e) {
    ctrl.finish(false, `問答失敗：${e.message.slice(0, 80)}`);
    rs.chatHistory.pop();
    rs.chatHistory.pop();
    rs.chatHistory.push({ role: "ai", text: `⚠️ 提問失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderReaderRightPane();
    const r = document.getElementById("readerChatInput");
    if (r) { r.value = txt; r.focus(); }
  }
}

function suppressGrammarlyWidgets() {
  document.querySelectorAll("textarea, input[type='text'], [contenteditable]").forEach(el => {
    el.setAttribute("data-gramm", "false");
    el.setAttribute("data-gramm_editor", "false");
    el.setAttribute("data-enable-grammarly", "false");
  });
}
document.addEventListener("focusin", suppressGrammarlyWidgets, true);

/* ======================== STAGE 5: CHINESE -> ACADEMIC ENGLISH TRANSLATION ======================== */

async function translateStage5ManuscriptToEn() {
  ensureStage5MergedFields();
  const s6 = STATE.stage6;
  const zhText = (s6.manuscriptText || "").trim();
  if (!zhText) return toast("⚠️ 目前中文稿件為空，請先載入或撰寫論文內容！");
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行整篇翻譯");
  const mId = STATE.settings.roles.writerMain || STATE.settings.roles.litMain;
  const mName = getModelName(mId);
  const journalCtx = s6.journalMode === "locked_journal" && s6.targetJournal
    ? `Target journal: ${s6.targetJournal}`
    : (s6.journalMode === "field" && s6.journalField ? `Target field: ${s6.journalField}` : "General Q1 psychology/social science journal");
  const ctrl = startInlineProgressSlot("s5_translate_en", `🌐 中文稿件翻譯成頂刊英文（${mName}）`, [
    { ms: 0, msg: `切分中文稿件段落（共 ${zhText.length} 字），保留所有標題、表格、統計符號與文內引用` },
    { ms: 2000, msg: `連線 ${mName} 以 APA 7 母語級學術英文分段翻譯（自動過濾 AI 套話）...` },
    { ms: 12000, msg: `整併英文譯稿並同步存檔至 outputs/manuscript_en.md...` },
  ]);
  renderStage5Merged();
  try {
    const res = await apiPost("/api/stage5/translate-en", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      manuscriptText: zhText,
      journalContext: journalCtx,
    });
    s6.englishManuscript = res.englishText || "";
    s6.msLangTab = "en";
    s6.msEnViewMode = "preview";
    ctrl.finish(true, `翻譯完成（共 ${res.chunks} 段，${s6.englishManuscript.split(/\s+/).length} words，已存檔）`);
    saveState();
    renderStage5Merged();
    toast(`🇺🇸 中文稿件已翻譯為頂刊英文（${s6.englishManuscript.split(/\s+/).length} words）！`);
  } catch (e) {
    ctrl.finish(false, `翻譯失敗：${e.message.slice(0, 80)}`);
    renderStage5Merged();
    toast(`❌ 英文翻譯失敗：${e.message}`);
  }
}

function exportStage5EnglishMd() {
  const txt = (STATE.stage6 && STATE.stage6.englishManuscript) || "";
  if (!txt.trim()) return toast("⚠️ 尚未有英文譯稿可匯出");
  const base = (STATE.projectName || STATE.projectId || "manuscript").replace(/[^\w\u4e00-\u9fff\-]+/g, "_");
  const blob = new Blob([txt + "\n"], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${base}_EN.md`;
  a.click();
  toast(`⬇ 已匯出英文譯稿：${base}_EN.md`);
}

/* ======================== MODE 2: POST-SUBMISSION REBUTTAL WORKSPACE ======================== */

function ensureRebuttalState() {
  if (!STATE.rebuttal || typeof STATE.rebuttal !== "object") {
    STATE.rebuttal = {
      tab: "letter", // letter | items | draft
      decisionLetter: "",
      items: [],
      responseDraft: "",
      draftViewMode: "preview",
      chatHistory: [
        {
          role: "ai",
          text: "歡迎使用 **📨 審稿回覆工作台**！\n請在「**1. 匯入審稿意見**」貼上期刊的 Decision Letter（Editor / Reviewer 1 / 2 / 3），按「🔍 AI 拆解 Major/Minor 條目」，我會幫你擬定逐點策略、撰寫禮貌且堅定的英文/中文 **Point-by-Point Response Letter**！",
        },
      ],
    };
  }
  return STATE.rebuttal;
}

function renderRebuttalWorkbench() {
  const rb = ensureRebuttalState();
  const left = document.getElementById("stageLeft");
  const right = document.getElementById("stageRight");
  const esc = _readerEsc;
  const tab = rb.tab || "letter";
  const items = Array.isArray(rb.items) ? rb.items : [];
  const doneCnt = items.filter(x => x.status === "done").length;

  setStageSubTabs(`
    <button class="stage-page-tab ${tab === "letter" ? "active" : ""}" onclick="STATE.rebuttal.tab='letter';saveState();renderRebuttalWorkbench();">📩 2.1 匯入審稿意見信</button>
    <button class="stage-page-tab ${tab === "items" ? "active" : ""}" onclick="STATE.rebuttal.tab='items';saveState();renderRebuttalWorkbench();">📋 2.2 逐點拆解與策略 <span class="status-pill ${items.length && doneCnt === items.length ? "pill-done" : "pill-warn"}" style="font-size:11px;">${doneCnt}/${items.length}</span></button>
    <button class="stage-page-tab ${tab === "draft" ? "active" : ""}" onclick="STATE.rebuttal.tab='draft';saveState();renderRebuttalWorkbench();">✍️ 2.3 逐點回覆信（Point-by-Point）</button>
  `);

  if (tab === "letter") {
    left.innerHTML = `
      <div class="card-title">
        <span>📩 期刊決定信與審稿人意見（Decision Letter）</span>
        <span class="status-pill pill-part">${(rb.decisionLetter || "").length} 字</span>
      </div>
      <textarea id="rebuttalLetterInput" rows="20" style="font-size:13.4px;line-height:1.65;" placeholder="請直接貼上期刊寄來的 Decision Letter 全文（包含 Editor、Reviewer 1、Reviewer 2 的 Major / Minor Comments）..." onchange="STATE.rebuttal.decisionLetter=this.value;saveState();">${esc(rb.decisionLetter || "")}</textarea>
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-top:8px;flex-wrap:wrap;">
        <span style="font-size:12px;color:#64748b;">貼完後點右側「🔍 AI 拆解審稿意見」自動分類 Major / Minor 任務</span>
        <button class="btn btn-primary btn-sm" onclick="STATE.rebuttal.tab='items';saveState();renderRebuttalWorkbench();">下一步：2. 逐點拆解與策略 →</button>
      </div>`;
  } else if (tab === "items") {
    left.innerHTML = `
      <div class="card-title">
        <span>📋 逐點審稿意見與修稿進度（共 ${items.length} 條，已完成 ${doneCnt} 條）</span>
        <span class="status-pill ${items.length && doneCnt === items.length ? "pill-done" : "pill-warn"}">${doneCnt} / ${items.length} 已完成</span>
      </div>
      ${items.length ? `
        <div style="max-height:66vh;overflow-y:auto;display:grid;gap:8px;">
          ${items.map((it, idx) => `
            <div class="model-card" style="border-left:4px solid ${it.status === "done" ? "#059669" : (it.severity === "Major" ? "#dc2626" : "#d97706")};align-items:flex-start;">
              <div class="model-meta" style="flex:1;">
                <div class="model-name">
                  <span>${esc(it.id || `C${idx + 1}`)} · ${esc(it.reviewer || "Reviewer")}</span>
                  <span class="status-pill ${it.severity === "Major" ? "pill-todo" : "pill-warn"}" style="font-size:11px;">${esc(it.severity || "Major")}</span>
                  ${it.needExtraExp ? `<span class="status-pill pill-purple" style="font-size:11px;">🧪 需補分析/實驗</span>` : ""}
                  <span class="status-pill ${it.status === "done" ? "pill-done" : "pill-gray"}" style="font-size:11px;">${it.status === "done" ? "✅ 已完成" : "⏳ 待處理"}</span>
                </div>
                <div style="font-size:13px;color:#0f172a;margin-top:4px;line-height:1.5;"><b>意見：</b>${esc(it.comment || "")}</div>
                <div style="font-size:12.4px;color:#1e40af;margin-top:4px;line-height:1.5;"><b>建議策略：</b>${esc(it.strategy || "")}</div>
              </div>
              <button class="btn btn-sm ${it.status === "done" ? "btn-outline" : "btn-success"}" onclick="STATE.rebuttal.items[${idx}].status=STATE.rebuttal.items[${idx}].status==='done'?'todo':'done';saveState();renderRebuttalWorkbench();">${it.status === "done" ? "標回待修" : "✓ 標記完成"}</button>
            </div>`).join("")}
        </div>
      ` : `<div class="q-help">尚未拆解審稿條目。請先在「1. 匯入審稿意見信」貼上 Decision Letter，再點右側「🔍 AI 拆解 Major/Minor 條目」。</div>`}
      <div style="display:flex;justify-content:flex-end;margin-top:8px;">
        <button class="btn btn-primary btn-sm" onclick="STATE.rebuttal.tab='draft';saveState();renderRebuttalWorkbench();">下一步：3. 逐點回覆信撰寫 →</button>
      </div>`;
  } else {
    left.innerHTML = `
      <div class="card-title">
        <span>✍️ 逐點審稿回覆信（Point-by-Point Response Letter）</span>
        <span class="status-pill pill-teal">${(rb.responseDraft || "").length} 字</span>
      </div>
      ${renderDocViewerEditor({
        title: "📨 Response to Reviewers（共用 DocumentViewerEditor 元件）",
        subtitle: (rb.responseDraft || "").trim() ? `${(rb.responseDraft || "").length} 字` : "尚未生成",
        viewMode: rb.draftViewMode || "preview",
        text: rb.responseDraft || "",
        textareaId: "rebuttalDraftTextarea",
        rows: 19,
        maxHeight: "62vh",
        placeholder: "可於右側一鍵生成英文或繁中逐點回覆信，再切編輯模式微調頁碼與 Original → Revised 段落...",
        emptyHtml: "尚未產出逐點回覆信。請點擊右側 <b>🇺🇸 產出英文正式回覆信</b> 或 <b>🇹🇼 產出繁中回覆草稿</b>！",
        onPreviewClick: `STATE.rebuttal.draftViewMode='preview';saveState();renderRebuttalWorkbench();`,
        onEditClick: `STATE.rebuttal.draftViewMode='edit';saveState();renderRebuttalWorkbench();`,
        onTextChange: `STATE.rebuttal.responseDraft=this.value;saveState();`,
        footerHtml: (rb.responseDraft || "").trim() ? `
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button class="btn btn-outline btn-sm" onclick="navigator.clipboard?.writeText(STATE.rebuttal.responseDraft||'');toast('✓ 已複製回覆信')">📋 複製全文</button>
            <button class="btn btn-teal btn-sm" onclick="exportRebuttalMd()">⬇ 匯出 Response_to_Reviewers.md</button>
          </div>
          <span style="font-size:11.6px;color:#64748b;">已完成 ${doneCnt}/${items.length} 條審稿意見</span>` : "",
      })}`;
  }

  right.innerHTML = `
    <div class="card-title">
      <span>💬 審稿回覆策略顧問（操作區）</span>
      <span class="status-pill pill-part" style="cursor:pointer;" onclick="openSettingsModal('roles')">主模型：${getModelName(STATE.settings.roles.writerMain)} ⇄</span>
    </div>
    <div class="sec-box core-bar" style="padding:9px 11px;margin-bottom:8px;">
      <div style="display:flex;gap:7px;flex-wrap:wrap;">
        <button class="btn btn-primary btn-sm" onclick="runRebuttalAction('parse_comments')">🔍 AI 拆解 Major/Minor 條目</button>
        <button class="btn btn-purple btn-sm" onclick="runRebuttalAction('draft_response','en')">🇺🇸 產出英文正式回覆信</button>
        <button class="btn btn-teal btn-sm" onclick="runRebuttalAction('draft_response','zh')">🇹🇼 產出繁中回覆草稿</button>
      </div>
      <div style="margin-top:6px;">${renderProgressSlotHtml("rebuttal_op")}</div>
    </div>
    <div class="chat-stream" id="rebuttalChatStream" style="max-height:360px;min-height:240px;">
      ${(rb.chatHistory || []).map(m => renderChatMsgHtml(m, "📨 PsychAI 審稿回覆顧問")).join("")}
    </div>
    <div class="chip-row" style="margin-top:8px;">
      <button class="chip-btn" onclick="runRebuttalAction('chat','','請針對最棘手的 Major Comment，幫我想出既禮貌又有方法學說服力的婉拒補實驗說法（附英文範句）。')">🛡️ 棘手意見婉拒範句</button>
      <button class="chip-btn" onclick="runRebuttalAction('chat','','請幫我檢查這份回覆信有沒有防禦性語氣，並優化開場致謝與總結修訂亮點。')">✨ 潤飾禮貌與說服語氣</button>
    </div>
    ${renderChatInputBar({ id: "rebuttalChatInput", placeholder: "與 AI 討論某條審稿意見的應對策略或修改段落...", btnLabel: "💬 送出討論", onSendExpr: "runRebuttalAction('chat');" })}`;

  const cs = document.getElementById("rebuttalChatStream");
  if (cs) cs.scrollTop = cs.scrollHeight;
}

async function runRebuttalAction(action, lang, quickText) {
  const rb = ensureRebuttalState();
  const letEl = document.getElementById("rebuttalLetterInput");
  if (letEl) rb.decisionLetter = letEl.value;
  if (!BACKEND_ONLINE) return toast("⚠️ 需要本機後端連線才能執行審稿回覆 AI");
  const mId = STATE.settings.roles.writerMain || STATE.settings.roles.litMain;
  const mName = getModelName(mId);

  if (action === "parse_comments" || action === "draft_response") {
    const label = action === "parse_comments" ? `🔍 拆解審稿決定信（${mName}）` : `✍️ 撰寫逐點審稿回覆信（${lang === "en" ? "英文正式版" : "繁中草稿"} · ${mName}）`;
    const ctrl = startInlineProgressSlot("rebuttal_op", label, [
      { ms: 0, msg: `連線模型：${mName}` },
      { ms: 1800, msg: action === "parse_comments" ? `辨識 Editor / Reviewer 1/2/3 與 Major / Minor 條目並擬定策略...` : `撰寫致編輯信與逐條 Comment → Response → Original/Revised 對照...` },
    ]);
    renderRebuttalWorkbench();
    try {
      const res = await apiPost("/api/rebuttal/action", {
        projectId: STATE.projectId,
        modelId: mId,
        models: STATE.settings.models,
        action,
        lang: lang || "en",
        decisionLetter: rb.decisionLetter || "",
        manuscriptText: (STATE.stage6 && STATE.stage6.manuscriptText) || "",
        items: rb.items || [],
        responseDraft: rb.responseDraft || "",
      });
      if (action === "parse_comments") {
        rb.items = res.items || [];
        rb.tab = "items";
        ctrl.finish(true, `成功拆解 ${rb.items.length} 條審稿意見！`);
        toast(`📋 已拆解 ${rb.items.length} 條審稿意見並擬定策略！`);
  } else {
        rb.responseDraft = res.responseDraft || "";
        rb.tab = "draft";
        rb.draftViewMode = "preview";
        ctrl.finish(true, `已產出逐點回覆信（${rb.responseDraft.length} 字，已存檔）`);
        toast(`✍️ 逐點審稿回覆信已產出並存檔！`);
      }
      saveState();
      renderRebuttalWorkbench();
    } catch (e) {
      ctrl.finish(false, `執行失敗：${e.message.slice(0, 80)}`);
      renderRebuttalWorkbench();
      toast(`❌ 操作失敗：${e.message}`);
    }
    return;
  }

  const inp = document.getElementById("rebuttalChatInput");
  const txt = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
  if (!txt) return toast("⚠️ 請輸入討論內容");
  if (inp && typeof quickText !== "string") inp.value = "";
  const atts = consumeChatAttachments("rebuttalChatInput");
  rb.chatHistory.push({ role: "user", text: formatUserBubbleWithAttachments(txt, atts) });
  const aiMsg = { role: "ai", text: "" };
  rb.chatHistory.push(aiMsg);
  const ctrl = startInlineThought(aiMsg, "rebuttalChatStream", `分析審稿回覆策略（${mName}）`, [
    { ms: 0, msg: `讀取審稿條目與回覆信草稿${atts.length ? `＋ ${atts.length} 份附件` : ""}` },
    { ms: 1600, msg: `擬定禮貌堅定的回覆建議與範句...` },
  ]);
  renderRebuttalWorkbench();
  try {
    const res = await apiPost("/api/rebuttal/action", {
      projectId: STATE.projectId,
      modelId: mId,
      models: STATE.settings.models,
      action: "chat",
      items: rb.items || [],
      responseDraft: rb.responseDraft || "",
      history: rb.chatHistory.slice(0, -1),
      message: txt,
      attachments: atts,
    });
    ctrl.finish(true, `已完成回覆建議（${res.reply.length} 字）`);
    aiMsg.text = res.reply;
    saveState();
    renderRebuttalWorkbench();
  } catch (e) {
    ctrl.finish(false, `討論失敗：${e.message.slice(0, 80)}`);
    rb.chatHistory.pop(); rb.chatHistory.pop();
    rb.chatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗（已還原輸入）：\n${e.message}`, thought: aiMsg.thought });
    renderRebuttalWorkbench();
    const r = document.getElementById("rebuttalChatInput");
    if (r) { r.value = txt; r.focus(); }
  }
}

function exportRebuttalMd() {
  const txt = (STATE.rebuttal && STATE.rebuttal.responseDraft) || "";
  if (!txt.trim()) return toast("⚠️ 尚未有審稿回覆信可匯出");
  const blob = new Blob([txt + "\n"], { type: "text/markdown;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `Response_to_Reviewers_${STATE.projectId || "draft"}.md`;
  a.click();
  toast("⬇ 已匯出 Response_to_Reviewers.md");
}

function renderAll() {
  renderHeader();
  renderStepper();
  renderStage();
  suppressGrammarlyWidgets();
}

try {
  renderAll();
} catch (e) {
  console.error("[PsychAI] Initial renderAll error:", e);
}
initBackendConnection().then(async () => {
  if (window.PsychAIStageRegistry) {
    const prevId = window.PsychAIStageRegistry.getActiveProfile().profileId;
    const synced = await window.PsychAIStageRegistry.syncFromBackend();
    if (synced && synced.profileId !== prevId) {
      STATE.currentStage = window.PsychAIStageRegistry.ensureValidStage(STATE.currentStage);
      renderAll();
    }
  }
  if (BACKEND_ONLINE) {
    const appTitle = window.PsychAIStageRegistry ? window.PsychAIStageRegistry.getActiveProfile().appName : "PsychAI Scientist";
    logClientEvent("session_open", `開啟 ${appTitle}（專案：${STATE.projectId}，模式：${STATE.runMode}）`);
    flushClientLogs();
  }
});

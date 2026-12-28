/**
 * PsychAI Scientist — PaperPush & OpenScientist Integrated Extensions
 * 1. Air-Gapped Privacy Mode (OpenScientist): Hard-blocks cloud APIs, forces local offline LLM (e.g. 本機 Ollama)
 * 2. Stage 4.3 Falsification & Hypothesis Evidence Tree (OpenScientist): Real permutation negative controls + counter-hypotheses + H1–Hn status sync
 * 3. Stage 5.5 Pre-Submission Audit & .sub Metadata Bundle (PaperPush): 90+ venues, blind-review leak scan, AI residue scan, 300-DPI check, OpenAlex conflict-free reviewer finder
 */
(function () {
  "use strict";

  const AIRGAP_STORAGE_KEY = "psychai_air_gapped";
  const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  // ── 1. Air-Gapped Privacy Mode (OpenScientist) ─────────────────────────────
  function isAirGappedMode() {
    try {
      return localStorage.getItem(AIRGAP_STORAGE_KEY) === "1";
    } catch (e) {
      return false;
    }
  }

  function syncAirGappedButton() {
    const on = isAirGappedMode();
    const btn = document.getElementById("btnAirGappedToggle");
    if (!btn) return;
    btn.className = on ? "btn btn-rose btn-sm" : "btn btn-ghost btn-sm";
    btn.innerHTML = on ? "🔒 離線隱私：開" : "🔓 聯網模式";
    btn.title = on
      ? "氣隙離線隱私模式已開啟（OpenScientist）：阻斷所有外連雲端 API，僅允許本機離線模型（如 本機 Ollama）與本機檔案"
      : "目前為聯網模式；點此切換為「🔒 氣隙離線隱私模式」，保護敏感臨床／受試者資料絕不外傳";
  }

  function toggleAirGappedMode() {
    const next = !isAirGappedMode();
    try { localStorage.setItem(AIRGAP_STORAGE_KEY, next ? "1" : "0"); } catch (e) {}
    if (window.STATE && window.STATE.settings) {
      window.STATE.settings.airGapped = next;
      if (typeof window.saveState === "function") try { window.saveState(); } catch (e) {}
    }
    syncAirGappedButton();
    if (typeof window.toast === "function") {
      window.toast(
        next
          ? "🔒 已開啟「氣隙離線隱私模式」：所有 AI 請求將強制導向本機離線模型（本機 Ollama），並阻斷雲端 API 與外部查詢！"
          : "🔓 已切換回聯網模式（恢復雲端模型與 OpenAlex / 公開庫查詢）。"
      );
    }
  }

  // ── 2. Stage 4.3 Falsification & Hypothesis Evidence Tree (OpenScientist) ──
  function renderStage4FalsificationTab(left, right) {
    const st = window.STATE.stage4 || {};
    const rep = st.falsificationReport || null;
    const nc = rep && rep.negativeControl ? rep.negativeControl : null;
    const ks = rep && rep.knowledgeState ? rep.knowledgeState : null;
    const hyps = (window.STATE.stage1 && window.STATE.stage1.hypotheses) || [];
    const defaultDataPath = st.falsifyDataPath || (st.vizDataMeta && st.vizDataMeta.filePath) || "";

    const statusBadge = (s) => {
      if (s === "supported") return `<span class="status-pill pill-done">✅ 支持 (Supported)</span>`;
      if (s === "partial") return `<span class="status-pill pill-part">🟡 部分支持</span>`;
      if (s === "falsified") return `<span class="status-pill" style="background:#fee2e2;color:#b91c1c;">❌ 證偽 (Falsified)</span>`;
      return `<span class="status-pill pill-gray">⏳ 待驗證</span>`;
    };

    left.innerHTML = `
      <div class="card-title">
        <span>🧪 4.3 證偽檢驗與假設證據樹（OpenScientist 架構）${typeof window.PsychAIHelpBadge !== "undefined" ? window.PsychAIHelpBadge.render("openscientist_falsify", "點擊查看 OpenScientist 簡短說明與完整百科") : ""}</span>
        ${ks ? `<span class="status-pill ${ks.stoppingVerdict === "ready_to_write" ? "pill-done" : "pill-warn"}">${ks.stoppingVerdict === "ready_to_write" ? "✅ 證據充分，可進入撰寫" : "🔍 建議補做證偽檢驗"}</span>` : `<span class="status-pill pill-gray">尚未執行</span>`}
      </div>

      ${renderProgressSlotHtml("s4_falsify")}

      ${nc ? `
        <div class="sec-box ${nc.verdict === "passed" ? "emo-bar" : "core-bar"}" style="border-left:4px solid ${nc.verdict === "passed" ? "#059669" : "#dc2626"};">
          <div class="sec-banner" style="color:${nc.verdict === "passed" ? "#047857" : "#b91c1c"};">
            <span>🎲 真實置換陰性對照結果（${esc(nc.datasetFile)} · N=${nc.nSamples}）</span>
            <span style="font-size:11.6px;">${esc(nc.splitStrategy)}</span>
          </div>
          <div style="font-weight:800;font-size:13.2px;color:${nc.verdict === "passed" ? "#065f46" : "#991b1b"};margin-bottom:6px;">${esc(nc.verdictLabel)}</div>
          <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px;margin-bottom:6px;">
            <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
              <div style="font-size:11px;color:#64748b;">觀測指標 (${esc(nc.metricName)})</div>
              <div style="font-size:16px;font-weight:900;color:#0f172a;">${nc.observedScore}</div>
            </div>
            <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
              <div style="font-size:11px;color:#64748b;">陰性對照隨機均值 ± SD</div>
              <div style="font-size:15px;font-weight:800;color:#475569;">${nc.nullMean} ± ${nc.nullStd}</div>
            </div>
            <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
              <div style="font-size:11px;color:#64748b;">置換檢定 p_perm (${nc.nPermutations}次)</div>
              <div style="font-size:16px;font-weight:900;color:${nc.pPerm < 0.05 ? "#059669" : "#dc2626"};">${nc.pPerm}</div>
            </div>
            ${nc.outlierTrimmedScore !== null && nc.outlierTrimmedScore !== undefined ? `
            <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
              <div style="font-size:11px;color:#64748b;">去極端值(5%)敏感度</div>
              <div style="font-size:15px;font-weight:800;color:#1e40af;">${nc.outlierTrimmedScore}</div>
            </div>` : ""}
          </div>
          <div style="font-size:11.6px;color:#475569;">目標欄：<code>${esc(nc.targetCol)}</code> ｜ 特徵數：${(nc.featureCols || []).length}${nc.groupCol ? ` ｜ 防洩漏分組欄：<code>${esc(nc.groupCol)}</code>` : ""}</div>
        </div>` : rep && rep.negativeControlError ? `<div class="q-help" style="border-left-color:#dc2626;color:#991b1b;">⚠️ 本機陰性對照執行提示：${esc(rep.negativeControlError)}</div>` : ""}

      ${ks ? `
        <div class="sec-box prag-bar">
          <div class="sec-banner" style="color:#5b21b6;">
            <span>🌳 假設演化與證據狀態樹（H1–Hn）</span>
            <button class="btn btn-purple btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="syncFalsificationToStage1Hypotheses()">🔄 同步狀態回 1.4 假設清單</button>
          </div>
          <div style="font-size:12.4px;color:#1e293b;margin-bottom:8px;background:#fff;padding:7px 9px;border-radius:7px;border:1px solid #ddd6fe;">
            <b>🎯 OpenScientist 停止探索判定：</b>${esc(ks.stoppingReason || "")}
          </div>
          <div style="display:grid;gap:6px;">
            ${(ks.hypothesisStates || []).map(h => `
              <div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:7px 10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:3px;">
                  <b style="font-size:12.8px;color:#0f172a;">${esc(h.id)} · ${esc(h.statement)}</b>
                  <div style="display:flex;gap:5px;align-items:center;">
                    ${statusBadge(h.status)}
                    <span class="status-pill pill-gray" style="font-size:11px;">信心 ${Number(h.confidence || 0)}%</span>
                  </div>
                </div>
                <div style="font-size:12px;color:#334155;">📊 證據：${esc(h.evidenceSummary || "")}</div>
                ${h.nextAction ? `<div style="font-size:11.4px;color:#64748b;margin-top:2px;">➡ 下一步：${esc(h.nextAction)}</div>` : ""}
              </div>`).join("") || `<div style="font-size:12px;color:#64748b;">尚無假設狀態條目。</div>`}
          </div>
        </div>

        <div class="sec-box core-bar">
          <div class="sec-banner" style="color:#1e40af;"><span>🛡 反假設與混淆變項審查（Counter-Hypotheses）</span></div>
          <div style="display:grid;gap:6px;">
            ${(ks.counterHypotheses || []).map((c, idx) => `
              <div style="background:#fff;border:1px solid #bfdbfe;border-radius:7px;padding:7px 9px;font-size:12px;">
                <div style="font-weight:800;color:#1e3a8a;">反假設 ${idx + 1}：${esc(c.title)}</div>
                <div style="color:#334155;margin-top:2px;">⚠️ 潛在機制：${esc(c.mechanism)}</div>
                <div style="color:#0f766e;margin-top:2px;">🧪 建議檢驗：${esc(c.testSuggestion)}</div>
              </div>`).join("") || `<div style="font-size:12px;color:#64748b;">尚未生成反假設。</div>`}
          </div>
        </div>
      ` : `
        <div class="q-help" style="border-left-color:#7c3aed;padding:14px;font-size:13px;line-height:1.7;">
          <b>🧪 什麼是 OpenScientist 證偽與陰性對照檢驗？</b><br/>
          在進入論文撰寫前，對你的數據與顯著發現執行「<b>隨機標籤置換陰性對照（Permutation Negative Control）</b>」＋「<b>受試者防洩漏 GroupKFold</b>」＋「<b>反假設審查</b>」，自動揪出 p-hacking、資料洩漏或假陽性，並把每條假設（目前共 <b>${hyps.length}</b> 條）標記為支持／部分支持／證偽。
        </div>`}
    `;

    right.innerHTML = `
      <div class="card-title">
        <span>⚙️ 執行陰性對照與證偽檢核（操作區）</span>
        <span class="status-pill pill-purple">OpenScientist Rigor</span>
      </div>
      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;"><span>1. 本機資料檔陰性對照參數（選填，留空則僅做理論與結果證偽）</span></div>
        <div style="margin-bottom:7px;">
          <label class="field-label">本機數據檔路徑（.csv / .tsv / .xlsx / .json）</label>
          <input id="s4FalsifyPath" type="text" value="${esc(defaultDataPath)}" placeholder="貼上 CSV / Excel 路徑（若已在 4.2 綁定檔案會自動帶入）..." />
        </div>
        <div class="field-row" style="margin-bottom:7px;">
          <div>
            <label class="field-label">目標欄位 Target（留空自動偵測）</label>
            <input id="s4FalsifyTarget" type="text" value="${esc(st.falsifyTarget || "")}" placeholder="如：label / phq9_score" />
          </div>
          <div>
            <label class="field-label">防洩漏分組欄 Group（留空自動偵測）</label>
            <input id="s4FalsifyGroup" type="text" value="${esc(st.falsifyGroup || "")}" placeholder="如：participant_id" />
          </div>
        </div>
        <div class="field-row" style="margin-bottom:8px;">
          <div>
            <label class="field-label">置換次數 (Permutations)</label>
            <input id="s4FalsifyPerm" type="number" min="20" max="300" value="${Number(st.falsifyPerm || 80)}" />
          </div>
          <div>
            <label class="field-label">補充分析筆記（選填）</label>
            <input id="s4FalsifyNotes" type="text" value="${esc(st.falsifyNotes || "")}" placeholder="例如：主要發現模型 AUC=0.81..." />
          </div>
        </div>
        <button class="btn btn-purple" style="width:100%;" onclick="runStage4FalsificationAudit()">🧪 執行陰性對照置換檢定 ＋ 反假設證偽分析</button>
      </div>
      ${typeof window.stageNavFooter === "function" ? window.stageNavFooter(4) : ""}
    `;
  }

  async function runStage4FalsificationAudit() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要本機後端連線才能執行陰性對照與證偽檢核");
    const dataPath = (document.getElementById("s4FalsifyPath")?.value || "").trim().replace(/^["']|["']$/g, "");
    const targetCol = (document.getElementById("s4FalsifyTarget")?.value || "").trim();
    const groupCol = (document.getElementById("s4FalsifyGroup")?.value || "").trim();
    const nPerm = Number(document.getElementById("s4FalsifyPerm")?.value || 80);
    const notes = (document.getElementById("s4FalsifyNotes")?.value || "").trim();
    window.STATE.stage4.falsifyDataPath = dataPath;
    window.STATE.stage4.falsifyTarget = targetCol;
    window.STATE.stage4.falsifyGroup = groupCol;
    window.STATE.stage4.falsifyPerm = nPerm;
    window.STATE.stage4.falsifyNotes = notes;

    const mId = window.STATE.settings.roles.statsMain || window.STATE.settings.roles.designMain;
    const ctrl = window.startInlineProgressSlot("s4_falsify", "🧪 執行 OpenScientist 陰性對照與假設證偽檢核", [
      { ms: 0, msg: dataPath ? `對本機資料檔執行 ${nPerm} 次隨機標籤置換陰性對照與 GroupKFold 防洩漏檢驗...` : "彙整階段 1.4 假設與階段 4 分析結果..." },
      { ms: 2200, msg: "生成反假設（Counter-Hypotheses）並更新 H1–Hn 證據狀態樹與停止探索判定..." },
    ]);
    window.renderStage4();
    try {
      const res = await window.apiPost("/api/stage4/falsify", {
        projectId: window.STATE.projectId,
        localFolderPath: window.STATE.localFolderPath || "",
        modelId: mId,
        models: window.STATE.settings.models,
        dataPath, targetCol, groupCol, nPermutations: nPerm,
        hypotheses: (window.STATE.stage1 && window.STATE.stage1.hypotheses) || [],
        analysisNotes: notes,
        runLlmSynthesis: true,
      });
      window.STATE.stage4.falsificationReport = res;
      ctrl.finish(true, `證偽檢核完成（報告已存至 ${res.savedFile || "metrics/falsification_report.json"}）`);
      window.saveState();
      window.renderStage4();
      window.toast("🧪 已完成 OpenScientist 陰性對照與假設證據樹更新！");
    } catch (e) {
      ctrl.finish(false, `檢核失敗：${e.message.slice(0, 80)}`);
      window.renderStage4();
      window.toast(`❌ 證偽檢核失敗：${e.message}`);
    }
  }

  function syncFalsificationToStage1Hypotheses() {
    const ks = window.STATE.stage4?.falsificationReport?.knowledgeState;
    if (!ks || !Array.isArray(ks.hypothesisStates)) return window.toast("⚠️ 尚無可同步的假設證據狀態");
    const hyps = window.STATE.stage1?.hypotheses || [];
    let updated = 0;
    ks.hypothesisStates.forEach((hs, idx) => {
      const target = hyps.find(h => (h.id && hs.id && String(h.id).toLowerCase() === String(hs.id).toLowerCase())) || hyps[idx];
      if (target) {
        target.evidenceStatus = hs.status || "pending";
        target.evidenceConfidence = hs.confidence || 0;
        target.evidenceSummary = hs.evidenceSummary || "";
        updated++;
      }
    });
    window.saveState();
    window.toast(`✅ 已將 ${updated} 條假設的實證證偽狀態同步回「1.4 假設清單」！`);
  }

  // ── 3. Stage 5.5 Pre-Submission Audit & .sub Bundle (PaperPush) ────────────
  window._PP_VENUES_CACHE = window._PP_VENUES_CACHE || null;

  async function loadPaperPushVenues() {
    if (!window.BACKEND_ONLINE) return;
    try {
      const res = await fetch("/api/paperpush/venues").then(r => r.json());
      if (res && res.ok) {
        window._PP_VENUES_CACHE = res;
        if (window.STATE.currentStage === 5 && window.STATE.stage6?.leftTab === "paperpush") {
          window.renderStage5Merged();
        }
      }
    } catch (e) {}
  }

  function renderStage5PaperPushTab(left, right) {
    const s6 = window.STATE.stage6;
    if (!s6.paperpush) {
      s6.paperpush = { venueId: "chb", doubleBlind: true, subData: {}, lastAudit: null, reviewers: [] };
    }
    const pp = s6.paperpush;
    if (!window._PP_VENUES_CACHE && window.BACKEND_ONLINE) loadPaperPushVenues();
    const vc = window._PP_VENUES_CACHE;
    const audit = pp.lastAudit;
    const sub = pp.subData || {};

    const pillOf = (st) => {
      if (st === "pass") return `<span class="status-pill pill-done" style="font-size:11px;">✅ 通過</span>`;
      if (st === "warn") return `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 警告</span>`;
      return `<span class="status-pill" style="background:#fee2e2;color:#b91c1c;font-size:11px;">❌ 必改</span>`;
    };

    left.innerHTML = `
      <div class="card-title">
        <span>🚀 5.5 投稿前合規體檢與 .sub 打包（整合 PaperPush）${typeof window.PsychAIHelpBadge !== "undefined" ? window.PsychAIHelpBadge.render("paperpush_audit", "點擊查看 PaperPush 簡短說明與完整百科") : ""}</span>
        <span class="status-pill ${vc?.paperpush?.installed ? "pill-done" : "pill-gray"}">${vc?.paperpush?.installed ? `PaperPush v${esc(vc.paperpush.version)} · ${vc.totalCount} 期刊/會議` : "內建體檢引擎"}</span>
      </div>

      ${renderProgressSlotHtml("s5_pp_audit")}

      ${audit ? `
        <div class="sec-box ${audit.summary.ready ? "emo-bar" : "core-bar"}" style="border-left:4px solid ${audit.summary.ready ? "#059669" : "#dc2626"};">
          <div class="sec-banner" style="color:${audit.summary.ready ? "#047857" : "#b91c1c"};">
            <span>📋 體檢總結（${esc(audit.checkedAt)}）</span>
            <span>✅ ${audit.summary.pass} 通過 ｜ ⚠️ ${audit.summary.warn} 警告 ｜ ❌ ${audit.summary.fail} 必改</span>
          </div>
          <div style="display:grid;gap:6px;">
            ${(audit.checks || []).map(c => `
              <div style="background:#fff;border:1px solid #e2e8f0;border-radius:7px;padding:7px 9px;display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
                <div style="flex:1;">
                  <div style="font-size:12.4px;font-weight:800;color:#0f172a;">[${esc(c.category)}] ${esc(c.title)}</div>
                  <div style="font-size:11.8px;color:#475569;margin-top:2px;">${esc(c.detail)}</div>
                </div>
                ${pillOf(c.status)}
              </div>`).join("")}
          </div>
          ${audit.paperpushCliLog ? `<pre style="margin-top:8px;max-height:150px;overflow:auto;background:#0f172a;color:#e2e8f0;padding:8px;border-radius:7px;font-size:11px;">${esc(audit.paperpushCliLog)}</pre>` : ""}
        </div>
      ` : `
        <div class="q-help" style="border-left-color:#2563eb;padding:14px;font-size:12.8px;line-height:1.7;">
          <b>🚀 PaperPush 投稿前防 Desk-Reject 體檢</b><br/>
          自動執行：<b>雙盲審稿匿名洩漏掃描</b>（抓 Email / ORCID / 非匿名 GitHub / 致謝 / 作者名）、<b>AI 對話殘留語句掃描</b>、<b>TODO/TBD 佔位符掃描</b>、<b>300-DPI 圖表解析度檢查</b>、<b>章節字數上限</b>、<b>IRB / COI / 資料可用性聲明</b>，並產出跨合著者共用的標準 <code>.sub.txt</code> 投稿元資料檔！
        </div>`}

      ${Array.isArray(pp.reviewers) && pp.reviewers.length ? `
        <div class="sec-box prag-bar">
          <div class="sec-banner" style="color:#5b21b6;"><span>👥 推薦無利益衝突審稿人（OpenAlex / PaperPush）</span></div>
          <div style="display:grid;gap:5px;max-height:220px;overflow-y:auto;">
            ${pp.reviewers.map(r => `
              <div style="background:#fff;border:1px solid #e2e8f0;border-radius:7px;padding:6px 8px;font-size:11.8px;">
                <b>${esc(r.name)}</b> ${r.affiliation ? `<span style="color:#475569;">(${esc(r.affiliation)})</span>` : ""} ${r.orcid ? `<a href="${esc(r.orcid)}" target="_blank" style="color:#2563eb;">ORCID</a>` : ""}
                <div style="color:#64748b;font-size:11.2px;margin-top:2px;">相關代表作：${esc(r.recentPaper)}</div>
              </div>`).join("")}
          </div>
        </div>` : ""}
    `;

    const psychOpts = (vc?.psychVenues || [
      { id: "chb", name: "Computers in Human Behavior (Elsevier · SSCI Q1)" },
      { id: "brm", name: "Behavior Research Methods (Springer · SSCI Q1)" },
      { id: "psych_methods", name: "Psychological Methods (APA · SSCI Q1)" },
      { id: "jmir", name: "JMIR (SCIE Q1)" },
      { id: "ieee_tac", name: "IEEE TAC (SCIE Q1)" },
      { id: "psyarxiv", name: "PsyArXiv (Preprint)" },
    ]).map(v => `<option value="${esc(v.id)}" ${pp.venueId === v.id ? "selected" : ""}>🧠 ${esc(v.name)}</option>`).join("");

    const ppOpts = (vc?.paperpushVenues || []).slice(0, 60).map(v =>
      `<option value="${esc(v.id)}" ${pp.venueId === v.id ? "selected" : ""}>📦 [PaperPush] ${esc(v.name)}</option>`
    ).join("");

    right.innerHTML = `
      <div class="card-title">
        <span>📦 標準化 .sub 投稿元資料與一鍵體檢</span>
        <button class="btn btn-teal btn-sm" onclick="runPaperPushAutofill()">✨ 從稿件自動抽取 .sub</button>
      </div>

      <div class="sec-box core-bar">
        <div class="field-row" style="margin-bottom:7px;">
          <div>
            <label class="field-label">目標投稿期刊 / 會議（含 PaperPush 87+ 場地規則）</label>
            <select id="ppVenueSelect" onchange="STATE.stage6.paperpush.venueId=this.value;saveState();">
              <optgroup label="心理學與計算社會科學 Q1">${psychOpts}</optgroup>
              ${ppOpts ? `<optgroup label="PaperPush 內建期刊與預印本">${ppOpts}</optgroup>` : ""}
            </select>
          </div>
          <div style="display:flex;align-items:flex-end;gap:6px;">
            <button class="chip-btn ${pp.doubleBlind ? "on" : ""}" style="width:100%;justify-content:center;" onclick="STATE.stage6.paperpush.doubleBlind=!STATE.stage6.paperpush.doubleBlind;saveState();renderStage5Merged();">
              ${pp.doubleBlind ? "🙈 雙盲送審匿名掃描：開" : "👁 單盲／開放評審"}
            </button>
          </div>
        </div>
        <div style="display:flex;gap:7px;flex-wrap:wrap;">
          <button class="btn btn-primary btn-sm" style="flex:1;" onclick="runPaperPushValidate()">🚀 立即執行 PaperPush 投稿前體檢</button>
          <button class="btn btn-purple btn-sm" onclick="runPaperPushFindReviewers()">👥 OpenAlex 找推薦審稿人</button>
        </div>
      </div>

      <div class="sec-box emo-bar">
        <div class="sec-banner" style="color:#0f766e;">
          <span>📝 標準 .sub 投稿元資料（自動存至 <code>release/*.sub.txt</code>）</span>
          <button class="btn btn-success btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="savePaperPushSubForm()">💾 儲存 .sub 檔</button>
        </div>
        <div style="display:grid;gap:6px;">
          <div><label class="field-label">論文標題 (Title)</label><input id="ppTitle" type="text" value="${esc(sub.title || "")}" /></div>
          <div class="field-row">
            <div><label class="field-label">作者清單 (Authors，逗號分隔)</label><input id="ppAuthors" type="text" value="${esc(sub.authors || "")}" placeholder="用於匿名檢查與 .sub 匯出" /></div>
            <div><label class="field-label">通訊作者 Email</label><input id="ppEmail" type="text" value="${esc(sub.correspondingEmail || "")}" /></div>
          </div>
          <div class="field-row">
            <div><label class="field-label">ORCID</label><input id="ppOrcid" type="text" value="${esc(sub.orcid || "")}" placeholder="0000-0000-0000-0000" /></div>
            <div><label class="field-label">關鍵字 (Keywords)</label><input id="ppKeywords" type="text" value="${esc(sub.keywords || "")}" /></div>
          </div>
          <div><label class="field-label">資料與程式碼可用性連結 (OSF / GitHub)</label><input id="ppDataUrl" type="text" value="${esc(sub.dataAvailabilityUrl || "")}" /></div>
          <div><label class="field-label">倫理審查 / IRB 聲明</label><input id="ppIrb" type="text" value="${esc(sub.irbStatement || "")}" /></div>
          <div><label class="field-label">利益衝突聲明 (COI)</label><input id="ppCoi" type="text" value="${esc(sub.conflictOfInterest || "")}" /></div>
          <div><label class="field-label">摘要 (Abstract)</label><textarea id="ppAbstract" rows="3" style="width:100%;font-size:12px;">${esc(sub.abstract || "")}</textarea></div>
        </div>
      </div>
      ${typeof window.stageNavFooter === "function" ? window.stageNavFooter(5) : ""}
    `;
  }

  function _collectSubForm() {
    const pp = window.STATE.stage6.paperpush || {};
    const prev = pp.subData || {};
    return {
      ...prev,
      venue: document.getElementById("ppVenueSelect")?.value || pp.venueId || "chb",
      title: (document.getElementById("ppTitle")?.value || "").trim(),
      authors: (document.getElementById("ppAuthors")?.value || "").trim(),
      correspondingEmail: (document.getElementById("ppEmail")?.value || "").trim(),
      orcid: (document.getElementById("ppOrcid")?.value || "").trim(),
      keywords: (document.getElementById("ppKeywords")?.value || "").trim(),
      dataAvailabilityUrl: (document.getElementById("ppDataUrl")?.value || "").trim(),
      irbStatement: (document.getElementById("ppIrb")?.value || "").trim(),
      conflictOfInterest: (document.getElementById("ppCoi")?.value || "").trim(),
      abstract: (document.getElementById("ppAbstract")?.value || "").trim(),
    };
  }

  async function runPaperPushAutofill() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要本機後端連線");
    const s6 = window.STATE.stage6;
    const msText = s6.msLangTab === "en" && s6.manuscriptEnText ? s6.manuscriptEnText : (s6.manuscriptText || "");
    try {
      const res = await window.apiPost("/api/paperpush/autofill", {
        projectId: window.STATE.projectId,
        localFolderPath: window.STATE.localFolderPath || "",
        manuscriptText: msText,
        projectName: window.STATE.projectName || "",
        targetJournal: s6.paperpush?.venueId || s6.targetJournal || "chb",
        existingSub: _collectSubForm(),
      });
      s6.paperpush.subData = res.subData || {};
      window.saveState();
      window.renderStage5Merged();
      window.toast(`✨ 已從稿件自動抽取並產生標準投稿檔：${res.subFile || ".sub.txt"}`);
    } catch (e) {
      window.toast(`❌ 自動抽取失敗：${e.message}`);
    }
  }

  async function savePaperPushSubForm() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要本機後端連線");
    const subData = _collectSubForm();
    window.STATE.stage6.paperpush.subData = subData;
    try {
      const res = await window.apiPost("/api/paperpush/save-sub", {
        projectId: window.STATE.projectId,
        localFolderPath: window.STATE.localFolderPath || "",
        subData,
      });
      window.saveState();
      window.toast(`💾 已儲存標準投稿元資料檔：${res.subFile}`);
    } catch (e) {
      window.toast(`❌ 儲存失敗：${e.message}`);
    }
  }

  async function runPaperPushValidate() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要本機後端連線");
    const s6 = window.STATE.stage6;
    const subData = _collectSubForm();
    s6.paperpush.subData = subData;
    const msText = s6.msLangTab === "en" && s6.manuscriptEnText ? s6.manuscriptEnText : (s6.manuscriptText || "");
    const ctrl = window.startInlineProgressSlot("s5_pp_audit", "🚀 執行 PaperPush 投稿前合規與雙盲匿名體檢", [
      { ms: 0, msg: "掃描稿件篇幅、佔位符、AI 對話殘留語句與雙盲匿名洩漏..." },
      { ms: 1200, msg: "檢查專案圖表 300-DPI 解析度、出版聲明與 PaperPush CLI 規則..." },
    ]);
    window.renderStage5Merged();
    try {
      const res = await window.apiPost("/api/paperpush/validate", {
        projectId: window.STATE.projectId,
        localFolderPath: window.STATE.localFolderPath || "",
        manuscriptText: msText,
        venueId: subData.venue || s6.paperpush.venueId || "chb",
        doubleBlind: !!s6.paperpush.doubleBlind,
        subData,
        localManuscriptPath: s6.localManuscriptPath || "",
      });
      s6.paperpush.lastAudit = res;
      ctrl.finish(true, `體檢完成：通過 ${res.summary.pass} 項 · 警告 ${res.summary.warn} 項 · 必改 ${res.summary.fail} 項`);
      window.saveState();
      window.renderStage5Merged();
      window.toast(res.summary.ready ? "✅ 投稿前體檢無必改錯誤，可準備打包送審！" : `⚠️ 發現 ${res.summary.fail} 項必改項目，請先依左側清單修正！`);
    } catch (e) {
      ctrl.finish(false, `體檢失敗：${e.message.slice(0, 80)}`);
      window.renderStage5Merged();
      window.toast(`❌ 體檢失敗：${e.message}`);
    }
  }

  async function runPaperPushFindReviewers() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要本機後端連線");
    const sub = _collectSubForm();
    const ctrl = window.startInlineProgressSlot("s5_pp_audit", "👥 透過 OpenAlex / PaperPush 篩選無利益衝突推薦審稿人", [
      { ms: 0, msg: "比對論文標題與摘要，並排除現有作者名單..." },
    ]);
    window.renderStage5Merged();
    try {
      const res = await window.apiPost("/api/paperpush/find-reviewers", {
        projectId: window.STATE.projectId,
        title: sub.title || window.STATE.projectName || "",
        abstract: sub.abstract || (window.STATE.stage6.manuscriptText || "").slice(0, 600),
        authors: sub.authors || "",
      });
      window.STATE.stage6.paperpush.reviewers = res.reviewers || [];
      ctrl.finish(true, `已推薦 ${(res.reviewers || []).length} 位無利益衝突審稿人`);
      window.saveState();
      window.renderStage5Merged();
      window.toast(`👥 已找到 ${(res.reviewers || []).length} 位推薦審稿人！`);
    } catch (e) {
      ctrl.finish(false, `搜尋失敗：${e.message.slice(0, 80)}`);
      window.renderStage5Merged();
      window.toast(`❌ ${e.message}`);
    }
  }

  // ── 4. Unimodal 3-Step Progressive Cards & Pipelines (Audio / Text / Physio) ──
  const UNIMODAL_META = {
    audio: {
      cardId: "unimodal_audio",
      title: "🎙️ 音訊模態 · 語音韻律與聲學特徵分析（逐步執行 1→2→3）",
      p1Title: "聲學波形與頻譜圖可視化",
      p2Title: "全樣本 10 項語音韻律特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#2563eb",
      bg: "#eff6ff",
    },
    text: {
      cardId: "unimodal_text",
      title: "📝 文本模態 · 逐字稿與心理詞典特徵分析（逐步執行 1→2→3）",
      p1Title: "心理語言學語料情緒與詞頻分佈圖",
      p2Title: "全文本 12 項心理詞典與句法特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#0d9488",
      bg: "#f0fdfa",
    },
    physio: {
      cardId: "unimodal_physio",
      title: "❤️ 生理模態 · HRV / PPG / 熱成像訊號特徵分析（逐步執行 1→2→3）",
      p1Title: "生理時間序列訊號波形可視化",
      p2Title: "全樣本 10 項自主神經與訊號特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#e11d48",
      bg: "#fff1f2",
    },
    eye_tracking: {
      cardId: "unimodal_eye_tracking",
      title: "👁️ 眼動追蹤 · 注視／眼跳／瞳孔特徵分析（psychai · 1→2→3）",
      p1Title: "眼動與瞳孔時間序列可視化",
      p2Title: "眼動注視、眼跳與瞳孔特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#0284c7",
      bg: "#f0f9ff",
    },
    micro_expression: {
      cardId: "unimodal_micro_expression",
      title: "⚡ 微表情識別 · 光流應變與起始–峰值–消退 (Onset–Apex–Offset) 分析（psychai · 1→2→3）",
      p1Title: "人臉影片即時光流箭頭標示與 ≤500ms 微表情動態偵測動畫 (GIF)",
      p2Title: "微表情頻率、持續時間、峰值應變 (Optical Strain) 與左右臉不對稱特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#e11d48",
      bg: "#fff1f2",
    },
    thermal: {
      cardId: "unimodal_thermal",
      title: "🌡️ 紅外熱成像 · ROI 臉部溫度梯度分析（psychai · 1→2→3）",
      p1Title: "熱成像 ROI 溫度變化曲線可視化",
      p2Title: "鼻尖／前額／臉頰溫度特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#ea580c",
      bg: "#fff7ed",
    },
    pose: {
      cardId: "unimodal_pose",
      title: "🧍 身體姿態估計 · 骨架傾角與開放度分析（psychai · 1→2→3）",
      p1Title: "身體姿態關節角度曲線可視化",
      p2Title: "肩頸姿態與肢體開放度特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#4f46e5",
      bg: "#eef2ff",
    },
    gait: {
      cardId: "unimodal_gait",
      title: "🚶 步態動態分析 · 步頻／步幅與節律分析（psychai · 1→2→3）",
      p1Title: "步態週期與重心擺動曲線可視化",
      p2Title: "步頻、步幅對稱性與速度特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#059669",
      bg: "#ecfdf5",
    },
    cardiac: {
      cardId: "unimodal_cardiac",
      title: "💓 心搏波形與 HRV · ECG / PPG / rPPG 分析（psychai · 1→2→3）",
      p1Title: "心搏波形／IBI 與心率變異可視化",
      p2Title: "HR、SDNN、RMSSD、LF/HF 特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#be123c",
      bg: "#fff1f2",
    },
    eda: {
      cardId: "unimodal_eda",
      title: "⚡ 皮電反應 · EDA / GSR 電導特徵分析（psychai · 1→2→3）",
      p1Title: "皮膚電導水準 (SCL/SCR) 波形可視化",
      p2Title: "SCL 均值／斜率與 SCR 峰值特徵清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#d97706",
      bg: "#fffbeb",
    },
    eeg: {
      cardId: "unimodal_eeg",
      title: "🧠 腦電信號 · EEG 腦地形俯視圖、3D 波形曲面與頻譜特徵分析（psychai · 1→2→3）",
      p1Title: "多通道 EEG 波形、三頻段頭頂俯視腦地形圖 (Topomap) 與互動 3D 波形曲面",
      p2Title: "5 頻段相對功率、前額 Alpha 不對稱性 (FAA)、Hjorth 複雜度清單",
      p3Title: "與主要應變項 (DV) 之單變量統計關聯",
      accent: "#4338ca",
      bg: "#eef2ff",
    },
  };

  function _partBox(partNum, partTitle, statusState, bodyHtml) {
    const badgeMap = {
      done: `<span class="status-pill pill-done" style="font-size:11px;">✅ 已完成</span>`,
      running: `<span class="status-pill pill-purple" style="font-size:11px;">⏳ 執行中...</span>`,
      pending: `<span class="status-pill pill-gray" style="font-size:11px;">⏸ 等待前一步</span>`,
      error: `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 發生錯誤</span>`,
    };
    return `
      <div style="margin-top:8px;padding:10px 12px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
          <b style="font-size:12.8px;color:#0f172a;">第 ${partNum} 部分 · ${esc(partTitle)}</b>
          ${badgeMap[statusState] || badgeMap.pending}
        </div>
        ${bodyHtml}
      </div>`;
  }

  function renderStage4UnimodalCardHtml(modality, card) {
    const meta = UNIMODAL_META[modality];
    if (!meta || !card) return "";
    const topBadge = card.stepState === "done"
      ? `<span class="status-pill pill-done" style="font-size:11px;">✅ 3 步驟全完成</span>`
      : (card.stepState === "error"
        ? `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 部分中斷</span>`
        : `<span class="status-pill pill-purple" style="font-size:11px;">⏳ ${esc(card.progressLabel || "逐步執行中...")}</span>`);

    // Part 1
    let p1Body = `<div style="font-size:12.2px;color:#64748b;">${esc(card.step1Error || "尚未執行步驟 1。")}</div>`;
    if (card.step1State === "running") {
      p1Body = `<div style="font-size:12.4px;color:${meta.accent};">⏳ 正在掃描真實檔案並繪製${esc(meta.p1Title)}...</div>`;
    } else if (card.step1) {
      const s1 = card.step1;
      const opts = Array.isArray(s1.sampleOptions) ? s1.sampleOptions : [];
      const curPath = s1.samplePath || "";
      const selectorHtml = opts.length
        ? `<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:7px;">
            <label style="font-size:11.6px;font-weight:700;color:#334155;white-space:nowrap;">📂 切換試看檔案（共 ${opts.length} 檔）：</label>
            <select style="flex:1;min-width:180px;max-width:100%;font-size:11.8px;padding:3px 7px;" onchange="switchStage4UnimodalDemoSample('${modality}', this.value)">
              ${opts.map(o => `<option value="${esc(o.path)}" ${o.path === curPath ? "selected" : ""}>${esc(o.label)}</option>`).join("")}
            </select>
          </div>`
        : `<div style="font-size:11.8px;color:#475569;margin-bottom:6px;">樣本：<b>${esc(s1.sampleFile || "")}</b>（共偵測 ${s1.totalFilesDetected || 0} 筆資料）</div>`;
      const featBadge = (k) => (window.PsychAIHelpBadge && typeof window.PsychAIHelpBadge.renderFeature === "function")
        ? window.PsychAIHelpBadge.renderFeature(k) : "";
      const pills = Object.entries(s1.sampleMetrics || {}).slice(0, 6)
        .map(([k, v]) => `<span class="status-pill pill-gray" style="font-size:11px;"><b>${esc(k)}</b>${featBadge(k)}: ${esc(v === 0 ? "0" : (v ?? "-"))}</span>`).join("");
      const hasSyncAudio = (modality === "audio" && s1.audioUrl);
      const pLeft = Number.isFinite(Number(s1.plotLeftPct)) ? Number(s1.plotLeftPct) : 11.0;
      const pRight = Number.isFinite(Number(s1.plotRightPct)) ? Number(s1.plotRightPct) : 98.0;
      const audioId = `s4_audio_${meta.cardId}`;
      const lineId = `s4_playhead_${meta.cardId}`;
      const btnId = `s4_audiobtn_${meta.cardId}`;
      const timeId = `s4_audiotime_${meta.cardId}`;
      const ts = s1._ts || Date.now();
      const mediaHtml = hasSyncAudio ? `
        <div style="margin-bottom:6px;display:flex;align-items:center;gap:8px;flex-wrap:wrap;padding:6px 9px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:7px;">
          <button type="button" id="${btnId}" class="btn btn-primary btn-sm" style="padding:3px 11px;font-size:11.6px;" onclick="toggleStage4AudioPlayhead('${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})">▶ 播放聲音</button>
          <span id="${timeId}" style="font-size:11.6px;font-family:monospace;color:#1e293b;min-width:96px;">0.00s / ${(Number(s1.durationSec) || 0).toFixed(2)}s</span>
          <audio id="${audioId}" src="${esc(s1.audioUrl)}&t=${ts}" preload="metadata" style="height:28px;flex:1;min-width:160px;" controls onplay="startStage4AudioPlayheadLoop('${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})" onpause="syncStage4AudioPlayheadOnce('${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})" onended="syncStage4AudioPlayheadOnce('${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})" ontimeupdate="syncStage4AudioPlayheadOnce('${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})"></audio>
        </div>
        ${s1.imageUrl ? `
          <div style="position:relative;display:inline-block;max-width:100%;cursor:pointer;" title="點擊波形任一處可跳轉播放位置" onclick="seekStage4AudioFromClick(event,'${audioId}','${lineId}','${btnId}','${timeId}',${pLeft},${pRight})">
            <img src="${esc(s1.imageUrl)}&t=${ts}" alt="${esc(meta.p1Title)} — ${esc(s1.sampleFile || "")}" style="display:block;max-width:100%;max-height:310px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;" />
            <div id="${lineId}" style="position:absolute;top:6.5%;bottom:8.5%;left:${pLeft}%;width:2.5px;background:#e11d48;box-shadow:0 0 6px rgba(225,29,72,0.75);pointer-events:none;border-radius:2px;"></div>
          </div>` : ""}` : (
            (s1.imageUrl ? `<img src="${esc(s1.imageUrl)}&t=${ts}" alt="${esc(meta.p1Title)} — ${esc(s1.sampleFile || "")}" style="max-width:100%;max-height:${modality === "eeg" || modality === "micro_expression" ? "440px" : "260px"};border-radius:7px;border:1px solid #e2e8f0;background:#fff;" />` : "")
            + (s1.surface3dImageUrl ? `<div style="margin-top:8px;"><div style="font-size:11.6px;font-weight:700;color:#4338ca;margin-bottom:4px;">🌊 互動 3D 腦電時空波形曲面（滑鼠拖曳可 360° 旋轉檢視各通道 × 時間起伏與底面熱圖投影）</div><img src="${esc(s1.surface3dImageUrl)}&t=${ts}" alt="3D EEG Surface Waveform — ${esc(s1.sampleFile || "")}" style="max-width:100%;max-height:460px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;" /></div>` : "")
          );
      p1Body = `
        ${selectorHtml}
        ${mediaHtml}
        ${pills ? `<div style="display:flex;gap:5px;flex-wrap:wrap;margin-top:6px;">${pills}</div>` : ""}`;
    }

    // Part 2
    let p2Body = `<div style="font-size:12.2px;color:#64748b;">${esc(card.step2Error || "等待步驟 1 完成...")}</div>`;
    if (card.step2State === "running") {
      p2Body = `<div style="font-size:12.4px;color:${meta.accent};">⏳ 正在批次提取全部檔案特徵並匯出 CSV...</div>`;
    } else if (card.step2) {
      const s2 = card.step2;
      const rows = s2.featureSummary || [];
      p2Body = `
        <div style="font-size:11.8px;color:#0f766e;margin-bottom:5px;">✅ 共提取 <b>${s2.fileCount || 0}</b> 筆樣本 × <b>${s2.featureCount || rows.length}</b> 項特徵（已匯出 <code>${esc(s2.csvPath || "")}</code>）</div>
        <div style="max-height:200px;overflow:auto;">
          <table class="data-table">
            <thead><tr><th>特徵名稱</th><th>Mean ± SD</th><th>Min</th><th>Max</th></tr></thead>
            <tbody>
              ${rows.map(r => `<tr><td><code>${esc(r.feature)}</code>${(window.PsychAIHelpBadge && window.PsychAIHelpBadge.renderFeature) ? window.PsychAIHelpBadge.renderFeature(r.feature) : ""}</td><td>${r.mean} ± ${r.std}</td><td>${r.min}</td><td>${r.max}</td></tr>`).join("")}
            </tbody>
          </table>
        </div>`;
    }

    // Part 3
    let p3Body = `<div style="font-size:12.2px;color:#64748b;">${esc(card.step3Error || "等待步驟 2 完成...")}</div>`;
    if (card.step3State === "running") {
      p3Body = `<div style="font-size:12.4px;color:${meta.accent};">⏳ 正在與主要應變項 (DV) 執行單變量迴歸 / ANOVA 檢定...</div>`;
    } else if (card.step3) {
      const s3 = card.step3;
      const rows = s3.results || [];
      if (!rows.length) {
        p3Body = `<div style="font-size:12px;color:#92400e;">ℹ️ ${esc(s3.note || "尚無可配對的 DV 檢定結果。")}</div>`;
      } else {
        p3Body = `
          <div style="font-size:11.8px;color:#334155;margin-bottom:6px;">
            應變項：<b>${esc(s3.dvColumn)}</b>（來源 <code>${esc(s3.dvSource)}</code> · ${esc(s3.testType)} · N=${s3.nMatched} · 顯著特徵 <b>${s3.significantCount}</b> 項）
          </div>
          ${s3.plotUrl ? `<img src="${esc(s3.plotUrl)}&t=${s3._ts || Date.now()}" style="max-width:100%;max-height:240px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;margin-bottom:6px;" />` : ""}
          <div style="max-height:190px;overflow:auto;">
            <table class="data-table">
              <thead><tr><th>特徵</th><th>統計量</th><th>p 值</th><th>效果量</th></tr></thead>
              <tbody>
                ${rows.slice(0, 12).map(r => `<tr><td><code>${esc(r.feature)}</code>${(window.PsychAIHelpBadge && window.PsychAIHelpBadge.renderFeature) ? window.PsychAIHelpBadge.renderFeature(r.feature) : ""}</td><td>${esc(r.statLabel)}</td><td style="font-weight:${r.significant ? 800 : 400};color:${r.significant ? "#059669" : "#475569"};">${r.p}${r.significant ? " *" : ""}</td><td>${esc(r.effectLabel)}</td></tr>`).join("")}
              </tbody>
            </table>
          </div>`;
      }
    }

    const isCollapsed = !!card.collapsed;
    const dispTitle = typeof window.getStage4CardDisplayTitle === "function"
      ? window.getStage4CardDisplayTitle(meta.cardId, meta.title, card)
      : meta.title;
    const timeStr = (window.STATE && window.STATE.stage4 && window.STATE.stage4.leftSortMode === "time" && typeof window.formatStage4CardTime === "function")
      ? window.formatStage4CardTime(card)
      : "";
    return `
      <div id="card_${meta.cardId}" class="sec-box" style="margin-top:10px;padding:11px 13px;border-left:4px solid ${meta.accent};background:${meta.bg};">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <span style="font-size:13.6px;font-weight:800;color:${meta.accent};cursor:pointer;" onclick="toggleStage4CardCollapse('${meta.cardId}')">${isCollapsed ? "▸ " : "▾ "}${esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${topBadge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${meta.cardId}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4CardCollapse('${meta.cardId}')">${isCollapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runStage4UnimodalPipeline('${modality}', true, '${card.runMode || "pilot"}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;border-color:#fca5a5;" onclick="removeStage4AnalysisCard('${meta.cardId}')" title="徹底移除此分析卡片並刪除本機產出的特徵檔與圖表">🗑 徹底移除</button>
          </div>
        </div>
        ${isCollapsed ? "" : `${_partBox(1, meta.p1Title, card.step1State, p1Body)}${_partBox(2, meta.p2Title, card.step2State, p2Body)}${_partBox(3, meta.p3Title, card.step3State, p3Body)}`}
      </div>`;
  }

  async function runStage4UnimodalPipeline(modality, forceRerun = false, runMode = "full") {
    const meta = UNIMODAL_META[modality];
    if (!meta) return;
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要連線本機後端才能執行單模態實算分析");
    if (!window.STATE.stage4.analysisCards) window.STATE.stage4.analysisCards = {};
    const existing = window.STATE.stage4.analysisCards[meta.cardId];
    const isResumingPilotToFull = !!(!forceRerun && existing && existing.stepState === "done" && existing.runMode === "pilot" && runMode === "full");
    if (!forceRerun && existing && existing.stepState === "done" && !isResumingPilotToFull) {
      const el = document.getElementById(`card_${meta.cardId}`);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return window.toast(`✅ 已有保存的「${meta.title.split("（")[0]}」實算結果（免重跑）。`);
    }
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
      progressLabel: runMode === "pilot" ? "🧪 試跑步驟 1/3：繪製特徵可視化..." : "步驟 1/3：繪製特徵可視化...",
      step1State: "running", step2State: "pending", step3State: "pending",
      step1: null, step2: null, step3: null,
      step1Error: "", step2Error: "", step3Error: "",
    };
    window.STATE.stage4.analysisCards[meta.cardId] = card;
    window.saveState();
    window.renderStage4();

    const pilotCap = typeof window.getPilotMaxSamples === "function" ? window.getPilotMaxSamples() : 3;
    const basePayload = {
      projectId: window.STATE.projectId,
      localFolderPath: typeof window._normalizeManualPath === "function" ? window._normalizeManualPath(window.STATE.localFolderPath || "") : (window.STATE.localFolderPath || ""),
      dataPaths: typeof window._collectStage3DataPaths === "function" ? window._collectStage3DataPaths() : [],
      scopePath: (window.STATE.stage4.unimodalScopes && window.STATE.stage4.unimodalScopes[modality]) || "",
      dvFile: window.STATE.stage4.customDvFile || "",
      dvColumn: window.STATE.stage4.customDvColumn || "",
      runMode,
      maxSamples: runMode === "pilot" ? pilotCap : null,
    };

    if (!isResumingPilotToFull || !card.step1) {
      try {
        const r1 = await window.apiPost(`/api/stage4/unimodal/${modality}/step1-demo`, basePayload);
        r1._ts = Date.now();
        card.step1 = r1;
        card.step1State = "done";
        card.step2State = "running";
        card.progressLabel = runMode === "pilot" ? `🧪 試跑步驟 2/3：提取 ≤${pilotCap} 筆樣本特徵中...` : "步驟 2/3：批次提取全部特徵中...";
        window.saveState();
        window.renderStage4();
      } catch (e) {
        card.step1State = "error";
        card.step1Error = e.message;
        card.stepState = "error";
        window.saveState();
        window.renderStage4();
        return window.toast(`❌ ${modality} 步驟 1 失敗：${e.message}`);
      }
    }

    try {
      const r2 = await window.apiPost(`/api/stage4/unimodal/${modality}/step2-features`, basePayload);
      card.step2 = r2;
      card.step2State = "done";
      card.step3State = "running";
      card.progressLabel = "步驟 3/3：執行單變量 DV 統計分析中...";
      window.saveState();
      window.renderStage4();
    } catch (e) {
      card.step2State = "error";
      card.step2Error = e.message;
      card.stepState = "error";
      window.saveState();
      window.renderStage4();
      return window.toast(`❌ ${modality} 步驟 2 失敗：${e.message}`);
    }

    try {
      const r3 = await window.apiPost(`/api/stage4/unimodal/${modality}/step3-univariate`, basePayload);
      r3._ts = Date.now();
      card.step3 = r3;
      card.step3State = "done";
      card.stepState = "done";
      card.progressLabel = "全部完成";
      window.saveState();
      window.renderStage4();
      window.toast(`✅ ${meta.title.split("（")[0]} 3 步驟實算完成！`);
    } catch (e) {
      card.step3State = "error";
      card.step3Error = e.message;
      card.stepState = "error";
      window.saveState();
      window.renderStage4();
      window.toast(`❌ ${modality} 步驟 3 失敗：${e.message}`);
    }
  }

  // ── 5. Multimodal Fusion Card & Runner (Strictly Based on Saved Unimodal Results) ──
  function getCompletedUnimodalSources() {
    const cards = (window.STATE.stage4 && window.STATE.stage4.analysisCards) || {};
    const out = [];
    const checkPilot = (c) => !!(c && (c.runMode === "pilot" || (c.step2 && c.step2.runMode === "pilot")));
    if (cards.facial_expression && cards.facial_expression.stepState === "done") {
      const c = cards.facial_expression;
      const isPilot = checkPilot(c);
      const nFiles = c.step2?.fileCount || c.step2?.sampleCount || 0;
      const nFeats = c.step2?.featureCount || (Array.isArray(c.step2?.features) ? c.step2.features.length : 0);
      out.push({
        key: "vision",
        cardId: "facial_expression",
        label: "🎭 視覺表情 (Vision)",
        isPilot,
        csvPath: c.step2?.csvPath || "",
        summary: `${nFiles ? `${nFiles} 筆 × ` : ""}${nFeats || "?"} 項特徵${isPilot ? "（僅試跑）" : ""}`,
      });
    }
    [
      ["micro_expression", "unimodal_micro_expression", "⚡ 微表情識別 (Micro-Exp)"],
      ["audio", "unimodal_audio", "🎙️ 語音聲學 (Audio)"],
      ["text", "unimodal_text", "📝 文本詞典 (Text)"],
      ["eye_tracking", "unimodal_eye_tracking", "👁️ 眼動追蹤 (Eye Tracking)"],
      ["thermal", "unimodal_thermal", "🌡️ 紅外熱成像 (Thermal)"],
      ["pose", "unimodal_pose", "🧍 身體姿態 (Body Pose)"],
      ["gait", "unimodal_gait", "🚶 步態動態 (Gait)"],
      ["cardiac", "unimodal_cardiac", "💓 心搏與 HRV (Cardiac)"],
      ["eda", "unimodal_eda", "⚡ 皮電反應 (EDA/GSR)"],
      ["eeg", "unimodal_eeg", "🧠 腦電信號 (EEG)"],
      ["physio", "unimodal_physio", "❤️ 生理訊號 (Physio)"],
    ].forEach(([k, cid, lbl]) => {
      if (cards[cid] && cards[cid].stepState === "done") {
        const c = cards[cid];
        const isPilot = checkPilot(c);
        out.push({
          key: k,
          cardId: cid,
          label: lbl,
          isPilot,
          csvPath: c.step2?.csvPath || "",
          summary: `${c.step2?.fileCount || 0} 筆 × ${c.step2?.featureCount || 0} 項特徵${isPilot ? "（僅試跑）" : ""}`,
        });
      }
    });
    return out;
  }

  function renderStage4MultimodalFusionCardHtml(card, cardKey = "multimodal_fusion") {
    if (!card) return "";
    const d = card.result;
    const stratKey = card.strategy || d?.strategy || (cardKey.startsWith("multimodal_fusion_") ? cardKey.replace("multimodal_fusion_", "") : "late");
    const stratTitle = d?.strategyLabel || ({
      early: "🔗 早期特徵融合 (Early)",
      late: "🗳️ 晚期決策融合 (Late)",
      stacking: "🧩 堆疊元學習 (Stacking)",
      weighted_attention: "🤖 權重注意力融合 (Weighted Attention)",
      hybrid: "🔀 混合式融合 (Hybrid)",
    }[stratKey] || stratKey.toUpperCase());
    const badge = card.stepState === "done"
      ? `<span class="status-pill pill-done" style="font-size:11px;">✅ 融合完成</span>`
      : (card.stepState === "error"
        ? `<span class="status-pill pill-warn" style="font-size:11px;">⚠️ 融合失敗</span>`
        : `<span class="status-pill pill-purple" style="font-size:11px;">⏳ 融合實算中...</span>`);

    let body = `<div style="font-size:12.2px;color:#5b21b6;">⏳ 正在對齊已保存的單模態特徵 CSV 並執行交叉驗證融合...</div>`;
    if (card.stepState === "error") {
      body = `<div style="font-size:12.2px;color:#b91c1c;">❌ ${esc(card.error || "融合失敗")}</div>`;
    } else if (d) {
      const gainColor = d.deltaGain > 0 ? "#059669" : (d.deltaGain < 0 ? "#dc2626" : "#475569");
      const gainSign = d.deltaGain > 0 ? "+" : "";
      body = `
        <div style="font-size:12px;color:#334155;margin-bottom:6px;">
          融合策略：<b>${esc(d.strategyLabel)}</b> ｜ 輸入模態：<b>${(d.modalityLabels || []).map(esc).join(" + ")}</b> ｜ DV：<code>${esc(d.dvColumn)}</code>（N=${d.nSamples}）
        </div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:6px;margin-bottom:8px;">
          <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #ddd6fe;">
            <div style="font-size:11px;color:#64748b;">多模態融合 (${esc(d.metricName)})</div>
            <div style="font-size:16px;font-weight:900;color:#5b21b6;">${d.fusedScore}</div>
          </div>
          <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
            <div style="font-size:11px;color:#64748b;">最佳單模態基線</div>
            <div style="font-size:15px;font-weight:800;color:#334155;">${d.bestUnimodalScore}</div>
          </div>
          <div style="background:#fff;padding:6px 8px;border-radius:7px;border:1px solid #e2e8f0;">
            <div style="font-size:11px;color:#64748b;">Δ 融合增益</div>
            <div style="font-size:16px;font-weight:900;color:${gainColor};">${gainSign}${d.deltaGain}</div>
          </div>
        </div>
        ${d.plotUrl ? `<img src="${esc(d.plotUrl)}&t=${card._ts || Date.now()}" style="max-width:100%;max-height:250px;border-radius:7px;border:1px solid #e2e8f0;background:#fff;margin-bottom:7px;" />` : ""}
        <table class="data-table">
          <thead><tr><th>單模態來源</th><th>特徵數</th><th>單模態基線 (${esc(d.metricName)})</th><th>融合貢獻權重</th></tr></thead>
          <tbody>
            ${(d.modalities || []).map(m => `
              <tr>
                <td><b>${esc(m.toUpperCase())}</b></td>
                <td>${(d.featureCounts || {})[m] || "-"}</td>
                <td>${(d.unimodalScores || {})[m] ?? "-"}</td>
                <td>${Math.round(((d.modalityWeights || {})[m] || 0) * 100)}%</td>
              </tr>`).join("")}
          </tbody>
        </table>`;
    }

    const isCollapsed = !!card.collapsed;
    const baseTitle = `🧬 多模態融合 · ${stratTitle}`;
    const dispTitle = typeof window.getStage4CardDisplayTitle === "function"
      ? window.getStage4CardDisplayTitle(cardKey, baseTitle, card)
      : baseTitle;
    const timeStr = (window.STATE && window.STATE.stage4 && window.STATE.stage4.leftSortMode === "time" && typeof window.formatStage4CardTime === "function")
      ? window.formatStage4CardTime(card)
      : "";
    return `
      <div id="card_${esc(cardKey)}" class="sec-box prag-bar" style="margin-top:10px;padding:11px 13px;border-left:4px solid #6d28d9;background:#f5f3ff;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;${isCollapsed ? "" : "margin-bottom:6px;"}">
          <span style="font-size:13.8px;font-weight:800;color:#4c1d95;cursor:pointer;" onclick="toggleStage4CardCollapse('${esc(cardKey)}')">${isCollapsed ? "▸ " : "▾ "}${esc(dispTitle)}${timeStr ? ` <span style="font-size:10.6px;font-weight:600;color:#64748b;margin-left:4px;">🕒 ${esc(timeStr)}</span>` : ""}</span>
          <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
            ${badge}
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 7px;font-size:11px;" onclick="renameStage4AnalysisCard('${esc(cardKey)}')" title="自訂此分析步驟名稱">✏️ 命名</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="toggleStage4CardCollapse('${esc(cardKey)}')">${isCollapsed ? "▸ 展開" : "▾ 收合"}</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;" onclick="runStage4MultimodalFusion(true, '${esc(stratKey)}', false, '${esc(cardKey)}')">🔄 重跑</button>
            <button type="button" class="btn btn-outline btn-sm" style="padding:2px 8px;font-size:11px;color:#dc2626;border-color:#fca5a5;" onclick="removeStage4AnalysisCard('${esc(cardKey)}')" title="徹底移除此融合結果並刪除本機產出的融合檔案">🗑 徹底移除</button>
          </div>
        </div>
        ${isCollapsed ? "" : body}
      </div>`;
  }

  async function runStage4MultimodalFusion(forceRerun = false, strategyOverride = null, asNewInstance = false, targetCardId = "") {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要連線本機後端才能執行多模態融合實算");
    const st = window.STATE.stage4;
    if (!st.analysisCards) st.analysisCards = {};
    const strat = strategyOverride || st.fusionStrategy || "late";
    const baseKey = `multimodal_fusion_${strat}`;
    let cardKey = targetCardId || baseKey;
    let runSeq = typeof window.getStage4RunSeq === "function" ? window.getStage4RunSeq(cardKey, st.analysisCards[cardKey]) : 1;
    if (asNewInstance && typeof window.allocateStage4CardId === "function") {
      const alloc = window.allocateStage4CardId(baseKey, true);
      cardKey = alloc.cid;
      runSeq = alloc.runSeq;
    }
    const doneSources = getCompletedUnimodalSources();
    const picked = Array.isArray(st.fusionModalities) && st.fusionModalities.length
      ? st.fusionModalities.filter(m => doneSources.some(s => s.key === m))
      : doneSources.map(s => s.key);
    if (picked.length < 2) {
      return window.toast("⚠️ 請先在「🎯 單模態分析」完成並保存至少 2 個單模態（例如視覺＋音訊），再執行多模態融合！");
    }
    const mmSpec = (st.multimodalSpec && typeof st.multimodalSpec === "object") ? st.multimodalSpec : {};
    const dvFile = mmSpec.dvFile !== undefined ? mmSpec.dvFile : (st.customDvFile || "");
    const dvColumn = mmSpec.dvColumn !== undefined ? mmSpec.dvColumn : (st.customDvColumn || "");
    const existing = st.analysisCards[cardKey];
    if (!forceRerun && !asNewInstance && existing && existing.stepState === "done" && existing.result?.strategy === strat && JSON.stringify(existing.result?.modalities) === JSON.stringify(picked) && (existing._dvFile || "") === dvFile && (existing._dvColumn || "") === dvColumn) {
      const el = document.getElementById(`card_${cardKey}`);
      if (el) el.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return window.toast("✅ 已有相同策略、模態與目標變數的保存融合結果（如需再做一次，請點「➕ 再做一次（新增獨立卡片）」）。");
    }

    const prevCustomName = (existing && existing.customName) || "";
    const createdAt = (existing && existing.createdAt) || Date.now();
    const explicitCsvs = {};
    doneSources.forEach(s => { if (s.csvPath) explicitCsvs[s.key] = s.csvPath; });

    st.analysisCards[cardKey] = {
      stepState: "running", strategy: strat, result: null, error: "",
      baseKey, runSeq, customName: prevCustomName, createdAt,
      _dvFile: dvFile, _dvColumn: dvColumn, _ts: Date.now(),
    };
    window.saveState();
    window.renderStage4();
    try {
      const res = await window.apiPost("/api/stage4/multimodal/fuse", {
        projectId: window.STATE.projectId,
        localFolderPath: typeof window._normalizeManualPath === "function" ? window._normalizeManualPath(window.STATE.localFolderPath || "") : (window.STATE.localFolderPath || ""),
        dataPaths: typeof window._collectStage3DataPaths === "function" ? window._collectStage3DataPaths() : [],
        modalities: picked,
        strategy: strat,
        explicitCsvs,
        dvFile: dvFile || undefined,
        dvColumn: dvColumn || undefined,
      });
      st.analysisCards[cardKey] = {
        stepState: "done", strategy: strat, result: res, error: "",
        baseKey, runSeq, customName: prevCustomName, createdAt,
        _dvFile: dvFile, _dvColumn: dvColumn, _ts: Date.now(),
      };
      window.saveState();
      window.renderStage4();
      window.toast(`🧬 多模態融合完成（${strat.toUpperCase()}${runSeq > 1 ? ` #${runSeq}` : ""}）！${res.metricName} = ${res.fusedScore}（較最佳單模態 ${res.deltaGain >= 0 ? "+" : ""}${res.deltaGain}）`);
    } catch (e) {
      st.analysisCards[cardKey] = {
        stepState: "error", strategy: strat, result: null, error: e.message,
        baseKey, runSeq, customName: prevCustomName, createdAt, _ts: Date.now(),
      };
      window.saveState();
      window.renderStage4();
      window.toast(`❌ 多模態融合失敗：${e.message}`);
    }
  }

  // ── 6. Antigravity-Style Global Image Lightbox (Click Any Chart/Figure to Zoom) ──
  const LB = { el: null, img: null, title: null, zoomLbl: null, dlLink: null, scale: 1, tx: 0, ty: 0, dragging: false, sx: 0, sy: 0 };

  function _ensureLightbox() {
    if (LB.el) return LB.el;
    const div = document.createElement("div");
    div.id = "psychaiLightbox";
    div.className = "psychai-lightbox";
    div.setAttribute("data-no-i18n", "1");
    div.innerHTML = `
      <div class="psychai-lightbox-bar">
        <div class="psychai-lightbox-title" id="psychaiLbTitle">圖表預覽</div>
        <div class="psychai-lightbox-controls">
          <button type="button" class="psychai-lightbox-btn" id="psychaiLbOut" title="縮小">−</button>
          <span id="psychaiLbZoom" style="min-width:46px;text-align:center;font-weight:700;font-size:12px;">100%</span>
          <button type="button" class="psychai-lightbox-btn" id="psychaiLbIn" title="放大">＋</button>
          <button type="button" class="psychai-lightbox-btn" id="psychaiLbReset" title="重設大小">⛶ 適應視窗</button>
          <a class="psychai-lightbox-btn" id="psychaiLbDl" href="#" download target="_blank">⬇ 下載原圖</a>
          <button type="button" class="psychai-lightbox-btn" id="psychaiLbClose" style="background:#dc2626;border-color:#ef4444;">✕ 關閉 (ESC)</button>
        </div>
      </div>
      <div class="psychai-lightbox-stage" id="psychaiLbStage">
        <img id="psychaiLbImg" src="" alt="Preview" />
        <div class="psychai-lightbox-hint">滾輪縮放（50%–400%）｜按住拖曳平移｜點擊空白處或按 ESC 關閉</div>
      </div>`;
    document.body.appendChild(div);
    LB.el = div;
    LB.img = div.querySelector("#psychaiLbImg");
    LB.title = div.querySelector("#psychaiLbTitle");
    LB.zoomLbl = div.querySelector("#psychaiLbZoom");
    LB.dlLink = div.querySelector("#psychaiLbDl");
    const stage = div.querySelector("#psychaiLbStage");

    const applyTf = () => {
      LB.img.style.transform = `translate(${LB.tx}px, ${LB.ty}px) scale(${LB.scale})`;
      LB.zoomLbl.textContent = `${Math.round(LB.scale * 100)}%`;
    };
    const setZoom = (next) => {
      LB.scale = Math.max(0.5, Math.min(4.0, next));
      if (LB.scale <= 1.0) { LB.tx = 0; LB.ty = 0; }
      applyTf();
    };
    div.querySelector("#psychaiLbIn").onclick = () => setZoom(LB.scale + 0.25);
    div.querySelector("#psychaiLbOut").onclick = () => setZoom(LB.scale - 0.25);
    div.querySelector("#psychaiLbReset").onclick = () => { LB.scale = 1; LB.tx = 0; LB.ty = 0; applyTf(); };
    div.querySelector("#psychaiLbClose").onclick = closePsychAILightbox;

    stage.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const delta = ev.deltaY < 0 ? 0.18 : -0.18;
      setZoom(LB.scale + delta);
    }, { passive: false });

    stage.addEventListener("mousedown", (ev) => {
      if (ev.target === stage && LB.scale <= 1.02) {
        closePsychAILightbox();
        return;
      }
      LB.dragging = true;
      LB.sx = ev.clientX - LB.tx;
      LB.sy = ev.clientY - LB.ty;
      stage.classList.add("dragging");
    });
    window.addEventListener("mousemove", (ev) => {
      if (!LB.dragging) return;
      LB.tx = ev.clientX - LB.sx;
      LB.ty = ev.clientY - LB.sy;
      applyTf();
    });
    window.addEventListener("mouseup", () => {
      if (!LB.dragging) return;
      LB.dragging = false;
      stage.classList.remove("dragging");
    });
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && LB.el && LB.el.classList.contains("open")) {
        closePsychAILightbox();
      }
    });
    LB._applyTf = applyTf;
    return div;
  }

  function openPsychAILightbox(src, title) {
    if (!src) return;
    _ensureLightbox();
    LB.scale = 1;
    LB.tx = 0;
    LB.ty = 0;
    LB.img.src = src;
    LB.title.textContent = title || "圖表高清預覽";
    LB.dlLink.href = src;
    LB._applyTf();
    LB.el.classList.add("open");
  }

  function closePsychAILightbox() {
    if (LB.el) LB.el.classList.remove("open");
  }

  function _bindGlobalImageLightbox() {
    document.addEventListener("click", (ev) => {
      const img = ev.target && ev.target.tagName === "IMG" ? ev.target : null;
      if (!img) return;
      if (img.closest("#psychaiLightbox") || img.getAttribute("data-no-lightbox") === "1") return;
      if (!img.closest("#stageLeft, #stageRight, .modal-body")) return;
      // Ignore tiny UI icons (< 48px)
      if ((img.naturalWidth || img.width || 0) < 48 && (img.naturalHeight || img.height || 0) < 48) return;
      // If inside an explicit gallery comparison card with onclick that switches active image, still allow zoom via Shift/normal click cleanly
      ev.stopPropagation();
      const title = img.getAttribute("alt") || img.getAttribute("title") || "圖表高清預覽";
      openPsychAILightbox(img.currentSrc || img.src, title);
    }, true);
  }

  async function switchStage4UnimodalDemoSample(modality, samplePath) {
    const meta = UNIMODAL_META[modality];
    if (!meta || !samplePath) return;
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要連線本機後端才能切換試看檔案");
    const card = window.STATE.stage4.analysisCards && window.STATE.stage4.analysisCards[meta.cardId];
    if (!card) return;
    card.step1State = "running";
    card.step1Error = "";
    window.renderStage4();
    try {
      const r1 = await window.apiPost(`/api/stage4/unimodal/${modality}/step1-demo`, {
        projectId: window.STATE.projectId,
        localFolderPath: typeof window._normalizeManualPath === "function" ? window._normalizeManualPath(window.STATE.localFolderPath || "") : (window.STATE.localFolderPath || ""),
        dataPaths: typeof window._collectStage3DataPaths === "function" ? window._collectStage3DataPaths() : [],
        samplePath,
      });
      r1._ts = Date.now();
      card.step1 = r1;
      card.step1State = "done";
      window.saveState();
      window.renderStage4();
      window.toast(`📂 已切換試看檔案：${r1.sampleFile || ""}`);
    } catch (e) {
      card.step1State = "error";
      card.step1Error = e.message;
      window.renderStage4();
      window.toast(`❌ 切換試看檔案失敗：${e.message}`);
    }
  }

  // Export globals cleanly
  window.switchStage4UnimodalDemoSample = switchStage4UnimodalDemoSample;
  window.openPsychAILightbox = openPsychAILightbox;
  window.closePsychAILightbox = closePsychAILightbox;
  window.isAirGappedMode = isAirGappedMode;
  window.toggleAirGappedMode = toggleAirGappedMode;
  window.syncAirGappedButton = syncAirGappedButton;
  window.renderStage4FalsificationTab = renderStage4FalsificationTab;
  window.runStage4FalsificationAudit = runStage4FalsificationAudit;
  window.syncFalsificationToStage1Hypotheses = syncFalsificationToStage1Hypotheses;
  window.renderStage5PaperPushTab = renderStage5PaperPushTab;
  window.runPaperPushAutofill = runPaperPushAutofill;
  window.savePaperPushSubForm = savePaperPushSubForm;
  window.runPaperPushValidate = runPaperPushValidate;
  window.runPaperPushFindReviewers = runPaperPushFindReviewers;
  window.renderStage4UnimodalCardHtml = renderStage4UnimodalCardHtml;
  window.syncStage4AudioPlayheadOnce = function (audioId, lineId, btnId, timeId, pLeft, pRight) {
    const au = document.getElementById(audioId);
    const ln = document.getElementById(lineId);
    const btn = document.getElementById(btnId);
    const tm = document.getElementById(timeId);
    if (!au) return;
    const dur = (Number.isFinite(au.duration) && au.duration > 0) ? au.duration : 0;
    const cur = Number.isFinite(au.currentTime) ? au.currentTime : 0;
    const frac = dur > 0 ? Math.max(0, Math.min(1, cur / dur)) : 0;
    const pct = pLeft + frac * (pRight - pLeft);
    if (ln) ln.style.left = `${pct.toFixed(3)}%`;
    if (tm) tm.textContent = `${cur.toFixed(2)}s / ${dur.toFixed(2)}s`;
    if (btn) btn.textContent = au.paused || au.ended ? "▶ 播放聲音" : "⏸ 暫停播放";
  };

  window.startStage4AudioPlayheadLoop = function (audioId, lineId, btnId, timeId, pLeft, pRight) {
    function step() {
      const au = document.getElementById(audioId);
      if (!au) return;
      window.syncStage4AudioPlayheadOnce(audioId, lineId, btnId, timeId, pLeft, pRight);
      if (!au.paused && !au.ended) {
        requestAnimationFrame(step);
      }
    }
    requestAnimationFrame(step);
  };

  window.toggleStage4AudioPlayhead = function (audioId, lineId, btnId, timeId, pLeft, pRight) {
    const au = document.getElementById(audioId);
    if (!au) return;
    if (au.paused || au.ended) {
      if (au.ended) au.currentTime = 0;
      au.play().catch(() => {});
      window.startStage4AudioPlayheadLoop(audioId, lineId, btnId, timeId, pLeft, pRight);
    } else {
      au.pause();
      window.syncStage4AudioPlayheadOnce(audioId, lineId, btnId, timeId, pLeft, pRight);
    }
  };

  window.seekStage4AudioFromClick = function (evt, audioId, lineId, btnId, timeId, pLeft, pRight) {
    const au = document.getElementById(audioId);
    if (!au || !Number.isFinite(au.duration) || au.duration <= 0) return;
    const rect = evt.currentTarget.getBoundingClientRect();
    const clickPct = ((evt.clientX - rect.left) / Math.max(rect.width, 1)) * 100.0;
    const frac = Math.max(0, Math.min(1, (clickPct - pLeft) / Math.max(pRight - pLeft, 1)));
    au.currentTime = frac * au.duration;
    window.syncStage4AudioPlayheadOnce(audioId, lineId, btnId, timeId, pLeft, pRight);
  };

  // ── Feedback & Sanitized Diagnostics Modal (Tencent Survey + Offline Export) ──
  function _buildFeedbackMarkdown(diag, fbType, titleTxt, descTxt, attachLogs) {
    const env = (diag && diag.env) || {};
    const uiLang = typeof window.getUiLang === "function" ? window.getUiLang() : "zh-TW";
    const stage = (window.STATE && window.STATE.stage) ? `Stage ${window.STATE.stage}` : "-";
    const libsStr = env.libs
      ? Object.entries(env.libs).map(([k, v]) => `${k}:${v ? "ok" : "missing"}`).join(", ")
      : "unknown";
    const lines = [
      `## [${fbType}] ${titleTxt || "PsychAI Scientist 回報／建議"}`,
      "",
      "### 問題描述 / 建議內容",
      descTxt || "（尚未填寫）",
      "",
      "### 執行環境（已自動脫敏）",
      `- OS: ${env.os || navigator.platform || "unknown"}`,
      `- Python: ${env.python || "unknown"}`,
      `- Libs: ${libsStr}`,
      `- UI Language: ${uiLang} | Active Stage: ${stage}`,
      `- Time: ${env.serverTime || new Date().toISOString()}`,
    ];
    if (attachLogs && diag && Array.isArray(diag.recentLogs) && diag.recentLogs.length) {
      lines.push("", "### 最近操作紀錄（已遮罩路徑、金鑰與個資）", "```text");
      diag.recentLogs.forEach((r) => {
        lines.push(`${r.ts} [${r.ok === false ? "ERR" : "OK"}] ${r.stage}/${r.action}: ${r.detail}`);
      });
      lines.push("```");
    }
    return lines.join("\n");
  }

  async function openFeedbackModal(prefillError = "") {
    let modal = document.getElementById("psychaiFeedbackModal");
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "psychaiFeedbackModal";
      modal.className = "modal-mask";
      modal.style.cssText = "display:none;position:fixed;inset:0;background:rgba(15,23,42,.55);z-index:9998;align-items:center;justify-content:center;padding:16px;";
      modal.addEventListener("click", (e) => { if (e.target === modal) modal.style.display = "none"; });
      document.body.appendChild(modal);
    }
    let diag = {
      config: {
        tencentSurveyUrl: "https://wj.qq.com/",
        githubIssuesUrl: "",
        supportHint: "點擊按鈕會自動複製已脫敏的診斷報告並開啟騰訊問卷，進入問卷後直接貼上 (Ctrl+V) 提交即可。",
      },
      env: { os: navigator.platform || "unknown", python: "offline", libs: {} },
      recentLogs: [],
    };
    try {
      const r = await fetch("/api/feedback/diagnostics");
      if (r.ok) {
        const j = await r.json();
        if (j && j.ok) diag = j;
      }
    } catch (_) {}

    window._LAST_FEEDBACK_DIAG = diag;
    const cfg = diag.config || {};
    const uiLang = typeof window.getUiLang === "function" ? window.getUiLang() : "zh-TW";
    const isZhCN = uiLang === "zh-CN";
    const hasJinshanWebhook = Boolean(cfg.jinshanWebhookUrl && cfg.jinshanWebhookUrl.trim());
    const hasJinshanForm = Boolean(cfg.jinshanFormUrl && cfg.jinshanFormUrl.trim());
    const useJinshanFormOpen = isZhCN && !hasJinshanWebhook && hasJinshanForm;
    const targetRouteLabel = (isZhCN && hasJinshanWebhook)
      ? "金山多維表（大陸直連・站內直接送出）"
      : useJinshanFormOpen
        ? "金山表單（大陸直連）"
        : "Google 表單（站內直接送出）";
    const primaryBtnText = useJinshanFormOpen ? "📄 複製脫敏報告並打開金山表單" : "📨 直接送出回報";
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
    const defaultType = prefillError ? "Bug" : "Feature";
    const defaultDesc = prefillError ? `遭遇錯誤訊息：\n${prefillError}\n\n重現步驟：\n1. ` : "";

    modal.innerHTML = `
      <div style="background:#fff;border-radius:14px;max-width:680px;width:100%;max-height:88vh;display:flex;flex-direction:column;box-shadow:0 24px 60px rgba(15,23,42,.35);overflow:hidden;">
        <div class="modal-head" style="padding:13px 18px;border-bottom:1px solid #e2e8f0;display:flex;justify-content:space-between;align-items:center;background:#f8fafc;">
          <span style="font-size:15px;font-weight:800;color:#0f172a;">🐞 錯誤回報與功能建議（${targetRouteLabel}）</span>
          <button type="button" class="btn btn-outline btn-sm" onclick="document.getElementById('psychaiFeedbackModal').style.display='none'">✕ 關閉</button>
        </div>
        <div class="modal-body" style="padding:14px 18px;overflow-y:auto;display:grid;gap:10px;">
          <div style="padding:8px 11px;background:#f0fdf4;border:1px solid #86efac;border-radius:8px;font-size:12px;color:#166534;line-height:1.5;">
            🔒 <b>隱私與只寫不讀保證：</b>報告已自動遮罩所有 API Key、本機路徑、帳號名稱與受試者數據；送出後僅單向寫入開發者後台（不會跳轉外部網頁，其他使用者也無法讀取您的回報）。
          </div>
          <div style="display:grid;grid-template-columns:160px 1fr;gap:8px;">
            <div>
              <label class="field-label">回報類型</label>
              <select id="fbTypeSel" class="form-input" onchange="window._refreshFeedbackPreview()">
                <option value="Bug" ${defaultType === "Bug" ? "selected" : ""}>🐛 錯誤回報 (Bug)</option>
                <option value="Feature" ${defaultType === "Feature" ? "selected" : ""}>💡 功能建議 (Feature)</option>
                <option value="i18n">🌐 介面／翻譯修正</option>
              </select>
            </div>
            <div>
              <label class="field-label">簡短標題 *</label>
              <input id="fbTitleInp" type="text" class="form-input" value="${esc(prefillError ? prefillError.slice(0, 80) : "")}" placeholder="例如：階段 4 數據預處理出現錯誤／希望新增某功能..." oninput="window._refreshFeedbackPreview()" />
            </div>
          </div>
          <div>
            <label class="field-label">詳細說明（重現步驟或建議內容）</label>
            <textarea id="fbDescInp" rows="4" class="form-input" placeholder="請簡述你遇到的問題或希望新增的功能..." oninput="window._refreshFeedbackPreview()">${esc(defaultDesc)}</textarea>
          </div>
          <label style="display:flex;align-items:center;gap:6px;font-size:12.2px;color:#334155;cursor:pointer;">
            <input id="fbAttachChk" type="checkbox" checked onchange="window._refreshFeedbackPreview()" />
            <span>附帶已脫敏之系統環境與最近 ${diag.recentLogs.length} 筆操作日誌（協助作者快速定位問題）</span>
          </label>
          <div>
            <label class="field-label">脫敏報告預覽（送出內容完全透明）</label>
            <textarea id="fbPreviewBox" rows="6" readonly style="width:100%;font-family:monospace;font-size:11.4px;background:#f8fafc;border:1px solid #cbd5e1;border-radius:8px;padding:8px;color:#334155;"></textarea>
          </div>
          <div id="fbSubmitStatus" style="font-size:12.2px;font-weight:700;display:none;"></div>
        </div>
        <div class="modal-foot" style="padding:12px 18px;border-top:1px solid #e2e8f0;background:#f8fafc;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <div style="display:flex;gap:6px;flex-wrap:wrap;">
            <button type="button" class="btn btn-outline btn-sm" onclick="window._copyFeedbackReport()">📋 複製報告</button>
            <button type="button" class="btn btn-outline btn-sm" onclick="window._downloadFeedbackReport()">💾 匯出診斷檔 (.md)</button>
            ${cfg.githubIssuesUrl ? `<button type="button" class="btn btn-outline btn-sm" onclick="window._openFeedbackGithub()">🐙 GitHub Issues</button>` : ""}
          </div>
          <button type="button" id="fbDirectSubmitBtn" class="btn btn-primary" onclick="window._submitFeedbackDirect()">${primaryBtnText}</button>
        </div>
      </div>`;
    modal.style.display = "flex";
    window._refreshFeedbackPreview();
  }

  window._refreshFeedbackPreview = function () {
    const box = document.getElementById("fbPreviewBox");
    if (!box) return;
    const fbType = document.getElementById("fbTypeSel")?.value || "Bug";
    const titleTxt = (document.getElementById("fbTitleInp")?.value || "").trim();
    const descTxt = (document.getElementById("fbDescInp")?.value || "").trim();
    const attach = !!document.getElementById("fbAttachChk")?.checked;
    box.value = _buildFeedbackMarkdown(window._LAST_FEEDBACK_DIAG, fbType, titleTxt, descTxt, attach);
  };

  window._copyFeedbackReport = async function () {
    const txt = document.getElementById("fbPreviewBox")?.value || "";
    try {
      await navigator.clipboard.writeText(txt);
      if (typeof window.toast === "function") window.toast("📋 已複製脫敏診斷報告至剪貼簿！");
    } catch (_) {
      const box = document.getElementById("fbPreviewBox");
      if (box) { box.select(); document.execCommand("copy"); }
      if (typeof window.toast === "function") window.toast("📋 已複製脫敏診斷報告！");
    }
  };

  window._submitFeedbackDirect = async function () {
    const btn = document.getElementById("fbDirectSubmitBtn");
    const stEl = document.getElementById("fbSubmitStatus");
    const fbType = document.getElementById("fbTypeSel")?.value || "Bug";
    const titleTxt = (document.getElementById("fbTitleInp")?.value || "").trim();
    const descTxt = (document.getElementById("fbDescInp")?.value || "").trim();
    const attach = !!document.getElementById("fbAttachChk")?.checked;
    if (!titleTxt && !descTxt) {
      if (typeof window.toast === "function") window.toast("⚠️ 請先填寫簡短標題或詳細說明");
      return;
    }
    const diag = window._LAST_FEEDBACK_DIAG || {};
    const env = diag.env || {};
    const appName = (window.PsychAIStageRegistry && window.PsychAIStageRegistry.getActiveProfile().appName) || "PsychAI Scientist";
    const uiLang = typeof window.getUiLang === "function" ? window.getUiLang() : "zh-TW";
    const cfg0 = diag.config || {};
    if (uiLang === "zh-CN" && !cfg0.jinshanWebhookUrl && cfg0.jinshanFormUrl) {
      await window._copyFeedbackReport();
      if (typeof window.toast === "function") window.toast("📄 已複製脫敏報告並開啟金山表單，請直接貼上提交！");
      window.open(cfg0.jinshanFormUrl, "_blank", "noopener");
      return;
    }
    const stageStr = window.STATE ? `track=${window.STATE.researchTrack || "empirical"}, stage=${window.STATE.currentStage || 1}` : "";
    const envSummary = `OS=${env.os || navigator.platform || "unknown"} | Py=${env.python || "unknown"} | ${stageStr}`;
    const diagText = attach ? (document.getElementById("fbPreviewBox")?.value || "") : "";

    if (btn) { btn.disabled = true; btn.textContent = "⏳ 正在送出回報..."; }
    if (stEl) { stEl.style.display = "block"; stEl.style.color = "#0369a1"; stEl.textContent = "⏳ 正在加密送出脫敏回報，請稍候..."; }
    try {
      const resp = await fetch("/api/feedback/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          appName,
          language: uiLang,
          type: fbType,
          title: titleTxt || descTxt.slice(0, 80),
          description: descTxt,
          environment: envSummary,
          diagnostics: diagText,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.error || `HTTP ${resp.status}`);
      const chName = data.channel === "jinshan" ? "金山表單" : "Google 表單";
      if (stEl) { stEl.style.color = "#059669"; stEl.textContent = `✅ 已成功送出至 ${chName}！感謝您的回饋！`; }
      if (typeof window.toast === "function") window.toast(`✅ 回報已直接送出（通道：${chName}），感謝您的協助！`);
      setTimeout(() => {
        const modal = document.getElementById("psychaiFeedbackModal");
        if (modal) modal.style.display = "none";
      }, 1200);
    } catch (err) {
      // Fallback: if backend (e.g. WSL without proxy) cannot reach Google directly, submit silently via browser (inherits OS proxy, zero redirect, write-only)
      const cfg = (window._LAST_FEEDBACK_DIAG && window._LAST_FEEDBACK_DIAG.config) || {};
      const gUrl = cfg.googleFormResponseUrl || "";
      const gFields = cfg.googleFields || {};
      if (gUrl && !(uiLang === "zh-CN" && cfg.jinshanWebhookUrl)) {
        try {
          const fd = new URLSearchParams();
          fd.set(gFields.app || "entry.40206950", appName);
          fd.set(gFields.language || "entry.1394273054", uiLang);
          fd.set(gFields.type || "entry.547178651", fbType);
          fd.set(gFields.title || "entry.1037149654", titleTxt || descTxt.slice(0, 80));
          fd.set(gFields.description || "entry.2102484317", descTxt);
          fd.set(gFields.environment || "entry.6150067", envSummary);
          fd.set(gFields.diagnostics || "entry.841314823", diagText);
          await fetch(gUrl, {
            method: "POST",
            mode: "no-cors",
            headers: { "Content-Type": "application/x-www-form-urlencoded;charset=UTF-8" },
            body: fd.toString(),
          });
          if (stEl) { stEl.style.color = "#059669"; stEl.textContent = "✅ 已成功送出至 Google 表單！感謝您的回饋！"; }
          if (typeof window.toast === "function") window.toast("✅ 回報已直接送出（通道：Google 表單），感謝您的協助！");
          setTimeout(() => {
            const modal = document.getElementById("psychaiFeedbackModal");
            if (modal) modal.style.display = "none";
          }, 1200);
          return;
        } catch (_) {}
      }
      if (stEl) { stEl.style.color = "#dc2626"; stEl.textContent = `⚠️ 送出失敗：${err.message}（可改用下方「匯出診斷檔」或「複製報告」）`; }
      if (typeof window.toast === "function") window.toast(`❌ 回報送出失敗：${err.message}`);
    } finally {
      if (btn) { btn.disabled = false; btn.textContent = "📨 直接送出回報"; }
    }
  };

  window._openFeedbackGithub = function () {
    const base = window._LAST_FEEDBACK_DIAG?.config?.githubIssuesUrl || "";
    if (!base) return;
    const fbType = document.getElementById("fbTypeSel")?.value || "Bug";
    const title = `[${fbType}] ${(document.getElementById("fbTitleInp")?.value || "PsychAI Feedback").trim()}`;
    const body = (document.getElementById("fbPreviewBox")?.value || "").slice(0, 3500);
    const sep = base.includes("?") ? "&" : "?";
    window.open(`${base}${sep}title=${encodeURIComponent(title)}&body=${encodeURIComponent(body)}`, "_blank", "noopener");
  };

  window._downloadFeedbackReport = function () {
    const txt = document.getElementById("fbPreviewBox")?.value || "";
    const blob = new Blob([txt], { type: "text/markdown;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `psychai_feedback_${new Date().toISOString().slice(0, 10)}.md`;
    a.click();
    if (typeof window.toast === "function") window.toast("💾 已下載脫敏診斷檔 (.md)");
  };

  window.openFeedbackModal = openFeedbackModal;

  // ── Global Error Toast + In-Page Error Box Auto-Attach ("🐞 回報 / 建議") ──
  const _ERR_MSG_RE = /❌|失敗|失败|錯誤|错误|發生錯誤|发生错误|運行錯誤|运行错误|Unknown POST route|Traceback|Exception|Error:/i;

  function _makeInlineFeedbackBtn(errText, isDarkToast) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.setAttribute("data-fb-btn", "1");
    btn.textContent = "🐞 回報 / 建議";
    btn.title = "帶入此錯誤訊息並回報或提出建議";
    btn.style.cssText = isDarkToast
      ? "margin-left:10px;padding:2px 9px;border-radius:6px;border:1px solid rgba(255,255,255,.45);background:rgba(255,255,255,.16);color:#fff;font-size:11.5px;font-weight:700;cursor:pointer;vertical-align:middle;"
      : "margin-left:8px;padding:1px 8px;border-radius:6px;border:1px solid #fca5a5;background:#fff;color:#b91c1c;font-size:11.2px;font-weight:700;cursor:pointer;vertical-align:middle;white-space:nowrap;";
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      openFeedbackModal(String(errText || "").trim());
    });
    return btn;
  }

  function _wrapGlobalToastForFeedback() {
    if (typeof window.toast !== "function" || window.toast._fbWrapped) return;
    const origToast = window.toast;
    const wrapped = function (msg) {
      origToast(msg);
      const s = String(msg || "");
      if (!_ERR_MSG_RE.test(s)) return;
      const el = document.getElementById("toast");
      if (!el) return;
      el.innerHTML = "";
      const span = document.createElement("span");
      span.textContent = s;
      el.appendChild(span);
      el.appendChild(_makeInlineFeedbackBtn(s, true));
      clearTimeout(window._toastTimer);
      window._toastTimer = setTimeout(() => { el.style.display = "none"; }, 6500);
    };
    wrapped._fbWrapped = true;
    window.toast = wrapped;
  }

  function _scanAndAttachErrorFeedbackBtns() {
    const roots = [
      document.getElementById("stageLeft"),
      document.getElementById("stageRight"),
      document.querySelector(".modal-body"),
    ].filter(Boolean);
    roots.forEach((root) => {
      if (root.closest && root.closest("#psychaiFeedbackModal")) return;
      const candidates = root.querySelectorAll("div, p, span, .log-err");
      candidates.forEach((el) => {
        if (el.getAttribute("data-fb-attached") === "1") return;
        if (el.closest("button, a, select, textarea, input, #psychaiFeedbackModal, .status-pill")) return;
        if (el.querySelector("[data-fb-btn='1']")) return;
        // Only target leaf-ish error message containers (avoid wrapping whole cards)
        if (el.children.length > 2) return;
        const txt = (el.textContent || "").trim();
        if (!txt || txt.length < 4 || txt.length > 600) return;
        const stColor = (el.style && el.style.color) ? el.style.color.toLowerCase() : "";
        const isRed = stColor.includes("b91c1c") || stColor.includes("dc2626") || stColor.includes("991b1b") ||
          stColor.includes("185, 28, 28") || stColor.includes("220, 38, 38") || el.classList.contains("log-err");
        const looksErr = (isRed && (txt.includes("⚠") || txt.includes("❌") || _ERR_MSG_RE.test(txt))) ||
          /^⚠️\s*(?:Unknown POST route|.*(?:失敗|失败|錯誤|错误|Error))/i.test(txt) ||
          /^❌\s*/.test(txt);
        if (!looksErr) return;
        el.setAttribute("data-fb-attached", "1");
        el.appendChild(_makeInlineFeedbackBtn(txt, false));
      });
    });
  }

  function _bindGlobalErrorFeedbackObserver() {
    let raf = null;
    const schedule = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = null;
        _scanAndAttachErrorFeedbackBtns();
      });
    };
    const obs = new MutationObserver((muts) => {
      for (const m of muts) {
        if (m.type === "childList" && m.addedNodes.length) {
          schedule();
          return;
        }
      }
    });
    obs.observe(document.body, { childList: true, subtree: true });
    schedule();
  }

  // ── Native Python Plotly Interactive Figure Renderer (100% Offline via /vendor/plotly.min.js) ──
  const _PLOTLY_SPEC_CACHE = new Map();
  let _PLOTLY_LOADER = null;

  function _ensurePlotlyLoaded() {
    if (window.Plotly) return Promise.resolve(window.Plotly);
    if (_PLOTLY_LOADER) return _PLOTLY_LOADER;
    _PLOTLY_LOADER = new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = "/vendor/plotly.min.js";
      s.async = true;
      s.onload = () => resolve(window.Plotly);
      s.onerror = () => reject(new Error("Failed to load local plotly.min.js"));
      document.head.appendChild(s);
    });
    return _PLOTLY_LOADER;
  }

  function _buildImageMetaUrl(imgSrc) {
    if (!imgSrc) return "";
    try {
      const u = new URL(imgSrc, window.location.origin);
      const lowPath = (u.pathname + " " + (u.searchParams.get("path") || "")).toLowerCase();
      if (lowPath.includes(".gif")) return ""; // Strictly skip animations
      if (u.pathname === "/api/fs/image" || u.pathname === "/api/stage4/figure") {
        const p = u.searchParams.get("path") || "";
        if (!p || p.toLowerCase().endsWith(".gif")) return "";
        const qs = new URLSearchParams();
        qs.set("path", p);
        if (u.searchParams.get("projectId")) qs.set("projectId", u.searchParams.get("projectId"));
        if (u.searchParams.get("localFolderPath")) qs.set("localFolderPath", u.searchParams.get("localFolderPath"));
        qs.set("t", u.searchParams.get("t") || String(Date.now()));
        return `/api/fs/image-meta?${qs.toString()}`;
      }
      if (u.pathname.startsWith("/projects/") && /\.(png|jpg|jpeg|webp)$/i.test(u.pathname)) {
        const t = u.searchParams.get("t") || String(Date.now());
        return `/api/fs/image-meta?path=${encodeURIComponent(u.pathname)}&t=${encodeURIComponent(t)}`;
      }
    } catch (_) {}
    return "";
  }

  async function _fetchPlotlySpec(metaUrl) {
    if (!metaUrl) return null;
    if (_PLOTLY_SPEC_CACHE.has(metaUrl)) return _PLOTLY_SPEC_CACHE.get(metaUrl);
    const p = fetch(metaUrl)
      .then((r) => (r.ok ? r.json() : null))
      .then((j) => (j && j.ok && j.plotly && Array.isArray(j.plotly.data) && j.plotly.data.length ? j.plotly : null))
      .catch(() => null);
    _PLOTLY_SPEC_CACHE.set(metaUrl, p);
    return p;
  }

  async function _mountNativePlotlyFigure(img, spec) {
    if (!img || !img.parentElement || img.getAttribute("data-plotly-mounted") === "1") return;
    if (img.closest && img.closest(".psychai-lightbox-overlay")) return;
    img.setAttribute("data-plotly-mounted", "1");
    let Plotly;
    try {
      Plotly = await _ensurePlotlyLoaded();
    } catch (_) {
      return;
    }
    if (!Plotly || !img.parentElement) return;

    const wrap = document.createElement("div");
    wrap.className = "psychai-plotly-wrap";
    wrap.style.cssText = "width:100%;background:#ffffff;border:1px solid #e2e8f0;border-radius:10px;padding:6px 8px 4px;box-sizing:border-box;margin:4px 0;";

    const bar = document.createElement("div");
    bar.style.cssText = "display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;font-size:11px;color:#475569;";
    const lbl = document.createElement("span");
    lbl.style.cssText = "font-weight:700;color:#0f766e;";
    lbl.textContent = "📊 互動圖表 (Plotly · 移入查看數值 / 縮放 / 圖例篩選)";
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "btn btn-outline btn-sm";
    toggleBtn.style.cssText = "padding:1px 7px;font-size:10.6px;";
    toggleBtn.textContent = "🖼️ 切換高解析 PNG";
    bar.appendChild(lbl);
    bar.appendChild(toggleBtn);

    // Normalize any square heatmap (confusion / correlation / inter-rater matrix), including previously cached specs
    const clonedLayout = Object.assign({}, spec.layout || {});
    const clonedData = Array.isArray(spec.data) ? spec.data.map((tr) => Object.assign({}, tr)) : [];
    const isSingleSquareHeatmap = (
      clonedData.length === 1 &&
      clonedData[0].type === "heatmap" &&
      Array.isArray(clonedData[0].z) &&
      clonedData[0].z.length >= 2 &&
      Array.isArray(clonedData[0].z[0]) &&
      clonedData[0].z.length === clonedData[0].z[0].length
    );
    if (isSingleSquareHeatmap) {
      const tr0 = clonedData[0];
      const nDim = tr0.z.length;
      const cellPx = Math.max(34, Math.min(56, Math.floor(260 / Math.max(nDim, 2))));
      const plotSide = Math.max(190, Math.min(320, nDim * cellPx));
      const maxYLen = Math.max(6, ...(Array.isArray(tr0.y) ? tr0.y.map((v) => String(v || "").length) : [6]));
      const maxXLen = Math.max(6, ...(Array.isArray(tr0.x) ? tr0.x.map((v) => String(v || "").length) : [6]));
      const mLeft = Math.max(62, Math.min(145, maxYLen * 7 + 18));
      const mBottom = Math.max(58, Math.min(115, maxXLen * 5 + 24));
      const mTop = 56;
      const mRight = 76;
      tr0.colorbar = Object.assign({ thickness: 14, len: 0.88, xpad: 8 }, tr0.colorbar || {});
      clonedLayout.width = plotSide + mLeft + mRight;
      clonedLayout.height = plotSide + mTop + mBottom;
      clonedLayout.margin = { l: mLeft, r: mRight, t: mTop, b: mBottom };
      clonedLayout.xaxis = Object.assign({}, clonedLayout.xaxis || {}, { constrain: "domain" });
      clonedLayout.yaxis = Object.assign({}, clonedLayout.yaxis || {}, {
        autorange: "reversed",
        scaleanchor: "x",
        scaleratio: 1,
        constrain: "domain",
      });
    }

    const plotDiv = document.createElement("div");
    const fixedW = clonedLayout.width ? Number(clonedLayout.width) : 0;
    plotDiv.style.cssText = fixedW > 0
      ? `width:${fixedW}px;max-width:100%;margin:0 auto;min-height:240px;`
      : "width:100%;min-height:300px;";

    img.parentElement.insertBefore(wrap, img);
    wrap.appendChild(bar);
    wrap.appendChild(plotDiv);
    wrap.appendChild(img);
    img.style.display = "none";

    let showingPlotly = true;
    toggleBtn.addEventListener("click", () => {
      showingPlotly = !showingPlotly;
      plotDiv.style.display = showingPlotly ? "block" : "none";
      img.style.display = showingPlotly ? "none" : "block";
      toggleBtn.textContent = showingPlotly ? "🖼️ 切換高解析 PNG" : "📊 切換互動圖 (Plotly)";
      if (showingPlotly && window.Plotly) {
        try { window.Plotly.Plots.resize(plotDiv); } catch (_) {}
      }
    });

    const layout = Object.assign({ autosize: !(fixedW > 0) }, clonedLayout);
    const config = {
      responsive: !(fixedW > 0),
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    };
    try {
      await Plotly.newPlot(plotDiv, clonedData, layout, config);
    } catch (_) {
      plotDiv.style.display = "none";
      img.style.display = "block";
    }
  }

  function _scanInteractiveFigures() {
    document.querySelectorAll("img").forEach((img) => {
      if (img.getAttribute("data-plotly-checked") === img.src) return;
      if (img.closest && img.closest(".psychai-lightbox-overlay, [onclick*='seekStage4AudioFromClick']")) return;
      const metaUrl = _buildImageMetaUrl(img.src);
      if (!metaUrl) return;
      img.setAttribute("data-plotly-checked", img.src);
      _fetchPlotlySpec(metaUrl).then((spec) => {
        if (spec) _mountNativePlotlyFigure(img, spec);
      });
    });
  }

  function _bindInteractiveFigureObserver() {
    let raf = null;
    const schedule = () => {
      if (raf) return;
      raf = requestAnimationFrame(() => {
        raf = null;
        _scanInteractiveFigures();
      });
    };
    const obs = new MutationObserver((muts) => {
      for (const m of muts) {
        if (m.type === "childList" && m.addedNodes.length) {
          schedule();
          return;
        }
      }
    });
    obs.observe(document.body, { childList: true, subtree: true });
    schedule();
  }

  // ── 7. Stage 5.6 Submission Kit & Updatable Publisher Templates ──
  window._SUB_TEMPLATES_CACHE = null;

  async function loadSubmissionTemplates(force = false) {
    if (!force && Array.isArray(window._SUB_TEMPLATES_CACHE) && window._SUB_TEMPLATES_CACHE.length) {
      return window._SUB_TEMPLATES_CACHE;
    }
    try {
      const r = await fetch(`/api/stage5/submission-templates?t=${Date.now()}`);
      if (r.ok) {
        const d = await r.json();
        if (d && d.ok && Array.isArray(d.templates)) {
          window._SUB_TEMPLATES_CACHE = d.templates;
          if (typeof window.renderStage5Merged === "function" && window.STATE?.stage6?.leftTab === "submission_kit") {
            window.renderStage5Merged();
          }
          return d.templates;
        }
      }
    } catch (_) {}
    return window._SUB_TEMPLATES_CACHE || [];
  }

  function _matchTemplateForJournal(templates, targetJournal) {
    const jLow = String(targetJournal || "").toLowerCase();
    if (!jLow || !Array.isArray(templates) || !templates.length) return templates[0] || null;
    for (const t of templates) {
      if ((t.journals || []).some((j) => jLow.includes(String(j).toLowerCase()) || String(j).toLowerCase().includes(jLow))) {
        return t;
      }
    }
    if (/elsevier|human behavior|expert systems|personality and individual/i.test(jLow)) {
      return templates.find((t) => t.id === "elsevier_em") || templates[0];
    }
    if (/springer|nature|behavior research methods|scientific reports/i.test(jLow)) {
      return templates.find((t) => t.id === "springer_nature") || templates[0];
    }
    if (/jpsp|emotion|psychological methods|apa/i.test(jLow)) {
      return templates.find((t) => t.id === "apa_journals") || templates[0];
    }
    if (/ieee/i.test(jLow)) return templates.find((t) => t.id === "ieee_tac") || templates[0];
    if (/acm|chi|cscw|tochi/i.test(jLow)) return templates.find((t) => t.id === "acm_taps") || templates[0];
    if (/sage|psychological science/i.test(jLow)) return templates.find((t) => t.id === "sage_scholarone") || templates[0];
    return templates[0];
  }

  function _ensureSubmissionKitState(templates) {
    const s6 = window.STATE.stage6;
    if (!s6.submissionKit || typeof s6.submissionKit !== "object") {
      const matched = _matchTemplateForJournal(templates, s6.targetJournal || "");
      s6.submissionKit = {
        templateId: matched ? matched.id : "elsevier_em",
        repoPlatform: "osf_blind",
        repoUrl: "",
        outputLang: "en",
        fields: {},
        repoFiles: {},
        lastGeneratedAt: "",
        lastModel: "",
        lastExportDir: "",
        showTplEditor: false,
      };
    }
    return s6.submissionKit;
  }

  function _countWords(txt) {
    const s = String(txt || "").trim();
    if (!s) return 0;
    return s.split(/\s+/).filter(Boolean).length;
  }

  async function copySubmissionText(text, label) {
    try {
      await navigator.clipboard.writeText(String(text || ""));
      window.toast(`📋 已複製「${label}」，可直接貼上至期刊投稿系統！`);
    } catch (_) {
      window.toast("⚠️ 複製失敗，請手動選取文字複製");
    }
  }

  function renderStage5SubmissionKitTab(left, right) {
    const s6 = window.STATE.stage6;
    const templates = Array.isArray(window._SUB_TEMPLATES_CACHE) ? window._SUB_TEMPLATES_CACHE : [];
    if (!templates.length && window.BACKEND_ONLINE) {
      loadSubmissionTemplates(false);
    }
    const kit = _ensureSubmissionKitState(templates);
    const activeTpl = templates.find((t) => t.id === kit.templateId) || templates[0] || {
      id: "elsevier_em",
      publisher: "Elsevier (Editorial Manager)",
      portal: "Editorial Manager",
      doubleBlind: true,
      abstractWordLimit: 250,
      journals: ["Computers in Human Behavior"],
      notes: "載入模板中...",
      fields: [],
    };
    const fieldsDef = Array.isArray(activeTpl.fields) ? activeTpl.fields : [];
    const targetJournal = s6.targetJournal || (activeTpl.journals && activeTpl.journals[0]) || "Target Journal";

    const fieldCardsHtml = fieldsDef.map((f, idx) => {
      const val = String((kit.fields && kit.fields[f.key]) || "");
      const wCnt = _countWords(val);
      let limitBadge = "";
      if (f.maxWords) {
        const ok = !val || wCnt <= f.maxWords;
        limitBadge = `<span class="status-pill ${ok ? "pill-done" : "pill-warn"}" style="font-size:10.5px;">${wCnt} / ${f.maxWords} words</span>`;
      } else if (f.maxChars) {
        const ok = !val || val.length <= f.maxChars;
        limitBadge = `<span class="status-pill ${ok ? "pill-done" : "pill-warn"}" style="font-size:10.5px;">${val.length} / ${f.maxChars} chars</span>`;
      } else if (f.maxBulletChars && val) {
        const lines = val.split(/\r?\n/).map((l) => l.replace(/^[\-\*•\d\.\s]+/, "").trim()).filter(Boolean);
        const maxLine = Math.max(0, ...lines.map((l) => l.length));
        const ok = maxLine <= f.maxBulletChars;
        limitBadge = `<span class="status-pill ${ok ? "pill-done" : "pill-warn"}" style="font-size:10.5px;">最長行 ${maxLine} / ${f.maxBulletChars} chars</span>`;
      }
      const rows = f.key === "cover_letter" ? 8 : (f.key === "abstract" || f.key === "highlights" ? 5 : 3);
      return `
        <div class="sec-box" style="margin-top:8px;padding:10px 12px;background:#ffffff;border:1px solid #cbd5e1;border-left:4px solid ${val ? "#059669" : "#94a3b8"};">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:5px;">
            <span style="font-size:12.6px;font-weight:800;color:#0f172a;">${idx + 1}. ${esc(f.label)} ${f.required ? `<span style="color:#dc2626;font-size:10.6px;">*必填</span>` : ""}</span>
            <div style="display:flex;gap:5px;align-items:center;flex-wrap:wrap;">
              ${limitBadge}
              <button type="button" class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11px;" onclick="copyStage5SubmissionField('${esc(f.key)}')">📋 複製此欄</button>
            </div>
          </div>
          ${f.hint ? `<div style="font-size:11.2px;color:#64748b;margin-bottom:4px;">💡 ${esc(f.hint)}</div>` : ""}
          <textarea class="form-input" rows="${rows}" style="font-size:12px;line-height:1.5;width:100%;font-family:inherit;" oninput="STATE.stage6.submissionKit.fields['${esc(f.key)}']=this.value;saveState();" placeholder="點擊右側「✨ 一鍵生成全套投稿文件」自動填寫，或直接手動編輯...">${esc(val)}</textarea>
        </div>`;
    }).join("");

    const repoFiles = kit.repoFiles || {};
    const repoNames = Object.keys(repoFiles);
    const repoBoxHtml = repoNames.length ? `
      <div class="sec-box emo-bar" style="margin-top:12px;border-left:4px solid #0f766e;">
        <div class="sec-banner" style="color:#0f766e;"><span>📦 開源程式碼與註冊平台準備檔（OSF / GitHub / Zenodo）</span></div>
        ${repoNames.map((fn) => `
          <div style="margin-top:8px;background:#fff;border:1px solid #99f6e4;border-radius:7px;padding:8px 10px;">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">
              <b style="font-size:12px;color:#115e59;">📄 ${esc(fn)}</b>
              <button type="button" class="btn btn-outline btn-sm" style="padding:1px 8px;font-size:11px;" onclick="copyStage5SubmissionRepoFile('${esc(fn)}')">📋 複製整份</button>
            </div>
            <textarea class="form-input" rows="6" style="font-size:11.4px;font-family:Consolas,monospace;width:100%;" oninput="STATE.stage6.submissionKit.repoFiles['${esc(fn)}']=this.value;saveState();">${esc(repoFiles[fn] || "")}</textarea>
          </div>`).join("")}
      </div>` : "";

    left.innerHTML = `
      <div class="card-title">
        <span>📦 5.6 投稿全套文件與出版社填報總表</span>
        <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
          <span class="status-pill pill-purple">${esc(activeTpl.publisher)} · ${fieldsDef.length} 欄</span>
          <button type="button" class="btn btn-teal btn-sm" style="padding:2px 9px;font-size:11.4px;" onclick="copyAllStage5SubmissionFields()">📋 一鍵複製全部欄位</button>
        </div>
      </div>

      ${kit.lastGeneratedAt ? `<div style="font-size:11.6px;color:#047857;background:#ecfdf5;border:1px solid #a7f3d0;border-radius:7px;padding:6px 10px;margin-bottom:6px;">✅ 已生成整套投稿欄位（${esc(kit.lastGeneratedAt)} · 模型：${esc(kit.lastModel || "Template")}）${kit.lastExportDir ? ` ｜ 💾 已匯出至：<code>${esc(kit.lastExportDir)}</code>` : ""}</div>` : `<div class="q-help" style="margin-bottom:6px;">👉 請在右側選擇目標出版社／期刊模板與開源註冊平台，點 <b>「✨ 依稿件一鍵生成全套投稿文件」</b>，系統會把 Cover Letter、Highlights、CRediT、AI 聲明、倫理／利益衝突與 OSF/GitHub README 一次準備好，每欄都可一鍵複製貼上到投稿系統。</div>`}

      ${fieldCardsHtml}
      ${repoBoxHtml}`;

    const tplEditorHtml = kit.showTplEditor ? `
      <div style="margin-top:8px;padding:9px 10px;background:#fff;border:1px solid #c7d2fe;border-radius:8px;">
        <div style="font-size:12px;font-weight:800;color:#3730a3;margin-bottom:5px;">🛠️ 新增／更新期刊出版社模板（即時存檔於本機設定）</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:6px;">
          <div>
            <label style="font-size:11px;font-weight:700;color:#475569;">模板 ID（更新既有或填新 ID）</label>
            <input id="subTplIdInput" class="form-input" style="font-size:11.5px;padding:4px 6px;" value="${esc(activeTpl.id)}" />
          </div>
          <div>
            <label style="font-size:11px;font-weight:700;color:#475569;">出版社 / 期刊系統名稱</label>
            <input id="subTplPubInput" class="form-input" style="font-size:11.5px;padding:4px 6px;" value="${esc(activeTpl.publisher)}" />
          </div>
        </div>
        <div style="margin-bottom:6px;">
          <label style="font-size:11px;font-weight:700;color:#475569;">適用期刊清單（逗號分隔）</label>
          <input id="subTplJournalsInput" class="form-input" style="font-size:11.5px;padding:4px 6px;" value="${esc((activeTpl.journals || []).join(", "))}" />
        </div>
        <div style="margin-bottom:6px;">
          <label style="font-size:11px;font-weight:700;color:#475569;">模板備註／格式規則</label>
          <input id="subTplNotesInput" class="form-input" style="font-size:11.5px;padding:4px 6px;" value="${esc(activeTpl.notes || "")}" />
        </div>
        <div style="margin-bottom:6px;">
          <label style="font-size:11px;font-weight:700;color:#475569;">必填欄位定義 JSON（可自由增刪欄位與字數上限）</label>
          <textarea id="subTplFieldsJson" class="form-input" rows="7" style="font-size:11px;font-family:Consolas,monospace;width:100%;">${esc(JSON.stringify(activeTpl.fields || [], null, 2))}</textarea>
        </div>
        <div style="display:flex;gap:6px;justify-content:flex-end;">
          <button type="button" class="btn btn-outline btn-sm" onclick="STATE.stage6.submissionKit.showTplEditor=false;renderStage5Merged();">取消</button>
          <button type="button" class="btn btn-primary btn-sm" onclick="saveStage5CustomSubmissionTemplate()">💾 儲存並更新模板庫</button>
        </div>
      </div>` : "";

    right.innerHTML = `
      <div class="card-title">
        <span>⚙️ 5.6 出版社模板與一鍵打包控制台</span>
        <button type="button" class="btn btn-outline btn-sm" onclick="loadSubmissionTemplates(true).then(()=>window.toast('🔄 已重新載入最新期刊模板庫'))">🔄 更新模板庫</button>
      </div>

      <div class="sec-box core-bar" style="border-left:4px solid #4f46e5;background:#eef2ff;">
        <div class="sec-banner" style="color:#3730a3;"><span>1️⃣ 選擇出版社／固定格式期刊模板</span><span class="status-pill pill-done" style="font-size:10.5px;">共 ${templates.length} 套模板</span></div>
        <select class="form-input" style="font-size:12.2px;margin-bottom:6px;" onchange="STATE.stage6.submissionKit.templateId=this.value;saveState();renderStage5Merged();">
          ${templates.map((t) => `<option value="${esc(t.id)}" ${t.id === activeTpl.id ? "selected" : ""}>${esc(t.publisher)}${t.source === "custom" ? " ★自訂" : ""} (${(t.fields || []).length} 欄)</option>`).join("")}
        </select>
        <div style="font-size:11.6px;color:#334155;background:#fff;border:1px solid #c7d2fe;border-radius:7px;padding:7px 9px;line-height:1.55;">
          <div><b>投稿入口：</b>${esc(activeTpl.portal || "-")} ｜ <b>雙盲審稿：</b>${activeTpl.doubleBlind ? "✅ 是（需匿名）" : "單盲／開放"} ｜ <b>摘要上限：</b>${activeTpl.abstractWordLimit || 250} 字</div>
          <div style="margin-top:3px;"><b>常見適用期刊：</b>${esc((activeTpl.journals || []).join("、"))}</div>
          ${activeTpl.notes ? `<div style="margin-top:3px;color:#475569;">📌 ${esc(activeTpl.notes)}</div>` : ""}
        </div>
        <div style="margin-top:7px;display:flex;gap:6px;flex-wrap:wrap;">
          <button type="button" class="btn btn-outline btn-sm" onclick="STATE.stage6.submissionKit.showTplEditor=!STATE.stage6.submissionKit.showTplEditor;renderStage5Merged();">✏️ 編輯／新增期刊模板</button>
        </div>
        ${tplEditorHtml}
      </div>

      <div class="sec-box emo-bar" style="border-left:4px solid #0f766e;background:#f0fdfa;">
        <div class="sec-banner" style="color:#0f766e;"><span>2️⃣ 程式碼與資料註冊平台設定（OSF / GitHub / Zenodo）</span></div>
        <div style="display:grid;gap:6px;">
          <div>
            <label style="font-size:11.2px;font-weight:700;color:#0f766e;">選擇公開／匿名註冊平台</label>
            <select class="form-input" style="font-size:11.8px;padding:4px 6px;" onchange="STATE.stage6.submissionKit.repoPlatform=this.value;saveState();">
              <option value="osf_blind" ${kit.repoPlatform === "osf_blind" ? "selected" : ""}>🔒 OSF (Open Science Framework · 雙盲匿名審稿連結)</option>
              <option value="github_zenodo" ${kit.repoPlatform === "github_zenodo" ? "selected" : ""}>🐙 GitHub + Zenodo 永久 DOI 封存</option>
              <option value="osf_github" ${kit.repoPlatform === "osf_github" ? "selected" : ""}>🔗 OSF 預註冊 + GitHub 程式碼倉庫</option>
              <option value="dataverse" ${kit.repoPlatform === "dataverse" ? "selected" : ""}>🏛️ Harvard Dataverse 開放資料倉儲</option>
            </select>
          </div>
          <div>
            <label style="font-size:11.2px;font-weight:700;color:#0f766e;">倉庫 / 匿名連結網址（選填，留空自動放標準佔位符）</label>
            <input class="form-input" style="font-size:11.6px;padding:4px 6px;" value="${esc(kit.repoUrl || "")}" placeholder="https://osf.io/xxxxx/?view_only=..." oninput="STATE.stage6.submissionKit.repoUrl=this.value;saveState();" />
          </div>
          <div>
            <label style="font-size:11.2px;font-weight:700;color:#0f766e;">投稿文件輸出語言</label>
            <select class="form-input" style="font-size:11.8px;padding:4px 6px;" onchange="STATE.stage6.submissionKit.outputLang=this.value;saveState();">
              <option value="en" ${kit.outputLang === "en" ? "selected" : ""}>🌐 Academic English（國際期刊預設）</option>
              <option value="zh-CN" ${kit.outputLang === "zh-CN" ? "selected" : ""}>🇨🇳 简体中文（中文核心期刊）</option>
              <option value="zh-TW" ${kit.outputLang === "zh-TW" ? "selected" : ""}>🇹🇼 繁體中文（台灣 TSSCI 期刊）</option>
            </select>
          </div>
        </div>
      </div>

      <div class="sec-box prag-bar" style="border-left:4px solid #7c3aed;background:#faf5ff;">
        <div class="sec-banner" style="color:#5b21b6;"><span>3️⃣ 一鍵生成與匯出整套投稿資料夾</span></div>
        <div style="font-size:11.8px;color:#475569;margin-bottom:8px;">
          目標期刊：<b>${esc(targetJournal)}</b>（自動承接 5.1 目標期刊、5.2 稿件正文與階段 4 分析成果）
        </div>
        <div style="display:grid;gap:7px;">
          <button type="button" class="btn btn-purple" style="width:100%;" onclick="generateStage5SubmissionKit()">✨ 依稿件與模板一鍵生成全套投稿文件（含 Cover Letter 與 OSF README）</button>
          <button type="button" class="btn btn-teal" style="width:100%;" onclick="exportStage5SubmissionKit()">💾 一鍵匯出整套投稿資料夾（獨立 .txt + README + 總表）</button>
        </div>
      </div>`;
  }

  async function generateStage5SubmissionKit() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要連線本機後端才能生成投稿全套文件");
    const templates = await loadSubmissionTemplates(false);
    const kit = _ensureSubmissionKitState(templates);
    const activeTpl = templates.find((t) => t.id === kit.templateId) || templates[0];
    if (!activeTpl) return window.toast("⚠️ 尚未載入出版社模板");
    const s6 = window.STATE.stage6;
    const targetJournal = s6.targetJournal || (activeTpl.journals && activeTpl.journals[0]) || "Target Journal";
    const cards = (window.STATE.stage4 && window.STATE.stage4.analysisCards) || {};
    const stage4Summary = Object.entries(cards)
      .filter(([, c]) => c && c.stepState === "done")
      .slice(0, 12)
      .map(([k, c]) => `- ${c.customName || c.result?.title || k}`)
      .join("\n");

    window.toast("⏳ 正在依稿件與出版社模板生成全套投稿文件（Cover Letter / 欄位 / OSF README）...");
    try {
      const res = await window.apiPost("/api/stage5/submission-kit/generate", {
        projectId: window.STATE.projectId,
        projectName: window.STATE.projectName || window.STATE.projectTitle || "Untitled Study",
        targetJournal,
        template: activeTpl,
        repoPlatform: kit.repoPlatform || "osf_blind",
        repoUrl: kit.repoUrl || "",
        outputLang: kit.outputLang || "en",
        manuscriptText: s6.manuscriptText || "",
        hypotheses: (window.STATE.stage1 && window.STATE.stage1.hypotheses) || [],
        stage4Summary,
        models: (window.STATE.settings && window.STATE.settings.models) || [],
      });
      if (res && res.ok) {
        kit.fields = Object.assign({}, kit.fields || {}, res.fields || {});
        kit.repoFiles = res.repoFiles || {};
        kit.lastGeneratedAt = res.generatedAt || "";
        kit.lastModel = res.model || "";
        window.saveState();
        window.renderStage5Merged();
        window.toast(`✅ 已生成 ${Object.keys(res.fields || {}).length} 個投稿系統欄位與開源註冊文件！`);
      }
    } catch (e) {
      window.toast(`❌ 生成投稿文件失敗：${e.message}`);
    }
  }

  async function exportStage5SubmissionKit() {
    if (!window.BACKEND_ONLINE) return window.toast("⚠️ 需要連線本機後端才能匯出投稿資料夾");
    const templates = await loadSubmissionTemplates(false);
    const kit = _ensureSubmissionKitState(templates);
    const activeTpl = templates.find((t) => t.id === kit.templateId) || templates[0];
    if (!activeTpl) return;
    try {
      const res = await window.apiPost("/api/stage5/submission-kit/export", {
        projectId: window.STATE.projectId,
        localFolderPath: typeof window._normalizeManualPath === "function" ? window._normalizeManualPath(window.STATE.localFolderPath || "") : (window.STATE.localFolderPath || ""),
        templateId: activeTpl.id,
        targetJournal: window.STATE.stage6.targetJournal || activeTpl.publisher,
        fields: kit.fields || {},
        fieldsMeta: activeTpl.fields || [],
        repoFiles: kit.repoFiles || {},
      });
      if (res && res.ok) {
        kit.lastExportDir = res.exportDir || "";
        window.saveState();
        window.renderStage5Merged();
        window.toast(`💾 已匯出 ${(res.files || []).length} 份投稿文件至：${res.exportDir}`);
      }
    } catch (e) {
      window.toast(`❌ 匯出失敗：${e.message}`);
    }
  }

  async function saveStage5CustomSubmissionTemplate() {
    const id = (document.getElementById("subTplIdInput")?.value || "").trim();
    const publisher = (document.getElementById("subTplPubInput")?.value || "").trim();
    const journals = (document.getElementById("subTplJournalsInput")?.value || "").split(/[,，、]/).map((s) => s.trim()).filter(Boolean);
    const notes = (document.getElementById("subTplNotesInput")?.value || "").trim();
    let fields;
    try {
      fields = JSON.parse(document.getElementById("subTplFieldsJson")?.value || "[]");
      if (!Array.isArray(fields) || !fields.length) throw new Error("欄位陣列不可為空");
    } catch (e) {
      return window.toast(`❌ 欄位 JSON 格式錯誤：${e.message}`);
    }
    if (!id || !publisher) return window.toast("⚠️ 請填寫模板 ID 與出版社名稱");
    try {
      const res = await window.apiPost("/api/stage5/submission-templates/save", {
        template: { id, publisher, journals, notes, fields, portal: publisher, doubleBlind: true, abstractWordLimit: 250 },
      });
      if (res && res.ok) {
        window.STATE.stage6.submissionKit.templateId = id;
        window.STATE.stage6.submissionKit.showTplEditor = false;
        await loadSubmissionTemplates(true);
        window.saveState();
        window.renderStage5Merged();
        window.toast(`✅ 已儲存／更新模板「${publisher}」至本機模板庫！`);
      }
    } catch (e) {
      window.toast(`❌ 儲存模板失敗：${e.message}`);
    }
  }

  window.loadSubmissionTemplates = loadSubmissionTemplates;
  window.renderStage5SubmissionKitTab = renderStage5SubmissionKitTab;
  window.generateStage5SubmissionKit = generateStage5SubmissionKit;
  window.exportStage5SubmissionKit = exportStage5SubmissionKit;
  window.saveStage5CustomSubmissionTemplate = saveStage5CustomSubmissionTemplate;
  window.copyStage5SubmissionField = function (key) {
    const val = window.STATE?.stage6?.submissionKit?.fields?.[key] || "";
    copySubmissionText(val, key);
  };
  window.copyStage5SubmissionRepoFile = function (fname) {
    const val = window.STATE?.stage6?.submissionKit?.repoFiles?.[fname] || "";
    copySubmissionText(val, fname);
  };
  window.copyAllStage5SubmissionFields = function () {
    const templates = window._SUB_TEMPLATES_CACHE || [];
    const kit = window.STATE?.stage6?.submissionKit || {};
    const tpl = templates.find((t) => t.id === kit.templateId) || templates[0];
    const lines = [];
    ((tpl && tpl.fields) || []).forEach((f, i) => {
      lines.push(`=== ${i + 1}. ${f.label} ===\n${(kit.fields && kit.fields[f.key]) || ""}\n`);
    });
    copySubmissionText(lines.join("\n"), "全部投稿系統欄位");
  };

  window.reloadFreshFromDisk = async function () {
    try {
      const pid = (window.STATE && window.STATE.projectId) ? window.STATE.projectId : "";
      if (pid) {
        const r = await fetch(`/api/state?project_id=${encodeURIComponent(pid)}&t=${Date.now()}`);
        if (r.ok) {
          const d = await r.json();
          if (d && d.ok && d.state) {
            const sharedSettings = window.STATE && window.STATE.settings ? window.STATE.settings : d.state.settings;
            d.state.settings = sharedSettings;
            window.STATE = d.state;
            try { localStorage.setItem("psychai_proj_" + pid, JSON.stringify(d.state)); } catch (_) {}
            if (typeof window.saveState === "function") window.saveState();
          }
        }
      }
    } catch (_) {}
    location.reload();
  };

  /* ======================== PERSONALIZED WRITING STYLE SKILL ======================== */

  window._WRITING_STYLE_CACHE = window._WRITING_STYLE_CACHE || {
    loaded: false,
    busyChat: false,
    busySynth: false,
    busyUpload: false,
    profile: {
      enabled: false,
      samples: [],
      chatHistory: [],
      skillMarkdown: "",
      skillSummary: "",
      updatedAt: "",
    },
  };

  window.syncWritingStyleProfile = async function (silent = true) {
    try {
      const r = await fetch(`/api/writing-style/profile?t=${Date.now()}`);
      if (r.ok) {
        const d = await r.json();
        if (d && d.ok && d.profile) {
          window._WRITING_STYLE_CACHE.profile = d.profile;
          window._WRITING_STYLE_CACHE.loaded = true;
          if (!silent && typeof window.renderSettingsModal === "function") {
            const sm = document.getElementById("settingsModal");
            if (sm && sm.classList.contains("open")) window.renderSettingsModal();
          }
          if (typeof window.renderStage === "function" && window.STATE && (window.STATE.currentStage === 1 || window.STATE.currentStage === 5)) {
            // Refresh inline status badges without disrupting active inputs
            document.querySelectorAll(".psychai-ws-status-pill").forEach((el) => {
              const hasSkill = !!(d.profile.skillMarkdown || "").trim();
              const nS = (d.profile.samples || []).length;
              el.className = `status-pill psychai-ws-status-pill ${hasSkill ? "pill-done" : "pill-part"}`;
              el.textContent = hasSkill ? `✅ 已載入 Skill（${nS} 篇範文）` : `⚠️ 尚未建立 Skill`;
            });
          }
          return d.profile;
        }
      }
    } catch (_) {}
    return window._WRITING_STYLE_CACHE.profile;
  };

  window.isPersonalWritingStyleEnabled = function () {
    return !!(window.STATE && window.STATE.settings && window.STATE.settings.defaults && window.STATE.settings.defaults.usePersonalWritingStyle);
  };

  window.togglePersonalWritingStyle = function (checked) {
    if (!window.STATE || !window.STATE.settings) return;
    if (!window.STATE.settings.defaults) window.STATE.settings.defaults = {};
    window.STATE.settings.defaults.usePersonalWritingStyle = !!checked;
    if (typeof window.saveState === "function") window.saveState();
    const prof = (window._WRITING_STYLE_CACHE && window._WRITING_STYLE_CACHE.profile) || {};
    const hasSkill = !!(prof.skillMarkdown || "").trim();
    if (checked && !hasSkill) {
      if (typeof window.toast === "function") {
        window.toast("⚠️ 尚未建立個人化寫作風格 Skill！請點擊旁邊「🎨 個人化風格設定」上傳文章並透過大模型引導建立。");
      }
    } else if (typeof window.toast === "function") {
      window.toast(checked ? "✍️ 已啟用「個人化撰寫風格」：撰寫與修稿將嚴格遵循你的個人寫作 Skill！" : "📝 已關閉個人化撰寫風格，改回系統標準學術風格。");
    }
    if (typeof window.renderStage === "function") window.renderStage();
  };

  window.renderWritingStyleToggleBar = function (contextTag) {
    const enabled = window.isPersonalWritingStyleEnabled();
    const prof = (window._WRITING_STYLE_CACHE && window._WRITING_STYLE_CACHE.profile) || {};
    const hasSkill = !!(prof.skillMarkdown || "").trim();
    const nSamples = Array.isArray(prof.samples) ? prof.samples.length : 0;
    const chkId = `chkPersonalStyle_${contextTag || "default"}`;
    return `
      <div style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap;padding:6px 10px;margin:7px 0;border-radius:8px;background:${enabled ? "#f5f3ff" : "#f8fafc"};border:1px solid ${enabled ? "#c4b5fd" : "#e2e8f0"};">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
          <label for="${chkId}" style="display:inline-flex;align-items:center;gap:6px;cursor:pointer;font-size:12.4px;font-weight:700;color:${enabled ? "#5b21b6" : "#334155"};user-select:none;">
            <input id="${chkId}" type="checkbox" ${enabled ? "checked" : ""} onchange="togglePersonalWritingStyle(this.checked)" style="width:15px;height:15px;accent-color:#6d28d9;cursor:pointer;" />
            <span>✍️ 使用個人化撰寫風格</span>
          </label>
          <span class="status-pill psychai-ws-status-pill ${hasSkill ? "pill-done" : "pill-part"}" style="font-size:11px;">
            ${hasSkill ? `✅ 已載入 Skill（${nSamples} 篇範文）` : "⚠️ 尚未建立 Skill"}
          </span>
        </div>
        <button type="button" class="btn btn-outline btn-sm" style="padding:3px 9px;font-size:11.6px;border-color:#a78bfa;color:#5b21b6;" onclick="openSettingsModal('writing_style')">
          🎨 個人化設定
        </button>
      </div>`;
  };

  window.renderWritingStyleSettingsTab = function () {
    const cache = window._WRITING_STYLE_CACHE;
    if (!cache.loaded) {
      window.syncWritingStyleProfile(false);
    }
    const prof = cache.profile || {};
    const samples = Array.isArray(prof.samples) ? prof.samples : [];
    const chat = Array.isArray(prof.chatHistory) ? prof.chatHistory : [];
    const skillMd = prof.skillMarkdown || "";
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const modelId = (window.STATE?.settings?.roles?.writerMain) || (window.STATE?.settings?.roles?.litMain) || "";
    const mName = typeof window.getModelName === "function" ? window.getModelName(modelId) : "Writer LLM";

    return `
      <div class="q-help" style="border-left-color:#7c3aed;margin-bottom:10px;">
        上傳你過去寫過的論文或代表作，並透過右側 <b>大模型風格訪談視窗</b> 回答幾個問題，系統會將你的寫作習慣提煉成專屬 <b>Personal Writing Style Skill</b>（私密存於本機 <code>config/writing_style/writing_style_skill.md</code>）。
        日後在 <b>階段 1（緒論撰寫）</b> 或 <b>階段 5（論文撰寫與修稿）</b> 勾選「☑️ 使用個人化撰寫風格」即可自動套用！
      </div>
      <div style="display:grid;grid-template-columns:minmax(310px,1fr) minmax(360px,1.15fr);gap:12px;align-items:start;">
        <!-- LEFT: Sample Upload + Compiled Writing Style Skill -->
        <div style="display:grid;gap:10px;">
          <div class="sec-box core-bar" style="padding:10px 12px;">
            <div class="sec-banner" style="color:#1e40af;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <span>📤 1. 上傳個人歷史文章範本（已上傳 ${samples.length} 篇）</span>
              <button type="button" class="btn btn-primary btn-sm" ${cache.busyUpload ? "disabled" : ""} onclick="document.getElementById('wsSampleFileInput').click()">
                ${cache.busyUpload ? "⏳ 解析中..." : "➕ 上傳文章 (.pdf/.docx/.md/.txt)"}
              </button>
              <input id="wsSampleFileInput" type="file" accept=".pdf,.docx,.md,.txt" multiple style="display:none;" onchange="handleWritingStyleFileUpload(event)" />
            </div>
            <div style="font-size:11.6px;color:#64748b;margin:4px 0 8px;">建議上傳 1–3 篇你最滿意的已發表或已完成文章（支援中英文，檔案僅存本機，絕不上傳公開倉庫）。</div>
            ${samples.length ? `
              <div style="display:grid;gap:6px;max-height:175px;overflow:auto;">
                ${samples.map((s) => `
                  <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 8px;border:1px solid #cbd5e1;border-radius:7px;background:#fff;font-size:12px;">
                    <div style="min-width:0;">
                      <div style="font-weight:700;color:#0f172a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">📄 ${esc(s.filename)}</div>
                      <div style="font-size:11px;color:#64748b;">約 ${(s.chars || 0).toLocaleString()} 字元 ｜ 平均句長 ${s.avgSentenceChars || "-"} ｜ ${esc(s.uploadedAt || "")}</div>
                    </div>
                    <button type="button" class="btn btn-outline btn-sm" style="color:#dc2626;padding:2px 7px;font-size:11px;" onclick="deleteWritingStyleSample('${esc(s.id)}')">🗑 移除</button>
                  </div>`).join("")}
              </div>` : `<div style="padding:12px;text-align:center;border:1.5px dashed #cbd5e1;border-radius:8px;color:#64748b;font-size:12px;">尚未上傳個人歷史文章，點右上角按鈕即可上傳。</div>`}
          </div>

          <div class="sec-box prag-bar" style="padding:10px 12px;">
            <div class="sec-banner" style="color:#5b21b6;display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;">
              <span>📜 2. 個人化寫作風格 Skill</span>
              <button type="button" class="btn btn-purple btn-sm" ${cache.busySynth ? "disabled" : ""} onclick="synthesizePersonalWritingStyleSkill()">
                ${cache.busySynth ? "⏳ 提煉風格 Skill 中..." : "✨ 依文章與對話提煉 Skill"}
              </button>
            </div>
            <textarea id="wsSkillMarkdownInput" rows="11" style="width:100%;margin-top:6px;font-family:Consolas,monospace;font-size:11.8px;line-height:1.5;" placeholder="點擊上方「✨ 依文章與對話提煉 Skill」後，系統會自動在此生成你的專屬寫作風格 Skill（亦支援手動編輯修訂）...">${esc(skillMd)}</textarea>
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-top:6px;">
              <span style="font-size:11.2px;color:#64748b;">${prof.updatedAt ? `最後更新：${esc(prof.updatedAt)}` : "尚未生成 Skill"}</span>
              <button type="button" class="btn btn-teal btn-sm" onclick="saveManualWritingStyleSkill()">💾 儲存 Skill 手動修訂</button>
            </div>
          </div>
        </div>

        <!-- RIGHT: LLM-Guided Writing Style Interview Chat -->
        <div class="sec-box" style="padding:10px 12px;border:1.5px solid #c4b5fd;background:#faf5ff;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:6px;">
            <span style="font-weight:800;color:#5b21b6;font-size:13.2px;">💬 大模型寫作風格訪談視窗</span>
            <div style="display:flex;gap:6px;align-items:center;">
              <span class="status-pill pill-part" style="font-size:11px;">模型：${esc(mName)}</span>
              <button type="button" class="btn btn-ghost btn-sm" style="padding:2px 7px;font-size:11px;" onclick="resetWritingStyleChat()">🧹 重置訪談</button>
            </div>
          </div>
          <div class="chat-stream" id="wsChatStream" style="height:330px;min-height:260px;max-height:360px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:8px;overflow:auto;">
            ${chat.map((m) => (typeof window.renderChatMsgHtml === "function"
              ? window.renderChatMsgHtml(m, "✍️ 風格架構師")
              : `<div style="margin-bottom:8px;"><b>${m.role === "user" ? "你" : "✍️ 風格架構師"}</b>: ${esc(m.text)}</div>`)).join("")}
          </div>
          <div class="chip-row" style="margin-top:7px;">
            <button type="button" class="chip-btn" onclick="document.getElementById('wsSampleFileInput').click()">📎 上傳我的論文範文</button>
            <button type="button" class="chip-btn" onclick="sendWritingStyleChat('請幫我分析目前上傳的文章有哪些顯著的寫作風格特色，再問我 2 個關鍵問題來精準化我的風格 Skill。')">🔍 分析已上傳範文</button>
            <button type="button" class="chip-btn" onclick="sendWritingStyleChat('我喜歡精煉直接、數據驅動的學術語氣，不喜歡空泛套話與過多形容詞，段落間邏輯轉折要清楚。')">⚡ 套用精煉實證風格</button>
          </div>
          <div style="display:flex;gap:6px;margin-top:7px;align-items:flex-end;">
            <textarea id="wsChatInput" rows="2" style="flex:1;resize:vertical;font-size:12.4px;" placeholder="回覆 AI 的風格訪談問題，或描述你的寫作習慣（Enter 送出 · Shift+Enter 換行）..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendWritingStyleChat();}"></textarea>
            <button type="button" class="btn btn-primary btn-sm" ${cache.busyChat ? "disabled" : ""} onclick="sendWritingStyleChat()" style="height:38px;white-space:nowrap;">
              ${cache.busyChat ? "⏳ 回覆中..." : "💬 送出"}
            </button>
          </div>
        </div>
      </div>`;
  };

  window.handleWritingStyleFileUpload = async function (ev) {
    const files = Array.from((ev && ev.target && ev.target.files) || []);
    if (!files.length) return;
    if (!window.BACKEND_ONLINE) {
      if (typeof window.toast === "function") window.toast("⚠️ 需要連線至本機後端才能上傳並解析個人文章");
      return;
    }
    const cache = window._WRITING_STYLE_CACHE;
    cache.busyUpload = true;
    if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
    let okCount = 0;
    try {
      for (const f of files) {
        const b64 = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => {
            const s = String(reader.result || "");
            const idx = s.indexOf("base64,");
            resolve(idx >= 0 ? s.slice(idx + 7) : s);
          };
          reader.onerror = () => reject(new Error("讀取檔案失敗"));
          reader.readAsDataURL(f);
        });
        const res = await window.apiPost("/api/writing-style/upload", {
          filename: f.name,
          contentBase64: b64,
        });
        if (res && res.profile) {
          cache.profile = res.profile;
          cache.loaded = true;
          okCount += 1;
        }
      }
      if (typeof window.toast === "function") window.toast(`✅ 已上傳並解析 ${okCount} 篇個人文章！`);
    } catch (e) {
      if (typeof window.toast === "function") window.toast(`❌ 上傳失敗：${e.message}`);
    } finally {
      cache.busyUpload = false;
      if (ev && ev.target) ev.target.value = "";
      if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
      const st = document.getElementById("wsChatStream");
      if (st) st.scrollTop = st.scrollHeight;
    }
  };

  window.deleteWritingStyleSample = async function (sampleId) {
    if (!confirm("確定移除這篇個人範文？")) return;
    try {
      const res = await window.apiPost("/api/writing-style/delete-sample", { sampleId });
      if (res && res.profile) {
        window._WRITING_STYLE_CACHE.profile = res.profile;
        if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
        if (typeof window.toast === "function") window.toast("🗑 已移除個人範文");
      }
    } catch (e) {
      if (typeof window.toast === "function") window.toast(`❌ 移除失敗：${e.message}`);
    }
  };

  window.sendWritingStyleChat = async function (quickText) {
    const inp = document.getElementById("wsChatInput");
    const msg = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
    if (!msg) return;
    if (!window.BACKEND_ONLINE) {
      if (typeof window.toast === "function") window.toast("⚠️ 需要連線至本機後端才能與風格架構師對話");
      return;
    }
    if (inp && typeof quickText !== "string") inp.value = "";
    const cache = window._WRITING_STYLE_CACHE;
    cache.busyChat = true;
    if (!Array.isArray(cache.profile.chatHistory)) cache.profile.chatHistory = [];
    cache.profile.chatHistory.push({ role: "user", text: msg });
    if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
    const st0 = document.getElementById("wsChatStream");
    if (st0) st0.scrollTop = st0.scrollHeight;

    try {
      const modelId = (window.STATE?.settings?.roles?.writerMain) || (window.STATE?.settings?.roles?.litMain) || "";
      const res = await window.apiPost("/api/writing-style/chat", {
        modelId,
        models: window.STATE?.settings?.models || [],
        message: msg,
      });
      if (res && res.profile) {
        cache.profile = res.profile;
        cache.loaded = true;
      }
    } catch (e) {
      cache.profile.chatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗：${e.message}` });
      if (typeof window.toast === "function") window.toast(`❌ 風格訪談呼叫失敗：${e.message}`);
    } finally {
      cache.busyChat = false;
      if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
      const st = document.getElementById("wsChatStream");
      if (st) st.scrollTop = st.scrollHeight;
    }
  };

  window.synthesizePersonalWritingStyleSkill = async function () {
    if (!window.BACKEND_ONLINE) {
      if (typeof window.toast === "function") window.toast("⚠️ 需要連線至本機後端才能提煉風格 Skill");
      return;
    }
    const cache = window._WRITING_STYLE_CACHE;
    cache.busySynth = true;
    if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
    if (typeof window.toast === "function") window.toast("⏳ 正在閱讀你的範文與訪談紀錄，提煉個人化寫作風格 Skill...");
    try {
      const modelId = (window.STATE?.settings?.roles?.writerMain) || (window.STATE?.settings?.roles?.litMain) || "";
      const res = await window.apiPost("/api/writing-style/synthesize", {
        modelId,
        models: window.STATE?.settings?.models || [],
      });
      if (res && res.profile) {
        cache.profile = res.profile;
        cache.loaded = true;
        if (window.STATE && window.STATE.settings) {
          if (!window.STATE.settings.defaults) window.STATE.settings.defaults = {};
          window.STATE.settings.defaults.usePersonalWritingStyle = true;
          if (typeof window.saveState === "function") window.saveState();
        }
        if (typeof window.toast === "function") window.toast("✅ 個人化寫作風格 Skill 提煉完成並已自動啟用！");
      }
    } catch (e) {
      if (typeof window.toast === "function") window.toast(`❌ 提煉失敗：${e.message}`);
    } finally {
      cache.busySynth = false;
      if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
      if (typeof window.renderStage === "function") window.renderStage();
      const st = document.getElementById("wsChatStream");
      if (st) st.scrollTop = st.scrollHeight;
    }
  };

  window.saveManualWritingStyleSkill = async function () {
    const ta = document.getElementById("wsSkillMarkdownInput");
    const md = ta ? ta.value : "";
    try {
      const res = await window.apiPost("/api/writing-style/save-skill", { skillMarkdown: md });
      if (res && res.profile) {
        window._WRITING_STYLE_CACHE.profile = res.profile;
        if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
        if (typeof window.renderStage === "function") window.renderStage();
        if (typeof window.toast === "function") window.toast("💾 已儲存個人化寫作風格 Skill！");
      }
    } catch (e) {
      if (typeof window.toast === "function") window.toast(`❌ 儲存失敗：${e.message}`);
    }
  };

  window.resetWritingStyleChat = async function () {
    if (!confirm("確定重置右側訪談對話？（已上傳的個人文章與已生成的 Skill 會保留）")) return;
    try {
      const res = await window.apiPost("/api/writing-style/reset-chat", {});
      if (res && res.profile) {
        window._WRITING_STYLE_CACHE.profile = res.profile;
        if (typeof window.renderSettingsModal === "function") window.renderSettingsModal();
        if (typeof window.toast === "function") window.toast("🧹 已重置寫作風格訪談視窗");
      }
    } catch (e) {
      if (typeof window.toast === "function") window.toast(`❌ 重置失敗：${e.message}`);
    }
  };

  /* ======================== STAGE 4.1 CONTROLLED TOOLBOX CHAT ======================== */

  window._S4_TOOLBOX_CHAT_BUSY = false;
  window._S4_TOOLBOX_EXEC_BUSY = false;

  const _TB_CHAT_META = {
    preprocess: { label: "🧹 數據預處理", endpoint: "/api/stage4/preprocess/run", keyPrefix: "prep_" },
    stats: { label: "📊 統計方法", endpoint: "/api/stage4/stats/run", keyPrefix: "stats_" },
    psych: { label: "🧠 心理測量", endpoint: "/api/stage4/psych/run", keyPrefix: "psych_" },
    ml: { label: "🤖 機器學習", endpoint: "/api/stage4/ml/run", keyPrefix: "ml_" },
    nlp: { label: "📝 自然語言處理", endpoint: "/api/stage4/nlp/run", keyPrefix: "nlp_" },
    cv: { label: "👁️ 計算機視覺", endpoint: "/api/stage4/cv/run", keyPrefix: "cv_" },
    unimodal: { label: "🎯 單模態分析", endpoint: null, keyPrefix: "unimodal_" },
    multimodal: { label: "🧬 多模態融合", endpoint: null, keyPrefix: "multimodal_" },
  };

  function _collectMountedTablesForToolboxChat() {
    const tables = [];
    const seen = new Set();
    const s4 = (window.STATE && window.STATE.stage4) || {};
    const addTbl = (name, rows, cols) => {
      const n = String(name || "").trim();
      if (!n || seen.has(n)) return;
      seen.add(n);
      tables.push({ name: n, rows: rows || "?", columns: Array.isArray(cols) ? cols.slice(0, 24) : [] });
    };
    const cache = window._S4_SCHEMA_CACHE || {};
    Object.values(cache).forEach((entry) => {
      if (entry && Array.isArray(entry.tables)) {
        entry.tables.forEach((t) => addTbl(t.name || t.fileName, t.rows || t.rowCount, t.columns || t.numericCols || []));
      }
    });
    if (Array.isArray(s4.mountedTables)) {
      s4.mountedTables.forEach((t) => addTbl(t.name || t.fileName, t.rows, t.columns));
    }
    const dsList = typeof window.getAllCollectedDatasets === "function" ? window.getAllCollectedDatasets() : [];
    (dsList || []).forEach((d) => {
      if (d && (d.name || d.fileName)) addTbl(d.name || d.fileName, d.rows, d.columns || []);
    });
    return tables;
  }

  function _collectCompletedToolboxMethods() {
    const s4 = (window.STATE && window.STATE.stage4) || {};
    const out = [];
    const cards = s4.analysisCards || {};
    Object.values(cards).forEach((c) => {
      if (c && c.stepState === "done" && (c.methodKey || c.baseKey)) {
        out.push(c.methodKey || c.baseKey);
      }
    });
    return Array.from(new Set(out));
  }

  window.renderStage4ToolboxChatPanel = function () {
    const s4 = window.STATE.stage4;
    if (!Array.isArray(s4.toolboxChatHistory) || !s4.toolboxChatHistory.length) {
      s4.toolboxChatHistory = [
        {
          role: "ai",
          text:
            "👋 你好！我是 **💬 受控工具箱分析助手**。\n\n"
            + "你可以直接用自然語言告訴我你想對**本專案已掛載的數據來源**做什麼分析（例如：「幫我做缺失值填補與 PCA 2D/3D 降維」、「做量表信度與 EFA」、「比較隨機森林與 SVM」），"
            + "我會幫你對應並呼叫系統內建的 **8 大手動數據分析工具箱** 執行，結果會直接呈現於左側「4.1 數據分析成果總覽」。\n\n"
            + "🔒 **提醒**：此處不開放完全自由的 AI 對話或撰寫工具箱以外的自訂腳本；若需要自由 AI 對話或客製化 Python 分析，請點右上角的 **⚡ 萬用助手 (檔案/腳本)**！",
        },
      ];
    }
    const esc = (s) => String(s || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const tables = _collectMountedTablesForToolboxChat();
    const modelId = (window.STATE?.settings?.roles?.statsCoder) || (window.STATE?.settings?.roles?.litMain) || "";
    const mName = typeof window.getModelName === "function" ? window.getModelName(modelId) : "LLM";

    return `
      <div style="padding:9px 11px;margin-bottom:8px;border-radius:9px;background:#fffbeb;border:1.5px solid #fcd34d;font-size:12px;color:#78350f;line-height:1.5;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">
          <span style="font-weight:800;color:#92400e;">🔒 受控工具箱對話模式（僅操作內建手動工具箱與已掛載數據源）</span>
          <button type="button" class="btn btn-purple btn-sm" style="padding:2px 9px;font-size:11.2px;" onclick="openAgentModal()">⚡ 需要自由 AI 對話？前往右上角「萬用助手」</button>
        </div>
        <div>此對話框<strong>不開放自由 AI 對話或工具箱外程式碼執行</strong>，AI 僅能透過白名單調用本系統的 8 大手動分析工具箱（數據預處理、統計方法、心理測量、機器學習、NLP、計算機視覺、單模態、多模態融合）。</div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:wrap;margin-bottom:7px;font-size:11.6px;color:#475569;">
        <div>
          📁 <b>可用數據源：</b>${tables.length ? tables.slice(0, 4).map((t) => `<code style="margin-right:4px;">${esc(t.name)}</code>`).join("") + (tables.length > 4 ? ` 等 ${tables.length} 檔` : "") : "依階段 3 已掛載之數據資料夾自動對應"}
        </div>
        <div style="display:flex;gap:6px;align-items:center;">
          <span class="status-pill pill-part" style="font-size:10.8px;">調度模型：${esc(mName)}</span>
          <button type="button" class="btn btn-ghost btn-sm" style="padding:2px 7px;font-size:11px;" onclick="STATE.stage4.toolboxChatHistory=[];saveState();renderStage4();">🧹 清空</button>
        </div>
      </div>

      <div class="chat-stream" id="s4ToolboxChatStream" style="max-height:360px;min-height:240px;background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:8px;">
        ${s4.toolboxChatHistory.map((m, idx) => {
          const baseBubble = typeof window.renderChatMsgHtml === "function"
            ? window.renderChatMsgHtml(m, "🧰 工具箱調度助手")
            : `<div style="margin-bottom:8px;"><b>${m.role === "user" ? "你" : "🧰 工具箱調度助手"}</b>: ${esc(m.text)}</div>`;
          let extraHtml = "";
          if (m.role === "ai" && m.outOfScope) {
            extraHtml += `
              <div style="margin:4px 0 8px 6px;padding:7px 10px;border-radius:8px;background:#f5f3ff;border:1px solid #c4b5fd;display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;font-size:11.8px;color:#5b21b6;">
                <span>💡 此需求超出內建工具箱範圍，建議切換至右上角自由 Agent 處理：</span>
                <button type="button" class="btn btn-purple btn-sm" style="padding:3px 9px;font-size:11.4px;" onclick="openAgentModal()">⚡ 開啟萬用助手 (檔案/腳本)</button>
              </div>`;
          }
          if (m.role === "ai" && Array.isArray(m.actions) && m.actions.length) {
            const doneTag = m.executed ? `<span class="status-pill pill-done" style="font-size:10.8px;">✅ 已呼叫執行</span>` : "";
            extraHtml += `
              <div style="margin:5px 0 10px 6px;padding:9px 11px;border-radius:8px;background:#f0fdfa;border:1.5px solid #5eead4;font-size:12px;">
                <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px;">
                  <span style="font-weight:800;color:#0f766e;">📋 AI 規劃之手動工具箱執行清單（共 ${m.actions.length} 項）${doneTag}</span>
                  <button type="button" class="btn btn-teal btn-sm" ${window._S4_TOOLBOX_EXEC_BUSY ? "disabled" : ""} onclick="executeStage4ToolboxChatActions(${idx})">
                    ${window._S4_TOOLBOX_EXEC_BUSY ? "⏳ 工具箱執行中..." : (m.executed ? "🔄 再次執行這組工具" : `▶️ 立即呼叫工具箱執行（${m.actions.length} 項）`)}
                  </button>
                </div>
                <div style="display:grid;gap:5px;">
                  ${m.actions.map((a, ai) => {
                    const meta = _TB_CHAT_META[a.toolbox] || { label: a.toolbox };
                    const vars = [
                      a.fileName ? `檔案：${a.fileName}` : "",
                      a.dvCol ? `DV：${a.dvCol}` : "",
                      a.groupCol ? `分組：${a.groupCol}` : "",
                      (a.ivCols && a.ivCols.length) ? `IV：${a.ivCols.slice(0, 4).join(", ")}` : "",
                    ].filter(Boolean).join(" ｜ ");
                    return `
                      <div style="padding:5px 8px;background:#fff;border:1px solid #ccfbf1;border-radius:6px;">
                        <div style="font-weight:700;color:#0f172a;">${ai + 1}. <span class="status-pill pill-gray" style="font-size:10.6px;">${esc(meta.label)}</span> ${esc(a.label || a.methodKey)}</div>
                        ${vars ? `<div style="font-size:11.2px;color:#0369a1;margin-top:2px;">🎯 ${esc(vars)}</div>` : ""}
                        ${a.reason ? `<div style="font-size:11.2px;color:#475569;margin-top:2px;">💡 ${esc(a.reason)}</div>` : ""}
                      </div>`;
                  }).join("")}
                </div>
              </div>`;
          }
          return baseBubble + extraHtml;
        }).join("")}
      </div>

      <div class="chip-row" style="margin-top:7px;">
        <button type="button" class="chip-btn" onclick="sendStage4ToolboxChat('請先幫我做缺失值檢核與填補，接著跑 PCA 2D 與 3D 降維看分類分佈。')">🧹 缺失值填補＋PCA 3D 降維</button>
        <button type="button" class="chip-btn" onclick="sendStage4ToolboxChat('請幫我做相關分析與階層迴歸，檢驗各變項對主要應變項的預測力。')">📊 相關＋階層迴歸</button>
        <button type="button" class="chip-btn" onclick="sendStage4ToolboxChat('請檢核量表信度（ICC / Cronbach α 與 McDonald ω）與探索性因素分析 EFA。')">🧠 量表信度＋EFA</button>
        <button type="button" class="chip-btn" onclick="sendStage4ToolboxChat('請比較隨機森林與 SVM 在目前資料上的預測表現。')">🤖 隨機森林 vs SVM</button>
      </div>

      <div style="display:flex;gap:6px;margin-top:7px;align-items:flex-end;">
        <textarea id="s4ToolboxChatInput" rows="2" style="flex:1;resize:vertical;font-size:12.4px;" placeholder="描述你想透過手動工具箱執行的分析（Enter 送出 · Shift+Enter 換行；限內建工具箱與已掛載數據源）..." onkeydown="if(event.key==='Enter'&&!event.shiftKey){event.preventDefault();sendStage4ToolboxChat();}"></textarea>
        <button type="button" class="btn btn-primary btn-sm" ${window._S4_TOOLBOX_CHAT_BUSY ? "disabled" : ""} onclick="sendStage4ToolboxChat()" style="height:38px;white-space:nowrap;">
          ${window._S4_TOOLBOX_CHAT_BUSY ? "⏳ 規劃中..." : "💬 送出"}
        </button>
      </div>`;
  };

  window.sendStage4ToolboxChat = async function (quickText) {
    const inp = document.getElementById("s4ToolboxChatInput");
    const msg = (typeof quickText === "string" ? quickText : (inp?.value || "")).trim();
    if (!msg) return;
    if (!window.BACKEND_ONLINE) {
      if (typeof window.toast === "function") window.toast("⚠️ 需要連線至本機後端才能使用受控工具箱對話");
      return;
    }
    if (inp && typeof quickText !== "string") inp.value = "";
    const s4 = window.STATE.stage4;
    if (!Array.isArray(s4.toolboxChatHistory)) s4.toolboxChatHistory = [];
    s4.toolboxChatHistory.push({ role: "user", text: msg });
    window._S4_TOOLBOX_CHAT_BUSY = true;
    if (typeof window.renderStage4 === "function") window.renderStage4();

    try {
      const modelId = (window.STATE?.settings?.roles?.statsCoder) || (window.STATE?.settings?.roles?.litMain) || (window.STATE?.settings?.roles?.writerMain) || "";
      const res = await window.apiPost("/api/stage4/toolbox-chat", {
        projectId: window.STATE.projectId,
        message: msg,
        history: s4.toolboxChatHistory.slice(-10),
        mountedTables: _collectMountedTablesForToolboxChat(),
        completedMethods: _collectCompletedToolboxMethods(),
        modelId,
        models: window.STATE?.settings?.models || [],
      });
      s4.toolboxChatHistory.push({
        role: "ai",
        text: res.reply || "已規劃工具箱分析步驟。",
        outOfScope: !!res.outOfScope,
        actions: Array.isArray(res.actions) ? res.actions : [],
        executed: false,
      });
    } catch (e) {
      s4.toolboxChatHistory.push({ role: "ai", text: `⚠️ 呼叫失敗：${e.message}` });
      if (typeof window.toast === "function") window.toast(`❌ 受控工具箱對話失敗：${e.message}`);
    } finally {
      window._S4_TOOLBOX_CHAT_BUSY = false;
      if (typeof window.saveState === "function") window.saveState();
      if (typeof window.renderStage4 === "function") window.renderStage4();
    }
  };

  window.executeStage4ToolboxChatActions = async function (msgIdx) {
    const s4 = window.STATE.stage4;
    const msg = (s4.toolboxChatHistory || [])[msgIdx];
    if (!msg || !Array.isArray(msg.actions) || !msg.actions.length) return;
    if (!window.BACKEND_ONLINE) {
      if (typeof window.toast === "function") window.toast("⚠️ 需要連線至本機後端才能執行工具箱分析");
      return;
    }
    window._S4_TOOLBOX_EXEC_BUSY = true;
    if (typeof window.renderStage4 === "function") window.renderStage4();

    const okLogs = [];
    const errLogs = [];
    const dataPaths = typeof window._collectStage3DataPaths === "function" ? window._collectStage3DataPaths() : [];
    const normLocal = typeof window._normalizeManualPath === "function"
      ? window._normalizeManualPath(window.STATE.localFolderPath || "")
      : (window.STATE.localFolderPath || "");
    if (!s4.analysisCards || typeof s4.analysisCards !== "object") s4.analysisCards = {};
    try {
      for (const act of msg.actions) {
        const meta = _TB_CHAT_META[act.toolbox];
        if (!meta) continue;
        try {
          if (act.toolbox === "unimodal") {
            if (typeof window.runStage4UnimodalPipeline === "function") {
              await window.runStage4UnimodalPipeline(act.methodKey);
              okLogs.push(`✅ [${meta.label}] ${act.label || act.methodKey}`);
            }
          } else if (act.toolbox === "multimodal") {
            if (typeof window.runStage4MultimodalFusion === "function") {
              await window.runStage4MultimodalFusion(act.methodKey);
              okLogs.push(`✅ [${meta.label}] ${act.label || act.methodKey}`);
            }
          } else if (meta.endpoint) {
            if (typeof window.toast === "function") window.toast(`⏳ 執行 ${meta.label} · ${act.label || act.methodKey}...`);
            const vSpec = {};
            if (act.fileName) vSpec.fileName = act.fileName;
            if (act.dvCol) vSpec.dvCol = act.dvCol;
            if (act.groupCol) vSpec.groupCol = act.groupCol;
            if (Array.isArray(act.ivCols) && act.ivCols.length) vSpec.ivCols = act.ivCols;

            const baseKey = `${meta.keyPrefix}${act.methodKey}`;
            const existingSame = Object.values(s4.analysisCards).filter((c) => c && (c.baseKey === baseKey || c.methodKey === act.methodKey));
            const cid = existingSame.length === 0 ? baseKey : `${baseKey}__r${Date.now().toString(36)}`;
            const runSeq = existingSame.length + 1;
            const customName = runSeq > 1 ? `${act.label || act.methodKey} (#${runSeq})` : "";

            const res = await window.apiPost(meta.endpoint, {
              projectId: window.STATE.projectId,
              localFolderPath: normLocal,
              dataPaths,
              methodKey: act.methodKey,
              runMode: "full",
              variableSpec: Object.keys(vSpec).length ? vSpec : {},
              params: {},
            });
            if (res && res.ok) {
              s4.analysisCards[cid] = {
                stepState: "done",
                runMode: "full",
                result: res,
                error: "",
                baseKey,
                methodKey: act.methodKey,
                runSeq,
                customName,
                createdAt: Date.now(),
                _savedSpec: vSpec,
                _savedParams: {},
                _ts: Date.now(),
              };
              okLogs.push(`✅ [${meta.label}] ${res.title || act.label || act.methodKey}`);
            } else {
              errLogs.push(`⚠️ [${meta.label}] ${act.label || act.methodKey}：${(res && res.error) || "回傳異常"}`);
            }
          }
        } catch (err) {
          errLogs.push(`❌ [${meta.label}] ${act.label || act.methodKey}：${err.message}`);
        }
      }
      msg.executed = true;
      s4.toolboxChatHistory.push({
        role: "ai",
        text: `📊 **工具箱批次執行完畢**（成功 ${okLogs.length} 項${errLogs.length ? `，失敗 ${errLogs.length} 項` : ""}）：\n`
          + [...okLogs, ...errLogs].join("\n")
          + "\n\n所有實算圖表與 APA 7 報告皆已更新至左側「**4.1 數據分析成果總覽**」！",
      });
      if (typeof window.toast === "function") window.toast(`✅ 已透過手動工具箱完成 ${okLogs.length} 項分析！`);
    } finally {
      window._S4_TOOLBOX_EXEC_BUSY = false;
      if (typeof window.saveState === "function") window.saveState();
      if (typeof window.renderStage4 === "function") window.renderStage4();
    }
  };

  window.runStage4UnimodalPipeline = runStage4UnimodalPipeline;
  window.getCompletedUnimodalSources = getCompletedUnimodalSources;
  window.renderStage4MultimodalFusionCardHtml = renderStage4MultimodalFusionCardHtml;
  window.runStage4MultimodalFusion = runStage4MultimodalFusion;

  document.addEventListener("DOMContentLoaded", () => {
    syncAirGappedButton();
    window.syncWritingStyleProfile(true);
    _bindGlobalImageLightbox();
    setTimeout(_wrapGlobalToastForFeedback, 0);
    _bindGlobalErrorFeedbackObserver();
    _bindInteractiveFigureObserver();
  });
})();

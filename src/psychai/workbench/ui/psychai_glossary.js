// PsychAI Scientist — Multilingual Glossary & Interactive Help-Badge (?) Engine
// Strict-OOP: PsychAIGlossaryManager, PsychAIHelpBadge

(function () {
  class PsychAIGlossaryManager {
    constructor() {
      this.data = null;
      this.loading = false;
      this.activeLang = null; // null => follow UI language
      this.activeCategory = "all";
      this.searchQuery = "";
      this.selectedTermId = "";
      this._popoverEl = null;
      this._modalEl = null;
      this._injectStyles();
      this._bindGlobalClose();
      this.load();
    }

    _esc(s) {
      return String(s ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    getLang() {
      if (this.activeLang) return this.activeLang;
      const uiLang = (window.STATE && window.STATE.settings && window.STATE.settings.uiLang)
        || (window.PsychAII18n && window.PsychAII18n.lang)
        || "zh-TW";
      if (uiLang === "zh-CN" || uiLang === "en" || uiLang === "zh-TW") return uiLang;
      return "zh-TW";
    }

    _pick(obj, lang) {
      if (!obj) return "";
      if (typeof obj === "string") return obj;
      const l = lang || this.getLang();
      return obj[l] || obj["zh-TW"] || obj["en"] || Object.values(obj)[0] || "";
    }

    _uiText(key, lang) {
      const l = lang || this.getLang();
      const map = {
        modalTitle: { "zh-TW": "📚 PsychAI 專有名詞與方法學百科", "zh-CN": "📚 PsychAI 专有名词与方法学百科", "en": "📚 PsychAI Methodology & Feature Encyclopedia" },
        searchPh: { "zh-TW": "搜尋專有名詞、特徵或英文縮寫（如 ANOVA、AU12、SVM、HRV、CoT）...", "zh-CN": "搜索专有名词、特征或英文缩写（如 ANOVA、AU12、SVM、HRV、CoT）...", "en": "Search terms, features, or acronyms (e.g., ANOVA, AU12, SVM, HRV, CoT)..." },
        allCat: { "zh-TW": "全部詞條", "zh-CN": "全部词条", "en": "All Terms" },
        shortLabel: { "zh-TW": "核心摘要", "zh-CN": "核心摘要", "en": "Quick Summary" },
        fullLabel: { "zh-TW": "完整原理與心理學應用", "zh-CN": "完整原理与心理学应用", "en": "Detailed Explanation & Research Application" },
        relatedLabel: { "zh-TW": "相關詞條", "zh-CN": "相关词条", "en": "Related Terms" },
        openFull: { "zh-TW": "📖 查看完整百科 →", "zh-CN": "📖 查看完整百科 →", "en": "📖 Open Full Encyclopedia →" },
        close: { "zh-TW": "✕ 關閉", "zh-CN": "✕ 关闭", "en": "✕ Close" },
        noMatch: { "zh-TW": "找不到符合的專有名詞，請嘗試其他關鍵字。", "zh-CN": "找不到符合的专有名词，请尝试其他关键字。", "en": "No matching terms found." },
        countSuffix: { "zh-TW": "條詞目", "zh-CN": "条词目", "en": "terms" },
      };
      return (map[key] && (map[key][l] || map[key]["zh-TW"])) || key;
    }

    async load() {
      if (this.data || this.loading) return this.data;
      this.loading = true;
      try {
        const res = await fetch("i18n/glossary.json?v=" + Date.now());
        if (res.ok) {
          this.data = await res.json();
        }
      } catch (e) {
        console.warn("Failed to load glossary.json:", e);
      } finally {
        this.loading = false;
      }
      return this.data;
    }

    _injectStyles() {
      if (document.getElementById("psychaiGlossaryStyles")) return;
      const st = document.createElement("style");
      st.id = "psychaiGlossaryStyles";
      st.textContent = `
        .glossary-q-btn {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          width: 16px;
          height: 16px;
          min-width: 16px;
          border-radius: 50%;
          border: 1px solid #94a3b8;
          background: #f8fafc;
          color: #475569;
          font-size: 10.5px;
          font-weight: 800;
          line-height: 1;
          cursor: pointer;
          margin-left: 4px;
          padding: 0;
          vertical-align: middle;
          transition: all 0.15s ease;
        }
        .glossary-q-btn:hover {
          background: #2563eb;
          border-color: #2563eb;
          color: #ffffff;
          transform: scale(1.08);
        }
        .glossary-popover {
          position: fixed;
          z-index: 9999;
          width: 320px;
          max-width: calc(100vw - 24px);
          background: #ffffff;
          border: 1px solid #cbd5e1;
          border-top: 3px solid #2563eb;
          border-radius: 10px;
          box-shadow: 0 12px 32px rgba(15, 23, 42, 0.18);
          padding: 11px 13px;
          font-size: 12.2px;
          color: #1e293b;
          line-height: 1.55;
        }
        .glossary-modal-overlay {
          position: fixed;
          inset: 0;
          z-index: 9998;
          background: rgba(15, 23, 42, 0.55);
          display: none;
          align-items: center;
          justify-content: center;
          padding: 16px;
        }
        .glossary-modal-overlay.open { display: flex; }
        .glossary-modal-card {
          background: #ffffff;
          border-radius: 14px;
          width: 980px;
          max-width: 96vw;
          height: 82vh;
          max-height: 760px;
          display: flex;
          flex-direction: column;
          overflow: hidden;
          box-shadow: 0 20px 50px rgba(15, 23, 42, 0.28);
        }
        .glossary-modal-body {
          display: grid;
          grid-template-columns: 310px 1fr;
          flex: 1;
          min-height: 0;
          overflow: hidden;
        }
        .glossary-list-pane {
          border-right: 1px solid #e2e8f0;
          overflow-y: auto;
          background: #f8fafc;
          padding: 8px;
        }
        .glossary-term-item {
          padding: 8px 10px;
          border-radius: 8px;
          cursor: pointer;
          margin-bottom: 4px;
          border: 1px solid transparent;
          transition: background 0.12s;
        }
        .glossary-term-item:hover { background: #eff6ff; }
        .glossary-term-item.active {
          background: #dbeafe;
          border-color: #93c5fd;
        }
        .glossary-detail-pane {
          overflow-y: auto;
          padding: 18px 22px;
          background: #ffffff;
        }
        @media (max-width: 760px) {
          .glossary-modal-body { grid-template-columns: 1fr; }
          .glossary-list-pane { max-height: 210px; border-right: none; border-bottom: 1px solid #e2e8f0; }
        }
      `;
      document.head.appendChild(st);
    }

    _bindGlobalClose() {
      document.addEventListener("click", (e) => {
        if (!this._popoverEl) return;
        if (this._popoverEl.contains(e.target)) return;
        if (e.target && e.target.classList && e.target.classList.contains("glossary-q-btn")) return;
        this.hidePopover();
      });
      document.addEventListener("keydown", (e) => {
        if (e.key === "Escape") {
          this.hidePopover();
          this.closeModal();
        }
      });
    }

    hidePopover() {
      if (this._popoverEl) {
        this._popoverEl.remove();
        this._popoverEl = null;
      }
    }

    _ensureFeatureTerm(termId) {
      if (!termId || !this.data || !this.data.terms) return null;
      if (this.data.terms[termId]) return this.data.terms[termId];
      const raw = String(termId);
      const low = raw.toLowerCase();

      // Detect statistical aggregation prefix/suffix
      let aggZh = "";
      let aggEn = "";
      if (low.startsWith("mean_") || low.endsWith("_mean") || low.endsWith("_amean") || low.endsWith("_mu")) {
        aggZh = "（全段時間序列之平均水準 / 靜態基線）"; aggEn = " (Mean level across frames/time)";
      } else if (low.startsWith("max_") || low.endsWith("_max")) {
        aggZh = "（全段出現之最大峰值 / 強烈表現）"; aggEn = " (Peak maximum value)";
      } else if (low.startsWith("variance_") || low.endsWith("_sd") || low.endsWith("_std") || low.includes("variability")) {
        aggZh = "（隨時間波動的離散程度 / 動態穩定性指標）"; aggEn = " (Temporal variability / dynamic fluctuation)";
      } else if (low.startsWith("end_to_begin_")) {
        aggZh = "（結束相較於起始的淨變化方向與幅度）"; aggEn = " (Net shift from start to end)";
      }

      const RULES = [
        // Eye-tracking
        [/left_iris_relative_x/, "👁️ 左眼虹膜相對水平位置", "Left Iris Relative X", "量測左眼虹膜中心在左眼寬度中的相對水平座標（約 0.5 為正視中央，偏離代表水平眼跳或視線迴避）。", "計算方式為 (虹膜中心 X − 左眼外角 X) / 左眼寬度。心理學常用於量化水平注視方向、視線迴避（gaze aversion）與注意力轉移幅度。"],
        [/right_iris_relative_x/, "👁️ 右眼虹膜相對水平位置", "Right Iris Relative X", "量測右眼虹膜中心在右眼寬度中的相對水平座標（與左眼成對驗證雙眼共軛注視方向）。", "計算方式為 (虹膜中心 X − 右眼內角 X) / 右眼寬度。結合左眼水平座標可檢驗視線左右掃視與專注穩定度。"],
        [/left_iris_relative_y/, "👁️ 左眼虹膜相對垂直位置", "Left Iris Relative Y", "量測左眼虹膜中心相對於上下眼瞼中線的垂直偏移（正值偏向抬眼／上視，負值偏向低頭／下視）。", "常用於偵測思考時的仰視／俯視視線偏移、眨眼或眼皮下垂所伴隨的垂直位移。"],
        [/right_iris_relative_y/, "👁️ 右眼虹膜相對垂直位置", "Right Iris Relative Y", "量測右眼虹膜中心相對於上下眼瞼中線的垂直偏移（雙眼垂直視線指標）。", "與左眼垂直位置互為校驗，用於評估垂直接觸、閱讀或情緒低落時的視線下移。"],
        // Facial Action Units & Head Pose
        [/au06|cheek_rais|cheek_squint/, "🎭 AU06 臉頰抬升（眼輪匝肌）", "FACS AU06 (Cheek Raiser)", "由眼輪匝肌收縮產生，是區分「真笑（杜興微笑）」與「禮貌假笑」的核心面部指標。", "在面部動作編碼系統 (FACS) 中，AU06 伴隨眼角魚尾紋與臉頰上提；與 AU12 同步升高時代表高度真實的正向愉悅情緒。"],
        [/au12|smile/, "🎭 AU12 嘴角上揚（顴大肌）", "FACS AU12 (Lip Corner Puller)", "由顴大肌牽拉嘴角向外上方提起，代表微笑與正向情感表達強度。", "數值介於 0–1，越高表示嘴角牽拉越明顯；單獨出現可能為社交微笑，搭配 AU06 則為真實愉悅。"],
        [/au01|brow.*up/, "🎭 AU01 內眉上揚（額肌內側）", "FACS AU01 (Inner Brow Raiser)", "內側眉毛向上抬起，常見於悲傷、同情、驚訝或擔憂等情緒反應。", "在情緒研究與共情實驗中，AU01 升高常與悲傷或同理心喚起顯著相關。"],
        [/au04|frown|brow.*down/, "🎭 AU04 皺眉（降眉肌／皺眉肌）", "FACS AU04 (Brow Lowerer)", "雙眉向內向下聚攏，是憤怒、專注認知負荷或負向情緒的重要標記。", "心理學常用於偵測認知努力、挫折、憤怒與壓力反應，與負向效價高度相關。"],
        [/yaw/, "🎭 頭部水平偏轉角 (Yaw)", "Head Yaw Angle", "頭部左右轉動的角度（度數），反映受試者是否正視鏡頭或出現視線迴避。", "0° 為正對鏡頭；大幅波動常對應注意力轉移、互動回應或迴避行為。"],
        [/pitch|roll/, "🎭 頭部俯仰／側傾角 (Pitch / Roll)", "Head Pitch / Roll", "頭部上下點頭（Pitch）或左右傾斜（Roll）的角度，反映點頭認同、放鬆或姿勢變化。", "心理互動分析中，Pitch 與點頭回饋、低頭迴避相關，Roll 則常與親和力或傾聽姿態有關。"],
        // Speech Acoustics
        [/f0|pitch|semitone/, "🎙️ 基頻音高 (F0 / Pitch)", "Fundamental Frequency (F0)", "聲帶振動的基礎頻率（常以半音 semitone 或 Hz 表示），直接反映語調高低與情緒喚起度。", "高喚起情緒（如憤怒、興奮、焦慮）通常伴隨 F0 均值升高與音高變異擴大；憂鬱或低落時則趨於平緩低沉。"],
        [/loudness|rms|energy/, "🎙️ 語音能量與響度 (Loudness / RMS)", "Speech Loudness / RMS Energy", "衡量語音訊號的聲壓強度與音量大小，反映說話力度與情緒張力。", "音量與能量波動在情緒辨識與壓力偵測中具高度區辨力，常與喚起度（Arousal）正相關。"],
        [/jitter|shimmer|hnr/, "🎙️ 音質微擾與諧噪比 (Jitter / Shimmer / HNR)", "Voice Quality (Jitter/Shimmer/HNR)", "描述聲帶振動週期與振幅的微小不規則性，反映聲音沙啞度、緊張度與生理壓力。", "心理壓力或焦慮升高時，聲帶張力改變常導致 Jitter/Shimmer 上升、諧噪比 (HNR) 下降。"],
        [/mfcc/, "🎙️ 梅爾倒譜係數 (MFCC)", "Mel-Frequency Cepstral Coefficients", "模擬人耳聽覺頻率感知的短時頻譜包絡特徵，廣泛用於語音情緒與說話者辨識。", "MFCC 捕捉聲道形狀與音色細節，是語音情感計算與多模態融合最核心的聲學表徵之一。"],
        [/spectral|zcr|pause|speech_rate/, "🎙️ 頻譜質心／停頓比／語速特徵", "Spectral / Prosodic Timing", "反映聲音明亮度（頻譜質心）、說話流暢度（停頓比例）與音節語速。", "認知負荷或情緒低落時常出現語速減慢與停頓增加；高喚起時頻譜質心偏高且語速加快。"],
        // Text POPL-v1
        [/popl_affect_positive/, "📝 正向情感詞佔比 (POPL-v1)", "POPL Positive Affect Ratio", "文本中正向情感詞彙（如開心、溫暖、感謝、hope、joy）佔總詞數的比例。", "本系統原創開放心理詞頻維度（非 LIWC 詞表），用於量化語言中的正向情緒傾向。"],
        [/popl_affect_negative/, "📝 負向情感詞佔比 (POPL-v1)", "POPL Negative Affect Ratio", "文本中負向情感詞彙（如焦慮、悲傷、憤怒、fear、sad）佔總詞數的比例。", "用於評估負面情緒表達強度、壓力或憂鬱傾向。"],
        [/affect_balance/, "📝 情感淨平衡指標 (Affect Balance)", "Affect Balance (Pos - Neg)", "正向情感詞比例減去負向情感詞比例之差值（正值偏正向，負值偏負向）。", "綜合評估單篇敘事或逐字稿的整體情感極性方向。"],
        [/popl_self_reference/, "📝 自我指涉詞佔比 (Self-Focus)", "POPL Self-Reference Ratio", "第一人稱單數代名詞（我、自己、I、me、my）佔總詞數比例。", "臨床與社會心理學發現，高度自我聚焦常與反芻思考、內在情緒覺察或負向情感升高相關。"],
        [/popl_collective_we/, "📝 群體歸屬詞佔比 (Collective We)", "POPL Collective-We Ratio", "第一人稱複數與社群詞（我們、一起、we、our）佔比，反映群體認同與社會連結感。", "高「我們」詞頻通常與合作、關係滿意度及社會支持感正相關。"],
        [/popl_social_relational/, "📝 人際互動詞佔比 (Social-Relational)", "POPL Social-Relational Ratio", "提及家人、朋友、溝通與人際支持的詞彙比例，衡量社會導向程度。", "反映個體敘事中關注他人與社會互動的比重。"],
        [/popl_cognitive_causal/, "📝 認知因果詞佔比 (Cognitive-Causal)", "POPL Cognitive-Causal Ratio", "包含思考、反思與因果推理詞（因為、覺得、realize、because）的比例。", "反映認知加工深度與意義建構歷程，常在情緒調節或問題解決敘事中升高。"],
        [/popl_somatic_perceptual/, "📝 身心知覺詞佔比 (Somatic-Perceptual)", "POPL Somatic-Perceptual Ratio", "描述身體感受與感官知覺（心跳、呼吸、緊張、feel、see）的詞彙比例。", "用於觀察情緒身體化表現與感官細節豐富度。"],
        [/popl_agency_drive/, "📝 動機成就詞佔比 (Agency & Drive)", "POPL Agency & Drive Ratio", "表達目標、努力、行動與掌控感（目標、努力、try、goal）的詞彙比例。", "反映心理能動性（agency）與成就動機水準。"],
        [/popl_epistemic_certainty/, "📝 確定強調詞佔比 (Certainty)", "POPL Certainty Ratio", "表達絕對與高度確定的詞彙（一定、絕對、always、must）比例。", "反映語氣堅定度或認知僵化／極端化傾向。"],
        [/popl_epistemic_hedging/, "📝 保留猶豫詞佔比 (Hedging)", "POPL Hedging Ratio", "表達推測與不確定的詞彙（也許、可能、maybe、might）比例。", "反映謹慎語氣、不確定感或禮貌性緩衝策略。"],
        [/type_token_ratio|avg_sentence_len|token_count|punct_emphasis/, "📝 詞彙多樣性與句法結構特徵", "Lexical Diversity & Syntax", "衡量詞彙豐富度（TTR）、平均句長、總詞數與驚嘆／問號強調密度。", "TTR 越高代表用詞越不重複；句長與標點密度則反映表達複雜度與情緒激動程度。"],
        // Thermal (IS2AI dlib 54+7 / 68+7 anatomical landmarks)
        [/forehead_intensity|eyebrow_intensity|nose_tip_intensity|cheek_intensity|chin_intensity|throat_intensity|forehead_end_to_begin|nose_tip_sd|forehead_temp|periorbital_temp|nose_temp|cheek_temp|face_max_temp|face_temp_std|forehead_nose_gradient|cheek_asymmetry/, "🌡️ 臉部紅外熱成像關鍵點熱區特徵 (IS2AI 54+7 / 68+7)", "Facial Thermal Landmark ROI Metric", "由 IS2AI 熱成像人臉偵測與 54+7（或 68+7）關鍵點定位萃取之前額、眉部、鼻尖、左右臉頰、下巴與喉部熱強度（0–255）及梯度指標。", "自律神經心理學經典發現：交感神經受壓力或驚嚇激活時，鼻尖血管收縮導致溫度下降，使「前額—鼻尖熱梯度」擴大；臉頰、前額與喉部熱強度變化則與羞愧、道德昇華感及情緒喚起高度相關。"],
        // Pose
        [/head_angle|shoulder_angle/, "🧍 身體姿態骨架夾角 (Pose-33)", "Body Pose Skeletal Angle", "以 MediaPipe 33 點骨架計算之頭肩夾角或雙肩水平傾角（度數）。", "反映頭部前傾／側偏、身體開放度與姿勢對稱性，常用於評估專注度、情緒勞動與防禦姿態。"],
        // Gait
        [/stride_span|knee_angle|knee_symmetry|hip_com|cadence|ankle_lift/, "🚶 步態動力學特徵 (Gait-33)", "Gait Kinematic Metric", "從全身步行影片萃取之標準化步幅跨距、膝關節屈伸角、骨盆重心垂直擺動與步頻。", "步態心理學顯示，情緒狀態（如愉悅 vs. 悲傷）、疲勞與認知雙重任務會顯著改變步幅、步頻與左右對稱性。"],
        // Cardiac
        [/ppg|ecg|resp|bpm|ibi|sdnn|rmssd|pnn50/, "💓 心搏波形與心率變異度 (PPG / ECG / HRV)", "Cardiac Waveform & HRV Metric", "源自原始光體積變化描記圖 (PPG) 或心電圖 (ECG) 之波形統計、心率 (BPM)、心搏間期 (IBI) 與變異指標 (SDNN/RMSSD)。", "HRV（尤其是 RMSSD 與高頻成分）是副交感神經（迷走神經）調節與情緒韌性的核心生理標記；壓力升高時心率加快而 RMSSD 下降。"],
        // EDA
        [/eda|gsr|scl|scr|microsiemens/, "⚡ 皮電反應指標 (EDA / GSR)", "Electrodermal Activity (EDA/GSR)", "皮膚電導值（微西門子 µS），反映受交感神經單一支配的汗腺分泌活動。", "EDA 是心理學最靈敏的「情緒喚起度（Arousal）」純交感神經指標，不論正向興奮或負向焦慮皆會引起電導上升與波形波動。"],
      ];

      let matched = null;
      for (const r of RULES) {
        if (r[0].test(low)) { matched = r; break; }
      }
      const titleZh = matched ? `${matched[1]} (${raw})` : `📊 分析特徵：${raw}`;
      const titleEn = matched ? `${matched[2]} (${raw})` : `Feature: ${raw}`;
      const shortZh = (matched ? matched[3] : `此為系統從原始多模態資料提取之量化特徵欄位「${raw}」。`) + aggZh;
      const fullZh = (matched ? matched[4] : `系統針對原始訊號／影音計算「${raw}」並彙整為受試者層級數值，可進一步用於單變量檢定、多模態融合與機器學習建模。`) + (aggZh ? `\n\n統計彙整說明：${aggZh}` : "");
      const termObj = {
        category: "multimodal",
        title: { "zh-TW": titleZh, "zh-CN": titleZh, en: titleEn },
        short: { "zh-TW": shortZh, "zh-CN": shortZh, en: (matched ? matched[2] : raw) + aggEn },
        full: { "zh-TW": fullZh, "zh-CN": fullZh, en: fullZh },
        related: [],
      };
      this.data.terms[termId] = termObj;
      return termObj;
    }

    async showPopover(anchorEl, termId) {
      await this.load();
      this.hidePopover();
      if (!this.data || !this.data.terms) return;
      if (!this.data.terms[termId]) {
        this._ensureFeatureTerm(termId);
      }
      if (!this.data.terms[termId]) {
        this.openModal(termId);
        return;
      }
      const lang = this.getLang();
      const term = this.data.terms[termId];
      const cat = (this.data.categories || []).find(c => c.id === term.category);
      const catLbl = cat ? `${cat.icon} ${this._pick(cat, lang)}` : "";

      const pop = document.createElement("div");
      pop.className = "glossary-popover";
      pop.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;margin-bottom:5px;">
          <div>
            ${catLbl ? `<div style="font-size:10.5px;color:#2563eb;font-weight:700;margin-bottom:2px;">${this._esc(catLbl)}</div>` : ""}
            <div style="font-size:13.2px;font-weight:800;color:#0f172a;">${this._esc(this._pick(term.title, lang))}</div>
          </div>
          <button type="button" style="border:none;background:transparent;color:#94a3b8;cursor:pointer;font-size:14px;padding:0 2px;" onclick="window.PsychAIGlossary.hidePopover()">✕</button>
        </div>
        <div style="color:#334155;font-size:12px;margin-bottom:9px;">${this._esc(this._pick(term.short, lang))}</div>
        <div style="display:flex;justify-content:flex-end;">
          <button type="button" class="btn btn-primary btn-sm" style="padding:3px 10px;font-size:11.4px;" onclick="window.PsychAIGlossary.hidePopover();window.PsychAIGlossary.openModal('${this._esc(termId)}')">${this._esc(this._uiText("openFull", lang))}</button>
        </div>
      `;
      document.body.appendChild(pop);
      this._popoverEl = pop;

      // Smart viewport positioning
      const rect = anchorEl.getBoundingClientRect();
      const pw = pop.offsetWidth || 320;
      const ph = pop.offsetHeight || 150;
      let left = rect.left + rect.width / 2 - pw / 2;
      left = Math.max(12, Math.min(window.innerWidth - pw - 12, left));
      let top = rect.bottom + 8;
      if (top + ph > window.innerHeight - 12) {
        top = Math.max(12, rect.top - ph - 8);
      }
      pop.style.left = `${Math.round(left)}px`;
      pop.style.top = `${Math.round(top)}px`;
    }

    _ensureModal() {
      if (this._modalEl) return this._modalEl;
      const ov = document.createElement("div");
      ov.id = "psychaiGlossaryModal";
      ov.className = "glossary-modal-overlay";
      ov.addEventListener("click", (e) => {
        if (e.target === ov) this.closeModal();
      });
      document.body.appendChild(ov);
      this._modalEl = ov;
      return ov;
    }

    async openModal(termId = "", category = "") {
      await this.load();
      this.hidePopover();
      if (category) this.activeCategory = category;
      if (termId && this.data && this.data.terms && !this.data.terms[termId]) {
        this._ensureFeatureTerm(termId);
      }
      if (termId && this.data && this.data.terms && this.data.terms[termId]) {
        this.selectedTermId = termId;
        this.activeCategory = "all";
        this.searchQuery = "";
      } else if (!this.selectedTermId && this.data && this.data.terms) {
        this.selectedTermId = Object.keys(this.data.terms)[0] || "";
      }
      const ov = this._ensureModal();
      ov.classList.add("open");
      this.renderModal();
    }

    closeModal() {
      if (this._modalEl) this._modalEl.classList.remove("open");
    }

    setCategory(catId) {
      this.activeCategory = catId;
      this.renderModal();
    }

    setSearch(q) {
      this.searchQuery = String(q || "");
      this.renderModal();
    }

    setLang(l) {
      this.activeLang = l;
      this.renderModal();
    }

    selectTerm(termId) {
      this.selectedTermId = termId;
      this.renderModal();
    }

    renderModal() {
      const ov = this._ensureModal();
      if (!this.data || !this.data.terms) {
        ov.innerHTML = `<div class="glossary-modal-card" style="padding:24px;justify-content:center;align-items:center;">⏳ Loading encyclopedia...</div>`;
        return;
      }
      const lang = this.getLang();
      const cats = this.data.categories || [];
      const termsObj = this.data.terms;
      const q = this.searchQuery.trim().toLowerCase();

      const filteredIds = Object.keys(termsObj).filter(id => {
        const t = termsObj[id];
        if (this.activeCategory !== "all" && t.category !== this.activeCategory) return false;
        if (!q) return true;
        const hay = [
          id,
          t.title?.["zh-TW"], t.title?.["zh-CN"], t.title?.["en"],
          t.short?.["zh-TW"], t.short?.["zh-CN"], t.short?.["en"],
          t.full?.["zh-TW"], t.full?.["zh-CN"], t.full?.["en"],
        ].join(" ").toLowerCase();
        return hay.includes(q);
      });

      if (filteredIds.length && !filteredIds.includes(this.selectedTermId)) {
        this.selectedTermId = filteredIds[0];
      }
      const activeTerm = termsObj[this.selectedTermId] || null;
      const activeCat = activeTerm ? cats.find(c => c.id === activeTerm.category) : null;

      ov.innerHTML = `
        <div class="glossary-modal-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;padding:12px 18px;background:linear-gradient(135deg,#1e3a8a,#312e81);color:#fff;flex-wrap:wrap;">
            <div style="display:flex;align-items:center;gap:10px;">
              <h2 style="margin:0;font-size:16px;font-weight:800;">${this._esc(this._uiText("modalTitle", lang))}</h2>
              <span style="font-size:11.2px;background:rgba(255,255,255,0.18);padding:2px 8px;border-radius:999px;">${Object.keys(termsObj).length} ${this._esc(this._uiText("countSuffix", lang))}</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px;">
              <button type="button" class="btn btn-sm" style="padding:2px 8px;font-size:11px;background:${lang === "zh-TW" ? "#fff" : "rgba(255,255,255,0.16)"};color:${lang === "zh-TW" ? "#1e3a8a" : "#fff"};border:none;" onclick="window.PsychAIGlossary.setLang('zh-TW')">繁中</button>
              <button type="button" class="btn btn-sm" style="padding:2px 8px;font-size:11px;background:${lang === "zh-CN" ? "#fff" : "rgba(255,255,255,0.16)"};color:${lang === "zh-CN" ? "#1e3a8a" : "#fff"};border:none;" onclick="window.PsychAIGlossary.setLang('zh-CN')">简中</button>
              <button type="button" class="btn btn-sm" style="padding:2px 8px;font-size:11px;background:${lang === "en" ? "#fff" : "rgba(255,255,255,0.16)"};color:${lang === "en" ? "#1e3a8a" : "#fff"};border:none;" onclick="window.PsychAIGlossary.setLang('en')">EN</button>
              <button type="button" class="btn btn-sm" style="padding:3px 10px;font-size:11.5px;background:rgba(255,255,255,0.2);color:#fff;border:none;margin-left:6px;" onclick="window.PsychAIGlossary.closeModal()">${this._esc(this._uiText("close", lang))}</button>
            </div>
          </div>

          <div style="padding:10px 16px;background:#f8fafc;border-bottom:1px solid #e2e8f0;">
            <input id="psychaiGlossarySearchInput" type="text" class="form-input" value="${this._esc(this.searchQuery)}" placeholder="${this._esc(this._uiText("searchPh", lang))}" style="width:100%;font-size:13px;padding:7px 11px;margin-bottom:8px;" oninput="window.PsychAIGlossary.setSearch(this.value)" />
            <div style="display:flex;gap:5px;flex-wrap:wrap;">
              <button type="button" class="chip-btn ${this.activeCategory === "all" ? "on" : ""}" style="font-size:11.4px;padding:3px 9px;" onclick="window.PsychAIGlossary.setCategory('all')">📚 ${this._esc(this._uiText("allCat", lang))} (${Object.keys(termsObj).length})</button>
              ${cats.map(c => {
                const cnt = Object.values(termsObj).filter(t => t.category === c.id).length;
                return `<button type="button" class="chip-btn ${this.activeCategory === c.id ? "on" : ""}" style="font-size:11.4px;padding:3px 9px;" onclick="window.PsychAIGlossary.setCategory('${c.id}')">${c.icon} ${this._esc(this._pick(c, lang))} (${cnt})</button>`;
              }).join("")}
            </div>
          </div>

          <div class="glossary-modal-body">
            <div class="glossary-list-pane">
              ${filteredIds.length ? filteredIds.map(id => {
                const t = termsObj[id];
                const c = cats.find(x => x.id === t.category);
                return `
                  <div class="glossary-term-item ${id === this.selectedTermId ? "active" : ""}" onclick="window.PsychAIGlossary.selectTerm('${this._esc(id)}')">
                    <div style="font-size:12.4px;font-weight:700;color:#0f172a;">${c ? c.icon + " " : ""}${this._esc(this._pick(t.title, lang))}</div>
                    <div style="font-size:11px;color:#64748b;margin-top:2px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">${this._esc(this._pick(t.short, lang))}</div>
                  </div>`;
              }).join("") : `<div style="padding:18px;text-align:center;color:#64748b;font-size:12.5px;">${this._esc(this._uiText("noMatch", lang))}</div>`}
            </div>

            <div class="glossary-detail-pane">
              ${activeTerm ? `
                ${activeCat ? `<div style="font-size:11.8px;font-weight:700;color:#2563eb;margin-bottom:5px;">${activeCat.icon} ${this._esc(this._pick(activeCat, lang))}</div>` : ""}
                <h3 style="margin:0 0 6px;font-size:20px;font-weight:800;color:#0f172a;">${this._esc(this._pick(activeTerm.title, lang))}</h3>
                <div style="font-size:11.8px;color:#64748b;margin-bottom:14px;">
                  ${lang !== "en" ? `EN: ${this._esc(activeTerm.title?.en || "")}` : `繁中: ${this._esc(activeTerm.title?.["zh-TW"] || "")}`}
                </div>
                <div style="padding:11px 14px;background:#eff6ff;border-left:4px solid #2563eb;border-radius:8px;margin-bottom:16px;">
                  <div style="font-size:11.4px;font-weight:800;color:#1e40af;margin-bottom:4px;">💡 ${this._esc(this._uiText("shortLabel", lang))}</div>
                  <div style="font-size:13.4px;color:#1e293b;line-height:1.65;">${this._esc(this._pick(activeTerm.short, lang))}</div>
                </div>
                <div style="margin-bottom:18px;">
                  <div style="font-size:12.4px;font-weight:800;color:#0f172a;margin-bottom:6px;">📖 ${this._esc(this._uiText("fullLabel", lang))}</div>
                  <div style="font-size:13.4px;color:#334155;line-height:1.78;white-space:pre-line;">${this._esc(this._pick(activeTerm.full, lang))}</div>
                </div>
                ${Array.isArray(activeTerm.related) && activeTerm.related.length ? `
                  <div style="padding-top:12px;border-top:1px solid #e2e8f0;">
                    <div style="font-size:12px;font-weight:700;color:#475569;margin-bottom:6px;">🔗 ${this._esc(this._uiText("relatedLabel", lang))}：</div>
                    <div style="display:flex;gap:6px;flex-wrap:wrap;">
                      ${activeTerm.related.filter(rid => termsObj[rid]).map(rid => `
                        <button type="button" class="btn btn-outline btn-sm" style="font-size:11.6px;padding:3px 9px;" onclick="window.PsychAIGlossary.selectTerm('${this._esc(rid)}')">${this._esc(this._pick(termsObj[rid].title, lang))}</button>
                      `).join("")}
                    </div>
                  </div>` : ""}
              ` : `<div style="color:#64748b;">${this._esc(this._uiText("noMatch", lang))}</div>`}
            </div>
          </div>
        </div>`;

      // Keep search input focus & cursor at end when typing
      if (this.searchQuery) {
        const inp = document.getElementById("psychaiGlossarySearchInput");
        if (inp) {
          inp.focus();
          inp.setSelectionRange(inp.value.length, inp.value.length);
        }
      }
    }
  }

  class PsychAIHelpBadge {
    static render(termId, titleHint = "點擊查看專有名詞短說明與完整百科") {
      if (!termId) return "";
      const safeId = String(termId).replace(/'/g, "\\'");
      return `<span role="button" tabindex="0" class="glossary-q-btn" title="${titleHint}" onclick="event.stopPropagation();event.preventDefault();window.PsychAIGlossary.showPopover(this,'${safeId}')" onkeydown="if(event.key==='Enter'||event.key===' '){event.stopPropagation();event.preventDefault();window.PsychAIGlossary.showPopover(this,'${safeId}');}">?</span>`;
    }

    static renderFeature(featureKey) {
      if (!featureKey) return "";
      return PsychAIHelpBadge.render(featureKey, `點擊查看特徵「${String(featureKey).replace(/"/g, "")}」之百科說明`);
    }
  }

  window.PsychAIGlossary = new PsychAIGlossaryManager();
  window.PsychAIHelpBadge = PsychAIHelpBadge;
  window.openGlossaryModal = (termId = "", category = "") => window.PsychAIGlossary.openModal(termId, category);
})();

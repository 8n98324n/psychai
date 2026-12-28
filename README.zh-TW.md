<div align="right"><sub>版本：v0.2.0 · 最後更新：2026-12-27</sub></div>

<div align="center">

# psychai

面向心理學與多模態行為科學之開源 Python 資料科學工具包

[English](./README.md) | 繁體中文 | [简体中文](./README.zh-CN.md)

</div>

---

`psychai` 是一套獨立、可重複使用、採嚴格物件導向設計的 Python 函式庫（46 個模組、16,149 行程式碼），專為心理學、情感計算與計算社會科學研究打造。研究者可直接於 Python 腳本或 Jupyter Notebook 呼叫使用，亦可作為 [PsychAI Research Assistant](../research_assistant) 圖形化工作台的確定性底層運算引擎。本專案由北京師範大學灣區應用心理學院人工智能與積極心理課題組劉世群老師（[個人網頁](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）製作。

## 三層式架構設計

1. 第一層 — 唯讀資料載入與九大模態萃取：統一三步驟分析介面（`generate_visual_demo` 視覺預覽、`extract_all_features` 批次萃取、`analyze_univariate` 單變項初篩），涵蓋臉部表情、語音韻律、文本語意、眼動、熱影像、身體姿態、步態動態、心搏變異率（HRV/rPPG）與皮電反應（EDA/GSR）。
2. 第二層 — 多模態融合、統計、心理計量與機器學習／強化學習：內建 4 種跨模態融合策略（`early` / `late` / `stacking` / `weighted`）、10 項傳統與重抽樣統計（`PSYCHAI_STATS_REGISTRY`）、4 項心理計量模組（`PSYCHAI_PSYCH_REGISTRY`）與 15 項監督式／非監督式／強化學習模型（`PSYCHAI_ML_REGISTRY`），具備防洩漏切分與二維 PCA 決策邊界診斷。
3. 第三層 — 模態路由大語言模型分析：整合 `ModelModalityRouter`、`FeatureVerbalizer`（將行為生理數值特徵轉譯為標準化心理學自然語言提示）、7 種推論與適應策略（`zero_shot`, `cot`, `knowledge_inj`, `few_shot`, `agentic`, `lora_sft`, `head_ft`）與受試者層級 JSONL 斷點續傳快取。

所有分析器皆回傳統一的三段式可解釋結果字典（`part1` 模型診斷視覺化、`part2` 結構化數值表、`part3` 300-DPI 英文發表級圖檔與統計摘要），並內建機率校準（ECE/Brier）與千次置換檢定。

## 安裝方式

```bash
git clone https://github.com/8n98324n/psychai.git
cd psychai
pip install -e .
```

### 選配：大語言模型（LLM / MLLM）安裝與設定

若需使用第三層 `psychai.llm` 或搭配 `psychai.workbench` 連線本機／雲端大模型：

1. 安裝大模型用戶端依賴：
   ```bash
   pip install -e ".[llm]"
   ```
2. 方式 A — 雲端 API Key（最推薦：設定最快、推理與寫作能力最強）：
   - 設定環境變數（或寫入本機 `.env`，切勿提交至 Git）：
     ```bash
     export OPENAI_API_KEY="your-key"
     export GEMINI_API_KEY="your-key"
     export ANTHROPIC_API_KEY="your-key"
     export DEEPSEEK_API_KEY="your-key"
     export DASHSCOPE_API_KEY="your-key"
     ```
3. 方式 B — 訂閱制 CLI 代理（免額外 API 計費）：
   - 於本機終端安裝並登入已訂閱的 CLI 工具（`claude`、`codex`、`agy`、`opencode`、`qwen`、`kimi`、`zcode`、`codebuddy`）即可直接呼叫。
4. 方式 C — 本機免費離線模型 Ollama（適合 IRB 隱私與離線環境）：
   - 前往 https://ollama.com/download 下載並安裝 Ollama（Windows / macOS / Linux）。
   - 依顯存／記憶體容量下載模型：
     ```bash
     ollama pull qwen2.5:7b      # 8 GB 顯存 / 16 GB 記憶體
     ollama pull qwen2.5:14b     # 12–16 GB 顯存
     ollama pull qwen2.5vl:7b    # 多模態視覺語言模型
     ```
   - 將 OpenAI 相容端點指向 `http://127.0.0.1:11434/v1` 即可離線呼叫。
5. 方式 D — 遠端實驗室 GPU 伺服器（SSH 隧道連線 vLLM / Ollama）：
   ```bash
   ssh -N -L 11434:127.0.0.1:11434 user@your-lab-gpu-server
   ```

## 核心模組（`src/psychai/`）

- `psychai.facial_expression` — MediaPipe 478 特徵點與臉部動作單元萃取
- `psychai.unimodal` — 統一三步驟單模態分析器（`AudioProsodyAnalyzer`、搭載 POPL-v1 之 `TextSemanticAnalyzer`、`PhysioSignalAnalyzer`）
- `psychai.multimodal` — 特徵層與決策層多模態融合（`MultimodalFuser`：早期 / 晚期 / 堆疊 / 加權 / 混合）
- `psychai.statistics` — 10 項經典統計與拔靴／置換檢定模組（支援 APA 報告）
- `psychai.psychometrics` — 評分者信度、EFA/CFA、IRT 與心理網絡分析
- `psychai.machine_learning` — 15 項監督式、非監督式與強化學習分析器（含防洩漏機制）
- `psychai.llm` — `ModelModalityRouter`、`FeatureVerbalizer`、7 大語言模型策略與 JSONL 快取
- `psychai.rigor` — 校準誤差（ECE/Brier）、置換負對照與受試者分組防洩漏檢核（`ScientificRigorEvaluator`）
- `psychai.document` 與 `psychai.publishing` — 雙欄學術 PDF 版面萃取（`PdfLayoutExtractor`）與投稿前合規稽核（`PresubmissionAuditor`）
- `psychai.i18n`、`psychai.utils`、`psychai.visualization`、`psychai.data`、`psychai.cloud` — 多語系字體（`LocalizationManager`）、模型權重快取（`ModelCacheManager`）、300-DPI 繪圖與資料工具

## 測試與品質驗證

```bash
pip install -e ".[dev]"
pytest
flake8 src/psychai
```

## 教學範例與配套工作台

- 完整可重現教學範例（7 項心理學公開資料集實例）：[`tutorials/tutorial_1`](https://github.com/8n98324n/tutorials/tree/main/tutorial_1)
- 零程式碼圖形化科研工作台：[PsychAI Research Assistant](../research_assistant)

## 第三方開源授權與版權宣告

本專案整合、封裝或改寫參考了多項開源科研專案與工具函式庫，包含 **ASReview**（Apache-2.0）、**OpenScientist**（Apache-2.0）、**BabelDOC**（AGPL-3.0）、**PaperPush**（GPL-3.0）、**IS2AI 紅外熱成像地標**（MIT）、**MediaPipe**（Apache-2.0）、**PyMuPDF**（AGPL-3.0）、**openSMILE**（Python 封裝為 MIT，惟底層引擎限**非商業學術研究免費使用**，商業用途需另向 audEERING GmbH 取得授權），以及公開教學資料集（**CREMA-D** ODbL v1.0、**BIDMC** ODC-By v1.0、**NeuroKit2** MIT、**GoEmotions** Apache-2.0、**KTH／UCI EEG** 學術研究授權）。

- 所有改寫或整合自 Apache-2.0、MIT、BSD、GPL-3.0 與 AGPL-3.0 專案之模組均與本倉庫授權條款完全相容，並依法保留原作者版權聲明與修改說明（不代表原作者或機構之背書）。
- 公開資料集一律保留其原始授權條款，**不適用**本倉庫的程式碼開源協議，僅供學術研究與教學示範。
- 完整第三方開源軟體、預訓練模型與資料集授權清冊請見 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)。

## 授權條款與引用方式

本專案採用 GNU Affero General Public License v3.0（AGPL-3.0） 開源授權，完整條款請參閱 [`LICENSE`](./LICENSE)。

若您在研究、軟體或學術論文中使用 `psychai`，請引用以下文獻（亦可點擊 GitHub 右側的 「Cite this repository」 或參考 [`CITATION.cff`](./CITATION.cff)）：

1. Liu, I. (2026). PsychAI: An open-source data science toolkit for psychology researchers. *PsyArXiv*. https://doi.org/10.31234/sftna
2. Liu, I., Zhong, Q., Lin, L., Qiu, T., Lu, B., Kao, M.-H., & Ni, S. (2026). Addressing the psychological small-sample problem with multimodal large language models: Evidence from moral emotion recognition studies. *PsyArXiv*. https://doi.org/10.31234/wzffu_v1

```bibtex
@article{liu2026psychai_toolkit,
  author  = {Liu, Ivan},
  title   = {PsychAI: An Open-Source Data Science Toolkit for Psychology Researchers},
  journal = {PsyArXiv},
  year    = {2026},
  doi     = {10.31234/sftna},
  url     = {https://doi.org/10.31234/sftna}
}

@article{liu2026psychai_mllm,
  author  = {Liu, Ivan and Zhong, Qi and Lin, Lufeng and Qiu, Tong and Lu, Bin and Kao, Ming-Hung and Ni, Shiguang},
  title   = {Addressing the Psychological Small-Sample Problem with Multimodal Large Language Models: Evidence from Moral Emotion Recognition Studies},
  journal = {PsyArXiv},
  year    = {2026},
  doi     = {10.31234/wzffu_v1},
  url     = {https://doi.org/10.31234/wzffu_v1}
}
```

## AI 輔助開發與作者貢獻說明

本專案秉持開放科學與學術透明原則，明確揭露人類作者與人工智慧（AI）在本函式庫中的分工：

- 人類作者核心主導（劉世群 / Ivan Liu）：提出三層式物件導向架構、心理學多模態特徵體系（9 大模態與 POPL 開放心理詞典）、防資料洩漏交叉驗證、機率校準（ECE/Brier）與置換負對照規範，並提供源自情感計算課程的原始演算法原型；全程主導演算法驗收並對本庫承擔最終責任。
- AI 程式助手的角色（開發期）：在人類作者的架構指導與程式碼審查下，AI 程式代理（如 Antigravity/Gemini、Claude Code、Codex 等）協助完成物件導向模組重構、英文註解與型別標註補全、統一三段式輸出介面適配與單元測試編寫；所有程式碼皆經確定性數值保真度驗證後方才合入倉庫。
- AI 在運行期的嚴格邊界：第 1 層（特徵萃取）與第 2 層（融合／統計／心理測量／機器學習）100% 為確定性數學與統計運算，完全不呼叫任何大語言模型；僅第 3 層（`psychai.llm`）在研究者顯式呼叫時提供可選的模態路由推論與特徵轉文本功能。

## 開源致謝與參考專案

`psychai` 在核心演算法實作中基於以下開源科研庫與文件／出版工具建構，特此致謝：

- 多模態、統計、NLP 與機器學習底層庫：[MediaPipe](https://github.com/google-ai-edge/mediapipe)、[openSMILE](https://github.com/audeering/opensmile-python)、[MNE-Python](https://github.com/mne-tools/mne-python)、[SHAP](https://github.com/shap/shap)、[scikit-learn](https://github.com/scikit-learn/scikit-learn)、[XGBoost](https://github.com/dmlc/xgboost)、[PyTorch](https://github.com/pytorch/pytorch)、[statsmodels](https://github.com/statsmodels/statsmodels)、[Plotly](https://github.com/plotly/plotly.py)、[OpenCV](https://github.com/opencv/opencv)、[Gensim](https://github.com/piskvorky/gensim)、[jieba](https://github.com/fxsjy/jieba)、[OpenCC](https://github.com/BYVoid/OpenCC) 與 [Ollama](https://github.com/ollama/ollama)。
- 文件萃取與投稿體檢模組：[BabelDOC](https://github.com/funstory-ai/BabelDOC)（啟發 `psychai.document` 雙欄 PDF 版面萃取）與 [PaperPush](https://github.com/pachterlab/paperpush)（BSD-2-Clause；啟發 `psychai.publishing` 投稿前合規體檢）。

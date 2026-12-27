<div align="right"><sub>版本：<b>v0.2.0</b> · 最後更新：<b>2026-12-27</b></sub></div>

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
2. 方式 A — 本機免費離線模型 Ollama（IRB 隱私與零費用首選）：
   - 前往 https://ollama.com/download 下載並安裝 Ollama（Windows / macOS / Linux）。
   - 依顯存／記憶體容量下載模型：
     ```bash
     ollama pull qwen2.5:7b      # 8 GB 顯存 / 16 GB 記憶體
     ollama pull qwen2.5:14b     # 12–16 GB 顯存
     ollama pull qwen2.5vl:7b    # 多模態視覺語言模型
     ```
   - 將 OpenAI 相容端點指向 `http://127.0.0.1:11434/v1` 即可離線呼叫。
3. 方式 B — 雲端 API Key：
   - 設定環境變數（或寫入本機 `.env`，切勿提交至 Git）：
     ```bash
     export OPENAI_API_KEY="your-key"
     export GEMINI_API_KEY="your-key"
     export ANTHROPIC_API_KEY="your-key"
     export DEEPSEEK_API_KEY="your-key"
     export DASHSCOPE_API_KEY="your-key"
     ```
4. 方式 C — 遠端實驗室 GPU 伺服器（SSH 隧道連線 vLLM / Ollama）：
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

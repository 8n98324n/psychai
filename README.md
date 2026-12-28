<div align="right"><sub>Version: v0.2.0 · Last Updated: 2026-12-27</sub></div>

<div align="center">

# psychai

An Open-Source Python Data Science Toolkit for Psychology & Multimodal Behavioral Science

English | [繁體中文](./README.zh-TW.md) | [简体中文](./README.zh-CN.md)

</div>

---

`psychai` is a standalone, reusable, strict object-oriented Python library (46 modules, 16,149 LOC) designed for psychology, affective computing, and computational social science research. It can be used directly in Python scripts or Jupyter Notebooks, or serve as the deterministic computational backbone for [PsychAI Research Assistant](../research_assistant). This project is developed by Prof. Shiqun Liu (Ivan Liu), Artificial Intelligence and Positive Psychology Research Group, Bay Area School of Applied Psychology, Beijing Normal University ([Personal Webpage](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)).

## Three-Layer Architecture

1. Layer 1 — Read-Only Data Loading & 9-Modality Extraction: Unified 3-step analyzers (`generate_visual_demo`, `extract_all_features`, `analyze_univariate`) across facial expression, speech acoustics, text semantics, eye tracking, thermal imaging, body pose, gait dynamics, cardiac HRV/rPPG, and EDA/GSR.
2. Layer 2 — Multimodal Fusion, Statistics, Psychometrics & ML/RL: 4 fusion strategies (`early`, `late`, `stacking`, `weighted`), 10 statistical analyzers (`PSYCHAI_STATS_REGISTRY`), 4 psychometric analyzers (`PSYCHAI_PSYCH_REGISTRY`), and 15 machine learning & reinforcement learning analyzers (`PSYCHAI_ML_REGISTRY`) with leakage guards and 2D PCA decision boundaries.
3. Layer 3 — Modality-Routed LLM / MLLM Analysis: `ModelModalityRouter`, `FeatureVerbalizer` (z-scored behavioral features to psychological natural-language prompts), 7 adaptation strategies (`zero_shot`, `cot`, `knowledge_inj`, `few_shot`, `agentic`, `lora_sft`, `head_ft`), and participant-level JSONL resume caching.

All analyzers return a standardized 3-part interpretable result dictionary (`part1` diagnostic visual, `part2` structured table, `part3` 300-DPI English publication figure & summary) with built-in calibration (ECE/Brier) and permutation rigor checks.

## Installation

```bash
git clone https://github.com/8n98324n/psychai.git
cd psychai
pip install -e .
```

### Optional: Large Language Model (LLM / MLLM) Installation & Setup

To use Layer 3 (`psychai.llm`) or the shared `psychai.workbench` engine with local or cloud LLMs:

1. Install LLM client dependencies:
   ```bash
   pip install -e ".[llm]"
   ```
2. Option A — Cloud API Keys (Recommended — Fastest Setup & Highest Reasoning Quality):
   - Export environment variables (or place them in a local `.env` file excluded from Git):
     ```bash
     export OPENAI_API_KEY="your-key"
     export GEMINI_API_KEY="your-key"
     export ANTHROPIC_API_KEY="your-key"
     export DEEPSEEK_API_KEY="your-key"
     export DASHSCOPE_API_KEY="your-key"
     ```
3. Option B — Subscription CLI Agents (No Separate API Billing):
   - Route through subscribed CLI agents (`claude`, `codex`, `agy`, `opencode`, `qwen`, `kimi`, `zcode`, `codebuddy`) after completing one-time login in your terminal.
4. Option C — Local Free Offline LLM via Ollama (For IRB Privacy & Offline Use):
   - Download and install Ollama from https://ollama.com/download (Windows / macOS / Linux).
   - Pull a model matching your VRAM/RAM:
     ```bash
     ollama pull qwen2.5:7b      # 8 GB VRAM / 16 GB RAM
     ollama pull qwen2.5:14b     # 12–16 GB VRAM
     ollama pull qwen2.5vl:7b    # Multimodal vision-language model
     ```
   - Point any OpenAI-compatible client or `psychai.llm` router to `http://127.0.0.1:11434/v1`.
5. Option D — Remote Lab GPU Server (vLLM / Ollama over SSH):
   ```bash
   ssh -N -L 11434:127.0.0.1:11434 user@your-lab-gpu-server
   ```

## Core Modules (`src/psychai/`)

- `psychai.facial_expression` — MediaPipe 478-landmark & blendshape feature extraction
- `psychai.unimodal` — Unified 3-step unimodal analyzers (`AudioProsodyAnalyzer`, `TextSemanticAnalyzer` with POPL-v1, `PhysioSignalAnalyzer`)
- `psychai.multimodal` — Feature-level & decision-level multimodal fusion (`MultimodalFuser`: `early` / `late` / `stacking` / `weighted` / `hybrid`)
- `psychai.statistics` — 10 classical & resampling statistical analyzers with APA reporting
- `psychai.psychometrics` — Inter-rater reliability, EFA/CFA, IRT, and psychological network analysis
- `psychai.machine_learning` — 15 supervised, unsupervised, and reinforcement learning analyzers with leakage prevention
- `psychai.llm` — `ModelModalityRouter`, `FeatureVerbalizer`, 7 LLM strategies, and JSONL caching
- `psychai.rigor` — Calibration (ECE/Brier), permutation negative controls, and GroupKFold leakage guardrails (`ScientificRigorEvaluator`)
- `psychai.document` & `psychai.publishing` — 2-column PDF layout extraction (`PdfLayoutExtractor`) and pre-submission compliance audits (`PresubmissionAuditor`)
- `psychai.i18n`, `psychai.utils`, `psychai.visualization`, `psychai.data`, `psychai.cloud` — Localization (`LocalizationManager`), model weight caching (`ModelCacheManager`), 300-DPI charts, and data utilities

## Verification

```bash
pip install -e ".[dev]"
pytest
flake8 src/psychai
```

## Tutorials & Companion Workbench

- Reproducible Tutorials (7 Public Psychology Benchmarks): [`tutorials/tutorial_1`](https://github.com/8n98324n/tutorials/tree/main/tutorial_1)
- Zero-Code GUI Research Workbench: [PsychAI Research Assistant](../research_assistant)

## Third-Party Licenses & Compliance Notice

This project integrates, wraps, or adapts workflows and libraries from the open-source research community—including **ASReview** (Apache-2.0), **OpenScientist** (Apache-2.0), **BabelDOC** (AGPL-3.0), **PaperPush** (GPL-3.0), **IS2AI Thermal Landmarks** (MIT), **MediaPipe** (Apache-2.0), **PyMuPDF** (AGPL-3.0), **openSMILE** (MIT wrapper; underlying binary is **non-commercial academic research only** unless separately licensed from audEERING GmbH), and public benchmark datasets (**CREMA-D** ODbL v1.0, **BIDMC** ODC-By v1.0, **NeuroKit2** MIT, **GoEmotions** Apache-2.0, **KTH / UCI EEG** Open Research).

- All adapted/modified Apache-2.0, MIT, BSD, GPL-3.0, and AGPL-3.0 components are FSF-compatible with this repository's license, retain their original upstream copyright notices, and clearly document our modifications.
- Public datasets retain their own original licenses and are **not** covered by this repository's software license.
- See [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md) for the complete license matrix, modification disclosures, and non-endorsement notice.

## License & Citation

This project is licensed under the GNU Affero General Public License v3.0 (AGPL-3.0) — see [`LICENSE`](./LICENSE) for full terms.

If you use `psychai` in your research, software, or publications, please cite the following papers (also available via GitHub's "Cite this repository" button / [`CITATION.cff`](./CITATION.cff)):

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

## AI Assistance & Authorship Disclosure

In accordance with open-science transparency standards, we clearly disclose the respective roles of the human author and AI tools in this repository:

- Human Author Leadership (Prof. Shiqun Liu / Ivan Liu): Conceived the three-layer object-oriented architecture, multimodal behavioral feature taxonomy (9 modalities and the open POPL lexicon), leakage-guarded cross-validation, calibration (ECE/Brier) and permutation negative-control standards, and original affective-computing teaching prototypes; directed all algorithmic specifications, scientific verification, and assumes full responsibility for the library.
- Role of AI Coding Assistants (Development Time): Under human architectural guidance and code review, AI coding agents (e.g., Antigravity/Gemini, Claude Code, Codex) assisted with object-oriented refactoring, English docstrings and type annotations, standardized three-part output adapters, and automated unit tests. All AI-assisted code was verified against deterministic statistical and numerical parity benchmarks before inclusion.
- Strict Runtime Boundaries of AI: Layer 1 (multimodal feature extraction) and Layer 2 (multimodal fusion, statistics, psychometrics, and machine learning) are 100% deterministic mathematical and statistical computations that invoke zero LLMs. Only the optional Layer 3 (`psychai.llm`) provides modality-routed LLM inference and z-score feature verbalization when explicitly called by the researcher.

## Open-Source Acknowledgments & Referenced Projects

`psychai` builds upon the following open-source scientific libraries and document/publishing utilities:

- Multimodal, Statistical, NLP & ML Backbones: [MediaPipe](https://github.com/google-ai-edge/mediapipe), [openSMILE](https://github.com/audeering/opensmile-python), [MNE-Python](https://github.com/mne-tools/mne-python), [SHAP](https://github.com/shap/shap), [scikit-learn](https://github.com/scikit-learn/scikit-learn), [XGBoost](https://github.com/dmlc/xgboost), [PyTorch](https://github.com/pytorch/pytorch), [statsmodels](https://github.com/statsmodels/statsmodels), [Plotly](https://github.com/plotly/plotly.py), [OpenCV](https://github.com/opencv/opencv), [Gensim](https://github.com/piskvorky/gensim), [jieba](https://github.com/fxsjy/jieba), [OpenCC](https://github.com/BYVoid/OpenCC), and [Ollama](https://github.com/ollama/ollama).
- Document & Pre-Submission Modules: [BabelDOC](https://github.com/funstory-ai/BabelDOC) (inspires `psychai.document` dual-column PDF layout extraction) and [PaperPush](https://github.com/pachterlab/paperpush) (BSD-2-Clause; inspires `psychai.publishing` pre-submission compliance auditing).

<div align="center">

# psychai

**An Open-Source Python Data Science Toolkit for Psychology & Multimodal Behavioral Science**

**English** | [繁體中文](./README.zh-TW.md) | [简体中文](./README.zh-CN.md)

</div>

---

`psychai` is a standalone, reusable, strict object-oriented Python library (46 modules, 16,149 LOC) designed for psychology, affective computing, and computational social science research. It can be used directly in Python scripts or Jupyter Notebooks, or serve as the deterministic computational backbone for [PsychAI Research Assistant](../research_assistant).

## Three-Layer Architecture

1. **Layer 1 — Read-Only Data Loading & 9-Modality Extraction**: Unified 3-step analyzers (`generate_visual_demo`, `extract_all_features`, `analyze_univariate`) across facial expression, speech acoustics, text semantics, eye tracking, thermal imaging, body pose, gait dynamics, cardiac HRV/rPPG, and EDA/GSR.
2. **Layer 2 — Multimodal Fusion, Statistics, Psychometrics & ML/RL**: 4 fusion strategies (`early`, `late`, `stacking`, `weighted`), 10 statistical analyzers (`PSYCHAI_STATS_REGISTRY`), 4 psychometric analyzers (`PSYCHAI_PSYCH_REGISTRY`), and 15 machine learning & reinforcement learning analyzers (`PSYCHAI_ML_REGISTRY`) with leakage guards and 2D PCA decision boundaries.
3. **Layer 3 — Modality-Routed LLM / MLLM Analysis**: `ModelModalityRouter`, `FeatureVerbalizer` (z-scored behavioral features to psychological natural-language prompts), 7 adaptation strategies (`zero_shot`, `cot`, `knowledge_inj`, `few_shot`, `agentic`, `lora_sft`, `head_ft`), and participant-level JSONL resume caching.

All analyzers return a standardized 3-part interpretable result dictionary (`part1` diagnostic visual, `part2` structured table, `part3` 300-DPI English publication figure & summary) with built-in calibration (ECE/Brier) and permutation rigor checks.

## Installation

```bash
git clone https://github.com/8n98324n/psychai.git
cd psychai
pip install -e .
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

- **Reproducible Tutorials (7 Public Psychology Benchmarks)**: [`tutorials/tutorial_1`](https://github.com/8n98324n/tutorials/tree/main/tutorial_1)
- **Zero-Code GUI Research Workbench**: [PsychAI Research Assistant](../research_assistant)


## License & Citation

This project is licensed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** — see [`LICENSE`](./LICENSE) for full terms.

If you use `psychai` in your research, software, or publications, please cite the following papers (also available via GitHub's **"Cite this repository"** button / [`CITATION.cff`](./CITATION.cff)):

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

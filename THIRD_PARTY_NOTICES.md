# Third-Party Licenses, Modifications & Attribution Notices

This document provides complete open-source license disclosures, modification statements, and dataset attributions for all third-party repositories, Python packages, pre-trained models, and public datasets referenced, wrapped, or adapted in the **PsychAI ecosystem** (`psychai`, `PsychAI Scientist`, `PsychAI RA`, and `tutorials`).

> **Important Compliance Notice**
> 1. **Own Code License**: `psychai`, `PsychAI Scientist`, and `PsychAI RA` are licensed under **GNU AGPL-3.0**; `tutorials` code and documentation are licensed under **MIT**.
> 2. **Modification & Clean-Room Adaptation Disclosure (Apache-2.0 §4 / AGPL-3.0 / GPL-3.0)**: Where workflow designs, screening heuristics, layout-extraction logic, or validation schemas are adapted from or inspired by upstream open-source projects (including **ASReview**, **OpenScientist**, **BabelDOC**, **PaperPush**, and **IS2AI**), all modifications and integrations were authored by the PsychAI team in 2026 under **AGPL-3.0** (which is FSF-compatible with Apache-2.0, MIT, BSD, GPL-3.0, and AGPL-3.0). Original upstream copyrights and licenses remain with their respective authors.
> 3. **Non-Commercial Research Caveat (`openSMILE`)**: While the `opensmile` Python wrapper is MIT-licensed, the underlying **openSMILE** C++ feature-extraction binary distributed by audEERING GmbH is licensed for **non-commercial academic research only**. Any commercial deployment using openSMILE requires a separate commercial license from audEERING GmbH.
> 4. **Public Dataset License Independence**: Public datasets referenced or bundled for teaching demonstration (`PsychAI_OmniDemo_v1`) are **NOT** covered by this repository's AGPL-3.0 or MIT code license. Each dataset retains its own original license (ODbL v1.0, ODC-By v1.0, MIT, Apache-2.0, or Open Academic Research) and is provided strictly for academic research and pedagogical demonstration.
> 5. **Non-Endorsement & Trademarks**: References to upstream projects, tools, and datasets are strictly for scholarly citation and open-source attribution and do not imply endorsement by or affiliation with the original authors or institutions.

---

## 1. Upstream Open-Source Research Projects (Adapted / Integrated Workflows)

| Project | Repository | Verified License | How Used in PsychAI | Compliance & Attribution Notes |
| :--- | :--- | :--- | :--- | :--- |
| **ASReview** | https://github.com/asreview/asreview | **Apache-2.0** | Active-learning screening workflow & PRISMA screening concepts adapted in `sr_engine.py` | Apache-2.0 → AGPL-3.0 compatible; modified/adapted by PsychAI (2026); original copyright © ASReview Lab, Utrecht University. |
| **OpenScientist** | https://github.com/openscientist-io/openscientist | **Apache-2.0** | Stage 4.3 falsification audit, negative-control permutation & counter-hypothesis framework (`falsification.py`) | Apache-2.0 → AGPL-3.0 compatible; modified/adapted by PsychAI (2026); original copyright © OpenScientist authors. |
| **BabelDOC** | https://github.com/funstory-ai/BabelDOC | **AGPL-3.0** | Bilingual PDF layout extraction & document translation workflow (`pdf_layout_extractor.py`) | Same license (AGPL-3.0); original copyright © Funstory-AI / BabelDOC authors; derivative kept under AGPL-3.0. |
| **PaperPush** | https://github.com/pachterlab/paperpush | **GPL-3.0** | Stage 5.5 pre-submission venue validation & reviewer-matching workflow (`presubmission.py`) | GPL-3.0 compatible with AGPL-3.0 (§13); clean-room Python implementation inspired by PaperPush; credit © Pachter Lab. |
| **IS2AI Thermal Facial Landmarks** | https://github.com/IS2AI/thermal-facial-landmarks-detection | **MIT** | Thermal face ROI landmark detection workflow & dynamically downloaded pre-trained dlib weights | MIT compatible; copyright © IS2AI. Pre-trained model weights are fetched on-demand via `bootstrap_models.py` (not committed to Git). |

---

## 2. Core Python Libraries, Runtime Tools & Documentation Engines (External Dependencies)

| Package / Tool | Repository | License | Role |
| :--- | :--- | :--- | :--- |
| **openSMILE / opensmile-python** | https://github.com/audeering/opensmile-python | **MIT (wrapper) / audEERING Non-Commercial Research License (engine)** | GeMAPS speech acoustics extraction (**non-commercial academic use only** without audEERING commercial license) |
| **MediaPipe** | https://github.com/google-ai-edge/mediapipe | **Apache-2.0** | 478-point facial landmarks, Blendshapes, iris eye tracking, and 33-point body/gait pose |
| **PyMuPDF (`fitz`)** | https://github.com/pymupdf/PyMuPDF | **AGPL-3.0** | Local PDF rendering & text extraction (compatible with AGPL-3.0) |
| **OpenCC** | https://github.com/BYVoid/OpenCC | **Apache-2.0** | Traditional ↔ Simplified Chinese academic terminology conversion |
| **uv** | https://github.com/astral-sh/uv | **Apache-2.0 / MIT** | Portable zero-install Python environment launcher |
| **OpenCV** | https://github.com/opencv/opencv | **Apache-2.0** | Video frame decoding, Farneback optical flow & computer vision features |
| **dlib** | https://github.com/davisking/dlib | **BSL-1.0** | Thermal facial detector & landmark inference |
| **scikit-learn / SciPy / NumPy / Pandas / Statsmodels** | https://github.com/scikit-learn/scikit-learn | **BSD-3-Clause** | Traditional statistics, preprocessing, psychometrics & machine learning |
| **PyTorch** | https://github.com/pytorch/pytorch | **BSD-3-Clause** | Deep learning (RNN/GRU/BiLSTM/Transformer/CNN/ViT) |
| **XGBoost** | https://github.com/dmlc/xgboost | **Apache-2.0** | Gradient boosted decision trees |
| **MNE-Python** | https://github.com/mne-tools/mne-python | **BSD-3-Clause** | EEG spectral & neurophysiological analysis |
| **SHAP / Plotly / Matplotlib / Seaborn** | https://github.com/plotly/plotly.py | **MIT / PSF / BSD-3** | Interactive 3D EEG surfaces, explainability & 300-DPI figures |
| **jieba / gensim** | https://github.com/fxsjy/jieba | **MIT / LGPL-2.1** | Chinese tokenization & topic modeling |
| **Ollama** | https://github.com/ollama/ollama | **MIT** | Local offline open-weight LLM/MLLM runtime |
| **MkDocs Material / mkdocs-static-i18n** | https://github.com/squidfunk/mkdocs-material | **MIT** | Trilingual online eBook static site generation (`tutorials`) |

---

## 3. Public Research Datasets (Tutorial & Pedagogical Demonstration Only)

| Dataset | Source / Citation | License | Usage & Attribution Requirement |
| :--- | :--- | :--- | :--- |
| **CREMA-D** | Cao et al. (2014) · https://github.com/CheyneyComputerScience/CREMA-D | **ODbL v1.0** | Raw facial/speech clips (`video_audio/`); attribution required under ODbL v1.0. |
| **PhysioNet BIDMC PPG & Respiration** | Pimentel et al. (2017) · PhysioNet | **ODC-By v1.0** | Raw 125 Hz PPG/ECG waveforms (`cardiac_hrv/`); attribution required under ODC-By v1.0. |
| **KTH Human Action (`walking`)** | Schuldt et al. (2004) | **Open Academic Research** | Raw walking videos (`gait/`); academic/teaching use only. |
| **Chips Thermal Face Dataset** | https://github.com/dev-chip/chips-thermal-face-dataset | **Open GitHub / Research** | Raw thermal facial images (`thermal/`); teaching demonstration only. |
| **NeuroKit2 Sample EDA** | Makowski et al. (2021) · NeuroKit2 | **MIT** | Raw 100 Hz EDA stream (`eda_gsr/`). |
| **UCI EEG Database** | Begleiter / UCI ML Repository | **Open Academic Research** | Raw 256 Hz multi-channel EEG (`eeg/`); academic/teaching use only. |
| **GoEmotions** | Demszky et al. (2020) · Google Research | **Apache-2.0** | Text emotion samples (`transcripts/`). |

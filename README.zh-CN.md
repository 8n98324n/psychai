<div align="right"><sub>版本：<b>v0.2.0</b> · 最后更新：<b>2026-12-27</b></sub></div>

<div align="center">

# psychai

面向心理学与多模态行为科学的开源 Python 数据科学工具包

[English](./README.md) | [繁體中文](./README.zh-TW.md) | 简体中文

</div>

---

`psychai` 是一套独立、可复用、采用严格面向对象设计的 Python 函数库（46 个模块、16,149 行代码），专为心理学、情感计算与计算社会科学研究打造。研究者可直接在 Python 脚本或 Jupyter Notebook 中调用，也可作为 [PsychAI Research Assistant](../research_assistant) 图形化工作台的确定性底层计算引擎。本项目由北京师范大学湾区应用心理学院人工智能与积极心理课题组刘世群老师（[个人网页](https://basaps.bnu.edu.cn/szdw/zrjs/fg/ae50d47a263f4df38ab9fb3bac33f336.htm)）制作。

## 三层式架构设计

1. 第一层 — 只读数据加载与九大模态提取：统一三步骤分析接口（`generate_visual_demo` 视觉预览、`extract_all_features` 批量提取、`analyze_univariate` 单变量初筛），覆盖面部表情、语音韵律、文本语义、眼动、热成像、身体姿态、步态动态、心率变异性（HRV/rPPG）与皮肤电反应（EDA/GSR）。
2. 第二层 — 多模态融合、统计、心理计量与机器学习／强化学习：内置 4 种跨模态融合策略（`early` / `late` / `stacking` / `weighted`）、10 项传统与重抽样统计（`PSYCHAI_STATS_REGISTRY`）、4 项心理计量模块（`PSYCHAI_PSYCH_REGISTRY`）与 15 项监督式／无监督式／强化学习模型（`PSYCHAI_ML_REGISTRY`），内置防泄漏切分与二维 PCA 决策边界诊断。
3. 第三层 — 模态路由大语言模型分析：整合 `ModelModalityRouter`、`FeatureVerbalizer`（将行为生理数值特征转译为标准化心理学自然语言提示）、7 种推理与适配策略（`zero_shot`, `cot`, `knowledge_inj`, `few_shot`, `agentic`, `lora_sft`, `head_ft`）以及受试者层级 JSONL 断点续传缓存。

所有分析器均返回统一的三段式可解释结果字典（`part1` 模型诊断可视化、`part2` 结构化数值表、`part3` 300-DPI 英文发表级图档与统计摘要），并内置概率校准（ECE/Brier）与千次置换检验。

## 安装方式

```bash
git clone https://github.com/8n98324n/psychai.git
cd psychai
pip install -e .
```

### 可选：大语言模型（LLM / MLLM）安装与配置

若需使用第三层 `psychai.llm` 或配合 `psychai.workbench` 连接本地／云端大模型：

1. 安装大模型客户端依赖：
   ```bash
   pip install -e ".[llm]"
   ```
2. 方式 A — 本地免费离线模型 Ollama（IRB 隐私与零费用首选）：
   - 前往 https://ollama.com/download 下载并安装 Ollama（Windows / macOS / Linux）。
   - 按显存／内存容量拉取模型：
     ```bash
     ollama pull qwen2.5:7b      # 8 GB 显存 / 16 GB 内存
     ollama pull qwen2.5:14b     # 12–16 GB 显存
     ollama pull qwen2.5vl:7b    # 多模态视觉语言模型
     ```
   - 将 OpenAI 兼容端点指向 `http://127.0.0.1:11434/v1` 即可离线调用。
3. 方式 B — 云端 API Key：
   - 设置环境变量（或写入本地 `.env`，切勿提交至 Git）：
     ```bash
     export OPENAI_API_KEY="your-key"
     export GEMINI_API_KEY="your-key"
     export ANTHROPIC_API_KEY="your-key"
     export DEEPSEEK_API_KEY="your-key"
     export DASHSCOPE_API_KEY="your-key"
     ```
4. 方式 C — 远程实验室 GPU 服务器（SSH 隧道连接 vLLM / Ollama）：
   ```bash
   ssh -N -L 11434:127.0.0.1:11434 user@your-lab-gpu-server
   ```

## 核心模块（`src/psychai/`）

- `psychai.facial_expression` — MediaPipe 478 特征点与面部动作单元提取
- `psychai.unimodal` — 统一三步骤单模态分析器（`AudioProsodyAnalyzer`、搭载 POPL-v1 的 `TextSemanticAnalyzer`、`PhysioSignalAnalyzer`）
- `psychai.multimodal` — 特征层与决策层多模态融合（`MultimodalFuser`：早期 / 晚期 / 堆叠 / 加权 / 混合）
- `psychai.statistics` — 10 项经典统计与自助法／置换检验模块（支持 APA 报告）
- `psychai.psychometrics` — 评分者信度、EFA/CFA、IRT 与心理网络分析
- `psychai.machine_learning` — 15 项监督式、无监督式与强化学习分析器（含防泄漏机制）
- `psychai.llm` — `ModelModalityRouter`、`FeatureVerbalizer`、7 大语言模型策略与 JSONL 缓存
- `psychai.rigor` — 校准误差（ECE/Brier）、置换负对照与受试者分组防泄漏检核（`ScientificRigorEvaluator`）
- `psychai.document` 与 `psychai.publishing` — 双栏学术 PDF 版面提取（`PdfLayoutExtractor`）与投稿前合规稽核（`PresubmissionAuditor`）
- `psychai.i18n`、`psychai.utils`、`psychai.visualization`、`psychai.data`、`psychai.cloud` — 多语系字体（`LocalizationManager`）、模型权重缓存（`ModelCacheManager`）、300-DPI 绘图与数据工具

## 测试与质量验证

```bash
pip install -e ".[dev]"
pytest
flake8 src/psychai
```

## 教学案例与配套工作台

- 完整可复现教学案例（7 项心理学公开数据集实例）：[`tutorials/tutorial_1`](https://github.com/8n98324n/tutorials/tree/main/tutorial_1)
- 零代码图形化科研工作台：[PsychAI Research Assistant](../research_assistant)


## 开源许可与引用方式

本项目采用 GNU Affero General Public License v3.0（AGPL-3.0） 开源许可，完整条款请参阅 [`LICENSE`](./LICENSE)。

若您在研究、软件或学术论文中使用 `psychai`，请引用以下文献（也可直接点击 GitHub 右侧的 “Cite this repository” 或参考 [`CITATION.cff`](./CITATION.cff)）：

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

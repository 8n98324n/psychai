# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Enumerations of supported LLM providers (LLMType) and model identifiers (LLMModel)."""

from enum import Enum


class LLMType(Enum):
    """AI provider enumeration"""

    OPENAI = "openai"  # OpenAI API
    GEMINI = "gemini"  # OpenAI API
    GEMINI_VERTEX = "gemini_vertex"  # OpenAI API
    DEEPSEEK = "deepseek"  # DeepSeek API
    ZHIPUAI = "zhipuai"
    VOLCANO = "volcano"  # Doubao
    QIANFAN = "qianfan"  # Alibaba Cloud domestic
    ALIYUN_D = "aliyun_domestic"  # Alibaba Cloud domestic
    ALIYUN_E = "aliyun_external"  # Alibaba Cloud overseas
    AWS = "aws"  # AWS Bedrock API
    ANTHROPIC = "anthropic"  # Anthropic Claude API (official `anthropic` SDK)
    SENTENCE_TRANSFORMER = "sentence_transformer"
    AUTO_MODEL = "auto_model"
    CAUSAL_MODEL = "causal_model"
    CAUSAL_MODEL_INS = "causal_model_tuned_for_instruction"
    UNSLOTH_MODEL = "unsloth"


#  Define AI model (Model)
class LLMModel(Enum):
    """AI model enumeration, including OpenAI, DeepSeek and AWS"""

    # OpenAI model
    GPT_4O = ("gpt-4o", LLMType.OPENAI)
    GPT_4O_MINI = ("gpt-4o-mini", LLMType.OPENAI)
    GPT_35_TURBO = ("gpt-3.5-turbo", LLMType.OPENAI)
    GPT_5_NANO = ("gpt-5-nano-2025-08-07", LLMType.OPENAI)
    GPT_6_ASTRA = ("gpt-6-astra", LLMType.OPENAI)
    GPT_6_LUNA = ("gpt-6-luna", LLMType.OPENAI)
    OPENAI_TEXT_EMBEDDING_3_SMALL = ("text-embedding-3-small", LLMType.OPENAI)

    # Gemini model
    GEMINI_1_5_PRO = ("models/gemini-1.5-pro", LLMType.GEMINI)
    GEMINI_2_0_FLASH = ("models/gemini-2.0-flash", LLMType.GEMINI)
    GEMINI_2_5_FLASH = ("models/gemini-2.5-flash", LLMType.GEMINI)
    GEMINI_3_0_PRO = ("models/gemini-3-pro-preview", LLMType.GEMINI)
    GEMINI_3_0_FLASH = ("models/gemini-3-flash-preview", LLMType.GEMINI)
    GEMINI_3_8_FLASH = ("models/gemini-3.8-flash", LLMType.GEMINI)

    # Gemini Vertex Model
    GEMINI_3_0_PRO_VERTEX = ("gemini-3-pro-preview", LLMType.GEMINI_VERTEX)

    # DeepSeek model
    DEEPSEEK_V4_1_FLASH = ("deepseek-v4-flash", LLMType.DEEPSEEK)
    DEEPSEEK_CHAT = ("deepseek-chat", LLMType.DEEPSEEK)
    DEEPSEEK_REASONER = ("deepseek-reasoner", LLMType.DEEPSEEK)
    DEEPSEEK_CODER = ("deepseek-coder", LLMType.DEEPSEEK)

    AWS_ANTHROPIC_SONNET_3 = ("anthropic.claude-3-sonnet-20240229-v1:0", LLMType.AWS)
    AWS_ANTHROPIC_SONNET_3_5_v2 = ("anthropic.claude-3-5-sonnet-20241022-v2:0", LLMType.AWS)

    # Zhipu model
    ZHIPUAI_GLM_4_PLUS = ("glm-4-plus", LLMType.ZHIPUAI)

    # volcano
    VOL_DOUBAO_1_5_LITE = ("doubao-1.5-lite-32k-250115", LLMType.VOLCANO)
    VOL_DOUBAO_1_5_PRO = ("doubao-1.5-pro-32k-250115", LLMType.VOLCANO)
    VOL_DOUBAO_1_5_VISION_PRO = ("doubao-1.5-vision-pro-250328", LLMType.VOLCANO)

    # aliyun
    ALI_D_QWEN_PLUS = ("qwen-plus-2025-01-25", LLMType.ALIYUN_D)
    ALI_D_QWEN_MAX = ("qwen-max-2025-01-25", LLMType.ALIYUN_D)
    ALI_D_QWEN_3_8_FLASH = (
        "qwen3.8-flash",
        LLMType.ALIYUN_D,
    )  # DashScope compatible-mode endpoint, key = api_key_aliyun_domestic

    # QIANFAN
    QIANFAN_ERNIE_4_5_TURBO_VL_32K = ("ernie-4.5-turbo-vl-32k", LLMType.QIANFAN)  # Checked
    QIANFAN_DEEPSEEK_VL2 = ("deepseek-vl2", LLMType.QIANFAN)
    QIANFAN_QWEN_2_5_VL_7B_INS = ("qwen2.5-vl-7b-instruct", LLMType.QIANFAN)
    QIANFAN_LLAMA_VL_8B = ("qianfan-llama-vl-8b", LLMType.QIANFAN)  # Checked
    QIANFAN_BNU = ("hoiu1mn1_bnu_llama_250516", LLMType.QIANFAN)  # Checked

    # HG
    GPT2 = ("gpt2", LLMType.CAUSAL_MODEL)
    DISTILGPT2 = ("distilgpt2", LLMType.CAUSAL_MODEL)
    BERT_BASE_NLI_MEAN = ("sentence-transformers/bert-base-nli-mean-tokens", LLMType.SENTENCE_TRANSFORMER)
    MPNET_BASE_V2 = ("sentence-transformers/paraphrase-mpnet-base-v2", LLMType.SENTENCE_TRANSFORMER)
    ALL_MINILM_L6_V2 = ("sentence-transformers/all-MiniLM-L6-v2", LLMType.SENTENCE_TRANSFORMER)

    LLAMA_3_2_1B_INS = (
        "/resources/huggingface_cache/models--meta-llama--Llama-3.2-1B-Instruct/snapshots/9213176726f574b556790deb65791e0c5aa438b6",
        LLMType.CAUSAL_MODEL_INS,
        True,
    )

    # Anthropic Claude API (Messages API through the official `anthropic` SDK; key = api_key_claude in .env,
    # falling back to the ANTHROPIC_API_KEY environment variable). Model ids are the exact strings Anthropic publishes.
    CLAUDE_FABLE_5_1 = (
        "claude-fable-5-1",
        LLMType.ANTHROPIC,
    )  # most capable; thinking always on, sampling params rejected
    CLAUDE_OPUS_5 = ("claude-opus-5", LLMType.ANTHROPIC)  # thinking on by default, sampling params rejected
    CLAUDE_SONNET_5 = ("claude-sonnet-5", LLMType.ANTHROPIC)  # sampling params rejected
    CLAUDE_HAIKU_4_5 = ("claude-haiku-4-5-20251001", LLMType.ANTHROPIC)  # temperature / top_p still accepted

    # UNSLOTH
    UNSLOTH_LLAMA_3_2_1B_INS_4BIT = ("models--unsloth--llama-3.2-1b-instruct-bnb-4bit", LLMType.CAUSAL_MODEL_INS, True)

    def __init__(self, model_name, provider, model_name_as_path=False):
        """
        Initialize the model enumeration
        :param model_name: the model name (e.g. "gpt-4o")
        :param provider: the provider (Source.OPENAI / Source.DEEPSEEK / Source.AWS)
        """
        self.model_name = model_name  # Store model name
        self.provider = provider  # Store vendor information
        self.model_name_as_path = model_name_as_path

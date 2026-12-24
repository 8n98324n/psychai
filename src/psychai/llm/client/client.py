# Copyright (c) 2026 Ivan Liu.
# Licensed under the GNU Affero General Public License v3.0 (AGPL-3.0).
"""Unified LLM client: loads environment configuration and provides chat, streaming,
embedding, tokenizer, and temperature control across multiple providers.
"""
import os
import re
import json
import time
import base64

import numpy as np
import pandas as pd
import torch
import boto3
import openai
import requests
import plotly.express as px
from dotenv import load_dotenv
from sklearn.decomposition import PCA

from .llm_model import LLMType
from .llm_model import LLMModel

load_dotenv()  # Read API keys and paths from a local .env file.

# Default compute device; methods move models here when a GPU is available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Default cap on generated tokens.
default_max_tokens = 1000


class EnvironmentConfig:
    """Configuration read from environment variables (.env).

    Each name in `env_keys` becomes an attribute of the instance, set via
    setattr() and defaulting to an empty string when the variable is unset.
    Attributes are therefore not visible to static analysis.
    """

    def __init__(self):
        env_keys = [
            "path_project_root",
            "path_data_cache",
            "path_huggingface_cache",
            "path_datasets_cache",
            "path_gguf_cache",
            "path_openml_cache",
            "path_others_cache",
            "path_results",
            "path_resources",
            "path_resources_external",
            "api_key_hf",
            "api_key_wb",
            "api_key_baidu_key",
            "api_key_baidu_secret",
            "api_key_baidu_api",
            "api_key_openai",
            "api_key_deep_seek",
            "api_key_zhipuai",
            "api_key_volcano",
            "api_key_aliyun_domestic",
            "api_key_aliyun_external",
            "api_key_aws_key",
            "api_key_aws_secret",
            "api_key_gemini",
            "api_key_gemini_vertex_project_id",
            "api_key_claude",
        ]

        for key in env_keys:
            setattr(self, key, os.getenv(key, ""))


#  AI Chat Client
class LLMClient:
    """LLM chat client supporting multiple providers (OpenAI, DeepSeek, AWS Bedrock,
    Gemini, and local Hugging Face models).

    Provides both word-by-word streaming output and full-response modes.
    """

    def get_temperature(self):
        """Return the current temperature value."""
        return self.temperature

    def set_temperature(self, temperature):
        """Set the temperature attribute to the specified value."""
        self.temperature = temperature

    def __init__(
        self,
        llm_model: LLMModel,
        env_config: EnvironmentConfig = None,
        temperature=0,
        given_model=None,
        given_tokenizer=None,
    ):
        """Initialize the client for `llm_model`.

        :param llm_model: the selected model identifier (see LLMModel)
        :param env_config: configuration source; a new EnvironmentConfig() if omitted
        :param temperature: sampling temperature used by the chat methods
        :param given_model: optional pre-loaded model instance
        :param given_tokenizer: optional pre-loaded tokenizer instance
        """
        if env_config is None:
            env_config = EnvironmentConfig()

        self.api_model = llm_model  # Store model
        self.provider = self.api_model.provider  # Get supplier (OpenAI / DeepSeek / AWS)
        self.model_id = self.api_model.model_name
        self.temperature = temperature

        #  API access based on vendor configuration
        if self.provider == LLMType.OPENAI:
            self.api_key = env_config.api_key_openai  # Replace with your OpenAI API key
            self.base_url = None  # OpenAI default API endpoint
            self.client = openai.OpenAI(api_key=self.api_key)

        elif self.provider == LLMType.GEMINI_VERTEX:
            self.api_key = env_config.api_key_gemini
            self.base_url = None

            from google import genai

            self.client = genai.Client(
                vertexai=True,
                project=env_config.api_key_gemini_vertex_project_id,
                location="global",
            )

        #  API access based on supplier configuration
        elif self.provider == LLMType.GEMINI:
            self.api_key = env_config.api_key_gemini
            self.base_url = None
            from google import genai

            self.client = genai.Client(
                api_key=self.api_key,
            )

        elif self.provider == LLMType.DEEPSEEK:
            self.api_key = env_config.api_key_deep_seek  # Replace with your DeepSeek API key
            self.base_url = "https://api.deepseek.com"  # DeepSeek API endpoint
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

        elif self.provider == LLMType.ZHIPUAI:
            # Zhihu Zhipu AI SDK
            from zhipuai import ZhipuAI

            self.api_key = env_config.api_key_zhipuai  # Please replace with your DeepSeek API key
            self.base_url = ""  # ZHIPUAI API endpoint
            self.client = ZhipuAI(api_key=self.api_key)

        elif self.provider == LLMType.VOLCANO:
            from volcenginesdkarkruntime import Ark

            self.api_key = env_config.api_key_volcano  # Replace with your volcano API key
            self.base_url = "https://ark.cn-beijing.volces.com/api/v3"  # VOLCANO API endpoint
            self.client = Ark(api_key=self.api_key)

        elif self.provider == LLMType.QIANFAN:

            self.client = openai.OpenAI(base_url="https://qianfan.baidubce.com/v2", api_key=self.api_key)

        elif self.provider == LLMType.ALIYUN_D:
            self.api_key = env_config.api_key_aliyun_domestic  # Please replace with your Aliyun API key
            self.base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
            self.client = openai.OpenAI(api_key=self.api_key, base_url=self.base_url)

        elif self.provider == LLMType.AWS:
            self.aws_region = "us-west-2"  # Replace with your AWS region (e.g., "us-east-1")
            self.client = boto3.client(
                "bedrock-runtime",
                region_name=self.aws_region,
                aws_access_key_id=env_config.api_key_aws_key,
                aws_secret_access_key=env_config.api_key_aws_secret,
            )

        elif self.provider == LLMType.ANTHROPIC:
            import anthropic

            self.api_key = env_config.api_key_claude or os.getenv(
                "ANTHROPIC_API_KEY", ""
            )  # Replace with your Anthropic (Claude) API key
            self.base_url = "https://api.anthropic.com"  # Anthropic API endpoint
            if not self.api_key:
                raise ValueError(
                    "No Anthropic API key: set api_key_claude=sk-ant-... in the .env file (or the ANTHROPIC_API_KEY environment variable)."
                )
            self.client = anthropic.Anthropic(api_key=self.api_key, base_url=self.base_url)
            self.anthropic_use_fallbacks = True  # server-side refusal fallbacks on Claude Fable 5.1 / Claude Opus 5
            self.anthropic_effort = (
                None  # low / medium / high / xhigh / max for the models without sampling; None = API default
            )

        elif self.provider == LLMType.SENTENCE_TRANSFORMER:

            # Used for semantic vectorization (sentence embedding)
            from sentence_transformers import SentenceTransformer

            if env_config.path_huggingface_cache == "":
                self.model = SentenceTransformer(self.model_id)
            else:
                self.model = SentenceTransformer(
                    self.model_id, cache_folder=env_config.path_huggingface_cache, trust_remote_code=True
                )

            self.model.to(device)

        elif self.provider == LLMType.AUTO_MODEL:
            #  Hugging Face Transformers library
            from transformers import (
                # AutoModelForCausalLM,  # Load autoregressive language model
                AutoTokenizer,  # Load corresponding tokenizer
                AutoModel,  # Load general pretrained model
            )

            # Load the corresponding tokenizer and model
            if env_config.path_huggingface_cache == "":

                self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id,
                    cache_dir=env_config.path_huggingface_cache,  # Specify cache directory
                    trust_remote_code=True,
                )

            if env_config.path_huggingface_cache == "":
                self.model = AutoModel.from_pretrained(self.model_id)
            else:
                self.model = AutoModel.from_pretrained(
                    self.model_id, cache_dir=env_config.path_huggingface_cache, trust_remote_code=True
                )
            self.model.eval()  # Set to evaluation mode

            self.model.to(device)

        elif self.provider in [LLMType.AUTO_MODEL, LLMType.CAUSAL_MODEL, LLMType.CAUSAL_MODEL_INS]:

            #  Hugging Face Transformers Library
            from transformers import (
                AutoModelForCausalLM,  # Load autoregressive language model
                AutoTokenizer,  # Load the corresponding tokenizer
                # AutoModel,              # Load general pretrained model
            )

            if given_model is not None and given_tokenizer is not None:
                self.model = given_model
                self.tokenizer = given_tokenizer
            else:
                # Load the corresponding tokenizer and model
                if env_config.path_huggingface_cache == "":

                    self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                else:
                    self.tokenizer = AutoTokenizer.from_pretrained(
                        self.model_id,
                        cache_dir=env_config.path_huggingface_cache,  # Specify cache directory
                        trust_remote_code=True,
                    )

                if env_config.path_huggingface_cache == "":
                    self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
                else:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_id, cache_dir=env_config.path_huggingface_cache, trust_remote_code=True
                    )
            self.model.eval()  # Set to evaluation mode

            self.model.to(device)

        elif self.provider in [LLMType.UNSLOTH_MODEL]:
            from unsloth import FastLanguageModel  # Import the FastLanguageModel class from the unsloth library

            if given_model is not None and given_tokenizer is not None:
                self.model = given_model
                self.tokenizer = given_tokenizer
            else:
                max_seq_length = 2048  # Choose any! We auto support RoPE Scaling internally!
                dtype = None  # None for auto detection. Float16 for Tesla T4, V100, Bfloat16 for Ampere+
                load_in_4bit = True  # Use 4bit quantization to reduce memory usage. Can be False.
                if self.model_name_as_path:
                    # Load FastLanguageModel from pretrained model
                    path_model = os.path.join(env_config.path_huggingface_cache, self.model_id)
                    self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                        model_name=path_model,
                        max_seq_length=max_seq_length,  # Set maximum sequence length
                        dtype=dtype,  # Set data type
                        load_in_4bit=load_in_4bit,  # Whether to load model with 4-bit precision
                        cache_dir=env_config.path_huggingface_cache,  # Specify cache directory
                    )
                else:
                    self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                        model_name=self.model_id,
                        max_seq_length=max_seq_length,  # Set maximum sequence length
                        dtype=dtype,  # Set data type
                        load_in_4bit=load_in_4bit,  # Whether to load model with 4-bit precision
                        cache_dir=env_config.path_huggingface_cache,  # Specify cache directory
                    )
            self.model.eval()  # Set to evaluation mode

            self.model.to(device)

        else:
            raise ValueError(" Invalid vendor, please use the Model enum to select a model!")

    def get_model(self):
        """Return the model instance stored in this object."""
        return self.model

    def get_tokenizer(self):
        """Return the tokenizer object associated with this instance."""
        return self.tokenizer

    def chat(self, prompt, extra_info=None, stream=True, template_used=False, verbose=False):
        """
        The main function for interacting with the AI, supporting both streaming and non-streaming output.
        It also adds a file_paths parameter, used to receive "explicitly specified file names".

        ======================================================================
        [Accepted formats for file_paths (all are best-practice forms)]

        1. A single file name (string)
        -----------------------------------------------------
        file_paths = "example_video_1.mp4"

        bot.chat("Analyze video", file_paths="example_video_1.mp4")

        2. Multiple file names (list[str])
        -----------------------------------------------------
        file_paths = [
            "example_video_1.mp4",
            "example_video_2.mov"
        ]

        bot.chat("Compare videos", file_paths=file_list)

        3. dict format (if additional metadata is needed)
        -----------------------------------------------------
        file_paths = {
            "vid1": {"path": "example_video_a.mp4"},
            "vid2": {"path": "example_video_b.mp4"}
        }

        bot.chat("Multimodal input", file_paths=file_dict)

        ======================================================================
        [Standardization behavior]

        - All forms of file_paths are ultimately normalized into list[str]
        - This function does not handle folders, search for files, or parse file names
        - It only passes the "file names provided by the user" to the subsequent _chat_stream_word_by_word()
        or _chat_non_stream() for the actual processing

        ======================================================================
        [Parameter description]

        :param prompt:        the user's question text
        :param file_paths:    explicit file names, can be None / str / list / dict
        :param stream:        True → streaming word-by-word output; False → a single full response
        :param template_used: whether to use a specific template (per your system requirements)
        :param verbose:       whether to display more detailed debug messages

        ======================================================================
        """

        #         v["path"] for v in file_paths.values()

        if stream:
            return self._chat_stream_word_by_word(prompt, template_used=template_used, verbose=verbose)
        else:
            return self._chat_non_stream(prompt, template_used=template_used, verbose=verbose, extra_info=extra_info)

    def is_chinese(self, text):
        """Check whether the text contains Chinese characters"""
        return re.search(r"[\u4e00-\u9fff]", text) is not None

    def stream_response(self, response):
        """
        Print the response word by word in a stream
        - Chinese: no spaces added
        - English: spaces added between words
        """
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content  # Get text

                if self.is_chinese(text):
                    print(text, end="", flush=True)  # Chinese characters directly concatenated
                else:
                    words = text.split()  # Split words by space
                    for word in words:
                        print(word, end=" ", flush=True)  # Add spaces between English words

                time.sleep(0.05)  # Slight delay, simulating AI typing effect
        print()  # End of line break

    def get_embedding(self, prompt):
        """Not implemented: use generate_sentence_embedding() instead."""
        raise NotImplementedError("get_embedding() is not implemented; use generate_sentence_embedding().")

    # ------------------------------------------------------------------ Anthropic Claude helpers
    _anthropic_no_sampling_prefixes = (
        "claude-fable-",
        "claude-mythos-",
        "claude-opus-5",
        "claude-opus-4-7",
        "claude-opus-4-8",
        "claude-sonnet-5",
    )

    def _anthropic_accepts_sampling(self):
        """temperature / top_p / top_k are rejected (400) on Claude Fable 5 / 5.1, Opus 5 / 4.7 / 4.8 and Sonnet 5;
        Haiku 4.5, Opus 4.6 / Sonnet 4.6 and older models still accept them."""
        return not self.model_id.startswith(self._anthropic_no_sampling_prefixes)

    def _anthropic_fallbacks_apply(self):
        return getattr(self, "anthropic_use_fallbacks", False) and self.model_id.startswith(
            ("claude-fable-", "claude-opus-5")
        )

    def _anthropic_request_kwargs(self, prompt, template_used, max_new_tokens):
        """Build the kwargs of client.messages.create() / .stream() for one prompt.
        template_used=True: `prompt` is an OpenAI-style message list (system entries become the top-level system prompt).
        """
        system_text = "You are an intelligent assistant."
        if template_used:
            system_parts = [m["content"] for m in prompt if m.get("role") == "system"]
            if system_parts:
                system_text = "\n\n".join(system_parts)
            messages = [
                {"role": m["role"], "content": m["content"]} for m in prompt if m.get("role") in ("user", "assistant")
            ]
        else:
            messages = [{"role": "user", "content": prompt}]
        kwargs = dict(model=self.model_id, max_tokens=max_new_tokens, system=system_text, messages=messages)
        if self._anthropic_accepts_sampling():
            kwargs["temperature"] = self.temperature
        elif getattr(self, "anthropic_effort", None):
            kwargs["output_config"] = {"effort": self.anthropic_effort}
        return kwargs

    def _chat_stream_word_by_word(self, prompt, template_used=False, verbose=False):
        """
         Word-by-word streaming response (applicable to OpenAI / DeepSeek / AWS Bedrock)
        :param prompt: the prompt text entered by the user
        """
        if self.provider in [
            LLMType.OPENAI,
            LLMType.DEEPSEEK,
            LLMType.VOLCANO,
            LLMType.ZHIPUAI,
            LLMType.ALIYUN_D,
            LLMType.ALIYUN_E,
        ]:
            response = self.client.chat.completions.create(
                model=self.api_model.model_name,
                messages=[
                    {"role": "system", "content": "You are an intelligent assistant."},
                    {"role": "user", "content": prompt},
                ],
                temperature=self.temperature,
                stream=True,
            )
            print("\n AI responds word by word:")
            self.stream_response(response)

        elif self.provider == LLMType.ANTHROPIC:
            print("\n AI responds word by word:")
            with self.client.messages.stream(
                **self._anthropic_request_kwargs(prompt, template_used, default_max_tokens)
            ) as stream:
                for text in stream.text_stream:
                    print(text, end="", flush=True)
                final = stream.get_final_message()
            print()
            if final.stop_reason == "refusal":
                print(
                    f"[Claude refused the request: {getattr(getattr(final, 'stop_details', None), 'category', None)}]"
                )

        elif self.provider == LLMType.AWS:
            if "claude" in self.api_model.model_name:
                body = json.dumps(
                    {
                        "prompt": f"\n\nHuman: {prompt}\n\nAssistant:",
                        "max_tokens_to_sample": 1024,
                        "temperature": self.temperature,
                    }
                )
            elif "llama" in self.api_model.model_name:
                body = json.dumps(
                    {"prompt": prompt, "max_gen_len": 1024, "temperature": self.temperature, "top_p": 0.9}
                )
            else:
                raise ValueError(f" Unsupported AWS Bedrock model: {self.api_model.model_name}")

            response = self.client.invoke_model(
                modelId=self.api_model.model_name, contentType="application/json", accept="application/json", body=body
            )

            response_body = response["body"].read().decode("utf-8")
            response_json = json.loads(response_body)

            #  **Print complete JSON returned by AWS API**

            #  **Auto-detect the correct AI response field**
            possible_keys = ["completion", "output", "generation", "text"]  # Compatible with different models
            result = None
            for key in possible_keys:
                if key in response_json:
                    result = response_json[key]
                    break  # Stop loop when matching field is found

            if result is None:
                raise ValueError(" AI response format mismatch! Please check the JSON structure returned by AWS.")

            words = result.split()
            print("\n AI responds word by word:")

            for word in words:
                print(word, end=" ", flush=True)
                time.sleep(0.05)
            print()

    def upload_file_to_gemini(self, current_file, extra_info=None, timeout=300, checking_interval=5):
        # 1. Upload all files one by one

        # Get the information from the extra_info dictionary corresponding to current_file
        # If not found, extra returns None (or you can set a default value)
        """Upload a file to Gemini, poll its processing status until completion or timeout, and return the processed file object or error message."""
        print(f"{current_file} Starting upload...")
        start_time = time.time()

        try:
            myfile = self.client.files.upload(file=current_file)

            # 2. Waiting for Processing (Polling)
            while myfile.state.name == "PROCESSING":
                # Check if timed out
                if time.time() - start_time > timeout:
                    raise TimeoutError(f"{current_file} Processing timeout ({timeout}s)")

                time.sleep(checking_interval)

                # Update file status (using name attribute)
                myfile = self.client.files.get(name=myfile.name)
                print(f"{current_file} Status Check: {myfile.state.name}")

            # 3. Check final state
            if myfile.state.name == "FAILED":
                raise ValueError(f"{current_file} Processing Failed (FAILED)")

            if myfile.state.name == "ACTIVE":
                print(f" {current_file} Ready, took {time.time() - start_time:.1f} seconds")

        except Exception as e:
            print(f" {current_file} Upload or processing error occurred: {str(e)}")
            # Decide whether to return or continue depending on the situation (here demonstrating return to interrupt)
            return f"Error: {str(e)}"

        return myfile

    def _chat_non_stream(
        self, prompt, template_used=False, verbose=True, max_new_tokens=default_max_tokens, extra_info=None
    ):
        """
         Return the full AI response at once (non-streaming mode)
        :param prompt: the prompt text entered by the user
        :return: the full text generated by the AI
        extra_info: a dictionary of additional information; for Gemini, it is the list of uploaded files
        """

        if self.provider in [
            LLMType.OPENAI,
            LLMType.DEEPSEEK,
            LLMType.VOLCANO,
            LLMType.ZHIPUAI,
            LLMType.ALIYUN_D,
            LLMType.ALIYUN_E,
            LLMType.QIANFAN,
        ]:
            if template_used:
                complete_message = prompt
            else:
                complete_message = [
                    {"role": "system", "content": "You are an intelligent assistant."},
                    {"role": "user", "content": prompt},
                ]
            if verbose:
                print(f"Complete Message for API: {complete_message}")

            response = self.client.chat.completions.create(
                model=self.api_model.model_name,
                messages=complete_message,
                temperature=self.temperature,
                stream=False,  # Close streaming mode
            )
            return response.choices[0].message.content

        elif self.provider in [LLMType.CAUSAL_MODEL_INS]:
            if template_used:
                complete_message = prompt
            else:
                complete_message = [
                    {"role": "system", "content": "You are an intelligent assistant."},
                    {"role": "user", "content": prompt},
                ]
            if verbose:
                print(f"Complete Message: {complete_message}")

            prompt = self.tokenizer.apply_chat_template(complete_message, tokenize=False, add_generation_prompt=True)

            # Tokenize input
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.model.device)

            # Generate response
            with torch.no_grad():
                output_ids = self.client.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    temperature=self.temperature,  # Adjust for randomness (0 = deterministic)
                    top_k=50,  # Filter out low probability words
                    top_p=0.95,  # Nucleus sampling
                )

            # Decode output
            generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=False)

            # Extract the assistant's response
            response = (
                generated_text.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
                .replace("<|eot_id|>", "")
                .strip()
            )

            return response

        elif self.provider == LLMType.GEMINI_VERTEX:
            from google.genai import types
            import time

            if template_used:
                complete_message = self.openai_template_to_gemini_history(prompt)
            else:
                complete_message = prompt
            if verbose:
                print(f"Complete Message: {complete_message}")

            uploaded_files = None
            if extra_info is not None:
                uploaded_files = extra_info

            # timeout = 300
            # checking_interval = 5

            # 4. Start analyzing content

            generate_config = types.GenerateContentConfig(temperature=self.temperature, candidate_count=1)

            if uploaded_files:
                start_time = time.time()
                # Build parts from multiple videos
                parts = []

                for vf in uploaded_files:
                    parts.append(
                        types.Part(
                            file_data=types.FileData(
                                file_uri=vf.uri,
                                mime_type=vf.mime_type,  # 'video/mp4'
                            )
                        )
                    )

                # Add the text prompt as the last part
                parts.append(types.Part(text=complete_message))

                # Build contents
                contents = [
                    types.Content(
                        role="user",
                        parts=parts,
                    )
                ]
                try:
                    raw_response = self.client.models.generate_content(
                        model=self.api_model.model_name,
                        contents=contents,
                        config=generate_config,  # Replace generation_config with config
                    )
                    print(f" Analysis complete. Elapsed time {time.time() - start_time:.1f} seconds")

                except Exception as e:
                    print(f"An error occurred while generating content: {e}")
                    raw_response = None

            else:
                # No files, pure text conversation
                raw_response = self.client.models.generate_content(
                    model=self.api_model.model_name, contents=complete_message
                )

            response = ""
            if raw_response is not None:
                if raw_response.candidates[0].finish_reason.name == "MAX_TOKENS":
                    print(" Output was cut off. Consider increasing max_output_tokens.")

            try:
                response = raw_response.text.strip()
            except ValueError as e:
                print(f"[Model returned no valid response. finish_reason=2. Details: {e}]")
                response_text = "[No valid response from model]"
                print(response_text)
            except Exception as e:
                print(f"[Unexpected error accessing raw_response.text]: {e}")
                response_text = "[Unexpected error]"
                print(response_text)

            return response

        elif self.provider == LLMType.GEMINI:

            if template_used:
                complete_message = self.openai_template_to_gemini_history(prompt)
            else:
                complete_message = prompt
            if verbose:
                print(f"Complete Message: {complete_message}")

            import time

            # Assume this is part of some class

            uploaded_files = None
            if extra_info is not None:
                uploaded_files = extra_info

            # timeout = 300
            # checking_interval = 5

            # 4. Start analyzing content

            from google.genai import types  # Import type definitions

            if self.temperature == 0:
                generate_config = types.GenerateContentConfig(
                    temperature=0.0,
                    top_p=0.0,
                    seed=42,
                    candidate_count=1,
                )
            else:
                generate_config = types.GenerateContentConfig(temperature=self.temperature, candidate_count=1)

            if uploaded_files:
                start_time = time.time()
                # Build parts from multiple videos
                parts = []

                for vf in uploaded_files:
                    parts.append(
                        types.Part(
                            file_data=types.FileData(
                                file_uri=vf.uri,
                                mime_type=vf.mime_type,  # 'video/mp4'
                            )
                        )
                    )

                # Add the text prompt as the last part
                parts.append(types.Part(text=complete_message))

                # Build contents
                contents = [
                    types.Content(
                        role="user",
                        parts=parts,
                    )
                ]
                try:
                    raw_response = self.client.models.generate_content(
                        model=self.api_model.model_name,
                        contents=contents,
                        config=generate_config,  # Replace generation_config with config
                    )
                    print(f" Analysis complete. Elapsed {time.time() - start_time:.1f} seconds")

                except Exception as e:
                    print(f"An error occurred while generating content: {e}")
                    raw_response = None

                    # 5. (Optional) Clean up cloud files
                    # Recommend deleting cloud files after analysis to avoid consuming quota

            else:
                # No files, pure text conversation
                raw_response = self.client.models.generate_content(
                    model=self.api_model.model_name, contents=complete_message
                )

            response = ""
            if raw_response is not None:
                if raw_response.candidates[0].finish_reason.name == "MAX_TOKENS":
                    print(" Output was cut off. Consider increasing max_output_tokens.")

            try:
                response = raw_response.text.strip()
            except ValueError as e:
                print(f"[Model returned no valid response. finish_reason=2. Details: {e}]")
                response_text = "[No valid response from model]"
                print(response_text)
            except Exception as e:
                print(f"[Unexpected error accessing raw_response.text]: {e}")
                response_text = "[Unexpected error]"
                print(response_text)

            return response

        elif self.provider == LLMType.ANTHROPIC:
            import anthropic

            kwargs = self._anthropic_request_kwargs(prompt, template_used, max_new_tokens)
            try:
                if self._anthropic_fallbacks_apply():
                    # Beta Messages endpoint with server-side refusal fallbacks (Claude Fable 5.1 / Claude Opus 5)
                    try:
                        response = self.client.beta.messages.create(
                            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs
                        )
                    except TypeError:
                        # older `anthropic` package without the fallbacks argument: send it as a raw body field
                        response = self.client.beta.messages.create(
                            extra_headers={"anthropic-beta": "server-side-fallback-2026-07-01"},
                            extra_body={"fallbacks": "default"},
                            **kwargs,
                        )
                else:
                    response = self.client.messages.create(**kwargs)
            except anthropic.RateLimitError as e:
                print(f"[Claude rate limited; retry after {e.response.headers.get('retry-after', '?')}s] {e.message}")
                return ""
            except anthropic.APIStatusError as e:
                print(f"[Claude API error {e.status_code}] {e.message}")
                return ""
            except anthropic.APIConnectionError as e:
                print(f"[Claude connection error] {e}")
                return ""

            self.last_response = response  # full Message object (usage, stop_reason, thinking blocks, ...)
            if response.stop_reason == "refusal":
                details = getattr(response, "stop_details", None)
                print(
                    f"[Claude refused the request: category = {getattr(details, 'category', None)}, "
                    f"explanation = {getattr(details, 'explanation', None)}]"
                )
            elif response.stop_reason == "max_tokens":
                print(" Output was cut off. Consider increasing max_output_tokens.")
            if verbose:
                print(
                    f"usage: input_tokens={response.usage.input_tokens}, output_tokens={response.usage.output_tokens}, stop_reason={response.stop_reason}"
                )
            return "".join(block.text for block in response.content if block.type == "text").strip()

        elif self.provider == LLMType.AWS:
            if "claude" in self.model_id:
                if template_used:
                    converted_message = self.convert_to_bedrock_format(prompt)
                    body = json.dumps(
                        {
                            "anthropic_version": "bedrock-2023-05-31",
                            "max_tokens": max_new_tokens,
                            "temperature": self.temperature,
                            "messages": converted_message,
                        }
                    )
                else:
                    body = json.dumps(
                        {
                            "anthropic_version": "bedrock-2023-05-31",
                            "max_tokens": max_new_tokens,
                            "temperature": self.temperature,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [{"type": "text", "text": prompt}],
                                }
                            ],
                        }
                    )

            elif "llama" in self.model_id:
                body = json.dumps(
                    {"prompt": prompt, "max_gen_len": max_new_tokens, "temperature": self.temperature, "top_p": 0.9}
                )
            else:
                raise ValueError(f" Unsupported AWS Bedrock model: {self.api_model.model_name}")

            response = self.client.invoke_model(
                modelId=self.api_model.model_name, contentType="application/json", accept="application/json", body=body
            )

            model_response = json.loads(response["body"].read())
            response_text = model_response["content"][0]["text"]

            return response_text

    def show_3D_embedding_dict(self, data: dict, use_key_for_value=False):
        """
        Take a dict as input, with keys as labels and values as sentences, embed them and visualize with 3D PCA.

        Parameters:
            data (dict): keys are labels for display, values are sentence texts.
        """
        if not isinstance(data, dict):
            raise ValueError("Please pass in a dictionary with the format {label: sentence}")

        # Decompose label and corresponding sentence
        display_labels = list(data.keys())
        sentence_list = list(data.values())
        if use_key_for_value:
            sentence_list = list(data.keys())

        # Generate embedding vectors

        embeddings = []
        for single_sentence in sentence_list:
            embedding = self.generate_sentence_embedding(single_sentence)

            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().detach().numpy()

            embedding = np.array(embedding)

            #  Key fix: Remove batch dimension (1, 768) → (768,)
            embedding = embedding.squeeze(0)

            embeddings.append(embedding)

        array_embedding = np.vstack(embeddings)  # (N, 768)
        embedding_tensor = torch.from_numpy(array_embedding).float()

        # Use PCA to reduce dimensionality to 3 dimensions

        pca = PCA(n_components=3)
        reduced_embeddings = pca.fit_transform(embedding_tensor.cpu().numpy())

        # Create DataFrame for plotting
        df = pd.DataFrame(reduced_embeddings, columns=["PC1", "PC2", "PC3"])
        df["element"] = display_labels

        # Use Plotly to draw 3D scatter plot
        fig = px.scatter_3d(
            df,
            x="PC1",
            y="PC2",
            z="PC3",
            text="element",
            title="3D Visualization of Sentence Embeddings",
            labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2", "PC3": "Principal Component 3"},
            opacity=0.8,
        )

        fig.update_layout(width=800, height=600, margin=dict(l=50, r=50, b=50, t=50))

        fig.update_traces(marker=dict(size=8, opacity=0.8))
        fig.show()

    def show_3D_embedding(self, sentence_list, display_labels=None):
        """Generate a 3D visualization of sentence embeddings reduced to three principal components, with optional display labels for each point."""
        if display_labels is None:
            display_labels = []
        if len(display_labels) != len(sentence_list):
            display_labels = sentence_list

        embeddings = []
        for single_sentence in sentence_list:
            embedding = self.generate_sentence_embedding(single_sentence)

            # If it's a PyTorch tensor, convert it to NumPy
            if isinstance(embedding, torch.Tensor):
                embedding = embedding.cpu().detach().numpy()

            # If it's not a NumPy array yet, convert it
            if not isinstance(embedding, np.ndarray):
                embedding = np.array(embedding)

            embeddings.append(embedding)

        array_embedding = np.array(embeddings)
        embedding_mix = torch.from_numpy(array_embedding).float()

        # Reduce dimensions to 3D using PCA
        pca = PCA(n_components=3)
        reduced_embeddings = pca.fit_transform(embedding_mix.cpu().numpy())

        # Convert to Pandas DataFrame for visualization
        df = pd.DataFrame(reduced_embeddings, columns=["PC1", "PC2", "PC3"])
        df["element"] = display_labels

        # Create interactive 3D scatter plot
        fig = px.scatter_3d(
            df,
            x="PC1",
            y="PC2",
            z="PC3",
            text="element",
            title="3D Visualization of Sentence Embeddings",
            labels={"PC1": "Principal Component 1", "PC2": "Principal Component 2", "PC3": "Principal Component 3"},
            opacity=0.8,
        )

        # Enlarge the figure size
        fig.update_layout(
            width=800, height=600, margin=dict(l=50, r=50, b=50, t=50)  # Set width  # Set height  # Adjust margins
        )

        fig.update_traces(marker=dict(size=8, opacity=0.8))
        fig.show()

    def convert_to_bedrock_format(self, template_messages):
        """Convert template messages to Bedrock format, transforming system roles to user messages and processing user content with text and base64-encoded image data."""
        bedrock_messages = []
        user_message = None

        for msg in template_messages:
            role = msg["role"]
            content = msg["content"]

            # If system role → convert to user message with text
            if role == "system":
                user_message = {"role": "user", "content": [{"type": "text", "text": content}]}
            elif role == "user":
                # Process user message
                user_content = []
                for item in content:
                    if item["type"] == "text":
                        user_content.append({"type": "text", "text": item["text"]})
                    elif item["type"] == "image_url":
                        image_url = item["image_url"]["url"]
                        # Extract base64 from "data:image/jpeg;base64,..."
                        if image_url.startswith("data:image/jpeg;base64,"):
                            base64_data = image_url.split("data:image/jpeg;base64,")[1]
                        elif image_url.startswith("data:image/png;base64,"):
                            base64_data = image_url.split("data:image/png;base64,")[1]
                        else:
                            base64_data = image_url  # fallback, in case format changes

                        user_content.append(
                            {
                                "type": "image",
                                "source": {"type": "base64", "media_type": "image/jpeg", "data": base64_data},
                            }
                        )
                    else:
                        raise ValueError(f"Unsupported content type: {item['type']}")

                # If we already created a user_message (from system), append more content to it
                if user_message:
                    user_message["content"].extend(user_content)
                else:
                    user_message = {"role": "user", "content": user_content}

        if user_message:
            bedrock_messages.append(user_message)

        return bedrock_messages

    def openai_template_to_gemini_history(self, template):
        """
        Convert an OpenAI-like message list into the **new Gemini Chat API**
        format using:
            client.chats.create(history=[ ... ])

        Differences from old version:
        - No more "parts"
        - Each message is:
            {"role": "user"/"model"/"system", "content": "..."}
        OR
            {"role": "...", "content": [ {mime_type, data}, ... ] }

        System messages are prepended to the next user message (same behavior
        as the old code).
        """
        gemini_history = []
        pending_system_text = ""

        for message in template:
            role = message.get("role")
            content = message.get("content")

            # ---- 1. System role → accumulate into pending text ----
            if role == "system":
                if isinstance(content, str):
                    pending_system_text += content + "\n"
                elif isinstance(content, list):
                    # Extract only text items for system message
                    for item in content:
                        if item.get("type") == "text":
                            pending_system_text += item.get("text", "") + "\n"
                continue

            # ---- 2. Process user or assistant message ----
            msg_role = "user" if role == "user" else "model"

            # Case A: content is string → single text content
            if isinstance(content, str):
                full_text = pending_system_text + content
                gemini_history.append({"role": msg_role, "content": full_text})
                pending_system_text = ""
                continue

            # Case B: content is list → multimodal
            if isinstance(content, list):
                items = []
                text_buffer = pending_system_text  # merge accumulated system text

                for item in content:
                    item_type = item.get("type")

                    if item_type == "text":
                        text_buffer += item.get("text", "")

                    elif item_type == "image_url":
                        url = item.get("image_url", {}).get("url", "")
                        image_bytes = None

                        # Handle data URL
                        if url.startswith("data:"):
                            try:
                                _, base64_data = url.split(",", 1)
                                image_bytes = base64.b64decode(base64_data)
                            except Exception:
                                continue
                        else:
                            # Download image
                            try:
                                resp = requests.get(url)
                                resp.raise_for_status()
                                image_bytes = resp.content
                            except Exception:
                                continue

                        if image_bytes:
                            items.append(
                                {"mime_type": "image/jpeg", "data": base64.b64encode(image_bytes).decode("utf-8")}
                            )

                # Add text as the FIRST element if exists
                if text_buffer.strip():
                    items.insert(0, text_buffer)

                gemini_history.append({"role": msg_role, "content": items})
                pending_system_text = ""
                continue

            # ---- Unsupported content ----
            print(f"Warning: unsupported content type {type(content)}")
            continue

        # If system text leftover (no following user message)
        if pending_system_text.strip():
            gemini_history.append({"role": "user", "content": pending_system_text})

        return gemini_history

    def generate_sentence_embedding(self, sentence):
        """Generate a dense vector embedding representation of the input sentence using the configured embedding provider, applying L2 normalization or mean pooling as appropriate to the provider type."""
        if self.provider in [LLMType.OPENAI]:
            # Use SentenceTransformer to compute sentence embeddings and perform L2 normalization (default behavior)

            response = self.client.embeddings.create(
                input=sentence, model=self.model_id  # "text-embedding-ada-002" generates 1536-dimension embeddings
            )

            embedding = response.data[0].embedding  # Extract embedding vector
            embedding_result = np.array(embedding)  # Convert to NumPy array

        if self.provider == LLMType.SENTENCE_TRANSFORMER:
            # Use SentenceTransformer to compute sentence embeddings and perform L2 normalization (default behavior)
            embedding_result = self.model.encode(sentence, normalize_embeddings=True)

        if self.provider == LLMType.AUTO_MODEL:

            # Tokenize the input sentence and convert it to a format acceptable by the model
            tokens = self.tokenizer(
                sentence,
                padding=True,  # Perform padding (ensure batch shape consistency)
                truncation=True,  # Truncate (prevent excessively long input)
                return_tensors="pt",
            )  # Return as PyTorch tensor

            # Computing sentence embeddings via AutoModel

            # Disable gradient computation (avoid extra memory consumption, improve inference efficiency)
            with torch.no_grad():
                output = self.model(**tokens)  # Forward propagation to get model output

            # Get token-level embedding representation
            token_embeddings = output.last_hidden_state  # Shape: [batch_size, token_count, hidden_dim]

            # Manually implement Mean Pooling (the pooling method used by default in SentenceTransformer)

            # Get attention_mask, positions with value 1 indicate valid tokens, positions with value 0 indicate padding
            attention_mask = tokens["attention_mask"]

            # Expand dimensions to match the shape of token_embeddings
            expanded_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()

            # Calculate mean pooling, i.e., weighted sum of token embeddings divided by the number of valid tokens
            mean_pooled_embedding = torch.sum(token_embeddings * expanded_mask, dim=1) / expanded_mask.sum(dim=1)

            # Perform L2 normalization (ensure the embedding vector has a magnitude of 1)
            mean_pooled_embedding = torch.nn.functional.normalize(mean_pooled_embedding, p=2, dim=1)

            # Convert tensor to NumPy array for comparison with SentenceTransformer results
            embedding_result = mean_pooled_embedding.cpu().numpy()[0]

        if self.provider in [LLMType.CAUSAL_MODEL, LLMType.CAUSAL_MODEL_INS]:

            outputs = self.get_model_output(sentence)
            hidden_states = outputs.hidden_states  # Tuple: (embed, layer1, ..., layerN)
            final_hidden = hidden_states[-1]  # Shape: (1, seq_len, hidden_dim)
            embedding_result = final_hidden[:, -1, :]  # (1, hidden_dim)

        return embedding_result

    # Get the concept vector from word A to word B
    def get_concept_vector(self, sentence_a, sentence_b):
        """Return the difference between the embeddings of two sentences, representing the concept vector from sentence_a to sentence_b."""
        concept_vector = self.generate_sentence_embedding(sentence_b) - self.generate_sentence_embedding(sentence_a)
        return concept_vector

    def generate_response(self, user_input, max_new_tokens=default_max_tokens):
        """
        Generates a response from the chatbot using Llama-3.2-3B-Instruct.

        :param user_input: The input text from the user.
        :param max_new_tokens: The maximum number of tokens to generate.
        :return: The chatbot's response.
        """
        prompt = ""
        if self.model_type == LLMType.CAUSAL_MODEL_INS:
            # Prepare conversation format
            messages = [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": user_input},
            ]

            # Convert messages to chat template format
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        if self.model_type == LLMType.CAUSAL_MODEL:
            prompt = user_input

        # Set pad_token_id if it's missing
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or self.tokenizer.convert_tokens_to_ids("<pad>")

        # Set eos_token_id if it's missing (you may need to define one manually)
        if self.tokenizer.eos_token_id is None:
            self.tokenizer.eos_token_id = self.tokenizer.pad_token_id  # fallback — not ideal but avoids warnings

        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.model.device)
        attention_mask = inputs["attention_mask"].to(self.model.device)
        # Generate response
        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,  # FIXED
                max_new_tokens=max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
                temperature=1,  # Adjust for randomness (0 = deterministic)
                top_k=50,  # Filter out low probability words
                top_p=0.95,  # Nucleus sampling
            )

        # Decode output
        generated_text = self.tokenizer.decode(output_ids[0], skip_special_tokens=False)

        # Extract the assistant's response
        response = (
            generated_text.split("<|start_header_id|>assistant<|end_header_id|>")[-1].replace("<|eot_id|>", "").strip()
        )
        response = response.split("<|begin_of_text|>")[-1]
        return response

    def generate_next_word_from_sentence_by_embedding(self, input_text):
        """Generate the next word from an input sentence by iteratively embedding and decoding tokens until a word boundary is reached or the maximum step limit is exceeded."""
        generated_tokens = []
        max_steps = 10
        current_text = input_text.strip()

        for _ in range(max_steps):
            embeddings = self.generate_sentence_embedding(input_text)
            decoded_token = self.generate_next_token_from_embeddings(embeddings)
            # Stop when a word boundary is detected
            if decoded_token in [" ", ".", ",", "!", "?", "\n"]:
                break

            generated_tokens.append(decoded_token)
            # Append to current text
            current_text += decoded_token

        print("".join(generated_tokens).strip())

    def generate_next_token_from_sentence_by_embedding(self, input_text):
        """Generate the next token by computing the sentence embedding of the input text and passing it to token generation."""
        embeddings = self.generate_sentence_embedding(input_text)
        return self.generate_next_token_from_embeddings(embeddings)

    def generate_next_token_from_embeddings(self, embeddings):

        # Project to logits and get top token
        """Project embeddings to logits, select the token with maximum probability, and decode it to a string."""
        logits = self.model.lm_head(embeddings)  # shape: (1, vocab_size)
        next_token_id = torch.argmax(logits, dim=-1)  # shape: (1,)

        # Decode the token
        decoded_token = self.tokenizer.decode(next_token_id.item())

        return decoded_token

    def generate_top_k_predictions(self, sentence, k=5, verbose=False):
        """
        Generate top-k predicted tokens from an embedding using cosine similarity to the input embedding table.

        Args:
            embeddings (torch.Tensor): Tensor of shape (hidden_dim,)
            k (int): Number of top predictions to return

        Returns:
            List[Tuple[str, float]]: List of (token, probability) pairs
        """
        embeddings = self.generate_sentence_embedding(sentence)

        return self.generate_top_k_predictions_by_embeddings(embeddings, k=k, verbose=verbose)

    def generate_top_k_predictions_by_embeddings(self, embeddings, k=5, verbose=False):
        """
        Based on the input embedding, compute the top-K predictions of the language model over the vocabulary.

        Parameters:
        - embeddings: Tensor, shape usually (1, hidden_dim)
        - k: int, return the top k tokens with the highest probability
        - verbose: bool, whether to print intermediate results and final predictions

        Returns:
        - List[Tuple[str, float]], each element is (token string, probability)
        """

        # Map embedding to vocabulary space through the language model's lm_head to obtain logits
        # logits shape is (1, vocab_size)
        logits = self.model.lm_head(embeddings)

        if verbose:
            # Print raw logits (unnormalized scores)
            print(f"logits:\n\n{logits}")

        # Apply softmax to logits on the last dimension to get probability distribution for each token
        # probs shape is (1, vocab_size)
        import torch.nn.functional as F  # F is a common alias for torch.nn.functional, containing functions like softmax

        probs = F.softmax(logits, dim=-1)

        topk = torch.topk(probs, k, dim=-1)

        # Extract the first sample from the batch dimension
        topk_ids = topk.indices[0]  # Shape: (k,)
        topk_probs = topk.values[0]  # Shape: (k,)

        # Decode token id into string and pair with corresponding probability
        top_k_tokens = []
        for token_id, prob in zip(topk_ids, topk_probs):
            # Use tokenizer to convert token ids to readable text
            token_str = self.tokenizer.decode([token_id.item()])
            top_k_tokens.append((token_str, prob.item()))

        if verbose:
            # Print Top-K prediction results
            for token, prob in top_k_tokens:
                print(f"Token: '{token}'\tProbability: {prob:.4f}")

        return top_k_tokens

    def get_model_output(self, sentence):
        """Generate model output from input text, returning hidden states for causal language models or instruction-tuned variants; returns empty string if the model is not generative."""
        outputs = ""
        if self.provider not in [LLMType.CAUSAL_MODEL, LLMType.CAUSAL_MODEL_INS]:
            print("It is not a generative model.")
            return ""

        if self.provider == LLMType.CAUSAL_MODEL:
            # Tokenize the input sentence and convert it to a format acceptable by the model
            inputs = self.tokenizer(sentence, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)

        if self.provider == LLMType.CAUSAL_MODEL_INS:
            # Prepare conversation format
            messages = [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": sentence},
            ]

            # Convert messages to chat template format
            prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            # Tokenize the input sentence and convert it to a format acceptable by the model
            inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = self.model(
                    **inputs,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    temperature=0.7,  # Adjust for randomness (0 = deterministic)
                    top_k=50,  # Filter out low probability words
                    top_p=0.95,  # Nucleus sampling,
                    output_hidden_states=True,
                )
        return outputs

    def modified_top_k_predictions(self, sentence, concept_vector, k=5):
        """Return the top k predictions by calling the modified top-k predictions method on the sentence embedding and concept vector."""
        current_embeddings = self.generate_sentence_embedding(sentence)
        self.modified_top_k_predictions_by_embedding(current_embeddings, concept_vector, k=5)

    def modified_top_k_predictions_by_embedding(self, current_embeddings, concept_vector, k=5):
        """Return the top k predictions for both the original embeddings and the embeddings after adding the concept vector, printing both results."""
        dic_prediction_original = self.generate_top_k_predictions_by_embeddings(current_embeddings, k=k)
        print(f"original top{k} predictions:\n {dic_prediction_original}")

        new_embeddings = current_embeddings + concept_vector
        dic_prediction_modified = self.generate_top_k_predictions_by_embeddings(new_embeddings, k=k)
        print(f"modified top{k} predictions:\n {dic_prediction_modified}")

import os
import sys

_SRC = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_SRC)
for _p in (_SRC, _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch
import logging
from typing import Dict, Any, Optional, List
from langchain_core.callbacks import CallbackManagerForLLMRun
from transformers import AutoModelForCausalLM, AutoTokenizer
from langchain_core.language_models import LLM
from transformers import BitsAndBytesConfig

from keys import mykey
from configs.paths import KAG_BASE_URL

# A dictionary to cache models and tokenizers to avoid reloading

global models
models = {}

def log_info(message, logger_name="message_logger", print_to_std=False, mode="info"):
    logger = logging.getLogger(logger_name)
    if logger:
        if mode == "error": logger.error(message)
        if mode == "warning": logger.warning(message)
        else: logger.info(message)
    if print_to_std: print(message + "\n")

class ModelCache:
    def __init__(self, model_name, use_api=None, **kwargs):
        self.model_name = model_name
        self.use_api = use_api
        self.model = None
        self.tokenizer = None
        self.terminators = None
        self.client = None
        self.args = kwargs
        self.load_model_and_tokenizer()
    
    def load_model_and_tokenizer(self):
        if self.use_api == "openai":
            from openai import OpenAI
            self.api_account = self.args.get("api_account", "openai")
            self.client = OpenAI(api_key=mykey[self.api_account]) # Setup API key appropriately in keys.py
        elif self.use_api == "deepseek":
            from openai import OpenAI
            self.api_account = self.args.get("api_account", "deepseek")
            self.client = OpenAI(api_key=mykey[self.api_account],base_url="https://api.deepseek.com/v1") # Setup API key appropriately in keys.py
        elif self.use_api == "kag":
            from openai import OpenAI
            self.client = OpenAI(api_key="kag", base_url=KAG_BASE_URL)
        if self.use_api not in ("openai", "deepseek", "kag"):
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_name,trust_remote_code=True,torch_dtype=torch.float16,device_map='cuda')
            self.model.eval()  # Set the model to evaluation mode
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            if "Llama" in self.model_name or "Mistral" in self.model_name:
              self.terminators = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
            elif "glm" in self.model_name:
                self.terminators = [self.tokenizer.eos_token_id]
            else:
              self.terminators = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")]

    def generate(self, messages):
        log_info(f"[{self.model_name}][INPUT]: {messages}")

        self.temperature = self.args.get("temperature", None)
        self.max_tokens = self.args.get("max_tokens", 256)
        self.top_p = self.args.get("top_p", None)
        self.top_logprobs = self.args.get("top_logprobs", 0)

        if self.use_api in ("openai", "deepseek", "kag"): return self.openai_generate(messages)
        else: return self.huggingface_generate(messages)
    
    def huggingface_generate(self, messages):
        try:
            inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        except:
            # Join messages into a single prompt for general language models
            log_info(f"[{self.model_name}]: Could not apply chat template to messages.", mode="warning")
            prompt = "\n\n".join([m['content'] for m in messages])
            tokenized = self.tokenizer(prompt, return_tensors="pt")
            inputs = tokenized["input_ids"].to(self.model.device)
        outputs = self.model.generate(
            inputs,
            do_sample=False,
            max_new_tokens=self.max_tokens, 
            temperature=self.temperature,
            top_p=self.top_p,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.terminators
        )
        # TODO: If top_logprobs > 0, return logprobs of generation
        response_text = self.tokenizer.decode(outputs[0][inputs.shape[-1]:], skip_special_tokens=True)
        usage = {"input_tokens": inputs.shape[-1], "output_tokens": outputs.shape[-1]-inputs.shape[-1]}
        output_dict = {'response_text': response_text, 'usage': usage}

        log_info(f"[{self.model_name}][OUTPUT]: {output_dict}")
        return response_text, None, usage

        
    def openai_generate(self, messages):
        # deepseek-flash / deepseek-v4-pro 默认开启思考模式，reasoning 会耗尽 max_tokens
        # 导致 content 为空；这里对 deepseek 系模型显式关闭思考模式
        extra_kwargs = {}
        if self.use_api == "deepseek":
            extra_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        if self.top_logprobs == 0:
            response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        top_p=self.top_p,
                        **extra_kwargs
                    )
        else:
            response = self.client.chat.completions.create(
                        model=self.model_name,
                        messages=messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        top_p=self.top_p,
                        logprobs=True,
                        top_logprobs=self.top_logprobs,
                        **extra_kwargs
                    )
        
        num_input_tokens = response.usage.prompt_tokens
        num_output_tokens = response.usage.completion_tokens
        response_text = response.choices[0].message.content
        if response_text is None:
            response_text = ""
        else:
            response_text = response_text.strip()
        log_probs = response.choices[0].logprobs.content if self.top_logprobs > 0 else None
        
        log_info(f"[{self.model_name}][OUTPUT]: {response}")
        return response_text, log_probs, {"input_tokens": num_input_tokens, "output_tokens": num_output_tokens}


def get_response(messages, model_name, use_api=None, **kwargs):
    if 'gpt' in model_name: use_api = "openai"
    if 'eek' in model_name or 'Flash' in model_name: use_api = "deepseek"
    if 'kag' in model_name.lower() or 'lightrag' in model_name.lower(): use_api = "kag"

    # 缓存键必须包含 use_api：KAGExpert 会把 (expert_model, use_api='kag') 写入缓存，
    # 若医生与患者用同一个模型路径，患者调用（use_api=None）会复用该条目，
    # 导致患者模拟器的回答被路由到 8079 LightRAG QA（返回检索上下文污染对话历史）。
    cache_key = (model_name, use_api)
    model_cache = models.get(cache_key, None)
    if model_cache is None:
        model_cache = ModelCache(model_name, use_api=use_api, **kwargs)
        models[cache_key] = model_cache

    return model_cache.generate(messages)


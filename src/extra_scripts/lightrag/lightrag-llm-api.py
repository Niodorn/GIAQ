import re
from typing import Dict, Any, Optional, List

from fastapi import FastAPI, HTTPException

from pydantic import BaseModel, Field
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(os.path.dirname(_HERE))   # src/
_ROOT = os.path.dirname(_SRC)                     # 项目根
sys.path.insert(0, _SRC)
sys.path.insert(0, _ROOT)

import prompts
from configs.paths import BGE_MODEL_PATH, DEFAULT_LLM_MODEL
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from uuid import uuid4
import time
from collections import defaultdict
import math

app = FastAPI()

class ChatRequest(BaseModel):
    messages: list[dict]
    model: Optional[str] = None
    stream: bool = False


# 这些名字只是占位符（兼容 LightRAG/OpenAI 客户端），不代表真实模型
_PLACEHOLDER_MODELS = {"", "lightrag", "kag", "kag-lightrag", "Langchain-RAG"}


def resolve_model_name(model: Optional[str]) -> str:
    """请求里的 model 就是真正要加载的模型；占位名回退到 DEFAULT_LLM_MODEL。"""
    if not model or model in _PLACEHOLDER_MODELS:
        return DEFAULT_LLM_MODEL
    return model


model_path = BGE_MODEL_PATH
global models
models = {}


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
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name,trust_remote_code=True)

        self.model = AutoModelForCausalLM.from_pretrained(self.model_name,trust_remote_code=True,torch_dtype=torch.float16,device_map='auto')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        if "Llama" in self.model_name or "Mistral" in self.model_name:
            self.terminators = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")]
        elif "gemma" in self.model_name:
            self.terminators = [self.tokenizer.eos_token_id]
        else:
            self.terminators = [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>")]

    def generate(self, messages):
        self.temperature = self.args.get("temperature", 0.0)
        self.max_tokens = self.args.get("max_tokens", 2000)
        self.top_p = self.args.get("top_p", 1.0)
        self.top_logprobs = self.args.get("top_logprobs", 0)

        return self.huggingface_generate(messages)

    def huggingface_generate(self, messages):
        try:
            inputs = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(
                self.model.device)
        except:
            prompt = "\n\n".join([m['content'] for m in messages])
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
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
        usage = {"input_tokens": inputs.shape[-1], "output_tokens": outputs.shape[-1] - inputs.shape[-1]}
        output_dict = {'response_text': response_text, 'usage': usage}
        return response_text, None, usage


def get_response(messages, model_name, use_api=None, **kwargs):
    global models
    if model_name not in models and models:
        # 切换模型时先释放旧模型，避免两份权重同时占显存
        for old_name in list(models):
            del models[old_name]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model_cache = models.get(model_name, None)
    if model_cache is None:
        model_cache = ModelCache(model_name, use_api=use_api, **kwargs)
        models[model_name] = model_cache

    return model_cache.generate(messages)



@app.post("/lightrag/chat/completions")
async def chat_completion(request: ChatRequest):
    model_name = resolve_model_name(request.model)
    print(f"[lightrag-llm-api] serving model: {model_name}")
    try:
        query = request.messages
        response, log_probs, num_tokens = get_response(messages=query,
                                                       model_name=model_name)

        return {
            "id": f"chatcmpl-{str(uuid4())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": len(query),
                "completion_tokens": len(response),
                "total_tokens": len(query) + len(response)
            }
        }

    except Exception as e:

        response = None
        return {
            "id": f"chatcmpl-{str(uuid4())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model_name,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0
            }
        }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=9001)

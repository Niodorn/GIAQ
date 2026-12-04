import asyncio
import inspect
import os, sys
_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.dirname(os.path.dirname(_HERE))   # src/
_ROOT = os.path.dirname(_SRC)                     # 项目根
sys.path.insert(0, _SRC)
sys.path.insert(0, _ROOT)

import time
from contextlib import asynccontextmanager
from typing import List, Dict, Any

import aiohttp
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from lightrag import LightRAG, QueryParam
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.openai import openai_complete_if_cache
from lightrag.utils import EmbeddingFunc

from configs.paths import BGE_MODEL_PATH, DEFAULT_LLM_MODEL, LIGHTRAG_BASE_URL, LIGHTRAG_CHAT_URL


os.environ["TIKTOKEN_CACHE_DIR"] = os.path.join(_ROOT, "scripts", "tiktoken_cache")
# Setup logger for LightRAG
# 按数据集选择构图产物目录（dickens_DialMed / dickens_MedDG）：
#   启动方式①：python lightrag_QA_api_local.py DialMed   （命令行参数，推荐）
#   启动方式②：LIGHTRAG_DATASET=DialMed python lightrag_QA_api_local.py
#   两者都未指定时默认 MedDG。
if __name__ == "__main__" and len(sys.argv) > 1:
    if "DialMed" in sys.argv[1] or "MedDG" in sys.argv[1]:
        os.environ["LIGHTRAG_DATASET"] = "DialMed" if "DialMed" in sys.argv[1] else "MedDG"
    else:
        print(f"[warn] 未知数据集参数：{sys.argv[1]}（可选 DialMed / MedDG）")
        sys.exit(1)
_LIGHTRAG_ROOT = os.path.join(_ROOT, "third_party", "LightRAG-main")
_LIGHTRAG_DATASET = os.getenv("LIGHTRAG_DATASET", "MedDG")
if "DialMed" not in _LIGHTRAG_DATASET and "MedDG" not in _LIGHTRAG_DATASET:
    print(f"[warn] 未知 LIGHTRAG_DATASET={_LIGHTRAG_DATASET}，回退 MedDG")
    _LIGHTRAG_DATASET = "MedDG"
WORKING_DIR = os.path.join(_LIGHTRAG_ROOT, f"dickens_{_LIGHTRAG_DATASET}")

# 初始化 Hugging Face 嵌入模型
EMBEDDING_MODEL = SentenceTransformer(BGE_MODEL_PATH)
EMBEDDING_MODEL.to(torch.float16).to("cuda")  # 使用 FP16 + GPU
EMBEDDING_MODEL.eval()

# 定义 Lifespan 管理器
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("🚀 Starting up: Initializing LightRAG...")
    rag = await initialize_rag()
    app.state.rag = rag
    print("✅ LightRAG 已加载完成")

    yield  # 运行应用

    print("🛑 正在关闭服务...")

# 创建 FastAPI 应用
app = FastAPI(title="LightRAG API", description="RAG服务接口", lifespan=lifespan)


class ChatRequest(BaseModel):
    messages: List[Dict[str, str]]
    model: str = "lightrag"
    stream: bool = False


# 当前实际使用的 LLM；由主程序通过 --expert_model 传入，无需重启本服务
_PLACEHOLDER_MODELS = {"", "lightrag", "kag", "kag-lightrag", "Langchain-RAG"}
CURRENT_LLM_MODEL = os.getenv("LLM_MODEL", DEFAULT_LLM_MODEL)


async def llm_model_func(
        prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    """通过 LLM API (9001端口) 调用大模型。"""
    # 关键词提取时启用 JSON 模式
    if keyword_extraction:
        kwargs["response_format"] = {"type": "json_object"}

    result = await openai_complete_if_cache(
        CURRENT_LLM_MODEL,
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key="sk-local",
        base_url=LIGHTRAG_BASE_URL,
        **kwargs,
    )
    return result


async def hf_local_embedding_func(texts: List[str]) -> np.ndarray:
    """使用 Hugging Face 本地模型生成嵌入向量"""
    # 在单独的线程中运行同步操作
    loop = asyncio.get_running_loop()
    embeddings = await loop.run_in_executor(
        None,
        lambda: EMBEDDING_MODEL.encode(texts, show_progress_bar=False)
    )
    return np.array(embeddings, dtype=np.float16)


async def initialize_rag():
    rag = LightRAG(
        addon_params={'language': 'Chinese'},
        working_dir=WORKING_DIR,
        # 每请求内 3 次 aquery 共享同一 (mode, query)，开启 LLM 缓存后
        # 关键词抽取只在第 1 次真实调用，后 2 次命中缓存（每请求省 2 次 LLM 调用）
        enable_llm_cache=True,
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_MODEL.get_sentence_embedding_dimension(),
            max_token_size=int(os.getenv("MAX_EMBED_TOKENS", "512")),
            func=hf_local_embedding_func,  # 使用 Hugging Face 本地嵌入函数
        ),
    )
    # Initialize database connections
    await rag.initialize_storages()
    # Initialize pipeline status for document processing
    await initialize_pipeline_status()

    return rag


@app.post("/v1/chat/completions")
async def chat_completion(request: ChatRequest):
    """处理聊天请求并返回 OpenAI 格式的响应"""
    global CURRENT_LLM_MODEL
    if request.model and request.model not in _PLACEHOLDER_MODELS and request.model != CURRENT_LLM_MODEL:
        CURRENT_LLM_MODEL = request.model
        print(f"[lightrag-qa-api] switch LLM to: {CURRENT_LLM_MODEL}")
        # LightRAG 的 LLM 响应缓存 key 只含 prompt、不含模型名，切换模型时清空以免命中旧模型结果
        rag = getattr(app.state, "rag", None)
        if rag is not None and getattr(rag, "llm_response_cache", None) is not None:
            await rag.llm_response_cache.drop()
            print("[lightrag-qa-api] cleared llm response cache")
    try:
        user_messages = [msg for msg in request.messages if msg["role"] == "user"]
        system_messages = [msg for msg in request.messages if msg["role"] == "system"]

        query = user_messages[-1]["content"] if user_messages else ""
        system_prompt = system_messages[-1]["content"] if system_messages else None

        # 构建对话历史
        history_messages = []
        for msg in request.messages:
            if msg["role"] in ("user", "assistant") and msg is not user_messages[-1] if user_messages else True:
                history_messages.append(msg)

        # 获取 tokenizer 用于精确计数（与 ScaleExpert 一致的方式）
        tokenizer = app.state.rag.chunk_entity_relation_graph.global_config.get("tokenizer")
        
        # 第一步：获取检索到的中间上下文（关键词 + 文本片段）
        retrieval_response = await app.state.rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",
                stream=False,
                conversation_history=history_messages,
                only_need_context=True,
            ),
        )
        
        # 第二步：获取生成回答用的 system prompt（含检索上下文）
        rag_system_prompt = await app.state.rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",
                stream=False,
                conversation_history=history_messages,
                only_need_prompt=True,
            ),
        )
        
        # 第三步：完整的 RAG 查询
        response = await app.state.rag.aquery(
            query,
            param=QueryParam(
                mode="hybrid",
                stream=False,
                conversation_history=history_messages,
            ),
        )
        
        # 精确 token 计数（与 ScaleExpert 一致：input=prompt token, output=completion token）
        input_token_count = 0
        output_token_count = 0
        retrieval_token_count = 0
        
        if tokenizer:
            # input: 用户 query + KAG 的 system prompt（已包含检索上下文和对话历史）
            # rag_system_prompt 是完整的 RAG 生成 prompt（由 operate.py 的 PROMPTS["rag_response"] 模板 + context_data + history 组成）
            input_parts = [query]
            if rag_system_prompt:
                input_parts.append(rag_system_prompt)
            if system_prompt:
                input_parts.append(system_prompt)
            input_token_count = sum(len(tokenizer.encode(s)) for s in input_parts if s)
            
            # retrieval: 检索到的上下文 token（来自 KG 检索阶段，不含 LLM prompt 模板）
            retrieval_token_count = len(tokenizer.encode(retrieval_response)) if retrieval_response else 0
            
            # output: 最终回答 token（提问/选项/思考 —— 与 ScaleExpert 的 output_tokens 对应）
            output_token_count = len(tokenizer.encode(response)) if response else 0

        # 拼装：检索上下文 + system prompt + 最终回答
        full_response = f"""========== 检索到的知识上下文 ==========
{retrieval_response}

========== RAG System Prompt（含检索上下文） ==========
{rag_system_prompt}

========== 最终回答 ==========
{response}"""

        return {
            "id": f"chatcmpl-{os.urandom(6).hex()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": full_response
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": input_token_count if tokenizer else len(query) + len(retrieval_response) + len(rag_system_prompt),
                "completion_tokens": output_token_count if tokenizer else (len(response) if response else 0),
                "total_tokens": (input_token_count + output_token_count) if tokenizer else (len(query) + len(retrieval_response) + len(rag_system_prompt) + (len(response) if response else 0)),
                "retrieval_tokens": retrieval_token_count if tokenizer else 0,
            }
        }
    except Exception as e:
        print(f"❌ KAG Query Error: {e}")
        import traceback
        traceback.print_exc()
        return {
            "id": f"chatcmpl-{os.urandom(6).hex()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "抱歉，查询时发生错误。"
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
    print(f"[lightrag-qa-api] 数据集={_LIGHTRAG_DATASET}，WORKING_DIR = {WORKING_DIR}")
    uvicorn.run(app, host="127.0.0.1", port=8079)


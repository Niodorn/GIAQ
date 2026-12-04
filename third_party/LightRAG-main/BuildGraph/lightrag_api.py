import asyncio
import inspect
import os
import sys
from typing import List

# 命令行第一个参数指定数据集名称（DialMed / MedDG），默认 DialMed
# 输入文件: ../../datasets/<DATASET>_train.txt
# 输出目录: ./dickens_<DATASET>222
# 注意: 必须在 import lightrag 之前剥离自定义参数——
# lightrag.api.config 在被导入时会执行 global_args = parse_args()，
# 不认识的自定义参数会直接报错退出
import argparse
_parser = argparse.ArgumentParser(description="LightRAG 医疗对话知识图谱构建")
_parser.add_argument("dataset", nargs="?", default="DialMed",
                     help="数据集名称，决定输入文件与输出目录（默认: DialMed）")
_args, _unknown = _parser.parse_known_args()
sys.argv = [sys.argv[0]] + list(_unknown)

DATASET = _args.dataset
WORKING_DIR = "./dickens_{}".format(DATASET)

# 将 LightRAG-main 根目录与 GIAQ 项目根目录加入 sys.path，以便从本目录直接运行
_HERE = os.path.dirname(os.path.abspath(__file__))
_LIGHTRAG_ROOT = os.path.dirname(_HERE)
_GIAQ_ROOT = os.path.dirname(os.path.dirname(_LIGHTRAG_ROOT))
sys.path.insert(0, _LIGHTRAG_ROOT)
sys.path.insert(0, _GIAQ_ROOT)

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from lightrag import LightRAG, QueryParam
from lightrag.api.lightrag_server import configure_logging
from lightrag.kg.shared_storage import initialize_pipeline_status
from lightrag.llm.openai import openai_embed, openai_complete_if_cache
from lightrag.utils import setup_logger, EmbeddingFunc
import asyncio
import os
import hashlib

from src.keys import mykey

# 设置 Neo4j 环境变量
os.environ["NEO4J_URI"] = "bolt://localhost:7687"
os.environ["NEO4J_USERNAME"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "password"

# Setup logger for LightRAG
setup_logger("lightrag", level="INFO")

# 初始化本地 Hugging Face 嵌入模型（默认项目根目录 models/bge-large-zh-v1.5，可用 BGE_MODEL_PATH 覆盖）
from configs.paths import BGE_MODEL_PATH
EMBEDDING_MODEL = SentenceTransformer(BGE_MODEL_PATH)
EMBEDDING_MODEL.to(torch.float16).to("cuda")  # 使用 FP16 + GPU
EMBEDDING_MODEL.eval()
# When you launch the project be sure to override the default KG: NetworkX
# by specifying kg="Neo4JStorage".

# Note: Default settings use NetworkX
# Initialize LightRAG with Neo4J implementation.

async def llm_model_func(
    prompt, system_prompt=None, history_messages=[], keyword_extraction=False, **kwargs
) -> str:
    return await openai_complete_if_cache(
        os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key = mykey["deepseek"],
        base_url=os.getenv("LLM_BINDING_HOST", "https://api.deepseek.com/v1"),
        extra_body={"thinking": {"type": "disabled"}},  # 禁用 V4 思考模式（与 deepseek pro 用法一致）
        **kwargs,
    )

async def my_local_embedding_func(texts: List[str]) -> np.ndarray:
    """使用本地 Hugging Face 模型生成嵌入向量"""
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
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_MODEL.get_sentence_embedding_dimension(),
            max_token_size=int(os.getenv("MAX_EMBED_TOKENS", "512")),
            func=my_local_embedding_func,  # 使用本地 Hugging Face 嵌入函数
        ),
    )
    # Initialize database connections
    await rag.initialize_storages()
    # Initialize pipeline status for document processing
    await initialize_pipeline_status()

    return rag
async def print_stream(stream):
    async for chunk in stream:
        if chunk:
            print(chunk, end="", flush=True)


async def finalize_storages_periodically(rag, interval_seconds=300):
    while True:
        await asyncio.sleep(interval_seconds)
        if rag:
            print("Periodic: Finalizing storages...")
            try:
                await rag.finalize_storages()
                print("Periodic: Storages finalized successfully.")
            except Exception as e:
                print(f"Error during periodic finalizing: {e}")

async def main():
    try:
        # 初始化 RAG 实例
        rag = await initialize_rag()

        # 启动周期性保存任务（每5分钟一次）
        asyncio.create_task(finalize_storages_periodically(rag))

        file_path = r"../../datasets/{}_train.txt".format(DATASET)

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File {file_path} does not exist.")

        print("Reading file content...")
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        print("Inserting content into RAG...")
        await rag.ainsert(content)

    except Exception as e:
        print(f"An error occurred in main: {e}")
    finally:
        if rag:
            print("Final cleanup: Finalizing storages...")
            await rag.finalize_storages()
            print("Final cleanup completed.")



if __name__ == "__main__":
    # Configure logging before running the main function
    configure_logging()
    asyncio.run(main())
    print("\nDone!")

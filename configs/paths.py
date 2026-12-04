# -*- coding: utf-8 -*-
"""
paths.py — 全局机器相关配置的唯一真源

集中管理：项目路径、Neo4j 连接、embedding 模型、LLM 模型、数据/结果目录、本地服务地址。

约定：
  - Neo4j 有两套：图谱「构建」时用本地库；「推理」时用本地库的不同端口。
  - 模型路径统一相对项目根目录的 models/ 目录，便于整目录迁移。
  - 所有值均可通过环境变量覆盖。
"""

import os

# ============================================================================
# 项目根目录 / 关键子目录
# ============================================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SRC_DIR = os.path.join(PROJECT_ROOT, "src")
GRAPH_BUILD_DIR = os.path.join(SRC_DIR, "graph_build")
# 图谱构建产物目录（所有构建中间/最终产物都放这里）
GRAPH_OUTPUTS_DIR = os.path.join(GRAPH_BUILD_DIR, "graph_outputs")
DATASETS_DIR = os.path.join(PROJECT_ROOT, "datasets")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")

# 图谱构建的 embedding 索引目录（由 build_offline_index.py 生成）
EMBEDDING_DATA_MEDDG = os.path.join(GRAPH_OUTPUTS_DIR, "embedding_data_MedDG")
EMBEDDING_DATA_DIALMED = os.path.join(GRAPH_OUTPUTS_DIR, "embedding_data_DialMed")


# ============================================================================
# Neo4j 连接
# ============================================================================
# 图谱构建阶段：本地库
NEO4J_BUILD_URI = os.environ.get("NEO4J_BUILD_URI", "neo4j://localhost:7687")
NEO4J_BUILD_USER = os.environ.get("NEO4J_BUILD_USER", "neo4j")
NEO4J_BUILD_PASSWORD = os.environ.get("NEO4J_BUILD_PASSWORD", "neo4j")

# 推理阶段：本地库（两个数据集各一套，端口已实测确认）
#   localhost:30129 → DialMed 图谱（7569 节点 / 19150 关系）
#   localhost:30131 → MedDG  图谱（15251 节点 / 48645 关系）
NEO4J_INFER_URI_DIALMED = os.environ.get(
    "NEO4J_INFER_URI_DIALMED", "bolt://localhost:30129"
)
NEO4J_INFER_URI_MEDDG = os.environ.get(
    "NEO4J_INFER_URI_MEDDG", "bolt://localhost:30131"
)
# 通用推理地址（向后兼容；默认指向 MedDG）
NEO4J_INFER_URI = os.environ.get("NEO4J_INFER_URI", NEO4J_INFER_URI_MEDDG)
NEO4J_INFER_USER = os.environ.get("NEO4J_INFER_USER", "neo4j")
NEO4J_INFER_PASSWORD = os.environ.get("NEO4J_INFER_PASSWORD", "neo4j")

# 数据集 → 推理图谱地址 / 离线索引目录 的映射（推理时按数据集选库）
NEO4J_INFER_BY_DATASET = {
    "DialMed": NEO4J_INFER_URI_DIALMED,
    "MedDG": NEO4J_INFER_URI_MEDDG,
}
EMBEDDING_DATA_BY_DATASET = {
    "DialMed": EMBEDDING_DATA_DIALMED,
    "MedDG": EMBEDDING_DATA_MEDDG,
}


# ============================================================================
# 模型路径（统一放在项目根目录 models/ 下，随项目整体迁移）
# ============================================================================
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")

# 中文 embedding 模型（语义节点匹配 / 图谱向量索引）
BGE_MODEL_PATH = os.environ.get(
    "BGE_MODEL_PATH", os.path.join(MODEL_DIR, "bge-large-zh-v1.5")
)

# LLM 默认模型
DEFAULT_LLM_MODEL = os.environ.get(
    "DEFAULT_LLM_MODEL", os.path.join(MODEL_DIR, "Llama3.1-8B-Instruct")
)
DEFAULT_LLM_MODEL_QWEN = os.environ.get(
    "DEFAULT_LLM_MODEL_QWEN", os.path.join(MODEL_DIR, "Qwen2.5-7B-Instruct")
)


# ============================================================================
# Build_GIAQ_Graph（GIAQ 图谱构建/推理 v2 管线）
# ============================================================================
# 推理 Neo4j 连接（正式远程库；与 graph_build 的本地构建库 NEO4J_BUILD_* 相区分）
NEO4J_V2_PASSWORD = os.environ.get("NEO4J_V2_PASSWORD", "neo4j")

# GIAQ 图谱构建脚本目录（embedding 索引 v2 产物所在处）
GIAQ_GRAPH_DIR = os.path.join(SRC_DIR, "Build_GIAQ_Graph")
EMBEDDING_DATA_MEDDG_V2 = os.path.join(GIAQ_GRAPH_DIR, "embedding_data_MedDG_v2")
EMBEDDING_DATA_DIALMED_V2 = os.path.join(GIAQ_GRAPH_DIR, "embedding_data_DialMed_v2")
EMBEDDING_DATA_BY_DATASET_V2 = {
    "DialMed": EMBEDDING_DATA_DIALMED_V2,
    "MedDG": EMBEDDING_DATA_MEDDG_V2,
}


# ============================================================================
# 本地服务地址（LightRAG / KAG）
# ============================================================================
LIGHTRAG_CHAT_URL = os.environ.get(
    "LIGHTRAG_CHAT_URL", "http://127.0.0.1:9001/lightrag/chat/completions"
)
LIGHTRAG_BASE_URL = os.environ.get("LIGHTRAG_BASE_URL", "http://127.0.0.1:9001/lightrag")
KAG_BASE_URL = os.environ.get("KAG_BASE_URL", "http://127.0.0.1:8079/v1")

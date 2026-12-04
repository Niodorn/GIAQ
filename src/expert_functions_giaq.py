# -*- coding: utf-8 -*-
import json
import os
import re
import sys
import numpy as np
from collections import defaultdict
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.embeddings import HuggingFaceEmbeddings
from py2neo import Graph
import logging
import prompts
import expert_basics
from helper import get_response
from expert_functions import scale_abstention_decision

SCALE_THRESHOLD = 4.0
KG_TRIGGER_THRESHOLD = 2  # 至少匹配到N个精确描述实体后才启用KG辅助推理

# ===== 网格搜索可调参数（模块级默认值，运行时可被覆盖） =====
ENTITY_MATCH_SIM_THRESHOLD = 0.8   # prg_match_entities_v2 实体匹配相似度阈值
INFO_SIM_THRESHOLD = 0.7        # has_effective_info 语句重复检测相似度阈值
# ===== 以上参数可被网格搜索脚本覆盖 =====

cumulative_entities = []

# ============================================================================
# 数据集 → 推理资源映射（Neo4j 地址 + 离线索引目录），支持运行时切换
# ============================================================================
# 匹配器初始化路径（懒加载，首次 get_matcher() 时触发）
_PROJ_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)
from configs.paths import NEO4J_INFER_BY_DATASET, EMBEDDING_DATA_BY_DATASET_V2, NEO4J_INFER_USER, NEO4J_INFER_PASSWORD

NEO4J_USER = NEO4J_INFER_USER
NEO4J_PASSWORD = NEO4J_INFER_PASSWORD

DATASET_RESOURCES = {
    name: {
        "neo4j_uri": NEO4J_INFER_BY_DATASET[name],
        "index_dir": EMBEDDING_DATA_BY_DATASET_V2[name],
    }
    for name in ("DialMed", "MedDG")
}
DEFAULT_DATASET = "DialMed"

_current_dataset = None

# 当前生效的资源（由 configure_dataset 设置，默认 DialMed）
NEO4J_URI = DATASET_RESOURCES[DEFAULT_DATASET]["neo4j_uri"]
_NEW_IDX = DATASET_RESOURCES[DEFAULT_DATASET]["index_dir"]


def detect_dataset(dev_filename):
    """从数据集文件名中提取数据集名（DialMed / MedDG），未匹配时返回 None。"""
    if not dev_filename:
        return None
    for name in DATASET_RESOURCES:
        if name in dev_filename:
            return name
    return None


def configure_dataset(dataset=None, dev_filename=None):
    """按数据集切换推理图谱资源（Neo4j 地址 + 离线索引目录）。

    可传数据集名（"DialMed"/"MedDG"），或直接传 dev_filename 由 detect_dataset 提取。
    若已连接的图谱/已加载的索引与目标数据集不符，则重置懒加载单例，下次访问时重建。
    """
    global _current_dataset, NEO4J_URI, _NEW_IDX, _graph, _matcher

    if dataset is None:
        dataset = detect_dataset(dev_filename) if dev_filename else None
    if dataset is None:
        dataset = DEFAULT_DATASET
    if dataset not in DATASET_RESOURCES:
        raise ValueError(f"未知数据集：{dataset}，可选：{list(DATASET_RESOURCES)}")

    if dataset == _current_dataset:
        return dataset

    res = DATASET_RESOURCES[dataset]
    NEO4J_URI = res["neo4j_uri"]
    _NEW_IDX = res["index_dir"]

    # 重置懒加载单例：已有连接/索引指向旧数据集，下次 get_graph()/get_matcher() 重建
    _graph = None
    _matcher = None

    _current_dataset = dataset
    print(f"[GIAQ] 推理图谱已切换到 {dataset}：Neo4j={NEO4J_URI}，索引={_NEW_IDX}")
    return dataset


# BGE 嵌入模型（与数据集无关，两套图谱共用同一 embedding 模型，仅索引目录不同）
# 模型路径由 --embedding_model 参数写入环境变量 BGE_MODEL_PATH（见 args.py），无 export 需求
from configs.paths import BGE_MODEL_PATH
model_path = os.environ.get("BGE_MODEL_PATH") or BGE_MODEL_PATH
embeddings = HuggingFaceEmbeddings(model_name=model_path)


def log_info(message, logger_name="message_logger", print_to_std=False, mode="info"):
    logger = logging.getLogger(logger_name)
    if logger:
        if mode == "error": logger.error(message)
        if mode == "warning": logger.warning(message)
        else: logger.info(message)
    if print_to_std: print(message + "\n")


def get_graph():
    """懒加载 Neo4j 连接，避免 import 时连接挂起"""
    global _graph
    if _graph is None:
        _graph = Graph(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    return _graph

def get_matcher():
    """懒加载 SemanticNodeMatcher，避免 import 时加载索引"""
    global _matcher
    if _matcher is None:
        _matcher = SemanticNodeMatcher(graph=get_graph(), embeddings=embeddings, index_dir=_NEW_IDX)
        _matcher.load_index()
    return _matcher

# ============================================================================
# SemanticNodeMatcher
# ============================================================================

class SemanticNodeMatcher:
    def __init__(self, graph, embeddings,index_dir = "./embedding_index"):
        self.graph = graph
        self.embeddings = embeddings
        self.embedding_matrix = None
        self.index_dir = index_dir
        # (N, dim)
        self.id_to_info = {}          # idx -> {name, label, node_id, labels_full}
        self.name_to_idx = {}         # name -> idx (可选，用于去重)
        self.dim = None
        self.is_built = False
        # 创建目录
        os.makedirs(self.index_dir, exist_ok=True)

    def _get_file_paths(self):
        """返回需要检查的文件路径"""
        return {
            "matrix": os.path.join(self.index_dir, "matrix.npy"),
            "metadata": os.path.join(self.index_dir, "metadata.json")
        }

    def _index_exists(self):
        """检查索引文件是否已存在"""
        paths = self._get_file_paths()
        return all(os.path.exists(p) for p in paths.values())

    def load_index(self):
        """从本地加载索引"""
        if not self._index_exists():
            raise FileNotFoundError(f"索引文件不存在，请先构建！检查路径：{self.index_dir}")

        print(f"正在加载索引：{self.index_dir}")
        paths = self._get_file_paths()

        self.embedding_matrix = np.load(paths["matrix"])
        with open(paths["metadata"], 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        self.id_to_info = {item["index"]: item for item in metadata}
        self.name_to_idx = {item["name"]: item["index"] for item in metadata}
        self.dim = self.embedding_matrix.shape[1] if self.embedding_matrix.ndim == 2 else \
        self.embedding_matrix.shape[0]
        self.is_built = True

        print(f"加载成功！共 {len(metadata)} 个节点")
        return self

    def find_best_match(self, query_text: str, top_k: int = 1, similarity_threshold: float = 0.2, label: str = None):
        """
        语义匹配：返回最相似的节点信息。

        Args:
            query_text: 查询文本
            top_k: 返回前 k 个匹配
            similarity_threshold: 相似度阈值
            label: 可选，要求 matched_label 必须等于该值

        Returns:
            匹配的节点列表，按相似度降序排列，优先返回标签匹配的结果。
            如果 label 不为 None，则只返回标签匹配的结果。
        """
        if not self.is_built:
            raise RuntimeError("索引未构建，请先调用 build_index()")

        # 编码输入文本
        try:
            query_vec = np.array(self.embeddings.embed_query(query_text), dtype=np.float16).reshape(1, -1)
        except Exception as e:
            print(f"编码失败: {e}")
            return []

        # 批量计算余弦相似度
        similarities = cosine_similarity(query_vec, self.embedding_matrix)[0]  # (N,)

        # 按相似度从高到低排序所有索引
        sorted_indices = np.argsort(similarities)[::-1]

        matches = []
        for idx in sorted_indices:
            sim = similarities[idx]

            # 低于阈值，停止
            if sim < similarity_threshold:
                break

            info = self.id_to_info[idx]
            matched_label = info["label"]

            # 如果指定了 label：字符串则精确匹配，列表/集合则成员检查
            if label is not None:
                if isinstance(label, (list, set, tuple)):
                    if matched_label not in label:
                        continue
                elif matched_label != label:
                    continue

            # 否则，添加匹配结果
            matches.append({
                "input_text": query_text,
                "matched_name": info["name"],
                "matched_label": matched_label,
                "node_id": info["index"],
                "similarity": float(sim)
            })

            # 达到 top_k 后停止
            if len(matches) >= top_k:
                break

        return matches


# ============================================================
# （图谱资源映射与 configure_dataset 见文件顶部）
# ============================================================



def parse_response(response_text):
    """
    解析响应文本，提取 entity 和 label 并组成字典，最后返回字典列表。

    :param response_text: 输入的原始响应文本
    :return: 包含多个 {"entity": "...", "label": "..."} 的列表
    """
    # Step 1: 去掉所有的 {} 和 []
    cleaned_data = re.sub(r'[{$$}]', '', response_text)

    # Step 2: 将清理后的数据按行分割并去除多余的空格
    lines = [line.strip() for line in cleaned_data.splitlines() if line.strip()]

    # Step 3: 初始化变量和结果列表
    entities_list = []
    current_dict = {}

    for line in lines:
        # 检查是否包含 entity、label、negation
        if 'entity' in line:
            current_dict['entity'] = line.split(':')[-1].strip().strip('"').split('"')[0]
        if 'label' in line:
            current_dict['label'] = line.split(':')[-1].strip().strip('"').split('"')[0]
        if 'negation' in line:
            raw = line.split(':')[-1].strip().strip('"').split('"')[0].lower()
            current_dict['negation'] = raw == 'true'

        # 如果同时有 entity 和 label，就添加进列表，并重置 current_dict
        if 'entity' in current_dict and 'label' in current_dict:
            current_dict.setdefault('negation', False)  # 默认不否定
            entities_list.append(current_dict)
            current_dict = {}  # 清空当前 dict，准备下一个实体对

    # ✅ 遍历完成后统一 return
    return entities_list


def get_top_target_nodes(merged_list):
    """
    找出 merged_list 中 relationship-score 最大的所有项（可能有并列），
    并提取它们的 target_node name（即疾病名称）。

    :param merged_list: 合并后的三元组列表，格式为：
                        [(sources_set, score, disease_name, disease_label), ...]
    :return: 包含所有 top 项对应 target_node name 的列表
    """
    if not merged_list:
        return []

    # 找到最大 score
    max_score = max(item[1] for item in merged_list)

    # 筛选出所有等于 max_score 的项，并提取 disease_name
    top_diseases = [item[2] for item in merged_list if item[1] == max_score]

    return top_diseases


def get_top_target_nodes_max5(merged_list, top_n=5):
    """
    找出 merged_list 中 relationship-score 前 top_n 的所有项（包含并列），
    并返回只包含 disease_name 的列表。

    :param merged_list: 合并后的三元组列表，格式为：
                        [(sources_set, score, disease_name, disease_label), ...]
    :param top_n: 取前几名（默认 5）
    :return: 包含所有符合条件的 disease_name 的列表
    """
    if not merged_list:
        return []

    # 按 score 降序排序
    sorted_list = sorted(merged_list, key=lambda x: x[1], reverse=True)

    # 获取第 top_n 名的分数（可能有并列）
    if len(sorted_list) <= top_n:
        cutoff_score = sorted_list[-1][1]  # 不足 top_n，就取最小的那个分界线
    else:
        cutoff_score = sorted_list[top_n - 1][1]

    # 筛选出所有 score >= cutoff_score 的项（即前 top_n 或更多并列项）
    # 提取其中的 disease_name
    top_disease_names = [item[2] for item in sorted_list if item[1] >= cutoff_score]

    return top_disease_names




# 新图谱 GIAQ 核心函数
# ============================================================================

def resolve_to_norm(matched_name):
    """
    Variant(原始描述) → Norm(精确描述) 映射。
    若 matched_name 是原始描述节点，沿 MAPS_TO 找到对应精确描述节点。

    Returns:
        norm_name (str) 或 None
    """
    cypher = """
    MATCH (v:原始描述 {name: $name})-[r:MAPS_TO]-(n:精确描述)
    RETURN n.name AS name
    """
    try:
        result = get_graph().run(cypher, {"name": matched_name}).data()
        return result[0]['name'] if result else None
    except Exception as e:
        print(f"  [resolve_to_norm] {matched_name}: {e}")
        return None


def get_top_treatments(candidate_diseases, matched_norms, top_k=5):
    """
    决策阶段：从候选疾病 + 已匹配精确描述出发，
    沿 INVOLVES_TREATMENT 汇聚治疗建议，取关联度总和最大的 top_k。

    Args:
        candidate_diseases: [{"disease": name, "score": s, ...}, ...]
        matched_norms:      {norm_name: similarity, ...}
        top_k:              返回数量

    Returns:
        [(treatment_name, aggregated_score), ...]
    """
    treatment_scores = defaultdict(float)

    # ---- 诊断疾病 → 治疗建议 ----
    for d in candidate_diseases[:5]:
        cypher = """
        MATCH (d:诊断疾病 {name: $disease_name})-[r:INVOLVES_TREATMENT]->(t:治疗建议)
        RETURN t.name AS name, r.score AS score
        """
        try:
            results = get_graph().run(cypher, {"disease_name": d["disease"]}).data()
            dw = d.get("score", 1.0)
            for r in results:
                treatment_scores[r["name"]] += float(r["score"]) * dw
        except Exception:
            pass

    # ---- 精确描述 → 治疗建议 ----
    for norm_name, sim in matched_norms.items():
        cypher = """
        MATCH (n:精确描述 {name: $norm_name})-[r:INVOLVES_TREATMENT]->(t:治疗建议)
        RETURN t.name AS name, r.score AS score
        """
        try:
            results = get_graph().run(cypher, {"norm_name": norm_name}).data()
            for r in results:
                treatment_scores[r["name"]] += float(r["score"]) * sim
        except Exception:
            pass

    sorted_treatments = sorted(treatment_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_treatments[:top_k]

def prg_match_entities_v2(entity_list, similarity_threshold=0.6,
                           top_diseases_k=5):
    """
    实体匹配 → 精确描述 → 诊断疾病聚合。

    1. 语义匹配实体 → 精确描述节点
    2. 精确描述 → ASSOCIATED_WITH → 诊断疾病（多实体→同疾病→累加关联度）
    3. 返回关联度最大的 top_diseases_k 个诊断疾病
    4. 格式化诊断记录文本（简化格式）

    Returns:
        matched_norms:    {norm_name: similarity}  已匹配精确描述
        negated_norms:    set                      患者否认的精确描述
        top_diseases:     [(disease_name, score), ...]  Top-K 诊断疾病
        diagnosis_record: str                      格式化诊断记录
    """
    matched_norms = {}       # {norm_name: max_similarity}
    negated_norms = set()
    disease_scores_raw = []  # [(norm_name, score, disease_name), ...]

    # ---- Step 1: 实体语义匹配 → 精确描述 ----
    for item in entity_list:
        entity_name = item['entity']
        is_negated = item.get('negation', False)

        matches = get_matcher().find_best_match(
            entity_name, top_k=1,
            similarity_threshold=similarity_threshold,
            label="精确描述"
        )
        if not matches:
            continue
        match = matches[0]
        norm_name = match['matched_name']
        similarity = match['similarity']

        if is_negated:
            negated_norms.add(norm_name)

        # ---- Step 2: 精确描述 → 诊断疾病 ----
        cypher = """
        MATCH (n:精确描述 {name: $norm_name})-[r:ASSOCIATED_WITH]->(d:诊断疾病)
        RETURN d.name AS disease_name, r.score AS score
        """
        try:
            disease_results = get_graph().run(cypher, {"norm_name": norm_name}).data()
            for dr in disease_results:
                disease_scores_raw.append((
                    norm_name,
                    similarity * float(dr['score']),
                    dr['disease_name'],
                ))
                matched_norms[norm_name] = max(
                    matched_norms.get(norm_name, 0),
                    similarity
                )
        except Exception as e:
            print(f"  [prg_match_v2] {entity_name} -> {norm_name}: {e}")
            continue

    # ---- Step 3: 按诊断疾病聚合（多实体→同疾病→累加关联度）----
    disease_dict = defaultdict(lambda: {"score": 0.0, "norms": set(), "negated_norms": set()})
    for norm_name, score, disease_name in disease_scores_raw:
        disease_dict[disease_name]["score"] += score
        if norm_name in negated_norms:
            disease_dict[disease_name]["negated_norms"].add(norm_name)
        else:
            disease_dict[disease_name]["norms"].add(norm_name)

    sorted_diseases = sorted(
        disease_dict.items(), key=lambda x: x[1]["score"], reverse=True
    )
    top_diseases = [(dname, info["score"]) for dname, info in sorted_diseases[:top_diseases_k]]

    # ---- Step 4: 从 Top 疾病反查缺失特征，按"最有可能出现"（确定特征）排序作为建议方向 ----
    # 患者信息有限，优先问关联度最高（最典型、最可能被确认/排除）的症状，让患者确认
    matched_list = list(matched_norms.keys())
    feature_score = {}                # feature -> 跨 top 疾病的最高关联 score
    for dname, _ in top_diseases[:5]:
        try:
            query = """
            MATCH (d:诊断疾病 {name: $dname})<-[r:ASSOCIATED_WITH]-(e:精确描述)
            WHERE NOT e.name IN $matched
            RETURN e.name as feature, r.score as score
            ORDER BY r.score DESC
            """
            result = get_graph().run(query, dname=dname, matched=matched_list).data()
            for row in result:
                feat = row['feature']
                feature_score[feat] = max(feature_score.get(feat, 0.0), float(row['score']))
        except Exception:
            continue

    # 确定特征：按关联度（最有可能出现）降序推荐
    suggested_features = sorted(feature_score.keys(), key=lambda f: -feature_score[f])

    return matched_norms, negated_norms, top_diseases, matched_list, suggested_features[:8]


def format_kg_decide(matched_list, treatment_str, top_diseases=None):
    """将KG检索结果整合为一段自然文字，用于最终选项决策（症状 + 治疗 + 关联疾病）。"""
    if not matched_list:
        return ""
    symptoms = "、".join(matched_list)
    disease_part = ""
    if top_diseases:
        d_names = "、".join(f"{dname}" for dname, _ in top_diseases[:5])
        disease_part = f"考虑以下关联疾病：{d_names}，"
    if treatment_str and treatment_str != "无":
        return (
            f"参考信息：根据患者的表现（{symptoms}），"
            f"{disease_part}"
            f"治疗上可参考：{treatment_str}。"
            f"以上仅供参考，请结合对话实际、独立判断。"
        )
    else:
        return (
            f"参考信息：根据患者的表现（{symptoms}），"
            f"{disease_part}"
            f"暂未找到明确的治疗参考。"
            f"请结合对话实际、独立判断。"
        )


def build_kg_question_hints(top_diseases, matched_list, top_n=5):
    """从 Top 候选疾病反查可用于"提问具体化"的图参考信息（不再只返回症状）。

    返回 dict（不包含治疗方向，治疗方向只在最终决策阶段注入）：
    - full_text: 总览文本（候选疾病 + 各类别特征）
    - symptom_examples / exam_examples / med_examples / history_examples / life_examples:
      各类别前 3 个特征（顿号分隔），用于模板中对应问诊方向的示例填充
    """
    empty = {
        "full_text": "",
        "symptom_examples": "",
        "exam_examples": "",
        "med_examples": "",
        "history_examples": "",
        "life_examples": "",
    }
    if not top_diseases:
        return empty

    disease_names = [dname for dname, _ in top_diseases[:top_n]]

    label_buckets = {
        "辅助检测情况": defaultdict(float),
        "历史用药情况": defaultdict(float),
        "既往史": defaultdict(float),
        "生活情况": defaultdict(float),
    }
    symptom_bucket = defaultdict(float)

    matched_set = set(matched_list)

    for dname, _ in top_diseases[:top_n]:
        cypher_feat = """
        MATCH (d:诊断疾病 {name: $dname})<-[r:ASSOCIATED_WITH]-(e:精确描述)
        WHERE NOT e.name IN $matched
        RETURN e.name AS feature, labels(e) AS labels, r.score AS score
        """
        try:
            rows = get_graph().run(cypher_feat, dname=dname, matched=list(matched_set)).data()
            for row in rows:
                feat = row["feature"]
                lbls = set(row.get("labels") or [])
                score = float(row["score"])
                placed = False
                for biz in ("辅助检测情况", "历史用药情况", "既往史", "生活情况"):
                    if biz in lbls:
                        label_buckets[biz][feat] = max(label_buckets[biz].get(feat, 0.0), score)
                        placed = True
                        break
                if not placed:
                    symptom_bucket[feat] = max(symptom_bucket.get(feat, 0.0), score)
        except Exception:
            pass

    symptom_examples = "、".join(sorted(symptom_bucket, key=lambda k: -symptom_bucket[k])[:3])
    exam_examples = "、".join(sorted(label_buckets["辅助检测情况"], key=lambda k: -label_buckets["辅助检测情况"][k])[:3])
    med_examples = "、".join(sorted(label_buckets["历史用药情况"], key=lambda k: -label_buckets["历史用药情况"][k])[:3])
    history_examples = "、".join(sorted(label_buckets["既往史"], key=lambda k: -label_buckets["既往史"][k])[:3])
    life_examples = "、".join(sorted(label_buckets["生活情况"], key=lambda k: -label_buckets["生活情况"][k])[:3])

    parts = [f"考虑以下关联疾病：{'、'.join(disease_names)}"]
    if symptom_examples:
        parts.append(f"可确认的症状：{symptom_examples}")
    if exam_examples:
        parts.append(f"可确认的辅助检测情况：{exam_examples}")
    if med_examples:
        parts.append(f"可确认的历史用药情况：{med_examples}")
    if history_examples:
        parts.append(f"可确认的既往史：{history_examples}")
    if life_examples:
        parts.append(f"可确认的生活情况：{life_examples}")

    return {
        "full_text": "；".join(parts) + "。",
        "symptom_examples": symptom_examples,
        "exam_examples": exam_examples,
        "med_examples": med_examples,
        "history_examples": history_examples,
        "life_examples": life_examples,
    }




# ============================================================================
# 动态候选问题系统
# ============================================================================

def generate_candidate_questions(conv_log, question_directions, asked_directions=None,
                                  num_candidates=5, patient_info=None, kg_hints=None, **kwargs):
    """生成开放式候选提问；若提供图参考（kg_hints）则用"先开放、再具体"模板。

    Args:
        conv_log: 当前对话记录文本
        question_directions: 医生问诊方向清单
        asked_directions: 已提问方向集合（用于去重提示）
        num_candidates: 目标候选数
        patient_info: 患者原始主诉（patient_state["initial_info"]）
        kg_hints: 图参考信息（dict 或 str；由 build_kg_question_hints 生成，非空时启用"先开放再具体"）

    Returns:
        (filtered_candidates, num_tokens, True)
    """
    conv_log_text = conv_log if conv_log else "（首轮，尚无对话记录）"
    patient_info_text = patient_info or ""
    if isinstance(kg_hints, dict):
        kg_hints_text = kg_hints.get("full_text") or ""
        kg_examples = kg_hints
    else:
        kg_hints_text = kg_hints or ""
        kg_examples = {}

    if kg_hints_text:
        template = prompts.expert_system["candidate_question_open_kg"]
        fmt_kwargs = dict(
            conv_log=conv_log_text,
            complaint=patient_info_text,
            question_directions=question_directions,
            kg_hints=kg_hints_text,
            symptom_examples=kg_examples.get("symptom_examples", ""),
            exam_examples=kg_examples.get("exam_examples", ""),
            med_examples=kg_examples.get("med_examples", ""),
            history_examples=kg_examples.get("history_examples", ""),
            life_examples=kg_examples.get("life_examples", ""),
            num_candidates=num_candidates,
        )
    else:
        template = prompts.expert_system["candidate_question_open"]
        fmt_kwargs = dict(
            conv_log=conv_log_text,
            complaint=patient_info_text,
            question_directions=question_directions,
            num_candidates=num_candidates,
        )

    prompt = template.format(**fmt_kwargs)
    if asked_directions:
        prompt += f"\n\n注意：以下方向已经问过，请优先选择其他方向，避免重复：{'、'.join(sorted(asked_directions))}"
    messages = [{"role": "user", "content": prompt}]
    response_text, _, num_tokens = get_response(messages, **kwargs)
    raw_candidates = _parse_candidate_json(response_text)

    seen_q = set()
    filtered = []
    for c in raw_candidates:
        q = (c.get("question", "") or "").strip()
        if q and q not in seen_q:
            seen_q.add(q)
            filtered.append(c)

    if len(filtered) < num_candidates:
        more_needed = num_candidates - len(filtered)
        retry_fmt = dict(fmt_kwargs)
        retry_fmt["num_candidates"] = more_needed
        retry_prompt = template.format(**retry_fmt)
        if asked_directions:
            retry_prompt += f"\n\n注意：以下方向已经问过，请优先选择其他方向，避免重复：{'、'.join(sorted(asked_directions))}"
        retry_prompt += f"\n\n注意：以下问题已经生成过，请绝对不要重复：{', '.join(seen_q)}"
        messages2 = [{"role": "user", "content": retry_prompt}]
        response_text2, _, tokens2 = get_response(messages2, **kwargs)
        num_tokens["input_tokens"] += tokens2.get("input_tokens", 0)
        num_tokens["output_tokens"] += tokens2.get("output_tokens", 0)
        more = _parse_candidate_json(response_text2)
        for c in more:
            q = (c.get("question", "") or "").strip()
            if q and q not in seen_q and len(filtered) < num_candidates:
                seen_q.add(q)
                filtered.append(c)

    return filtered[:num_candidates], num_tokens, True


def generate_candidate_questions_nodir(conv_log, num_candidates=5, patient_info=None, **kwargs):
    """生成完全开放式的候选提问（无问诊方向参考、无图参考）。

    Args:
        conv_log: 当前对话记录文本
        num_candidates: 目标候选数
        patient_info: 患者原始主诉（patient_state["initial_info"]）

    Returns:
        (filtered_candidates, num_tokens, True)
    """
    conv_log_text = conv_log if conv_log else "（首轮，尚无对话记录）"
    patient_info_text = patient_info or ""

    template = prompts.expert_system["candidate_question_open_nodir"]
    fmt_kwargs = dict(
        conv_log=conv_log_text,
        complaint=patient_info_text,
        num_candidates=num_candidates,
    )

    prompt = template.format(**fmt_kwargs)
    messages = [{"role": "user", "content": prompt}]
    response_text, _, num_tokens = get_response(messages, **kwargs)
    raw_candidates = _parse_candidate_json_nodir(response_text)

    seen_q = set()
    filtered = []
    for c in raw_candidates:
        q = (c.get("question", "") or "").strip()
        if q and q not in seen_q:
            seen_q.add(q)
            filtered.append(c)

    if len(filtered) < num_candidates:
        more_needed = num_candidates - len(filtered)
        retry_fmt = dict(fmt_kwargs)
        retry_fmt["num_candidates"] = more_needed
        retry_prompt = template.format(**retry_fmt)
        retry_prompt += f"\n\n注意：以下问题已经生成过，请绝对不要重复：{', '.join(seen_q)}"
        messages2 = [{"role": "user", "content": retry_prompt}]
        response_text2, _, tokens2 = get_response(messages2, **kwargs)
        num_tokens["input_tokens"] += tokens2.get("input_tokens", 0)
        num_tokens["output_tokens"] += tokens2.get("output_tokens", 0)
        more = _parse_candidate_json_nodir(response_text2)
        for c in more:
            q = (c.get("question", "") or "").strip()
            if q and q not in seen_q and len(filtered) < num_candidates:
                seen_q.add(q)
                filtered.append(c)

    return filtered[:num_candidates], num_tokens, True


def _norm_direction_category(direction_str):
    """将LLM返回的 direction 字段归一化为标准方向编号（10类）。

    支持格式：
      "一"   → "一、主诉"
      "十"   → "十、人口学信息"
      无法识别 → None
    """
    import re
    d = str(direction_str).strip()
    mapping = {
        "一": "一、主诉", "1": "一、主诉",
        "二": "二、核心症状", "2": "二、核心症状",
        "三": "三、症状（现病史特征）", "3": "三、症状（现病史特征）",
        "四": "四、伴随症状", "4": "四、伴随症状",
        "五": "五、检查/检验情况", "5": "五、检查/检验情况",
        "六": "六、用药情况", "6": "六、用药情况",
        "七": "七、既往病史", "7": "七、既往病史",
        "八": "八、生活习惯", "8": "八、生活习惯",
        "九": "九、职业与旅居史", "9": "九、职业与旅居史",
        "十": "十、人口学信息", "10": "十、人口学信息",
    }
    # 精确匹配
    if d in mapping:
        return mapping[d]
    # 中文数字开头（如"四、伴随症状"）
    m = re.match(r'([一二三四五六七八九十]+)', d)
    if m and m.group(1) in mapping:
        return mapping[m.group(1)]
    # 阿拉伯数字开头（如"9"、"10、..."）
    m2 = re.match(r'(\d+)', d)
    if m2 and m2.group(1) in mapping:
        return mapping[m2.group(1)]
    return None


def select_best_question(candidates, conv_log, **kwargs):
    """从候选问题池中选出当前最优问题（不依赖KG）。

    Args:
        candidates: 候选问题列表 [{"direction": ..., "question": ...}]
        conv_log: 当前对话记录

    Returns:
        (dict, num_tokens)
        dict: {"selected_index": int, "reason": str}
    """
    lines = []
    for i, c in enumerate(candidates):
        direction = str(c.get("direction") or "").strip()
        if direction and direction != "其他":
            lines.append(f"{i+1}. [{direction}] {c['question']}")
        else:
            lines.append(f"{i+1}. {c['question']}")
    candidates_text = "\n".join(lines)

    prompt = prompts.expert_system["select_best_question"].format(
        conv_log=conv_log,
        candidates_text=candidates_text,
    )
    messages = [{"role": "user", "content": prompt}]
    response_text, _, num_tokens = get_response(messages, **kwargs)
    result = _parse_select_json(response_text)
    return result, num_tokens


def select_best_question_nodir(candidates, conv_log, **kwargs):
    """从候选问题池中选出当前最优问题（完全开放式，无方向）。"""
    candidates_text = "\n".join(
        [f"{i+1}. {c['question']}" for i, c in enumerate(candidates)]
    )
    prompt = prompts.expert_system["select_best_question_nodir"].format(
        conv_log=conv_log,
        candidates_text=candidates_text,
    )
    messages = [{"role": "user", "content": prompt}]
    response_text, _, num_tokens = get_response(messages, **kwargs)
    result = _parse_select_json(response_text)
    return result, num_tokens


def has_effective_info(patient_answer, new_entity_count, new_matched_count,
                       prev_answers=None, similarity_threshold=0.85):
    """判断患者回答是否提供了有效信息（论文准则：新实体 OR 相似度<阈值）。

    Args:
        patient_answer: 当前轮患者回答文本
        new_entity_count: 新匹配实体数量，>0 视为提供了新信息
        new_matched_count: 新匹配的KG节点数量（保留兼容，不参与判定）
        prev_answers: 历史回答文本列表（用于重复检测）
        similarity_threshold: 回答语义相似度阈值，低于视为提供了新信息

    Returns:
        bool: 是否有有效信息（含新实体，或与所有历史回答相似度均低于阈值）
    """
    # 0. 拒答清单：命中则直接视为重复/无效，不再进行后续判断
    invalid_patterns = [
        "我不知道", "我不确定", "患者无法回答", "无法回答此问题",
        "The patient cannot answer", "I don't know",
    ]
    if any(p in patient_answer for p in invalid_patterns):
        return False

    # 1. 回答包含新实体 => 有效信息
    if new_entity_count is not None and new_entity_count > 0:
        return True

    # 2. 无新实体时，检查是否与历史回答高度重复（语义相似度 >= threshold 视为重复）
    if prev_answers and len(prev_answers) >= 1:
        try:
            cur_emb = np.array(embeddings.embed_query(patient_answer)).reshape(1, -1)
            for prev_a in prev_answers:
                if not prev_a:
                    continue
                prev_emb = np.array(embeddings.embed_query(prev_a)).reshape(1, -1)
                sim = cosine_similarity(cur_emb, prev_emb)[0][0]
                if sim >= similarity_threshold:
                    return False
        except Exception:
            pass  # embedding 失败时不做重复检测，往下走

    # 3. 无新实体但与历史回答均不重复 => 视为有效
    return True


def _parse_candidate_json(response_text):
    """解析LLM返回的候选问题JSON，兼容多种格式。"""
    import re
    # 尝试1: 标准 JSON {"candidates": [...]}
    try:
        data = json.loads(response_text)
        if isinstance(data, list):
            # 直接是列表
            candidates = []
            for item in data:
                d = (item.get("direction") or item.get("方向") or item.get("category") or "其他")
                q = (item.get("question") or item.get("问题") or item.get("q") or "")
                if q:
                    candidates.append({"direction": d, "question": q})
            if candidates:
                return candidates
        elif isinstance(data, dict):
            cands = data.get("candidates") or data.get("候选问题") or data.get("questions") or []
            if isinstance(cands, list) and cands:
                result = []
                for item in cands:
                    d = (item.get("direction") or item.get("方向") or item.get("category") or "其他")
                    q = (item.get("question") or item.get("问题") or item.get("q") or "")
                    if q:
                        result.append({"direction": d, "question": q})
                if result:
                    return result
    except (json.JSONDecodeError, ValueError, AttributeError):
        pass

    # 尝试2: 正则提取 "direction": "xxx", "question": "yyy"
    pattern = r'"direction"\s*:\s*"([^"]+)"\s*,\s*"question"\s*:\s*"([^"]+)"'
    matches = re.findall(pattern, response_text, re.DOTALL)
    if matches:
        return [{"direction": d.strip(), "question": q.strip()} for d, q in matches]

    # 尝试3: 宽松正则，提取任意 "xxx" 键值对后面紧跟 "yyy"
    # 匹配 [数字]. 或 - 开头后面跟的问题文本
    pattern2 = r'"question"\s*:\s*"([^"]+)"'
    questions = re.findall(pattern2, response_text, re.DOTALL)
    if questions:
        return [{"direction": "其他", "question": q.strip()} for q in questions]

    # 兜底: 返回空列表
    return []


def _parse_candidate_json_nodir(response_text):
    """解析完全开放式候选问题JSON，仅返回 question 列表（无 direction 字段）。"""
    import re
    try:
        data = json.loads(response_text)
        items = []
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            items = data.get("candidates") or data.get("候选问题") or data.get("questions") or []
        result = []
        for item in items:
            q = (item.get("question") or item.get("问题") or item.get("q") or "").strip()
            if q:
                result.append({"question": q})
        if result:
            return result
    except (json.JSONDecodeError, ValueError, AttributeError):
        pass

    pattern = r'"question"\s*:\s*"([^"]+)"'
    questions = re.findall(pattern, response_text, re.DOTALL)
    if questions:
        return [{"question": q.strip()} for q in questions]
    return []


def _parse_select_json(response_text):
    """解析选择结果JSON。

    兜底说明：
    1) 模型有时在 reason 字段内直接使用中文引号（“”），导致 json.loads 报错，
       这里先把字符串内部的“”替换为转义引号后重试。
    2) 模型可能返回 null / list 等结构，此时 data.get() 或 int() 会抛
       TypeError / AttributeError（原实现只捕获 JSONDecodeError、ValueError，
       会导致进程直接退出，即 NF4 量化下的中断）。这里统一兜底为序号 1。
    """
    try:
        data = json.loads(response_text)
        return {
            "selected_index": int(data.get("selected_index", 1)),
            "reason": data.get("reason", "")
        }
    except (json.JSONDecodeError, ValueError):
        pass
    except Exception:
        # non-dict / null / list 等结构性问题，直接回退，不中断进程
        return {"selected_index": 1, "reason": "fallback"}

    # 中文引号导致的解析失败：替换后重试
    try:
        fixed = response_text.replace("“", '\\"').replace("”", '\\"')
        data = json.loads(fixed)
        return {
            "selected_index": int(data.get("selected_index", 1)),
            "reason": data.get("reason", "")
        }
    except Exception:
        pass

    # 最后再尝试从原文中提取 selected_index 数值
    try:
        m = re.search(r"selected_index\s*\"?\s*[:：]\s*(\d+)", response_text)
        if m:
            return {"selected_index": max(1, int(m.group(1))), "reason": "fallback"}
    except Exception:
        pass

    # 默认选第一个
    return {"selected_index": 1, "reason": "fallback"}


# ============================================================================
# CandidateExpert 核心管线
# ============================================================================

# 候选池相关状态（per-expert-instance，不全局）
# 注意：expert.py 的薄壳负责维护 self.candidate_pool / self.asked_directions


def _make_final_choice(expert, patient_info, conv_log, matched_norms, negated_norms,
                       top_diseases, matched_list, kg_enabled, num_tokens, **kwargs):
    """信心足够或池空时，做出最终选项选择。"""
    # 从 kwargs 中移除可能与 expert_response_choice 签名冲突的参数
    kwargs.pop("options_dict", None)
    kwargs.pop("patient_state", None)
    options_text = (f'A: {expert.options["A"]}, B: {expert.options["B"]}, '
                    f'C: {expert.options["C"]}, D: {expert.options["D"]}')

    treatment_str = ""
    if top_diseases:
        affirmed_norms = {k: v for k, v in matched_norms.items() if k not in negated_norms}
        differential_info = [{"disease": dname, "score": score} for dname, score in top_diseases]
        top_treatments = get_top_treatments(differential_info, affirmed_norms, top_k=5)
        treatment_str = "、".join([t[0] for t in top_treatments]) if top_treatments else ""

    if kg_enabled:
        kg_decide_text = format_kg_decide(matched_list, treatment_str, top_diseases)
        prompt_answer = prompts.expert_system["curr_template_PRG"].format(
            patient_info, kg_decide_text,
            conv_log if conv_log != '' else 'None',
            expert.inquiry, options_text, prompts.expert_system["answer"],
        )
    else:
        prompt_answer = prompts.expert_system["curr_template"].format(
            patient_info,
            conv_log if conv_log != '' else 'None',
            expert.inquiry, options_text, prompts.expert_system["answer"],
        )
    messages_answer = [
        {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
        {"role": "user", "content": prompt_answer},
    ]
    _, letter_choice, num_answer = expert_basics.expert_response_choice(
        messages_answer, expert.options, **kwargs
    )
    num_tokens["input_tokens"] += num_answer.get("input_tokens", 0)
    num_tokens["output_tokens"] += num_answer.get("output_tokens", 0)
    return letter_choice, num_tokens


def candidate_abstention_decision(expert, patient_state=None,
                                  candidate_pool_state=None, asked_directions_state=None,
                                  abstain_threshold=None, **kwargs):
    """CandidateExpert 核心管线。

    Args:
        expert: CandidateExpert 实例（提供 self.options, self.inquiry 等）
        patient_state: 患者状态字典
        candidate_pool_state: [in/out] 候选池引用 {"pool": [...]} ，会被原地修改
        asked_directions_state: [in/out] 已提问方向引用 {"directions": set()} ，会被原地修改

    Returns:
        response_dict: {"type": "choice"/"question", ...}
    """
    if abstain_threshold is None:
        abstain_threshold = SCALE_THRESHOLD
    import logging
    def _msg_log(msg):
        logger = logging.getLogger("message_logger")
        if logger:
            logger.info(msg)

    # 读取可变状态
    candidate_pool = candidate_pool_state["pool"]
    asked_directions = asked_directions_state["directions"]
    max_pool_size = getattr(expert.args, 'candidate_pool_size', 5) if hasattr(expert, 'args') else 5

    global cumulative_entities, prev_matched_names
    if not patient_state.get("interaction_history", []):
        cumulative_entities = []
        prev_matched_names = set()
        candidate_pool.clear()
        asked_directions.clear()

    patient_info = patient_state["initial_info"]
    conv_log = '\n'.join([
        f"{prompts.expert_system['question_word']}: {qa['question']}\n"
        f"{prompts.expert_system['answer_word']}: {qa['answer']}"
        for qa in patient_state["interaction_history"]
    ])

    is_first_turn = len(patient_state.get("interaction_history", [])) == 0

    _msg_log(f"[CandidateExpert] === Turn {len(patient_state.get('interaction_history', [])) + 1} ===")
    _msg_log(f"[CandidateExpert] Candidate pool size before: {len(candidate_pool)}")
    _msg_log(f"[CandidateExpert] Asked directions so far: {asked_directions}")

    # === Step 1: 实体提取 ===
    if not patient_state.get("interaction_history", []):
        turn_str = patient_info
    else:
        turn_str = patient_state["interaction_history"][-1].get("answer", patient_info)

    prompt_extractor = prompts.expert_system["expert_entities_extractor"].format(turn_str)
    messages_extract = [{"role": "user", "content": prompt_extractor}]
    result = get_response(messages_extract, **kwargs)
    entities_list = parse_response(result[0])

    existing_names = {e['entity'] for e in cumulative_entities}
    new_entity_count = 0
    for ent in entities_list:
        if ent['entity'] not in existing_names:
            cumulative_entities.append(ent)
            existing_names.add(ent['entity'])
            new_entity_count += 1

    _msg_log(f"[CandidateExpert] Entities extracted: {entities_list} | New: {new_entity_count}")

    # === Step 2: KG 检索 ===
    matched_norms, negated_norms, top_diseases, matched_list, _ = \
        prg_match_entities_v2(cumulative_entities, similarity_threshold=ENTITY_MATCH_SIM_THRESHOLD)
    kg_enabled = len(matched_norms) >= KG_TRIGGER_THRESHOLD

    # 本轮新匹配实体数 = 当前匹配实体名集合 - 上一轮匹配实体名集合（用于有效性判定）
    current_matched_names = set(matched_norms.keys())
    new_matched_count = len(current_matched_names - prev_matched_names)
    prev_matched_names = current_matched_names

    _msg_log(f"[CandidateExpert] KG enabled: {kg_enabled} | Matched norms: {len(matched_norms)} | New matched: {new_matched_count} | Top diseases: {top_diseases}")

    kg_hints_data = build_kg_question_hints(top_diseases, matched_list) if kg_enabled else {}

    # === Step 3: 候选问题生成 token 累计 ===
    question_tokens = {"input_tokens": 0, "output_tokens": 0}

    # === Step 4: 判断患者回答是否有效 ===
    last_answer = ""
    prev_answers = []
    if patient_state.get("interaction_history"):
        last_answer = patient_state["interaction_history"][-1].get("answer", "")
        if len(patient_state["interaction_history"]) > 1:
            prev_answers = [qa.get("answer", "") for qa in patient_state["interaction_history"][:-1]]

    info_effective = False
    if is_first_turn:
        info_effective = True
    else:
        info_effective = has_effective_info(
            last_answer, new_matched_count, new_entity_count,
            prev_answers=prev_answers,
            similarity_threshold=INFO_SIM_THRESHOLD
        )

    _msg_log(f"[CandidateExpert] Info effective: {info_effective} | Last answer: {last_answer}")

    # === Step 5: 候选池管理 ===
    need_regenerate = is_first_turn or info_effective

    if need_regenerate:
        excluded_list = list(asked_directions)
        _msg_log(f"[CandidateExpert] Regenerating candidate pool | Excluded directions: {excluded_list}")
        new_pool, gen_tokens, _ = generate_candidate_questions(
            conv_log=conv_log,
            question_directions=prompts.question_directions,
            asked_directions=asked_directions,
            num_candidates=max_pool_size,
            patient_info=patient_info,
            kg_hints=kg_hints_data,
            **kwargs
        )
        candidate_pool.clear()
        candidate_pool.extend(new_pool)
        question_tokens["input_tokens"] += gen_tokens.get("input_tokens", 0)
        question_tokens["output_tokens"] += gen_tokens.get("output_tokens", 0)
        _msg_log(f"[CandidateExpert] New candidate pool ({len(candidate_pool)}): {candidate_pool}")
    else:
        _msg_log(f"[CandidateExpert] Reusing existing pool ({len(candidate_pool)} questions remaining)")

    # === Step 6: 信心评估 ===
    options_text = (f'A: {expert.options["A"]}, B: {expert.options["B"]}, '
                    f'C: {expert.options["C"]}, D: {expert.options["D"]}')
    prompt_key = "scale"
    abstain_task_prompt = prompts.expert_system[prompt_key]
    prompt_abstain = prompts.expert_system["curr_template"].format(
        patient_info,
        conv_log if conv_log != '' else 'None',
        expert.inquiry, options_text, abstain_task_prompt,
    )
    messages = [
        {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
        {"role": "user", "content": prompt_abstain},
    ]
    response_text, conf_score, log_probs, num_tokens = expert_basics.expert_response_scale_score(
        messages, abstain_threshold=abstain_threshold, **kwargs
    )
    num_tokens["input_tokens"] += question_tokens.get("input_tokens", 0)
    num_tokens["output_tokens"] += question_tokens.get("output_tokens", 0)
    abstain_decision = conf_score < abstain_threshold

    _msg_log(f"[CandidateExpert] Confidence: {conf_score} | Abstain: {abstain_decision}")

    # === Step 7: 决策 ===
    if not abstain_decision:
        letter_choice, num_tokens = _make_final_choice(
            expert, patient_info, conv_log, matched_norms, negated_norms,
            top_diseases, matched_list, kg_enabled, num_tokens, **kwargs
        )
        _msg_log(f"[CandidateExpert] Confident, final choice: {letter_choice}")
        return {
            "type": "choice",
            "letter_choice": letter_choice,
            "confidence": conf_score,
            "usage": num_tokens,
            "diagnosis_record": "",
            "top_diseases": top_diseases,
        }

    # === Step 8: 候选池为空 → 直接中止，强制最终决策 ===
    if not candidate_pool:
        _msg_log("[CandidateExpert] Pool empty, forcing final decision")
        letter_choice, num_tokens = _make_final_choice(
            expert, patient_info, conv_log, matched_norms, negated_norms,
            top_diseases, matched_list, kg_enabled, num_tokens, **kwargs
        )
        return {
            "type": "choice",
            "letter_choice": letter_choice,
            "confidence": conf_score,
            "usage": num_tokens,
            "diagnosis_record": "",
            "top_diseases": top_diseases,
            "stop_reason": "candidate_pool_empty",
        }

    # 选最优
    sel_result, sel_tokens = select_best_question(
        candidate_pool, conv_log, **kwargs
    )
    num_tokens["input_tokens"] += sel_tokens.get("input_tokens", 0)
    num_tokens["output_tokens"] += sel_tokens.get("output_tokens", 0)

    idx = max(0, min(sel_result.get("selected_index", 1) - 1, len(candidate_pool) - 1))
    chosen = candidate_pool[idx]
    chosen_question = chosen["question"]
    chosen_direction = chosen.get("direction", "其他")
    chosen_reason = sel_result.get("reason", "")

    # 从候选池中物理删除
    candidate_pool.pop(idx)
    # 记录已提问方向
    norm_dir = _norm_direction_category(chosen_direction)
    if norm_dir:
        asked_directions.add(norm_dir)
    _msg_log(f"[CandidateExpert] Selected: [{chosen_direction}] {chosen_question} | Reason: {chosen_reason}")
    _msg_log(f"[CandidateExpert] Pool remaining: {len(candidate_pool)}")

    # 每轮都做中间选择（不只在最终置信时选择）
    intermediate_choice, num_tokens = _make_final_choice(
        expert, patient_info, conv_log, matched_norms, negated_norms,
        top_diseases, matched_list, kg_enabled, num_tokens, **kwargs
    )
    _msg_log(f"[CandidateExpert] Intermediate choice this turn: {intermediate_choice}")

    return {
        "type": "question",
        "question": chosen_question,
        "letter_choice": intermediate_choice,
        "confidence": conf_score,
        "usage": num_tokens,
        "diagnosis_record": "",
        "top_diseases": top_diseases,
        "candidate_pool_remaining": len(candidate_pool),
    }

def ascandidate_abstention_decision(patient_state, rationale_generation, inquiry,
                                    options_dict, abstain_threshold, **kwargs):
    """消融管线：Scale 的提问/信心 + Candidate 决策。

    决策阶段：KG 启用时使用 curr_template_PRG 注入辅助推理；KG 未启用时
    与 Scale 完全一致（curr_template），不出现空的辅助推理槽位。
    """
    if not abstain_threshold:
        abstain_threshold = SCALE_THRESHOLD

    import logging

    def _msg_log(msg):
        logger = logging.getLogger("message_logger")
        if logger:
            logger.info(msg)

    # ---------- Step 1: 实体提取 + KG 匹配（与 CandidateExpert 完全一致） ----------
    global cumulative_entities
    if not patient_state.get("interaction_history", []):
        cumulative_entities = []

    patient_info = patient_state["initial_info"]
    conv_log = '\n'.join([
        f"{prompts.expert_system['question_word']}: {qa['question']}\n"
        f"{prompts.expert_system['answer_word']}: {qa['answer']}"
        for qa in patient_state["interaction_history"]
    ])

    # 实体提取
    if not patient_state.get("interaction_history", []):
        turn_str = patient_info
    else:
        turn_str = patient_state["interaction_history"][-1].get("answer", patient_info)

    prompt_extractor = prompts.expert_system["expert_entities_extractor"].format(turn_str)
    messages_extract = [{"role": "user", "content": prompt_extractor}]
    result = get_response(messages_extract, **kwargs)
    entities_list = parse_response(result[0])

    existing_names = {e['entity'] for e in cumulative_entities}
    for ent in entities_list:
        if ent['entity'] not in existing_names:
            cumulative_entities.append(ent)
            existing_names.add(ent['entity'])

    _msg_log(f"[ASCandidateExpert] Entities: {entities_list} | Cumulative: {len(cumulative_entities)}")

    # KG 检索
    matched_norms, negated_norms, top_diseases, matched_list, _ = \
        prg_match_entities_v2(cumulative_entities, similarity_threshold=ENTITY_MATCH_SIM_THRESHOLD)
    kg_enabled = len(matched_norms) >= KG_TRIGGER_THRESHOLD

    _msg_log(f"[ASCandidateExpert] KG enabled: {kg_enabled} | Matched norms: {len(matched_norms)} | Top diseases: {top_diseases}")

    # ---------- Step 2: Scale 信心评估（与 ScaleExpert 完全一致） ----------
    scale_result = scale_abstention_decision(
        patient_state=patient_state,
        rationale_generation=rationale_generation,
        inquiry=inquiry,
        options_dict=options_dict,
        abstain_threshold=abstain_threshold,
        **kwargs
    )

    _msg_log(f"[ASCandidateExpert] Scale: abstain={scale_result['abstain']}, confidence={scale_result['confidence']}")

    if scale_result["abstain"]:
        # 保持原样 — 返回 abstain=True，由 Expert.ask_question 处理提问
        return scale_result

    # ---------- Step 3: 不 abstain → 最终决策 ----------
    # 与 CandidateExpert._make_final_choice 保持一致：仅在 KG 启用时走
    # curr_template_PRG 注入辅助推理；KG 未启用时与 Scale 完全一致（curr_template）。
    if not kg_enabled:
        _msg_log(f"[ASCandidateExpert] KG disabled, using Scale choice: {scale_result['letter_choice']}")
        return scale_result

    treatment_str = ""
    if top_diseases:
        affirmed_norms = {k: v for k, v in matched_norms.items() if k not in negated_norms}
        differential_info = [{"disease": dname, "score": score} for dname, score in top_diseases]
        top_treatments = get_top_treatments(differential_info, affirmed_norms, top_k=5)
        treatment_str = "、".join([t[0] for t in top_treatments]) if top_treatments else ""

    kg_decide_text = format_kg_decide(matched_list, treatment_str, top_diseases)

    options_text = (f'A: {options_dict["A"]}, B: {options_dict["B"]}, '
                    f'C: {options_dict["C"]}, D: {options_dict["D"]}')

    prompt_answer = prompts.expert_system["curr_template_PRG"].format(
        patient_info, kg_decide_text,
        conv_log if conv_log != '' else 'None',
        inquiry, options_text, prompts.expert_system["answer"],
    )

    messages_answer = [
        {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
        {"role": "user", "content": prompt_answer},
    ]
    _, letter_choice, num_tokens_kg = expert_basics.expert_response_choice(
        messages_answer, options_dict, **kwargs
    )
    scale_result["usage"]["input_tokens"] += num_tokens_kg.get("input_tokens", 0)
    scale_result["usage"]["output_tokens"] += num_tokens_kg.get("output_tokens", 0)

    _msg_log(f"[ASCandidateExpert] KG-injected choice: {letter_choice} (was Scale: {scale_result['letter_choice']})")

    scale_result["letter_choice"] = letter_choice
    return scale_result

def as2candidate_abstention_decision(expert, patient_state=None,
                                     candidate_pool_state=None,
                                     abstain_threshold=None, **kwargs):
    """消融管线 AS2：只有候选池管理 + 信心阈值，完全开放式提问。

    - 提问阶段完全开放式：无问诊方向参考、无 kg_hints（不做图引导）
    - 不做实体提取、不做 KG 检索
    - 最终决策（信心足够 / 池空）与中间选择均复用 Scale 决策逻辑
      （curr_template 无 KG + expert_response_choice），不做图决策
    """
    if abstain_threshold is None:
        abstain_threshold = SCALE_THRESHOLD
    import logging
    def _msg_log(msg):
        logger = logging.getLogger("message_logger")
        if logger:
            logger.info(msg)

    candidate_pool = candidate_pool_state["pool"]
    max_pool_size = getattr(expert.args, 'candidate_pool_size', 5) if hasattr(expert, 'args') else 5

    if not patient_state.get("interaction_history", []):
        candidate_pool.clear()

    patient_info = patient_state["initial_info"]
    conv_log = '\n'.join([
        f"{prompts.expert_system['question_word']}: {qa['question']}\n"
        f"{prompts.expert_system['answer_word']}: {qa['answer']}"
        for qa in patient_state["interaction_history"]
    ])

    is_first_turn = len(patient_state.get("interaction_history", [])) == 0

    _msg_log(f"[AS2CandidateExpert] === Turn {len(patient_state.get('interaction_history', [])) + 1} ===")
    _msg_log(f"[AS2CandidateExpert] Candidate pool size before: {len(candidate_pool)}")

    # === Step 1: 判断患者回答是否有效（仅两部分） ===
    last_answer = ""
    prev_answers = []
    if patient_state.get("interaction_history"):
        last_answer = patient_state["interaction_history"][-1].get("answer", "")
        if len(patient_state["interaction_history"]) > 1:
            prev_answers = [qa.get("answer", "") for qa in patient_state["interaction_history"][:-1]]

    info_effective = False
    if is_first_turn:
        info_effective = True
    else:
        info_effective = has_effective_info(
            last_answer, 0, 0,
            prev_answers=prev_answers,
            similarity_threshold=INFO_SIM_THRESHOLD
        )  # AS2 无实体提取/KG，固定传 0

    _msg_log(f"[AS2CandidateExpert] Info effective: {info_effective} | Last answer: {last_answer}")

    # === Step 2: 候选池管理（完全开放式，无方向、无图） ===
    need_regenerate = is_first_turn or info_effective
    question_tokens = {"input_tokens": 0, "output_tokens": 0}

    if need_regenerate:
        _msg_log("[AS2CandidateExpert] Regenerating candidate pool")
        new_pool, gen_tokens, _ = generate_candidate_questions_nodir(
            conv_log=conv_log,
            num_candidates=max_pool_size,
            patient_info=patient_info,
            **kwargs
        )
        candidate_pool.clear()
        candidate_pool.extend(new_pool)
        question_tokens["input_tokens"] += gen_tokens.get("input_tokens", 0)
        question_tokens["output_tokens"] += gen_tokens.get("output_tokens", 0)
        _msg_log(f"[AS2CandidateExpert] New candidate pool ({len(candidate_pool)}): {candidate_pool}")
    else:
        _msg_log(f"[AS2CandidateExpert] Reusing existing pool ({len(candidate_pool)} questions remaining)")

    # === Step 3: 信心评估 ===
    options_text = (f'A: {expert.options["A"]}, B: {expert.options["B"]}, '
                    f'C: {expert.options["C"]}, D: {expert.options["D"]}')
    prompt_key = "scale"
    abstain_task_prompt = prompts.expert_system[prompt_key]
    prompt_abstain = prompts.expert_system["curr_template"].format(
        patient_info,
        conv_log if conv_log != '' else 'None',
        expert.inquiry, options_text, abstain_task_prompt,
    )
    messages = [
        {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
        {"role": "user", "content": prompt_abstain},
    ]
    response_text, conf_score, log_probs, num_tokens = expert_basics.expert_response_scale_score(
        messages, abstain_threshold=abstain_threshold, **kwargs
    )
    num_tokens["input_tokens"] += question_tokens.get("input_tokens", 0)
    num_tokens["output_tokens"] += question_tokens.get("output_tokens", 0)
    abstain_decision = conf_score < abstain_threshold

    _msg_log(f"[AS2CandidateExpert] Confidence: {conf_score} | Abstain: {abstain_decision}")

    # 决策：直接复用 Scale 决策逻辑（curr_template 无 KG + expert_response_choice）
    def _final_choice_no_kg(num_tokens):
        prompt_answer = prompts.expert_system["curr_template"].format(
            patient_info,
            conv_log if conv_log != '' else 'None',
            expert.inquiry, options_text, prompts.expert_system["answer"],
        )
        messages_answer = [
            {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
            {"role": "user", "content": prompt_answer},
        ]
        _, letter_choice, num_answer = expert_basics.expert_response_choice(
            messages_answer, expert.options, **kwargs
        )
        num_tokens["input_tokens"] += num_answer.get("input_tokens", 0)
        num_tokens["output_tokens"] += num_answer.get("output_tokens", 0)
        return letter_choice, num_tokens

    # === Step 4: 决策（不注入 KG） ===
    if not abstain_decision:
        letter_choice, num_tokens = _final_choice_no_kg(num_tokens)
        _msg_log(f"[AS2CandidateExpert] Confident, final choice: {letter_choice}")
        return {
            "type": "choice",
            "letter_choice": letter_choice,
            "confidence": conf_score,
            "usage": num_tokens,
            "diagnosis_record": "",
        }

    # === Step 5: 候选池为空 → 直接中止，强制最终决策（不注入 KG） ===
    if not candidate_pool:
        _msg_log("[AS2CandidateExpert] Pool empty, forcing final decision")
        letter_choice, num_tokens = _final_choice_no_kg(num_tokens)
        return {
            "type": "choice",
            "letter_choice": letter_choice,
            "confidence": conf_score,
            "usage": num_tokens,
            "diagnosis_record": "",
            "stop_reason": "candidate_pool_empty",
        }

    # 选最优
    sel_result, sel_tokens = select_best_question_nodir(candidate_pool, conv_log, **kwargs)
    num_tokens["input_tokens"] += sel_tokens.get("input_tokens", 0)
    num_tokens["output_tokens"] += sel_tokens.get("output_tokens", 0)

    idx = max(0, min(sel_result.get("selected_index", 1) - 1, len(candidate_pool) - 1))
    chosen = candidate_pool[idx]
    chosen_question = chosen["question"]
    chosen_reason = sel_result.get("reason", "")

    # 从候选池中物理删除
    candidate_pool.pop(idx)

    _msg_log(f"[AS2CandidateExpert] Selected: {chosen_question} | Reason: {chosen_reason}")
    _msg_log(f"[AS2CandidateExpert] Pool remaining: {len(candidate_pool)}")

    # 每轮都做中间选择（不注入 KG）
    intermediate_choice, num_tokens = _final_choice_no_kg(num_tokens)
    _msg_log(f"[AS2CandidateExpert] Intermediate choice this turn: {intermediate_choice}")

    return {
        "type": "question",
        "question": chosen_question,
        "letter_choice": intermediate_choice,
        "confidence": conf_score,
        "usage": num_tokens,
        "diagnosis_record": "",
        "candidate_pool_remaining": len(candidate_pool),
    }



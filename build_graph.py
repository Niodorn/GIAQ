#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_graph.py — GIAQ 医学知识图谱一键构建入口

流水线（按序）:
  extract   LLM 从医患对话提取三元组（ASSOCIATED_WITH / INVOLVES_TREATMENT）
  normalize BGE 语义聚类（阈值 0.90）统一术语 → 规范术语
  build     聚合三元组 → Neo4j 导入 + 全文索引 + 孤立节点清理
  index     BGE 批量编码 → matrix.npy / metadata.json + 关系表 4 件套
  bizlabels 业务标签导出 → biz_labels.json（Neo4j + merged jsonl 双源合并）

图结构:
  精确描述 ─ASSOCIATED_WITH─→ 诊断疾病
  精确描述 / 诊断疾病 ─INVOLVES_TREATMENT─→ 治疗建议

Neo4j:
  所有阶段默认操作本地构建库（configs/paths.NEO4J_BUILD_*，localhost:7687），
  不触碰远端推理库；如需指定可用 --neo4j-uri/--neo4j-user/--neo4j-password。

产物目录（推理侧 expert_functions_giaq 从这里加载，勿改名）:
  src/Build_GIAQ_Graph/embedding_data_<dataset>_v2/

用法（在项目根目录执行）:
  # 全流程（extract 需要显式给 --input 才会执行，其余阶段自动串联）
  python build_graph.py --dataset MedDG --stage all --input dialogues.jsonl

  # 从已有三元组开始（跳过 LLM 提取；build 默认清空 Neo4j 后导入，--no-clear 可保留旧图）
  python build_graph.py --dataset DialMed --stage build --input output_DialMed_normalized.jsonl
  python build_graph.py --dataset DialMed --stage index
  python build_graph.py --dataset DialMed --stage bizlabels

  # 单独跑某一阶段
  python build_graph.py --dataset MedDG --stage extract --input train.txt
  python build_graph.py --dataset MedDG --stage normalize
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
GRAPH_DIR = os.path.join(SRC, "Build_GIAQ_Graph")
GRAPH_OUTPUTS = os.path.join(SRC, "graph_build", "graph_outputs")
for _p in (ROOT, SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from py2neo import Graph as Neo4jConnection, Node, Relationship

from configs.paths import (
    NEO4J_BUILD_URI, NEO4J_BUILD_USER, NEO4J_BUILD_PASSWORD, BGE_MODEL_PATH,
)
from helper import get_response


# ============================================================================
# 1. 全局配置
# ============================================================================

FEATURE_LABELS = frozenset({
    "症状", "既往史", "生活情况", "历史用药情况", "辅助检测情况"
})
DISEASE_LABEL = "诊断疾病"
TREATMENT_LABEL = "治疗建议"
ALL_LABELS = FEATURE_LABELS | {DISEASE_LABEL, TREATMENT_LABEL}

ENTITY_ROOT_LABEL = "医学实体"

TYPE_TO_KEY_PREFIX = {
    **{lbl: "精确描述" for lbl in FEATURE_LABELS},
    DISEASE_LABEL: "诊断疾病",
    TREATMENT_LABEL: "治疗建议",
}
TYPE_TO_NEO_LABEL = {
    **{lbl: "精确描述" for lbl in FEATURE_LABELS},
    DISEASE_LABEL: "诊断疾病",
    TREATMENT_LABEL: "治疗建议",
}

REL_ASSOCIATED = "ASSOCIATED_WITH"
REL_TREATMENT = "INVOLVES_TREATMENT"

VALID_RELATION_DIRECTIONS = {
    REL_ASSOCIATED: (FEATURE_LABELS, {DISEASE_LABEL}),
    REL_TREATMENT: (FEATURE_LABELS | {DISEASE_LABEL}, {TREATMENT_LABEL}),
}

INDEX_SPECS = [
    (f"Norm{label}Idx", "精确描述", label) for label in FEATURE_LABELS
] + [
    ("DiseaseIdx", "诊断疾病", "诊断疾病"),
    ("TreatmentIdx", "治疗建议", "治疗建议"),
]

# LLM 参数
DEFAULT_MODEL = "deepseek-v4-flash"
DEFAULT_MAX_TOKENS = 3000
DEFAULT_TOP_P = 1.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_RETRY_DELAY = 1.0

# 术语标准化参数
SIMILARITY_THRESHOLD = 0.90
EMBED_BATCH_SIZE = 128

# 离线索引编码批量
INDEX_BATCH_SIZE = 50


# ============================================================================
# 2. 工具函数
# ============================================================================

def extract_json(text: str) -> str:
    """从 LLM 响应文本中提取最外层 JSON 对象。"""
    start = text.find('{')
    end = text.rfind('}')
    if start == -1 or end == -1 or end < start:
        raise ValueError("未找到有效的 JSON 起始或结束符号")
    return text[start:end + 1]


def validate_triple(triple: dict) -> bool:
    """验证单个三元组是否合法（结构 / 标签 / 方向 / score）。"""
    if not isinstance(triple, dict):
        return False
    source = triple.get("source", {})
    target = triple.get("target", {})
    if not isinstance(source, dict) or not isinstance(target, dict):
        return False
    if not source.get("entity") or not target.get("entity"):
        return False

    relation = triple.get("relation", "")
    s_label = source.get("label", "")
    t_label = target.get("label", "")
    if not s_label or not t_label:
        return False
    if s_label not in ALL_LABELS or t_label not in ALL_LABELS:
        return False

    direction = VALID_RELATION_DIRECTIONS.get(relation)
    if direction is None:
        return False
    valid_src, valid_tgt = direction
    if s_label not in valid_src or t_label not in valid_tgt:
        return False

    # 治疗建议永远不能做 source（额外保险）
    if s_label == TREATMENT_LABEL:
        return False

    try:
        score = float(triple.get("relationship-score", 0))
        if not (0 < score <= 1.0):
            return False
    except (TypeError, ValueError):
        return False
    return True


def make_key(name: str, label: str) -> str:
    """生成节点的唯一标识 key（Neo4j 中用于 merge）。"""
    prefix = TYPE_TO_KEY_PREFIX.get(label, "未知")
    return f"{prefix}::{name}::{label}"


def count_jsonl_lines(path: str) -> int:
    """统计 JSONL 文件的有效行数（用于断点续跑）。"""
    if not os.path.exists(path):
        return 0
    count = 0
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                json.loads(line.strip())
                count += 1
            except json.JSONDecodeError:
                break
    return count


def append_jsonl_line(path: str, data: str):
    """追加一行到 JSONL 文件并立刻刷新。"""
    with open(path, 'a', encoding='utf-8') as f:
        f.write(data + '\n')
        f.flush()
        os.fsync(f.fileno())


def extract_dialogue_text(record: dict) -> str:
    """从 MedDG/DialMed 格式的对话记录中提取纯文本，剥离患者/医生前缀。"""
    dialogue = record.get("dialog", record.get("对话", record.get("dialogue", "")))
    if isinstance(dialogue, list):
        lines = []
        for msg in dialogue:
            if isinstance(msg, str):
                msg = msg.replace("患者：", "").replace("医生：", "")
                lines.append(msg)
        return "\n".join(lines)
    return str(dialogue)


# ============================================================================
# 3. 三元组提取
# ============================================================================

SYSTEM_PROMPT = """你是一个专门用于分析医患对话并构建医学知识图谱的高级AI模型。
你的任务是提取实体和它们之间的关系，用于后续帮助大模型进行逐步问诊推理。"""

EXTRACTION_PROMPT = """
分析以下医患对话，提取医学知识图谱三元组。严格按以下要求执行。

## 实体类型

| 标签 | 说明 | 来源 |
|------|------|------|
| 症状 | 患者报告的不适，使用标准医学术语 | 对话中提取 |
| 既往史 | 既往病史、手术史、过敏史等，须完整表述（如"既往有糖尿病史""曾行胆囊切除术"） | 对话中提取 |
| 生活情况 | 饮酒、吸烟、饮食、睡眠、运动等 | 对话中提取 |
| 历史用药情况 | 患者近期用过的药物，须完整表述（如"既往服用奥美拉唑""曾使用莫沙必利"），不要只提取药名 | 对话中提取 |
| 辅助检测情况 | 已做的检查、检验（如"做过腹部CT""查过血常规"） | 对话中提取 |
| 诊断疾病 | 医生明确诊断或高度怀疑的疾病 | 对话中提取 |
| 治疗建议 | 开具的药品或非药物治疗建议 | 对话中提取 |

## 三元组提取规则

提取两类关联三元组，**所有实体名称必须使用标准医学术语**，不要使用患者原始口语表述（如用"腹胀"而非"肚子胀"，用"阵发性腹部绞痛"而非"肚子一阵阵扯着痛"）。

### 1. 特征 → 诊断疾病（relation: ASSOCIATED_WITH）
   {{"source": {{"entity": "阵发性腹部绞痛", "label": "症状"}},
     "target": {{"entity": "功能性消化不良", "label": "诊断疾病"}},
     "relation": "ASSOCIATED_WITH", "relationship-score": 0.85}}
   方向：仅 特征 → 诊断疾病，不允许反向！

### 2. 特征/诊断疾病 → 治疗建议（relation: INVOLVES_TREATMENT）
   {{"source": {{"entity": "腹胀", "label": "症状"}},
     "target": {{"entity": "莫沙必利", "label": "治疗建议"}},
     "relation": "INVOLVES_TREATMENT", "relationship-score": 0.70}}
   {{"source": {{"entity": "胃食管反流", "label": "诊断疾病"}},
     "target": {{"entity": "奥美拉唑", "label": "治疗建议"}},
     "relation": "INVOLVES_TREATMENT", "relationship-score": 0.90}}
   方向：仅 精确描述/诊断疾病 → 治疗建议，治疗建议永远不能做 source！

## 关联度评分规则

| 区间 | 含义 | 示例 |
|------|------|------|
| (0.80-1.00] | 直接明确 | 对话中明确陈述的症状→疾病关联 |
| (0.60-0.80] | 强烈暗示 | 上下文强烈暗示的关联 |
| (0.40-0.60] | 合理推断 | 基于医学常识的合理推断 |
| (0.20-0.40] | 间接关联 | 仅有弱关联 |
| (0.00-0.20] | 背景关联 | 仅存在理论上的可能关联 |

## 重要规则

1. **所有实体名称必须是标准医学术语**，不要输出原始口语表述。
2. 不要编造对话中未提及的内容。
3. 同一对 (source, target, relation) 不要重复提取。
4. 实体名称简洁（2-5个中文词）。
5. 治疗建议包括药品名和非药物建议（如"清淡饮食""定期复查"）。
6. 诊断疾病只使用对话中**明确出现**的疾病名。

## 输出格式

严格JSON，仅包含"triples"字段：

{{
  "triples": [
    {{"source": {{"entity": "腹胀", "label": "症状"}}, "target": {{"entity": "功能性消化不良", "label": "诊断疾病"}}, "relation": "ASSOCIATED_WITH", "relationship-score": 0.85}},
    {{"source": {{"entity": "反酸", "label": "症状"}}, "target": {{"entity": "胃食管反流", "label": "诊断疾病"}}, "relation": "ASSOCIATED_WITH", "relationship-score": 0.80}},
    {{"source": {{"entity": "腹胀", "label": "症状"}}, "target": {{"entity": "莫沙必利", "label": "治疗建议"}}, "relation": "INVOLVES_TREATMENT", "relationship-score": 0.70}},
    {{"source": {{"entity": "胃食管反流", "label": "诊断疾病"}}, "target": {{"entity": "奥美拉唑", "label": "治疗建议"}}, "relation": "INVOLVES_TREATMENT", "relationship-score": 0.90}}
  ]
}}

医患对话：
{turn_str}
"""


def process_single_dialogue(
    record_raw: str,
    model_name: str = DEFAULT_MODEL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    top_p: float = DEFAULT_TOP_P,
    temperature: float = DEFAULT_TEMPERATURE,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> str:
    try:
        record = json.loads(record_raw)
        turn_str = extract_dialogue_text(record)
    except json.JSONDecodeError:
        turn_str = record_raw

    user_prompt = EXTRACTION_PROMPT.format(turn_str=turn_str.strip("{} "))
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    kwargs = {
        "model_name": model_name,
        "max_tokens": max_tokens,
        "top_p": top_p,
        "temperature": temperature,
    }
    empty_result = json.dumps({"triples": []}, ensure_ascii=False)

    for attempt in range(1, max_retries + 1):
        try:
            response_text, _, _ = get_response(messages, max_length=max_tokens, **kwargs)
            json_str = extract_json(response_text)
            parsed = json.loads(json_str)
            triples = parsed.get("triples", [])
            valid = [t for t in triples if validate_triple(t)]
            return json.dumps({"triples": valid}, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"  [尝试 {attempt}/{max_retries}] 解析失败: {e}")
            if attempt < max_retries:
                time.sleep(retry_delay)
            else:
                print(f"  [跳过] 已达到最大重试次数")
    return empty_result


def stage_extract(args, input_path, output_path):
    """三元组提取主流程：支持断点续跑。"""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"输入文件不存在: {input_path}")

    with open(input_path, 'r', encoding='utf-8') as f:
        records = [line.strip() for line in f if line.strip()]

    total = len(records)
    processed_before = count_jsonl_lines(output_path)
    if processed_before >= total:
        print(f"[完成] 所有 {total} 条记录已处理完毕")
        return
    if processed_before > 0:
        print(f"[断点续跑] 已处理 {processed_before}/{total} 条，跳过已完成的")

    for i, record_raw in enumerate(records[processed_before:]):
        idx = processed_before + i + 1
        print(f"[{idx}/{total}] 处理中...", end=" ", flush=True)
        result = process_single_dialogue(
            record_raw,
            model_name=args.model,
            max_tokens=args.max_tokens,
            top_p=args.top_p,
            temperature=args.temperature,
        )
        append_jsonl_line(output_path, result)
        n_triples = len(json.loads(result).get("triples", []))
        print(f"提取 {n_triples} 个三元组")

    print(f"\n[完成] 输出已保存至: {output_path}")


# ============================================================================
# 4. 术语标准化（BGE 聚类 → 规范术语）
# ============================================================================

def _load_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    print(f"[Embedding] 加载模型: {BGE_MODEL_PATH}")
    return HuggingFaceEmbeddings(model_name=BGE_MODEL_PATH)


def _collect_entities(dataset_path):
    """按 label 分组收集数据集内所有实体名及出现频率。"""
    label_entities = defaultdict(Counter)
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line.strip())
            for triple in data.get("triples", []):
                for role in ("source", "target"):
                    node = triple[role]
                    entity = node["entity"].strip()
                    label = node["label"].strip()
                    if entity and len(entity) >= 2:
                        label_entities[label][entity] += 1
    return label_entities


def _build_normalization_map(label_entities, embeddings):
    """对每个 label 内的实体做语义聚类（贪心，阈值 0.90），生成 name → canonical。"""
    norm_map = {}
    for label, counter in sorted(label_entities.items()):
        entities = list(counter.keys())
        if len(entities) < 2:
            for e in entities:
                norm_map[e] = e
            continue

        print(f"  [{label}] {len(entities)} 个实体 → 编码...")
        all_vecs = []
        for i in range(0, len(entities), EMBED_BATCH_SIZE):
            all_vecs.extend(embeddings.embed_documents(entities[i:i + EMBED_BATCH_SIZE]))
        matrix = np.array(all_vecs, dtype=np.float32)

        from sklearn.metrics.pairwise import cosine_similarity
        sim = cosine_similarity(matrix)

        visited = set()
        for i, name in enumerate(entities):
            if i in visited:
                continue
            similar = [j for j in range(len(entities))
                       if sim[i][j] >= SIMILARITY_THRESHOLD]
            visited.update(similar)
            canonical = max(similar, key=lambda j: counter[entities[j]])
            for j in similar:
                norm_map[entities[j]] = entities[canonical]

        merged = sum(1 for e in entities if norm_map[e] != e)
        print(f"    → {len(entities) - merged} 个规范术语（合并 {merged} 个变体）")
    return norm_map


def stage_normalize(args, input_path, output_path):
    """BGE 聚类统一术语并改写输出。"""
    print(f"  相似度阈值: {SIMILARITY_THRESHOLD}")
    embeddings = _load_embeddings()

    print("\n[收集] 实体...")
    label_entities = _collect_entities(input_path)
    total = sum(len(c) for c in label_entities.values())
    print(f"  {total} 个唯一实体（{len(label_entities)} 个标签类型）")

    print("\n[聚类] 构建映射表...")
    norm_map = _build_normalization_map(label_entities, embeddings)

    print("\n[输出] 应用映射...")
    changed_lines = total_lines = 0
    with open(input_path, 'r', encoding='utf-8') as fin, \
         open(output_path, 'w', encoding='utf-8') as fout:
        for line in fin:
            total_lines += 1
            data = json.loads(line.strip())
            any_change = False
            for triple in data["triples"]:
                for role in ("source", "target"):
                    node = triple[role]
                    old_name = node["entity"].strip()
                    new_name = norm_map.get(old_name, old_name)
                    if new_name != old_name:
                        node["entity"] = new_name
                        any_change = True
            if any_change:
                changed_lines += 1
            fout.write(json.dumps(data, ensure_ascii=False) + '\n')

    print(f"  {changed_lines}/{total_lines} 行被修改 → {output_path}")


# ============================================================================
# 5. Neo4j 构建
# ============================================================================

class GraphTripleLoader:
    """读取三元组，分类存储 + 聚合。"""

    def __init__(self):
        self.norm_map = {}
        self.disease_set = set()
        self.treatment_set = set()
        self.relation_scores = defaultdict(list)

    def load(self, input_paths):
        total = assoc_count = treat_count = 0
        for path in input_paths:
            if not os.path.exists(path):
                print(f"  [跳过] 文件不存在: {path}")
                continue
            with open(path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    for triple in data.get("triples", []):
                        total += 1
                        src = triple.get("source", {})
                        tgt = triple.get("target", {})
                        relation = triple.get("relation", "")
                        score = float(triple.get("relationship-score", 0.5))
                        if relation == REL_ASSOCIATED:
                            if self._handle_associated(src, tgt, score):
                                assoc_count += 1
                        elif relation == REL_TREATMENT:
                            if self._handle_treatment(src, tgt, score):
                                treat_count += 1
        return {
            "total_read": total,
            "assoc_triples": assoc_count,
            "treat_triples": treat_count,
            "norms": len(self.norm_map),
            "diseases": len(self.disease_set),
            "treatments": len(self.treatment_set),
        }

    def _handle_associated(self, src, tgt, score):
        """ASSOCIATED_WITH: 特征 → 诊断疾病（单向，自动纠正反向输入）。"""
        s_label = src.get("label", "")
        t_label = tgt.get("label", "")
        if s_label in FEATURE_LABELS and t_label == DISEASE_LABEL:
            feat, feat_label, disease = src["entity"], s_label, tgt["entity"]
        elif t_label in FEATURE_LABELS and s_label == DISEASE_LABEL:
            feat, feat_label, disease = tgt["entity"], t_label, src["entity"]
        else:
            return False
        self.norm_map[feat] = feat_label
        self.disease_set.add(disease)
        self.relation_scores[(feat, feat_label, disease, DISEASE_LABEL, REL_ASSOCIATED)].append(score)
        return True

    def _handle_treatment(self, src, tgt, score):
        """INVOLVES_TREATMENT: 特征/诊断疾病 → 治疗建议。"""
        s_label = src.get("label", "")
        t_label = tgt.get("label", "")
        s_entity, t_entity = src["entity"], tgt["entity"]
        if s_label == TREATMENT_LABEL or t_label != TREATMENT_LABEL:
            return False
        if s_label in FEATURE_LABELS:
            self.norm_map[s_entity] = s_label
        elif s_label == DISEASE_LABEL:
            self.disease_set.add(s_entity)
        else:
            return False
        self.treatment_set.add(t_entity)
        self.relation_scores[(s_entity, s_label, t_entity, t_label, REL_TREATMENT)].append(score)
        return True

    def aggregate(self):
        """同一条关系多次出现 → 合并，分数取平均，按频次排序。"""
        merged = []
        for (s_name, s_label, t_name, t_label, rel), scores in self.relation_scores.items():
            freq = len(scores)
            merged.append({
                "source": {"entity": s_name, "label": s_label},
                "target": {"entity": t_name, "label": t_label},
                "relation": rel,
                "score": round(sum(scores) / freq, 4),
                "frequency": freq,
            })
        merged.sort(key=lambda x: x["frequency"], reverse=True)
        return merged


class Neo4jManager:
    """Neo4j 图数据库操作封装。"""

    def __init__(self, uri, user, password):
        self.graph = Neo4jConnection(uri, auth=(user, password))
        self.uri = uri

    def clear_all(self):
        before = self.graph.evaluate("MATCH (n) RETURN count(n)")
        print(f"  [清空] 当前节点数: {before}")
        tx = self.graph.begin()
        tx.run("MATCH (n) DETACH DELETE n")
        self.graph.commit(tx)
        after = self.graph.evaluate("MATCH (n) RETURN count(n)")
        print(f"  [清空] 剩余节点数: {after}")

    def create_node(self, name, label):
        node_type = TYPE_TO_NEO_LABEL.get(label, label)
        key = make_key(name, label)
        node = Node(ENTITY_ROOT_LABEL, node_type, label,
                    name=name, label=label, key=key)
        self.graph.merge(node, ENTITY_ROOT_LABEL, "key")
        return node

    def create_relationship(self, src_key, tgt_key, rel_type, score, freq=1):
        if rel_type == REL_ASSOCIATED:
            self.graph.run(
                "MATCH (a {key: $sk}), (b {key: $tk}) "
                "MERGE (a)-[r:ASSOCIATED_WITH]->(b) "
                "SET r.score = $score, r.frequency = $freq",
                sk=src_key, tk=tgt_key, score=score, freq=freq
            ).data()
        else:
            src_node = self.graph.nodes.match(key=src_key).first()
            tgt_node = self.graph.nodes.match(key=tgt_key).first()
            if src_node and tgt_node:
                rel = Relationship(src_node, rel_type, tgt_node)
                rel["score"] = score
                rel["frequency"] = freq
                self.graph.merge(rel, ENTITY_ROOT_LABEL, "key")

    def remove_isolated_nodes(self):
        """删除与任何诊断疾病无连接的孤立节点。"""
        print("  [孤立节点] 检测中...")
        connected = set()
        rows1 = self.graph.run("""
            MATCH (n)--(d:诊断疾病) WHERE NOT (n:诊断疾病)
            RETURN DISTINCT id(n) AS nid
        """).data()
        connected |= {r["nid"] for r in rows1}

        rows2 = self.graph.run("""
            MATCH (t:治疗建议)<-[:INVOLVES_TREATMENT]-(n)
            WHERE (n:诊断疾病) OR (n:精确描述)
            RETURN DISTINCT id(t) AS nid
        """).data()
        connected |= {r["nid"] for r in rows2}

        if connected:
            rows3 = self.graph.run(f"""
                MATCH (t:治疗建议)<-[:INVOLVES_TREATMENT]-(m:精确描述)
                WHERE id(t) IN {list(connected)}
                RETURN DISTINCT id(m) AS nid
            """).data()
            connected |= {r["nid"] for r in rows3}

        all_ids = {r["nid"] for r in self.graph.run("""
            MATCH (n) WHERE NOT (n:诊断疾病) RETURN id(n) AS nid
        """).data()}

        isolated = all_ids - connected
        if isolated:
            self.graph.run(f"""
                MATCH (n) WHERE id(n) IN {list(isolated)}
                DETACH DELETE n
            """).data()
        print(f"  [孤立节点] 删除 {len(isolated)} 个")
        return len(isolated)

    def create_indexes(self):
        print("  [索引] 创建全文索引...")
        for idx_name, neo_lbl, biz_lbl in INDEX_SPECS:
            try:
                self.graph.run(f"""
                    CREATE FULLTEXT INDEX {idx_name} IF NOT EXISTS
                    FOR (n:`{biz_lbl}`)
                    ON EACH [n.`name`]
                """)
            except Exception as e:
                print(f"    {idx_name}: {e}")


def stage_build(args, input_paths, merged_output):
    """聚合三元组 → Neo4j 导入 + 清理 + 索引。"""
    uri = args.neo4j_uri or NEO4J_BUILD_URI
    user = args.neo4j_user or NEO4J_BUILD_USER
    password = args.neo4j_password or NEO4J_BUILD_PASSWORD
    neo4j = Neo4jManager(uri, user, password)
    loader = GraphTripleLoader()

    print("=" * 50)
    print("Phase 1: 读取三元组")
    print("=" * 50)
    stats = loader.load(input_paths)
    for k, v in stats.items():
        print(f"  {k}: {v}")

    print(f"\n{'=' * 50}")
    print("Phase 2: 聚合关系")
    print("=" * 50)
    merged = loader.aggregate()
    assoc = sum(1 for r in merged if r["relation"] == REL_ASSOCIATED)
    treat = sum(1 for r in merged if r["relation"] == REL_TREATMENT)
    print(f"  ASSOCIATED_WITH: {assoc}")
    print(f"  INVOLVES_TREATMENT: {treat}")
    print(f"  总计: {len(merged)}")
    if merged_output:
        with open(merged_output, 'w', encoding='utf-8') as f:
            for item in merged:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        print(f"  已保存: {merged_output}")

    print(f"\n{'=' * 50}")
    print("Phase 3: 导入 Neo4j")
    print("=" * 50)
    print(f"  连接: {uri}")
    if not args.no_clear:
        neo4j.clear_all()

    nodes_created = rels_created = errors = 0

    print("  [3a] 创建 精确描述 节点...")
    for norm_name, label in loader.norm_map.items():
        neo4j.create_node(norm_name, label)
        nodes_created += 1

    print("  [3b] 创建 诊断疾病 + 治疗建议 节点...")
    for d in loader.disease_set:
        neo4j.create_node(d, DISEASE_LABEL)
        nodes_created += 1
    for t in loader.treatment_set:
        neo4j.create_node(t, TREATMENT_LABEL)
        nodes_created += 1

    print(f"  [3c] 创建 {len(merged)} 条关联关系...")
    for triple in merged:
        try:
            src, tgt = triple["source"], triple["target"]
            neo4j.create_relationship(
                make_key(src["entity"], src["label"]),
                make_key(tgt["entity"], tgt["label"]),
                triple["relation"], triple["score"], triple.get("frequency", 1),
            )
            rels_created += 1
        except Exception as e:
            errors += 1
            if errors <= 5:
                print(f"    [错误] {e}")

    neo4j.remove_isolated_nodes()
    neo4j.create_indexes()

    stats.update({
        "total_nodes": nodes_created,
        "relationships": rels_created,
        "errors": errors,
        "merged_relations": len(merged),
    })
    print(f"\n{'=' * 50}")
    print("构建完成")
    print("=" * 50)
    for k, v in stats.items():
        print(f"  {k}: {v}")
    return stats


# ============================================================================
# 6. 离线索引
# ============================================================================

def stage_index(args, index_dir):
    """BGE 批量编码生成 matrix.npy / metadata.json + 导出关系表 4 件套。"""
    uri = args.neo4j_uri or NEO4J_BUILD_URI
    password = args.neo4j_password or NEO4J_BUILD_PASSWORD
    graph = Neo4jConnection(uri, auth=(NEO4J_BUILD_USER, password))
    embeddings = _load_embeddings()

    print("=" * 50)
    print("Phase 1: 构建语义向量索引（批量编码）")
    print("=" * 50)

    results = graph.run("""
        MATCH (n) WHERE n.name IS NOT NULL
        RETURN id(n) AS internal_id, n.name AS name, labels(n) AS labels
    """).data()
    total = len(results)
    print(f"[查询] 共 {total} 个节点")

    names, metadata = [], []
    for idx, record in enumerate(results):
        labels = record["labels"]
        main_label = next(
            (lbl for lbl in ("精确描述", "诊断疾病", "治疗建议") if lbl in labels),
            "Unknown"
        )
        names.append(record["name"])
        metadata.append({"index": idx, "name": record["name"], "label": main_label})

    all_vectors = []
    for i in range(0, total, INDEX_BATCH_SIZE):
        batch = names[i:i + INDEX_BATCH_SIZE]
        all_vectors.extend(embeddings.embed_documents(batch))
        if (i + INDEX_BATCH_SIZE) % 100 == 0 or i + INDEX_BATCH_SIZE >= total:
            print(f"  进度: {min(i + INDEX_BATCH_SIZE, total)}/{total}")

    matrix = np.array(all_vectors, dtype=np.float16)
    os.makedirs(index_dir, exist_ok=True)
    np.save(os.path.join(index_dir, "matrix.npy"), matrix)
    print(f"[保存] matrix.npy  shape={matrix.shape}")

    with open(os.path.join(index_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"[保存] metadata.json  ({len(metadata)} 节点)")

    print("\n" + "=" * 50)
    print("Phase 2: 导出关系表")
    print("=" * 50)

    def _dump(name, data):
        with open(os.path.join(index_dir, name), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    rows = graph.run(
        "MATCH (n:精确描述)-[r:ASSOCIATED_WITH]->(d:诊断疾病) "
        "RETURN n.name AS norm, d.name AS disease, r.score AS score"
    ).data()
    norm_to_diseases = defaultdict(list)
    for r in rows:
        norm_to_diseases[r["norm"]].append({"disease": r["disease"], "score": float(r["score"])})
    norm_to_diseases = {k: sorted(v, key=lambda x: -x["score"]) for k, v in norm_to_diseases.items()}
    _dump("norm_to_diseases.json", norm_to_diseases)
    print(f"  norm_to_diseases.json: {len(norm_to_diseases)}")

    rows = graph.run(
        "MATCH (d:诊断疾病)-[r:ASSOCIATED_WITH]-(n:精确描述) "
        "RETURN d.name AS disease, n.name AS norm, r.score AS score"
    ).data()
    disease_to_features = defaultdict(list)
    for r in rows:
        disease_to_features[r["disease"]].append({"norm": r["norm"], "score": float(r["score"])})
    disease_to_features = {k: sorted(v, key=lambda x: -x["score"]) for k, v in disease_to_features.items()}
    _dump("disease_to_features.json", disease_to_features)
    print(f"  disease_to_features.json: {len(disease_to_features)}")

    rows = graph.run(
        "MATCH (d:诊断疾病)-[r:INVOLVES_TREATMENT]->(t:治疗建议) "
        "RETURN d.name AS disease, t.name AS treatment, r.score AS score"
    ).data()
    disease_to_treatments = defaultdict(list)
    for r in rows:
        disease_to_treatments[r["disease"]].append({"treatment": r["treatment"], "score": float(r["score"])})
    disease_to_treatments = {k: sorted(v, key=lambda x: -x["score"]) for k, v in disease_to_treatments.items()}
    _dump("disease_to_treatments.json", disease_to_treatments)
    print(f"  disease_to_treatments.json: {len(disease_to_treatments)}")

    rows = graph.run(
        "MATCH (n:精确描述)-[r:INVOLVES_TREATMENT]->(t:治疗建议) "
        "RETURN n.name AS norm, t.name AS treatment, r.score AS score"
    ).data()
    norm_to_treatments = defaultdict(list)
    for r in rows:
        norm_to_treatments[r["norm"]].append({"treatment": r["treatment"], "score": float(r["score"])})
    norm_to_treatments = {k: sorted(v, key=lambda x: -x["score"]) for k, v in norm_to_treatments.items()}
    _dump("norm_to_treatments.json", norm_to_treatments)
    print(f"  norm_to_treatments.json: {len(norm_to_treatments)}")

    print(f"\n[完成] 离线索引 + 关系表已保存到 {index_dir}")
    print("[GIAQ] 现在推理无需 Neo4j 数据库。")


# ============================================================================
# 7. 业务标签导出
# ============================================================================

BIZ_LABELS = list(FEATURE_LABELS) + [DISEASE_LABEL, TREATMENT_LABEL]


def _fetch_biz_labels_from_graph(graph):
    """从 Neo4j 拉取全部节点 name → 业务标签列表（按优先级排序）。"""
    rows = graph.run(
        "MATCH (n) WHERE n.name IS NOT NULL "
        "RETURN n.name AS name, labels(n) AS labels"
    ).data()
    name_to_biz = {}
    for r in rows:
        labels = set(r["labels"] or [])
        biz = [b for b in BIZ_LABELS if b in labels]
        if biz:
            name_to_biz[r["name"]] = biz
    return name_to_biz


def _fetch_biz_labels_from_jsonl(dataset):
    """从 graph_outputs 与 GRAPH_DIR 的 merged_/final_*.jsonl 拉取 实体 → 标签。"""
    name_to_biz = {}
    for base in (GRAPH_OUTPUTS, GRAPH_DIR):
        for prefix in ("merged_", "final_"):
            p = os.path.join(base, f"{prefix}{dataset}.jsonl")
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    triples = d.get("triples", []) if "triples" in d else [d]
                    for t in triples:
                        for side in ("source", "target"):
                            e = t.get(side) or {}
                            name, label = e.get("entity"), e.get("label")
                            if not name or not label:
                                continue
                            lst = name_to_biz.setdefault(name, [])
                            if label not in lst:
                                lst.append(label)
    return name_to_biz


def stage_bizlabels(args, index_dir):
    """Neo4j + merged jsonl 双源合并 → biz_labels.json。"""
    uri = args.neo4j_uri or NEO4J_BUILD_URI
    user = args.neo4j_user or NEO4J_BUILD_USER
    password = args.neo4j_password or NEO4J_BUILD_PASSWORD
    print(f"=== {index_dir}  <-  {uri} ===")

    graph_map = {}
    try:
        graph = Neo4jConnection(uri, auth=(user, password))
        graph.run("RETURN 1").data()
        graph_map = _fetch_biz_labels_from_graph(graph)
        print(f"[Neo4j] 取到 {len(graph_map)} 节点")
    except Exception as e:
        print(f"[警告] Neo4j {uri} 不可用（{e}），仅用 jsonl 数据源")

    jsonl_map = _fetch_biz_labels_from_jsonl(args.dataset)
    print(f"[jsonl] merged/final 取到 {len(jsonl_map)} 节点")
    if not graph_map and not jsonl_map:
        print("[错误] 两个数据源均无数据，跳过")
        return

    prio = {b: i for i, b in enumerate(BIZ_LABELS)}
    merged = {}
    for name in set(graph_map) | set(jsonl_map):
        labels = set(graph_map.get(name, [])) | set(jsonl_map.get(name, []))
        merged[name] = sorted(labels, key=lambda b: prio.get(b, 999))

    os.makedirs(index_dir, exist_ok=True)
    out = os.path.join(index_dir, "biz_labels.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)

    stats = defaultdict(int)
    for labels in merged.values():
        stats[labels[0] if labels else "未知"] += 1
    multi = sum(1 for labels in merged.values() if len(labels) > 1)
    print(f"[保存] {out}  ({len(merged)} 节点, 其中 {multi} 个多标签)")
    for biz, cnt in sorted(stats.items(), key=lambda x: -x[1]):
        print(f"    {biz}: {cnt}")

    # 覆盖率报告
    meta_path = os.path.join(index_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        names = set(m["name"] for m in meta)
        covered = sum(1 for n in names if n in merged)
        print(f"[覆盖率] metadata {len(names)} 节点 → 覆盖 {covered} ({covered / len(names) * 100:.1f}%)")
        norms = set(m["name"] for m in meta if m["label"] == "精确描述")
        n_cov = sum(1 for n in norms if n in merged)
        print(f"[覆盖率] 其中精确描述 {len(norms)} → 覆盖 {n_cov} ({n_cov / max(len(norms), 1) * 100:.1f}%)")


# ============================================================================
# 路径编排 + CLI
# ============================================================================

def dataset_paths(dataset):
    """各阶段默认输入/输出路径。

    - 中间三元组 JSONL → src/graph_build/graph_outputs/
    - 离线索引（推理侧加载）→ src/Build_GIAQ_Graph/embedding_data_<dataset>_v2/
    """
    os.makedirs(GRAPH_OUTPUTS, exist_ok=True)
    return {
        "extract_out": os.path.join(GRAPH_OUTPUTS, f"output_{dataset}.jsonl"),
        "norm_out": os.path.join(GRAPH_OUTPUTS, f"output_{dataset}_normalized.jsonl"),
        "merged": os.path.join(GRAPH_OUTPUTS, f"merged_{dataset}.jsonl"),
        "index_dir": os.path.join(GRAPH_DIR, f"embedding_data_{dataset}_v2"),
    }


def main():
    ap = argparse.ArgumentParser(
        description="GIAQ 医学知识图谱一键构建",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--dataset", choices=["MedDG", "DialMed"], default="MedDG",
                    help="数据集名（决定默认路径与 Neo4j 地址）")
    ap.add_argument("--stage", default="all",
                    choices=["extract", "normalize", "build", "index",
                             "bizlabels", "all"],
                    help="执行阶段；all = extract(需--input) + normalize + build + index + bizlabels")
    ap.add_argument("--input", type=str, default=None,
                    help="extract 阶段：对话 JSONL/TXT；build 阶段：覆盖默认三元组输入")
    ap.add_argument("--no-clear", action="store_true",
                    help="build 阶段导入前不清空 Neo4j（默认清空）")
    ap.add_argument("--neo4j-uri", type=str, default=None,
                    help="覆盖 Neo4j 地址（默认本地构建库 configs/paths.NEO4J_BUILD_URI）")
    ap.add_argument("--neo4j-user", type=str, default=None)
    ap.add_argument("--neo4j-password", type=str, default=None)
    ap.add_argument("--index-dir", type=str, default=None,
                    help="覆盖 index/bizlabels 输出目录（默认 embedding_data_<dataset>_v2）")
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL,
                    help="extract 阶段 LLM")
    ap.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    ap.add_argument("--top-p", type=float, default=DEFAULT_TOP_P)
    ap.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = ap.parse_args()

    p = dataset_paths(args.dataset)
    print(f"[build_graph] dataset={args.dataset} stage={args.stage}")
    print(f"[build_graph] 中间产物目录: {GRAPH_OUTPUTS}")
    print(f"[build_graph] 索引产物目录: {GRAPH_DIR}")

    stages = list(dict.fromkeys(
        ["extract", "normalize", "build", "index", "bizlabels"]
    )) if args.stage == "all" else [args.stage]

    for st in stages:
        print(f"\n{'#' * 60}\n# 阶段: {st}\n{'#' * 60}")
        if st == "extract":
            if not args.input:
                print("[跳过] extract 需要显式提供 --input（LLM 提取耗时，不默认执行）")
                continue
            stage_extract(args, args.input, p["extract_out"])
        elif st == "normalize":
            if not os.path.exists(p["extract_out"]):
                print(f"[跳过] 输入不存在: {p['extract_out']}")
                continue
            stage_normalize(args, p["extract_out"], p["norm_out"])
        elif st == "build":
            # all 模式下 --input 是给 extract 的原始对话文本，build 应读 normalize 产物
            build_input = p["norm_out"] if args.stage == "all" else (args.input or p["norm_out"])
            if not os.path.exists(build_input):
                print(f"[跳过] 输入不存在: {build_input}（请先跑 extract/normalize 或用 --input 指定三元组文件）")
                continue
            stage_build(args, [build_input], p["merged"])
        elif st == "index":
            stage_index(args, args.index_dir or p["index_dir"])
        elif st == "bizlabels":
            stage_bizlabels(args, args.index_dir or p["index_dir"])

    print("\n[build_graph] 全部指定阶段执行完毕")


if __name__ == "__main__":
    main()

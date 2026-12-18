# GIAQ

[![Paper](https://img.shields.io/badge/Paper-EAAI%202026%20(online)-orange)](#引用)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](#许可证)

GIAQ（Graph-Guided Iterative Adaptive Questioning）的官方实现：面向模糊医疗问诊的图引导交互式诊断决策框架。

> Jiajie Xu, Bingbing Xie, Shuoguo Zhang, Qian Tao, Xinfeng Chen, Yan Song, Yongping Zhai, Jiayi Tang, Jingjing Xiao.
> *Graph-Guided Iterative Active Questioning for Medical Chatbots under Ambiguous Queries.*
> Engineering Applications of Artificial Intelligence (2026, in press). DOI: 10.1016/j.engappai.2026.116735

## 简介

GIAQ 从问诊对话中构建多层级问诊关联图，并将「检索链」与「推理链」耦合成闭环，在每一轮把图上的证据反馈给 LLM。面对模糊主诉时，模型不再一次性给出答案，而是主动追问缺失的鉴别证据，并在信息充分后收束诊断。

## 方法

**1. 三层图构建.** 由 LLM 从门诊对话中抽取三元组，经语义归一化合并同义术语后写入图数据库，形成异构图：*信息层*（症状、既往史、生活史、用药史、辅助检查）、*疾病层*（诊断疾病）与*治疗层*（治疗建议）。信息层节点指向其所提示的疾病，疾病节点指向对应处置，以关系置信度作为边权；节点向量离线预计算，供推理期语义匹配。

**2. 检索链.** 从初始主诉与每轮患者回答中抽取临床实体，与图中节点做语义匹配。匹配结果跨轮累积而非替换，并据此对候选疾病排序；再从排序靠前的疾病出发反向检索「应当具备、但尚未问到」的鉴别特征，得到按权重排序的候选问题池。下一问由图上缺失的证据决定，而非 LLM 自由生成。

**3. 推理链.** 每轮 LLM 输出置信度：充分则直接给出诊断，否则从候选池中选取最具鉴别力的问题追问。若患者回答引入新的图证据，则据图刷新候选池；否则复用原池继续提问，从而形成 *提问 → 回答 → 更新证据 → 再提问* 的递归闭环。当置信度充分、候选池耗尽或达到最大轮数时终止。

主方法（GIAQ）对应 `src/expert.py` 中的 `CandidateExpert`；完整算法与参数设置见论文。

## 仓库结构

```
GIAQ-main/
├── datasets/                        # 数据集与图谱构建语料
│   ├── Amb-DialMed/                 # Amb-DialMed 评测切分
│   ├── Amb-MedDG/                   # Amb-MedDG 评测切分
│   ├── DialMed_train.txt            # 图谱构建原始语料
│   └── MedDG_train.txt
├── src/
│   ├── run.py                       # 单实验入口
│   ├── args.py                      # 命令行参数
│   ├── expert.py                    # Expert 类族（Base / Scale / KAG / GIAQ / AS / AS2 / MedDX）
│   ├── expert_functions.py          # 基线决策函数（Base / Scale）
│   ├── expert_functions_giaq.py     # GIAQ 核心（实体匹配 + KG 引导推理 + 候选池）
│   ├── expert_basics.py             # 决策通用工具
│   ├── patient.py                   # 患者模拟器
│   ├── prompts.py                   # 提示词模板
│   ├── helper.py                    # LLM 推理封装（本地 / API）
│   ├── keys.py                      # API keys
│   ├── Build_GIAQ_Graph/            # 离线图索引
│   └── extra_scripts/               # 基线服务
│       ├── lightrag/                # KAG 基线所用 LightRAG 服务
│       └── meddx/                   # MedDxAgent 基线
├── scripts/
│   └── grid_search_prgc.py          # 超参网格搜索
├── models/                          # 本地模型权重（Llama / Qwen / Huatuo / DS-R1 / BGE）
├── configs/
│   └── paths.py                     # 全局路径、Neo4j 地址、模型与服务配置
├── third_party/
│   ├── LightRAG-main/               # LightRAG 上游（本地版）+ 构图脚本
│   └── meddxagent-main/             # MedDxAgent 上游
├── run_all_sample.py                # 主实验流水线
├── run_multiscale.py                # 多尺度实验
├── run_ablation.py                  # AS / AS2 消融实验
├── build_graph.py                   # 图谱构建入口
├── requirements.txt
└── README.md
```

## 环境准备

```bash
pip install -r requirements.txt

# LightRAG 以源码方式使用，需再装一次（含建图脚本所需的 [api] 依赖）
cd third_party/LightRAG-main
pip install -e ".[api]"
cd ../..
```

模型权重置于 `models/` 下；Neo4j 地址、模型目录与本地服务地址集中在 `configs/paths.py`，均支持环境变量覆盖。

API key：复制 `src/keys.example.py` 为 `src/keys.py` 并填入 DeepSeek key（图谱构建与 LightRAG 基线使用）。

## 数据

| 数据集 | Train | Val | Test |
| --- | --- | --- | --- |
| Amb-DialMed | 8,401 | 1,045 | 1,071 |
| Amb-MedDG | 17,864 | 1,127 | 1,140 |

## 图谱构建

```bash
# 抽取 → 归一化 → 建图 → 离线索引
python build_graph.py --dataset MedDG --stage all --input datasets/MedDG_train.txt
```

- `extract` 默认用 DeepSeek `deepseek-v4-flash` 做三元组抽取，key 读取 `src/keys.py` 的 `mykey["deepseek"]`；也可用 `--model <本地权重>` 改用本地模型。

中间与最终产物写入 `src/graph_build/graph_outputs/`；推理期加载的 v2 离线索引位于 `src/Build_GIAQ_Graph/embedding_data_*_v2/`。

### LightRAG 构图（KAG 基线）

```bash
cd third_party/LightRAG-main
python BuildGraph/lightrag_api.py DialMed   # 或 MedDG
```
- 实体/关系抽取使用 DeepSeek `deepseek-v4-flash`，key 读取 `src/keys.py`。
- 嵌入使用本地 `bge-large-zh-v1.5`，模型路径定义在脚本顶部。

## 运行

### 主实验流水线

```bash
python run_all_sample.py                              # 全量运行
python run_all_sample.py --only MedDG                 # 单数据集
python run_all_sample.py --doctor Qwen2.5-7B          # 单医生模型
python run_all_sample.py --force                      # 已有结果强制重跑
```

### 多尺度实验

```bash
python run_multiscale.py
```

### 消融实验

```bash
python run_ablation.py                                  
```

### 离散选项（dis）数据集

```bash
python run_all_sample.py --only MedDG-dis
python run_all_sample.py --only DialMed-dis
```

### 网格搜索

```bash
python scripts/grid_search_prgc.py \
    --expert_model models/Llama3.1-8B-Instruct \
    --patient_model models/Qwen2.5-7B-Instruct \
    --data_dir ./datasets/Amb-DialMed \
    --dev_file Amb-DialMed_dev_10pct.jsonl \
    --seed 42
```

### 单实验运行

```bash
python src/run.py \
    --expert_class CandidateExpert \
    --expert_model models/Llama3.1-8B-Instruct \
    --patient_model models/Qwen2.5-7B-Instruct \
    --embedding_model models/bge-large-zh-v1.5 \
    --data_dir ./datasets/Amb-MedDG \
    --dev_filename Amb-MedDG_test_facts_numbered.jsonl \
    --output_filename ./results/meddg_giaq/results.jsonl \
    --log_filename ./results/meddg_giaq/log.log \
    --history_log_filename ./results/meddg_giaq/history_log.log \
    --detail_log_filename ./results/meddg_giaq/detail_log.log \
    --message_log_filename ./results/meddg_giaq/message_log.log \
    --seed 42
```

| 参数 | 说明 |
| --- | --- |
| `--expert_class` | Expert 类名：`BaseExpert`、`CandidateExpert`(GIAQ)、`ScaleExpert`、`KAGExpert`(LightRAG)、`MedDXExpert` |
| `--expert_model` | 医生模型（诊断决策与追问生成共用） |
| `--expert_model_question_generator` | 可选，追问生成专用模型；不指定时默认与 `--expert_model` 相同 |
| `--patient_model` | 患者模拟器模型 |
| `--embedding_model` | BGE 模型，供语义匹配与 LightRAG 服务使用 |
| `--data_dir` / `--dev_filename` | 数据目录与 jsonl 文件 |
| `--output_filename` | 结果 jsonl，已有记录按 id 跳过以支持断点续跑 |

`KAGExpert` 会自动启停 LightRAG 服务；推理图谱由 `configure_dataset` 依据 `--dev_filename` 自动切换。

## 引用

论文发表于 *Engineering Applications of Artificial Intelligence*，已正式上线（online），可通过 DOI 访问。

```bibtex
@article{xu2026giaq,
  title   = {Graph-Guided Iterative Active Questioning for Medical Chatbots under Ambiguous Queries},
  author  = {Xu, Jiajie and Xie, Bingbing and Zhang, Shuoguo and Tao, Qian and Chen, Xinfeng and Song, Yan and Zhai, Yongping and Tang, Jiayi and Xiao, Jingjing},
  journal = {Engineering Applications of Artificial Intelligence},
  year    = {2026},
  note    = {Online},
  doi     = {10.1016/j.engappai.2026.116735}
}
```

## 许可证

本仓库包含项目代码、第三方代码与数据集三部分，各自遵循不同协议，使用前请阅读相应条款。

### 项目代码

本项目基于 [MEDIQ](https://github.com/stellalisy/mediQ)（*MediQ: Question-Asking LLMs for Adaptive and Reliable Clinical Reasoning*, NeurIPS 2024）代码修改而成，整体沿用其协议：**CC BY 4.0**（见根目录 [LICENSE](LICENSE)）。修改部分的版权归本项目作者所有，同样以 CC BY 4.0 发布。

### 第三方代码

| 组件 | 位置 | 许可证 | 来源 |
| --- | --- | --- | --- |
| LightRAG | `third_party/LightRAG-main/` | MIT | [HKUDS/LightRAG](https://github.com/HKUDS/LightRAG)（EMNLP 2025） |
| MedDxAgent | `third_party/meddxagent-main/` | NEC Laboratories Europe 非商业研究许可（随包内 `LICENSE`） | [NEC-Labs-Europe/meddxagent](https://huggingface.co/NEC-Labs-Europe/meddxagent) |

致谢：本工作使用了 NEC Laboratories Europe GmbH 开发的 MEDDxAgent，感谢对源码的开放。

### 数据集

两个评测数据集均改编自其原始版本（模糊化问诊设定、A–D 选项化、按 id 切分 train/val/test），原始数据协议不同，完整协议文本随数据集一同发布，请分别遵守：

> Amb-MedDG 原始数据经 [CBLUE 基准](https://tianchi.aliyun.com/dataset/95414)（Zhang et al., ACL 2022）在天池平台发布的版本获取：train 为 MedDG 原始语料 17,864 条对话；因官方 test 集对话不完整（缺医生最终回复）且金标未公开，val/test 由带金标输出的 dev 集（2,747 条）过滤空样本后按 seed=42 以 1:1 切分后，去除了无法获得明确诊断的样本。

| 数据集 | 本仓库位置 | 许可证文件 | 原始来源 |
| --- | --- | --- | --- |
| Amb-MedDG | `datasets/Amb-MedDG/`、`datasets/MedDG_train.txt` | [datasets/Amb-MedDG/LICENSE](datasets/Amb-MedDG/LICENSE)（GPL-3.0，随 [MedDG](https://github.com/lwgkzl/MedDG) 原仓库，ICONIP 2022） | [MedDG](https://github.com/lwgkzl/MedDG)；实际获取自 [CBLUE 基准发布版本](https://tianchi.aliyun.com/dataset/95414)（train 17,864 / dev 2,747 / test 1,551），使用请同时引用 CBLUE（Zhang et al., ACL 2022） |
| Amb-DialMed | `datasets/Amb-DialMed/`、`datasets/DialMed_train.txt` | [datasets/Amb-DialMed/LICENSE](datasets/Amb-DialMed/LICENSE)（MIT，随 [DialMed](https://github.com/f-window/DialMed) 原仓库，COLING 2022） | [DialMed](https://github.com/f-window/DialMed) |

若需将数据集用于原始协议所不允许的场景，请前往上述原始仓库获取授权。

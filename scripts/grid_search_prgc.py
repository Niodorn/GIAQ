# -*- coding: utf-8 -*-
"""
CandidateExpert（GIAQ）网格搜索脚本
在 dev 10% 数据上搜索最佳参数组合。

用法（在项目根目录 GIAQ-main 下执行）：
    python scripts/grid_search_prgc.py \
        --expert_model <本地模型路径或 API 模型名> \
        --patient_model <本地模型路径或 API 模型名> \
        --seed 42
"""
import json
import os, sys

# 项目根目录 = scripts 的上一级
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(_ROOT, "src")
for p in (_SRC, _ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import time
import random
import logging
import itertools
import traceback
import gc
import numpy as np
import torch
from pathlib import Path

# ============================================================
# 网格搜索空间
# ============================================================
PARAM_GRID = {
    "SCALE_THRESHOLD":       [1, 2],                     # 决策阈值
    "INFO_SIM_THRESHOLD":    [0.70, 0.85, 1.00],     # 信息量语句相似度阈值
    "candidate_pool_size":   [1, 3, 5, 7],                     # 候选问题个数
}

ALL_PARAM_NAMES = list(PARAM_GRID.keys())

# 输出目录（scripts/grid_search_results）
OUTPUT_DIR = Path(__file__).parent / "grid_search_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# ============================================================
# 命令行参数
# ============================================================
def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert_model", type=str, default=None,
                        help="留空则使用 args.py 默认模型")
    parser.add_argument("--expert_model_question_generator", type=str, default=None)
    parser.add_argument("--patient_model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_questions", type=int, default=10)
    parser.add_argument("--data_dir", type=str, default=os.path.join(_ROOT, "datasets"))
    parser.add_argument("--dev_file", type=str,
                        default="Amb-DialMed_dev_10pct.jsonl",
                        help="MedDG 用 Amb-MedDG_dev_10pct.jsonl")
    parser.add_argument("--resume", type=str, default=None,
                        help="续跑：指定已有的 grid_results_*.jsonl 路径")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=2000)
    return parser.parse_args()


# ============================================================
# 全局状态
# ============================================================
_ef = None
_expert_class = None
_patient_class = None
_data = None
_base_args = None


# ============================================================
# 状态重置
# ============================================================
def _reset_state():
    """重置所有全局状态，避免组合间残留影响。"""
    _ef.cumulative_entities = []
    _ef._graph = None
    _ef._matcher = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ============================================================
# 核心评估
# ============================================================
def evaluate_params(sample, args):
    """对单个样本运行交互"""
    expert_system = _expert_class(args, sample["question"], sample["options"])
    patient_system = _patient_class(args, sample)
    temp_choice_list = []

    while len(patient_system.get_questions()) < args.max_questions:
        patient_state = patient_system.get_state()
        response_dict = expert_system.respond(patient_state)

        if response_dict["type"] == "question":
            temp_choice_list.append(response_dict.get("letter_choice", "?"))
            patient_system.respond(response_dict["question"])

        elif response_dict["type"] == "choice":
            temp_choice_list.append(response_dict["letter_choice"])
            return (response_dict["letter_choice"] == sample["answer_idx"],
                    len(temp_choice_list),
                    len(temp_choice_list) > args.max_questions)
        else:
            raise ValueError(f"Invalid type: {response_dict['type']}")

    patient_state = patient_system.get_state()
    response_dict = expert_system.respond(patient_state)
    stuck = response_dict["letter_choice"]
    return (stuck == sample["answer_idx"],
            len(temp_choice_list) + 1,
            len(temp_choice_list) + 1 > args.max_questions)


def run_evaluation(params, combo_idx, total_combos):
    """用给定参数在全部数据上跑一遍，返回 accuracy"""
    _ef.SCALE_THRESHOLD = float(params["SCALE_THRESHOLD"])
    # 关键：决策实际用的是 args.abstain_threshold（默认 4.0），
    # 必须同步设置它，否则只改模块级 SCALE_THRESHOLD 不会生效。
    _base_args.abstain_threshold = float(params["SCALE_THRESHOLD"])
    _ef.INFO_SIM_THRESHOLD = float(params["INFO_SIM_THRESHOLD"])
    _base_args.candidate_pool_size = int(params["candidate_pool_size"])
    _reset_state()

    combo_id = ", ".join(f"{k}={v}" for k, v in params.items())
    print(f"\n{'='*60}")
    print(f"[{combo_idx}/{total_combos}] {combo_id}")
    print(f"{'='*60}")

    t_start = time.time()
    n_correct = 0
    n_total = 0
    total_turns = 0
    n_timeout = 0

    for i, sample in enumerate(_data):
        try:
            correct, turns, timeout = evaluate_params(sample, _base_args)
            n_correct += int(correct)
            n_total += 1
            total_turns += turns
            n_timeout += int(timeout)

            if (i + 1) % 10 == 0 or i == len(_data) - 1:
                acc = n_correct / n_total
                elapsed = time.time() - t_start
                print(f"  [{n_total}/{len(_data)}] acc={acc:.3f} "
                      f"turns={total_turns/n_total:.1f} elapsed={elapsed:.0f}s")
        except Exception as e:
            print(f"  [ERROR] {e}")
            continue

    acc = n_correct / n_total if n_total > 0 else 0.0
    avg_turns = total_turns / n_total if n_total > 0 else 0.0
    elapsed = time.time() - t_start

    result = {
        "combo_idx": combo_idx,
        "combo_id": combo_id,
        **{k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()},
        "accuracy": round(acc, 4),
        "avg_turns": round(avg_turns, 2),
        "timeout_rate": round(n_timeout / n_total, 4) if n_total else 0,
        "correct": n_correct,
        "total": n_total,
        "elapsed_sec": round(elapsed, 1),
    }

    print(f">>> acc={acc:.4f}  turns={avg_turns:.1f}")

    return acc, result


# ============================================================
# 主逻辑
# ============================================================
def main():
    global _ef, _expert_class, _patient_class, _data, _base_args

    cmd_args = parse_args()

    # ----- 随机种子 -----
    random.seed(cmd_args.seed)
    np.random.seed(cmd_args.seed)
    torch.manual_seed(cmd_args.seed)

    # ----- 加载数据 -----
    data_path = os.path.join(cmd_args.data_dir, cmd_args.dev_file)
    with open(data_path, "r", encoding="utf-8") as f:
        _data = [json.loads(line) for line in f if line.strip()]
    print(f"加载数据: {data_path} → {len(_data)} 条")

    # ----- 加载模块 -----
    for lname in ["history_logger", "detail_logger", "message_logger"]:
        logger = logging.getLogger(lname)
        logger.addHandler(logging.NullHandler())
        logger.setLevel(logging.CRITICAL)

    from args import get_args as _get_args
    import patient as patient_module
    import expert
    import expert_functions_giaq as ef_mod

    _ef = ef_mod

    # 数据集自动切换（Neo4j + 离线索引目录）
    from expert_functions_giaq import configure_dataset
    configure_dataset(dev_filename=cmd_args.dev_file)

    # 组装 sys.argv，复用 src/args.py 的完整参数定义
    sys.argv = [
        "grid", "--seed", str(cmd_args.seed),
        "--max_questions", str(cmd_args.max_questions),
        "--data_dir", cmd_args.data_dir,
        "--dev_filename", cmd_args.dev_file,
        "--max_tokens", str(cmd_args.max_tokens),
    ]
    if cmd_args.expert_model:
        sys.argv += ["--expert_model", cmd_args.expert_model]
    if cmd_args.expert_model_question_generator:
        sys.argv += ["--expert_model_question_generator", cmd_args.expert_model_question_generator]
    if cmd_args.patient_model:
        sys.argv += ["--patient_model", cmd_args.patient_model]
    if cmd_args.temperature is not None:
        sys.argv += ["--temperature", str(cmd_args.temperature)]
    if cmd_args.top_p is not None:
        sys.argv += ["--top_p", str(cmd_args.top_p)]

    _base_args = _get_args()
    _base_args.early_stop = False

    _expert_class = getattr(expert, "CandidateExpert")
    _patient_class = getattr(patient_module, "FactSelectPatient")

    # ----- 结果文件 -----
    ts = time.strftime("%Y%m%d_%H%M%S")
    results_path = OUTPUT_DIR / f"grid_results_{ts}.jsonl"
    best_path = OUTPUT_DIR / f"grid_best_{ts}.json"

    # ----- 生成所有参数组合 -----
    keys = list(PARAM_GRID.keys())
    values = list(PARAM_GRID.values())
    all_combos = list(itertools.product(*values))
    total_combos = len(all_combos)

    # ----- 续跑：跳过已完成的组合 -----
    completed_combos = set()
    if cmd_args.resume and os.path.exists(cmd_args.resume):
        with open(cmd_args.resume, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    print(f"续跑: 跳过无法解析的行: {line[:80]}...")
                    continue
                # 只跳过真正跑完的组合；失败记录(accuracy<0)不跳过，允许重试
                if r.get("accuracy", -1) >= 0:
                    completed_combos.add(r["combo_id"])
        print(f"续跑: 已跳过 {len(completed_combos)} 组已完成参数")
    else:
        if cmd_args.resume:
            print(f"警告: 续跑路径不存在，将全量重跑所有组合: {cmd_args.resume}")
        else:
            print("未指定 --resume，将全量重跑所有组合")

    # ----- 打印搜索空间 -----
    print(f"\n=== 网格搜索 ===")
    print(f"总组合数: {total_combos} | 数据: {len(_data)} 条")
    for k, v in PARAM_GRID.items():
        print(f"  {k}: {v}")

    best_acc = -1.0
    best_result = None
    all_results = []

    for idx, combo in enumerate(all_combos, 1):
        params = dict(zip(keys, combo))
        combo_id = ", ".join(f"{k}={v}" for k, v in params.items())

        if combo_id in completed_combos:
            print(f"\n[{idx}/{total_combos}] {combo_id}  ...skip (已完成)")
            continue

        try:
            acc, result = run_evaluation(params, idx, total_combos)
        except Exception as e:
            print(f"\n[{idx}/{total_combos}] {combo_id}  ...FAILED: {e}")
            traceback.print_exc()
            # 写入失败记录，方便断点恢复时跳过
            fail_result = {
                "combo_idx": idx,
                "combo_id": combo_id,
                **{k: round(v, 4) if isinstance(v, float) else v for k, v in params.items()},
                "accuracy": -1,
                "error": str(e),
            }
            with open(results_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(fail_result, ensure_ascii=False) + "\n")
            continue
        all_results.append(result)

        # 追加写入结果文件
        with open(results_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")

        if acc > best_acc:
            best_acc = acc
            best_result = result
            with open(best_path, "w", encoding="utf-8") as f:
                json.dump(best_result, f, ensure_ascii=False, indent=2)
            print(f">>> ★ 新最佳! acc={best_acc:.4f} → {best_path}")

    # ----- 最终报告 -----
    print("\n" + "=" * 60)
    print("网格搜索完成!")
    print(f"结果文件:  {results_path}")
    if best_result:
        print(f"最佳准确率: {best_acc:.4f}")
        print(f"最佳参数:   {best_path}")
        for k in ALL_PARAM_NAMES:
            print(f"  {k} = {best_result[k]}")
    print("=" * 60)


if __name__ == "__main__":
    main()

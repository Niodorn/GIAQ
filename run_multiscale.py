# -*- coding: utf-8 -*-
"""
多尺度（不同规模）医生模型全实验流水线。

单独跑两组不同参数规模的 Llama：
  - Llama3.1-8B-Instruct-bnb
  - Llama3.2-3B-Instruct
患者模型固定 Qwen2.5-7B，Expert 与主实验一致。

用法（在项目根目录执行）:
    python run_multiscale.py
    python run_multiscale.py --only MedDG
    python run_multiscale.py --force
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models")

# ============ 模型路径（统一在 models/ 下，可用环境变量覆盖） ============
QWEN = os.environ.get("QWEN_MODEL", os.path.join(MODELS, "Qwen2.5-7B-Instruct"))
LLAMA_BNB = os.environ.get("LLAMA_BNB_MODEL", os.path.join(MODELS, "Llama3.1-8B-Instruct-bnb"))
LLAMA_32_3B = os.environ.get("LLAMA_32_3B_MODEL", os.path.join(MODELS, "Llama3.2-3B-Instruct"))
PATIENT_MODEL = QWEN          # 患者模型固定 Qwen2.5
BGE = os.environ.get("BGE_MODEL", os.path.join(MODELS, "bge-large-zh-v1.5"))
SEED = 42
OUT_ROOT = os.environ.get("GIAQ_OUT_ROOT", "./results_multiscale")

DOCTOR_MODELS = {
    "Llama3.1-8B-bnb": LLAMA_BNB,
    "Llama3.2-3B": LLAMA_32_3B,
}

# ============ 数据集（全量测试集） ============
DATASETS = {
    "MedDG": ("./datasets/Amb-MedDG", "Amb-MedDG_test_facts_numbered.jsonl"),
    "DialMed": ("./datasets/Amb-DialMed", "Amb-DialMed_test_facts_numbered.jsonl"),
}

# ============ 主实验 Expert ============
EXPERTS = [
    "CandidateExpert",
]


def build_job(dataset, expert, doctor_tag):
    data_dir, dev_file = DATASETS[dataset]
    doctor_path = DOCTOR_MODELS[doctor_tag]
    out_dir = f"{OUT_ROOT}/{dataset}-GIAQ-{doctor_tag}-{expert}-{SEED}"
    os.makedirs(out_dir, exist_ok=True)
    cmd = [
        sys.executable, "-u", "src/run.py",
        "--expert_class", expert,
        "--expert_model", doctor_path,
        "--expert_model_question_generator", doctor_path,
        "--patient_model", PATIENT_MODEL,
        "--embedding_model", BGE,
        "--data_dir", data_dir,
        "--dev_filename", dev_file,
        "--output_filename", f"{out_dir}/results.jsonl",
        "--log_filename", f"{out_dir}/log.log",
        "--history_log_filename", f"{out_dir}/history_log.log",
        "--detail_log_filename", f"{out_dir}/detail_log.log",
        "--message_log_filename", f"{out_dir}/message_log.log",
        "--seed", str(SEED),
    ]
    return cmd, f"{out_dir}/results.jsonl"


def count_lines(path):
    """统计文件有效行数（文件不存在返回 0）。"""
    if not os.path.exists(path):
        return 0
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def is_completed(data_dir, dev_file, results_path):
    """结果行数达到数据集样本数才算跑完；否则由 src/run.py 断点续跑。"""
    total = count_lines(os.path.join(data_dir, dev_file))
    done = count_lines(results_path)
    return total > 0 and done >= total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=list(DATASETS), default=None,
                    help="只跑指定数据集（默认全部）")
    ap.add_argument("--doctor", nargs="+", choices=list(DOCTOR_MODELS), default=None,
                    help="医生模型（可多个，默认两个都跑）")
    ap.add_argument("--force", action="store_true",
                    help="已有结果也强制重跑")
    args = ap.parse_args()

    datasets = [args.only] if args.only else list(DATASETS)
    doctors = args.doctor if args.doctor else list(DOCTOR_MODELS)
    jobs = [(ds, ex, dr) for ds in datasets for dr in doctors for ex in EXPERTS]

    print(f"共 {len(jobs)} 个实验: {datasets} × {doctors} × {EXPERTS}")
    print(f"患者模型固定: {PATIENT_MODEL} | BGE: {BGE} | seed: {SEED}\n")

    failed = []
    t0 = time.time()
    for i, (ds, ex, dr) in enumerate(jobs, 1):
        cmd, done_marker = build_job(ds, ex, dr)
        data_dir, dev_file = DATASETS[ds]
        if not args.force and is_completed(data_dir, dev_file, done_marker):
            print(f"[{i}/{len(jobs)}] SKIP {ds}-{dr}-{ex}（已跑完，--force 可重跑）")
            continue
        print("=" * 70)
        print(f"[{i}/{len(jobs)}] RUN {ds} - 医生:{dr} - {ex}")
        print(" ".join(cmd))
        print("=" * 70, flush=True)
        ret = subprocess.call(cmd, cwd=ROOT)
        if ret != 0:
            print(f"[FAIL] {ds}-{dr}-{ex} 退出码 {ret}\n")
            failed.append((ds, dr, ex, ret))
        else:
            print(f"[DONE] {ds}-{dr}-{ex}\n")

    print("\n" + "=" * 70)
    print(f"流水线结束，总耗时 {(time.time() - t0) / 60:.1f} 分钟")
    if failed:
        print("失败实验：")
        for ds, dr, ex, ret in failed:
            print(f"  - {ds}-{dr}-{ex} (exit={ret})")
        sys.exit(1)
    print("全部成功")


if __name__ == "__main__":
    main()

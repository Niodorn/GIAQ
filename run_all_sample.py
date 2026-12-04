# -*- coding: utf-8 -*-
"""
正式全实验流水线。

矩阵：4 个数据集切片 × Expert × 医生模型（默认 Llama-3.1-8B + Qwen2.5-7B 都跑）。
- 医生模型（expert / expert_model_question_generator）：命令行指定，默认两个都跑
- 患者模型固定 Qwen2.5-7B
- 数据集：Amb-MedDG / Amb-DialMed 
- HuatuoII-o1 / DS-R1-Distill-Llama-8B 只跑 BaseExpert（其余 Expert 不跑）

用法（在项目根目录执行）:
    python run_all_sample.py                          # 两个医生模型全跑
    python run_all_sample.py --doctor Llama3.1-8B     # 只跑 Llama 医生
    python run_all_sample.py --doctor Qwen2.5-7B      # 只跑 Qwen 医生
    python run_all_sample.py --only MedDG-dis          # 只跑离散选项实验

其他参数:
    --only MedDG         只跑 MedDG 数据集（含 MedDG-dis）
    --only DialMed       只跑 DialMed 数据集（含 DialMed-dis）
    --force              已有结果也强制重跑（默认跳过，可断点续跑）

说明:
- 模型统一放在项目根目录 models/ 下，可用环境变量覆盖。
- BGE 不再需要 export，走 --embedding_model 参数。
- KAGExpert / MedDXExpert 每次运行会自动重启 LightRAG 双服务，
  并自动清空对应数据集的 KAG LLM 响应缓存，串行流水线下不会串缓存。
- 中途失败不影响后续实验，结束时统一汇总失败清单。
- AS / AS2 消融实验见 run_ablation.py；多尺度模型见 run_multiscale.py。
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
LLAMA = os.environ.get("LLAMA_MODEL", os.path.join(MODELS, "Llama3.1-8B-Instruct"))
HUATUO = os.environ.get("HUATUO_MODEL", os.path.join(MODELS, "HuatuoII-o1"))
DSR1 = os.environ.get("DSR1_MODEL", os.path.join(MODELS, "DS-R1-Distill-Llama-8B"))
PATIENT_MODEL = QWEN          # 患者模型固定 Qwen2.5
BGE = os.environ.get("BGE_MODEL", os.path.join(MODELS, "bge-large-zh-v1.5"))
SEED = 42
OUT_ROOT = os.environ.get("GIAQ_OUT_ROOT", "./results")

DOCTOR_MODELS = {
    "Llama3.1-8B": LLAMA,
    "Qwen2.5-7B": QWEN,
    "HuatuoII-o1": HUATUO,
    "DS-R1-Distill-Llama-8B": DSR1,
}

# 仅跑 BaseExpert 的医生模型
BASE_ONLY_DOCTORS = {"HuatuoII-o1", "DS-R1-Distill-Llama-8B"}

# ============ 数据集（全量测试集） ============
DATASETS = {
    "MedDG": ("./datasets/Amb-MedDG", "Amb-MedDG_test_facts_numbered.jsonl"),
    "DialMed": ("./datasets/Amb-DialMed", "Amb-DialMed_test_facts_numbered.jsonl"),
}

# ============ 主实验 Expert（AS / AS2 已移到 run_ablation.py） ============
EXPERTS = [
    "CandidateExpert",
]


def build_job(dataset, expert, doctor_tag):
    data_dir, dev_file = DATASETS[dataset]
    doctor_path = DOCTOR_MODELS[doctor_tag]
    # 每个实验独立文件夹：{数据集}-GIAQ-{医生模型}-{Expert}-{seed}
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
    ap.add_argument("--doctor", nargs="+", choices=list(DOCTOR_MODELS), default=None,
                    help="医生模型（可多个，默认全部；HuatuoII/DS-R1 只跑 BaseExpert）")
    ap.add_argument("--only", choices=list(DATASETS), default=None,
                    help="只跑指定数据集（默认全部 4 个）")
    ap.add_argument("--force", action="store_true",
                    help="已有结果也强制重跑")
    args = ap.parse_args()

    datasets = [args.only] if args.only else list(DATASETS)
    doctors = args.doctor if args.doctor else list(DOCTOR_MODELS)
    jobs = []
    for ds in datasets:
        for dr in doctors:
            experts = ["BaseExpert"] if dr in BASE_ONLY_DOCTORS else EXPERTS
            jobs.extend((ds, ex, dr) for ex in experts)

    print(f"共 {len(jobs)} 个实验: {datasets} × {doctors} × Expert")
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

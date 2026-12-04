import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from configs.paths import DEFAULT_LLM_MODEL, DATASETS_DIR, BGE_MODEL_PATH


def get_args():
    parser = argparse.ArgumentParser(description="Run the benchmark with specified configurations.")
    parser.add_argument('--expert_module', type=str, default='expert',
                        help='file name where the expert class is implemented.')
    parser.add_argument('--expert_class', type=str, default='CandidateExpert',
                        help='Expert class name to use for the benchmark.')
    parser.add_argument('--expert_model', type=str, default=DEFAULT_LLM_MODEL,
                        help='Expert model name to use for the benchmark, can be a local model or a Huggingface model.')
    parser.add_argument('--expert_model_question_generator', type=str,
                        default=DEFAULT_LLM_MODEL,
                        help='You can set a separate model for the follow-up question generator, can be a local model or a Huggingface model.')

    parser.add_argument('--patient_module', type=str, default='patient',
                        help='file name where the patient class is implemented.')
    parser.add_argument('--patient_class', type=str, default='FactSelectPatient',
                        help='Patient class name to use for the benchmark.')
    parser.add_argument('--patient_model', type=str, default=DEFAULT_LLM_MODEL,
                        help='Patient model name to use for the benchmark, can be a local model or a Huggingface model.')

    parser.add_argument('--embedding_model', type=str, default=BGE_MODEL_PATH,
                        help='BGE embedding model path (GIAQ 语义匹配 / LightRAG 服务共用)。设置后自动写入环境变量 BGE_MODEL_PATH 传递给子服务。')

    parser.add_argument('--data_dir', type=str, default=DATASETS_DIR,
                        help='Directory containing the development data files.')
    parser.add_argument('--dev_filename', type=str, default='Amb-DialMed_test_facts_numbered.jsonl',
                        help='Filename for development data.')

    parser.add_argument('--output_filename', type=str, default="./results/results.jsonl")

    parser.add_argument("--max_questions", type=int, default=10)

    parser.add_argument('--log_filename', type=str, default='./results/log.log',
                        help='Filename for logging general benchmark results.')
    parser.add_argument('--history_log_filename', type=str, default='./results/history_log.log',
                        help='Filename for logging interaction history, will not log if None.')
    parser.add_argument('--detail_log_filename', type=str, default='./results/detail_log.log',
                        help='Filename for logging detailed prompts and response on abstention, will not log if None.')
    parser.add_argument('--message_log_filename', type=str, default='./results/message_log.log',
                        help='Filename for logging messages passed into API calls, will not log if None.')

    parser.add_argument('--rationale_generation', action='store_true', help='Generate rationales for the choices.')
    parser.add_argument('--self_consistency', type=int, default=1,
                        help='Number of times to run the self-consistency check.')
    parser.add_argument('--abstain_threshold', type=float, default=4.0,
                        help='Threshold for abstaining from making a choice.')
    parser.add_argument('--independent_modules', action='store_true',
                        help='Cognitive modules within the Expert dont see previous convo.')

    parser.add_argument('--use_api', type=str, default=None, help='Use an API for generating responses.',
                        choices=[''])  # compatible with the OpenAI API for now
    parser.add_argument('--temperature', type=float, default=None, help='Temperature for sampling from the model.')
    parser.add_argument('--top_p', type=float, default=None, help='Top p value for nucleus sampling.')

    parser.add_argument('--max_tokens', type=int, default=2000, help='Maximum number of tokens to generate.')
    parser.add_argument('--top_logprobs', type=int, default=0, help='Number of top logprobs to return.')
    parser.add_argument('--api_account', type=str, default="deepseek",
                        help='API keys are stored in keys.py, api_account is the name of the key.')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility.')
    parser.add_argument('--candidate_pool_size', type=int, default=5,
                        help='候选问题池大小（仅 CandidateExpert 使用）。')
    args = parser.parse_args()
    # embedding 模型走与 model 相同的参数模式：写入环境变量，
    # 主进程（expert_functions_giaq）与子服务（9001/8079）都从该环境变量读取
    os.environ["BGE_MODEL_PATH"] = args.embedding_model
    if args.log_filename: os.makedirs(os.path.dirname(args.log_filename), exist_ok=True)
    if args.history_log_filename: os.makedirs(os.path.dirname(args.history_log_filename), exist_ok=True)
    if args.detail_log_filename: os.makedirs(os.path.dirname(args.detail_log_filename), exist_ok=True)
    if args.message_log_filename: os.makedirs(os.path.dirname(args.message_log_filename), exist_ok=True)
    return args

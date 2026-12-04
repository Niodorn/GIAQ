"""
MedDXAgent 原版决策函数 — 完全保留 DDxDriver FixedChoice 编排逻辑。
精确适配自 meddxagent-main/ddxdriver/ 下的 ddxdrivers/fixed_choice.py 和相关 prompt 文件。
（与正式服务器版 PRGC-MedDX-old 的 expert_functions_meddx.py 一致，仅调整包内导入路径。）
"""
import logging
import os
import re
import sys

# src/ 加入 sys.path，使顶层模块（expert_basics / helper）可扁平导入
_SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import expert_basics
from helper import get_response
from extra_scripts.meddx.meddx_prompts import (
    MEDDX_DRIVER_SYSTEM,
    MEDDX_DRIVER_USER_TEMPLATE,
    MEDDX_AGENT_DESCRIPTIONS,
    MEDDX_HISTORY_SYSTEM,
    MEDDX_HISTORY_USER_TEMPLATE,
    MEDDX_DIAGNOSIS_SYSTEM,
    MEDDX_DIAGNOSIS_USER_TEMPLATE,
    MEDDX_PROFILE_SYSTEM,
    MEDDX_PROFILE_USER_TEMPLATE,
)


def log_info(message, logger_name="message_logger", print_to_std=False, mode="info"):
    logger = logging.getLogger(logger_name)
    if logger:
        if mode == "error": logger.error(message)
        elif mode == "warning": logger.warning(message)
        else: logger.info(message)
    if print_to_std: print(message + "\n")


# ============================================================
# 患者画像压缩 — 完全对应原版 dialogue_to_patient_profile()
# ============================================================
def dialogue_to_patient_profile(dialogue_history_text, initial_info, current_profile, **kwargs):
    """用 LLM 将对话历史压缩为患者画像（匹配原版）。"""
    if not dialogue_history_text:
        return current_profile or ""

    model_name = kwargs.get("model_name", "")
    use_api = kwargs.get("use_api", None)
    use_vllm = kwargs.get("use_vllm", False)
    temperature = kwargs.get("temperature", None)
    max_tokens = kwargs.get("max_tokens", 500)
    top_p = kwargs.get("top_p", None)
    top_logprobs = kwargs.get("top_logprobs", 0)

    # 构建 initial_info 段
    initial_info_section = ""
    if initial_info:
        initial_info_section = f"Initial Patient Information:\n{initial_info}"

    # 构建 current_profile 段（增量更新）
    current_profile_section = ""
    if current_profile:
        current_profile_section = f"\nCurrent Patient Profile:\n{current_profile}\n"

    user_prompt = MEDDX_PROFILE_USER_TEMPLATE.format(
        initial_info=initial_info_section,
        dialogue_history=dialogue_history_text,
        current_profile=current_profile_section,
    )

    messages = [
        {"role": "system", "content": MEDDX_PROFILE_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    response_text, _, usage = get_response(
        messages,
        model_name=model_name,
        use_vllm=use_vllm,
        use_api=use_api,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_logprobs=top_logprobs,
    )

    log_info(f"[MedDX Profile] generated profile:\n{response_text}")
    return (response_text or current_profile or "").strip()


# ============================================================
# DDxDriver 编排器核心 — 完全对应 FixedChoice.step()
# ============================================================
def meddx_ddxdriver_step(ddxdriver_state, **kwargs):
    """
    执行 DDxDriver 一步编排（对应 FixedChoice.step()）。

    ddxdriver_state 字段：
        agent_order: list[str]   - agent 调用顺序（默认 ["history_taking"]，RAG 已移除）
        agent_order_idx: int     - 当前 agent 索引
        patient_profile: str     - LLM 压缩后的患者画像
        turn_counter: int        - 当前轮次
        max_turns: int           - 最大轮次
        pred_ddxs: list          - 之前的 DDx
        conversation_goals: str  - 上一轮的对话目标
        diagnosis_instructions: str - 上一轮的诊断指令
        new_dialogue_available: bool
        previous_agent: str
        agent_prompt_length: int
    """
    model_name = kwargs.get("model_name", "")
    use_api = kwargs.get("use_api", None)
    use_vllm = kwargs.get("use_vllm", False)
    temperature = kwargs.get("temperature", None)
    max_tokens = kwargs.get("max_tokens", 2000)
    top_p = kwargs.get("top_p", None)
    top_logprobs = kwargs.get("top_logprobs", 0)

    agent_order = ddxdriver_state["agent_order"]
    agent_order_idx = ddxdriver_state["agent_order_idx"]
    turn_counter = ddxdriver_state["turn_counter"]
    max_turns = ddxdriver_state["max_turns"]
    patient_profile = ddxdriver_state.get("patient_profile", "")
    agent_prompt_length = ddxdriver_state.get("agent_prompt_length", 5)

    # --- LLM 自己判断该问还是该诊（解析 driver_raw 中的 AGENT: xxx） ---
    # agent_turn 在下面从 LLM 输出解析出来，旧 agent_order 不再使用

    total_usage = {"input_tokens": 0, "output_tokens": 0}
    max_tokens_dx = min(max_tokens, 256)

    # --- 构建 Available Information（对应 get_fixed_choice_user_prompt） ---
    patient_state = kwargs.get("patient_state", {})
    inquiry = kwargs.get("inquiry", "")
    options_dict = kwargs.get("options_dict", {})
    initial_info = patient_state.get("initial_info", "")

    # 构建对话历史文本
    interaction_history = patient_state.get("interaction_history", [])
    dialogue_lines = []
    for qa in interaction_history:
        if qa.get("question"):
            dialogue_lines.append(f"Doctor: {qa['question']}")
        if qa.get("answer"):
            dialogue_lines.append(f"Patient: {qa['answer']}")
    dialogue_history_text = "\n".join(dialogue_lines) if dialogue_lines else ""

    # 构建诊断选项列表（原版格式）
    options_list = list(options_dict.values())

    # 按原版 get_fixed_choice_user_prompt 格式组装 Available Information
    info_parts = []
    if initial_info:
        info_parts.append(f"Patient Initial Information:\n{initial_info}")
    if patient_profile:
        info_parts.append(f"Patient Profile:\n{patient_profile}")
    if dialogue_history_text:
        info_parts.append(f"Dialogue History:\n{dialogue_history_text}")
    if options_list:
        options_str = ", ".join(options_list)
        info_parts.append(
            "You may only choose diagnoses from the following list of diagnosis options "
            "(which may include synonyms/related diseases), using the exact disease terminology below:\n"
            f"Diagnosis Options:\n{options_str}"
        )
    available_info = "\n\n".join(info_parts)

    # --- 生成 agent_prompt（对应原版 DDxDriver 编排 LLM 调用） ---
    hx_desc = MEDDX_AGENT_DESCRIPTIONS["history_taking"]
    dx_desc = MEDDX_AGENT_DESCRIPTIONS["diagnosis"]
    hx_prompt_template = hx_desc["prompt"].format(agent_prompt_length=agent_prompt_length)
    dx_prompt_template = dx_desc["prompt"].format(agent_prompt_length=agent_prompt_length)

    driver_user_prompt = MEDDX_DRIVER_USER_TEMPLATE.format(
        hx_prompt=hx_prompt_template,
        dx_prompt=dx_prompt_template,
        available_info=available_info,
    )

    driver_messages = [
        {"role": "system", "content": MEDDX_DRIVER_SYSTEM},
        {"role": "user", "content": driver_user_prompt},
    ]

    driver_raw, _, driver_usage = get_response(
        driver_messages,
        model_name=model_name,
        use_vllm=use_vllm,
        use_api=use_api,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_logprobs=top_logprobs,
    )

    total_usage["input_tokens"] += driver_usage.get("input_tokens", 0)
    total_usage["output_tokens"] += driver_usage.get("output_tokens", 0)

    # --- 解析 LLM 输出：AGENT: xxx  / PROMPT: xxx ---
    agent_match = re.search(r'AGENT:\s*(history_taking|diagnosis)', (driver_raw or ""), re.IGNORECASE)
    prompt_match = re.search(r'PROMPT:\s*(.*)', (driver_raw or ""), re.DOTALL | re.IGNORECASE)

    if agent_match:
        agent_turn = agent_match.group(1).lower().strip()
    else:
        # 兜底：超过 max_turns 强制诊断，否则默认问诊
        agent_turn = "diagnosis" if turn_counter >= max_turns else "history_taking"
    agent_prompt = prompt_match.group(1).strip() if prompt_match else (driver_raw or "")

    log_info(f"[DDxDriver] turn={turn_counter}, agent={agent_turn}, raw={driver_raw}")

    # 更新状态
    ddxdriver_state["agent_order_idx"] = (agent_order_idx + 1) % len(agent_order)
    ddxdriver_state["previous_agent"] = agent_turn
    ddxdriver_state["turn_counter"] = turn_counter + 1

    # --- 调用对应 Agent ---
    if agent_turn == "history_taking":
        ddxdriver_state["conversation_goals"] = agent_prompt
        ddxdriver_state["new_dialogue_available"] = True

        question, hx_usage = _history_taking_step(
            patient_state=patient_state,
            conversation_goals=agent_prompt,
            dialogue_history_text=dialogue_history_text,
            model_name=model_name,
            use_api=use_api,
            use_vllm=use_vllm,
            temperature=temperature,
            max_tokens=max_tokens_dx,
            top_p=top_p,
            top_logprobs=top_logprobs,
        )
        total_usage["input_tokens"] += hx_usage["input_tokens"]
        total_usage["output_tokens"] += hx_usage["output_tokens"]

        return {
            "type": "question",
            "question": question,
            "state": ddxdriver_state,
            "usage": total_usage,
            "dialogue_history_text": dialogue_history_text,
        }

    elif agent_turn == "diagnosis":
        ddxdriver_state["diagnosis_instructions"] = agent_prompt

        letter_choice, dx_usage = diagnosis_step(
            patient_state=patient_state,
            patient_profile=patient_profile,
            diagnosis_instructions=agent_prompt,
            options_dict=options_dict,
            model_name=model_name,
            use_api=use_api,
            use_vllm=use_vllm,
            temperature=temperature,
            max_tokens=max_tokens_dx,
            top_p=top_p,
            top_logprobs=top_logprobs,
        )
        total_usage["input_tokens"] += dx_usage["input_tokens"]
        total_usage["output_tokens"] += dx_usage["output_tokens"]

        return {
            "type": "choice",
            "letter_choice": letter_choice,
            "state": ddxdriver_state,
            "usage": total_usage,
            "dialogue_history_text": dialogue_history_text,
        }

    else:
        raise ValueError(f"Unknown agent type: {agent_turn}")


# ============================================================
# HistoryTaking Agent — 完全对应原版 get_history_taking_*_prompt
# ============================================================
def _history_taking_step(patient_state, conversation_goals, dialogue_history_text, **kwargs):
    """MedDX 原版 HistoryTaking Agent — 使用 DDxDriver 生成的 conversation_goals 提问"""
    model_name = kwargs.get("model_name", "")
    use_api = kwargs.get("use_api", None)
    use_vllm = kwargs.get("use_vllm", False)
    temperature = kwargs.get("temperature", None)
    max_tokens = kwargs.get("max_tokens", 256)
    top_p = kwargs.get("top_p", None)
    top_logprobs = kwargs.get("top_logprobs", 0)

    initial_info = patient_state.get("initial_info", "")

    # 原版格式：patient_initial_info 段
    patient_initial_info_section = ""
    if initial_info:
        patient_initial_info_section = f"Initial Patient Information:\n{initial_info}"

    # 原版格式：conversation_goals 段
    goals_section = ""
    if conversation_goals:
        goals_section = f"\nSuggested Conversation Goals:\n{conversation_goals}\n"

    # 原版格式：dialogue_history 段
    history_section = ""
    if dialogue_history_text:
        history_section = f"\nDialogue history:\n{dialogue_history_text}\n"

    user_prompt = MEDDX_HISTORY_USER_TEMPLATE.format(
        patient_initial_info=patient_initial_info_section,
        conversation_goals=goals_section,
        dialogue_history=history_section,
    )

    messages = [
        {"role": "system", "content": MEDDX_HISTORY_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    response_text, _, usage = get_response(
        messages,
        model_name=model_name,
        use_vllm=use_vllm,
        use_api=use_api,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_logprobs=top_logprobs,
    )

    question = (response_text or "Could you tell me more about your symptoms?").strip()

    # 如果回答 "None"，生成一个通用问题
    if question.lower() == "none":
        question = "Could you provide any additional details about your symptoms?"

    log_info(f"[MedDX HistoryTaking] question: {question}")
    return question, usage


# ============================================================
# Diagnosis Agent — 基于原版 get_ddx_system/user_prompt 适配单选
# ============================================================
def diagnosis_step(patient_state, patient_profile, diagnosis_instructions, options_dict, **kwargs):
    """MedDX Diagnosis Agent — 使用 DDxDriver 生成的 diagnosis_instructions 诊断"""
    model_name = kwargs.get("model_name", "")
    use_api = kwargs.get("use_api", None)
    use_vllm = kwargs.get("use_vllm", False)
    temperature = kwargs.get("temperature", None)
    max_tokens = kwargs.get("max_tokens", 256)
    top_p = kwargs.get("top_p", None)
    top_logprobs = kwargs.get("top_logprobs", 0)

    if not patient_profile:
        patient_profile = _build_patient_profile(patient_state)

    # 构建 instructions 段
    instructions_section = ""
    if diagnosis_instructions:
        instructions_section = f"Suggested Diagnosis Instructions:\n{diagnosis_instructions}"

    # 构建选项文本
    options_lines = [f"{l}: {d}" for l, d in options_dict.items()]
    options_text = "\n".join(options_lines)

    user_prompt = MEDDX_DIAGNOSIS_USER_TEMPLATE.format(
        diagnosis_instructions=instructions_section,
        patient_profile=patient_profile,
        options_text=options_text,
    )

    messages = [
        {"role": "system", "content": MEDDX_DIAGNOSIS_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]

    response_text, _, usage = get_response(
        messages,
        model_name=model_name,
        use_vllm=use_vllm,
        use_api=use_api,
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_logprobs=top_logprobs,
    )

    log_info(f"[MedDX Diagnosis] raw DDx response: {response_text}")

    # 从 DDx 排名中提取 TOP1 疾病名，映射到选项字母
    letter_choice = _parse_top1_from_ddx(response_text or "", options_dict)
    return letter_choice, usage


# ============================================================
# 辅助函数
# ============================================================

def _parse_top1_from_ddx(ddx_text, options_dict):
    """从 DDx 排名中提取 TOP1 疾病名，映射到选项字母。
    输入格式: "1. Disease Name" 或 "1. Disease Name\\n2. Disease Name..."
    返回: 字母 "A"/"B"/"C"/"D" 或 None
    """
    if not ddx_text:
        return None
    # 提取第一行排名
    match = re.search(r'^\s*1\.?\s*(.+?)(?:\n|$)', ddx_text.strip())
    if not match:
        return None
    top1_disease = match.group(1).strip().rstrip('.').strip()
    log_info(f"[MedDX Diagnosis] TOP1 disease (raw): {top1_disease}")

    # 剥离 A:/B:/C:/D: 前缀和中文冒号变体
    top1_clean = re.sub(r'^[A-D]\s*[:：]\s*', '', top1_disease).strip()

    # 在 options_dict 中找最匹配的（优先匹配 clean 版本）
    for letter, disease in options_dict.items():
        if top1_clean in disease or disease in top1_clean:
            log_info(f"[MedDX Diagnosis] Matched letter: {letter} via clean={top1_clean}")
            return letter

    # 回退：用原始 top1 再试一次
    for letter, disease in options_dict.items():
        if top1_disease in disease or disease in top1_disease:
            log_info(f"[MedDX Diagnosis] Matched letter: {letter} via raw={top1_disease}")
            return letter
    return None


def _build_patient_profile(patient_state):
    """规则拼接患者画像（兜底用）"""
    parts = []
    initial_info = patient_state.get("initial_info", "")
    if initial_info:
        parts.append(initial_info)
    for qa in patient_state.get("interaction_history", []):
        if qa.get("question"):
            parts.append(f"- {qa['question']}")
        if qa.get("answer"):
            parts.append(f"  {qa['answer']}")
    return "\n".join(parts) if parts else "No patient information available."


def init_ddxdriver_state(agent_order=None, max_turns=None, agent_prompt_length=5):
    """初始化 DDxDriver 状态"""
    if agent_order is None:
        agent_order = ["history_taking"]
    return {
        "agent_order": agent_order,
        "agent_order_idx": 0,
        "patient_profile": "",
        "turn_counter": 0,
        "max_turns": max_turns if max_turns is not None else len(agent_order),
        "pred_ddxs": [],
        "conversation_goals": "",
        "diagnosis_instructions": "",
        "new_dialogue_available": False,
        "previous_agent": "",
        "agent_prompt_length": agent_prompt_length,
    }

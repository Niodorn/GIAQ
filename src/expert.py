import random
import expert_functions
import expert_functions_giaq
import expert_basics
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import prompts

class Expert:
    """
    Expert system skeleton
    """
    def __init__(self, args, inquiry, options):
        # Initialize the expert with necessary parameters and the initial context or inquiry
        self.args = args
        self.inquiry = inquiry
        self.options = options

    def respond(self, patient_state):
        # Decision-making based on the initial information, history of interactions, current inquiry, and options
        raise NotImplementedError
    
    def ask_question(self, patient_state, prev_messages):
        # Generate a question based on the current patient state
        kwargs = {
            "patient_state": patient_state,
            "inquiry": self.inquiry,
            "options_dict": self.options,
            "messages": prev_messages,
            "independent_modules": self.args.independent_modules,
            "model_name": self.args.expert_model_question_generator,
            "use_api": self.args.use_api,
            "temperature": self.args.temperature,
            "max_tokens": self.args.max_tokens,
            "top_p": self.args.top_p,
            "top_logprobs": self.args.top_logprobs,
            "api_account": self.args.api_account
        }
        return expert_functions.question_generation(**kwargs)
    def ask_question_guided(self, patient_state, prev_messages,medicine_list,disease_list):
        # Generate a question based on the current patient state
        kwargs = {
            "disease_list":disease_list,
            "medicine_list":medicine_list,
            "patient_state": patient_state,
            "inquiry": self.inquiry,
            "options_dict": self.options,
            "messages": prev_messages,
            "independent_modules": self.args.independent_modules,
            "model_name": self.args.expert_model_question_generator,
            "use_api": self.args.use_api,
            "temperature": self.args.temperature,
            "max_tokens": self.args.max_tokens,
            "top_p": self.args.top_p,
            "top_logprobs": self.args.top_logprobs,
            "api_account": self.args.api_account
        }
        return expert_functions.question_generation_guided(**kwargs)

    def get_abstain_kwargs(self, patient_state):
        kwargs = {
            "max_depth": self.args.max_questions,
            "patient_state": patient_state,
            "rationale_generation": self.args.rationale_generation,
            "inquiry": self.inquiry,
            "options_dict": self.options,
            "abstain_threshold": self.args.abstain_threshold,
            "self_consistency": self.args.self_consistency,
            "model_name": self.args.expert_model,
            "use_api": self.args.use_api,
            "temperature": self.args.temperature,
            "max_tokens": self.args.max_tokens,
            "top_p": self.args.top_p,
            "top_logprobs": self.args.top_logprobs,
            "api_account": self.args.api_account
        }
        return kwargs


class BaseExpert(Expert):
    def respond(self, patient_state):
        kwargs = self.get_abstain_kwargs(patient_state)
        abstain_response_dict = expert_functions.baseCoT_abstention_decision(**kwargs)
        if abstain_response_dict["abstain"] == False:
            return {
                "type": "choice",
                "letter_choice": abstain_response_dict["letter_choice"],
                "confidence": abstain_response_dict["confidence"],
                "usage": abstain_response_dict["usage"]
            }

        question_response_dict = self.ask_question(patient_state, abstain_response_dict["messages"])
        abstain_response_dict["usage"]["input_tokens"] += question_response_dict["usage"]["input_tokens"]
        abstain_response_dict["usage"]["output_tokens"] += question_response_dict["usage"]["output_tokens"]
        return {
            "type": "question",
            "question": question_response_dict["atomic_question"],
            "letter_choice": abstain_response_dict["letter_choice"],
            "confidence": abstain_response_dict["confidence"],
            "usage": abstain_response_dict["usage"]
        }

class ScaleExpert(Expert):
    def respond(self, patient_state):
        # Decision-making based on the initial information, history of interactions, current inquiry, and options
        kwargs = self.get_abstain_kwargs(patient_state)
        abstain_response_dict = expert_functions.scale_abstention_decision(**kwargs)
        if abstain_response_dict["abstain"] == False:
            return {
                "type": "choice",
                "letter_choice": abstain_response_dict["letter_choice"],
                "confidence": abstain_response_dict["confidence"],
                "usage": abstain_response_dict["usage"]
            }

        question_response_dict = self.ask_question(patient_state, abstain_response_dict["messages"])
        abstain_response_dict["usage"]["input_tokens"] += question_response_dict["usage"]["input_tokens"]
        abstain_response_dict["usage"]["output_tokens"] += question_response_dict["usage"]["output_tokens"]
        return {
            "type": "question",
            "question": question_response_dict["atomic_question"],
            "letter_choice": abstain_response_dict["letter_choice"],
            "confidence": abstain_response_dict["confidence"],
            "usage": abstain_response_dict["usage"]
        }

class KAGExpert(Expert):
    """KAG/LightRAG Expert — 完全复用 BaseExpert 逻辑，仅底层 API 走本地 KAG (http://127.0.0.1:8079/v1)。"""
    def respond(self, patient_state):
        kwargs = self.get_abstain_kwargs(patient_state)
        # 模型名由 --expert_model 决定，透传给本地 KAG/LightRAG 服务（无需重启服务）
        kwargs["model_name"] = self.args.expert_model
        kwargs["use_api"] = "kag"
        abstain_response_dict = expert_functions.baseCoT_abstention_decision(**kwargs)
        if abstain_response_dict["abstain"] == False:
            return {
                "type": "choice",
                "letter_choice": abstain_response_dict["letter_choice"],
                "confidence": abstain_response_dict["confidence"],
                "usage": abstain_response_dict["usage"]
            }

        question_response_dict = self._kag_ask_question(patient_state, abstain_response_dict["messages"])
        abstain_response_dict["usage"]["input_tokens"] += question_response_dict["usage"]["input_tokens"]
        abstain_response_dict["usage"]["output_tokens"] += question_response_dict["usage"]["output_tokens"]
        return {
            "type": "question",
            "question": question_response_dict["atomic_question"],
            "letter_choice": abstain_response_dict["letter_choice"],
            "confidence": abstain_response_dict["confidence"],
            "usage": abstain_response_dict["usage"]
        }

    def _kag_ask_question(self, patient_state, prev_messages):
        """提问阶段也走 KAG API。"""
        task_prompt = prompts.expert_system["atomic_question"]
        patient_info = patient_state["initial_info"]
        conv_log = '\n'.join([
            f"{prompts.expert_system['question_word']}: {qa['question']}\n{prompts.expert_system['answer_word']}: {qa['answer']}"
            for qa in patient_state["interaction_history"]])
        prompt = prompts.expert_system["curr_template"].format(
            patient_info, conv_log if conv_log != '' else 'None',
            self.inquiry, "", task_prompt)

        messages = [
            {"role": "system", "content": prompts.expert_system["meditron_system_msg"]},
            {"role": "user", "content": prompt}
        ]
        response_text, atomic_question, num_tokens = expert_basics.expert_response_question(
            messages,
            model_name=self.args.expert_model,
            use_api="kag",
            temperature=self.args.temperature,
            max_tokens=self.args.max_tokens,
            top_p=self.args.top_p,
            top_logprobs=self.args.top_logprobs,
        )
        messages.append({"role": "assistant", "content": atomic_question})
        return {
            "atomic_question": atomic_question,
            "messages": messages,
            "usage": num_tokens,
        }


class CandidateExpert(Expert):
    """动态候选问题专家 — 薄壳，核心逻辑在 expert_functions_giaq.candidate_abstention_decision。"""

    def __init__(self, args, inquiry, options):
        super().__init__(args, inquiry, options)
        self.candidate_pool = []          # [{"direction": ..., "question": ...}]
        self.asked_directions = set()     # 已提问方向

    def respond(self, patient_state):
        kwargs = self.get_abstain_kwargs(patient_state)
        # patient_state 和 abstain_threshold 显式传入，从 kwargs 中移除避免重复
        abstain_threshold = kwargs.pop("abstain_threshold", None)
        kwargs.pop("patient_state", None)
        return expert_functions_giaq.candidate_abstention_decision(
            self,
            patient_state=patient_state,
            candidate_pool_state={"pool": self.candidate_pool},
            asked_directions_state={"directions": self.asked_directions},
            abstain_threshold=abstain_threshold,
            **kwargs
        )

class ASCandidateExpert(Expert):
    """消融实验 Expert — Scale 的提问/信心 + CandidatePRG 的 KG 决策注入。

    - 提问模块：与 ScaleExpert 一致（base `ask_question`）
    - 信心决策：与 ScaleExpert 一致（Likert scale `scale_abstention_decision`）
    - 最终决策：与 CandidateExpert 一致（`curr_template_PRG` 含 KG 注入）
    - KG 启用条件：实体数 >= 2（与 CandidateExpert 一致）
    """
    def respond(self, patient_state):
        kwargs = self.get_abstain_kwargs(patient_state)
        abstain_response_dict = expert_functions_giaq.ascandidate_abstention_decision(**kwargs)
        if abstain_response_dict["abstain"] == False:
            return {
                "type": "choice",
                "letter_choice": abstain_response_dict["letter_choice"],
                "confidence": abstain_response_dict["confidence"],
                "usage": abstain_response_dict["usage"]
            }

        question_response_dict = self.ask_question(patient_state, abstain_response_dict["messages"])
        abstain_response_dict["usage"]["input_tokens"] += question_response_dict["usage"]["input_tokens"]
        abstain_response_dict["usage"]["output_tokens"] += question_response_dict["usage"]["output_tokens"]
        return {
            "type": "question",
            "question": question_response_dict["atomic_question"],
            "letter_choice": abstain_response_dict["letter_choice"],
            "confidence": abstain_response_dict["confidence"],
            "usage": abstain_response_dict["usage"]
        }

class AS2CandidateExpert(Expert):
    """消融实验 Expert — 只有候选池管理 + 信心阈值，完全开放式提问。

    - 提问模块：完全开放式（无方向、无 kg_hints、无 graph-guided）
    - 信心决策：与 CandidateExpert 一致（`scale_PRG`）
    - 最终决策：不使用 KG 注入（无 `format_kg_decide`）
    - 中间选择：同样不使用 KG 注入
    """
    def __init__(self, args, inquiry, options):
        super().__init__(args, inquiry, options)
        self.candidate_pool = []

    def respond(self, patient_state):
        kwargs = self.get_abstain_kwargs(patient_state)
        abstain_threshold = kwargs.pop("abstain_threshold", None)
        kwargs.pop("patient_state", None)
        kwargs.pop("options_dict", None)
        return expert_functions_giaq.as2candidate_abstention_decision(
            self,
            patient_state=patient_state,
            candidate_pool_state={"pool": self.candidate_pool},
            abstain_threshold=abstain_threshold,
            **kwargs
        )

class MedDXExpert(Expert):
    """
    MedDXAgent 风格 Expert — 与正式服务器版（PRGC-MedDX-old）一致。

    核心流程（每轮 respond）：
    1. DDxDriver 用 LLM 生成 AGENT:/PROMPT:（选择 agent + 编写 agent_prompt）：
       - history_taking → conversation_goals（对话目标）
       - diagnosis → diagnosis_instructions（诊断指令）
    2. Agent 执行：
       - HistoryTaking：根据 conversation_goals 向患者提问
       - Diagnosis：根据 diagnosis_instructions 从选项中选 top-1
    3. 每轮 respond() 末尾无条件调用一次 diagnosis_step 产出该轮 letter
       （问诊轮 letter 作为中间选择返回；诊断轮 letter 即最终选择）。
    """
    def __init__(self, args, inquiry, options):
        if isinstance(options, dict):
            self.info = args
            self.args = args
            self.inquiry = inquiry
            self.options = {k.upper(): v for k, v in options.items()} if not hasattr(args, 'options') or args.options is None else options
        else:
            super().__init__(args, inquiry, options)

        # 初始化 DDxDriver 状态（与正式服务器版一致）
        from extra_scripts.meddx.expert_functions_meddx import init_ddxdriver_state

        self._ddx_state = init_ddxdriver_state(
            agent_order=["history_taking"],
            max_turns=self.args.max_questions,  # 前 max_questions 轮提问，after-loop 调用触发诊断
            agent_prompt_length=getattr(self.args, 'agent_prompt_length', 5),
        )

    def respond(self, patient_state):
        from extra_scripts.meddx.expert_functions_meddx import (
            meddx_ddxdriver_step, dialogue_to_patient_profile, diagnosis_step,
        )

        # --- 原版：每次有新对话时用 LLM 压缩更新 Patient Profile ---
        interaction_history = patient_state.get("interaction_history", [])
        if interaction_history and self._ddx_state.get("new_dialogue_available", False):
            # 构建对话历史文本（Doctor: / Patient: 格式，与原版一致）
            dialogue_lines = []
            for qa in interaction_history:
                if qa.get("question"):
                    dialogue_lines.append(f"Doctor: {qa['question']}")
                if qa.get("answer"):
                    dialogue_lines.append(f"Patient: {qa['answer']}")
            dialogue_history_text = "\n".join(dialogue_lines)

            if dialogue_history_text:
                kwargs = self.get_abstain_kwargs(patient_state)
                updated_profile = dialogue_to_patient_profile(
                    dialogue_history_text=dialogue_history_text,
                    initial_info=patient_state.get("initial_info", ""),
                    current_profile=self._ddx_state.get("patient_profile", ""),
                    model_name=kwargs.get("model_name", ""),
                    use_api=kwargs.get("use_api", None),
                    use_vllm=kwargs.get("use_vllm", False),
                    temperature=kwargs.get("temperature", None),
                    max_tokens=500,
                )
                if updated_profile:
                    self._ddx_state["patient_profile"] = updated_profile
            self._ddx_state["new_dialogue_available"] = False

        kwargs = self.get_abstain_kwargs(patient_state)
        result = meddx_ddxdriver_step(ddxdriver_state=self._ddx_state, **kwargs)

        # 每轮强制给出诊断选择（DDx 排名 → TOP1 → 字母）
        diag_letter, diag_usage = diagnosis_step(
            patient_state=patient_state,
            patient_profile=self._ddx_state.get("patient_profile", ""),
            diagnosis_instructions=self._ddx_state.get("diagnosis_instructions", ""),
            options_dict=self.options,
            model_name=kwargs.get("model_name", ""),
            use_api=kwargs.get("use_api", None),
            use_vllm=kwargs.get("use_vllm", False),
            temperature=kwargs.get("temperature", None),
            max_tokens=min(kwargs.get("max_tokens", 256), 256),
        )
        result["usage"]["input_tokens"] += diag_usage["input_tokens"]
        result["usage"]["output_tokens"] += diag_usage["output_tokens"]

        if result["type"] == "choice":
            return {
                "type": "choice",
                "letter_choice": result["letter_choice"],
                "confidence": None,
                "usage": result["usage"]
            }
        else:
            return {
                "type": "question",
                "question": result["question"],
                "letter_choice": diag_letter,
                "confidence": None,
                "usage": result["usage"]
            }


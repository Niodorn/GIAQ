# -*- coding: utf-8 -*-
"""
MedDXAgent 提示词路由层（en / zh 双语切换）。

本文件按原项目结构（对应 MedDXAgent 原版 src）作为提示词的统一入口：
  - meddx_prompts_en.py : 原版 meddxagent-main 的英文提示词（逐字保留）
  - meddx_prompts_zh.py : baseline 中文提示词（逐字保留）

切换方式：环境变量 MEDDX_PROMPT_LANG（"en" 默认 / "zh"），进程内首次读取后缓存。
所有公开名字（常量 + 函数）与切换前完全一致，调用方无需改动。
"""

import os

from . import meddx_prompts_en as _en
from . import meddx_prompts_zh as _zh

_PROMPT_LANG = None


def get_prompt_lang() -> str:
    """读取（并缓存）当前提示词语言：MEDDX_PROMPT_LANG，en 默认 / zh。"""
    global _PROMPT_LANG
    if _PROMPT_LANG is None:
        lang = os.environ.get("MEDDX_PROMPT_LANG", "en").strip().lower()
        if lang not in ("en", "zh"):
            raise ValueError(
                f"MEDDX_PROMPT_LANG 仅支持 'en' 或 'zh'，当前为：{lang!r}"
            )
        _PROMPT_LANG = lang
    return _PROMPT_LANG


def _lang_mod():
    return _zh if get_prompt_lang() == "zh" else _en


# ============================================================
# 常量（两版一致，直接取 en）
# ============================================================

AGENT_PROMPT_LENGTH_DEFAULT = _en.AGENT_PROMPT_LENGTH_DEFAULT

MEDDX_AGENT_NAMES = _en.MEDDX_AGENT_NAMES


# ============================================================
# 模板常量：按语言动态分发（模块属性访问时求值）
# ============================================================

def __getattr__(name):
    """PEP 562 模块级 __getattr__：模板常量按语言路由。"""
    _mod = _lang_mod()
    if hasattr(_mod, name):
        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ============================================================
# 函数：直接委托当前语言模块
# ============================================================

def strip_all_lines(s):
    return _en.strip_all_lines(s)


def get_agent_description(agent_type, agent_prompt_length=AGENT_PROMPT_LENGTH_DEFAULT):
    return _lang_mod().get_agent_description(agent_type, agent_prompt_length)


def get_fixed_choice_system_prompt(specialist_preface=""):
    return _lang_mod().get_fixed_choice_system_prompt(specialist_preface)


def get_fixed_choice_user_prompt(
    agent_type,
    patient_initial_info="",
    patient_profile="",
    dialogue_history_text="",
    previous_pred_ddxs=None,
    diagnosis_options=None,
    agent_prompt_length=AGENT_PROMPT_LENGTH_DEFAULT,
):
    return _lang_mod().get_fixed_choice_user_prompt(
        agent_type=agent_type,
        patient_initial_info=patient_initial_info,
        patient_profile=patient_profile,
        dialogue_history_text=dialogue_history_text,
        previous_pred_ddxs=previous_pred_ddxs,
        diagnosis_options=diagnosis_options,
        agent_prompt_length=agent_prompt_length,
    )


def _ddx_list_to_string(diff_diag_list):
    return _en._ddx_list_to_string(diff_diag_list)

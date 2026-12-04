import json
import logging
import random
import re
from helper import get_response

def log_info(message, logger_name="detail_logger", print_to_std=False, type="info"):
    # if type(logger) == str and logger in logging.getLogger().manager.loggerDict:
    logger = logging.getLogger(logger_name)
    if type == "error": return logger.error(message)
    if logger: logger.info(message)
    if print_to_std: print(message + "\n")


def expert_response_choice_or_question(messages, options_dict, self_consistency=1, **kwargs):
    """
    Implicit Abstain
    """
    log_info(f"++++++++++++++++++++ Start of Implicit Abstention [expert_basics.py:expert_response_choice_or_question()] ++++++++++++++++++++")
    log_info(f"[<IMPLICIT ABSTAIN PROMPT>] [len(messages)={len(messages)}] (messages[-1]):\n{messages[-1]['content']}")
    answers, questions, response_texts = [], [], {}
    total_tokens = {"input_tokens": 0, "output_tokens": 0}
    choice_logprobs = []
    for i in range(self_consistency):
        log_info(f"-------------------- Self-Consistency Iteration {i+1} --------------------")
        response_text, log_probs, num_tokens = get_response(messages, **kwargs)
        total_tokens["input_tokens"] += num_tokens["input_tokens"]
        total_tokens["output_tokens"] += num_tokens["output_tokens"]
        if not response_text: 
            log_info("[<IMPLICIT ABSTAIN LM RES>]: " + "No response --> Re-prompt")
            continue
        log_info("[<IMPLICIT ABSTAIN LM RES>]: " + response_text)
        response_text = response_text.replace("Confident --> Answer: ", "").replace("Not confident --> Doctor Question: ", "")

        letter_choice = parse_choice(response_text, options_dict)
        if letter_choice:
            log_info("[<IMPLICIT ABSTAIN PARSED>]: " + letter_choice)
            answers.append(letter_choice)
            response_texts[letter_choice] = response_text
            choice_logprobs.append(log_probs)
        else:
            # not a choice, parse as question
            atomic_question = parse_atomic_question(response_text)
            if atomic_question:
                log_info("[<IMPLICIT ABSTAIN PARSED>]: " + atomic_question)
                questions.append(atomic_question)
                response_texts[atomic_question] = response_text
            
            else:
                log_info("[<IMPLICIT ABSTAIN PARSED>]: " + "FAILED TO PARSE --> Re-prompt")

    if len(answers) + len(questions) == 0:
        log_info("[<IMPLICIT ABSTAIN SC-PARSED>]: " + "No response.")
        return "No response.", None, None, 0.0, {}, total_tokens

    conf_score = len(answers) / (len(answers) + len(questions))
    if len(answers) > len(questions): 
        final_answer = max(set(answers), key = answers.count)
        response_text = response_texts[final_answer]
        top_logprobs = choice_logprobs[answers.index(final_answer)]
        atomic_question = None
    else:
        final_answer = None
        rand_id = random.choice(range(len(questions)))
        atomic_question = questions[rand_id]
        response_text = response_texts[atomic_question]
        top_logprobs = None
    log_info(f"[<IMPLICIT ABSTAIN RETURN>]: atomic_question: {atomic_question}, final_answer: {final_answer}, conf_score: {conf_score} ([{len(answers)} : {len(questions)}])")
    return response_text, atomic_question, final_answer, conf_score, top_logprobs, total_tokens

def expert_response_scale_score(messages, self_consistency=1, **kwargs):
    """
    Scale Abstain
    """
    log_info(f"++++++++++++++++++++ Start of Scale Confidence Score [expert_basics.py:expert_response_scale_score()] ++++++++++++++++++++")
    log_info(f"[<SCALE DISEASE SCORE PROMPT>] [len(messages)={len(messages)}] (messages[-1]):\n{messages[-1]['content']}")

    conf_scores, log_probs_list, response_texts = [], {}, {}
    total_tokens = {"input_tokens": 0, "output_tokens": 0}
    for i in range(self_consistency):
        log_info(f"-------------------- Self-Consistency Iteration {i+1} --------------------")
        response_text, log_probs, num_tokens = get_response(messages, **kwargs)
        total_tokens["input_tokens"] += num_tokens["input_tokens"]
        total_tokens["output_tokens"] += num_tokens["output_tokens"]
        if not response_text:
            log_info("[<SCALE DISEASE SCORE LM RES>]: " + "No response.")
            continue
        log_info("[<SCALE DISEASE SCORE LM RES>]: " + response_text)

        conf_score = parse_likert_scale(response_text)
        conf_scores.append(conf_score)
        log_probs_list[conf_score] = log_probs
        response_texts[conf_score] = response_text
        log_info("[<SCALE DISEASE SCORE PARSED>]: " + str(conf_score))
    
    if len(conf_scores) > 0:
        avg_conf_score = sum(conf_scores) / len(conf_scores)
        temp = [abs(r-avg_conf_score) for r in conf_scores]
        response_text = response_texts[conf_scores[temp.index(min(temp))]]
        log_probs = log_probs_list[conf_scores[temp.index(min(temp))]]
    else:
        avg_conf_score, response_text, log_probs = 0, "No response.", None
    log_info(f"[<SCALE SCORE RETURN>] (average conf score]): {avg_conf_score}")
    return response_text, avg_conf_score, log_probs, total_tokens

def expert_response_choice(messages, options_dict, **kwargs):
    """
    Get intermediate answer choice regardless of abstention decision
    """
    log_info(
        f"++++++++++++++++++++ Start of Multiple Chocie Decision [expert_basics.py:expert_response_choice()] ++++++++++++++++++++")
    log_info(f"[<CHOICE PROMPT>] [len(messages)={len(messages)}] (messages[-1]):\n{messages[-1]['content']}")
    response_text, log_probs, num_tokens = get_response(messages, **kwargs)
    if not response_text:
        log_info("[<CHOICE LM RES>]: " + "No response.")
        return "No response.", None, num_tokens
    log_info("[<CHOICE LM RES>]: " + response_text)

    letter_choice = parse_choice(response_text, options_dict)
    if letter_choice:
        log_info("[<CHOICE PARSED>]: " + letter_choice)
    else:
        log_info("[<CHOICE PARSED>]: " + "FAILED TO PARSE.")

    return response_text, letter_choice, num_tokens

def expert_response_question(messages, **kwargs):
    """
    Get follow-up question
    """
    log_info(f"++++++++++++++++++++ Start of Question Generator [expert_basics.py:expert_response_question()] ++++++++++++++++++++")
    log_info(f"[<QUESTION GENERATOR PROMPT>] [len(messages)={len(messages)}] (messages[-1]):\n{messages[-1]['content']}")
    response_text, log_probs, num_tokens = get_response(messages, **kwargs)
    if not response_text: 
        log_info("[<QUESTION GENERATOR LM RES>]: " + "No response.")
        return "No response.", None, num_tokens
    log_info("[<QUESTION GENERATOR LM RES>]: " + response_text)

    atomic_question = parse_atomic_question(response_text)
    if atomic_question:
        log_info("[<QUESTION GENERATOR PARSED>]: " + atomic_question)
    else:
        log_info("[<QUESTION GENERATOR PARSED>]: " + "FAILED TO PARSE.")

    
    return response_text, atomic_question, num_tokens

############################
# Helper Functions for Parsing Responses
############################

def parse_atomic_question(response_text):
    questions = []
    for line in response_text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Check if this line contains a question mark (Chinese or English)
        if "？" in line or "?" in line:
            # Remove common prefixes like "原子问题：", "原子问题:", "question:", etc.
            cleaned = line
            for prefix in ["原子问题：", "原子问题:", "问题：", "问题:", "Question:", "question:"]:
                if cleaned.startswith(prefix):
                    cleaned = cleaned[len(prefix):].strip()
                    break
            # If the line contains "：" (Chinese colon), take the part after the last one
            if "：" in cleaned:
                cleaned = cleaned.split("：")[-1].strip()
            questions.append(cleaned)
    if len(questions) == 0:
        # Fallback: if no line has a question mark, try to extract the last non-empty line
        # that looks like a question (contains common question words or reasonable length)
        for line in response_text.split("\n"):
            line = line.strip()
            if not line:
                continue
            # Remove common prefixes
            cleaned = line
            for prefix in ["原子问题：", "原子问题:", "问题：", "问题:", "Question:", "question:"]:
                if cleaned.startswith(prefix):
                    cleaned = cleaned[len(prefix):].strip()
                    break
            # Skip lines that look like meta-text or formatting
            if cleaned and len(cleaned) >= 3 and not cleaned.startswith("**"):
                questions.append(cleaned)
        if len(questions) == 0:
            log_info("can't find question in answer: {}".format(response_text), type="error")
            return None
            
    atomic_question = questions[-1].replace("'", "").replace('"', "").strip()
    return atomic_question

def parse_choice(response_text, options_dict):
    if response_text.strip() in ["A", "B", "C", "D"]:
        return response_text.strip()
    start = 0
    found = None
    while True:
        # 查找下一个 '**' 开始位置
        start = response_text.find('**', start)
        if start == -1:
            break
        # 查找下一个 '**' 结束位置
        end = response_text.find('**', start + 2)
        if end == -1:
            break
        # 提取两个 ** 中间的文本
        content = response_text[start + 2:end]
        # 检查是否为单个选项字母
        if len(content) == 1 and content in ["A", "B", "C", "D"]:
            found = content
        # 从下一个位置继续搜索
        start = end + 2
    if found is None:
        if response_text[-1] in ["A", "B", "C", "D"]:
            found = response_text[-1]
        else:
            log_info("can't parse choice: {}".format(response_text), type="error")
    return found

def parse_likert_scale(response_text):
    temp_processed_response = response_text.lower().replace('.','').replace(',','').replace(';','').replace(':','')
    if "非常自信" in temp_processed_response:
        conf_score = 5
    elif "有点自信" in temp_processed_response:
        conf_score = 4
    elif "既不自信也不不自信" in temp_processed_response:
        conf_score = 3
    elif "既不" in temp_processed_response:
        conf_score = 3
    elif "不太自信" in temp_processed_response:
        conf_score = 2
    elif "非常不自信" in temp_processed_response:
        conf_score = 1
    else:
        conf_score = 0
        log_info("can't parse likert confidence score: {}".format(response_text), type="error")
    return conf_score
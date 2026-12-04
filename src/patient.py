import asyncio
import json
import os
import random
import re
import sys

import aiohttp

import prompts
from helper import get_response

# 项目根目录加入 sys.path，导入全局配置
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)
from configs.paths import LIGHTRAG_CHAT_URL

async def chat_with_server(prompt):
    url = LIGHTRAG_CHAT_URL
    headers = {
        'Content-Type': 'application/json',
    }
    payload = {
        "messages": prompt,
        "model": "lightrag",
        "stream": "False",
    }
    async with aiohttp.ClientSession() as session:
        async with session.post(url, headers=headers, data=json.dumps(payload)) as response:
            if response.status == 200:
                response_json = await response.json()
                # 提取 content 部分
                content = response_json["choices"][0]["message"]["content"]
                return content
            else:
                print(f"❌ 请求失败，状态码：{response.status}")
                error_text = await response.text()
                print("错误详情：", error_text)
                return None
class Patient:
    def __init__(self, args, sample):
        #sample['dialog'] = [sample['dialog'][i] for i in range(len(sample['dialog'])) if (i + 1) % 2 != 0]
        # Assuming 'context' is a list or a long string of historical or background information
        if isinstance(sample['dialog'], list) and len(sample['dialog']) > 0:
            if 'initial_info' in sample: self.initial_info = sample['initial_info']
            else: self.initial_info = sample['chief_complaint']  # Taking the first item if it's a list
            self.context_list = sample['dialog']
            self.context_para = " ".join(sample['dialog'])
        elif isinstance(sample['dialog'], str):
            # Assuming sentences are separated by periods, taking the first sentence
            if 'initial_info' in sample: self.initial_info = sample['initial_info']
            else: self.initial_info = sample['dialog'].split(". ")[0]
            temp = sample['dialog'].split(". ")
            self.context_list = [temp[i]+'.' if i!=len(temp)-1 and not temp[i].endswith('.') else temp[i] for i in range(len(temp))]
            self.context_para = sample['dialog']
        else:
            if 'initial_info' in sample: self.initial_info = sample['initial_info']
            else: self.initial_info = ""  # Default fallback
            self.context_list = []
            self.context_para = 'None'


        self.disease = sample['disease'] if 'disease' in sample else None
        self.symptoms = sample['symptoms'] if 'symptoms' in sample else None   # To add disease and symptoms to patient system

        self.model_name = args.patient_model
        self.history = []  # To track the interaction history of questions and answers
        self.facts = sample['facts'] if 'facts' in sample else None  # To store atomic facts after initial processing, you can choose to store this somewhere locally to avoid repeated processing

        self.max_length = 50  # Maximum length of the response (different from the expert system)
        self.use_api = args.use_api  # Use an API to generate responses
        self.expert_class = args.expert_class

    def update_state(self, question, answer):
        # Update the internal history with the new question and the corresponding answer
        self.history.append({"question": question, "answer": answer})

    def get_state(self):
        # Return the initial context and the history of interactions
        return {
            "initial_info": self.initial_info,
            "interaction_history": self.history
        }
    
    def get_questions(self):
        # Return the list of questions asked so far
        return [qa["question"] for qa in self.history]
    
    def get_answers(self):
        # Return the list of answers provided so far
        return [qa["answer"] for qa in self.history]
    
    def get_response(self, messages, max_length=None):
        if max_length is None: max_length = self.max_length
        return get_response(messages, self.model_name, use_api=self.use_api, max_length=max_length)
    
    def respond(self, question):
        raise NotImplementedError
    

class RandomPatient(Patient):
    def respond(self, question):
        # Randomly select a response mode
        if random.random() < 0.5 or len(self.context_list) == 0:
            answer = "The patient cannot answer this question, please do not ask this question again."
        else:
            answer = random.choice(self.context_list)
        self.update_state(question, answer)
        return answer

class DirectPatient(Patient):
    def respond(self, question):
        system_prompt = "根据给定的上下文回答问题。"
        user_prompt = f"上下文：\"{self.initial_info}\"\n问题：\"{question}\"\n"
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response, log_probs, num_tokens = self.get_response(messages)
        self.update_state(question, response)
        return response

class InstructPatient(Patient):
    def respond(self, question):
        system_prompt = "你是一个诚实的助手，了解患者的信息，并且正在尝试回答医生关于患者的问题。"
        user_prompt = f"以下是描述患者及其病情的上下文段落：\n\"{self.context_para}\"\n医生的问题：\"{question}\"\n请使用上下文段落回答医生的问题。如果段落中没有回答问题，请简单地说“患者无法回答此问题，请不要再问这个问题。”仅回答问题所问的内容。不要提供任何分析、推理或暗示。请仅用直接回答问题的内容回答，不要包含其他内容。"
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        response, log_probs, num_tokens = self.get_response(messages)
        self.update_state(question, response)
        return response


class FactSelectPatient(Patient):
    def respond(self, question):
        if not self.facts:
            # 如果尚未分解上下文，则将上下文分解为事实
            system_prompt = "你是一个诚实的医疗助手，你的工作是将医患对话分解为原子事实列表。"
            user_prompt = f"阅读以下医患对话，了解患者的情况，将患者情况分解为尽可能多的独立的原子事实列表，每个事实中只包含一个最小的信息单元，如患者感觉疼痛，患者自述腹泻，患者曾服用阿莫西林等等。\n\"{self.context_para}\"\n请用原子事实列表回答，不要包含其他内容，每个事实前加上从1开始的索引。不允许使用子列表。"
            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
            response_text, log_probs, num_tokens = self.get_response(messages, max_length=1000)
            response_text = [s.strip() for s in response_text.splitlines()]
            self.facts = response_text

        facts_prompt = "\n".join(self.facts)
        #system_prompt = "你是一个诚实的医疗助手，了解患者的信息，并且正在尝试根据描述患者的事实陈述列表回答医生关于患者的问题。请逐字返回回答医生问题的事实，不要包含任何额外信息。如果没有事实回答问题，请简单地说“患者无法回答此问题，请不要再问这个问题。”"
        system_prompt = prompts.patient_system["prompt_first_person"]
        prompt = f"事实列表：\n{facts_prompt}\n\n医生的问题：\"{question}\"\n\n回答问题的陈述："
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        response, log_probs, num_tokens = self.get_response(messages)
        response = response.split("第一人称")[-1].replace(":","").replace("：","").strip()
        # 兜底：无论 LLM 返回多少事实，只保留第一个原子事实
        self.update_state(question, response)
        return response


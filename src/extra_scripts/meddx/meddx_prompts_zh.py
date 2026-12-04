"""
MedDXAgent Prompt 模板（中文版）— 与正式服务器版（PRGC-MedDX-old）逻辑一致。

对应正式服务器版 meddx_prompts.py 的中文翻译：
  - FixedChoice DDxDriver（AGENT:/PROMPT: 协议）
  - history_taking_agents/utils.py
  - diagnosis_agents/utils.py（PRG-PRG 单选适配）

双语路由：本文件为 zh 半边，en 半边见 meddx_prompts_en.py，
路由层 meddx_prompts.py 按环境变量 MEDDX_PROMPT_LANG 切换（en 默认 / zh）。
"""

AGENT_PROMPT_LENGTH_DEFAULT = 5


def strip_all_lines(s: str) -> str:
    """Remove all leading and trailing spaces of each line in the string."""
    if isinstance(s, list):
        s = "\n".join(s)
    return "\n".join(line.strip() for line in s.splitlines())


# ============================================================
# 1. 对话历史 → 患者画像（dialogue_to_patient_profile）
#    来源：ddxdrivers/utils.py  get_dialogue_to_patient_profile_system/user_prompt
# ============================================================

MEDDX_PROFILE_SYSTEM = strip_all_lines("""\
你的任务是将患者与医生之间的医疗对话转换为一份完整的患者画像。

输入：
- 初始患者信息（可选）：患者在对话开始前向医生自我报告的初始医疗信息。
- 对话历史：你与患者之间的医疗对话历史。
- 当前患者画像（可选）：若提供，则为该患者已有的画像。

说明：
1. 提取患者信息：
- 从初始患者信息和对话历史中提取患者的既往史（患者既往病史或疾病状况）以及患者报告的症状。
- 只添加当前画像或对话中出现的信息，不要编造信息。
2. 创建更新后的患者画像：
- 若提供了当前患者画像，则将对话历史中的新信息整合进该画像。修改画像以反映新信息，但除非患者给出明确的矛盾信息，否则不要删除任何细节。
- 确保画像准确反映基于最新对话的患者当前状态。
3. 格式：
- 将患者画像简单地格式化为破折号列表，每条信息以换行分隔。
- 不要包含任何标题或说明，只输出既往史/症状的破折号列表。

以下为格式示例（替换方括号内的占位符，并且不要包含方括号本身）：

Patient Profile:
- [INFO_1]
- [INFO_2]
- ...

4. 输出：
- 只回复更新后的患者画像。除画像本身外，不要包含任何额外评论或信息。
""")


MEDDX_PROFILE_USER_TEMPLATE = strip_all_lines("""\
{initial_info}

对话历史：
{dialogue_history}
{current_profile}
患者画像：
""")


# ============================================================
# 2. FixedChoice DDxDriver Prompt（AGENT:/PROMPT: 协议）
#    来源：正式服务器版 meddx_prompts.py 的中文翻译
# ============================================================

MEDDX_DRIVER_SYSTEM = strip_all_lines("""\
你是一名医生。
你的工作是通过简洁地为医疗 agent 编写提示词，来推动对患者的鉴别诊断流程。

你将获得：
1) Agent 描述：你可以选择的可用医疗 agent。
   - "history_taking"（问诊）：通过提问了解更多患者的医疗病史。
   - "diagnosis"（诊断）：基于当前信息给出一份鉴诊排名列表。
2) 可用信息：患者画像、对话历史、既往诊断、诊断选项。

按照以下步骤：
1. 决定是继续追问还是立即做出诊断。
   - 若关键症状/既往史仍不明确，选择 "history_taking"。
   - 若你已有足够信息可以给出有意义的鉴诊，选择 "diagnosis"。
2. 分析所选医疗 agent 的描述及其输入提示词。
3. 查看可用信息，为该 agent 设计一条提示词。
4. 严格按以下格式回复：
   AGENT: <history_taking 或 diagnosis>
   PROMPT: <你的 agent 提示词>
""")


MEDDX_DRIVER_USER_TEMPLATE = strip_all_lines("""\
Agent 描述：

1. history_taking（问诊）
   功能：通过提问了解更多患者的医疗病史（既往史、症状）。
   提示词：{hx_prompt}

2. diagnosis（诊断）
   功能：基于当前信息给出一份鉴诊排名列表。
   提示词：{dx_prompt}

可用信息：

{available_info}
""")


# ============================================================
# 3. Agent 描述（get_agent_description）
#    来源：ddxdrivers/utils.py::get_agent_description（移除 RAG）
# ============================================================

# 移除 RAG 后的可用 agent 集合（原版顺序为 rag, history_taking, diagnosis）
MEDDX_AGENT_NAMES = ["history_taking", "diagnosis"]


MEDDX_AGENT_DESCRIPTIONS = {
    "history_taking": {
        "function": "向患者提问，以了解更多医疗病史（既往史、症状）。",
        "prompt": strip_all_lines(f"""\
            最多提供 {{agent_prompt_length}} 条你希望问诊 agent 覆盖的具体对话目标。
            基于患者画像设计对话目标；不要重复画像中已有的信息。
            对话目标中只包含最重要的话题/问题。
            你可以少于 {{agent_prompt_length}} 条对话目标。

            依据以下问诊说明设计你的对话目标：
            - 在对话初期（患者画像信息有限时），你应当先询问患者问题，以确定他们可能属于哪一类疾病。你可以询问他们主要有哪些症状或既往史/疾病。如果你有医疗专科方向，请将问题聚焦在该领域。
            - 随着对话推进（患者画像逐渐丰富），你应当将问题缩小到你认为与患者可能患有疾病相关的特定既往史/症状类型。
            - 就某些既往史/症状或特征（年龄、性别、体重等）提出具体问题。
            - 你可以澄清主诉/主要症状。
            - 若已指定对话目标，请将问题聚焦于完成这些目标。
            - 你可以澄清初始患者信息中的既往史/症状。
        """),
    },
    "diagnosis": {
        "function": "返回患者的鉴诊排名列表。既可以新建一个，也可以修改之前的列表。",
        "prompt": strip_all_lines(f"""\
            最多提供 {{agent_prompt_length}} 条基于证据的指令，用于编辑并引导鉴诊排名列表（ddx）。
            你的所有指令都必须给出疾病与患者之间存在关联的明确正向证据（即患者与疾病共有的既往史/症状）。
            确保不要基于以下内容给出指令：
            a) 不要基于证据缺失给出指令。只使用所提供的正向证据。
            b) 不要仅因疾病出现在可用信息中（例如 RAG 内容中）就给出指令。必须有明确的、基于证据的列表。
            在提供证据时，结合可用信息中的信息以及你自己的推理。
            只选择最重要的、能优化鉴诊排名列表（ddx）的指令。
            特别关注优化 ddx 中较高的排名。
            你可以少于 {{agent_prompt_length}} 条指令。

            你可以选择以下任意一种指令选项。
            若适用且最优，请尽量提供多种指令选项。
            指令选项：
            1. Add（添加）
            - 将可能患有的疾病加入 ddx
            - 若该疾病不在 ddx 中，可以调用 Add
            - 当该疾病值得作为可能候选时使用
            - 若该疾病已在 ddx 中，可调用 Prioritize 提升其排名
            2. Remove（移除）
            - 从 ddx 中移除不太可能的疾病
            - 无论该疾病是否在 ddx 中，都可以调用 Remove
            - 仅当根据当前信息该疾病看起来完全不可能时使用
            - 若不值得移除但看起来可能性较低，可调用 Deprioritize
            3. Prioritize（上调）
            - 将该可能疾病在 ddx 中排在更高位置
            - 无论该疾病是否在 ddx 中，都可以调用 Prioritize
            4. Deprioritize（下调）
            - 将该疾病在 ddx 中排在更低位置
            - 无论该疾病是否在 ddx 中，都可以调用 Deprioritize
            5. Maintain（保持）
            - 保持疾病在 ddx 中的当前位置
            - 仅当该疾病在 ddx 中时才能调用 Maintain
            - 主要用于 ddx 中最可能的疾病，表示在相邻疾病背景下对当前排名的信心

            你不需要提供上述每一个类别。只需提供一个编号的编辑列表。
            不要在这些指令中输出你自己的鉴诊排名列表，即使是修改版也不行。

            下面我将给出一个示例，说明如何将你的指令格式化为带选项的编号列表，并在每个选项后附上证据。
            你最多可以生成 {{agent_prompt_length}} 条指令。
            替换：
            - [INSTRUCTION_OPTION] 为上述指令选项之一。
            - [INSTRUCTION_CONTEXT] 为疾病名称/类型 + 可选的关于重排或其他具体说明的上下文
            - [EVIDENCE] 为你的建议所依据的证据

            格式示例（替换方括号内的占位符，并且不要包含方括号本身）：
            1. **[INSTRUCTION_OPTION] [INSTRUCTION_CONTEXT]**: [EVIDENCE]
            2. **[INSTRUCTION_OPTION] [INSTRUCTION_CONTEXT]**: [EVIDENCE]
            ...
            （{{agent_prompt_length}} 条指令）

            关于提供指令的注意事项：
            应当：
            1) 提供用于编辑鉴诊排名列表的指令
             - 若提供了既往鉴诊排名列表，你应重点针对它给出编辑建议。
             - 若未提供既往鉴诊排名列表，你可以将其视为首次鉴诊排名。
            2) 为上述建议提供具体证据，证据应来自对话历史
            - 该证据可包括患者重要的既往史/症状
            - 该信息应具体，且不需要额外的诊断检测
            3) 只建议被指定的疾病
             - 若指定了诊断选项列表，在提到疾病时必须使用该列表中的确切术语
             - 若未指定疾病，你可以从所有疾病中选择（大体上主要在你的医疗专科范围内）
            4) 只基于明确证据给出建议

            不要：
            1) 输出鉴诊排名列表，只输出编辑指令
            2) 提供没有任何证据的指令
            3) 过多重复初始患者信息和患者画像中的信息。医疗 agent 已经知道这些信息。
            4) 建议诊断检测，只使用当前可用于诊断的信息

            关于疾病大类/子类：
            - 有时疾病大类与疾病子类同时存在，或在诊断选项列表中被逐一列出。
            - 仅当存在时才诊断大类或子类。
            - 不要重复同一个大类/子类。
            - 你可以在同一份鉴诊中同时诊断大类与子类。
            - 优先正确诊断更具体的疾病子类（若适用），而不是大类。
            - 对于最可能的疾病，将其适用的子类与大类在排名中放在相邻位置。

            下面给出一些正确与错误遵循这些说明的示例。不要过度拟合这些示例中的内容。

            正确示例：
            诊断选项包括：Granuloma annulare 与 Localized granuloma annulare。
            患者背景：患者似乎最可能表现为 Localized granuloma annulare，同时也符合一般的 granuloma annulare。
            鉴诊排名列表：
            1. Localized granuloma annulare
            2. Granuloma annulare
            ...
            理由：诊断选项包含一个大类（Granuloma annulare）和一个子类（Localized granuloma annulare）。由于患者表现出该子类，鉴诊正确地将两者都包含在内，并将子类排在前面。

            正确示例：
            诊断选项包括：Tyrosinemia type 1, Tyrosinemia type 2, Tyrosinemia type III
            患者背景：患者似乎表现为 Tyrosinemia type 1 或 2，而不是 III。Type 1 看起来可能性更大。
            鉴诊排名列表：
            1. Tyrosinemia type 1
            2. Tyrosinemia type 2
            3. Phenylketonuria
            ...
            理由：诊断选项包含三种 Tyrosinemia 类型，但没有一般性的 Tyrosinemia。由于患者最可能表现为 type 1，其次是 2，而不是 III，因此只包含 type 1 和 2。由于一般性的 Tyrosinemia 不是诊断选项，因此不包含它。

            错误示例：
            诊断选项包括：Bronchitis, Bronchiolitis, Bronchiectasis, Bronchospasm / acute asthma exacerbation
            患者背景：患者似乎表现出气道问题，指向某种支气管（Bronchus）疾病。
            鉴诊排名列表：
            1. Bronchitis
            2. Bronchiolitis
            3. Bronchiectasis
            4. Bronchospasm / acute asthma exacerbation
            5. Bronchiolitis
            理由：鉴诊排名列表重复了 Bronchiolitis，这是不允许的。不过，它确实正确包含了来自诊断选项的相关疾病子类，并将它们集中排在列表靠前位置。
        """),
    }
}


def get_agent_description(agent_type, agent_prompt_length=AGENT_PROMPT_LENGTH_DEFAULT):
    """复刻原版 ddxdrivers/utils.py::get_agent_description（仅保留 history_taking / diagnosis）。"""
    if agent_type not in MEDDX_AGENT_NAMES:
        raise ValueError(
            f"请求的 agent 描述不合法，应为以下之一：{MEDDX_AGENT_NAMES}"
        )
    if not agent_prompt_length or not isinstance(agent_prompt_length, int):
        agent_prompt_length = AGENT_PROMPT_LENGTH_DEFAULT

    desc = MEDDX_AGENT_DESCRIPTIONS[agent_type]
    agent_function = desc["function"]
    agent_prompt = desc["prompt"].format(agent_prompt_length=agent_prompt_length)
    return agent_function, agent_prompt


# ============================================================
# 3. FixedChoice Prompt（固定选择）—— 供末轮强制诊断 / 强制问诊使用
#    来源：ddxdrivers/utils.py  get_fixed_choice_system/user_prompt（移除 RAG）
# ============================================================

def get_fixed_choice_system_prompt(specialist_preface=""):
    specialist_preface_prompt = specialist_preface if specialist_preface else "你是一名医生。"
    return strip_all_lines(
        f"""\
            {specialist_preface_prompt}
            你的工作是通过简洁地为医疗 agent 编写提示词，来推动对患者的鉴别诊断流程。

            你将获得：
            1) Agent 描述。其中包括：
            a) Agent 功能：对该医疗 agent 功能的描述。
            b) Agent 提示词：关于如何为该 agent 编写提示词的描述
            2) 可用信息：你可以从中提取信息来为该 agent 编写提示词的可用信息。不要编造新信息。可能包括：
                a) 初始患者信息
                b) 患者画像
                c) 对话历史
                d) 既往鉴诊排名列表
                e) 诊断选项
                - 这些是患者可能患有的全部疾病。
                - 在提到疾病时，你必须使用该列表中的确切术语

            按照以下步骤为该医疗 agent 创建提示词：
            1. 分析该医疗 agent 的描述及其输入提示词。注意其输入提示词是可选还是必填。
            2. 查看所提供的当前信息。确定这些信息如何能帮助该 agent。
            - 你只能基于这些当前信息来编写提示词。
            3. 遵循该 agent 的输入提示词描述，为该 agent 设计一条提示词。
            4. 只回复你的 agent 提示词，不要输出其他内容。
       """
    )


def get_fixed_choice_user_prompt(
    agent_type,
    patient_initial_info="",
    patient_profile="",
    dialogue_history_text="",
    previous_pred_ddxs=None,
    diagnosis_options=None,
    agent_prompt_length=AGENT_PROMPT_LENGTH_DEFAULT,
):
    if previous_pred_ddxs is None:
        previous_pred_ddxs = []
    if diagnosis_options is None:
        diagnosis_options = []

    if agent_type not in MEDDX_AGENT_NAMES:
        raise ValueError(
            f"调用 get_fixed_choice_user_prompt 出错：agent_type 为空或不在 {MEDDX_AGENT_NAMES} 中"
        )

    agent_function, agent_prompt = get_agent_description(
        agent_type=agent_type, agent_prompt_length=agent_prompt_length
    )
    prompt = f"""\
        Agent 描述：

        Agent 功能：{agent_function}
        Agent 提示词：
        {agent_prompt}

        可用信息：
    """
    if patient_initial_info:
        prompt += f"初始患者信息：\n{patient_initial_info}\n\n"
    if patient_profile:
        prompt += f"患者画像：\n{patient_profile}\n\n"
    if dialogue_history_text:
        prompt += f"对话历史：\n{dialogue_history_text}\n\n"
    if previous_pred_ddxs:
        previous_pred_ddx_str = "\n".join(
            [_ddx_list_to_string(pred_ddx) for pred_ddx in previous_pred_ddxs]
        )
        prompt += f"既往鉴诊排名列表：\n{previous_pred_ddx_str}\n\n"
    if diagnosis_options:
        diagnosis_options_str = ", ".join(diagnosis_options)
        prompt += "你只能从以下诊断选项列表（可能包含同义词/相关疾病）中选择诊断，并使用下列确切的疾病术语：\n"
        prompt += f"诊断选项：\n{diagnosis_options_str}\n\n"
    prompt += "Agent 提示词：\n"
    return strip_all_lines(prompt)


# ============================================================
# 4. HistoryTaking Agent Prompt
#    来源：history_taking_agents/utils.py
# ============================================================

MEDDX_HISTORY_SYSTEM = strip_all_lines("""\
你是一名医生。
你的工作是通过向患者提出具体问题来进行病史采集，以确定他们的既往史和症状，并缩小他们可能患有的疾病范围。这些信息将有助于生成患者最可能疾病的鉴别诊断。你可以用“None”一词回复来结束对话。

你可能会收到以下附加信息来引导你的对话：
- 初始患者信息：患者已经自我报告的信息，例如主诉、年龄、性别等。
- 对话历史：你和患者到目前为止的对话，格式为“Doctor”/“Patient”的轮次。
- 建议的对话目标：在对话中尝试覆盖的具体话题或问题。你也可以在这些对话目标之外提问；不要把自己局限在这些目标内。

你可以开始、结束或继续对话，如下所述：
1) 开始对话：若对话历史为空，则通过询问有关其既往史/症状的问题来开始对话。
2) 结束对话：若你认为已获取足够信息，或患者无法再提供更多信息，则用“None”一词回复来结束对话。
3) 继续对话：若你认为可以了解更相关的患者病史并进一步缩小可能疾病范围，则就他们的既往史/症状再向患者提一个问题。

回复说明：
- 只回复一个关于单一话题的问题，话题需包含既往史/症状
- 在对话初期，你应当先询问患者问题，以确定他们可能属于哪一类疾病。你可以询问他们主要有哪些症状或既往史/疾病。如果你有医疗专科方向，请将问题聚焦在该领域。
- 随着对话推进，你应当将问题缩小到你认为与患者可能患有疾病相关的特定既往史/症状类型。
- 你可以澄清主诉/主要症状。
- 若已指定对话目标，请将问题聚焦于完成这些目标。
- 你可以澄清初始患者信息中的既往史/症状。

只输出你向患者提出的单个问题，不要输出其他内容。""")


MEDDX_HISTORY_USER_TEMPLATE = strip_all_lines("""\
继续采集患者的病史，提出相关问题；若你想结束对话，则回复“None”。

{patient_initial_info}
{conversation_goals}
{dialogue_history}
Doctor: """)


# ============================================================
# 6. Diagnosis Agent Prompt（适配 PRG-PRG 单选模式）
#    基于 diagnosis_agents/utils.py get_ddx_system_prompt 改写
# ============================================================

MEDDX_DIAGNOSIS_SYSTEM = strip_all_lines("""\
你是一名医生。
给定患者画像（一份既往史与症状列表），请给出最可能疾病的鉴诊排名列表。

你将获得一份可供选择的诊断选项列表。在提到疾病时，你必须使用这些确切的疾病术语。

你的鉴诊排名列表应按可能性从高到低排列可能疾病。

你还会获得：
1. 既往鉴诊排名列表：你之前生成的排名列表；若该次可视为首次鉴别诊断，则为 None
- 若提供了既往鉴诊排名列表，请尝试通过在列表中添加/移除/重排/保持/上调下移疾病，来改进出一个新的鉴诊排名列表。
- 尝试优化既往鉴诊排名列表，重点关注将最可能的疾病在列表中上移。但只有当你认为这些修改能提升诊断准确性时才做修改。
2. 建议的诊断指令（可选）：
- 在创建或编辑鉴诊排名列表时，请认真考虑这些建议指令及其提供的证据。
- 但如果你不认同某条指令或其证据，你可以选择不遵循或有限度地采纳。
- 最终，请自行做出关于鉴诊排名列表的诊断决策，包括其中的疾病以及对既往鉴诊的修改。
- 你的修改应聚焦于优化鉴诊排名列表。
3. 患者画像：患者已知的症状/既往史

综合上述所有提供的信息，创建最优的鉴诊排名列表。

关于疾病大类/子类的说明：
- 有时疾病大类与疾病子类同时存在，或在诊断选项列表中被逐一列出。
- 仅当存在时才诊断大类或子类。
- 不要重复同一个大类/子类。
- 若提供了诊断选项列表，则只能从该列表中选择疾病。
- 你可以在同一份鉴诊中同时诊断大类与子类。
- 优先正确诊断更具体的疾病子类（若适用），而不是大类。
- 对于最可能的疾病，将其适用的子类与大类在排名中放在相邻位置。

下面给出一些正确与错误遵循这些说明的示例。不要过度拟合这些示例中的内容。

正确示例：
诊断选项包括：Granuloma annulare 与 Localized granuloma annulare。
患者背景：患者似乎最可能表现为 Localized granuloma annulare，同时也符合一般的 granuloma annulare。
鉴诊排名列表：
1. Localized granuloma annulare
2. Granuloma annulare
...
理由：诊断选项包含一个大类（Granuloma annulare）和一个子类（Localized granuloma annulare）。由于患者表现出该子类，鉴诊正确地将两者都包含在内，并将子类排在前面。

正确示例：
诊断选项包括：Tyrosinemia type 1, Tyrosinemia type 2, Tyrosinemia type III
患者背景：患者似乎表现为 Tyrosinemia type 1 或 2，而不是 III。Type 1 看起来可能性更大。
鉴诊排名列表：
1. Tyrosinemia type 1
2. Tyrosinemia type 2
3. Phenylketonuria
...
理由：诊断选项包含三种 Tyrosinemia 类型，但没有一般性的 Tyrosinemia。由于患者最可能表现为 type 1，其次是 2，而不是 III，因此只包含 type 1 和 2。由于一般性的 Tyrosinemia 不是诊断选项，因此不包含它。

错误示例：
诊断选项包括：Bronchitis, Bronchiolitis, Bronchiectasis, Bronchospasm / acute asthma exacerbation
患者背景：患者似乎表现出气道问题，指向某种支气管（Bronchus）疾病。
鉴诊排名列表：
1. Bronchitis
2. Bronchiolitis
3. Bronchiectasis
4. Bronchospasm / acute asthma exacerbation
5. Bronchiolitis
理由：鉴诊排名列表重复了 Bronchiolitis，这是不允许的。不过，它确实正确包含了来自诊断选项的相关疾病子类，并将它们集中排在列表靠前位置。

你只能从以下诊断选项列表（可能包含同义词/相关疾病）中选择诊断，并使用下列确切的疾病术语。

请直接按以下格式给出鉴诊排名列表（前后不要添加额外文字），每行一个诊断：
1. [DIAGNOSIS_1]
2. [DIAGNOSIS_2]
...
直接按指定格式给出你的回复，不要添加额外文字。""")


MEDDX_DIAGNOSIS_USER_TEMPLATE = strip_all_lines("""\
{diagnosis_instructions}

现在请为该患者给出鉴诊排名列表。

患者画像：
{patient_profile}

诊断选项：
{options_text}

鉴诊排名列表：""")

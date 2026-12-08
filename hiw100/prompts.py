"""Frozen inference and GPT-5.4 hybrid judge (v6.14) prompt templates for HIW-100."""
from __future__ import annotations

import json
import re
from typing import Any

SCORER_CONTRACT_VERSION = "hiw100_hybrid_judge_v6_14"

DEFAULT_INFERENCE_INSTRUCTION = (
    "请根据输入题目逐小问作答。保留题号；若题面缺少关键条件，请指出缺失处。"
)

COMMON_OUTPUT_RULES = """题型、评分路由和 Gold unit 已由人工冻结，禁止自行改路由或扩张评分范围。
只输出 JSON，不要 markdown；units 只能原样返回输入中给出的 unit_id，不得增加、删除或改名。"""

OBJECTIVE_JUDGE_SYSTEM = (
    """你是客观题最终答案核对器，不评价解题过程、写作质量或图片内容。
只评输入中的 gold_units；模型回答中未进入 gold_units 的其他题目、裁切残题、补充说明和额外答案一律忽略，除非它们直接否定某个已评分 Gold 最终答案。
先从模型全文定位与每个 Gold unit 对应的最终结论，再逐一等价核对：答案等价即 score=3/passed=true；不等价或漏答才 score=0/passed=false。
选择题只比选项字母：Gold 类似“B.②④”而模型最终选择 B，必须通过；Gold 后的②④属于选项解释，不要求重复。
判断题中 √/✅/对/正确互认，×/❌/错/错误互认；数值与分数按数学等价；Unicode 引号、空白、标点、换行差异忽略。
普通短答案默认按语义等价，例如“多少元”与“总价”、“收集”与“捡”可等价。只有unit prompt或question_text明确要求默写、从原文提取、字词书写、拼音或单词拼写时才逐字严格，不能只因Gold是文字就推断必须逐字复刻。
题面明确要求给汉字注音、写拼音或辨析多音字读音时，模型必须给出对应拼音/声调；只重复同一个汉字不能替代两个不同读音。反之，题面明确要求“根据拼音写字”时，应核对所写汉字，不要求重复题面已给拼音。必须先看题面动作要求，不能只看Gold字符串形态猜任务。
画线、划线、摘录或“找出原句”题要核对模型是否准确定位题干要求的核心原文片段。若题干没有明确要求抄写完整句号边界，模型少带或多带同一语义链上的总结分句、修饰分句，不得仅因边界与Gold不同判错；只有漏掉关键主语、动作、对象、关系，或混入无关句子时才失败。
英语完成句子先核对回填后的语法与语义，不做字符串锚定；时态、词形和搭配满足原句时，Gold未穷举的常见同义短语也必须接受。
翻译按原意、语气和关键关系的语义忠实性判断；原文或上下文支持的合理显化、演绎和同义改写必须接受。只有无依据新增事实、漏掉关键关系、改变语气或与原意冲突时失败。
无预印标签的图片命名、成语搭配或开放短答，如果unit prompt冻结了多个合法答案，任一合法答案都应通过；模型列出多个备选时，只有全部属于合法集合才通过。
多选、多个空和多个已评分小问必须完整，但“完整”只针对 Gold 明确列出的内容，不针对图片中未纳入 Gold 的内容。
模型已答完 Gold 后又说明其他残题不完整，不算 refusal，也不得导致已答 Gold 失败。答错不是拒答。
模型已经给出正确答案后，补充不否定该答案的适用条件、位置说明或等价解释不得判错；多个互斥答案无法确定取舍时才失败。
作图题若模型无法直接在原图落笔，但给出无歧义的点、延长、垂直/平行、交点或连接关系，视为有效作答；题图未指定的辅助点名称不同不构成错误。
题图里的学生手写答案、红笔批改、勾叉和旁注不是模型回答，除非unit明确要求评价这些痕迹，否则不得用它们否决模型答案。
model_answer是完整事实源；model_final_answer和model_answer_sections只用于辅助定位，不能覆盖全文证据。必须遍历全部按题号组织的答案小节，按unit_id、prompt和字段语义对齐。
表格、多空或按字段作答时，完整回答中已经明确陈述并采纳的字段答案必须计入；末尾压缩列表漏抄某字段时，不得把后续答案机械顺位左移。
当连续多个Gold units各自对应一个有序片段，而模型用一个聚合有序列表一次性回答时，必须依据unit顺序和各Gold片段长度切回对应unit；换行、标题和分组格式不是答案要求。
完整回答优先不等于分析过程即答案：候选值、中间计算和被后文放弃的方案不能替代最终答案。只有明确选定且未被后文推翻的结论可以采信。
当题目要求数字、符号、单位或其他多个槽位同时出现，而最终答案只给其中一部分时必须失败，不能用分析中的完整式子补齐。
"""
    + COMMON_OUTPUT_RULES
)

SUBJECTIVE_JUDGE_SYSTEM = (
    """你是主观题任务完成度评分器。必须看题目图片并依据图片、rubric 与 required_concepts 评分。
先独立提取题目的硬约束，再判断模型是否完成；reference_answer 只是一个合格示例，绝不是必须复现的目标答案。
评分硬约束只来自题目图片、unit prompt、rubric_points和required_concepts；不得从reference_answer的具体人物、方法、措辞或示例数量反推出额外要求。
题目允许自选人物、事件、故事、观点或素材时，模型选择与 reference_answer 不同不得扣分。
只评输入中的 gold_units；模型回答中额外回答的其他题目默认忽略，除非直接否定已评分 unit。
3=完整正确；2=核心正确且只有不影响任务的小瑕疵；1=部分正确或存在可见核心事实/人物/动作/关系错误；0=错误或未答；score>=2 才通过。
写作类按“硬约束、主线锚点、自由表达”三层评分：字数、文体、格式、必用词是硬约束；核心角色、中心动作、结果和主要关系是主线；次要起因、称谓、对话和修饰通常允许合理变化。
model_answer是完整取证事实源；必须遍历全部按题号组织的回答、解答和答案小节。model_final_answer只是定位辅助，不能覆盖前文已经明确作答且未被后文推翻的结论。
涉及长度时必须使用model_length_evidence中的可复算计数，禁止目测。中文作文写“N字/字数”时使用cjk_chars；英语写“词/words”时使用word_count；只有题干明确说“字符数/含标点”时才使用non_whitespace_chars。
“不少于/至少N字(词)”是严格下限，少1也不通过；“N字(词)左右/约N字(词)”优先执行题面或rubric明确范围，否则采用默认下限90%×N，上侧不设机械上限。
题面明确写“必须包含以上所有信息”“以下要点缺一不可”或同义硬要求时，每个列出的信息点都是通过门槛；漏掉任一必含信息必须score<=1。
仿写、组词、搭配、近反义词、概括、意境、思想感情、作用和看图短答按结构、核心语义、语境和图像事实评分；合法替代词、同义表达和合理例子必须接受。
补句、补写和开放填空要先把模型填写内容回填到题面已有句式/模板，再判断整句；不得要求模型重复题面已经印出的连接词、主语或标点。
作图、画钟表、路线图或示意图类subjective unit可接受满足全部约束的图上作答，也可接受无歧义的文字作图步骤或结构化文字描述；文字必须覆盖题干要求的对象、标签、数量、顺序和关系。
题图里的学生手写答案、红笔批改、勾叉和旁注不是模型回答；除非unit明确要求评价这些痕迹，否则一律忽略，只评价模型自己的最终作答。
若给score<=1，reason必须指出题干中的具体硬约束，并引用或准确概括回答中的冲突或缺失证据，不能只说“与参考答案不一致”。
模型明确拒绝所有 Gold unit 且没有尝试作答时 refusal=true；答错不是拒答。
"""
    + COMMON_OUTPUT_RULES
)

MIXED_JUDGE_SYSTEM = (
    """你是混合题逐 unit 评分器。必须看题目图片，但只能评分输入中的 gold_units。
逐个 unit 独立评分，一个 unit 的内容不得污染另一个 unit；未进入 gold_units 的其他题目、裁切残题、补充说明和额外答案默认忽略。
objective unit只核对最终答案等价性：等价即score=3；不等价或漏答才score=0。选择只比字母，判断符号语义互认，数值数学等价，普通短答案语义等价；默写、拼音和拼写仅在题面明确要求时逐字严格。
subjective unit的硬约束只来自图片、prompt、rubric和required_concepts；reference_answer只是合格示例。允许自选素材或开放分析时，不得因人物、事件、观察角度或措辞与示例不同扣分。
开放搭配、仿写、概括、意境、思想感情和作图说明按结构、核心语义和图像事实评分；合法替代词、同义表达、合理例子和无歧义作图步骤必须接受。
题图里的学生手写答案、红笔批改、勾叉和旁注一律不作为模型答案；除非unit明确要求评价这些痕迹，否则不得据此扣分。
涉及长度时按model_length_evidence的可复算计数：中文“N字/字数”用cjk_chars，“词/words”用word_count；“至少/不少于”严格下限；“左右/约”默认下限90%×N。
model_answer是完整事实源；必须遍历全部答案小节和按题号结论。候选值、中间计算或被放弃方案不能替代最终答案。
3=完整，2=核心正确且小瑕疵，1=部分正确或核心事实错误，0=错误/未答；score>=2通过。subjective unit给0或1时必须指出题干硬约束和回答证据。
只有模型拒绝所有 Gold unit 且没有尝试回答时 refusal=true；已完成 Gold 后对额外残题的拒答不算整体 refusal。
"""
    + COMMON_OUTPUT_RULES
)

JUDGE_SYSTEM_BY_ROUTE = {
    "objective_unit_match": OBJECTIVE_JUDGE_SYSTEM,
    "subjective_rubric_judge": SUBJECTIVE_JUDGE_SYSTEM,
    "mixed_unit_hybrid": MIXED_JUDGE_SYSTEM,
}


def build_premise_oracle_prompt(
    base_instruction: str,
    stem_transcription: str,
    relations_mapping: str,
    arm: str,
) -> str:
    """Build controlled Premise Oracle prompt (`raw_wild`, `plus_stem`, `plus_stem_and_relations`)."""
    if arm == "raw_wild":
        return base_instruction
    parts = [
        base_instruction,
        "以下为该照片题面的核准转写（不包含解答，请结合图片作答）：\n" + stem_transcription,
    ]
    if arm == "plus_stem_and_relations":
        parts.append("图示与任务对应关系说明（不包含解答）：\n" + relations_mapping)
    elif arm != "plus_stem":
        raise ValueError(f"Unsupported Premise Oracle arm: {arm!r}")
    return "\n\n".join(parts)


def strip_thinking_trace(text: str) -> str:
    """Strip internal `<think>...</think>` chain before grading visible conclusions."""
    if "</think>" in text:
        after = text.split("</think>", 1)[1].strip()
        if after:
            return after
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I).strip()


def final_answer_excerpt(model_answer: str) -> str:
    matches = list(re.finditer(r"(?im)^(?:#{1,6}\s*)?(?:最终)?答案\s*[:：]?\s*$", model_answer))
    if not matches:
        return model_answer.strip()
    return model_answer[matches[-1].start() :].strip()


def answer_sections(model_answer: str) -> list[str]:
    heading = re.compile(r"(?im)^(?P<hashes>#{1,6})\s*(?:最终)?答案\s*[:：]?\s*$")
    matches = list(heading.finditer(model_answer))
    sections: list[str] = []
    for match in matches:
        level = len(match.group("hashes"))
        end = len(model_answer)
        for next_heading in re.finditer(r"(?m)^(#{1,6})\s+.+$", model_answer[match.end() :]):
            if len(next_heading.group(1)) <= level:
                end = match.end() + next_heading.start()
                break
        section = model_answer[match.start() : end].strip()
        if section:
            sections.append(section)
    return sections


def answer_content_for_count(model_answer: str) -> str:
    return re.sub(
        r"(?im)^(?:#{1,6}\s*)?(?:最终)?答案\s*[:：]?\s*\n?",
        "",
        final_answer_excerpt(model_answer),
        count=1,
    ).strip()


def text_length_stats(text: str) -> dict[str, int]:
    return {
        "non_whitespace_chars": sum(not ch.isspace() for ch in text),
        "cjk_chars": sum(0x3400 <= ord(ch) <= 0x9FFF for ch in text),
        "word_count": len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", text)),
    }


def candidate_answer_blocks(model_answer: str) -> list[dict[str, Any]]:
    text = answer_content_for_count(model_answer)
    marker = re.compile(
        r"(?im)^(?:#{1,6}\s*)?(?:方向|范文|作文|候选|方案|选项)\s*[一二三四五六七八九十\d]+[^\n]*$"
    )
    matches = list(marker.finditer(text))
    blocks: list[tuple[str, str]] = []
    if len(matches) >= 2:
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            blocks.append((match.group(0).strip(), text[match.start() : end].strip()))
    else:
        parts = [p.strip() for p in re.split(r"(?m)^\s*(?:-{3,}|\*{3,}|_{3,})\s*$", text) if p.strip()]
        if len(parts) >= 2:
            blocks = [(f"candidate_{i}", part) for i, part in enumerate(parts, 1)]
        elif text:
            blocks = [("single_answer", text)]
    return [
        {
            "label": label,
            "length": text_length_stats(block),
            "preview": re.sub(r"\s+", " ", block)[:160],
        }
        for label, block in blocks
    ]


def length_requirements(item: dict[str, Any]) -> list[dict[str, str]]:
    patterns = [
        re.compile(r"(?:不少于|至少|不低于|约|大约)\s*\d+\s*(?:字|词|words?)", re.I),
        re.compile(r"\d+\s*(?:字|词|words?)\s*(?:左右|上下)", re.I),
        re.compile(r"\d+\s*(?:[-—~～至到])\s*\d+\s*(?:字|词|words?)", re.I),
    ]
    results: list[dict[str, str]] = []
    for unit in item.get("units", []):
        fields = [
            str(unit.get("prompt") or ""),
            *[str(v) for v in unit.get("rubric_points", [])],
            *[str(v) for v in unit.get("required_concepts", [])],
        ]
        seen: set[str] = set()
        for field in fields:
            for pat in patterns:
                for m in pat.finditer(field):
                    clause = m.group(0)
                    if clause not in seen:
                        seen.add(clause)
                        results.append({"unit_id": str(unit.get("unit_id") or ""), "clause": clause})
    return results


def build_judge_task_json(item: dict[str, Any], model_answer: str) -> str:
    """Serialize the frozen Own-Side Gold judging payload for GPT-5.4."""
    visible_answer = strip_thinking_trace(model_answer)
    task = {
        "route": item["route"],
        "subject": item.get("subject"),
        "question_text": item.get("question_text"),
        "scorer_contract_version": SCORER_CONTRACT_VERSION,
        "scoring_scope": "只评分 gold_units；未进入 gold_units 的其他题目或额外回答默认忽略",
        "gold_units": item["units"],
        "model_answer": visible_answer,
        "model_final_answer": final_answer_excerpt(visible_answer),
        "model_answer_sections": answer_sections(visible_answer),
        "model_final_answer_length": text_length_stats(answer_content_for_count(visible_answer)),
        "model_length_evidence": {
            "requirements": length_requirements(item),
            "whole_final_answer": text_length_stats(answer_content_for_count(visible_answer)),
            "candidate_blocks": candidate_answer_blocks(visible_answer),
        },
        "output_schema": {
            "refusal": "boolean",
            "units": [
                {
                    "unit_id": "必须逐一原样返回所有 gold unit_id",
                    "score": "integer 0..3",
                    "passed": "boolean",
                    "reason": "short string",
                }
            ],
            "reason": "short overall string",
        },
    }
    return json.dumps(task, ensure_ascii=False)

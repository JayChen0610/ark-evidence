"""Conservative claim checks. They cannot establish arbitrary semantic entailment."""

import re
from copy import deepcopy

from ark_evidence.qa.generation import abstain


def check_support(question, draft):
    if draft["action"] != "answer":
        return draft
    result = deepcopy(draft)
    evidence = result["evidence"]

    def block(reason):
        return dict(
            abstain(
                "refuse",
                "原文不足以可靠回答。" + reason + " 请缩小问题范围或核对对应文档。",
                "support",
            ),
            candidates=result["candidates"],
            attempts=result["attempts"],
        )

    # Comparisons must have evidence for each explicitly named API.
    names = set(re.findall(r"\b(chat|responses|messages)\s*api\b", question.lower(), re.ASCII))
    all_text = " ".join(" ".join(e["path"]) + " " + e["quote"] for e in evidence).lower()
    if len(names) > 1 and not all(n in all_text for n in names):
        return block("没有为所比较的每个接口都找到对应原文。")
    if (
        re.search(r"哪.*消息|什么消息|结束标记", question)
        and "结束" in question
        and "结束" not in all_text
    ):
        return block("候选资料未说明结束标记。")
    for claim in result["claims"]:
        text = claim["text"]
        # If the selected evidence already contains a verbatim sequence condition,
        # make sure the individual claim also points to it.
        for phrase in re.findall(r"[\u4e00-\u9fff]{3,}(?:前|后)", text):
            for k, entry in enumerate(evidence, 1):
                if len(phrase) >= 5 and phrase[-5:] in entry["quote"] and k not in claim["refs"]:
                    claim["refs"].append(k)
                    break
        quote = " ".join(evidence[i - 1]["quote"] for i in claim["refs"])
        if re.search(r"不能同时|不可同时|严禁|禁止", text) and not re.search(
            r"不能|不得|不可|禁止|互斥|严禁", quote
        ):
            return block("所引内容没有明确禁止这一操作，不能把建议写成限制。")
        if re.search(r"所有用户|当前用户|全部用户|全体用户|启动的进程", text) and not re.search(
            r"用户|进程", quote
        ):
            return block("配置命令本身不能证明生效范围。")
        if re.search(r"不填|可省略|无须传|不用传|无需传", text) and not re.search(
            r"可选|省略|不填|无需|非必填", quote
        ):
            return block("可空和可省略的前提还需核实。")
        for event in re.findall(r"(取消|断开|关闭|中断|超时)(?:之)?前", text):
            if not re.search(event + r"(?:之)?前", quote):
                return block("原文没有明确这一事件的先后顺序。")
    return result

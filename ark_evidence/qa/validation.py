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
                "\u539f\u6587\u4e0d\u8db3\u4ee5\u53ef\u9760\u56de\u7b54\u3002"
                + reason
                + " \u8bf7\u7f29\u5c0f\u95ee\u9898\u8303\u56f4\u6216\u6838\u5bf9\u5bf9\u5e94\u6587\u6863\u3002",
                "support",
            ),
            candidates=result["candidates"],
            attempts=result["attempts"],
        )

    # Comparisons must have evidence for each explicitly named API.
    names = set(re.findall(r"\b(chat|responses|messages)\s*api\b", question.lower(), re.ASCII))
    all_text = " ".join(" ".join(e["path"]) + " " + e["quote"] for e in evidence).lower()
    if len(names) > 1 and not all(n in all_text for n in names):
        return block(
            "\u6ca1\u6709\u4e3a\u6240\u6bd4\u8f83\u7684\u6bcf\u4e2a\u63a5\u53e3\u90fd\u627e\u5230\u5bf9\u5e94\u539f\u6587\u3002"
        )
    if (
        re.search(
            r"\u54ea.*\u6d88\u606f|\u4ec0\u4e48\u6d88\u606f|\u7ed3\u675f\u6807\u8bb0", question
        )
        and "\u7ed3\u675f" in question
        and "\u7ed3\u675f" not in all_text
    ):
        return block("\u5019\u9009\u8d44\u6599\u672a\u8bf4\u660e\u7ed3\u675f\u6807\u8bb0\u3002")
    for claim in result["claims"]:
        text = claim["text"]
        # If the selected evidence already contains a verbatim sequence condition,
        # make sure the individual claim also points to it.
        for phrase in re.findall(r"[\u4e00-\u9fff]{3,}(?:\u524d|\u540e)", text):
            for k, entry in enumerate(evidence, 1):
                if len(phrase) >= 5 and phrase[-5:] in entry["quote"] and k not in claim["refs"]:
                    claim["refs"].append(k)
                    break
        quote = " ".join(evidence[i - 1]["quote"] for i in claim["refs"])
        if re.search(
            r"\u4e0d\u80fd\u540c\u65f6|\u4e0d\u53ef\u540c\u65f6|\u4e25\u7981|\u7981\u6b62", text
        ) and not re.search(
            r"\u4e0d\u80fd|\u4e0d\u5f97|\u4e0d\u53ef|\u7981\u6b62|\u4e92\u65a5|\u4e25\u7981", quote
        ):
            return block(
                "\u6240\u5f15\u5185\u5bb9\u6ca1\u6709\u660e\u786e\u7981\u6b62\u8fd9\u4e00\u64cd\u4f5c\uff0c\u4e0d\u80fd\u628a\u5efa\u8bae\u5199\u6210\u9650\u5236\u3002"
            )
        if re.search(
            r"\u6240\u6709\u7528\u6237|\u5f53\u524d\u7528\u6237|\u5168\u90e8\u7528\u6237|\u5168\u4f53\u7528\u6237|\u542f\u52a8\u7684\u8fdb\u7a0b",
            text,
        ) and not re.search(r"\u7528\u6237|\u8fdb\u7a0b", quote):
            return block(
                "\u914d\u7f6e\u547d\u4ee4\u672c\u8eab\u4e0d\u80fd\u8bc1\u660e\u751f\u6548\u8303\u56f4\u3002"
            )
        if re.search(
            r"\u4e0d\u586b|\u53ef\u7701\u7565|\u65e0\u987b\u4f20|\u4e0d\u7528\u4f20|\u65e0\u9700\u4f20",
            text,
        ) and not re.search(
            r"\u53ef\u9009|\u7701\u7565|\u4e0d\u586b|\u65e0\u9700|\u975e\u5fc5\u586b", quote
        ):
            return block(
                "\u53ef\u7a7a\u548c\u53ef\u7701\u7565\u7684\u524d\u63d0\u8fd8\u9700\u6838\u5b9e\u3002"
            )
        for event in re.findall(
            r"(\u53d6\u6d88|\u65ad\u5f00|\u5173\u95ed|\u4e2d\u65ad|\u8d85\u65f6)(?:\u4e4b)?\u524d",
            text,
        ):
            if not re.search(event + r"(?:\u4e4b)?\u524d", quote):
                return block(
                    "\u539f\u6587\u6ca1\u6709\u660e\u786e\u8fd9\u4e00\u4e8b\u4ef6\u7684\u5148\u540e\u987a\u5e8f\u3002"
                )
    return result

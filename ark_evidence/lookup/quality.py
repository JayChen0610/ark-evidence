"""Local inference for evidence screening. No relevance labels enter this module."""

import json
from functools import lru_cache
from pathlib import Path

from ark_evidence.language import SOURCE_TEXT
from ark_evidence.qa.generation import SYSTEM_PROMPT, abstain

POLICY = Path(__file__).with_name("policy.json")
STRICT = SOURCE_TEXT["strict"]
PROMPTS = {"A": SYSTEM_PROMPT, "B": SYSTEM_PROMPT + "\n" + STRICT}
VERIFY = SOURCE_TEXT["verify"]
DISAMBIGUATE = SOURCE_TEXT["disambiguate"]
FIELD_CHECK = SOURCE_TEXT["field_check"]
FIELD_CHOICE = SOURCE_TEXT["field_choice"]


def verifier(draft):
    if draft.get("route") == "parameter":
        return FIELD_CHOICE if draft.get("choices") else FIELD_CHECK
    return DISAMBIGUATE if draft.get("choices") else VERIFY


def settings():
    return json.loads(POLICY.read_text())


def record_text(question, draft):
    if draft.get("choices"):
        labels = " / ".join(c["label"] for c in draft["choices"])
        return f"\u7528\u6237\u95ee\u9898\n{question}\n\u5019\u9009\u9879\n{labels}"
    evidence = "\n".join(
        f"[{i}] {' / '.join(e['path'])} | {e['quote']}" for i, e in enumerate(draft["evidence"], 1)
    )
    answer = "\n".join(f"{c['refs']} {c['text']}" for c in draft["claims"])
    return f"\u7528\u6237\u95ee\u9898\n{question}\n\u8d44\u6599\n{evidence}\n\u5f85\u6838\u67e5\u7684\u7b54\u590d\n{answer}"


def confidence(model, question, draft):
    """Temperature-scaled two-token score, a ranking signal, not a calibrated probability."""
    import mlx.core as mx

    tokenizer = model.tokenizer
    messages = [
        dict(role="system", content=verifier(draft)),
        dict(role="user", content=record_text(question, draft)),
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    (yes,), (no,) = [tokenizer.encode(t, add_special_tokens=False) for t in ("Y", "N")]
    logits = model.model(mx.array([prompt]))[0, -1, :].astype(mx.float32)
    gap = (logits[yes] - logits[no]).item()
    import math

    return round(1 / (1 + math.exp(-gap / 4)), 6)


def gate(result, threshold, parameter_threshold=None):
    if result.get("route") == "parameter" and parameter_threshold is not None:
        threshold = parameter_threshold
    if "confidence" not in result or result["confidence"] >= threshold:
        return result
    preserved = {
        k: result[k]
        for k in ("route", "trace", "confidence", "candidates", "attempts", "ms")
        if k in result
    }
    return dict(
        abstain(
            "refuse",
            "\u627e\u5230\u4e86\u76f8\u5173\u7ae0\u8282\uff0c\u4f46\u5f15\u6587\u4e0d\u8db3\u4ee5\u786e\u8ba4\u6240\u95ee\u7684\u5177\u4f53\u6761\u4ef6\u3002\u8bf7\u6838\u5bf9\u6240\u7528\u63a5\u53e3\u6216\u63d0\u4f9b\u5bf9\u5e94\u6587\u6863\u3002",
            "threshold",
        ),
        **preserved,
    )


@lru_cache(maxsize=1)
def local_model():
    from ark_evidence.qa.providers import MLXGenerator

    return MLXGenerator()


@lru_cache(maxsize=1)
def local_index(mode="hybrid", device="mps"):
    from ark_evidence.retrieval.search import SearchIndex

    return SearchIndex(mode, device)

"""Post-hoc screening, separate from routing, generation, scoring and abstention."""

import json
import re
import sys

from ark_evidence.corpus.sources import write_json
from ark_evidence.language import SOURCE_TEXT

from .experiment import OUT, cached, key, questions
from .quality import gate, local_model, record_text, settings

RUBRIC = SOURCE_TEXT["rubric"]


def grade(case, result):
    message = record_text(case["question"], result)
    message += (
        "\n\u52a9\u624b\u7684\u52a8\u4f5c\u548c\u8bf4\u660e\uff1a"
        + result["action"]
        + " "
        + result.get("message", "")
    )
    message += (
        "\n\u9884\u671f\u52a8\u4f5c\uff1a"
        + case["expected"]
        + "\u3002\u8981\u70b9\uff1a"
        + case["point"]
    )

    def infer():
        model = local_model()
        prompt = model.tokenizer.apply_chat_template(
            [dict(role="system", content=RUBRIC), dict(role="user", content=message)],
            tokenize=False,
            add_generation_prompt=True,
        )
        return model.generate(
            model.model, model.tokenizer, prompt=prompt, max_tokens=85, verbose=False
        )

    raw = cached("judge", [local_model().name, RUBRIC, message], infer)
    parsed = re.match(r"^\s*([01])\s*([01])\s*[,\uff0c\uff1a:\u3002\-]?\s*(.*)", raw, re.S)
    if not parsed:
        return dict(
            score=0, support=0, reason="\u683c\u5f0f\u5f02\u5e38\uff0c\u9700\u590d\u6838", raw=raw
        )
    answer = result["action"] == "answer"
    return dict(
        score=int(parsed[1]),
        support=int(parsed[2]) if answer else None,
        reason=parsed[3].strip(),
        raw=raw,
    )


def batch(name, threshold=0):
    source = OUT / (name + ".json")
    data = json.loads(source.read_text())
    cases = questions(name.split("-")[0])
    assert key(cases) == data["questions_hash"] and len(cases) == len(data["trials"]) == 48
    param = settings()["parameter_threshold"] if name.endswith(("-v2", "-final")) else None
    out = dict(
        parameter_threshold=param,
        model=local_model().name,
        rubric=RUBRIC,
        run=key(data),
        threshold=threshold,
        trials={},
    )
    for case, r in zip(cases, data["trials"], strict=True):
        assert case["id"] == r["id"] and case["question"] == r["question"]
        result = gate(r, threshold, param)
        grade_row = grade(case, result)
        out["trials"][r["id"]] = grade_row
        print(name, threshold, case["id"], grade_row["raw"].strip()[:90], flush=True)
        write_json(OUT / f"{name}-judge-{threshold:g}.json", out)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, _, value = arg.partition("@")
        batch(name, float(value or 0))

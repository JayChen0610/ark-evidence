"""Post-hoc screening, separate from routing, generation, scoring and abstention."""

import json
import re
import sys

from ark_evidence.corpus.sources import write_json

from .experiment import OUT, cached, key, questions
from .quality import gate, local_model, record_text, settings

RUBRIC = """你负责初筛火山方舟文档助手的回答。只依据引文、问题和参考标注。只输出两位数字和简短理由，格式为“11 理由”。
第一位是任务完成度。正确切题回答、或应拒时明确拒答记1，答偏、误拒、漏掉所问条件、需要明确拒答却转成反问均记0。
第二位是引用支持。每条结论都能由它自己标注的原文和相连章节直接证明才记1。示例不能证明默认值。允许合理的同义表述。
目录问题给出正确章节即可，系统已附官方链接，无需再解释步骤。字段问题只查默认值时不必列举全部用法。
资料未给默认值时，明确未注明是正确的。没有作答的第二位固定为0。数字后用一句中文指出最关键依据或不足，不超过35字。"""


def grade(case, result):
    message = record_text(case["question"], result)
    message += "\n助手的动作和说明：" + result["action"] + " " + result.get("message", "")
    message += "\n预期动作：" + case["expected"] + "。要点：" + case["point"]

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
    parsed = re.match(r"^\s*([01])\s*([01])\s*[,，：:。\-]?\s*(.*)", raw, re.S)
    if not parsed:
        return dict(score=0, support=0, reason="格式异常，需复核", raw=raw)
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

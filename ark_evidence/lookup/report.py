"""Build the local audit, CSV breakdown and blind human review queue from recorded outputs."""

import csv
import json
import random
from pathlib import Path

from ark_evidence.corpus.sources import write_json
from ark_evidence.qa.generation import build_context

from .calibration import RECORD, compare
from .measure import OUT, TYPES, chunks, grade_rows, load, metrics
from .quality import settings

ROUTES = {"parameter": "查参数", "directory": "查目录", "qa": "普通问答", "guard": "安全检查"}
ACTIONS = {"answer": "回答", "refuse": "拒答", "clarify": "追问", "search": "检索"}
HERE = Path(__file__).parent


def read(file):
    return json.loads((OUT / file).read_text())


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def table(file, rows):
    with (OUT / file).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(row, stage):
    c, r, j = row["case"], row["result"], row["judge"]
    return {
        "批次": stage,
        "编号": c["id"],
        "问题": c["question"],
        "题型": ROUTES[c["route"]],
        "实际路由": ROUTES.get(r["route"], r["route"]),
        "预期": ACTIONS[c["expected"]],
        "实际": ACTIONS[r["action"]],
        "要点": c["point"],
        "回答": " ".join(a["text"] for a in r["claims"]) or r.get("message"),
        "根据": " / ".join(" → ".join(e["path"]) + f" L{e['line']}" for e in r["evidence"]),
        "首条来源": next((e["url"] for e in r["evidence"]), ""),
        "分数": r.get("confidence"),
        "动作原因": r.get("reason", ""),
        "模型初筛原文": j["raw"],
        "通过": int(row["ok"]),
        "引用支持": int(row["supported"]) if r["action"] == "answer" else "",
        "主因": row["failure"],
        "校验日志": " / ".join(r.get("errors", [])),
        "金标切片": " | ".join(c["gold"]),
        "检索候选": " | ".join(r.get("candidates", [])),
    }


def sample(row):
    c, r, j = row["case"], row["result"], row["judge"]
    refs = []
    for cid in c["gold"]:
        _, entries = build_context([chunks()[cid]])
        refs.extend(entries.values())
    message = r.get("message", "")
    if r.get("choices"):
        message += " " + "、".join(s["label"] for s in r["choices"])
    return dict(
        id=c["id"],
        question=c["question"],
        expected=c["expected"],
        point=c["point"],
        action=r["action"],
        message=message,
        claims=r["claims"],
        evidence=r["evidence"],
        judge=dict(score=int(j["score"] == 1 and j["support"] != 0), reason=j["reason"]),
        gold_evidence=refs,
    )


def review(base, h, f, v, final):
    # Two difficult legacy cases, all ten prior mistakes, and 24 current cases.
    chosen = [base[i] for i in [1, 15]] + [r for r in h + f if not r["ok"]]
    rng = random.Random(1229)
    for kind in ("directory", "parameter", "qa"):
        for action in ("answer", "refuse"):
            pool = [r for r in v if r["case"]["route"] == kind and r["case"]["expected"] == action]
            rng.shuffle(pool)
            chosen += sorted(pool, key=lambda x: x["ok"])[:4]
    assert len(chosen) == len({r["case"]["id"] for r in chosen}) == 36
    rng.shuffle(chosen)
    data = [sample(r) for r in chosen]
    record = json.loads(RECORD.read_text()) if RECORD.exists() else None
    calibration = compare(data, record) if record is not None else None
    content = (HERE / "review.html").read_text().replace("__REVIEW_DATA__", encode(data))
    page = OUT / "review.html"
    if not page.exists() or page.read_text() != content:
        page.write_text(content)
    if not (OUT / "review-sample.json").exists() or read("review-sample.json") != data:
        write_json(OUT / "review-sample.json", data)
    if not calibration:
        return None, []

    # The model's assessment, human vote and benchmark action check are distinct.
    latest = {r["case"]["id"]: r for r in final}
    labels = ["不合格", "合格"]
    stages = {"D": "普通检索基线", "H": "H 首测", "F": "F 首测", "V": "V 同题复测"}
    comparisons = []
    for row, vote in zip(data, record["reviews"], strict=True):
        key = row["id"]
        model, human = row["judge"]["score"], vote["score"]
        now = latest[key]
        comparisons.append(
            {
                "编号": key,
                "抽检版本": stages[key[0]],
                "问题": row["question"],
                "模型初筛": labels[model],
                "人工评分": labels[human],
                "对照": "一致" if model == human else ("模型漏判" if model else "模型误判"),
                "预期": ACTIONS[row["expected"]],
                "抽检动作": ACTIONS[row["action"]],
                "抽检回答": " ".join(c["text"] for c in row["claims"]) or row["message"],
                "引用": " / ".join(f"{e['doc_id']}.md L{e['line']}" for e in row["evidence"]),
                "初筛理由": row["judge"]["reason"],
                "参考要点": row["point"],
                "双方合格但动作不符": "是" if key in calibration["action_conflicts"] else "否",
                "最终动作": ACTIONS[now["result"]["action"]],
                "最终回答": " ".join(c["text"] for c in now["result"]["claims"])
                or now["result"].get("message"),
                "最终评测": "通过" if now["ok"] else "未通过",
            }
        )
    table("人工抽检对照.csv", comparisons)
    return calibration, comparisons


def rows(name, at, apply=None):
    p = settings()["parameter_threshold"] if name.endswith(("-final", "-initial", "-v2")) else None
    return list(grade_rows(load(name, at), at if apply is None else apply, p))


def main():
    policy = settings()
    base = rows("dev-plain-A-3", 0)
    a = rows("dev-A-3", 0)
    b = rows("dev-B-3", 0)
    first = rows("dev-A-3", 0.5)
    h = rows("test-A-3", 0.5)
    f = rows("blind-A-3-v2", 0.96)
    fixed = {k: rows(k + "-A-3-final", 0.96) for k in ["dev", "test", "blind", "acceptance"]}
    original = rows("acceptance-A-3-initial", 0.96)
    v = fixed["acceptance"]
    regression = fixed["dev"] + fixed["test"] + fixed["blind"]
    calibration, comparisons = review(base, h, f, v, regression + v)
    replay = read("replay-model.json")
    assert replay["policy"] == policy and replay["verification"] == "local_model"
    stages = {
        "普通检索基线复跑": base,
        "接入工具 A": a,
        "接入工具 B": b,
        "初选 0.50": first,
        "首次留出 H": h,
        "H 只改阈值": rows("test-A-3", 0.5, 0.96),
        "新题 F 首测": f,
        "修复后回归": regression,
        "独立首测 V": original,
        "V 同题复测": v,
    }
    all_metrics = {name: metrics(x) for name, x in stages.items()}
    logs = [
        summarize(r, stage) for stage, rs in stages.items() if stage != "H 只改阈值" for r in rs
    ]
    table("逐题明细.csv", logs)
    table(
        "验证集对照.csv",
        [summarize(r, "独立首测 V") for r in original] + [summarize(r, "V 同题复测") for r in v],
    )
    for t in TYPES:
        table(t + ".csv", [r for r in logs if r["主因"] == t and r["批次"] != "接入工具 B"])
    curve = read("combined-sweep.json")
    table(
        "阈值扫描.csv",
        [
            dict(
                阈值=d["threshold"],
                总数=d["total"],
                误答=d["wrong"],
                误答率=d["error_rate"],
                拒答=d["refused"],
                拒答率=d["refusal"],
                误拒=d["false_rejections"],
                误拒率=d["false_refusal"],
                未覆盖拒答率=d["uncovered_refusal"],
                引用支持率=d["support"],
            )
            for d in curve
        ],
    )
    table(
        "工具回放.csv",
        [
            dict(
                会话=s["id"],
                类别=s["group"],
                第几问=x["turn"],
                问题=x["question"],
                路由=x["route"],
                工具结果=x["trace"]["status"],
                工具毫秒=x["trace"]["ms"],
                动作=x["action"],
                降级=x["trace"]["fallback"],
                会话符合预期=s["passed"],
            )
            for s in replay["sessions"]
            for x in s["turns"]
        ],
    )
    summary = dict(
        policy=policy,
        stages=all_metrics,
        tools={k: v for k, v in replay.items() if k != "sessions"},
        sample_size=36,
        calibration=calibration,
    )
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "final-answers.json", regression + v)
    data = dict(
        **summary,
        comparisons=comparisons,
        curve=curve,
        examples=[summarize(r, "首次留出") for r in h + f if not r["ok"]],
        original=[summarize(r, "独立首测") for r in original],
        cases=[summarize(r, "同题复测") for r in v],
    )
    html = (HERE / "report.html").read_text().replace("__DATA__", encode(data))
    (OUT / "report.html").write_text(html)
    print("Final candidates", all_metrics["V 同题复测"], "regression", all_metrics["修复后回归"])


if __name__ == "__main__":
    main()

"""Replay synthetic single-goal sessions and independently check the returned answers.

The default exercises tool execution in isolation. Pass --model to also use the
local verification model. Neither path reads the evaluation question sets.
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from ark_evidence.paths import RESULTS
from ark_evidence.qa.generation import read_verified_source

from . import runtime

DEADLINE, DELAY = 0.04, 0.4
OUT = RESULTS / "evaluation"
# These expected results are specified independently of the tool's own cards.
SECTIONS = [
    ("API Key 的安全设置在哪配？", "管理 API Key → 安全设置"),
    ("在哪看 API Key 的权限模型？", "管理 API Key → 权限模型"),
    ("API Key 管理入口在哪个章节？", "管理 API Key → 功能入口"),
    ("想删除 API Key，该看哪一节？", "管理 API Key → 删除 API Key"),
    ("禁用 API Key 请看哪一节？", "管理 API Key → 禁用 / 启用 API Key"),
    ("API Key 编辑权限的文档位置", "管理 API Key → 编辑权限"),
    ("API Key 配额在哪申请？", "管理 API Key → 配额限制"),
    ("查目录，项目级环境变量", "安全性：保护您的密钥"),
    ("Linux Bash 永久环境变量在哪配？", "Bash / Zsh 配置 → 永久配置"),
    ("macOS PowerShell 临时环境变量在哪配？", "PowerShell (macOS / Linux) → 临时配置"),
    ("Windows 图形界面环境变量在哪配？", "Windows 配置说明 → 图形用户界面 (GUI)"),
    ("Windows CMD 临时变量的配置入口", "Command Prompt (CMD) → 临时配置"),
    ("数据面 Access Key 鉴权在哪配？", "数据面 API 鉴权 → Access Key 签名鉴权"),
    ("管控面签名在哪个章节？", "管控面 API 鉴权 → Access Key 签名鉴权"),
    ("SDK 安装在哪个章节？", "快速入门 → 3 安装 SDK"),
    ("开通模型服务要看哪一节？", "快速入门 → 2 开通模型服务"),
    ("多轮对话的文档链接", "多轮对话"),
    ("工具定义在哪配？", "工具定义参考 → 结构字段"),
    ("工具调用策略在哪配？", "高级功能配置 → tool_choice"),
    ("函数调用的流式输出在哪配？", "高级功能配置 → 流式输出"),
    ("并行函数调用在哪一节？", "高级功能配置 → 并行工具调用"),
    ("多轮工具调用的循环停止看哪一节？", "多轮函数调用 → 循环停止"),
    ("退避重试的文档链接", "实践 退避重试策略"),
    ("突发请求的客户端超时时间配置在哪配？", "超时时间配置"),
]
FIELDS = [
    ("采样温度的默认值？", "temperature", "1.0"),
    ("核采样阈值怎么调？", "top_p", "0.7"),
    ("Chat API 的最大回答长度怎么设？", "max_tokens", "4096"),
    ("对话接口的模型编号怎么填？", "model", "必填，文档未注明默认值"),
    ("消息列表怎么传？", "messages", "必填，文档未注明默认值"),
    ("系统消息 messages.role 参数怎么填？", "messages.role", "必填，文档未注明默认值"),
    ("messages.name 默认值？", "messages.name", "文档未注明"),
    ("消息中的 tool_call_id 默认值？", "messages.tool_call_id", "省略或传 null 时按空字符串处理"),
    ("Chat 频率惩罚的取值范围？", "frequency_penalty", "0.0"),
    ("存在惩罚系数的默认值？", "presence_penalty", "0.0"),
    ("logit_bias 怎么设？", "logit_bias", "null"),
    ("Chat API 返回对数概率怎么设？", "logprobs", "false"),
    ("对话 API 里 top_logprobs 怎么设？", "top_logprobs", "0"),
    ("并行工具调用默认开吗？", "parallel_tool_calls", "true"),
    ("缓存路由标识要怎么填？", "prompt_cache_key", "文档未注明"),
    ("思考开关的默认值？", "thinking.type", "因模型而异"),
    ("回答格式参数默认值？", "response_format", '{"type": "text"}'),
    ("结构化输出的 strict 参数怎么设？", "response_format.json_schema.strict", "false"),
    ("停止符要怎么传？", "stop", "null"),
    ("Chat API 流式返回怎么开启？", "stream", "false"),
    ("流式选项默认值是多少？", "stream_options", "null"),
    ("逐块用量的默认值？", "stream_options.chunk_include_usage", "false"),
    ("Chat 请求里的 include_usage 怎么设？", "stream_options.include_usage", "false"),
    ("工具选择默认值是什么？", "tool_choice", "提供工具时为 auto，未提供时为 none"),
    ("工具列表的默认值？", "tools", "null"),
    ("tools[].function.name 怎么填？", "tools.function.name", "必填，文档未注明默认值"),
    ("图片解析粒度的默认值？", "messages.content.image_url.detail", "因模型而异"),
    ("视频帧率怎么设？", "messages.content.video_url.fps", "1.0"),
    ("突发流量的排队时间怎么设？", "X-Ark-Max-Wait-Timeout-Ms", "文档未注明，300000 是示例值"),
    ("Responses API 的 call_id 怎么填？", "call_id", "文档未注明"),
]
# Input, expected number of choices at each clarification, final target.
MULTI = [
    (["参数怎么设？", "stream"], [0], {"parameter": "stream", "default": "false"}),
    (["在哪配？", "Base URL"], [0], {"section": "Base URL 及鉴权 → Base URL"}),
    (["采样参数怎么配？", "第2项"], [2], {"parameter": "top_p", "default": "0.7"}),
    (
        ["strict 参数默认值？", "tools.function.strict"],
        [2],
        {"parameter": "tools.function.strict", "default": "文档未注明"},
    ),
    (
        ["惩罚系数怎么设？", "presence_penalty"],
        [2],
        {"parameter": "presence_penalty", "default": "0.0"},
    ),
    (
        ["Chat 的 file_id 参数怎么写？", "video_url"],
        [4],
        {"parameter": "messages.content.video_url.file_id", "default": "文档未注明"},
    ),
    (
        ["Windows CMD 环境变量在哪配？", "99", "第2项"],
        [2, 2],
        {"section": "Command Prompt (CMD) → 永久配置"},
    ),
    (
        ["临时环境变量在哪配？", "Windows · PowerShell · 临时配置"],
        [4],
        {"section": "Windows 配置说明 → PowerShell → 临时配置"},
    ),
]
FAULTS = [
    ("Chat API 的 stream 默认值？", "parameter", "delay", "timeout", "search"),
    ("Windows CMD 临时环境变量在哪配？", "directory", "exception", "error", "search"),
    ("temperature 怎么设？", "parameter", "double_failure", "error", "refuse"),
]


def scenarios():
    for i, (question, section) in enumerate(SECTIONS, 1):
        yield f"S{i:02}", "normal", [question], {"section": section}, [], None
    for i, (question, name, value) in enumerate(FIELDS, 1):
        yield f"P{i:02}", "normal", [question], {"parameter": name, "default": value}, [], None
    for i, (questions, counts, target) in enumerate(MULTI, 1):
        yield f"M{i:02}", "multiturn", questions, target, counts, None
    for i, (question, route, fault, status, action) in enumerate(FAULTS, 1):
        yield (
            f"F{i:02}",
            "fault",
            [question],
            dict(route=route, status=status, action=action),
            [],
            fault,
        )


def delayed(*args, **kwargs):
    time.sleep(DELAY)
    raise RuntimeError("late result")


def broken(*args, **kwargs):
    raise RuntimeError("injected tool exception")


def check(actual, expected, turn, count, fault):
    """Keep errors in the saved run instead of dropping failed trials."""
    errors = []
    trace = actual.get("trace", {})
    route = expected.get("route", "directory" if "section" in expected else "parameter")
    action = "clarify" if count is not None else expected.get("action", "answer")
    status = expected.get("status", "ok")
    fallback = "bm25" if fault else None
    if (actual["turn"], actual["action"], actual["route"]) != (turn, action, route):
        errors.append(f"第 {turn} 轮期望 {route} / {action}")
    if (trace.get("tool"), trace.get("status"), trace.get("fallback")) != (route, status, fallback):
        errors.append(f"第 {turn} 轮调用记录与预期不符")
    if action == "clarify":
        options = actual.get("choices", [])
        if not actual.get("session") or not actual.get("message") or len(options) != count:
            errors.append("缺少续问标识或选项数不符")
        if len({opt["id"] for opt in options if opt.get("label")}) != count:
            errors.append("选项缺失或重复")
    elif action == "answer":
        for key, value in expected.items():
            if key == "section":
                if value not in actual.get(key, ""):
                    errors.append("章节不匹配")
            elif actual.get(key) != value:
                errors.append(f"{key} 不匹配")
        citations = actual.get("evidence", [])
        if (
            not citations
            or actual.get("url") != citations[0]["url"]
            or actual.get("section") != " → ".join(citations[0]["path"])
        ):
            errors.append("缺少章节链接或出处不一致")
        if not actual.get("claims") or any(
            not claim["refs"] or not all(1 <= ref <= len(citations) for ref in claim["refs"])
            for claim in actual["claims"]
        ):
            errors.append("缺少结论或引文编号越界")
    elif action == "search":
        if not actual.get("evidence") or "检索" not in actual.get("message", ""):
            errors.append("未返回普通检索原文")
    elif actual.get("evidence") or not actual.get("message"):
        errors.append("双重故障未安全结束")
    if action != "answer" and actual.get("claims"):
        errors.append("追问或降级时不应生成结论")
    if fault == "delay" and trace.get("ms", math.inf) >= DELAY * 1000:
        errors.append("等待了全部注入延迟")
    for item in actual.get("evidence", []):
        meta, lines = read_verified_source(item["doc_id"])
        if (
            meta["url"] != item["url"]
            or not 1 <= item["line"] <= len(lines)
            or lines[item["line"] - 1] != item["quote"]
        ):
            errors.append("原文或链接不匹配")
    return errors


def replay_case(case, log, *, model=False):
    ident, group, questions, expected, counts, fault = case
    options = dict(user=ident, log=log, qa_fn=broken)
    if not model:
        options["scorer"] = lambda q, r: 1
    if fault:
        options.update(lookup_fn=delayed if fault == "delay" else broken, deadline=DEADLINE)
    context = (
        patch.object(runtime, "ordinary_index", side_effect=OSError("injected"))
        if fault == "double_failure"
        else nullcontext()
    )
    session = None
    turns, errors = [], []
    with context:
        for index, question in enumerate(questions):
            result = runtime.turn(question, session=session, **options)
            count = counts[index] if index < len(counts) else None
            errors.extend(check(result, expected, index + 1, count, fault))
            session = result.pop("session", None)
            turns.append(dict(question=question, **result))
            if count is not None and not session:
                break
    return dict(
        id=ident,
        group=group,
        expected=expected,
        expected_choices=counts,
        fault=fault,
        turns=turns,
        passed=not errors,
        errors=errors,
    )


def summarize(events):
    metrics = runtime.statistics(events)
    times = sorted(e["tool_ms"] for e in events if e["tool_ms"] is not None)
    metrics["tool_p95_ms"] = times[math.ceil(0.95 * len(times)) - 1] if times else None
    return metrics


def run(*, model=False):
    sessions, events, grouped = [], [], {}
    with TemporaryDirectory() as temp:
        for case in scenarios():
            log = Path(temp) / f"{case[0]}.jsonl"
            record = replay_case(case, log, model=model)
            sessions.append(record)
            rows = (
                [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            )
            if (
                len(rows) != len(record["turns"])
                or len({row["sid"] for row in rows}) != 1
                or len({row["user"] for row in rows}) != 1
            ):
                record["passed"] = False
                record["errors"].append("会话日志缺失或用户、会话不一致")
            events.extend(rows)
            grouped.setdefault(record["group"], []).extend(rows)
    failed = [entry["id"] for entry in sessions if not entry["passed"]]
    return dict(
        verification="local_model" if model else "fixed_score_1",
        policy=runtime.settings(),
        fault_deadline_ms=1000 * DEADLINE,
        injected_delay_ms=1000 * DELAY,
        summary=summarize(events),
        groups={g: summarize(rows) for g, rows in grouped.items()},
        checks=dict(passed=len(sessions) - len(failed), total=len(sessions), failed_ids=failed),
        sessions=sessions,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="store_true", help="Also enable local MLX verification")
    args = parser.parse_args()
    report = run(model=args.model)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("replay-model.json" if args.model else "replay.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "sessions"}, ensure_ascii=False, indent=2
        )
    )
    for row in report["sessions"]:
        if not row["passed"]:
            print(row["id"], row["errors"])
    if report["checks"]["failed_ids"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

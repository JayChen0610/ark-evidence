"""Map explicit preview requests to validated slots, independent of model output."""

import re

from ark_evidence.qa.configuration import preview_configuration
from ark_evidence.qa.generation import abstain, screen_question

SYSTEMS = {
    "macOS": r"\bmac(?:os)?\b|苹果电脑",
    "Windows": r"\bwin(?:dows)?(?:10|11)?\b",
    "Linux": r"\blinux\b",
}
SHELLS = {
    "Zsh": r"\bzsh\b",
    "Bash": r"\bbash\b",
    "PowerShell": r"\b(?:powershell|pwsh)\b",
    "CMD": r"\bcmd\b|命令提示符",
}
SCOPES = {
    "session": r"临时|本次|当前(?:会话|终端|窗口)|\bsession\b",
    "user": r"当前用户|个人|用户级|\buser\b",
    "machine": r"所有用户|系统级|全局|\bmachine\b",
}


def match_options(patterns, question):
    return [k for k, v in patterns.items() if re.search(v, question, re.I | re.ASCII)]


def route_request(question):
    check = screen_question(question)
    if check and check["reason"] != "platform":
        return check
    if not (
        re.search(r"ARK_API_KEY|(?:方舟|ark).{0,8}(?:api[ _-]?key|密钥)", question, re.I)
        and re.search(r"(?:请|帮我|给我|生成|预览|为我|我要|替我|配置一下|设置一下)", question)
        and re.search(r"配置|设置|预览|命令|写入", question)
        and not re.search(r"区别|比较|对比|原因|为什么|能否|不要|不想|不用", question)
    ):
        return check
    systems = match_options(SYSTEMS, question)
    shells = match_options(SHELLS, question)
    scopes = match_options(SCOPES, question)
    persistent = bool(re.search(r"永久|持久|长期", question))
    if persistent and scopes == ["session"]:
        return abstain("clarify", "请只选一种生效方式，临时会话或持久配置。", "conflict")
    if persistent and not scopes and systems in (["macOS"], ["Linux"]):
        scopes = ["user"]
    if not all(len(x) == 1 for x in (systems, shells, scopes)):
        return abstain(
            "clarify",
            "请指定一个系统、一个终端和一个生效范围。Windows 持久设置还需区分当前用户或系统级。请勿提供密钥。",
            "slots",
        )
    result = preview_configuration(systems[0], shells[0], scopes[0])
    result["trace"]["source"] = "explicit_request"
    return result

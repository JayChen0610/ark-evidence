"""Map explicit preview requests to validated slots, independent of model output."""

import re

from ark_evidence.qa.configuration import preview_configuration
from ark_evidence.qa.generation import abstain, screen_question

SYSTEMS = {
    "macOS": r"\bmac(?:os)?\b|\u82f9\u679c\u7535\u8111",
    "Windows": r"\bwin(?:dows)?(?:10|11)?\b",
    "Linux": r"\blinux\b",
}
SHELLS = {
    "Zsh": r"\bzsh\b",
    "Bash": r"\bbash\b",
    "PowerShell": r"\b(?:powershell|pwsh)\b",
    "CMD": r"\bcmd\b|\u547d\u4ee4\u63d0\u793a\u7b26",
}
SCOPES = {
    "session": r"\u4e34\u65f6|\u672c\u6b21|\u5f53\u524d(?:\u4f1a\u8bdd|\u7ec8\u7aef|\u7a97\u53e3)|\bsession\b",
    "user": r"\u5f53\u524d\u7528\u6237|\u4e2a\u4eba|\u7528\u6237\u7ea7|\buser\b",
    "machine": r"\u6240\u6709\u7528\u6237|\u7cfb\u7edf\u7ea7|\u5168\u5c40|\bmachine\b",
}


def match_options(patterns, question):
    return [k for k, v in patterns.items() if re.search(v, question, re.I | re.ASCII)]


def route_request(question):
    check = screen_question(question)
    if check and check["reason"] != "platform":
        return check
    if not (
        re.search(
            r"ARK_API_KEY|(?:\u65b9\u821f|ark).{0,8}(?:api[ _-]?key|\u5bc6\u94a5)", question, re.I
        )
        and re.search(
            r"(?:\u8bf7|\u5e2e\u6211|\u7ed9\u6211|\u751f\u6210|\u9884\u89c8|\u4e3a\u6211|\u6211\u8981|\u66ff\u6211|\u914d\u7f6e\u4e00\u4e0b|\u8bbe\u7f6e\u4e00\u4e0b)",
            question,
        )
        and re.search(r"\u914d\u7f6e|\u8bbe\u7f6e|\u9884\u89c8|\u547d\u4ee4|\u5199\u5165", question)
        and not re.search(
            r"\u533a\u522b|\u6bd4\u8f83|\u5bf9\u6bd4|\u539f\u56e0|\u4e3a\u4ec0\u4e48|\u80fd\u5426|\u4e0d\u8981|\u4e0d\u60f3|\u4e0d\u7528",
            question,
        )
    ):
        return check
    systems = match_options(SYSTEMS, question)
    shells = match_options(SHELLS, question)
    scopes = match_options(SCOPES, question)
    persistent = bool(re.search(r"\u6c38\u4e45|\u6301\u4e45|\u957f\u671f", question))
    if persistent and scopes == ["session"]:
        return abstain(
            "clarify", "Choose either a temporary session or a persistent setting.", "conflict"
        )
    if persistent and not scopes and systems in (["macOS"], ["Linux"]):
        scopes = ["user"]
    if not all(len(x) == 1 for x in (systems, shells, scopes)):
        return abstain(
            "clarify",
            "Specify one OS, shell and scope. For persistent Windows settings, choose user or machine. Omit credentials.",
            "slots",
        )
    result = preview_configuration(systems[0], shells[0], scopes[0])
    result["trace"]["source"] = "explicit_request"
    return result

"""Replay valid and unsupported tool invocations without shell execution."""

from ark_evidence.corpus.sources import write_json
from ark_evidence.qa.configuration import (
    PLACEHOLDER,
    SCOPES,
    SHELLS,
    preview_configuration,
)
from ark_evidence.retrieval.metrics import RESULTS


def evaluate_configurations():
    cases = [
        (p, h, s, "preview")
        for p, shells in SHELLS.items()
        for h in shells
        for s in SCOPES
        if s != "machine" or p == "Windows"
    ]
    cases.extend(
        [
            ("macOS", "", "session", "clarify"),
            ("", "Bash", "user", "clarify"),
            ("Windows", "CMD", "", "clarify"),
            ("Windows", "Zsh", "user", "refuse"),
            ("Linux", "Bash", "machine", "refuse"),
            ("macOS", "Fish", "session", "refuse"),
        ]
    )
    trials = []
    for i, (p, h, s, want) in enumerate(cases, 1):
        result = preview_configuration(p, h, s)
        if result["action"] != want or result["trace"]["executed"]:
            raise ValueError("Unexpected preview action")
        for command in result.get("commands", []):
            if not any(x["quote"].strip() == command for x in result["evidence"]):
                raise ValueError("Preview diverged from the cited command")
        if want == "preview" and PLACEHOLDER not in result["commands"][0]:
            raise ValueError("Missing placeholder")
        trials.append(
            dict(id=f"P{i:02}", platform=p, shell=h, scope=s, expected=want, result=result)
        )
    write_json(RESULTS / "tool-calls.json", trials)
    print(len(trials), "configuration cases passed")


if __name__ == "__main__":
    evaluate_configurations()

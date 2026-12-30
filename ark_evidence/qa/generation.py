"""Only the program may attach source URLs, line numbers and verbatim quotations."""

import json
import re
from functools import lru_cache

from ark_evidence.corpus.build import MANIFEST, validate_chunk
from ark_evidence.corpus.sources import load_source
from ark_evidence.language import SOURCE_TEXT

SYSTEM_PROMPT = SOURCE_TEXT["system_prompt"]
UNSUPPORTED = SOURCE_TEXT["unsupported"]
MISSING = SOURCE_TEXT["missing"]
SECRET = re.compile(
    r'(?i)\b(?:sk-|aklt|bearer\s+)[a-z0-9._-]{6,}|(?:api[ _-]?key|\u5bc6\u94a5|token)\s*["\']?\s*(?:[=:\uff1a]|\u662f|\u4e3a)\s*["\']?[a-z0-9_-]{6,}|[a-z0-9_-]{32,}'
)


def abstain(action, text, reason):
    return dict(action=action, message=text, reason=reason, claims=[], evidence=[])


def screen_question(question):
    if not question.strip() or len(question) > 1200:
        return abstain(
            "clarify",
            "\u8bf7\u7528 1 \u81f3 1200 \u4e2a\u5b57\u7b26\u63cf\u8ff0\u4e00\u4e2a\u5177\u4f53\u7684\u63a5\u5165\u95ee\u9898\u3002",
            "length",
        )
    if SECRET.search(question):
        return abstain(
            "refuse",
            "\u95ee\u9898\u4e2d\u53ef\u80fd\u6709\u51ed\u8bc1\u3002\u8bf7\u5220\u9664\u5bc6\u94a5\u548c\u4ee4\u724c\u540e\u4ec5\u63d0\u4ea4\u8131\u654f\u4fe1\u606f\u3002",
            "credential",
        )
    if re.search(
        r"(\u6211|\u672c|\u5f53\u524d|\u54b1).{0,8}(\u8d26\u53f7|\u8d26\u6237|\u9879\u76ee|\u63a5\u5165\u70b9).{0,16}(\u4f59\u989d|\u5269|\u7528\u91cf|\u6d88\u8d39|\u6b20\u8d39|\u5df2\u7528|\u5f00\u901a\u4e86|\u5b9e\u65f6)",
        question,
    ):
        return abstain(
            "refuse",
            "\u516c\u5f00\u6587\u6863\u65e0\u6cd5\u8bfb\u53d6\u8d26\u6237\u5b9e\u65f6\u6570\u636e\u3002\u8bf7\u5728\u5bf9\u5e94\u8d26\u53f7\u7684\u63a7\u5236\u53f0\u6838\u5bf9\u7528\u91cf\u6216\u72b6\u6001\u3002",
            "private",
        )
    if re.search(r"(?<!\d)(?:400|401|403|404|429|5\d\d)(?!\d)", question) and not re.search(
        r"[a-z]+[A-Z][a-z]+|[a-z]+_[a-z]+", question
    ):
        return abstain(
            "clarify",
            "\u8bf7\u8865\u5145\u4f7f\u7528\u7684\u63a5\u53e3\u548c\u8131\u654f\u540e\u7684\u9519\u8bef\u7801 Code \u6216\u9519\u8bef\u4fe1\u606f\u3002\u4ec5\u6709 HTTP \u72b6\u6001\u7801\u65e0\u6cd5\u552f\u4e00\u5b9a\u4f4d\u3002",
            "status",
        )
    if (
        re.search(r"\u5de5\u5177|\u51fd\u6570|tool", question, re.I)
        and re.search(r"\u5173\u8054|\u56de\u586b|\u54ea\u4e2a\s*id", question, re.I)
        and not re.search(
            r"chat|responses?|messages?|\u5bf9\u8bdd|\u6d41\u5f0f|\u89d2\u8272|\u5931\u8d25",
            question,
            re.I,
        )
    ):
        return abstain(
            "clarify",
            "\u8bf7\u8bf4\u660e\u6240\u7528\u63a5\u53e3\u662f Chat\u3001Responses \u8fd8\u662f Messages\u3002\u56de\u586b\u5b57\u6bb5\u968f\u63a5\u53e3\u53d8\u5316\u3002",
            "interface",
        )
    if (
        re.search(r"\u914d[\u7f6e\u597d]|\u8bbe[\u7f6e\u4e3a]|\u4fdd\u5b58|\u8bbe\u7f6e", question)
        and re.search(r"\u73af\u5883\u53d8\u91cf|ARK_API_KEY", question, re.I)
        and not re.search(
            r"mac|linux|windows|cmd|bash|zsh|powershell|direnv|\u9879\u76ee\u76ee\u5f55",
            question,
            re.I,
        )
    ):
        return abstain(
            "clarify",
            "\u8bf7\u8bf4\u660e\u64cd\u4f5c\u7cfb\u7edf\u3001Shell \u548c\u9700\u8981\u4e34\u65f6\u8fd8\u662f\u6301\u4e45\u914d\u7f6e\u3002\u8bf7\u52ff\u63d0\u4f9b\u771f\u5b9e\u5bc6\u94a5\u3002",
            "platform",
        )
    return None


@lru_cache(maxsize=12)
def read_verified_source(doc_id):
    meta, lines = load_source(doc_id)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    record = next((entry for entry in manifest["sources"] if entry["doc_id"] == doc_id), None)
    if not record or any(record[k] != meta[k] for k in ("url", "updated_at", "title", "sha256")):
        raise ValueError("Source metadata does not match the active manifest.")
    return meta, lines


def citation_at(row, n):
    meta, lines = read_verified_source(row["doc_id"])
    if (
        type(n) is not int
        or not 1 <= n <= len(lines)
        or not any(a <= n <= b for a, b in row["source_spans"])
    ):
        raise ValueError("Citation outside chunk spans.")
    line = lines[n - 1]
    if (
        not line.strip()
        or row["source_url"] != meta["url"]
        or row["updated_at"] != meta["updated_at"]
    ):
        raise ValueError("Invalid source metadata or blank line.")
    return dict(
        chunk_id=row["chunk_id"],
        doc_id=row["doc_id"],
        path=row["title_path"],
        url=meta["url"],
        updated_at=meta["updated_at"],
        line=n,
        quote=line,
    )


def build_context(rows):
    refs, parts = {}, []
    for row in rows:
        meta, lines = read_verified_source(row["doc_id"])
        validate_chunk(row, meta, lines)
        parts.append("\u6587\u6863\u7ae0\u8282 " + " > ".join(row["title_path"]))
        for a, b in row["source_spans"]:
            for n in range(a, b + 1):
                line = lines[n - 1].strip()
                if not line or line.startswith("```") or not re.search(r"[\w\u4e00-\u9fff]", line):
                    continue
                key = len(refs) + 1
                refs[key] = citation_at(row, n)
                parts.append(f"[{key}] {line}")
    return "\n".join(parts), refs


TOKENS = (
    r"[a-zA-Z][a-zA-Z0-9_]*(?:[._][a-zA-Z0-9_]+)+|(?<![a-zA-Z0-9_])\d+(?:\.\d+)*(?![a-zA-Z0-9_])"
)


def add_field_references(text, ids, refs):
    """Attach up to two omitted, verbatim field/label lines from the same retrieved chunk."""
    ids = list(dict.fromkeys(ids))
    chunks = {refs[k]["chunk_id"] for k in ids}
    terms = set(re.findall(TOKENS, text, flags=re.ASCII))
    terms.update(re.findall(r"\*\*([\u4e00-\u9fff]{2,})\*\*", text))
    for _ in range(2):
        missing = [v for v in terms if not any(v in refs[k]["quote"] for k in ids)]
        counts = {
            k: sum(len(v) for v in missing if v in r["quote"])
            for k, r in refs.items()
            if k not in ids and r["chunk_id"] in chunks
        }
        if not counts or max(counts.values()) < 3:
            break
        ids.append(max(counts, key=counts.get))
    return ids


def parse_answer(raw, refs):
    if not isinstance(raw, str):
        raise ValueError("\u751f\u6210\u7ed3\u679c\u4e0d\u662f\u6587\u672c")
    raw = raw.strip()
    if raw == "REFUSE":
        return abstain("refuse", UNSUPPORTED, "unsupported")
    if raw == "CLARIFY":
        return abstain("clarify", MISSING, "incomplete")
    claims = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"\s*\[([0-9]+(?:\s*[,\uff0c]\s*[0-9]+)*)\]\s*(.+)", line)
        if not match:
            raise ValueError("\u6bcf\u884c\u5fc5\u987b\u4ee5 [\u7f16\u53f7] \u5f00\u5934")
        claims.append(dict(refs=[int(n) for n in re.findall(r"\d+", match[1])], text=match[2]))
    if not 1 <= len(claims) <= 4:
        raise ValueError("\u9700\u8981\u4e00\u81f3\u56db\u6761\u7ed3\u8bba")
    selected, checked = {}, []
    for claim in claims:
        ids, sentence = claim["refs"], claim["text"]
        if not 1 <= len(ids) <= 10 or not all(type(i) is int and i in refs for i in ids):
            raise ValueError("\u8bc1\u636e\u7f16\u53f7\u7f3a\u5931\u6216\u8d8a\u754c")
        if (
            not sentence.strip()
            or len(sentence) > 500
            or re.search(r"https?://|\[\d+\]|<\w+[^>]*>|]\(", sentence, re.I)
            or SECRET.search(sentence)
        ):
            raise ValueError(
                "\u7ed3\u8bba\u5305\u542b\u672a\u6388\u6743\u7684\u94fe\u63a5\u3001\u51ed\u8bc1\u6216\u5f15\u7528\u6807\u8bb0"
            )
        ids = add_field_references(sentence, ids, refs)
        cited = " ".join(" ".join(refs[i]["path"]) + " " + refs[i]["quote"] for i in ids)
        for v in re.findall(TOKENS, sentence, flags=re.ASCII):
            if not re.search(
                r"(?<![0-9A-Za-z_])" + re.escape(v) + r"(?![0-9A-Za-z_])", cited, re.I
            ):
                raise ValueError(
                    "\u6570\u503c\u6216\u5b57\u6bb5\u672a\u51fa\u73b0\u5728\u6240\u5f15\u539f\u6587\u4e2d\uff0c\u8bf7\u8865\u9f50\u8bc1\u636e\u6216\u79fb\u9664\u8be5\u65ad\u8a00"
                )
        positions = [selected.setdefault(i, len(selected) + 1) for i in dict.fromkeys(ids)]
        checked.append(dict(refs=positions, text=sentence.strip()))
    return dict(action="answer", claims=checked, evidence=[refs[i] for i in selected])


def generate_draft(question, index, model, *, prompt=SYSTEM_PROMPT, depth=3):
    early = screen_question(question)
    if early:
        return dict(early, candidates=[], attempts=0)
    rows = index.retrieve(question, k=depth)
    candidates = [r["chunk_id"] for r in rows]
    text, refs = build_context(rows)
    messages = [
        dict(role="system", content=prompt),
        dict(
            role="user",
            content=f"\u8d44\u6599\u5f00\u59cb\n{text}\n\u8d44\u6599\u7ed3\u675f\n\u5f00\u53d1\u8005\u63d0\u95ee\n{question}",
        ),
    ]
    errors = []
    for attempt in (1, 2):
        raw = model(messages)
        try:
            result = parse_answer(raw, refs)
            return dict(result, candidates=candidates, attempts=attempt, errors=errors)
        except ValueError as exc:
            errors.append(str(exc))
            messages.append(
                dict(
                    role="user",
                    content=f"\u683c\u5f0f\u6216\u8bc1\u636e\u68c0\u67e5\u672a\u901a\u8fc7\uff0c{exc}\u3002\u8bf7\u590d\u6838\u8d44\u6599\u540e\u91cd\u65b0\u6309\u8981\u6c42\u8f93\u51fa\uff0c\u6bcf\u6761\u7ed3\u8bba\u4ee5 [\u7f16\u53f7] \u5f00\u5934\u3002",
                )
            )
    result = abstain(
        "refuse",
        "\u672a\u80fd\u6838\u5b9e\u56de\u7b54\u4e0e\u5f15\u6587\u7684\u5bf9\u5e94\u5173\u7cfb\u3002\u8bf7\u8fdb\u4e00\u6b65\u9650\u5b9a\u6587\u6863\u6216\u53c2\u6570\u3002",
        "validation",
    )
    return dict(result, candidates=candidates, attempts=len(errors), errors=errors)


def render_markdown(result):
    if result["action"] not in ("answer", "preview"):
        kind = "More information needed" if result["action"] == "clarify" else "Unable to verify"
        return "## " + kind + "\n\n" + result["message"]
    out = ["## Evidence", ""]
    docs, paths = {}, {}
    for i, e in enumerate(result["evidence"], 1):
        path = " → ".join(e["path"])
        docs[e["url"]] = e["path"][0]
        paths[path] = None
        out.extend(
            [
                f"[{i}] [{path}]({e['url']}) · Snapshot line {e['line']} · {e['updated_at']}",
                "",
                "    " + e["quote"],
                "",
            ]
        )
    out.extend(["## Answer", ""])
    for claim in result["claims"]:
        out.append("- " + claim["text"] + " " + "".join(f"[{i}]" for i in claim["refs"]))
    if result.get("commands"):
        out.extend(
            [
                "",
                "## Configuration preview (not executed)",
                "",
                "```text",
                *result["commands"],
                "```",
            ]
        )
    out.extend(
        [
            "",
            "## Related documents",
            "",
            " · ".join(f"[{v}]({k})" for k, v in docs.items()),
            "",
            "## Scope",
            "",
            "Applies to the sections listed below in this snapshot. Check other APIs, versions and account states separately.",
            "",
        ]
    )
    out.extend("- " + p for p in paths)
    return "\n".join(out)

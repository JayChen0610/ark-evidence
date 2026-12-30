"""Two read-only tools. Resolve a name, disambiguate, then cite pinned source lines."""

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from ark_evidence.corpus.build import read_chunks, validate_chunk
from ark_evidence.paths import DATA
from ark_evidence.qa.generation import abstain, citation_at, read_verified_source, screen_question

from .fields import AUTH, BURST, CATALOG, ENV, FIELDS, FLOW, KEYS, MISSING, REQUIRED, Field

PATTERNS = CATALOG["patterns"]
LABELS = CATALOG["sections"]
MESSAGES = CATALOG["messages"]

DIRECTORY = re.compile(PATTERNS["directory"])
PARAMETER = re.compile(PATTERNS["parameter"])
ORDINARY = re.compile(PATTERNS["ordinary"])
IDENTIFIER = re.compile(r"[a-z][a-z0-9_]*(?:[-.][a-z0-9_]+)*")
UNSUPPORTED = re.compile(PATTERNS["unsupported"])
# Bind aliases to exact field paths. Equal hits (e.g. strict) are deliberately not ranked.
ALIASES = CATALOG["aliases"]


def normalize(question):
    q = unicodedata.normalize("NFKC", question).lower()
    q = re.sub(r"\[\d*\](?=\.)", "", q)
    q = re.sub(r"\btop[ -]p\b", "top_p", q, flags=re.ASCII)
    q = re.sub(r"[`‘’“”]", "", q)
    # Preserve adjacent identifiers in prompts such as "Chat API stream".
    q = re.sub(r"(?<=[a-z0-9_])\s+(?=[a-z])", " ", q)
    q = re.sub(
        r"(?<![a-z0-9_])(?:chat|messages|responses|api|access|base|coding|function|json|command) (?=api\b|api|key|url|plan|calling|schema|prompt)",
        lambda m: m[0].strip(),
        q,
    )
    return re.sub(r"(?<![a-z0-9_])\s+|\s+(?![a-z])", "", q)


def route(question):
    """Route only navigation and single-setting intents. Leave explanation to RAG."""
    q = normalize(question)
    if DIRECTORY.search(q):
        return "directory"
    if re.search(PATTERNS["omitted"], q) and PARAMETER.search(q) and len(field_matches(q)) == 1:
        return "parameter"
    if ORDINARY.search(q) and PATTERNS["explicit_parameter"] not in q:
        return None
    if PARAMETER.search(q) or (PATTERNS["default_behavior"] in q and field_matches(q)):
        if re.search(PATTERNS["configuration"], q):
            if not re.search(PATTERNS["field_name"], q):
                return None
        return "parameter"
    return None


@dataclass(frozen=True)
class Target:
    id: str
    label: str
    doc: str
    lines: tuple[int, ...]
    field: Field | None = None


def field_target(name, field=None):
    value = field or FIELDS[name]
    return Target(name, name, value.doc, value.lines, value)


def section(label, doc, *lines):
    return Target(f"{doc}:{lines[0]}", label, doc, lines)


@lru_cache(maxsize=1)
def index():
    """Line addresses are only meaningful for the original Markdown revisions."""
    pinned = json.loads((DATA / "snapshot.json").read_text(encoding="utf-8"))
    by_doc = {d["doc_id"]: d for d in pinned["sources"]}
    rows = {}
    for row in read_chunks():
        for start, end in row["source_spans"]:
            for n in range(start, end + 1):
                rows.setdefault((row["doc_id"], n), row)
    return by_doc, rows


def sources(target):
    pinned, rows = index()
    meta, lines = read_verified_source(target.doc)
    if any(pinned[target.doc][key] != meta[key] for key in ("sha256", "url", "title")):
        raise ValueError("Lookup card does not match the active source revision")
    evidence = []
    for n in target.lines:
        row = rows[target.doc, n]
        validate_chunk(row, meta, lines)
        evidence.append(citation_at(row, n))
    return evidence


def env_targets(q):
    windows = re.search(PATTERNS["windows"], q)
    unix = re.search(PATTERNS["unix"], q)
    shell = re.search(PATTERNS["shell"], q)
    persistent = re.search(PATTERNS["persistent"], q)
    session = re.search(PATTERNS["session"], q)
    if re.search(PATTERNS["verify"], q):
        return [section(LABELS["verify_configuration"], ENV, 181, 203)]
    if not (windows or unix or shell or persistent or session):
        return [section(LABELS["environment_guide"], ENV, 1, 5, 7)]
    groups = [
        ("macOS / Linux · Bash / Zsh", not windows, r"bash|zsh", 46, 61),
        ("macOS / Linux · PowerShell", not windows, r"powershell|pwsh", 95, 100),
        ("Windows · CMD", not unix, r"cmd|commandprompt", 130, 139),
        ("Windows · PowerShell", not unix, r"powershell|pwsh", 152, 161),
    ]
    candidates = []
    for label, platform_matches, available, temporary, permanent in groups:
        if not platform_matches or (shell and not re.search(available, q)):
            continue
        if not persistent:
            candidates.append(section(label + LABELS["temporary"], ENV, temporary))
        if not session:
            if permanent == 61:
                line = 68 if "bash" in q else 61
                candidates.append(section(label + LABELS["persistent"], ENV, line, 75, 78))
            elif permanent in (139, 161):
                candidates.append(
                    section(label + LABELS["persistent"], ENV, permanent, permanent + 3)
                )
            else:
                candidates.append(section(label + LABELS["persistent"], ENV, 100, 110, 113))
    if (
        (windows or re.search(PATTERNS["gui"], q))
        and not session
        and (not shell or re.search(PATTERNS["gui"], q))
    ):
        candidates.append(section(LABELS["windows_gui"], ENV, 169, 171, 175))
    return candidates


def directory(q):
    """Resolve named configuration sections before looking for individual fields."""
    if re.search(PATTERNS["base_url"], q):
        return [section("Base URL", AUTH, 19, 21, 15)]
    if re.search(PATTERNS["directory_environment"], q):
        return [section(LABELS["directory_environment"], ENV, 217, 225, 232)]
    if re.search(PATTERNS["project_environment"], q):
        return [section(LABELS["project_environment"], ENV, 211, 213)]
    if re.search(PATTERNS["key_management"], q):
        for pattern, label, doc, lines in [
            (PATTERNS["edit_permissions"], LABELS["edit_permissions"], KEYS, (34, 38)),
            (PATTERNS["security"], LABELS["security"], KEYS, (52, 56, 58)),
            (PATTERNS["quota"], LABELS["quota"], KEYS, (68, 70, 72)),
            (PATTERNS["toggle_key"], LABELS["toggle_key"], KEYS, (44, 46)),
            (PATTERNS["delete_key"], LABELS["delete_key"], KEYS, (64,)),
            (PATTERNS["inspect_key"], LABELS["inspect_key"], KEYS, (26,)),
            (PATTERNS["permission_model"], LABELS["permission_model"], KEYS, (15, 17)),
            (PATTERNS["obtain_key"], LABELS["obtain_key"], "api-key", (7, 9, 11)),
            (PATTERNS["manage_keys"], LABELS["manage_keys"], KEYS, (5, 7)),
            (PATTERNS["permission"], LABELS["edit_permissions"], KEYS, (34, 38)),
        ]:
            if re.search(pattern, q):
                return [section(label, doc, *lines)]
    if re.search(PATTERNS["authentication"], q):
        if PATTERNS["control_plane"] in q:
            return [section(LABELS["control_signature"], AUTH, 94, 98, 100)]
        if "access" in q:
            return [section(LABELS["access_key_auth"], AUTH, 76, 78)]
        if "chat" in q and not re.search(r"authorization|bearer|api[_-]?key", q):
            return [section(LABELS["chat_auth"], "chat-api", 9, 11)]
        if re.search(PATTERNS["auth_header"], q):
            return [section(LABELS["key_header"], AUTH, 37, 40)]
        return [section(LABELS["data_auth"], AUTH, 25), section(LABELS["control_auth"], AUTH, 82)]
    if re.search(PATTERNS["environment"], q):
        return env_targets(q)
    if re.search(PATTERNS["api_key"], q):
        return [section(LABELS["configure_key"], "api-key", 17, 19)]
    for pattern, label, doc, lines in [
        (PATTERNS["enable_service"], LABELS["enable_service"], "quick-start", (51,)),
        (PATTERNS["install_sdk"], LABELS["install_sdk"], "quick-start", (214, 230, 243)),
        (PATTERNS["conversation"], LABELS["conversation"], "text-generation", (164, 181, 183, 195)),
        (PATTERNS["async_output"], LABELS["async_output"], "text-generation", (241,)),
        (PATTERNS["stop_loop"], LABELS["stop_loop"], FLOW, (1324,)),
        (PATTERNS["multi_turn_tools"], LABELS["multi_turn_tools"], FLOW, (1298,)),
        (PATTERNS["tool_response"], LABELS["tool_response"], FLOW, (24, 25, 26)),
        (PATTERNS["streaming_tools"], LABELS["streaming_tools"], FLOW, (1225,)),
        (PATTERNS["parallel_tools"], LABELS["parallel_tools"], FLOW, (1942, 1944, 1946)),
        (PATTERNS["tool_choice"], LABELS["tool_choice"], FLOW, (1128, 1130)),
        (PATTERNS["tool_definition"], LABELS["tool_definition"], FLOW, (819, 823, 825)),
        (PATTERNS["backoff"], LABELS["backoff"], BURST, (1017,)),
        (PATTERNS["client_smoothing"], LABELS["client_smoothing"], BURST, (317,)),
        (PATTERNS["qps_ramp"], LABELS["qps_ramp"], BURST, (791,)),
        (PATTERNS["timeout"], LABELS["timeout"], BURST, (114, 118, 122, 124)),
        (PATTERNS["burst_queue"], LABELS["burst_queue"], BURST, (110,)),
    ]:
        if re.search(pattern, q):
            return [section(label, doc, *lines)]
    if re.search(PATTERNS["function_calling"], q) and not field_matches(q):
        return [
            section(LABELS["tool_mechanism"], FLOW, 42),
            section(LABELS["tool_definition"], FLOW, 819),
        ]
    return []


def field_matches(q):
    found = []
    for term in IDENTIFIER.findall(q):
        names = [name for name in FIELDS if name.lower() == term]
        if not names:
            names = [name for name in FIELDS if name.lower().endswith("." + term)]
        found.extend(names)
    if not found:
        hits = [alias for alias in ALIASES if alias in q]
        for alias in hits:
            if not any(alias != other and alias in other for other in hits):
                found.extend(ALIASES[alias].split())
    # Use explicit qualifiers to narrow collisions on leaf names.
    if len(found) > 1:
        for pattern, prefix in [
            (PATTERNS["tool_field"], "tools."),
            (PATTERNS["format_field"], "response_format."),
            (PATTERNS["image"], "messages.content.image_url."),
            (PATTERNS["video"], "messages.content.video_url."),
            (PATTERNS["audio"], "messages.content.input_audio."),
            (PATTERNS["file"], "messages.content.file."),
        ]:
            if re.search(pattern, q):
                subset = [name for name in found if name.startswith(prefix)]
                if subset:
                    found = subset
                    break
    return list(dict.fromkeys(found))


def targets(q, tool):
    if UNSUPPORTED.search(q) or "codingplan" in q:
        return []
    # A named subfield is binding. Never back off to a known parent or a Chinese alias.
    for term in IDENTIFIER.findall(q):
        if (
            "." in term
            or ("_" in term and term not in {"ark_api_key", "api_key", "base_url", "access_key"})
        ) and not any(n.lower() == term or n.lower().endswith("." + term) for n in FIELDS):
            return []
    if tool == "directory":
        sections = directory(q)
        if sections:
            # Exact object names are not enough to prove a scheduled or automated operation.
            qualifiers = re.findall(
                PATTERNS["operations"],
                q,
            )
            if qualifiers:
                sections = [
                    s
                    for s in sections
                    if all(word in " ".join(e["quote"] for e in sources(s)) for word in qualifiers)
                ]
            return sections
    names = field_matches(q)
    if "responses" in q:
        names = [n for n in names if n in {"previous_response_id", "call_id"}]
    elif "messagesapi" in q:
        names = [n for n in names if n == "tool_use_id"]
    elif "chat" in q or PATTERNS["chat_endpoint"] in q:
        names = [n for n in names if n not in {"tool_use_id", "call_id", "previous_response_id"}]
    if "accesskey" in q and names == ["model"] and PATTERNS["control_plane"] not in q:
        return [
            field_target(
                "model",
                Field(MISSING, MESSAGES["access_key_model"], (78,), AUTH),
            )
        ]
    if re.search(PATTERNS["unsupported_endpoint"], q):
        return []
    return [field_target(name) for name in names]


def refine_section(question, options):
    """Find a named example or a more specific child section in the requested document."""
    from ark_evidence.qa.generation import build_context

    from .runtime import ordinary_index

    q = normalize(question)
    if UNSUPPORTED.search(q) or re.search(PATTERNS["automation"], q):
        return options
    named = re.search(PATTERNS["document_title"], question)
    scope = None
    if named:
        docs = {m["title"]: key for key, m in index()[0].items()}
        scope = docs.get(named[1])
        if not scope:
            return []
    ids = set(re.findall(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:[A-Z][a-z]+)+)\b", question, re.ASCII))
    ids -= {"API", "SDK", "URL", "CMD", "ID", "PowerShell"}
    if len(options) == 1 and ids and not scope:
        e = sources(options[0])
        cited = " ".join([" ".join(e[0]["path"]), *(r["quote"] for r in e)])
        if all(t in cited for t in ids):
            return options
    if not (scope or ids or (len(options) > 1 and re.search(PATTERNS["examples"], q))):
        return options
    if len(options) == 1 and not scope and not any(re.search("[a-z]", v) for v in ids):
        return options
    if scope and len(options) == 1 and options[0].doc == scope:
        return options
    if len(options) > 1 and not scope and not re.search(PATTERNS["examples"], q):
        return options
    rows, bm25 = ordinary_index()
    order, _ = bm25.rank(question)
    relevant = {o.doc for o in options}
    terms = {s[i : i + 2] for s in re.findall(r"[\u3400-\u9fff]+", q) for i in range(len(s) - 1)}
    terms.update(IDENTIFIER.findall(q))
    for i in order[:6]:
        row = rows[i]
        if scope and row["doc_id"] != scope:
            continue
        if not scope and relevant and row["doc_id"] not in relevant:
            continue
        if len(row["title_path"]) < 2:
            continue
        body = row["text"].partition("\n")[2]
        if not all(re.search(r"\b" + re.escape(t) + r"\b", row["text"], re.ASCII) for t in ids):
            continue
        if not ids and sum(t in body.lower() for t in terms) < 4:
            continue
        if len(options) == 1 and not scope and not any(v in body for v in ids):
            continue
        _, refs = build_context([row])

        def weight(entry):
            line = entry["quote"].lower()
            return sum((len(t) if t.isascii() else 1) for t in terms if t in line)

        matches = sorted((e for e in refs.values() if weight(e) > 0), key=weight, reverse=True)
        if matches:
            return [
                section(row["title_path"][-1], row["doc_id"], *(e["line"] for e in matches[:2]))
            ]
    return [] if scope else options


def lookup(question, tool, *, choice=None):
    """A choice can select only one of the original query's matching targets."""
    if tool not in ("directory", "parameter"):
        raise ValueError("Unknown tool")
    guard = screen_question(question)
    if guard and guard["reason"] in {"credential", "private", "length"}:
        return guard
    q = normalize(question)
    options = targets(q, tool)
    if tool == "directory":
        options = refine_section(question, options)
    if not options:
        if not re.sub(
            PATTERNS["filler"],
            "",
            q,
        ):
            label = (
                MESSAGES["parameter_target"] if tool == "parameter" else MESSAGES["section_target"]
            )
            return abstain(
                "clarify", MESSAGES["missing_target"].format(label=label), "missing_target"
            )
        return abstain(
            "refuse",
            MESSAGES["unlisted"],
            "unlisted",
        )
    if choice is not None or len(options) > 1:
        selected = next((item for item in options if item.id == choice), None)
        if selected is None:
            result = abstain("clarify", MESSAGES["ambiguous"], "ambiguous")
            result["choices"] = [{"id": item.id, "label": item.label} for item in options]
            return result
    else:
        selected = options[0]
    evidence = sources(selected)
    section_path = " → ".join(evidence[0]["path"])
    info = dict(section=section_path, url=evidence[0]["url"])
    if tool == "directory":
        text = MESSAGES["section"].format(section_path=section_path)
        if selected.field and not section_path.endswith(selected.id):
            text += MESSAGES["find_field"].format(selected=selected)
    else:
        field = selected.field
        info.update(parameter=selected.id, default=field.default)
        text = MESSAGES["literal_default"].format(selected=selected, field=field)
        if not re.fullmatch(r"false|true|null|[0-9.]+|\{.+\}", field.default):
            text = MESSAGES["conditional_default"].format(selected=selected, field=field)
        if field.default in (REQUIRED, MISSING):
            text = MESSAGES["missing_default"].format(selected=selected, field=field)
            if field.default == REQUIRED:
                text = MESSAGES["required_field"].format(selected=selected, field=field)
    return dict(
        action="answer",
        claims=[dict(text=text, refs=list(range(1, len(evidence) + 1)))],
        evidence=evidence,
        **info,
    )

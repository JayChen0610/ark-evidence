"""Two read-only tools, bounded calls, local retrieval fallback and turn metadata."""

import json
import re
from collections import Counter
from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from threading import BoundedSemaphore, Lock, Thread
from time import monotonic, perf_counter
from uuid import uuid4

from ark_evidence.corpus.build import read_chunks
from ark_evidence.paths import ROOT
from ark_evidence.qa.generation import (
    abstain,
    build_context,
    generate_draft,
    screen_question,
)
from ark_evidence.qa.routing import route_request
from ark_evidence.qa.validation import check_support

from .quality import PROMPTS, confidence, gate, local_index, local_model, settings

LOG = ROOT / ".runtime" / "events.jsonl"
SLOTS = BoundedSemaphore(4)
LOCK = Lock()
PENDING = {}
TOOLS = ("directory", "parameter")


def bounded(fn, budget):
    """A timed-out worker cannot keep a request (or CLI process) alive. Bound stranded workers."""
    if not SLOTS.acquire(blocking=False):
        return "busy", None
    result = Queue(maxsize=1)

    def worker():
        try:
            value = fn()
            if (
                not isinstance(value, dict)
                or value.get("action") not in {"answer", "clarify", "refuse"}
                or (
                    value["action"] == "answer"
                    and not (value.get("claims") and value.get("evidence"))
                )
            ):
                raise ValueError("invalid tool response")
            result.put(("ok", value))
        except TimeoutError:
            result.put(("timeout", None))
        except Exception:
            result.put(("error", None))
        finally:
            SLOTS.release()

    Thread(target=worker, daemon=True).start()
    try:
        return result.get(timeout=budget)
    except Empty:
        return "timeout", None


@lru_cache(maxsize=1)
def ordinary_index():
    from ark_evidence.retrieval.lexical import BM25

    rows = list(read_chunks())
    return rows, BM25([r["text"] for r in rows])


def fallback(question, reason):
    """No model, no retry loop and no inferred answer. Return only verified source matches."""
    msg = "Showing keyword search results. Check the source passages for applicability."
    try:
        rows, index = ordinary_index()
        order, _ = index.rank(question)
        matches = []
        for i in order[:3]:
            _, refs = build_context([rows[i]])
            if refs:
                from ark_evidence.retrieval.lexical import tokenize

                terms = set(tokenize(question))
                entry = max(
                    refs.values(), key=lambda e: len(terms.intersection(tokenize(e["quote"])))
                )
                matches.append(entry)
        if matches:
            return dict(action="search", reason=reason, claims=[], evidence=matches, message=msg)
    except Exception:
        pass
    return abstain(
        "refuse",
        "Keyword search found no verifiable source. Specify a field or section and try again.",
        reason,
    )


def lookup_draft(
    question,
    *,
    tool=None,
    choice=None,
    deadline=0.7,
    lookup_fn=None,
    prompt="B",
    depth=3,
    mode="hybrid",
    device="mps",
    model=None,
    qa_fn=None,
    tools=True,
):
    """Generate an unthresholded candidate. An explicit negative tool match is terminal."""
    if tools:
        from . import catalog

    check = screen_question(question)
    if check and check["reason"] in {"length", "credential", "private"}:
        return dict(check, route="guard")
    routed = route_request(question)
    if routed and routed.get("trace") and not choice:
        return dict(routed, route="preview")
    selected = (tool or catalog.route(question)) if tools else None
    if selected in TOOLS:
        started = perf_counter()
        lookup_fn = lookup_fn or catalog.lookup
        status, result = bounded(lambda: lookup_fn(question, selected, choice=choice), deadline)
        trace = dict(
            tool=selected,
            status=status,
            ms=round((perf_counter() - started) * 1000, 2),
            fallback=None if status == "ok" else "bm25",
        )
        if status != "ok":
            result = fallback(question, status)
        return dict(result, route=selected, trace=trace)
    if routed:
        return dict(routed, route="guard")
    if qa_fn:
        return dict(qa_fn(question, prompt, depth), route="qa")
    draft = generate_draft(
        question,
        local_index(mode, device),
        model or local_model(),
        prompt=PROMPTS[prompt],
        depth=depth,
    )
    return dict(check_support(question, draft), route="qa")


def ask(question, *, policy=None, scorer=None, selected_label="", **options):
    """Run the same acceptance policy during evaluation and inference."""
    start = perf_counter()
    policy = settings() if policy is None else policy
    question = question.strip()
    try:
        draft = lookup_draft(question, prompt=policy["prompt"], depth=policy["depth"], **options)
    except (OSError, ImportError, ValueError, RuntimeError, KeyError):
        draft = dict(fallback(question, "inference"), route="bm25")
    if draft["action"] == "answer" or draft.get("choices"):
        try:
            if selected_label:
                question += " \u6211\u9009\u62e9 " + selected_label
            draft["confidence"] = (scorer or (lambda q, r: confidence(local_model(), q, r)))(
                question, draft
            )
            draft = gate(draft, policy["threshold"], policy.get("parameter_threshold"))
        except (OSError, ImportError, RuntimeError, ValueError):
            draft = dict(
                fallback(question, "verification"),
                route=draft["route"],
                trace=dict(draft.get("trace", {}), fallback="bm25"),
            )
    return dict(draft, ms=round((perf_counter() - start) * 1000, 1))


def turn(question, *, session=None, user=None, log=LOG, **options):
    """Continuation tokens are opaque and single-use. No questions or free text go to disk."""
    now = monotonic()
    with LOCK:
        for key in [k for k, v in PENDING.items() if now - v["at"] > 900]:
            del PENDING[key]
        state = PENDING.pop(session, None)
    sid = state["sid"] if state else uuid4().hex
    n = state["n"] + 1 if state else 1
    actor = state["actor"] if state else sha256((user or sid).encode()).hexdigest()[:20]
    question = question.strip()
    if state and question and not screen_question(question):
        choices = state["choices"]
        selection = re.fullmatch(r"\u7b2c?(\d{1,2})[\u4e2a\u9879]?", question)
        found = [
            c
            for i, c in enumerate(choices, 1)
            if (selection and int(selection[1]) == i)
            or question.casefold() in {c["id"].casefold(), c["label"].casefold()}
        ]
        if not found and choices and len(question) >= 2:
            found = [c for c in choices if question.casefold() in c["label"].casefold()]
        if len(found) == 1:
            question = state["question"]
            options.update(
                tool=state["route"], choice=found[0]["id"], selected_label=found[0]["label"]
            )
        elif choices and selection:
            question = state["question"]
            options["tool"] = state["route"]
        elif (
            not choices
            and len(question) <= 80
            and not re.search(
                r"[?\uff1f]|\u54ea\u91cc|\u600e\u4e48|\u5982\u4f55|\u5728\u54ea", question
            )
        ):
            question = state["question"] + " \u8865\u5145\uff1a" + question
    result = ask(question, **options)
    if result["action"] == "clarify" and question and result.get("reason") != "length":
        key = uuid4().hex
        with LOCK:
            if len(PENDING) >= 256:
                PENDING.pop(next(iter(PENDING)))
            PENDING[key] = dict(
                sid=sid,
                n=n,
                actor=actor,
                at=now,
                choices=result.get("choices", []),
                question=question,
                route=result["route"],
            )
        result["session"] = key
    result["turn"] = n
    trace = result.get("trace", {})
    event = dict(
        at=datetime.now().astimezone().isoformat(timespec="seconds"),
        user=actor,
        sid=sid,
        turn=n,
        route=result["route"],
        action=result["action"],
        ms=result["ms"],
        status=trace.get("status"),
        tool_ms=trace.get("ms"),
        fallback=trace.get("fallback"),
    )
    if log:
        try:
            with LOCK:
                Path(log).parent.mkdir(parents=True, exist_ok=True)
                with Path(log).open("a", encoding="utf-8") as f:
                    f.write(json.dumps(event) + "\n")
        except OSError:
            result["logging"] = "unavailable"
    return result


def statistics(events):
    calls = [e for e in events if e["route"] in TOOLS]
    ok = sum(e["status"] == "ok" for e in calls)
    users = len({e["user"] for e in events})
    sessions = len({e["sid"] for e in events})
    return dict(
        users=users,
        sessions=sessions,
        questions=len(events),
        calls=len(calls),
        success=ok,
        statuses=dict(Counter(e["status"] for e in calls)),
        fallbacks=sum(bool(e["fallback"]) for e in events),
        success_rate=ok / len(calls) if calls else None,
        questions_per_user=len(events) / users if users else None,
        questions_per_session=len(events) / sessions if sessions else None,
    )

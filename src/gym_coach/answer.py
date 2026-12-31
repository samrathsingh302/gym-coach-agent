"""The answer step (plan ticket 5, hardened by 5b): one Converse call, then the citation rule in code.

The answer is split into sentences; each ``[id]`` is mapped to a passed passage id and unknown ids
are dropped. A sentence left with no citation, or with no text once its citations are removed (a
reply of only ``[id]``), triggers ONE regeneration that names the offending sentences; if the
second answer still has one, the answer flips to a refusal carrying the nearest passages.

A ``coaching`` question whose passages hold a session AND a paper gets that second call for a first
reply that refused as ``unsupported`` instead: the model is told what is there and asked to look
again, under the same rules and the same check. So does a ``history`` question whose facts hold the
lift it named. Two model calls per answer at most, any way.

The sentence unit: a line splits at ``;``, at `` — `` / `` – `` / `` - `` between clauses, and after
``. ! ?`` (with any closing quote, bracket or ``*`` and any trailing ``[id]`` groups) followed by
whitespace, whatever the next character's case or script — except after the abbreviations
``e.g. i.e. vs. etc. approx. cf. al. no. fig.`` (any case). A terminal right after an ``[id]``
splits with no whitespace after it (``growth [id].creatine …`` is two units). A decimal point
between digits is never followed by whitespace, so ``62.5 kg`` is one unit. Text inside ``[...]``
never splits. Whitespace runs are collapsed first, so splitting is linear in the reply. The splitter
does NOT fail closed: an under-split lets an uncited clause ride on a cited one, so it errs towards
over-splitting, which only ever costs an answer (an uncited fragment regenerates, then refuses).

A reply in which the refusal sentence appears anywhere (compared after normalising typographic
quotes, case and runs of whitespace, and dropping zero-width characters and soft hyphens) is the
model refusing; the refusal is SIGNALLED by a
``[reason:medical|scope|unsupported]`` tag, never narrated, so the result is the refusal sentence
plus the tag's FIXED sentence from ``prompts.REASON_SENTENCES`` and no other word of the model's
text. Empty passages refuse with retrieve's ``nearest`` and no model call.

Retrieve's ``facts`` (records worked out in code, ``gym_coach.logfacts``) go in the user message
with one more system rule; with none, the model sees what it saw before they existed. An answer that
passed and names only some of the days a heaviest weight was reached gains one cited sentence with
the others (``logfacts.add_tied_days``).
"""

from __future__ import annotations

import re
from typing import Any

from gym_coach.logfacts import add_tied_days
from gym_coach.prompts import (
    LOG_FACTS_RULE,
    REASON_SENTENCES,
    REASON_TAGS,
    REFUSAL,
    SYSTEM_PROMPT,
    log_second_look_message,
    regenerate_message,
    render_passages,
    second_look_message,
)

MAX_TOKENS = 1500
SNIPPET_CHARS = 280
NEAREST = 3

_CITE_RE = re.compile(r"\[([^\[\]\n]+)\]")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MASKED = "x"  # every [...] group is masked to [xxx] before splitting, so ids never split
_ABBREVIATIONS = ("e.g", "i.e", "vs", "etc", "approx", "cf", "al", "no", "fig")
_NOT_ABBREVIATION = "".join(rf"(?<!\b(?i:{re.escape(a)}))" for a in _ABBREVIATIONS)
# Boundaries (see the module docstring): a terminal . ! ? with its closing marks and trailing
# [id] groups, then whitespace (the groups stay on the left); a terminal right after a ] with no
# whitespace (kept on the left); a ; or a spaced dash (consumed); and, as in ticket 5, whitespace
# after a ] before a capital, a digit, a quote or a bracket. Linear time: lines reach this with
# every whitespace run collapsed to one space, and no alternative starts with unanchored whitespace.
_BOUNDARY_RE = re.compile(
    rf"(?:[!?]|{_NOT_ABBREVIATION}\.)[\"'”’)*]*(?P<cites>(?:\s*\[{_MASKED}+\])*)\s+"
    rf"|(?<=\])(?P<tight>[.!?]+[\"'”’)*]*(?:\[{_MASKED}+\])*)(?=\S)"
    r"|(?P<sep>(?:(?<!\s)\s+)?;\s*|(?<!\s)\s+[—–-]\s+)"
    r"|(?<=\])\s+(?=[A-Z0-9\"“'(*])"
)
_INVISIBLE = "\u200b\u200c\u200d\u2060\ufeff\u00ad"  # zero-width characters and the soft hyphen
_QUOTES = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "“": '"', "”": '"',
                         **dict.fromkeys(_INVISIBLE)})
_NO_TEXT = "(citations with no sentence)"
_TOKEN_SPLIT_RE = re.compile(r"\s*[,;]\s*|\s+")
_REASON_RE = re.compile(r"\[\s*reason\s*:\s*([A-Za-z_-]+)\s*\]", re.IGNORECASE)


def _ids_in(content: str, known: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Known and unknown ids inside one ``[...]`` group (whole content first, then split). An id
    written without its ``hevy:`` or ``doi:`` label is known when the labelled id is: the rest of
    it is exact, so it names that one passage."""

    def full(token: str) -> str | None:
        return next((i for i in (token, f"hevy:{token}", f"doi:{token}") if i in known), None)

    whole = full(content.strip())
    if whole:
        return [whole], []
    tokens = [t for t in _TOKEN_SPLIT_RE.split(content.strip()) if t]
    return [i for t in tokens if (i := full(t))], [t for t in tokens if not full(t)]


def _split_line(line: str) -> list[str]:
    masked = _CITE_RE.sub(lambda m: "[" + _MASKED * (len(m.group(0)) - 2) + "]", line)
    parts: list[str] = []
    start = 0
    for m in _BOUNDARY_RE.finditer(masked):
        if m.group("sep") is not None:
            end = m.start()
        elif m.group("cites") is not None:
            end = m.end("cites")
        elif m.group("tight") is not None:
            end = m.end()
        else:
            end = m.start()
        parts.append(line[start:end])
        start = m.end()
    parts.append(line[start:])
    return [p.strip() for p in parts if p.strip()]


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = " ".join(_BULLET_RE.sub("", line).split())  # one space per run: linear splitting
        if line:
            out.extend(_split_line(line))
    return out


def _has_text(sentence: str) -> bool:
    """At least one letter or digit (``_`` alone is not text)."""
    return re.search(r"[^\W_]", sentence) is not None


def parse_answer(text: str, known: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """``(sentences, uncited)``: each ``{sentence, citations}`` with only known ids kept, and the
    sentences left with no known id or no text. A fragment with no text (only citations or
    punctuation) joins the sentence before it; with none before it, it is a sentence with no text,
    so it is uncited."""
    sentences: list[dict[str, Any]] = []
    for raw in split_sentences(text):
        cited: list[str] = []
        for group in _CITE_RE.findall(raw):
            for i in _ids_in(group, known)[0]:
                if i not in cited:
                    cited.append(i)
        bare = " ".join(_CITE_RE.sub(" ", raw).split())
        bare = re.sub(r"\s+([.!?,;:])", r"\1", bare)
        if not _has_text(bare) and sentences:
            sentences[-1]["citations"] += [i for i in cited if i not in sentences[-1]["citations"]]
            continue
        sentences.append({"sentence": bare, "citations": cited})
    uncited = [
        s["sentence"] if _has_text(s["sentence"]) else _NO_TEXT
        for s in sentences
        if not s["citations"] or not _has_text(s["sentence"])
    ]
    return sentences, uncited


def _normalise(text: str) -> str:
    return " ".join(text.translate(_QUOTES).lower().split())


def is_refusal(text: str) -> bool:
    """The refusal sentence as any sentence of the reply (or inside one: "Sorry, I don't …")."""
    return _normalise(REFUSAL) in _normalise(text)


def refusal_reason(text: str) -> str:
    """The first ``[reason:<tag>]`` in a refusal; absent or unknown is ``unsupported``."""
    m = _REASON_RE.search(text)
    tag = m.group(1).lower() if m else "unsupported"
    return tag if tag in REASON_TAGS else "unsupported"


def _worth_a_second_look(
    text: str, kind: str | None, passages: list[dict[str, Any]], facts: dict[str, Any] | None
) -> bool:
    """A refusal whose every reason tag is ``unsupported``: a coaching one over a session and a
    paper, or a history one over facts of the lift asked about."""
    if {t.lower() for t in _REASON_RE.findall(text)} != {"unsupported"}:
        return False
    if kind == "history":
        return bool(facts and facts["lifts"])
    return kind == "coaching" and {"hevy", "paper"} <= {p["source"] for p in passages}


def _brief(p: dict[str, Any]) -> dict[str, Any]:
    return {"id": p["id"], "label": p["label"], "snippet": p["snippet"][:SNIPPET_CHARS]}


def _citation(p: dict[str, Any]) -> dict[str, Any]:
    return {**_brief(p), "source": p["source"]}


def _usage(retrieved: dict[str, Any]) -> dict[str, Any]:
    r = retrieved.get("usage") or {}
    plan_in, plan_out = int(r.get("plan_input_tokens", 0)), int(r.get("plan_output_tokens", 0))
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "embed_tokens": int(r.get("embed_tokens", 0)),
        "plan_tokens": plan_in + plan_out,
        "plan_input_tokens": plan_in,
        "plan_output_tokens": plan_out,
        "rerank_calls": 1 if (retrieved.get("rerank") or {}).get("applied") else 0,
        "model_ids": list(r.get("model_ids", [])),
    }


def _converse(
    client: Any, model_id: str, messages: list[dict], usage: dict[str, Any],
    system: str = SYSTEM_PROMPT,
) -> str:
    resp = client.converse(
        modelId=model_id,
        system=[{"text": system}],
        messages=messages,
        # The same question should get the same answer twice.
        inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0},
    )
    usage["input_tokens"] += int(resp.get("usage", {}).get("inputTokens", 0))
    usage["output_tokens"] += int(resp.get("usage", {}).get("outputTokens", 0))
    if model_id not in usage["model_ids"]:
        usage["model_ids"].append(model_id)
    return "".join(b.get("text", "") for b in resp["output"]["message"]["content"])


def _result(
    question: str,
    kind: str | None,
    refused: bool,
    sentences: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    nearest: list[dict[str, Any]],
    usage: dict[str, Any],
) -> dict[str, Any]:
    used: list[str] = []
    for s in sentences:
        used += [i for i in s["citations"] if i not in used]
    return {
        "question": question,
        "kind": kind,
        "refused": refused,
        "answer": sentences,
        "citations": [_citation(by_id[i]) for i in used],
        "nearest": [_brief(p) for p in nearest],
        "usage": usage,
    }


def answer(
    question: str, retrieved: dict[str, Any], client: Any, model_id: str
) -> dict[str, Any]:
    """The answer JSON of the data contract for ``question`` over the retrieve result."""
    passages = retrieved.get("passages") or []
    kind = (retrieved.get("plan") or {}).get("kind")
    usage = _usage(retrieved)
    refusal = [{"sentence": f"{REFUSAL}.", "citations": []}]
    if not passages:
        nearest = (retrieved.get("nearest") or [])[:NEAREST]
        return _result(question, kind, True, refusal, {}, nearest, usage)

    by_id = {p["id"]: p for p in passages}
    facts = retrieved.get("facts")
    system = SYSTEM_PROMPT + LOG_FACTS_RULE if facts else SYSTEM_PROMPT
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": render_passages(question, passages, facts)}]}
    ]
    for attempt in (1, 2):
        text = _converse(client, model_id, messages, usage, system)
        sentences, uncited = parse_answer(text, by_id)
        if is_refusal(text):
            if attempt == 1 and _worth_a_second_look(text, kind, passages, facts):
                look = (log_second_look_message() if kind == "history"
                        else second_look_message(passages))
                messages += [
                    {"role": "assistant", "content": [{"text": text}]},
                    {"role": "user", "content": [{"text": look}]},
                ]
                continue
            # Signalled, never narrated: only the refusal and the tag's fixed sentence are kept.
            named = [by_id[i] for s in sentences for i in s["citations"]]
            nearest = list({p["id"]: p for p in named}.values()) or passages[:NEAREST]
            fixed = REASON_SENTENCES.get(refusal_reason(text))
            reason = [{"sentence": fixed, "citations": []}] if fixed else []
            return _result(question, kind, True, refusal + reason, by_id, nearest[:NEAREST], usage)
        if sentences and not uncited:
            if facts:
                sentences = add_tied_days(facts, sentences, by_id)
            return _result(question, kind, False, sentences, by_id, [], usage)
        if attempt == 1:
            messages += [
                {"role": "assistant", "content": [{"text": text or "(empty)"}]},
                {"role": "user", "content": [{"text": regenerate_message(uncited or ["(empty)"])}]},
            ]
    return _result(question, kind, True, refusal, by_id, passages[:NEAREST], usage)

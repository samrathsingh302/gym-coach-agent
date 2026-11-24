"""The answer step (plan ticket 5): one Converse call, then the citation rule enforced in code.

The answer is split into sentences; each ``[id]`` is mapped to a passed passage id and unknown ids
are dropped. A sentence left with no citation triggers ONE regeneration that names the offending
sentences; if the second answer still has one, the answer flips to a refusal carrying the nearest
passages. A reply that starts with the refusal sentence is the model refusing; the refusal is
SIGNALLED by a ``[reason:medical|scope|unsupported]`` tag, never narrated, so the result is the
refusal sentence plus the tag's FIXED sentence from ``prompts.REASON_SENTENCES`` and no other word
of the model's text. Empty passages refuse with retrieve's ``nearest`` and no model call.
"""

from __future__ import annotations

import re
from typing import Any

from gym_coach.prompts import (
    REASON_SENTENCES,
    REASON_TAGS,
    REFUSAL,
    SYSTEM_PROMPT,
    regenerate_message,
    render_passages,
)

MAX_TOKENS = 1500
SNIPPET_CHARS = 280
NEAREST = 3

_CITE_RE = re.compile(r"\[([^\[\]\n]+)\]")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
# A sentence ends at . ! ? (or after its trailing [id] group) when the next one starts with a
# capital, a digit, a quote or a bracket; "12.5 kg" and "e.g. the" do not split.
_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“'(*])|(?<=\])\s+(?=[A-Z0-9\"“'(*])")
_TOKEN_SPLIT_RE = re.compile(r"\s*[,;]\s*|\s+")
_REASON_RE = re.compile(r"\[\s*reason\s*:\s*([A-Za-z_-]+)\s*\]", re.IGNORECASE)


def _ids_in(content: str, known: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Known and unknown ids inside one ``[...]`` group (whole content first, then split)."""
    content = content.strip()
    if content in known:
        return [content], []
    tokens = [t for t in _TOKEN_SPLIT_RE.split(content) if t]
    return [t for t in tokens if t in known], [t for t in tokens if t not in known]


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        line = _BULLET_RE.sub("", line).strip()
        if line:
            out.extend(s.strip() for s in _SPLIT_RE.split(line) if s.strip())
    return out


def parse_answer(text: str, known: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """``(sentences, uncited)``: each ``{sentence, citations}`` with only known ids kept, and the
    sentences left with none. A fragment that is only citations joins the sentence before it."""
    sentences: list[dict[str, Any]] = []
    for raw in split_sentences(text):
        cited: list[str] = []
        for group in _CITE_RE.findall(raw):
            for i in _ids_in(group, known)[0]:
                if i not in cited:
                    cited.append(i)
        bare = " ".join(_CITE_RE.sub(" ", raw).split())
        bare = re.sub(r"\s+([.!?,;:])", r"\1", bare)
        if not bare.strip(" .!?,;:") and sentences:
            sentences[-1]["citations"] += [i for i in cited if i not in sentences[-1]["citations"]]
            continue
        sentences.append({"sentence": bare, "citations": cited})
    uncited = [s["sentence"] for s in sentences if not s["citations"]]
    return sentences, uncited


def is_refusal(text: str) -> bool:
    return text.strip().lstrip("\"“'*").lower().startswith(REFUSAL.lower())


def refusal_reason(text: str) -> str:
    """The first ``[reason:<tag>]`` in a refusal; absent or unknown is ``unsupported``."""
    m = _REASON_RE.search(text)
    tag = m.group(1).lower() if m else "unsupported"
    return tag if tag in REASON_TAGS else "unsupported"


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


def _converse(client: Any, model_id: str, messages: list[dict], usage: dict[str, Any]) -> str:
    resp = client.converse(
        modelId=model_id,
        system=[{"text": SYSTEM_PROMPT}],
        messages=messages,
        inferenceConfig={"maxTokens": MAX_TOKENS},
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
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": [{"text": render_passages(question, passages)}]}
    ]
    for attempt in (1, 2):
        text = _converse(client, model_id, messages, usage)
        sentences, uncited = parse_answer(text, by_id)
        if is_refusal(text):
            # Signalled, never narrated: only the refusal and the tag's fixed sentence are kept.
            named = [by_id[i] for s in sentences for i in s["citations"]]
            nearest = list({p["id"]: p for p in named}.values()) or passages[:NEAREST]
            fixed = REASON_SENTENCES.get(refusal_reason(text))
            reason = [{"sentence": fixed, "citations": []}] if fixed else []
            return _result(question, kind, True, refusal + reason, by_id, nearest[:NEAREST], usage)
        if sentences and not uncited:
            return _result(question, kind, False, sentences, by_id, [], usage)
        if attempt == 1:
            messages += [
                {"role": "assistant", "content": [{"text": text or "(empty)"}]},
                {"role": "user", "content": [{"text": regenerate_message(uncited or ["(empty)"])}]},
            ]
    return _result(question, kind, True, refusal, by_id, passages[:NEAREST], usage)

"""The retrieve Lambda (plan ticket 5): a query plan, then deterministic history and/or dense papers.

Event: ``{"question", "kind"?: "history"|"evidence"|"coaching", "since"?, "until"?, "exercise"?,
"top_k": 20, "rerank": false}``. When ``kind`` is absent, ONE Converse call (the answer model, a
tool schema, no ``toolChoice`` forcing) returns the plan; explicit ``since``/``until``/``exercise``
in the event override the plan's. A relative window ("last 12 weeks") comes back as
``last_n``/``last_unit`` and is resolved here against today in Europe/London.

A planned lift is CHOSEN, not matched: the planner sees every logged lift name and returns the ones
asked about, and the plan's ``lifts`` keeps those that are exactly logged names. ``[]`` (a lift was
named, none of the log's is it) selects no session; ``None`` (no lift named, or no planner) leaves
the selection to ``exercise``, the event's own field, matched on words by ``history.select``.

- ``history``: ``history.select`` over ``chunks/hevy.jsonl`` (no embedding); with neither dates nor
  an exercise, dense over ``source = hevy`` with ``date_epoch_days`` >= today - 365.
- ``evidence``: dense over ``source = paper``; passages scoring under ``GC_MIN_SIMILARITY`` dropped.
- ``coaching``: the history selection plus thresholded dense papers; sessions first, at most
  ``COACHING_SESSIONS_IN_TOP5`` of them in the first five, and at least two papers in the first
  five whenever any paper passes the threshold.

``nearest`` (round 2) is filled ONLY when ``passages`` is empty, so a refusal can show the nearest
thing there is: at most 3 below-threshold paper hits of the same dense query (``evidence``, and
``coaching`` with nothing), or, for a ``history`` filter that selected nothing, one dense query for
the question over ``source = hevy`` with no date floor. Otherwise ``[]``.

``facts`` (``gym_coach.logfacts``) are the records and dates of the matched lifts over EVERY session
the filter matched, not only the newest 40; None for ``evidence``, for dense sessions and when no
session matched. Every session id in them is a passage: ``history`` appends the ones the cap left
out (at most ``HISTORY_FACT_SESSIONS``), and ``coaching`` swaps at most ``COACHING_FACT_SESSIONS``
in past the first five. A session left out of both keeps its date in the facts, without its id.

``rerank: true`` (ticket 9a) reranks the thresholded paper list (the dense top ``top_k``) through
``gym_coach.rerank`` to the reranker's top ``RERANK_TOP_N``, the rest after in dense order: on
``evidence`` the passages; on ``coaching`` the paper list only, before ``coaching_order`` (sessions
stay deterministic, and the two-papers-in-five guarantee holds); never on ``history``. The result's
``rerank`` is ``{requested, applicable, applied, kind, model, error, input_tokens, output_tokens}``:
``applicable`` is False for a ``history`` plan and for a result with no paper candidates; on any
failure the dense order stands with ``error`` set; unconfigured is ``error: "not configured"`` with
no call. A listwise rerank's tokens are ALSO added to ``usage.plan_input_tokens`` /
``plan_output_tokens`` (the answer model's rates; ``answer._usage`` carries only those) and its
model to ``usage.model_ids``; an applied Bedrock rerank adds its model id to ``usage.model_ids``.

A passage's ``snippet`` is the whole chunk text (chunks are bounded at 2,400 characters by the
chunker), since the answer model reads it; ``score`` is ``None`` for a deterministic pick.
Environment: ``GC_BUCKET``, ``GC_VECTOR_BUCKET``, ``GC_INDEX``, ``GC_EMBED_MODEL``,
``GC_ANSWER_MODEL``, ``GC_MIN_SIMILARITY``; optional ``GC_RERANK_KIND``, ``GC_RERANK_MODEL``,
``GC_RERANK_REGION``.
"""

from __future__ import annotations

import calendar
import functools
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

from gym_coach import history, logfacts, rerank
from gym_coach.embed import embed_query
from gym_coach.models import Chunk, epoch_days
from gym_coach.prompts import PLAN_TOOL, PLAN_TOOL_NAME, plan_message, plan_system
from gym_coach.vectors import VectorIndex

KINDS = ("history", "evidence", "coaching")
DEFAULT_TOP_K = 20
HISTORY_FALLBACK_DAYS = 365
COACHING_SESSIONS_IN_TOP5 = 3
COACHING_MIN_PAPERS_IN_TOP5 = 2
PLAN_MAX_TOKENS = 300
NEAREST = 3
RERANK_TOP_N = 5
HISTORY_FACT_SESSIONS = 30
COACHING_FACT_SESSIONS = 5


def _last_sunday(year: int, month: int) -> date:
    last = date(year, month, calendar.monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() + 1) % 7)


def london_today(now_utc: datetime | None = None) -> date:
    """Today's date in Europe/London: BST (UTC+1) from 01:00 UTC on the last Sunday of March to
    01:00 UTC on the last Sunday of October, else UTC. Computed, so no tz database is needed
    (Windows and a bare Lambda image may lack one)."""
    now = now_utc or datetime.now(UTC)
    start = datetime.combine(_last_sunday(now.year, 3), time(1), UTC)
    end = datetime.combine(_last_sunday(now.year, 10), time(1), UTC)
    return (now + timedelta(hours=1 if start <= now < end else 0)).date()


def _months_back(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 - n, 12)
    return date(y, m + 1, min(d.day, calendar.monthrange(y, m + 1)[1]))


def resolve_window(last_n: int, unit: str, today: date) -> tuple[str, str]:
    """``(since, until)`` ISO dates for "the last <n> <unit>" ending today, inclusive."""
    if unit == "days":
        since = today - timedelta(days=last_n)
    elif unit == "weeks":
        since = today - timedelta(weeks=last_n)
    elif unit == "months":
        since = _months_back(today, last_n)
    elif unit == "years":
        since = _months_back(today, 12 * last_n)
    else:
        raise ValueError(f"unknown window unit {unit!r}")
    return since.isoformat(), today.isoformat()


def _iso(value: Any) -> str | None:
    """A ``YYYY-MM-DD`` string, or None when absent or not a date."""
    if not value or not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except ValueError:
        return None


@dataclass
class Deps:
    s3: Any
    bucket: str
    bedrock: Any
    embed_model: str
    plan_model: str
    index: VectorIndex
    min_similarity: float
    today: Callable[[], date] = london_today
    rerank_kind: str | None = None  # GC_RERANK_KIND: "bedrock" | "listwise" | None
    rerank_model: str | None = None  # GC_RERANK_MODEL
    rerank_region: str | None = None  # GC_RERANK_REGION
    rerank_client: Callable[[str, str | None], Any] = rerank.default_client


def _new_usage() -> dict[str, Any]:
    return {"embed_tokens": 0, "plan_input_tokens": 0, "plan_output_tokens": 0, "model_ids": []}


def _use_model(usage: dict[str, Any], model_id: str) -> None:
    if model_id not in usage["model_ids"]:
        usage["model_ids"].append(model_id)


def plan_query(question: str, deps: Deps, usage: dict[str, Any]) -> dict[str, Any]:
    """ONE Converse call with the plan tool; ``{kind, since, until, exercise, lifts, query}``.

    A reply with no tool call, or an unknown kind, falls back to ``coaching`` over the question
    as written (both sources, so nothing is excluded by a planner miss)."""
    today = deps.today()
    logged = history.lift_names(history.load_sessions(deps.bucket, deps.s3))
    resp = deps.bedrock.converse(
        modelId=deps.plan_model,
        system=[{"text": plan_system(today.isoformat())}],
        messages=[{"role": "user", "content": [{"text": plan_message(question, logged)}]}],
        toolConfig={"tools": [PLAN_TOOL]},
        # The same question should plan the same way twice: the CI gate is red on any recall drop.
        inferenceConfig={"maxTokens": PLAN_MAX_TOKENS, "temperature": 0},
    )
    _use_model(usage, deps.plan_model)
    usage["plan_input_tokens"] += int(resp.get("usage", {}).get("inputTokens", 0))
    usage["plan_output_tokens"] += int(resp.get("usage", {}).get("outputTokens", 0))
    raw: dict[str, Any] = {}
    for block in resp["output"]["message"]["content"]:
        tool = block.get("toolUse")
        if tool and tool.get("name") == PLAN_TOOL_NAME:
            raw = tool.get("input") or {}
            break
    kind = raw.get("kind") if raw.get("kind") in KINDS else "coaching"
    since, until = _iso(raw.get("since")), _iso(raw.get("until"))
    last_n, unit = raw.get("last_n"), raw.get("last_unit")
    if isinstance(last_n, int) and last_n > 0 and unit in ("days", "weeks", "months", "years"):
        since, until = resolve_window(last_n, unit, today)
    exercise = raw.get("exercise") if isinstance(raw.get("exercise"), str) else None
    chosen = raw.get("logged_lifts")
    lifts = None
    # The planner sends the list, even an empty one, only when a lift was named. From then on only
    # exact logged names count, never the lift's words.
    if exercise or chosen is not None:
        lifts = [name for name in logged if isinstance(chosen, list) and name in chosen]
    query = raw.get("query") if isinstance(raw.get("query"), str) and raw["query"].strip() else None
    return {
        "kind": kind,
        "since": since,
        "until": until,
        "exercise": exercise or None,
        "lifts": lifts,
        "query": query or question,
    }


def _passage(chunk: Chunk, score: float | None) -> dict[str, Any]:
    return {
        "id": chunk.id,
        "label": chunk.label(),
        "source": chunk.source,
        "snippet": chunk.text,
        "score": score,
        "meta": chunk.meta,
    }


def _dense(
    query: str, filter: dict[str, Any], top_k: int, deps: Deps, usage: dict[str, Any]
) -> list[tuple[Chunk, float]]:
    vector, tokens = embed_query(query, deps.embed_model, deps.bedrock)
    _use_model(usage, deps.embed_model)
    usage["embed_tokens"] += tokens
    return deps.index.query(vector, top_k, filter)


def _near(chunk: Chunk, score: float) -> dict[str, Any]:
    return {"id": chunk.id, "label": chunk.label(), "source": chunk.source,
            "snippet": chunk.text, "score": score}


def _papers(
    query: str, top_k: int, deps: Deps, usage: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``(passages, below)``: the hits at or over the threshold, and the best ``NEAREST``
    under it from the same query (the refusal's "nearest thing it has")."""
    hits = _dense(query, {"source": {"$eq": "paper"}}, top_k, deps, usage)
    passing = [_passage(c, s) for c, s in hits if s >= deps.min_similarity]
    below = [_near(c, s) for c, s in hits if s < deps.min_similarity][:NEAREST]
    return passing, below


def _is_filter(plan: dict[str, Any]) -> bool:
    return bool(plan["since"] or plan["until"] or plan["exercise"] or plan["lifts"] is not None)


def _sessions(plan: dict[str, Any], deps: Deps) -> tuple[list[Chunk], dict[str, Any] | None]:
    """``(matched, facts)``: EVERY session of the plan's filter, newest first, and their facts."""
    matched = history.select(
        history.load_sessions(deps.bucket, deps.s3), plan["since"], plan["until"], plan["exercise"],
        limit=None, lifts=plan["lifts"],
    )
    if not _is_filter(plan):
        return matched, None
    names = plan["lifts"] or history.matched_lifts(matched, plan["exercise"], plan["lifts"])
    return matched, logfacts.build(matched, names, plan["since"], plan["until"])


def _missing(
    facts: dict[str, Any] | None, matched: list[Chunk], passages: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """The sessions the facts name that are not in ``passages``, the first ``limit`` of them."""
    by_id = {c.id: c for c in matched}
    shown = {p["id"] for p in passages}
    named = logfacts.session_ids(facts) if facts else []
    return [_passage(by_id[i], None) for i in named if i not in shown][:limit]


def _swap_in(
    passages: list[dict[str, Any]], extra: list[dict[str, Any]], facts: dict[str, Any] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """``extra`` in the free places up to ``top_k``, then in place of the last sessions the facts do
    not name, then of the last papers past the fifth. The first five passages never change."""
    named = set(logfacts.session_ids(facts)) if facts else set()
    papers = [i for i, p in enumerate(passages) if p["source"] == "paper"]
    spare = [i for i, p in enumerate(passages) if p["source"] == "hevy" and p["id"] not in named]
    places = [i for i in spare[::-1] + papers[:4:-1] if i >= 5]
    free = max(top_k - len(passages), 0)
    out = passages + extra[:free]
    for i, p in zip(places, extra[free:]):
        out[i] = p
    return out


def _new_rerank(requested: bool) -> dict[str, Any]:
    return {"requested": requested, "applicable": False, "applied": False, "kind": None,
            "model": None, "error": None, "input_tokens": 0, "output_tokens": 0}


def _rerank_papers(
    question: str, papers: list[dict[str, Any]], deps: Deps, usage: dict[str, Any],
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """The paper candidates reranked when asked and there are any; else as they came."""
    record["applicable"] = bool(papers)
    if not record["requested"] or not papers:
        return papers
    out = rerank.rerank(question, papers, RERANK_TOP_N, rerank.Config(
        kind=deps.rerank_kind, model=deps.rerank_model, region=deps.rerank_region,
        client_factory=deps.rerank_client, answer_client=deps.bedrock,
        answer_model=deps.plan_model,
    ))
    record.update(applied=out.applied, kind=out.kind, model=out.model, error=out.error,
                  input_tokens=out.input_tokens, output_tokens=out.output_tokens)
    if out.kind == "listwise" and out.called:
        # Billed at the answer model's rates: answer._usage carries plan tokens through.
        _use_model(usage, out.model)
        usage["plan_input_tokens"] += out.input_tokens
        usage["plan_output_tokens"] += out.output_tokens
    elif out.kind == "bedrock" and out.applied:
        _use_model(usage, out.model)
    return out.passages


def coaching_order(
    sessions: list[dict[str, Any]], papers: list[dict[str, Any]], top_k: int
) -> list[dict[str, Any]]:
    """Sessions first; the first five hold at most 3 sessions and at least 2 papers when any
    paper passed; then the remaining papers, then the remaining sessions; at most ``top_k``."""
    n_sessions = min(
        len(sessions),
        COACHING_SESSIONS_IN_TOP5,
        5 - min(COACHING_MIN_PAPERS_IN_TOP5, len(papers)),
    )
    n_papers = min(len(papers), 5 - n_sessions)
    head = sessions[:n_sessions] + papers[:n_papers]
    return (head + papers[n_papers:] + sessions[n_sessions:])[:top_k]


def retrieve(event: dict[str, Any], deps: Deps) -> dict[str, Any]:
    question = event.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question is required")
    top_k = int(event.get("top_k") or DEFAULT_TOP_K)
    usage = _new_usage()
    kind = event.get("kind")
    if kind is None:
        plan = plan_query(question, deps, usage)
    elif kind in KINDS:
        plan = {"kind": kind, "since": None, "until": None, "exercise": None, "lifts": None,
                "query": question}
    else:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}; got {kind!r}")
    for k in ("since", "until"):
        if event.get(k):
            if _iso(event[k]) is None:
                raise ValueError(f"{k} must be YYYY-MM-DD; got {event[k]!r}")
            plan[k] = _iso(event[k])
    if event.get("exercise"):
        plan["exercise"], plan["lifts"] = str(event["exercise"]), None
    if plan["since"] and not plan["until"]:
        plan["until"] = deps.today().isoformat()

    nearest: list[dict[str, Any]] = []
    facts: dict[str, Any] | None = None
    record = _new_rerank(bool(event.get("rerank", False)))
    if plan["kind"] == "history":
        if _is_filter(plan):
            matched, facts = _sessions(plan, deps)
            passages = [_passage(c, None) for c in matched[: history.DEFAULT_LIMIT]]
            passages += _missing(facts, matched, passages, HISTORY_FACT_SESSIONS)
            if not passages:
                # The filter selected nothing (e.g. a lift never logged): the nearest sessions by
                # one dense query for the question, no date floor.
                hevy_only = {"source": {"$eq": "hevy"}}
                hits = _dense(question, hevy_only, NEAREST, deps, usage)
                nearest = [_near(c, s) for c, s in hits[:NEAREST]]
        else:
            floor = epoch_days(deps.today().isoformat()) - HISTORY_FALLBACK_DAYS
            hevy = {"$and": [{"source": {"$eq": "hevy"}}, {"date_epoch_days": {"$gte": floor}}]}
            passages = [_passage(c, s) for c, s in _dense(plan["query"], hevy, top_k, deps, usage)]
    elif plan["kind"] == "evidence":
        passages, below = _papers(plan["query"], top_k, deps, usage)
        passages = _rerank_papers(question, passages, deps, usage, record)
        nearest = [] if passages else below
    else:
        papers, below = _papers(plan["query"], top_k, deps, usage)
        papers = _rerank_papers(question, papers, deps, usage, record)
        matched, facts = _sessions(plan, deps)
        newest = [_passage(c, None) for c in matched[: history.DEFAULT_LIMIT]]
        passages = coaching_order(newest, papers, top_k)
        extra = _missing(facts, matched, passages, COACHING_FACT_SESSIONS)
        passages = _swap_in(passages, extra, facts, top_k)
        nearest = [] if passages else below

    if facts:
        shown = {p["id"] for p in passages}
        logfacts.cite_only(facts, shown)
        facts["shown"] = sum(c.id in shown for c in matched)

    return {
        "passages": passages,
        # Records and dates worked out over every matched session; None when there are none.
        "facts": facts,
        # Only when passages is empty: at most NEAREST candidates that did not qualify.
        "nearest": nearest,
        "plan": plan,
        # Never on history (applicable: False); a failure is recorded, never silently claimed.
        "rerank": record,
        "usage": usage,
    }


@functools.cache
def _deps_from_env() -> Deps:
    """Built once per warm container."""
    import boto3

    return Deps(
        s3=boto3.client("s3"),
        bucket=os.environ["GC_BUCKET"],
        bedrock=boto3.client("bedrock-runtime"),
        embed_model=os.environ["GC_EMBED_MODEL"],
        plan_model=os.environ["GC_ANSWER_MODEL"],
        index=VectorIndex(
            boto3.client("s3vectors"), os.environ["GC_VECTOR_BUCKET"], os.environ["GC_INDEX"]
        ),
        min_similarity=float(os.environ["GC_MIN_SIMILARITY"]),
        rerank_kind=os.environ.get("GC_RERANK_KIND") or None,
        rerank_model=os.environ.get("GC_RERANK_MODEL") or None,
        rerank_region=os.environ.get("GC_RERANK_REGION") or None,
    )


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda entry point (``gym_coach.retrieve.handler``)."""
    return retrieve(event or {}, _deps_from_env())

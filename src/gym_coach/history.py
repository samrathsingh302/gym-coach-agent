"""The deterministic history store (plan ticket 5): every session in a date range, by exercise.

Similarity search cannot promise completeness ("what did my incline press do over 12 weeks"), so
history questions are a FILTER over ``chunks/hevy.jsonl`` (written by ingest), not a vector query.
The file is read once per warm container and re-read only when its ETag changes.
"""

from __future__ import annotations

from collections.abc import Collection
from itertools import pairwise
from typing import Any

from gym_coach.ingest import jsonl_key, parse_chunks_jsonl
from gym_coach.models import Chunk, epoch_days, normalise_exercise

DEFAULT_LIMIT = 40
_ES_PLURALS = ("sses", "shes", "ches", "xes")

# (bucket, key) -> (etag, chunks): one entry per warm container.
_CACHE: dict[tuple[str, str], tuple[str, list[Chunk]]] = {}


def load_sessions(bucket: str, client: Any) -> list[Chunk]:
    """Every session chunk in ``s3://<bucket>/chunks/hevy.jsonl``; cached per ETag.

    One ``HeadObject`` per call; the body is fetched only when the ETag differs from the cache.
    """
    key = jsonl_key("hevy")
    etag = client.head_object(Bucket=bucket, Key=key)["ETag"]
    cached = _CACHE.get((bucket, key))
    if cached is not None and cached[0] == etag:
        return cached[1]
    resp = client.get_object(Bucket=bucket, Key=key)
    chunks = parse_chunks_jsonl(resp["Body"].read().decode("utf-8"))
    _CACHE[(bucket, key)] = (resp.get("ETag", etag), chunks)
    return chunks


def lift_names(sessions: list[Chunk]) -> list[str]:
    """Every distinct lift name logged in ``sessions``, sorted."""
    return sorted({name for s in sessions for name in s.meta.get("exercises", [])})


def _singular(word: str) -> str:
    """A simple English plural undone: ``raises`` -> ``raise``, ``presses`` -> ``press``."""
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(_ES_PLURALS):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 2:
        return word[:-1]
    return word


def _words(name: str) -> list[str]:
    return [_singular(w) for w in normalise_exercise(name).split()]


def _joined(words: list[str]) -> set[str]:
    return {a + b for a, b in pairwise(words)}


def _is_lift(asked: list[str], name: str) -> bool:
    """Every asked word is in this ONE logged name, in any order; two neighbouring words on
    either side also count as their joined form (``pull up`` = ``pullup``)."""
    logged = _words(name)
    known = {*logged, *_joined(logged)}
    return all(
        w in known or not known.isdisjoint(_joined(asked[max(i - 1, 0) : i + 2]))
        for i, w in enumerate(asked)
    )


def matched_lifts(
    sessions: list[Chunk], exercise: str | None = None, lifts: Collection[str] | None = None
) -> list[str]:
    """The logged names in ``sessions`` that ``select`` matched on; ``[]`` when no lift is named."""
    names = lift_names(sessions)
    if lifts is not None:
        return [name for name in names if name in lifts]
    asked = _words(exercise) if exercise else []
    return [name for name in names if asked and _is_lift(asked, name)]


def select(
    sessions: list[Chunk],
    since: str | None = None,
    until: str | None = None,
    exercise: str | None = None,
    limit: int | None = DEFAULT_LIMIT,
    lifts: Collection[str] | None = None,
) -> list[Chunk]:
    """Sessions in ``[since, until]`` (inclusive ``YYYY-MM-DD``, either open) that hold an
    exercise whose name holds every word of ``exercise`` (``_is_lift``); newest first, at most
    ``limit`` (None: all). Ties on a date keep a stable order by chunk id. ``lifts``, when not None,
    replaces ``exercise``: a session must hold one of those exact logged names, so ``[]`` selects
    nothing."""
    lo = epoch_days(since) if since else None
    hi = epoch_days(until) if until else None
    asked = _words(exercise) if exercise else []
    picked = []
    for s in sessions:
        day = int(s.meta["date_epoch_days"])
        if (lo is not None and day < lo) or (hi is not None and day > hi):
            continue
        names = s.meta.get("exercises", [])
        if lifts is not None:
            if not any(name in lifts for name in names):
                continue
        elif asked and not any(_is_lift(asked, name) for name in names):
            continue
        picked.append(s)
    picked.sort(key=lambda s: s.id)
    picked.sort(key=lambda s: int(s.meta["date_epoch_days"]), reverse=True)
    return picked[:limit]

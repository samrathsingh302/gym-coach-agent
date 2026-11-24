"""The deterministic history store (plan ticket 5): every session in a date range, by exercise.

Similarity search cannot promise completeness ("what did my incline press do over 12 weeks"), so
history questions are a FILTER over ``chunks/hevy.jsonl`` (written by ingest), not a vector query.
The file is read once per warm container and re-read only when its ETag changes.
"""

from __future__ import annotations

from typing import Any

from gym_coach.ingest import jsonl_key, parse_chunks_jsonl
from gym_coach.models import Chunk, epoch_days, normalise_exercise

DEFAULT_LIMIT = 40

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


def select(
    sessions: list[Chunk],
    since: str | None = None,
    until: str | None = None,
    exercise: str | None = None,
    limit: int = DEFAULT_LIMIT,
) -> list[Chunk]:
    """Sessions in ``[since, until]`` (inclusive ``YYYY-MM-DD``, either open) that hold an
    exercise whose normalised name contains ``exercise`` normalised; newest first, at most
    ``limit``. Ties on a date keep a stable order by chunk id."""
    lo = epoch_days(since) if since else None
    hi = epoch_days(until) if until else None
    needle = normalise_exercise(exercise) if exercise else ""
    picked = []
    for s in sessions:
        day = int(s.meta["date_epoch_days"])
        if (lo is not None and day < lo) or (hi is not None and day > hi):
            continue
        if needle and not any(needle in name for name in s.meta.get("exercises", [])):
            continue
        picked.append(s)
    picked.sort(key=lambda s: s.id)
    picked.sort(key=lambda s: int(s.meta["date_epoch_days"]), reverse=True)
    return picked[:limit]

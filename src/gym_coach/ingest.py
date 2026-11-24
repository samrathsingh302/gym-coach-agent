"""The ingest Lambda (plan ticket 4): raw corpus in S3 -> chunks -> embeddings -> S3 Vectors.

Order per source, so a crash anywhere leaves the old corpus intact or a superset, never an empty
index: (1) chunk, and build every chunk's vector metadata (an oversized chunk stops the run here,
before any embed or write); (2) read the previous ``chunks/<source>.jsonl``; (3) embed; (4) PUT
every new vector (keys are chunk ids, so a re-put overwrites); (5) write the new
``chunks/<source>.jsonl`` (the retrieve Lambda's deterministic store); (6) THEN prune: keys of the
source in the previous jsonl or listed in the index, absent from the new set, are deleted.

Event: ``{"source": "hevy" | "paper" | "all", "include_nc": false}``. Environment: ``GC_BUCKET``,
``GC_VECTOR_BUCKET``, ``GC_INDEX``, ``GC_EMBED_MODEL``.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from gym_coach.chunk import papers, sessions
from gym_coach.embed import embed_texts
from gym_coach.models import Chunk
from gym_coach.vectors import VectorIndex

SOURCES = ("hevy", "paper")
HEVY_FILES = ("hevy-workouts.csv", "hevy-sets.csv")
PAPERS_PREFIX = "raw/papers/"
TEXT_PREFIX = "raw/papers/text/"


class IngestError(RuntimeError):
    """A run stopped before it could change anything (the message says why and what is intact)."""


@dataclass
class Deps:
    s3: Any
    bucket: str
    embed_client: Any
    embed_model: str
    index: VectorIndex
    sleep: Callable[[float], None] = time.sleep


def jsonl_key(source: str) -> str:
    return f"chunks/{source}.jsonl"


def chunks_jsonl(chunks: list[Chunk]) -> str:
    """One JSON object per line: ``{id, source, text, meta}``."""
    return "".join(json.dumps(asdict(c), ensure_ascii=False) + "\n" for c in chunks)


def parse_chunks_jsonl(text: str) -> list[Chunk]:
    return [Chunk(**json.loads(line)) for line in text.splitlines() if line.strip()]


def _missing(exc: ClientError) -> bool:
    return exc.response.get("Error", {}).get("Code") in ("NoSuchKey", "404", "NotFound")


def _get_bytes(s3: Any, bucket: str, key: str) -> bytes | None:
    """The object's bytes, or None when it does not exist."""
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if _missing(exc):
            return None
        raise


def _download(s3: Any, bucket: str, key: str, dest: Path) -> Path:
    data = _get_bytes(s3, bucket, key)
    if data is None:
        raise IngestError(f"s3://{bucket}/{key} is missing; upload it with scripts/ingest.py")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


def _list_keys(s3: Any, bucket: str, prefix: str) -> list[str]:
    keys: list[str] = []
    params: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
    while True:
        resp = s3.list_objects_v2(**params)
        keys.extend(o["Key"] for o in resp.get("Contents", []))
        if not resp.get("IsTruncated"):
            return keys
        params["ContinuationToken"] = resp["NextContinuationToken"]


def _chunk(source: str, include_nc: bool, deps: Deps, work: Path) -> tuple[list[Chunk], dict]:
    """The source's chunks from its raw files, plus what the result reports about the input."""
    if source == "hevy":
        workouts, sets = (_download(deps.s3, deps.bucket, f"raw/{n}", work / n) for n in HEVY_FILES)
        chunks, orphans = sessions(workouts, sets)
        orphan_ids = sorted({row.get("hevy_id", "") for row in orphans})
        return chunks, {"orphans": len(orphans), "orphan_hevy_ids": orphan_ids}
    manifest = _download(deps.s3, deps.bucket, PAPERS_PREFIX + "MANIFEST.tsv", work / "MANIFEST.tsv")
    corpus = _download(deps.s3, deps.bucket, PAPERS_PREFIX + "CORPUS.md", work / "CORPUS.md")
    text_dir = work / "text"
    text_dir.mkdir()
    for key in _list_keys(deps.s3, deps.bucket, TEXT_PREFIX):
        name = key[len(TEXT_PREFIX) :]
        if name and "/" not in name:
            _download(deps.s3, deps.bucket, key, text_dir / name)
    chunks, skipped = papers(text_dir, manifest, corpus, include_nc=include_nc)
    return chunks, {"include_nc": include_nc, "skipped": skipped}


def ingest_source(source: str, include_nc: bool, deps: Deps) -> dict[str, Any]:
    """Ingest one source, put-then-prune; returns counts, pruned keys and skipped rows."""
    with tempfile.TemporaryDirectory() as tmp:
        chunks, report = _chunk(source, include_nc, deps, Path(tmp))
    if not chunks:
        raise IngestError(f"{source}: the raw files gave no chunks; refusing to prune to empty")
    try:
        for c in chunks:
            c.to_vector_metadata()
    except ValueError as exc:
        raise IngestError(
            f"{source}: stopped before any embed or write, index and jsonl untouched: {exc}"
        ) from exc

    previous = _get_bytes(deps.s3, deps.bucket, jsonl_key(source))
    previous_ids = {c.id for c in parse_chunks_jsonl(previous.decode("utf-8"))} if previous else set()

    vectors, tokens = embed_texts([c.text for c in chunks], deps.embed_model, deps.embed_client,
                                  sleep=deps.sleep)
    put = deps.index.put_chunks(chunks, vectors)
    deps.s3.put_object(
        Bucket=deps.bucket,
        Key=jsonl_key(source),
        Body=chunks_jsonl(chunks).encode("utf-8"),
        ContentType="application/x-ndjson",
    )

    new_ids = {c.id for c in chunks}
    stale = sorted((previous_ids | set(deps.index.list_keys(source))) - new_ids)
    deps.index.delete_keys(stale)
    return {
        "source": source,
        "chunks": len(chunks),
        "put": put,
        "pruned": stale,
        "embed_tokens": tokens,
        **report,
    }


def ingest(event: dict[str, Any], deps: Deps) -> dict[str, Any]:
    source = event.get("source", "all")
    if source not in (*SOURCES, "all"):
        raise ValueError(f"source must be one of hevy, paper, all; got {source!r}")
    include_nc = bool(event.get("include_nc", False))
    results = [
        ingest_source(s, include_nc, deps) for s in (SOURCES if source == "all" else (source,))
    ]
    return {
        "results": results,
        "embed_tokens": sum(r["embed_tokens"] for r in results),
        "embed_model": deps.embed_model,
    }


def _deps_from_env() -> Deps:
    import boto3

    return Deps(
        s3=boto3.client("s3"),
        bucket=os.environ["GC_BUCKET"],
        embed_client=boto3.client("bedrock-runtime"),
        embed_model=os.environ["GC_EMBED_MODEL"],
        index=VectorIndex(
            boto3.client("s3vectors"), os.environ["GC_VECTOR_BUCKET"], os.environ["GC_INDEX"]
        ),
    )


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda entry point (``gym_coach.ingest.handler``)."""
    return ingest(event or {}, _deps_from_env())

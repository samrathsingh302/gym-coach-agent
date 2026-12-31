"""Fill the public page's own bucket and index with published material only.

    uv run python scripts/public_seed.py [--dry-run] [--profile gym-coach] [--region eu-north-1]

- The sessions are the ten samples in ``tests/fixtures``, made with the same chunker and embedded
  here. They are never read from the private log.
- The papers are copied with their vectors from the private index, so nothing is embedded twice.
  Only keys starting ``doi:`` are ever asked for, so no private session leaves that index, and each
  copy must say it is a paper under a Creative Commons Attribution licence.

Then everything is read back. The run fails unless the index holds exactly the ten sample sessions,
with these words, and nothing beside them but ``doi:`` keys, and the bucket holds one object with
the same ten. It never deletes: a key that should not be there is named, for a person to judge.
``--dry-run`` builds the sessions, prints what would be written and creates no AWS client.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from gym_coach.chunk import sessions
from gym_coach.embed import embed_texts
from gym_coach.ingest import chunks_jsonl, jsonl_key, parse_chunks_jsonl
from gym_coach.models import Chunk
from gym_coach.vectors import VectorIndex

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"
SAMPLE_SESSIONS = 10
BATCH = 100  # GetVectors' limit
PAPER = "doi:"
OPEN_LICENCE = "Creative Commons Attribution"
CLOSED_LICENCE = re.compile(r"non-?\s?commercial|no-?\s?deriv|\bNC\b|\bND\b", re.IGNORECASE)


class SeedError(RuntimeError):
    """A one-line reason the public copy is not right."""


def sample_sessions() -> list[Chunk]:
    chunks, orphans = sessions(FIXTURES / "sample-workouts.csv", FIXTURES / "sample-sets.csv")
    if len({c.id for c in chunks}) != SAMPLE_SESSIONS or orphans:
        raise SeedError(f"the fixtures give {len(chunks)} sessions and {len(orphans)} stray sets, "
                        f"not {SAMPLE_SESSIONS} and 0")
    return chunks


def _vectors(index: VectorIndex, keys: Sequence[str], data: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for start in range(0, len(keys), BATCH):
        out += index.client.get_vectors(
            vectorBucketName=index.bucket, indexName=index.index,
            keys=list(keys[start:start + BATCH]), returnData=data, returnMetadata=True,
        )["vectors"]
    return out


def _check_paper(vector: dict[str, Any]) -> None:
    chunk = Chunk.from_vector_metadata(vector["key"], vector["metadata"])
    licence = str(chunk.meta.get("licence", ""))
    if chunk.source != "paper" or not chunk.id.startswith(f"doi:{chunk.meta.get('doi')}#"):
        raise SeedError(f"{chunk.id} is not a paper passage")
    if OPEN_LICENCE not in licence or CLOSED_LICENCE.search(licence):
        raise SeedError(f"{chunk.id} is not under an attribution-only licence")


def copy_papers(private: VectorIndex, public: VectorIndex) -> set[str]:
    """Copy every paper vector; every one is checked before the first is written."""
    keys = [k for k in private.list_keys() if k.startswith(PAPER)]
    if not keys:
        raise SeedError("the private index holds no papers to copy")
    vectors = _vectors(private, keys, data=True)
    if {v["key"] for v in vectors} != set(keys):
        raise SeedError("the private index did not return every paper it listed")
    for v in vectors:
        _check_paper(v)
    for start in range(0, len(vectors), BATCH):
        public.client.put_vectors(
            vectorBucketName=public.bucket, indexName=public.index,
            vectors=[{k: v[k] for k in ("key", "data", "metadata")}
                     for v in vectors[start:start + BATCH]])
    return set(keys)


def check(public: VectorIndex, s3: Any, bucket: str, chunks: list[Chunk],
          papers: set[str]) -> None:
    """Read the index and the bucket back, or raise ``SeedError`` naming what is wrong."""
    keys = set(public.list_keys())
    want = {c.id for c in chunks}
    extra = sorted(k for k in keys - want if not k.startswith(PAPER))
    if extra:
        raise SeedError(f"the public index holds {len(extra)} keys it must not: {extra[:5]}")
    if missing := sorted((want | papers) - keys):
        raise SeedError(f"the public index lacks {len(missing)} keys: {missing[:5]}")
    held = {v["key"]: Chunk.from_vector_metadata(v["key"], v["metadata"])
            for v in _vectors(public, sorted(want), data=False)}
    if held != {c.id: c for c in chunks}:
        raise SeedError("a session in the public index is not its published sample")
    objects = [o["Key"] for o in s3.list_objects_v2(Bucket=bucket).get("Contents", [])]
    if objects != [jsonl_key("hevy")]:
        raise SeedError(f"the public bucket holds {objects}, not only {jsonl_key('hevy')}")
    body = s3.get_object(Bucket=bucket, Key=jsonl_key("hevy"))["Body"].read().decode("utf-8")
    if parse_chunks_jsonl(body) != chunks:
        raise SeedError("the sessions in the public bucket are not the published samples")


def seed(private: VectorIndex, public: VectorIndex, s3: Any, bucket: str, bedrock: Any,
         embed_model: str) -> str:
    chunks = sample_sessions()
    papers = copy_papers(private, public)
    vectors, tokens = embed_texts([c.text for c in chunks], embed_model, bedrock)
    public.put_chunks(chunks, vectors)
    s3.put_object(Bucket=bucket, Key=jsonl_key("hevy"), Body=chunks_jsonl(chunks).encode("utf-8"),
                  ContentType="application/x-ndjson")
    check(public, s3, bucket, chunks, papers)
    return (f"{len(papers)} paper passages copied, {len(chunks)} sample sessions embedded "
            f"({tokens} tokens), read back and right")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--profile", default="gym-coach")
    p.add_argument("--region", default="eu-north-1")
    p.add_argument("--private-vector-bucket", default="gym-coach-vectors")
    p.add_argument("--private-index", default="corpus")
    p.add_argument("--vector-bucket", default="gym-coach-public-vectors")
    p.add_argument("--index", default="public")
    p.add_argument("--bucket", default="gym-coach-public-data-516296208288")
    p.add_argument("--embed-model", default="amazon.titan-embed-text-v2:0")
    args = p.parse_args(argv)
    try:
        if args.vector_bucket == args.private_vector_bucket:
            raise SeedError("the public and private vector buckets must differ")
        if args.dry_run:
            for c in sample_sessions():
                print(f"would write {c.id}")
            print(f"would copy every {PAPER} key from {args.private_vector_bucket}/"
                  f"{args.private_index} to {args.vector_bucket}/{args.index}, and write "
                  f"s3://{args.bucket}/{jsonl_key('hevy')}. Nothing was read or written.")
            return 0
        import boto3

        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        store = session.client("s3vectors")
        print("public_seed:", seed(
            VectorIndex(store, args.private_vector_bucket, args.private_index),
            VectorIndex(store, args.vector_bucket, args.index),
            session.client("s3"), args.bucket, session.client("bedrock-runtime"),
            args.embed_model))
    except SeedError as exc:
        print(f"public_seed: FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

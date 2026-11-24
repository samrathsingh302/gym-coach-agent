"""Upload the corpus to ``raw/`` and run the ingest Lambda once (plan ticket 4).

    uv run python scripts/ingest.py --profile gym-coach --source all [--include-nc] [--dry-run]

Uploads the Hevy export from ``<b1>/data/`` and the papers (``data/papers/MANIFEST.tsv``,
``data/papers/text/*.txt``, ``<b1>/CORPUS.md``) to ``s3://<bucket>/raw/``, skipping any object
whose ETag already equals the local MD5; invokes ``gym-coach-ingest`` synchronously and prints its
result and the Bedrock embed-token total. ``--dry-run`` chunks locally and prints counts and the
estimated embed cost from ``eval/prices.json`` when present; it creates no AWS client at all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from gym_coach.chunk import papers, sessions
from gym_coach.ingest import HEVY_FILES, PAPERS_PREFIX, TEXT_PREFIX

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_B1 = Path.home() / "OneDrive" / "dev" / "life" / "career" / "b1"
DEFAULT_BUCKET = "gym-coach-data-516296208288"  # ticket 3's storage.tf data bucket
DEFAULT_FUNCTION = "gym-coach-ingest"
DEFAULT_PRICES = ROOT / "eval" / "prices.json"
# One synchronous invoke, no client retry (a retry would re-run the ingest); the Lambda's own
# timeout is 900 s (ticket 3), so the read timeout sits above it.
INVOKE_READ_TIMEOUT_S = 960


def _sources(source: str) -> tuple[str, ...]:
    return ("hevy", "paper") if source == "all" else (source,)


def local_files(source: str, b1: Path) -> list[tuple[Path, str]]:
    """``(local path, raw/ key)`` for every file the source's ingest reads."""
    data = b1 / "data"
    files: list[tuple[Path, str]] = []
    if "hevy" in _sources(source):
        files += [(data / name, f"raw/{name}") for name in HEVY_FILES]
    if "paper" in _sources(source):
        files.append((data / "papers" / "MANIFEST.tsv", PAPERS_PREFIX + "MANIFEST.tsv"))
        files.append((b1 / "CORPUS.md", PAPERS_PREFIX + "CORPUS.md"))
        texts = sorted((data / "papers" / "text").glob("*.txt"))
        files += [(p, TEXT_PREFIX + p.name) for p in texts]
    return files


def upload(s3: Any, bucket: str, files: list[tuple[Path, str]]) -> tuple[int, int]:
    """Put each file unless the object's ETag already equals its MD5; ``(uploaded, unchanged)``."""
    from botocore.exceptions import ClientError

    uploaded = unchanged = 0
    for path, key in files:
        body = path.read_bytes()
        md5 = hashlib.md5(body).hexdigest()
        try:
            etag = s3.head_object(Bucket=bucket, Key=key)["ETag"].strip('"')
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in ("404", "NoSuchKey", "NotFound"):
                raise
            etag = None
        if etag == md5:
            unchanged += 1
            continue
        s3.put_object(Bucket=bucket, Key=key, Body=body)
        uploaded += 1
    return uploaded, unchanged


def dry_run(source: str, b1: Path, include_nc: bool, prices: Path) -> int:
    data = b1 / "data"
    texts: list[str] = []
    if "hevy" in _sources(source):
        chunks, orphans = sessions(data / HEVY_FILES[0], data / HEVY_FILES[1])
        texts += [c.text for c in chunks]
        print(f"hevy: {len(chunks)} session chunks, {len(orphans)} orphan set rows")
    if "paper" in _sources(source):
        chunks, skipped = papers(
            data / "papers" / "text", data / "papers" / "MANIFEST.tsv", b1 / "CORPUS.md",
            include_nc=include_nc,
        )
        texts += [c.text for c in chunks]
        print(f"paper: {len(chunks)} chunks, {len(skipped)} skipped rows")
        for row in skipped:
            print(f"  skipped {row['row']} ({row['doi']}): {row['reason']}")
    tokens = sum(len(t) // 4 for t in texts)
    print(f"estimated embed tokens: {tokens} (len(text)//4 over {len(texts)} chunks)")
    if prices.is_file():
        per_1k = float(json.loads(prices.read_text(encoding="utf-8"))["embed"]["per_1k_tokens"])
        print(f"estimated embed cost: USD {tokens / 1000 * per_1k:.4f} (embed.per_1k_tokens "
              f"{per_1k} from {prices.name})")
    else:
        print(f"estimated embed cost: not computed ({prices} not present)")
    return 0


def run(args: argparse.Namespace) -> int:
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    up, same = upload(session.client("s3"), args.bucket, local_files(args.source, args.b1))
    print(f"raw/: {up} uploaded, {same} unchanged (ETag)")
    lam = session.client(
        "lambda",
        config=Config(read_timeout=INVOKE_READ_TIMEOUT_S, retries={"total_max_attempts": 1}),
    )
    event = {"source": args.source, "include_nc": args.include_nc}
    resp = lam.invoke(
        FunctionName=args.function, InvocationType="RequestResponse", Payload=json.dumps(event)
    )
    result = json.loads(resp["Payload"].read() or b"null")
    print(json.dumps(result, indent=2))
    if resp.get("FunctionError"):
        print(f"ingest FAILED ({resp['FunctionError']}): nothing after the failing step ran",
              file=sys.stderr)
        return 1
    print(f"Bedrock embed tokens: {result['embed_tokens']} ({result['embed_model']})")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profile", default="gym-coach")
    p.add_argument("--region", default="eu-west-2")
    p.add_argument("--source", choices=("hevy", "paper", "all"), required=True)
    p.add_argument("--include-nc", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--b1", type=Path, default=DEFAULT_B1, help="holds data/ and CORPUS.md")
    p.add_argument("--bucket", default=DEFAULT_BUCKET)
    p.add_argument("--function", default=DEFAULT_FUNCTION)
    p.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    args = p.parse_args(argv)
    if args.dry_run:
        return dry_run(args.source, args.b1, args.include_nc, args.prices)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())

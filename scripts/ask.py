"""Ask the deployed endpoint one question (plan ticket 6 clause (b), built offline by ticket 6a).

    uv run python scripts/ask.py --question "…" [--kind history|evidence|coaching]
        [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--exercise NAME] [--rerank] [--json]
        [--url URL] [--profile gym-coach] [--region eu-west-2]

The function URL uses ``AWS_IAM`` auth (Q4 default), so every request is signed with SigV4 for
service ``lambda`` through botocore's own signer, with the credentials of the profile read at call
time (nothing is cached, nothing is printed). The URL is ``--url``, else ``GC_URL``, else read from
``terraform -chdir=infra output -json`` when Terraform and its state are present. A function URL
host names its region; a ``--region`` that differs is refused. A missing profile or missing
credentials is one ``ask: …`` line and exit 1.

The body is the API's JSON contract (``gym_coach.api.parse_request``):
``{question, kind?, since?, until?, exercise?, rerank}``. The reply is the answer JSON; ``--json``
prints it whole (every citation and nearest passage with its chunk id), else the answer prints with
its ``[id]`` citations inline and the citation labels beneath.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent.parent
SERVICE = "lambda"
DEFAULT_PROFILE = "gym-coach"
DEFAULT_REGION = "eu-west-2"
TIMEOUT_S = 90  # the answer Lambda's own timeout is 60 s
KINDS = ("history", "evidence", "coaching")

# transport(method, url, headers, body) -> (status, response body)
Transport = Callable[[str, str, dict[str, str], bytes], tuple[int, bytes]]


class AskError(RuntimeError):
    """The endpoint could not be reached, or did not answer 200 with JSON."""


def request_body(
    question: str,
    kind: str | None = None,
    since: str | None = None,
    until: str | None = None,
    exercise: str | None = None,
    rerank: bool = False,
) -> dict[str, Any]:
    """The API contract's request body; absent optional fields are left out."""
    body: dict[str, Any] = {"question": question}
    for key, value in (("kind", kind), ("since", since), ("until", until), ("exercise", exercise)):
        if value is not None:
            body[key] = value
    body["rerank"] = bool(rerank)
    return body


def profile_credentials(profile: str) -> Any:
    """Frozen credentials of ``profile``, read now (never cached, never printed)."""
    import boto3
    from botocore.exceptions import BotoCoreError

    try:
        creds = boto3.Session(profile_name=profile).get_credentials()
    except BotoCoreError as exc:  # ProfileNotFound and kin: one line, no traceback
        raise AskError(f"profile {profile!r}: {exc}") from exc
    if creds is None:
        raise AskError(f"profile {profile!r} has no credentials (~/.aws/credentials)")
    return creds.get_frozen_credentials()


FUNCTION_URL_HOST = re.compile(r"[a-z0-9]+\.lambda-url\.(?P<region>[a-z0-9-]+)\.on\.aws")


def check_region(url: str, region: str) -> None:
    """A Lambda function URL (``<id>.lambda-url.<region>.on.aws``) is signed for its own region:
    a ``region`` that differs is refused (a signature for the wrong region can only fail). Other
    hosts keep ``region`` as given."""
    m = FUNCTION_URL_HOST.fullmatch((urlsplit(url).hostname or "").lower())
    if m and m["region"] != region:
        raise AskError(f"--region {region} differs from the function URL's region "
                       f"{m['region']} ({url}); pass --region {m['region']}")


def sign(url: str, body: bytes, credentials: Any, region: str) -> dict[str, str]:
    """The headers of a SigV4-signed ``POST`` of ``body`` to ``url`` for service ``lambda``."""
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    request = AWSRequest(method="POST", url=url, data=body,
                         headers={"content-type": "application/json"})
    SigV4Auth(credentials, SERVICE, region).add_auth(request)
    return dict(request.headers.items())


def urllib_transport(method: str, url: str, headers: dict[str, str], body: bytes) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except urllib.error.URLError as exc:
        raise AskError(f"cannot reach the endpoint: {exc.reason}") from exc


def ask(
    question: str,
    *,
    url: str,
    region: str = DEFAULT_REGION,
    credentials: Any = None,
    profile: str = DEFAULT_PROFILE,
    transport: Transport = urllib_transport,
    kind: str | None = None,
    since: str | None = None,
    until: str | None = None,
    exercise: str | None = None,
    rerank: bool = False,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[dict[str, Any], int]:
    """``(answer_json, latency_ms)`` for one signed request; ``AskError`` on anything but 200 JSON.
    ``credentials`` defaults to the profile's, read at call time."""
    check_region(url, region)
    if credentials is None:
        credentials = profile_credentials(profile)
    body = json.dumps(request_body(question, kind, since, until, exercise, rerank)).encode("utf-8")
    headers = sign(url, body, credentials, region)
    start = clock()
    status, raw = transport("POST", url, headers, body)
    latency_ms = int((clock() - start) * 1000)
    if status != 200:
        raise AskError(f"HTTP {status}: {raw[:300].decode('utf-8', 'replace')}")
    try:
        result = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AskError(f"the endpoint answered 200 but not JSON: {raw[:300]!r}") from exc
    if not isinstance(result, dict):
        raise AskError("the endpoint answered 200 but not a JSON object")
    return result, latency_ms


# --- the URL ------------------------------------------------------------------------------------


def terraform_url(infra: Path = ROOT / "infra") -> str | None:
    """The function URL from ``terraform output -json``: the one output whose name ends in ``url``
    and whose value is an https URL. ``None`` when Terraform, its state or such an output is absent."""
    if not infra.is_dir():
        return None
    try:
        proc = subprocess.run(
            ["terraform", f"-chdir={infra}", "output", "-json"],
            capture_output=True, text=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    try:
        outputs = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError:
        return None
    urls = [
        o.get("value") for name, o in outputs.items()
        if name.lower().endswith("url") and isinstance(o, dict)
        and isinstance(o.get("value"), str) and o["value"].startswith("https://")
    ]
    return urls[0] if len(urls) == 1 else None


def resolve_url(
    flag: str | None,
    env: dict[str, str] | None = None,
    from_terraform: Callable[[], str | None] = terraform_url,
) -> str:
    """``--url``, else ``GC_URL``, else Terraform's output; else a one-line ``AskError``."""
    env = os.environ if env is None else env
    url = flag or env.get("GC_URL") or from_terraform()
    if not url:
        raise AskError("no endpoint URL: pass --url, set GC_URL, or run from a checkout whose "
                       "`terraform -chdir=infra output` names the function URL")
    if not url.startswith("https://"):
        raise AskError(f"the endpoint URL must be https: {url}")
    return url


# --- printing -----------------------------------------------------------------------------------


def inline(result: dict[str, Any]) -> str:
    """The answer's sentences with their ``[id]`` citations inline."""
    parts = []
    for s in result.get("answer") or []:
        cites = " ".join(f"[{i}]" for i in s.get("citations") or [])
        parts.append(f"{s.get('sentence', '')} {cites}".strip())
    return " ".join(parts)


def render(result: dict[str, Any]) -> str:
    lines = [inline(result) or "(no answer)"]
    if result.get("citations"):
        lines += ["", "citations:"]
        lines += [f"  [{c['id']}] {c.get('label', '')}" for c in result["citations"]]
    if result.get("refused"):
        lines += ["", "nearest:"]
        lines += [f"  [{n['id']}] {n.get('label', '')}" for n in result.get("nearest") or []]
        if not result.get("nearest"):
            lines.append("  (none)")
    return "\n".join(lines)


def _date(value: str) -> str:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise argparse.ArgumentTypeError("use YYYY-MM-DD")
    return value


def add_endpoint_args(p: argparse.ArgumentParser, aws: bool = True) -> None:
    """``--url`` (and, unless the caller adds its own, ``--profile`` / ``--region``)."""
    p.add_argument("--url", help="the function URL; else GC_URL; else terraform output")
    if aws:
        p.add_argument("--profile", default=os.environ.get("AWS_PROFILE", DEFAULT_PROFILE))
        p.add_argument("--region", default=os.environ.get("AWS_REGION", DEFAULT_REGION))


def main(
    argv: Sequence[str] | None = None,
    transport: Transport = urllib_transport,
    credentials: Any = None,
    env: dict[str, str] | None = None,
    from_terraform: Callable[[], str | None] = terraform_url,
) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--question", required=True)
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--since", type=_date)
    p.add_argument("--until", type=_date)
    p.add_argument("--exercise")
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--json", action="store_true", help="print the answer JSON whole")
    add_endpoint_args(p)
    args = p.parse_args(list(sys.argv[1:] if argv is None else argv))
    try:
        url = resolve_url(args.url, env, from_terraform)
        result, latency_ms = ask(
            args.question, url=url, region=args.region, credentials=credentials,
            profile=args.profile, transport=transport, kind=args.kind, since=args.since,
            until=args.until, exercise=args.exercise, rerank=args.rerank,
        )
    except AskError as exc:
        print(f"ask: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render(result))
        print(f"\n({latency_ms} ms)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

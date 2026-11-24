"""The answer Lambda behind the function URL (plan ticket 5): retrieve, answer, one usage object.

``POST`` JSON ``{question, kind?, since?, until?, exercise?, rerank?}`` -> 200 with the answer
JSON; 400 on a missing question, a malformed field, or a body that is not UTF-8 JSON (bad base64
included); 405 on another method; 500 with no stack
(the stack goes to the function's log). Each answered request writes ONE object
``s3://<GC_BUCKET>/eval/usage/<yyyy-mm-dd>/<request-id>.json`` — no append, no read-modify-write.
Environment: ``GC_BUCKET``, ``GC_RETRIEVE_FN``, ``GC_ANSWER_MODEL``.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import json
import logging
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

from gym_coach.answer import answer
from gym_coach.retrieve import KINDS

log = logging.getLogger(__name__)


class BadRequest(ValueError):
    pass


@dataclass
class Deps:
    lambda_client: Any
    s3: Any
    bucket: str
    retrieve_fn: str
    bedrock: Any
    answer_model: str
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(UTC)


def _response(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {"content-type": "application/json"},
        "body": json.dumps(body, ensure_ascii=False),
    }


def parse_request(event: dict[str, Any]) -> dict[str, Any]:
    """The retrieve event from a function-URL request; raises ``BadRequest`` with the reason."""
    raw = event.get("body") or ""
    try:
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw, validate=True).decode("utf-8")
        elif isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        else:
            raw.encode("utf-8")  # a lone surrogate is not UTF-8
    except ValueError as exc:  # binascii.Error, UnicodeDecodeError, UnicodeEncodeError
        raise BadRequest("body must be UTF-8 JSON") from exc
    try:
        body = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise BadRequest("body must be JSON") from exc
    if not isinstance(body, dict):
        raise BadRequest("body must be a JSON object")
    question = body.get("question")
    if not isinstance(question, str) or not question.strip():
        raise BadRequest("question is required")
    out: dict[str, Any] = {"question": question.strip(), "rerank": bool(body.get("rerank", False))}
    if body.get("kind") is not None:
        if body["kind"] not in KINDS:
            raise BadRequest(f"kind must be one of {', '.join(KINDS)}")
        out["kind"] = body["kind"]
    for k in ("since", "until"):
        if body.get(k) is not None:
            try:
                out[k] = date.fromisoformat(str(body[k])).isoformat()
            except ValueError as exc:
                raise BadRequest(f"{k} must be YYYY-MM-DD") from exc
    if body.get("exercise") is not None:
        if not isinstance(body["exercise"], str):
            raise BadRequest("exercise must be a string")
        out["exercise"] = body["exercise"]
    return out


def _retrieve(deps: Deps, request: dict[str, Any]) -> dict[str, Any]:
    resp = deps.lambda_client.invoke(
        FunctionName=deps.retrieve_fn,
        InvocationType="RequestResponse",
        Payload=json.dumps(request).encode("utf-8"),
    )
    payload = resp["Payload"].read()
    if resp.get("FunctionError"):
        raise RuntimeError(f"retrieve failed: {resp['FunctionError']}: {payload[:500]!r}")
    return json.loads(payload)


def _write_usage(deps: Deps, request_id: str, result: dict[str, Any], latency_ms: int) -> None:
    day = deps.now().date().isoformat()
    record = {
        "request_id": request_id,
        "date": day,
        "question_sha256": hashlib.sha256(result["question"].encode("utf-8")).hexdigest(),
        "kind": result["kind"],
        "usage": result["usage"],
        "refused": result["refused"],
        "latency_ms": latency_ms,
    }
    deps.s3.put_object(
        Bucket=deps.bucket,
        Key=f"eval/usage/{day}/{request_id}.json",
        Body=json.dumps(record).encode("utf-8"),
        ContentType="application/json",
    )


def handle(event: dict[str, Any], deps: Deps) -> dict[str, Any]:
    start = deps.clock()
    request_id = (event.get("requestContext") or {}).get("requestId") or str(uuid.uuid4())
    method = ((event.get("requestContext") or {}).get("http") or {}).get("method", "POST")
    try:
        if method != "POST":
            return _response(405, {"error": "use POST"})
        request = parse_request(event)
    except BadRequest as exc:
        return _response(400, {"error": str(exc)})
    try:
        retrieved = _retrieve(deps, request)
        result = answer(request["question"], retrieved, deps.bedrock, deps.answer_model)
        _write_usage(deps, request_id, result, int((deps.clock() - start) * 1000))
    except Exception:
        log.exception("request %s failed", request_id)
        return _response(500, {"error": "internal error", "request_id": request_id})
    return _response(200, result)


@functools.cache
def _deps_from_env() -> Deps:
    """Built once per warm container."""
    import boto3

    return Deps(
        lambda_client=boto3.client("lambda"),
        s3=boto3.client("s3"),
        bucket=os.environ["GC_BUCKET"],
        retrieve_fn=os.environ["GC_RETRIEVE_FN"],
        bedrock=boto3.client("bedrock-runtime"),
        answer_model=os.environ["GC_ANSWER_MODEL"],
    )


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda entry point (``gym_coach.api.handler``)."""
    return handle(event or {}, _deps_from_env())

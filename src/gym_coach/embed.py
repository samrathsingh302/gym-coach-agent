"""Embeddings (plan ticket 4): Titan Text Embeddings V2 through ``bedrock-runtime`` ``invoke_model``.

One call per text (the V2 body takes one ``inputText``), 1024 dimensions, normalised, so cosine
distance in the index is a plain dot product. Throttling is retried with exponential backoff. The
model id is always an argument or ``GC_EMBED_MODEL``, never a literal here.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

from botocore.exceptions import ClientError

DIMENSIONS = 1024
MAX_RETRIES = 5
BASE_DELAY_S = 0.5
# Transient Bedrock errors worth another attempt; anything else (validation, access) raises.
RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelNotReadyException",
        "TooManyRequestsException",
    }
)


def _invoke(client: Any, model_id: str, text: str, sleep: Callable[[float], None]) -> dict:
    body = json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True})
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.invoke_model(
                modelId=model_id,
                body=body,
                contentType="application/json",
                accept="application/json",
            )
            return json.loads(resp["body"].read())
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code not in RETRYABLE_CODES or attempt == MAX_RETRIES:
                raise
            sleep(BASE_DELAY_S * 2**attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def embed_texts(
    texts: Sequence[str],
    model_id: str,
    client: Any,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[list[float]], int]:
    """``(vectors, tokens)``: one 1024-dim normalised vector per text, in order, and the summed
    ``inputTextTokenCount`` Bedrock reported (the billable embed tokens)."""
    vectors: list[list[float]] = []
    tokens = 0
    for text in texts:
        out = _invoke(client, model_id, text, sleep)
        vectors.append(out["embedding"])
        tokens += int(out.get("inputTextTokenCount", 0))
    return vectors, tokens


def embed_query(
    text: str,
    model_id: str | None = None,
    client: Any = None,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[list[float], int]:
    """``(vector, tokens)`` for one query; the model from ``GC_EMBED_MODEL`` when not passed."""
    model_id = model_id or os.environ["GC_EMBED_MODEL"]
    if client is None:
        import boto3

        client = boto3.client("bedrock-runtime")
    (vector,), tokens = embed_texts([text], model_id, client, sleep)
    return vector, tokens

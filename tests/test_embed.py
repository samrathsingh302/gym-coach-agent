"""Ticket 4: embeddings through a botocore ``Stubber`` (no network, no AWS)."""

from __future__ import annotations

import io
import json

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.stub import Stubber

from gym_coach import embed
from gym_coach.embed import DIMENSIONS, MAX_RETRIES, embed_query, embed_texts

MODEL = "test.embed-model:0"


def _client():
    return boto3.client(
        "bedrock-runtime",
        region_name="eu-west-2",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )


def _ok(vector: list[float], tokens: int) -> dict:
    data = json.dumps({"embedding": vector, "inputTextTokenCount": tokens}).encode()
    return {"body": StreamingBody(io.BytesIO(data), len(data)), "contentType": "application/json"}


def _expect(text: str, model: str = MODEL) -> dict:
    return {
        "modelId": model,
        "body": json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True}),
        "contentType": "application/json",
        "accept": "application/json",
    }


def test_one_call_per_text_with_titan_v2_body_and_summed_tokens():
    client = _client()
    with Stubber(client) as stub:
        stub.add_response("invoke_model", _ok([0.1, 0.2], 3), _expect("first"))
        stub.add_response("invoke_model", _ok([0.3, 0.4], 5), _expect("second"))
        vectors, tokens = embed_texts(["first", "second"], MODEL, client)
        stub.assert_no_pending_responses()
    assert vectors == [[0.1, 0.2], [0.3, 0.4]]
    assert tokens == 8


def test_throttling_is_retried_with_exponential_backoff():
    client, slept = _client(), []
    with Stubber(client) as stub:
        stub.add_client_error("invoke_model", "ThrottlingException", http_status_code=429)
        stub.add_client_error("invoke_model", "ServiceUnavailableException", http_status_code=503)
        stub.add_response("invoke_model", _ok([1.0], 2), _expect("x"))
        vectors, tokens = embed_texts(["x"], MODEL, client, sleep=slept.append)
        stub.assert_no_pending_responses()
    assert (vectors, tokens) == ([[1.0]], 2)
    assert slept == [embed.BASE_DELAY_S, embed.BASE_DELAY_S * 2]


def test_throttling_past_the_retry_budget_raises():
    client, slept = _client(), []
    with Stubber(client) as stub:
        for _ in range(MAX_RETRIES + 1):
            stub.add_client_error("invoke_model", "ThrottlingException", http_status_code=429)
        with pytest.raises(ClientError, match="ThrottlingException"):
            embed_texts(["x"], MODEL, client, sleep=slept.append)
    assert len(slept) == MAX_RETRIES


def test_a_non_transient_error_raises_at_once():
    client, slept = _client(), []
    with Stubber(client) as stub:
        stub.add_client_error("invoke_model", "ValidationException", http_status_code=400)
        with pytest.raises(ClientError, match="ValidationException"):
            embed_texts(["x"], MODEL, client, sleep=slept.append)
    assert slept == []


def test_embed_query_reads_the_model_from_the_environment(monkeypatch):
    monkeypatch.setenv("GC_EMBED_MODEL", "env.embed-model:0")
    client = _client()
    with Stubber(client) as stub:
        stub.add_response("invoke_model", _ok([0.5, 0.5], 4), _expect("q", "env.embed-model:0"))
        assert embed_query("q", client=client) == ([0.5, 0.5], 4)
        stub.assert_no_pending_responses()

"""Ticket 5: the function-URL handler — 400/405/200/500 shapes and one usage object per request."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from datetime import UTC, date, datetime

from gym_coach.api import Deps, handle
from tests.test_retrieve import FakeBedrock, FakeS3, paper, session, text_reply

MODEL = "test.answer-model:0"
S1 = session(1, date(2026, 11, 20), ["incline bench press dumbbell"])
P1 = paper(1)
QUESTION = "How is my incline press going?"


class FakeLambda:
    def __init__(self, result: dict | None = None, error: str | None = None) -> None:
        self.result, self.error = result, error
        self.calls: list[dict] = []

    def invoke(self, FunctionName: str, InvocationType: str, Payload: bytes) -> dict:
        self.calls.append({"FunctionName": FunctionName, "InvocationType": InvocationType,
                           "Payload": json.loads(Payload)})
        if self.error:
            body = {"errorMessage": "boom", "stackTrace": ["  File secret.py, line 1"]}
            return {"StatusCode": 200, "FunctionError": self.error,
                    "Payload": io.BytesIO(json.dumps(body).encode())}
        return {"StatusCode": 200, "Payload": io.BytesIO(json.dumps(self.result).encode())}


def _retrieved() -> dict:
    return {
        "passages": [{"id": c.id, "label": c.label(), "source": c.source, "snippet": c.text,
                      "score": None, "meta": c.meta} for c in (S1, P1)],
        "plan": {"kind": "coaching", "since": None, "until": None, "exercise": None, "query": "q"},
        "rerank": {"requested": False, "applied": False, "model": None, "error": None},
        "usage": {"embed_tokens": 9, "plan_input_tokens": 120, "plan_output_tokens": 30,
                  "model_ids": [MODEL, "test.embed-model:0"]},
    }


def _deps(lam: FakeLambda, replies=None) -> Deps:
    ticks = iter([10.0 + 0.25 * i for i in range(100)])  # each request spans one 250 ms tick
    return Deps(
        lambda_client=lam, s3=FakeS3(), bucket="test-data", retrieve_fn="gym-coach-retrieve",
        bedrock=FakeBedrock(replies or [text_reply(f"Pressing is up [{S1.id}].")]),
        answer_model=MODEL, clock=lambda: next(ticks),
        now=lambda: datetime(2026, 11, 24, 9, 0, tzinfo=UTC),
    )


def _event(body, method: str = "POST", b64: bool = False) -> dict:
    raw = body if isinstance(body, str) else json.dumps(body)
    if b64:
        raw = base64.b64encode(raw.encode()).decode()
    return {"body": raw, "isBase64Encoded": b64,
            "requestContext": {"requestId": "req-123", "http": {"method": method}}}


def test_a_missing_question_is_400_and_calls_nothing():
    for body in ({}, {"question": "  "}, {"question": 3}):
        deps = _deps(FakeLambda(_retrieved()))
        resp = handle(_event(body), deps)
        assert resp["statusCode"] == 400
        assert json.loads(resp["body"]) == {"error": "question is required"}
        assert deps.lambda_client.calls == [] and deps.s3.puts == []


def test_malformed_fields_are_400_and_another_method_is_405():
    deps = _deps(FakeLambda(_retrieved()))
    assert handle(_event("{not json"), deps)["statusCode"] == 400
    assert handle(_event({"question": "q", "kind": "gossip"}), deps)["statusCode"] == 400
    assert handle(_event({"question": "q", "since": "24/11/2026"}), deps)["statusCode"] == 400
    assert handle(_event({"question": "q"}, method="GET"), deps)["statusCode"] == 405
    assert deps.lambda_client.calls == []


def test_a_good_request_is_200_with_the_answer_json_and_one_usage_object():
    lam = FakeLambda(_retrieved())
    deps = _deps(lam)
    resp = handle(_event({"question": QUESTION, "kind": "coaching", "exercise": "incline",
                          "rerank": True}), deps)
    assert resp["statusCode"] == 200
    assert resp["headers"]["content-type"] == "application/json"
    body = json.loads(resp["body"])
    assert set(body) == {"question", "kind", "refused", "answer", "citations", "nearest", "usage"}
    assert body["refused"] is False and body["citations"][0]["id"] == S1.id
    assert lam.calls == [{"FunctionName": "gym-coach-retrieve", "InvocationType": "RequestResponse",
                          "Payload": {"question": QUESTION, "kind": "coaching",
                                      "exercise": "incline", "rerank": True}}]
    (put,) = deps.s3.puts
    assert put["Key"] == "eval/usage/2026-11-24/req-123.json"
    record = json.loads(put["Body"])
    assert record == {
        "request_id": "req-123", "date": "2026-11-24",
        "question_sha256": hashlib.sha256(QUESTION.encode()).hexdigest(),
        "kind": "coaching", "usage": body["usage"], "refused": False, "latency_ms": 250,
    }
    assert QUESTION not in put["Body"].decode()


def test_a_base64_body_is_decoded():
    deps = _deps(FakeLambda(_retrieved()))
    assert handle(_event({"question": QUESTION}, b64=True), deps)["statusCode"] == 200


def test_bad_base64_and_a_non_utf8_body_are_400_and_call_nothing():
    not_utf8 = base64.b64encode(b'{"question": "\xff\xfe squat?"}').decode()
    events = [
        {"body": "not base64!!", "isBase64Encoded": True},
        {"body": "abc", "isBase64Encoded": True},  # bad padding
        {"body": "é" * 8, "isBase64Encoded": True},  # non-ASCII is never base64
        {"body": not_utf8, "isBase64Encoded": True},
        {"body": '{"question": "\ud800"}', "isBase64Encoded": False},  # a lone surrogate
    ]
    for event in events:
        event["requestContext"] = {"requestId": "req-123", "http": {"method": "POST"}}
        deps = _deps(FakeLambda(_retrieved()))
        resp = handle(event, deps)
        assert resp["statusCode"] == 400, event["body"]
        assert json.loads(resp["body"]) == {"error": "body must be UTF-8 JSON"}, event["body"]
        assert deps.lambda_client.calls == [] and deps.s3.puts == [], event["body"]
        assert deps.bedrock.converse_calls == [], event["body"]


def test_an_internal_error_is_500_with_no_stack_and_no_usage_object():
    deps = _deps(FakeLambda(error="Unhandled"))
    resp = handle(_event({"question": QUESTION}), deps)
    assert resp["statusCode"] == 500
    body = json.loads(resp["body"])
    assert body == {"error": "internal error", "request_id": "req-123"}
    assert "Traceback" not in resp["body"] and "secret.py" not in resp["body"]
    assert deps.s3.puts == []

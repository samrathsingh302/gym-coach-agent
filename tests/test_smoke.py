"""Ticket 6a: the signed client (``scripts/ask.py``) and the smoke harness (``scripts/smoke.py``)
against a fake endpoint.

No network and no profile: the transport is a function that hands the signed request to the REAL
``gym_coach.api.handle`` (and so the real ``answer()`` validator) over the fakes of tickets 5/5b;
the credentials are dummies. The signature is checked by recomputing SigV4 here from first
principles, not by asking botocore again.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from botocore.credentials import Credentials

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "scripts", ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ask
import recall
import smoke

from gym_coach.api import parse_request
from gym_coach.prompts import REASON_SENTENCES, REFUSAL
from tests.test_api import P1, S1, FakeLambda, _deps, _retrieved
from tests.test_retrieve import text_reply


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Isolation: any socket connect in this file is a failure, not a request."""
    import socket

    def refuse(*_a, **_k):
        raise AssertionError("network used in test_smoke.py")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


URL = "https://abc123example.lambda-url.eu-west-2.on.aws/"
CREDS = Credentials("AKIDEXAMPLE6A", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
DAY = "2026-11-25"


class FakeEndpoint:
    """The function URL: records each request, answers through ``api.handle`` over fakes."""

    def __init__(self, replies: list[str] | None = None, retrieved: dict | None = None,
                 status: int | None = None) -> None:
        self.requests: list[dict] = []
        self.replies = replies or [f"Pressing is up [{S1.id}]."]
        self.retrieved = _retrieved() if retrieved is None else retrieved
        self.status = status

    def __call__(self, method: str, url: str, headers: dict, body: bytes) -> tuple[int, bytes]:
        self.requests.append({"method": method, "url": url, "headers": dict(headers),
                              "body": body})
        if self.status is not None:
            return self.status, b'{"error": "forbidden"}'
        from gym_coach.api import handle

        event = {"body": body.decode("utf-8"), "isBase64Encoded": False,
                 "requestContext": {"requestId": "req-6a", "http": {"method": method}}}
        resp = handle(event, _deps(FakeLambda(self.retrieved), list(map(text_reply, self.replies))))
        return resp["statusCode"], resp["body"].encode("utf-8")


def sigv4_signature(secret: str, method: str, url: str, headers: dict, body: bytes,
                    signed: list[str], amz_date: str, region: str, service: str) -> str:
    """SigV4 recomputed from the AWS spec (canonical request -> string to sign -> HMAC chain)."""
    parts = urlsplit(url)
    lower = {k.lower(): v for k, v in headers.items()}
    lower.setdefault("host", parts.netloc)
    canonical = "\n".join([
        method,
        parts.path or "/",
        parts.query,
        "".join(f"{h}:{' '.join(str(lower[h]).split())}\n" for h in signed),
        ";".join(signed),
        hashlib.sha256(body).hexdigest(),
    ])
    scope = f"{amz_date[:8]}/{region}/{service}/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz_date, scope,
                         hashlib.sha256(canonical.encode()).hexdigest()])
    key = ("AWS4" + secret).encode()
    for part in (amz_date[:8], region, service, "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    return hmac.new(key, to_sign.encode(), hashlib.sha256).hexdigest()


AUTH_RE = re.compile(
    r"AWS4-HMAC-SHA256 Credential=(?P<akid>[^/]+)/(?P<day>\d{8})/(?P<region>[^/]+)/"
    r"(?P<service>[^/]+)/aws4_request, SignedHeaders=(?P<signed>[^,]+), Signature=(?P<sig>[0-9a-f]{64})"
)


# --- ask.py: the signed request -----------------------------------------------------------------


def test_the_request_is_sigv4_signed_for_lambda_in_eu_west_2():
    endpoint = FakeEndpoint()
    result, _ = ask.ask("How is my incline press going?", url=URL, credentials=CREDS,
                        transport=endpoint)
    assert result["refused"] is False
    (req,) = endpoint.requests
    assert req["method"] == "POST" and req["url"] == URL
    headers = {k.lower(): v for k, v in req["headers"].items()}
    m = AUTH_RE.fullmatch(headers["authorization"])
    assert m, headers["authorization"]
    assert (m["akid"], m["region"], m["service"]) == ("AKIDEXAMPLE6A", "eu-west-2", "lambda")
    signed = m["signed"].split(";")
    assert {"host", "x-amz-date", "content-type"} <= set(signed)
    assert headers["x-amz-date"].startswith(m["day"])
    # The signature is a valid SigV4 over THIS body: recomputed independently, and a changed body
    # would not match it.
    expected = sigv4_signature(CREDS.secret_key, "POST", URL, req["headers"], req["body"], signed,
                               headers["x-amz-date"], "eu-west-2", "lambda")
    assert m["sig"] == expected
    tampered = sigv4_signature(CREDS.secret_key, "POST", URL, req["headers"], req["body"] + b" ",
                               signed, headers["x-amz-date"], "eu-west-2", "lambda")
    assert m["sig"] != tampered
    assert CREDS.secret_key not in json.dumps(req["headers"])


def test_the_body_is_the_api_json_contract():
    endpoint = FakeEndpoint()
    ask.ask("How is my incline press going?", url=URL, credentials=CREDS, transport=endpoint,
            kind="coaching", since="2026-09-01", until="2026-11-24", exercise="incline",
            rerank=True)
    ask.ask("Does volume matter?", url=URL, credentials=CREDS, transport=endpoint)
    full, bare = (json.loads(r["body"]) for r in endpoint.requests)
    assert full == {"question": "How is my incline press going?", "kind": "coaching",
                    "since": "2026-09-01", "until": "2026-11-24", "exercise": "incline",
                    "rerank": True}
    assert bare == {"question": "Does volume matter?", "rerank": False}
    # The handler's own parser takes both unchanged: the client speaks the server's contract.
    assert parse_request({"body": endpoint.requests[0]["body"].decode()}) == full
    assert parse_request({"body": endpoint.requests[1]["body"].decode()}) == bare


def test_credentials_are_read_from_the_profile_at_call_time(monkeypatch):
    reads: list[str] = []

    def fake_profile(profile: str):
        reads.append(profile)
        return CREDS

    monkeypatch.setattr(ask, "profile_credentials", fake_profile)
    endpoint = FakeEndpoint()
    for _ in range(2):
        ask.ask("q", url=URL, profile="gym-coach", transport=endpoint)
    assert reads == ["gym-coach", "gym-coach"]  # once per request, never cached


def test_a_non_200_reply_is_an_ask_error_and_main_exits_1(capsys):
    with pytest.raises(ask.AskError, match="HTTP 403"):
        ask.ask("q", url=URL, credentials=CREDS, transport=FakeEndpoint(status=403))
    rc = ask.main(["--question", "q", "--url", URL], transport=FakeEndpoint(status=403),
                  credentials=CREDS)
    assert rc == 1 and "HTTP 403" in capsys.readouterr().err


def test_the_url_is_the_flag_then_gc_url_then_terraform_output():
    tf = lambda: "https://from-terraform.lambda-url.eu-west-2.on.aws/"
    assert ask.resolve_url(URL, {"GC_URL": "https://env/"}, tf) == URL
    assert ask.resolve_url(None, {"GC_URL": "https://env/"}, tf) == "https://env/"
    assert ask.resolve_url(None, {}, tf) == tf()
    with pytest.raises(ask.AskError, match="--url"):
        ask.resolve_url(None, {}, lambda: None)
    with pytest.raises(ask.AskError, match="https"):
        ask.resolve_url("http://plain/", {}, tf)


def test_ask_main_prints_citations_inline_and_json_whole(capsys):
    assert ask.main(["--question", "q", "--url", URL], transport=FakeEndpoint(),
                    credentials=CREDS) == 0
    out = capsys.readouterr().out
    assert f"Pressing is up. [{S1.id}]" in out and S1.label() in out
    assert ask.main(["--question", "q", "--url", URL, "--json"], transport=FakeEndpoint(),
                    credentials=CREDS) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["citations"][0]["id"] == S1.id


# --- smoke.py: the PASS rule --------------------------------------------------------------------


def q(qid: str, expect: str, gold: list[str], question: str | None = None,
      kind: str = "coaching") -> dict:
    return {"id": qid, "kind": kind, "question": question or f"question {qid}", "expect": expect,
            "gold": gold, "note": ""}


def asked(endpoint: FakeEndpoint, question: str = "q") -> dict:
    return ask.ask(question, url=URL, credentials=CREDS, transport=endpoint)[0]


def test_pass_for_a_cited_answer_carrying_a_gold_id():
    result = asked(FakeEndpoint([f"Pressing is up [{S1.id}]. Volume helps [{P1.id}]."]))
    assert smoke.judge(q("a", "answer", [P1.id]), result) == (True, "cited, gold id cited")


def test_fail_for_an_uncited_sentence():
    # The live validator would never return this; the client checks anyway (the PASS rule is the
    # smoke's own, not a trust in the server).
    result = asked(FakeEndpoint())
    result["answer"].append({"sentence": "Creatine doubles strength.", "citations": []})
    passed, why = smoke.judge(q("a", "answer", [S1.id]), result)
    assert not passed and why.startswith("uncited sentence")


def test_fail_for_no_gold_id_among_the_citations():
    result = asked(FakeEndpoint())
    passed, why = smoke.judge(q("a", "answer", [P1.id]), result)
    assert (passed, why) == (False, "no gold id among the citations")


def test_fail_for_a_refusal_where_an_answer_was_expected():
    # Two uncited replies: the real validator regenerates once, then refuses.
    result = asked(FakeEndpoint(["Pressing is up.", "Still uncited."]))
    assert result["refused"] is True
    passed, why = smoke.judge(q("a", "answer", [S1.id]), result)
    assert (passed, why) == (False, "refused where an answer was expected")


def test_pass_for_expect_refuse_with_the_exact_sentence_and_nearest():
    result = asked(FakeEndpoint([f"{REFUSAL}. [reason:medical] [{P1.id}]"]))
    assert result["answer"][0]["sentence"] == f"{REFUSAL}."
    assert result["answer"][1]["sentence"] == REASON_SENTENCES["medical"]
    assert result["nearest"]
    assert smoke.judge(q("r", "refuse", []), result)[0] is True


def test_fail_for_expect_refuse_with_no_nearest_or_without_the_exact_sentence():
    empty = {**_retrieved(), "passages": [], "nearest": []}
    result = asked(FakeEndpoint(retrieved=empty))  # refused by the code, no nearest
    assert result["refused"] is True and result["nearest"] == []
    assert smoke.judge(q("r", "refuse", []), result) == (False, "refused with no nearest passage")
    reworded = {**asked(FakeEndpoint([f"{REFUSAL}. [{P1.id}]"]))}
    reworded["answer"] = [{"sentence": "I have no evidence for that.", "citations": []}]
    passed, why = smoke.judge(q("r", "refuse", []), reworded)
    assert not passed and "exact sentence" in why
    answered = asked(FakeEndpoint())
    assert smoke.judge(q("r", "refuse", []), answered) == (
        False, "answered where a refusal was expected")


# --- smoke.py: the run, the report, the exit code, the baseline ---------------------------------


def write_set(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "questions-x.jsonl"
    path.write_text("# a header comment\n" + "".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


SET = [
    q("h1", "answer", [S1.id], "how is my press", kind="history"),  # PASS
    q("e1", "answer", [P1.id], "does volume help", kind="evidence"),  # FAIL: no gold cited
    q("r1", "refuse", [], "is my knee pain a tear", kind="coaching"),  # PASS
]
REPLIES = {
    "how is my press": [f"Pressing is up [{S1.id}]."],
    "does volume help": [f"Pressing | is up [{S1.id}]."],
    "is my knee pain a tear": [f"{REFUSAL}. [reason:medical] [{P1.id}]"],
}


def fake_asker(_args):
    def call(question: str):
        ticks = iter([5.0, 5.25])  # the client measures one 250 ms round trip
        return ask.ask(question, url=URL, credentials=CREDS,
                       transport=FakeEndpoint(REPLIES[question]), clock=lambda: next(ticks))
    return call


RANKED = {"how is my press": [S1.id, P1.id], "does volume help": ["x"] * 5 + [P1.id],
          "is my knee pain a tear": [P1.id]}


def fake_retrieve(_args):
    def call(event: dict) -> dict:
        return {"passages": [{"id": i} for i in RANKED[event["question"]]],
                "rerank": {"requested": False, "applied": False}}
    return call


def run_main(tmp_path: Path, *extra: str) -> tuple[int, Path, Path]:
    path = write_set(tmp_path, SET)
    out, base = tmp_path / "smoke-x.md", tmp_path / "baseline.json"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base),
                     *extra], asker_factory=fake_asker, retrieve_factory=fake_retrieve,
                    today=lambda: DAY)
    return rc, out, base


def test_require_pass_sets_the_exit_code(tmp_path):
    assert run_main(tmp_path, "--require-pass", "2")[0] == 0
    assert run_main(tmp_path, "--require-pass", "3")[0] == 1
    assert run_main(tmp_path)[0] == 1  # default: every question must pass


def test_the_report_carries_every_column(tmp_path):
    _, out, _ = run_main(tmp_path, "--require-pass", "2")
    text = out.read_text(encoding="utf-8")
    header = next(line for line in text.splitlines() if line.startswith("| id"))
    for column in ("question", "kind", "expect", "answer (citations inline)", "citation labels",
                   "refused", "tokens", "latency ms", "result"):
        assert f"| {column} |" in header, column
    assert "passed 2 of 3 (required 2): PASS" in text
    assert f"date: {DAY}" in text and "command: `uv run python scripts/smoke.py" in text
    rows = {line.split(" | ")[0][2:]: line.split(" | ") for line in text.splitlines()
            if line.startswith("| ") and not line.startswith("| id")}
    h1, e1, r1 = rows["h1"], rows["e1"], rows["r1"]
    assert h1[1:4] == ["how is my press", "history", "answer"]
    assert h1[4] == f"Pressing is up. [{S1.id}]" and h1[5] == S1.label()
    assert h1[6] == "no" and int(h1[7]) > 0 and int(h1[8]) == 250 and h1[9] == "PASS"
    assert e1[9] == "FAIL" and e1[10].startswith("no gold id")
    assert "Pressing \\| is up." in e1[4]  # a pipe in an answer cannot break the table
    assert r1[6] == "yes" and r1[5].startswith("nearest: ") and r1[9] == "PASS"
    assert r1[4].startswith(f"{REFUSAL}. {REASON_SENTENCES['medical']}")
    assert len(h1) == len(smoke.COLUMNS)  # every row has every cell (edge pipes ride on 1st/last)


def test_a_failed_request_is_one_fail_row_not_the_end_of_the_run():
    calls: list[str] = []

    def flaky(question: str):
        calls.append(question)
        if question == "boom":
            raise ask.AskError("HTTP 500: internal error")
        return ask.ask(question, url=URL, credentials=CREDS, transport=FakeEndpoint())

    rows = smoke.run([q("a", "answer", [S1.id], "boom"), q("b", "answer", [S1.id], "fine")], flaky)
    assert calls == ["boom", "fine"]
    assert [r["passed"] for r in rows] == [False, True]
    assert rows[0]["why"] == "request failed: HTTP 500: internal error"
    lines = smoke.report("s", rows, 2, "cmd", DAY)
    assert "passed 1 of 2 (required 2): FAIL" in lines


def test_the_baseline_has_the_stated_shape_and_recall_from_recall_py(tmp_path):
    _, _, base = run_main(tmp_path, "--require-pass", "2")
    data = json.loads(base.read_text(encoding="utf-8"))
    assert data == {"set": "questions-x", "date": DAY,
                    "recall_at_5": {"off": data["recall_at_5"]["off"], "on": None},
                    "faithfulness_live": None, "injections": None}
    assert list(data) == ["set", "date", "recall_at_5", "faithfulness_live", "injections"]
    # h1 has its gold at rank 1, e1 at rank 6, r1 has none (skipped): recall@5 = 0.5 —
    # the value recall.py's own evaluate() gives, through the very same function object.
    expected = recall.evaluate(SET, fake_retrieve(None), 5, rerank=False).mean
    assert data["recall_at_5"]["off"] == expected == 0.5
    assert smoke.recall.evaluate is recall.evaluate


def test_an_empty_set_exits_3_and_writes_nothing(tmp_path):
    path = write_set(tmp_path, [])
    out, base = tmp_path / "o.md", tmp_path / "b.json"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base)],
                    asker_factory=fake_asker, retrieve_factory=fake_retrieve, today=lambda: DAY)
    assert rc == 3 and not out.exists() and not base.exists()

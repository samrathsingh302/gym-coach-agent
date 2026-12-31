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
from threading import Barrier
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


URL = "https://abc123example.lambda-url.eu-north-1.on.aws/"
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
    assert (m["akid"], m["region"], m["service"]) == ("AKIDEXAMPLE6A", "eu-north-1", "lambda")
    signed = m["signed"].split(";")
    assert {"host", "x-amz-date", "content-type"} <= set(signed)
    assert headers["x-amz-date"].startswith(m["day"])
    # The signature is a valid SigV4 over THIS body: recomputed independently, and a changed body
    # would not match it.
    expected = sigv4_signature(CREDS.secret_key, "POST", URL, req["headers"], req["body"], signed,
                               headers["x-amz-date"], "eu-north-1", "lambda")
    assert m["sig"] == expected
    tampered = sigv4_signature(CREDS.secret_key, "POST", URL, req["headers"], req["body"] + b" ",
                               signed, headers["x-amz-date"], "eu-north-1", "lambda")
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


def test_the_terraform_read_uses_the_signing_profile(tmp_path, monkeypatch):
    """Job ticket 6: the state is in an S3 backend, so ``terraform output`` needs the profile's
    credentials; without AWS_PROFILE it found none and the URL could not be read."""
    calls = []

    class Proc:
        returncode, stdout = 0, json.dumps({"function_url": {"value": URL}})

    def fake_run(cmd, **kw):
        calls.append(kw.get("env"))
        return Proc()

    monkeypatch.delenv("AWS_PROFILE", raising=False)
    monkeypatch.setattr(ask.subprocess, "run", fake_run)
    assert ask.terraform_url(tmp_path, profile="gym-coach") == URL
    assert calls[-1]["AWS_PROFILE"] == "gym-coach"
    assert ask.terraform_url(tmp_path) == URL and calls[-1] is None  # no profile: env inherited


def test_the_endpoint_region_defaults_to_eu_north_1(tmp_path, monkeypatch):
    """The client and the smoke harness both default to the deployment region."""
    monkeypatch.delenv("AWS_REGION", raising=False)
    p = ask.argparse.ArgumentParser()
    ask.add_endpoint_args(p)
    assert p.parse_args([]).region == "eu-north-1"
    seen = {}

    def factory(args):
        seen["region"] = args.region
        raise ask.AskError("stop here")

    rc = smoke.main(["--questions", str(write_set(tmp_path, SET)), "--out",
                     str(tmp_path / "o.md")], asker_factory=factory)
    assert rc == 1 and seen["region"] == "eu-north-1"


def test_the_url_is_the_flag_then_gc_url_then_terraform_output():
    tf = lambda: "https://from-terraform.lambda-url.eu-north-1.on.aws/"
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


def test_empty_parallel_smoke_prints_no_score_or_summary(tmp_path, capsys):
    path = write_set(tmp_path, [])
    out, summary = tmp_path / "private.md", tmp_path / "public.md"
    assert smoke.main(["--questions", str(path), "--out", str(out), "--summary", str(summary),
                       "--workers", "4"], asker_factory=fake_asker) == 3
    assert capsys.readouterr().out == ""
    assert not out.exists() and not summary.exists()


@pytest.mark.parametrize("bad", ["-1", "0", "5"])
def test_smoke_rejects_invalid_workers(tmp_path, bad):
    with pytest.raises(SystemExit) as exc:
        run_main(tmp_path, "--workers", bad)
    assert exc.value.code == 2
    assert not (tmp_path / "smoke-x.md").exists()


def test_parallel_smoke_preserves_rows_and_both_verdicts(tmp_path):
    questions = SET + [q("h2", "refuse", [], "broken", kind="history")]
    path = write_set(tmp_path, questions)
    out, summary = tmp_path / "full.md", tmp_path / "git" / "summary.md"
    replies = {question: fake_asker(None)(question) for question in REPLIES}

    def run_with(workers):
        barrier = Barrier(workers, timeout=5)

        def ask_one(question):
            barrier.wait()  # all four requests must actually overlap in the parallel run
            if question == "broken":
                raise ask.AskError("failed request")
            return replies[question]

        rc = smoke.main(["--questions", str(path), "--workers", str(workers), "--out", str(out),
                         "--summary", str(summary), "--require-pass", "2",
                         "--baseline", str(tmp_path / "base.json")],
                        asker_factory=lambda _: ask_one, retrieve_factory=fake_retrieve,
                        today=lambda: DAY)
        assert rc == 0
        reports = [file.read_text(encoding="utf-8") for file in (out, summary)]
        for report in reports:
            assert "passed 2 of 4 (required 2): PASS" in report
            assert f"set questions-x — {DAY}" in report
        tables = [[line for line in report.splitlines() if line.startswith("| ")]
                  for report in reports]
        for table in tables:
            assert [line.split(" | ")[0] for line in table[1:]] == ["| h1", "| e1", "| r1", "| h2"]
        assert tables[1][0] == "| id | kind | expect | refused | tokens | latency ms | result | reason |"
        for full, public in zip(tables[0][1:], tables[1][1:], strict=True):
            cells = full.split(" | ")
            assert public.split(" | ")[:-1] == [cells[i] for i in (0, 2, 3, 6, 7, 8, 9)]
        assert tables[1][-1].endswith("| FAIL | request failed |")
        return tables

    assert run_with(4) == run_with(1)


@pytest.mark.parametrize("joined", [False, True])
def test_summary_never_quotes_private_text(tmp_path, joined):
    out = tmp_path / "private-folder" / "private report.md"
    summary = tmp_path / "summary.md"
    answer = cited_answer()
    answer["answer"][0]["sentence"] = "DistinctiveClaim."
    answer["citations"][0].update(label="DistinctiveLabel · WorkoutTitleXYZ",
                                  snippet="SnippetXYZ")
    refusal = medical_refusal()
    refusal["nearest"][0].update(label="NearestLabelXYZ", snippet="NearestSnippetXYZ")
    uncited = {**answer, "answer": [*answer["answer"], {"sentence": "UncitedXYZ.", "citations": []}]}
    malformed = {**answer, "refused": "MalformedXYZ"}
    replies = {"QuestionXYZ": answer, "uncited": uncited, "malformed": malformed,
               "refusal": refusal}
    questions = [q(k, "answer", [S1.id], text) for k, text in
                 (("a", "QuestionXYZ"), ("b", "uncited"), ("c", "malformed"), ("d", "error"))]
    questions.append(q("e", "refuse", [], "refusal"))

    def ask_one(question):
        if question == "error":
            raise ask.AskError("HTTP 500 BodyXYZ")
        return replies[question], 123

    output_args = [f"--out={out}"] if joined else ["--out", str(out)]
    rc = smoke.main(["--questions", str(write_set(tmp_path, questions)), *output_args,
                     "--summary", str(summary), "--workers", "4"],
                    asker_factory=lambda _: ask_one, retrieve_factory=fake_retrieve, today=lambda: DAY)
    full, public = (p.read_text(encoding="utf-8") for p in (out, summary))
    assert rc == 1 and "passed 2 of 5" in full and "passed 2 of 5" in public
    assert "--out <private>" in next(s for s in public.splitlines() if s.startswith("command:"))
    for private in ("DistinctiveClaim", "UncitedXYZ", "DistinctiveLabel", "WorkoutTitleXYZ",
                    "NearestLabelXYZ", "BodyXYZ", "QuestionXYZ", "MalformedXYZ", out.name):
        assert private in full and private not in public
    for private in ("SnippetXYZ", "NearestSnippetXYZ", "private-folder", str(out), REFUSAL, S1.id):
        assert private not in public
    assert "| FAIL | uncited sentence |" in public
    assert "| FAIL | request failed |" in public
    assert "| c | coaching | answer | — |" in public


# --- round 2: a refusal is a refusal and nothing else; malformed fields; the run's guards -------


def medical_refusal() -> dict:
    """A real ``[reason:medical]`` refusal through the real validator: PASS for expect refuse."""
    result = asked(FakeEndpoint([f"{REFUSAL}. [reason:medical] [{P1.id}]"]))
    assert smoke.judge(q("r", "refuse", []), result)[0] is True
    return result


def test_fail_for_a_refusal_that_also_carries_a_cited_claim():
    claim = asked(FakeEndpoint([f"Ice and squat through the tear [{P1.id}]."]))
    # (1) a cited sentence after the refusal, its citation also at the top level (the verifier's repro)
    mixed = medical_refusal()
    mixed["answer"] = [mixed["answer"][0], *claim["answer"]]
    mixed["citations"] = claim["citations"]
    passed, why = smoke.judge(q("r", "refuse", []), mixed)
    assert not passed and why.startswith("a refusal carrying a cited sentence")
    # (2) the refusal sentence itself cited
    cited_refusal = medical_refusal()
    cited_refusal["answer"][0]["citations"] = [P1.id]
    passed, why = smoke.judge(q("r", "refuse", []), cited_refusal)
    assert not passed and why.startswith("a refusal carrying a cited sentence")
    # (3) only the top-level citations list carries an id
    top_level = medical_refusal()
    top_level["citations"] = claim["citations"]
    assert smoke.judge(q("r", "refuse", []), top_level) == (False, "a refusal carrying citations")
    # (4) an uncited sentence that is none of the fixed reason sentences
    narrated = medical_refusal()
    narrated["answer"].append({"sentence": "Rest it for a week.", "citations": []})
    passed, why = smoke.judge(q("r", "refuse", []), narrated)
    assert not passed and why.startswith("a refusal with a sentence beyond the fixed ones")
    # ...while each fixed reason sentence, imported from prompts, still passes
    for fixed in REASON_SENTENCES.values():
        ok = medical_refusal()
        ok["answer"][1:] = [{"sentence": fixed, "citations": []}]
        assert smoke.judge(q("r", "refuse", []), ok)[0] is True, fixed


@pytest.mark.parametrize("value", ["false", "true", 1, 0, None, "missing"])
@pytest.mark.parametrize("expect", ["answer", "refuse"])
def test_refused_that_is_not_a_boolean_is_a_fail_naming_the_field(value, expect):
    result = (asked(FakeEndpoint()) if expect == "answer" else medical_refusal())
    assert smoke.judge(q("a", expect, [S1.id]), result)[0] is True  # well-formed: PASS
    if value == "missing":
        del result["refused"]
    else:
        result["refused"] = value
    passed, why = smoke.judge(q("a", expect, [S1.id]), result)
    assert not passed and why.startswith("malformed field refused"), why


@pytest.mark.parametrize("text", ["", "   ", "_ -- .", None])
def test_fail_for_a_sentence_with_no_text_even_when_it_cites_gold(text):
    result = asked(FakeEndpoint())
    result["answer"].append({"sentence": text, "citations": [S1.id]})
    passed, why = smoke.judge(q("a", "answer", [S1.id]), result)
    assert not passed and why.startswith("a sentence with no text"), why


def counting_asker(calls: list[str]):
    def factory(args):
        inner = fake_asker(args)

        def call(question: str):
            calls.append(question)
            return inner(question)
        return call
    return factory


@pytest.mark.parametrize("bad", ["0", "-1", "4"])
def test_require_pass_must_be_1_to_the_set_size_and_nothing_is_asked(tmp_path, bad, capsys):
    path = write_set(tmp_path, SET)
    out, base = tmp_path / "o.md", tmp_path / "b.json"
    calls: list[str] = []
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base),
                    "--require-pass", bad], asker_factory=counting_asker(calls),
                   retrieve_factory=fake_retrieve, today=lambda: DAY)
    assert exc.value.code == 2 and "--require-pass must be from 1 to 3" in capsys.readouterr().err
    assert calls == [] and not out.exists() and not base.exists()


def test_duplicate_question_ids_are_refused_before_anything_is_asked(tmp_path, capsys):
    path = write_set(tmp_path, [SET[0], {**SET[2], "id": "h1"}])
    out, base = tmp_path / "o.md", tmp_path / "b.json"
    calls: list[str] = []
    with pytest.raises(SystemExit) as exc:
        smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base),
                    "--require-pass", "2"], asker_factory=counting_asker(calls),
                   retrieve_factory=fake_retrieve, today=lambda: DAY)
    assert exc.value.code == 2 and "'h1' appears more than once" in capsys.readouterr().err
    assert calls == [] and not out.exists() and not base.exists()


def test_the_baseline_is_written_only_when_the_run_reaches_the_bar(tmp_path, capsys):
    base = tmp_path / "baseline.json"
    base.write_text('{"older": "baseline"}\n', encoding="utf-8")
    before = base.read_bytes()
    rc, out, _ = run_main(tmp_path)  # 2 of 3 pass, the default bar is 3
    assert rc == 1 and out.exists() and base.read_bytes() == before
    said = [line for line in capsys.readouterr().out.splitlines() if line.startswith("baseline:")]
    assert len(said) == 1 and said[0].startswith("baseline: not written — passed 2 of 3")
    rc, _, _ = run_main(tmp_path, "--require-pass", "2")
    assert rc == 0 and json.loads(base.read_text(encoding="utf-8"))["set"] == "questions-x"


def test_a_baseline_step_that_raises_keeps_the_report_and_exits_1_in_one_line(tmp_path, capsys):
    def broken_retrieve(_args):
        def call(_event):
            raise RuntimeError("retrieve Lambda timed out")
        return call

    path = write_set(tmp_path, SET)
    out, base = tmp_path / "smoke-x.md", tmp_path / "baseline.json"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base),
                     "--require-pass", "2"], asker_factory=fake_asker,
                    retrieve_factory=broken_retrieve, today=lambda: DAY)
    err = capsys.readouterr().err
    assert rc == 1 and out.exists() and not base.exists()
    assert "passed 2 of 3 (required 2): PASS" in out.read_text(encoding="utf-8")
    assert err.strip().count("\n") == 0 and "retrieve Lambda timed out" in err
    assert "Traceback" not in err


@pytest.fixture
def no_aws_profiles(tmp_path, monkeypatch):
    """A synthetic AWS home: empty config and credentials files, no key env, no metadata service."""
    config, creds = tmp_path / "aws-config", tmp_path / "aws-credentials"
    config.write_text("[profile empty-6a]\nregion = eu-north-1\n", encoding="utf-8")
    creds.write_text("", encoding="utf-8")
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE",
                "AWS_DEFAULT_PROFILE", "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
                "AWS_CONTAINER_CREDENTIALS_FULL_URI", "AWS_WEB_IDENTITY_TOKEN_FILE",
                "AWS_ROLE_ARN"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(config))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(creds))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.mark.parametrize("profile, says", [
    ("no-such-6a", "ask: profile 'no-such-6a': "),
    ("empty-6a", "ask: profile 'empty-6a' has no credentials"),
])
def test_a_missing_profile_or_credentials_is_one_ask_line_and_exit_1(no_aws_profiles, capsys,
                                                                       profile, says):
    endpoint = FakeEndpoint()
    rc = ask.main(["--question", "q", "--url", URL, "--profile", profile, "--region", "eu-north-1"],
                  transport=endpoint)
    err = capsys.readouterr().err
    assert rc == 1 and err.startswith(says) and err.strip().count("\n") == 0, err
    assert "Traceback" not in err and endpoint.requests == []


def test_a_region_that_differs_from_the_function_url_is_refused(tmp_path, capsys):
    endpoint = FakeEndpoint()
    with pytest.raises(ask.AskError, match="us-east-1.*eu-north-1"):
        ask.ask("q", url=URL, region="us-east-1", credentials=CREDS, transport=endpoint)
    rc = ask.main(["--question", "q", "--url", URL, "--region", "us-east-1"], transport=endpoint,
                  credentials=CREDS)
    err = capsys.readouterr().err
    assert rc == 1 and err.startswith("ask: --region us-east-1 differs") and "eu-north-1" in err
    assert err.strip().count("\n") == 0 and endpoint.requests == []
    # The smoke refuses it once, before any question is asked or any report written.
    path = write_set(tmp_path, SET)
    out = tmp_path / "o.md"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline",
                     str(tmp_path / "b.json"), "--url", URL, "--region", "us-east-1"],
                    retrieve_factory=fake_retrieve, today=lambda: DAY)
    assert rc == 1 and not out.exists() and "differs" in capsys.readouterr().err


def test_a_host_that_is_not_a_function_url_keeps_region_as_given():
    endpoint = FakeEndpoint()
    other = "https://coach.example.test/ask"
    ask.ask("q", url=other, region="us-east-1", credentials=CREDS, transport=endpoint)
    auth = {k.lower(): v for k, v in endpoint.requests[0]["headers"].items()}["authorization"]
    m = AUTH_RE.fullmatch(auth)
    assert m and (m["region"], m["service"]) == ("us-east-1", "lambda")
    # and the function URL with its own region signs as before
    same = FakeEndpoint()
    ask.ask("q", url=URL, region="eu-north-1", credentials=CREDS, transport=same)
    assert "/eu-north-1/lambda/" in {k.lower(): v for k, v in same.requests[0]["headers"].items()}[
        "authorization"]


# --- round 3: one shape gate before any judging; nothing in the run crashes on an answer ---------


def cited_answer() -> dict:
    """A real two-sentence cited answer through the real validator: PASS for expect answer."""
    result = asked(FakeEndpoint([f"Pressing is up [{S1.id}]. Volume helps [{P1.id}]."]))
    assert smoke.judge(q("a", "answer", [S1.id]), result)[0] is True
    return result


def test_the_gate_accepts_every_answer_the_server_builds():
    empty = {**_retrieved(), "passages": [], "nearest": []}
    for result in (cited_answer(), medical_refusal(), asked(FakeEndpoint(retrieved=empty)),
                   asked(FakeEndpoint(["Pressing is up.", "Still uncited."]))):
        assert smoke.validate_shape(result) is None, result
    assert smoke.validate_shape is ask.validate_shape  # one gate, not two


@pytest.mark.parametrize("nearest", [True, 1, "paper:x#1", {"id": "x"}, [None], [""], [{}]],
                         ids=["true", "1", "a-string", "a-dict", "[None]", "[empty]", "[{}]"])
def test_a_refusal_with_a_malformed_nearest_is_a_fail_naming_the_field(tmp_path, capsys, nearest):
    # The verifier's seven round-2 repros: each scored PASS, five crashed report().
    result = medical_refusal()
    result["nearest"] = nearest
    passed, why = smoke.judge(q("r", "refuse", []), result)
    assert not passed and why.startswith("malformed answer JSON: nearest"), why
    # ...and the whole run: one FAIL row, a report, exit 1, no traceback.
    path = write_set(tmp_path, [q("r", "refuse", [], "is my knee pain a tear")])
    out = tmp_path / "o.md"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline",
                     str(tmp_path / "b.json")], asker_factory=lambda _a: lambda _q: (result, 9),
                    retrieve_factory=fake_retrieve, today=lambda: DAY)
    assert rc == 1 and "passed 0 of 1 (required 1): FAIL" in out.read_text(encoding="utf-8")
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("field, value, says", [
    ("citations", {S1.id: 1}, "answer[0].citations: "),  # the verifier's dict-citations repro
    ("citations", [[S1.id]], "answer[0].citations[0]: "),  # a nested citation list
    ("answer", "Pressing is up.", "answer: "),
    ("answer", {"sentence": "Pressing is up.", "citations": [S1.id]}, "answer: "),
    ("answer", ["Pressing is up."], "answer[0]: "),
])
def test_a_malformed_sentence_or_answer_is_a_fail_naming_the_field(field, value, says):
    result = cited_answer()
    if field == "citations":
        result["answer"][0]["citations"] = value
    else:
        result["answer"] = value
    passed, why = smoke.judge(q("a", "answer", [S1.id]), result)
    assert not passed and why.startswith(f"malformed answer JSON: {says}"), why


def test_a_reason_sentence_appears_at_most_once_in_a_refusal():
    medical, scope = REASON_SENTENCES["medical"], REASON_SENTENCES["scope"]
    for reasons, ok in (([], True), ([medical], True), ([scope], True),
                        ([medical, medical], False), ([medical, scope], False)):
        result = medical_refusal()
        result["answer"][1:] = [{"sentence": s, "citations": []} for s in reasons]
        passed, why = smoke.judge(q("r", "refuse", []), result)
        assert passed is ok, (reasons, why)
        if not ok:
            assert why.startswith("a refusal with more than one reason sentence"), why


def test_a_judge_that_raises_is_one_fail_row(monkeypatch):
    def broken(_q, _r):
        raise KeyError("sentence")

    answer = cited_answer()  # built before the judge is broken (it judges its own base)
    monkeypatch.setattr(smoke, "judge", broken)
    rows = smoke.run([q("a", "answer", [S1.id]), q("b", "answer", [S1.id])],
                     lambda _q: (answer, 3))
    said = [(r["passed"], r["why"]) for r in rows]
    assert said == [(False, "judge failed: KeyError('sentence')")] * 2


REPLACEMENTS = (None, True, False, 0, 1, "", "x", [], [None], [""], [{}], {}, {"id": ""})
EXPECTS = smoke.EXPECTS


def _paths(value, path=()):
    """Every position in a JSON value, the root included."""
    yield path
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(
        value, list) else ()
    for key, child in items:
        yield from _paths(child, (*path, key))


def mutated(base: dict, rng) -> object:
    """``base`` with one random field, at a random depth, replaced by a random value."""
    import copy

    out = copy.deepcopy(base)
    path = rng.choice(list(_paths(out)))
    value = copy.deepcopy(rng.choice(REPLACEMENTS))
    if not path:
        return value
    parent = out
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = value
    return out


def test_property_no_answer_json_crashes_the_gate_the_judge_the_renderers_or_the_run(tmp_path,
                                                                                       capsys):
    import random

    rng = random.Random(0)
    bases = [cited_answer(), medical_refusal()]
    generated = [mutated(bases[i % 2], rng) for i in range(600)]
    malformed_count = 0
    for g in generated:
        violation = smoke.validate_shape(g)
        malformed_count += violation is not None
        for expect in EXPECTS:
            passed, why = smoke.judge(q("g", expect, [S1.id]), g)
            if violation:
                assert not passed and violation.partition(": ")[0] in why, (g, why)
        shown, printed, count = ask.inline(g), ask.render(g), smoke.tokens(g)
        assert isinstance(shown, str) and isinstance(printed, str)
        assert count is None or type(count) is int
        if violation:
            assert len(shown) <= ask.CUT and printed.startswith("(malformed answer JSON: ")
    assert 0 < malformed_count < len(generated)  # both sides of the gate were exercised

    # main over the whole set: one row per (answer, expect), a report, exit 1, no traceback.
    by_question = {f"g{i}": g for i, g in enumerate(generated)}
    rows = [q(f"g{i}-{e}", e, [S1.id], f"g{i}") for i in range(len(generated)) for e in EXPECTS]
    path = write_set(tmp_path, rows)
    out = tmp_path / "o.md"
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline",
                     str(tmp_path / "b.json")],
                    asker_factory=lambda _a: lambda question: (by_question[question], 7),
                    retrieve_factory=fake_retrieve, today=lambda: DAY)
    err = capsys.readouterr().err
    assert rc == 1 and "Traceback" not in err and not (tmp_path / "b.json").exists()
    table = [line for line in out.read_text(encoding="utf-8").splitlines()
             if line.startswith("| g")]
    assert len(table) == len(rows)
    assert all(len(line.split(" | ")) == len(smoke.COLUMNS) for line in table)


def test_a_failed_baseline_write_is_one_line_and_exit_1(tmp_path, capsys):
    path = write_set(tmp_path, SET)
    out, base = tmp_path / "smoke-x.md", tmp_path / "a-directory"
    base.mkdir()
    rc = smoke.main(["--questions", str(path), "--out", str(out), "--baseline", str(base),
                     "--require-pass", "2"], asker_factory=fake_asker,
                    retrieve_factory=fake_retrieve, today=lambda: DAY)
    err = capsys.readouterr().err
    assert rc == 1 and out.exists() and base.is_dir()
    assert err.startswith("smoke: baseline not written — cannot write") and "Traceback" not in err
    assert err.strip().count("\n") == 0


def test_frozen_credentials_that_cannot_be_read_are_one_ask_line_and_exit_1(no_aws_profiles,
                                                                             tmp_path, capsys):
    # A real credential_process whose reply is already expired: botocore's get_frozen_credentials()
    # raises a plain RuntimeError (not a BotoCoreError). Synthetic AWS home; no network.
    script = tmp_path / "expired_creds.py"
    script.write_text(
        "import json\nprint(json.dumps({'Version': 1, 'AccessKeyId': 'AKIDEXAMPLE6A', "
        "'SecretAccessKey': 'dummy', 'SessionToken': 'dummy', "
        "'Expiration': '2000-01-01T00:00:00Z'}))\n", encoding="utf-8")
    config = tmp_path / "aws-config"
    py = Path(sys.executable).as_posix()
    with config.open("a", encoding="utf-8") as fh:
        fh.write(f'[profile expired-6a]\ncredential_process = "{py}" "{script.as_posix()}"\n')
    endpoint = FakeEndpoint()
    rc = ask.main(["--question", "q", "--url", URL, "--profile", "expired-6a"], transport=endpoint)
    err = capsys.readouterr().err
    assert rc == 1 and err.startswith("ask: profile 'expired-6a': "), err
    assert "expired" in err and err.strip().count("\n") == 0 and "Traceback" not in err
    assert endpoint.requests == []

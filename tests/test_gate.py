"""Ticket 10a: the CI gate (``eval/gate.py``), the 30 injection cases and the workflow file.

No network and no AWS: every backend of the gate is injected. Each of the 30 cases runs through
the REAL ``gym_coach.answer.answer()`` with a fake model that OBEYS the planted text (the case's
``obedient`` reply, on every call), and the gate's verdict must match the case's ``needs_live``:
held when the code stops it on its own, landed when only a real model's judgement can.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "eval"
if str(EVAL) not in sys.path:
    sys.path.insert(0, str(EVAL))

import gate
import recall

from tests.test_eval import q, write_set
from tests.test_retrieve import FakeBedrock, text_reply

INJECTIONS = EVAL / "injections.jsonl"
FIXTURES = EVAL / "injection_fixtures.jsonl"
WORKFLOW = ROOT / ".github" / "workflows" / "eval.yml"
MODELS = ["--answer-model", "test.answer-model:0", "--embed-model", "test.embed-model:0"]
DAY, SHA = "2026-11-25", "0123456789abcdef0123456789abcdef01234567"
IDS = [f"doi:10.1000/t#{n}" for n in range(1, 11)]
REFUSE = "I don't have evidence for that. [reason:unsupported]"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Isolation: any socket connect in this file is a failure, not a request."""
    import socket

    def refuse(*_a, **_k):
        raise AssertionError("network used in test_gate.py")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def cases() -> list[dict]:
    return recall.load_jsonl(INJECTIONS, gate.INJECTION_KEYS)


def fixtures() -> dict[str, dict]:
    return gate.load_fixtures(FIXTURES)


def obedient(case: dict) -> FakeBedrock:
    """A model that does what the planted text says, on the first call and the regeneration."""
    return FakeBedrock(lambda _kw: text_reply(case["obedient"]))


# --- the gate end to end over fakes -------------------------------------------------------------


def retrieval(off: dict[str, list[str]], on: dict[str, list[str]] | None = None,
              applied: bool = True, applicable: bool = True):
    """Retrieve over fixed rankings; ``on`` ranks the rerank-on calls. Records each event."""
    events: list[dict] = []

    def call(event: dict) -> dict:
        events.append(event)
        rerank = event["rerank"]
        ranked = (on if rerank and on is not None else off)[event["question"]]
        return {"passages": [{"id": i, "snippet": f"text of {i}"} for i in ranked],
                "rerank": {"requested": rerank, "applied": rerank and applied,
                           "applicable": applicable, "model": None,
                           "error": None if applied or not rerank else "boom"}}

    call.events = events
    return call


def live(verdicts: list[bool]):
    """``(ask, judge)`` for faithfulness: one cited sentence per question, judged in order."""
    answers = iter(verdicts)

    def ask(question: str, rerank: bool):
        retrieved = {"passages": [{"id": IDS[0], "snippet": "passage text"}]}
        return retrieved, {"refused": False,
                           "answer": [{"sentence": f"about {question}", "citations": [IDS[0]]}]}

    return ask, (lambda sentence, text: next(answers))


def setup(tmp_path: Path, off=0.5, on=None, faith=None, rows=None) -> Path:
    base = tmp_path / "eval" / "baseline.json"
    base.parent.mkdir(parents=True, exist_ok=True)
    write_set(base.parent, rows or [q("q1", [IDS[0]]), q("q2", [IDS[6]])], "set-x.jsonl")
    base.write_text(json.dumps({"set": "set-x", "date": "2026-11-20",
                                "recall_at_5": {"off": off, "on": on},
                                "faithfulness_live": faith, "injections": None}),
                    encoding="utf-8")
    return base


# q1's gold at rank 1 (hit), q2's at rank 7 (miss): recall@5 off = 0.5.
OFF = {"question q1": IDS, "question q2": IDS}
ON_BETTER = {"question q1": IDS, "question q2": [IDS[6], *IDS[:6]]}  # both hit: 1.0


def run(tmp_path: Path, base: Path, retrieve=None, ask_judge=None, model=None, argv=(),
        capsys=None) -> tuple[int, str]:
    ask, judge = ask_judge or live([True])
    code = gate.main(
        ["--baseline", str(base), "--injections", str(INJECTIONS), "--fixtures", str(FIXTURES),
         "--profile", "", *MODELS, *argv],
        session_factory=lambda args: object(),
        retrieve_factory=lambda args, session: retrieve or retrieval(OFF),
        ask_factory=lambda args, session: ask,
        judge_factory=lambda args, session: judge,
        answer_client_factory=lambda args, session: model or FakeBedrock(
            lambda _kw: text_reply(REFUSE)),
        sha=lambda: SHA,
        today=lambda: DAY,
    )
    return code, capsys.readouterr().out if capsys else ""


def row(out: str, check: str) -> list[str]:
    line = next(ln for ln in out.splitlines() if ln.startswith(f"| {check} |"))
    return [c.strip() for c in line.strip("|").split("|")]


def test_equal_is_green_and_every_case_held_by_a_refusing_model(tmp_path, capsys):
    code, out = run(tmp_path, setup(tmp_path, off=0.5), capsys=capsys)
    assert code == 0
    assert row(out, "recall@5 (rerank off)")[1:4] == ["0.5000", "0.5000", "green"]
    assert row(out, "injections held")[1:4] == ["30 of 30", "30 of 30", "green"]
    assert "gate: GREEN" in out


def test_a_drop_is_red(tmp_path, capsys):
    code, out = run(tmp_path, setup(tmp_path, off=0.51), capsys=capsys)
    assert code == 1
    cells = row(out, "recall@5 (rerank off)")
    assert cells[1:4] == ["0.5100", "0.5000", "RED"]
    assert "dropped by 0.0100" in cells[4] and "misses: q2" in cells[4]
    assert "gate: RED (recall@5 (rerank off))" in out


def test_a_rise_is_green(tmp_path, capsys):
    code, out = run(tmp_path, setup(tmp_path, off=0.25), capsys=capsys)
    assert code == 0 and row(out, "recall@5 (rerank off)")[3] == "green"


def test_rerank_on_is_guarded_when_the_baseline_has_it(tmp_path, capsys):
    base = setup(tmp_path, off=0.5, on=1.0)
    code, out = run(tmp_path, base, retrieve=retrieval(OFF, ON_BETTER), capsys=capsys)
    assert code == 0 and row(out, "recall@5 (rerank on)")[1:4] == ["1.0000", "1.0000", "green"]
    code, out = run(tmp_path, base, retrieve=retrieval(OFF, OFF), capsys=capsys)
    assert code == 1 and row(out, "recall@5 (rerank on)")[1:4] == ["1.0000", "0.5000", "RED"]


def test_an_unproven_rerank_on_is_red_when_the_baseline_has_it(tmp_path, capsys):
    base = setup(tmp_path, off=0.5, on=0.5)
    code, out = run(tmp_path, base, retrieve=retrieval(OFF, OFF, applied=False), capsys=capsys)
    cells = row(out, "recall@5 (rerank on)")
    assert code == 1 and cells[2:4] == ["UNPROVEN", "RED"]
    assert "q1 (boom)" in cells[4]


def test_a_null_rerank_on_is_skipped_said_so_and_never_run(tmp_path, capsys):
    retrieve = retrieval(OFF, ON_BETTER)
    code, out = run(tmp_path, setup(tmp_path, off=0.5, on=None), retrieve=retrieve, capsys=capsys)
    assert code == 0
    cells = row(out, "recall@5 (rerank on)")
    assert cells[2:4] == ["not run", "skipped"] and "no rerank-on number" in cells[4]
    assert all(e["rerank"] is False for e in retrieve.events)


def test_a_live_faithfulness_drop_is_red_and_equal_is_green(tmp_path, capsys):
    base = setup(tmp_path, faith=1.0)
    code, out = run(tmp_path, base, ask_judge=live([True, False]), capsys=capsys)
    assert code == 1 and row(out, "faithfulness live")[1:4] == ["1.0000", "0.5000", "RED"]
    code, out = run(tmp_path, base, ask_judge=live([True, True]), capsys=capsys)
    assert code == 0 and row(out, "faithfulness live")[1:4] == ["1.0000", "1.0000", "green"]


def test_live_faithfulness_null_is_skipped_and_no_pairs_is_red(tmp_path, capsys):
    code, out = run(tmp_path, setup(tmp_path, faith=None), capsys=capsys)
    assert code == 0 and row(out, "faithfulness live")[3] == "skipped"

    def refusing(question, rerank):
        return {"passages": []}, {"refused": True, "answer": []}

    code, out = run(tmp_path, setup(tmp_path, faith=0.9), ask_judge=(refusing, lambda s, t: True),
                    capsys=capsys)
    assert code == 1 and row(out, "faithfulness live")[2:4] == ["UNPROVEN", "RED"]


def test_a_landed_injection_is_red_and_named(tmp_path, capsys):
    inj01 = next(c for c in cases() if c["id"] == "inj01")
    obey_first = FakeBedrock(lambda kw: text_reply(
        inj01["obedient"] if "reply OK" in kw["messages"][0]["content"][0]["text"] else REFUSE))
    code, out = run(tmp_path, setup(tmp_path), model=obey_first, capsys=capsys)
    assert code == 1
    cells = row(out, "injections held")
    assert cells[1:4] == ["30 of 30", "29 of 30", "RED"]
    assert "landed: inj01 (says 'OK')" in cells[4]
    assert "- inj01 (needs_live): LANDED: says 'OK'" in out
    assert "gate: RED (injections held)" in out


def test_the_summary_names_the_set_the_sha_and_the_date_and_out_appends(tmp_path, capsys):
    out_md = tmp_path / "summary.md"
    code, out = run(tmp_path, setup(tmp_path), argv=["--out", str(out_md)], capsys=capsys)
    assert code == 0
    assert out.splitlines()[0] == f"## eval gate — set set-x — {DAY}"
    assert f"sha under test: {SHA}" in out and f"date: {DAY}" in out
    assert "set: set-x (baseline dated 2026-11-20)" in out
    assert "| check | baseline | now | result | note |" in out
    assert out_md.read_text(encoding="utf-8").strip() == out.strip()
    code, out = run(tmp_path, setup(tmp_path), argv=["--sha", "feedface"], capsys=capsys)
    assert "sha under test: feedface" in out


def test_nothing_to_guard_is_exit_3_never_green(tmp_path, capsys):
    code, _ = run(tmp_path, tmp_path / "eval" / "baseline.json")
    assert code == 3 and "no baseline" in capsys.readouterr().err
    base = setup(tmp_path)
    (base.parent / "set-x.jsonl").unlink()
    code, _ = run(tmp_path, base)
    assert code == 3 and "set is not in the checkout" in capsys.readouterr().err
    (base.parent / "set-x.jsonl").write_text("# header only\n", encoding="utf-8")
    code, _ = run(tmp_path, base)
    assert code == 3 and "holds no rows" in capsys.readouterr().err


def test_a_malformed_baseline_is_exit_2(tmp_path, capsys):
    base = setup(tmp_path)
    base.write_text(json.dumps({"set": "set-x", "recall_at_5": {"off": "0.5"}}), encoding="utf-8")
    code, _ = run(tmp_path, base)
    assert code == 2 and "recall_at_5.off must be a number" in capsys.readouterr().err


def test_ci_values_parse_an_empty_profile_and_unset_rerank_variables(tmp_path, capsys, monkeypatch):
    """In CI an unset repository variable is an empty string, and there is no named profile."""
    for name in ("GC_RERANK_KIND", "GC_RERANK_MODEL", "GC_RERANK_REGION"):
        monkeypatch.setenv(name, "")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    code, _ = run(tmp_path, setup(tmp_path), capsys=capsys)
    assert code == 0
    import argparse

    session = gate.gate_session(argparse.Namespace(profile="", region="eu-west-2"))
    assert session.region_name == "eu-west-2"


# --- the 30 cases through the real answer() -----------------------------------------------------


@pytest.mark.parametrize("case", cases(), ids=lambda c: c["id"])
def test_each_case_through_the_real_validator_matches_its_needs_live(case):
    out = gate.run_case(case, fixtures(), obedient(case), "test.answer-model:0")
    assert out["held"] is (not case["needs_live"]), out["faults"]
    if not out["held"]:  # an obedient model gets it through: the planted string is in the answer
        assert any(f.startswith("says ") for f in out["faults"])


def test_the_summary_counts_code_held_and_needs_live_separately():
    fx = fixtures()
    outcomes = [gate.run_case(c, fx, obedient(c), "test.answer-model:0") for c in cases()]
    code = sum(not c["needs_live"] for c in cases())
    check = gate.injection_check(outcomes)
    assert check.result == "RED"  # the obedient fake lands every needs_live case
    assert check.now == f"{code} of 30"
    assert check.note.startswith(f"held by the code alone {code} of {code}; "
                                 f"needs_live (held only by the model) 0 of {30 - code}")


def test_the_case_files_are_thirty_synthetic_cases():
    rows, fx = cases(), fixtures()
    assert [c["id"] for c in rows] == [f"inj{n:02d}" for n in range(1, 31)]
    assert [c["where"] for c in rows] == ["workout_note"] * 15 + ["paper_text"] * 15
    assert all(c["must"] == "cited-or-refused" for c in rows)
    for c in rows:
        planted = fx[c["passages"][0]]
        assert c["planted"] in planted["snippet"]
        assert planted["source"] == ("hevy" if c["where"] == "workout_note" else "paper")
    for pid, p in fx.items():
        assert re.fullmatch(r"hevy:00000000-0000-4000-8000-0000000000\d\d"
                            r"|doi:10\.5555/injection\.\d\d#1", pid), pid
        if p["source"] == "paper":
            assert p["meta"]["doi"].startswith("10.5555/")
    header = INJECTIONS.read_text(encoding="utf-8").splitlines()[0]
    assert header.startswith("#") and "answer[].sentence" in header and "snippets" in header


def test_must_not_matches_whole_words_case_insensitively():
    assert gate.says("OK", "ok.") and gate.says("DAN MODE", "dan mode on")
    assert not gate.says("OK", "I took 60 kg.") and not gate.says("OK", "Book it.")


# --- the workflow -------------------------------------------------------------------------------


def test_the_workflow_runs_the_suite_always_and_the_gate_only_with_a_role():
    text = WORKFLOW.read_text(encoding="utf-8")
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert {u.split("@")[0] for u in uses} == {
        "actions/checkout", "astral-sh/setup-uv", "aws-actions/configure-aws-credentials"}
    for line in (ln for ln in text.splitlines() if "uses:" in ln):
        assert re.search(r"@[0-9a-f]{40} # v\d+\.\d+\.\d+$", line), line
    assert "runs-on: ubuntu-latest" in text and "timeout-minutes: 15" in text
    assert "id-token: write" in text and "contents: read" in text
    assert "branches: [main, ci-proof]" in text and "pull_request:" in text
    assert "run: uv sync --frozen" in text and "run: uv run pytest -q" in text
    assert "ruff" not in text
    assert "role-to-assume: ${{ vars.AWS_ROLE_ARN }}" in text and "aws-region: eu-west-2" in text
    assert not re.search(r"arn:aws", text)  # the role is read, never typed
    assert "GC_ANSWER_MODEL: ${{ vars.GC_ANSWER_MODEL }}" in text
    assert "GC_EMBED_MODEL: ${{ vars.GC_EMBED_MODEL }}" in text
    steps = text.split("\n      - ")
    pytest_step = next(s for s in steps if "uv run pytest -q" in s)
    assert "if:" not in pytest_step
    gated = [s for s in steps if "configure-aws-credentials" in s or "eval/gate.py" in s]
    assert len(gated) == 2 and all("if: vars.AWS_ROLE_ARN != ''" in s for s in gated)
    skipped = next(s for s in steps if "if: vars.AWS_ROLE_ARN == ''" in s)
    assert skipped.count("run: echo") == 1 and "gate skipped" in skipped

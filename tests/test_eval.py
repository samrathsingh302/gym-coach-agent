"""Ticket 7: the eval harness — recall@5, the faithfulness judge, cost per 1,000 — over fakes.

No network and no AWS client: every script's backend is injected. Model ids are made up.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path
from threading import Barrier

import pytest

EVAL = Path(__file__).resolve().parent.parent / "eval"
sys.path.insert(0, str(EVAL))

import cost
import faithfulness
import gate
import recall

DAY = "2026-11-24"
CHAT, EMBED, RERANK = "test.chat-model:0", "test.embed-model:0", "test.rerank-model:0"


def write_set(tmp_path: Path, rows: list[dict], name: str = "set-x.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("# header comment\n" + "".join(json.dumps(r) + "\n" for r in rows),
                    encoding="utf-8")
    return path


def q(qid: str, gold: list[str], question: str | None = None) -> dict:
    return {"id": qid, "kind": "evidence", "question": question or f"question {qid}",
            "expect": "answer" if gold else "refuse", "gold": gold}


def fake_retrieve(ranked: dict[str, list[str]], applied: bool = False):
    """Retrieve over a fixed ranking per question; records the events it was given."""
    events: list[dict] = []

    def call(event: dict) -> dict:
        events.append(event)
        return {
            "passages": [{"id": i, "snippet": f"text of {i}"} for i in ranked[event["question"]]],
            "rerank": {"requested": event["rerank"], "applied": applied and event["rerank"],
                       "model": None, "error": None},
        }

    call.events = events
    return call


IDS = [f"doi:10.1000/t#{n}" for n in range(1, 11)]  # ranks 1..10


# --- recall -------------------------------------------------------------------------------------


def test_recall_region_defaults_to_stockholm_and_can_be_overridden(monkeypatch):
    monkeypatch.delenv("AWS_REGION", raising=False)
    parser = recall.argparse.ArgumentParser()
    recall.add_aws_args(parser)
    assert parser.parse_args([]).region == "eu-north-1"
    assert parser.parse_args(["--region", "eu-west-2"]).region == "eu-west-2"


def test_questions_20_contract():
    fields = ("id", "kind", "question", "expect", "gold", "note")
    rows = recall.load_jsonl(EVAL / "questions-20.jsonl", fields, recall.gold_fault)
    assert [r["id"] for r in rows] == [f"q{i:02d}" for i in range(1, 21)]
    assert Counter(r["kind"] for r in rows) == {"history": 8, "evidence": 6, "coaching": 6}
    assert [(r["id"], r["kind"]) for r in rows if r["expect"] == "refuse"] == [
        ("q08", "history"), ("q20", "coaching")]
    assert "snatch" in rows[7]["question"].lower()
    assert "prescription" in rows[19]["question"].lower()
    assert not re.search(r"\b(i|me|my|mine)\b", rows[19]["question"], re.I)
    relative = re.compile(
        r"\b(last|latest|recent(?:ly)?|lately|past|previous|next|ago|today|yesterday|tomorrow|"
        r"currently|now|this (?:week|month|year|quarter)|so far|to date)\b", re.I)
    session = re.compile(r"hevy:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
    paper = re.compile(r"doi:10\.\d{4,9}/[^\s#]+#[1-9]\d*")
    for row in rows:
        assert set(row) == set(fields)
        assert row["question"].strip() and row["note"].strip()
        assert not relative.search(row["question"] + " " + row["note"]), row["id"]
        gold = row["gold"]
        if row["expect"] == "refuse":
            assert gold == []
            continue
        assert row["expect"] == "answer" and 1 <= len(gold) <= 5
        assert len(set(gold)) == len(gold)
        assert all(session.fullmatch(g) or paper.fullmatch(g) for g in gold)
        if row["kind"] != "evidence":
            assert any(session.fullmatch(g) for g in gold)
            assert re.search(r"\b20\d{2}\b", row["question"])
        if row["kind"] != "history":
            assert any(paper.fullmatch(g) for g in gold)


def test_recall_one_gold_id_counts_only_the_top_five():
    assert recall.recall_at_k([IDS[0]], IDS, 5) == 1.0
    assert recall.recall_at_k([IDS[4]], IDS, 5) == 1.0  # rank 5 is in
    assert recall.recall_at_k([IDS[5]], IDS, 5) == 0.0  # rank 6 is out
    qs = [q("a", [IDS[4]], "qa"), q("b", [IDS[5]], "qb")]
    run = recall.evaluate(qs, fake_retrieve({"qa": IDS, "qb": IDS}), 5, rerank=False)
    assert [r["recall"] for r in run.rows] == [1.0, 0.0]
    assert run.mean == 0.5


def test_recall_two_gold_ids_is_the_fraction_found_then_averaged():
    assert recall.recall_at_k([IDS[1], IDS[6]], IDS, 5) == 0.5
    qs = [q("a", [IDS[0]], "qa"), q("b", [IDS[1], IDS[6]], "qb")]
    run = recall.evaluate(qs, fake_retrieve({"qa": IDS, "qb": IDS}), 5, rerank=False)
    assert run.mean == pytest.approx(0.75)
    assert not run.single_gold


def test_hit_at_5_note_only_when_every_question_has_one_gold_id():
    single = recall.evaluate([q("a", [IDS[0]], "qa")], fake_retrieve({"qa": IDS}), 5, False)
    lines = recall.report("s", single, None, "cmd", DAY)
    assert any("recall@5 = hit@5" in line for line in lines)
    double = recall.evaluate([q("a", [IDS[0], IDS[1]], "qa")], fake_retrieve({"qa": IDS}), 5,
                             False)
    assert not any("hit@5" in line for line in recall.report("s", double, None, "cmd", DAY))


def test_misses_list_each_missing_gold_id_and_skip_questions_without_gold():
    qs = [q("a", [IDS[0], IDS[8]], "qa"), q("b", [IDS[2]], "qb"), q("r", [], "qr")]
    retrieve = fake_retrieve({"qa": IDS, "qb": IDS})
    run = recall.evaluate(qs, retrieve, 5, False)
    lines = recall.report("s", run, None, "cmd", DAY)
    assert [e["question"] for e in retrieve.events] == ["qa", "qb"]  # "r" never asked
    assert "recall@5 (set s, n=2, rerank off) = 0.75" in lines
    assert "skipped (no gold ids, not scored): r" in lines
    assert "misses (rerank off): 1 of 2" in lines
    miss = [line for line in lines if line.startswith("- a:")]
    assert len(miss) == 1 and IDS[8] in miss[0] and "recall 0.50" in miss[0]
    assert not any(line.startswith("- b:") for line in lines)


def test_retrieve_is_asked_as_a_user_request_with_no_kind():
    retrieve = fake_retrieve({"qa": IDS})
    recall.evaluate([q("a", [IDS[0]], "qa")], retrieve, 5, rerank=True)
    assert retrieve.events == [{"question": "qa", "rerank": True}]


def test_compare_rerank_on_line_is_unproven_until_the_rerank_is_applied(tmp_path, capsys):
    path = write_set(tmp_path, [q("a", [IDS[0]], "qa"), q("b", [IDS[6]], "qb")])
    ranked = {"qa": IDS, "qb": IDS}
    argv = ["--set", str(path), "--k", "5", "--compare-rerank"]
    assert recall.main(argv, lambda a: fake_retrieve(ranked), lambda: DAY) == 0
    out = capsys.readouterr().out
    assert "recall@5 (set set-x, n=2, rerank off) = 0.50" in out
    assert ("recall@5 (set set-x, n=2, rerank on) = UNPROVEN (rerank: not applied on 2 of 2)"
            in out)
    assert "misses (rerank on)" not in out
    assert recall.main(argv, lambda a: fake_retrieve(ranked, applied=True), lambda: DAY) == 0
    assert "recall@5 (set set-x, n=2, rerank on) = 0.50" in capsys.readouterr().out


def test_report_carries_command_and_date_and_out_appends(tmp_path, capsys):
    path = write_set(tmp_path, [q("a", [IDS[0]], "qa")])
    out = tmp_path / "results" / "recall.md"
    argv = ["--set", str(path), "--k", "5", "--out", str(out)]
    for _ in range(2):
        assert recall.main(argv, lambda a: fake_retrieve({"qa": IDS}), lambda: DAY) == 0
    printed = capsys.readouterr().out
    assert f"date: {DAY}" in printed
    assert "command: `uv run python eval/recall.py --set " in printed
    assert out.read_text(encoding="utf-8").count("recall@5 (set set-x, n=1, rerank off) = 1.00") == 2


def test_remote_recall_invokes_the_deployed_retrieve_function():
    class FakeLambda:
        def __init__(self):
            self.calls = []

        def invoke(self, **kw):
            self.calls.append(kw)
            return {"Payload": io.BytesIO(json.dumps({"passages": [{"id": "x"}]}).encode())}

    lam = FakeLambda()
    session = type("S", (), {"client": lambda self, name: lam})()
    result = recall.remote_retrieve(session, "fn-retrieve")({"question": "qa", "rerank": False})
    assert result == {"passages": [{"id": "x"}]}
    assert lam.calls[0]["FunctionName"] == "fn-retrieve"
    assert json.loads(lam.calls[0]["Payload"]) == {"question": "qa", "rerank": False}


# --- an empty set is refused by every script, before any client exists -------------------------


def _never(*_a, **_k):
    raise AssertionError("no backend may be built for an empty set")


@pytest.mark.parametrize("script, argv", [
    ("recall", ["--set", str(EVAL / "questions.jsonl"), "--k", "5"]),
    ("labels", ["--labels", str(EVAL / "labels.jsonl"), "--judge-model", CHAT]),
    ("live", ["--live", "--set", str(EVAL / "questions.jsonl"), "--judge-model", CHAT]),
    ("cost", ["--n", "100", "--set", str(EVAL / "questions.jsonl")]),
])
def test_an_empty_set_is_refused_with_exit_3_and_one_line(script, argv, capsys):
    if script == "recall":
        code = recall.main(argv, _never, _never)
    elif script == "cost":
        code = cost.main(argv, _never, _never)
    else:
        code = faithfulness.main(argv, _never, _never, _never, _never, _never)
    assert code == recall.EXIT_EMPTY
    captured = capsys.readouterr()
    assert captured.out == ""
    assert len(captured.err.strip().splitlines()) == 1 and "no rows" in captured.err


def test_the_shipped_sets_hold_only_a_header_comment():
    for name in ("questions.jsonl", "labels.jsonl"):
        lines = (EVAL / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1 and lines[0].startswith("#")


# --- the judge ----------------------------------------------------------------------------------


def verdict_reply(supported, tokens=(400, 20)) -> dict:
    content = [] if supported is None else [{"toolUse": {
        "toolUseId": "t", "name": faithfulness.JUDGE_TOOL_NAME, "input": {"supported": supported}}}]
    content.append({"text": "checked"})
    return {"output": {"message": {"role": "assistant", "content": content}},
            "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1]}}


class FakeBedrock:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def converse(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


def test_the_judge_reads_a_strict_tool_verdict_and_counts_tokens():
    client = FakeBedrock([verdict_reply(True), verdict_reply(False), verdict_reply(None)])
    judge = faithfulness.Judge(client, CHAT)
    assert judge("Squats went up.", "<b>squat</b> 100x5") is True
    assert judge("s", "p") is False
    assert judge("s", "p") is None  # no tool call: no verdict
    call = client.calls[0]
    assert call["modelId"] == CHAT
    assert call["toolConfig"] == {"tools": [faithfulness.JUDGE_TOOL]}
    assert "toolChoice" not in call["toolConfig"]
    assert call["system"] == [{"text": faithfulness.JUDGE_SYSTEM}]
    text = call["messages"][0]["content"][0]["text"]
    assert "&lt;b&gt;squat&lt;/b&gt; 100x5" in text and "<sentence>Squats went up.</sentence>" in text
    assert judge.usage == {"input_tokens": 1200, "output_tokens": 60, "calls": 3}


def test_agreement_is_the_fraction_equal_to_his_label_with_the_confusion_counts():
    labels = [{"supported": s} for s in (True, True, False, False, True)]
    verdicts = [True, False, False, True, None]
    r = faithfulness.agreement(labels, verdicts)
    assert r == {"n": 5, "agree": 2, "agreement": 0.4,
                 "tp": 1, "tn": 1, "fp": 1, "fn": 1, "no_verdict": 1}


def test_labels_mode_judges_the_whole_chunk_and_lists_disagreements(tmp_path, capsys):
    whole = "A" * 600 + " the supporting fact"
    rows = [
        {"id": "l1", "question_id": "q1", "sentence": "s1", "chunk_id": "c1", "supported": True},
        {"id": "l2", "question_id": "q1", "sentence": "s2", "chunk_id": "c2", "supported": False},
    ]
    path = write_set(tmp_path, rows, "labels-x.jsonl")
    seen: list[tuple[str, str]] = []

    def judge_factory(args, session):
        def judge(sentence, passage):
            seen.append((sentence, passage))
            return True
        judge.usage = {"input_tokens": 5, "output_tokens": 1, "calls": 2}
        return judge

    code = faithfulness.main(
        ["--labels", str(path), "--judge-model", CHAT], lambda a: None, judge_factory, _never,
        lambda a, s: {"c1": whole, "c2": "other"}, lambda: DAY)
    assert code == 0
    assert seen == [("s1", whole), ("s2", "other")]
    out = capsys.readouterr().out
    assert "judge agreement (labels labels-x, n=2) = 0.50 (1 of 2 equal to his label)" in out
    assert "| judge supported | 1 | 1 |" in out
    assert "- l2 (c2): his false, judge true: s2" in out
    assert f"date: {DAY}" in out and "eval/faithfulness.py --labels" in out


def test_live_pairs_take_every_cited_pair_of_an_answer_with_the_whole_chunk_text():
    whole = "W" * 900
    answer = {"refused": False, "answer": [
        {"sentence": "One.", "citations": ["c1", "c2"]},
        {"sentence": "Two.", "citations": ["c2"]},
    ], "citations": [{"id": "c1", "snippet": whole[:280]}]}
    pairs = faithfulness.live_pairs("q1", answer, {"c1": whole, "c2": "short"})
    assert [(p["sentence"], p["chunk_id"]) for p in pairs] == [
        ("One.", "c1"), ("One.", "c2"), ("Two.", "c2")]
    assert pairs[0]["text"] == whole and len(pairs[0]["text"]) == 900
    refused = {"refused": True, "answer": [{"sentence": "I don't have evidence for that.",
                                            "citations": []}]}
    assert faithfulness.live_pairs("q2", refused, {}) == []


def test_live_mode_prints_the_supported_fraction_and_the_unsupported_sentences(tmp_path, capsys):
    path = write_set(tmp_path, [q("q1", ["c1"], "Q one"), q("q2", [], "Q two")])
    answers = {
        "Q one": ({"passages": [{"id": "c1", "snippet": "whole c1"},
                                {"id": "c2", "snippet": "whole c2"}]},
                  {"refused": False, "answer": [
                      {"sentence": "Good.", "citations": ["c1"]},
                      {"sentence": "Bad.", "citations": ["c2"]},
                      {"sentence": "Unsure.", "citations": ["c1"]}]}),
        "Q two": ({"passages": []}, {"refused": True, "answer": []}),
    }
    asked: list[tuple[str, bool]] = []

    def ask_factory(args, session):
        def ask(question, rerank=False):
            asked.append((question, rerank))
            return answers[question]
        return ask

    verdict = {"Good.": True, "Bad.": False, "Unsure.": None}

    def judge_factory(args, session):
        def judge(sentence, passage):
            assert passage.startswith("whole ")
            return verdict[sentence]
        judge.usage = {"input_tokens": 0, "output_tokens": 0, "calls": 3}
        return judge

    code = faithfulness.main(["--live", "--set", str(path), "--judge-model", CHAT],
                             lambda a: None, judge_factory, ask_factory, _never, lambda: DAY)
    assert code == 0
    assert asked == [("Q one", False), ("Q two", False)]
    out = capsys.readouterr().out
    assert ("faithfulness live (set set-x, n=2, pairs=3) = 0.33 "
            "(1 of 3 sentence-citation pairs supported)") in out
    assert "refused (not judged): q2" in out
    assert "- q1 [c2] (unsupported): Bad." in out
    assert "- q1 [c1] (no verdict): Unsure." in out


def test_live_mode_with_every_answer_refused_prints_no_number(tmp_path, capsys):
    path = write_set(tmp_path, [q("q1", [], "Q")])

    def ask_factory(args, session):
        return lambda question, rerank=False: ({"passages": []}, {"refused": True, "answer": []})

    code = faithfulness.main(["--live", "--set", str(path), "--judge-model", CHAT],
                             lambda a: None, lambda a, s: _never, ask_factory, _never, lambda: DAY)
    assert code == recall.EXIT_EMPTY
    captured = capsys.readouterr()
    assert captured.out == "" and "no number is printed" in captured.err


# --- cost ---------------------------------------------------------------------------------------


def prices(**over) -> dict:
    base = {
        CHAT: {"input_per_1k": 0.001, "output_per_1k": 0.002},
        "embed": {"model_id": EMBED, "per_1k_tokens": 0.0001},
        "rerank": {"model_id": RERANK, "per_1k_queries": 2.0},
        "source_url": "https://example.com/pricing",
        "read_on": DAY,
        "usd_to_gbp": 0.8,
        "rate_source": "a named rate",
    }
    base.update(over)
    return base


USAGES = [
    {"input_tokens": 1000, "output_tokens": 200, "plan_input_tokens": 300,
     "plan_output_tokens": 50, "plan_tokens": 350, "embed_tokens": 10, "rerank_calls": 1,
     "model_ids": [CHAT, EMBED, RERANK]},
    {"input_tokens": 2000, "output_tokens": 100, "plan_input_tokens": 300,
     "plan_output_tokens": 50, "plan_tokens": 350, "embed_tokens": 10, "rerank_calls": 0,
     "model_ids": [EMBED, CHAT]},
]


def test_cost_prices_every_stage_including_planner_embed_and_rerank():
    r = cost.price(cost.tally(USAGES), cost.validate_prices(prices()), 2)
    usd = {row["stage"]: row["usd"] for row in r["rows"]}
    assert usd == pytest.approx({
        "answer input": 0.003, "answer output": 0.0006,
        "plan input": 0.0006, "plan output": 0.0002,
        "embed": 0.000002, "rerank": 0.002,
    })
    assert r["usd"] == pytest.approx(0.006402)
    assert r["per_1000_usd"] == pytest.approx(3.201)
    assert r["per_1000_gbp"] == pytest.approx(2.5608)
    assert r["tokens"] == 4020


def test_cost_refuses_a_model_id_with_no_price():
    usage = [{**USAGES[0], "model_ids": [CHAT, EMBED, "other.model:0"]}]
    with pytest.raises(cost.PriceError, match="other.model:0"):
        cost.price(cost.tally(usage), prices(), 1)


def test_cost_main_cycles_the_set_and_prints_the_line(tmp_path, capsys):
    path = write_set(tmp_path, [q("a", [], "qa"), q("b", [], "qb")])
    price_file = tmp_path / "prices.json"
    price_file.write_text(json.dumps(prices()), encoding="utf-8")
    asked: list[str] = []

    def ask_factory(args):
        def ask(question, rerank=False):
            asked.append(question)
            return {}, {"usage": USAGES[len(asked) % 2 == 0]}
        return ask

    argv = ["--n", "4", "--set", str(path), "--prices", str(price_file)]
    assert cost.main(argv, ask_factory, lambda: DAY) == 0
    assert asked == ["qa", "qb", "qa", "qb"]
    out = capsys.readouterr().out
    assert "cost per 1,000 answers = £2.56 (USD 3.20) from 4 questions, 8040 tokens" in out
    assert "| rerank | test.rerank-model:0 | 2 queries |" in out
    assert "prices: https://example.com/pricing (read 2026-11-24)" in out


def test_the_shipped_prices_file_matches_the_schema():
    shipped = cost.load_prices(EVAL / "prices.json")
    chat = [k for k in shipped if k not in cost.RESERVED]
    assert chat and all(shipped[m]["input_per_1k"] > 0 for m in chat)
    assert shipped["source_url"].startswith("https://")
    assert shipped["embed"]["per_1k_tokens"] > 0 and shipped["usd_to_gbp"] > 0


def test_the_shipped_prices_cost_the_deployed_listwise_rerank_at_the_answer_models_rates():
    shipped = cost.load_prices(EVAL / "prices.json")
    model = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
    usage = {"plan_input_tokens": 1000, "plan_output_tokens": 100, "embed_tokens": 10,
             "rerank_calls": 1, "model_ids": [shipped["embed"]["model_id"], model]}
    r = cost.price(cost.tally([usage]), shipped, 1)
    assert r["usd"] == pytest.approx(0.00110 + 0.00055 + 0.00000021)  # nothing per rerank call


def test_stockholm_regional_prices():
    shipped = cost.load_prices(EVAL / "prices.json")
    model = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"
    assert "eu.anthropic.claude-haiku-5-5" not in shipped
    assert shipped[model]["region"] == shipped["embed"]["region"] == "eu-north-1"
    assert shipped[model]["input_per_1k"] == pytest.approx(1.10 / 1000)
    assert shipped[model]["output_per_1k"] == pytest.approx(5.50 / 1000)
    assert shipped["embed"]["per_1k_tokens"] == 0.000021
    assert shipped["read_on"] == "2026-12-31"
    assert shipped["usd_to_gbp"] == round(0.83300 / 1.0585, 5)


def test_cost_parallel_usage_keeps_cycled_question_order():
    questions = [q(str(i), [], str(i)) for i in range(4)]
    barrier = Barrier(4, timeout=5)

    def ask(question, rerank):
        assert rerank
        return {}, {"usage": {"input_tokens": int(question)}}

    def parallel(question, rerank):
        barrier.wait()
        return ask(question, rerank)

    serial = cost.run(questions, ask, 8, True, workers=1)
    assert serial == [{"input_tokens": i} for i in range(4)] * 2
    assert cost.run(questions, parallel, 8, True, workers=4) == serial


def test_cost_parallel_failure_propagates_without_a_price(tmp_path, capsys):
    path = write_set(tmp_path, [q(str(i), []) for i in range(8)])
    out = tmp_path / "price.md"
    barrier = Barrier(8, timeout=5)

    def ask(question, rerank):
        barrier.wait()
        if question == "question 3":
            raise RuntimeError("question 3 failed")
        return {}, {"usage": {}}

    with pytest.raises(RuntimeError, match="question 3 failed"):
        cost.main(["--set", str(path), "--n", "8", "--workers", "8", "--out", str(out)],
                  lambda _: ask, lambda: DAY)
    assert not out.exists() and capsys.readouterr().out == ""


def test_cost_stops_scheduling_on_failure():
    calls = []

    def broken(question, rerank):
        calls.append(question)
        raise RuntimeError("service unavailable")

    with pytest.raises(RuntimeError, match="service unavailable"):
        cost.run([q("a", [])], broken, 100, False, workers=4)
    assert 1 <= len(calls) <= 4


@pytest.mark.parametrize("bad", ["-1", "0", "9"])
def test_cost_rejects_invalid_workers(tmp_path, bad):
    path = write_set(tmp_path, [q("a", [])])
    with pytest.raises(SystemExit) as exc:
        cost.main(["--set", str(path), "--workers", bad], _never, _never)
    assert exc.value.code == 2


@pytest.mark.parametrize("broken, fault", [
    ({"usd_to_gbp": 0}, "usd_to_gbp"),
    ({"read_on": "24/11/2026"}, "read_on"),
    ({"source_url": "memory"}, "source_url"),
    ({"embed": {"per_1k_tokens": 0.1}}, "embed.model_id"),
    ({CHAT: {"input_per_1k": "0.1", "output_per_1k": 0.2}}, "input_per_1k"),
    ({"rerank": {"model_id": RERANK, "per_1k_queries": -1}}, "per_1k_queries"),
])
def test_a_malformed_prices_file_is_refused_naming_the_fault(broken, fault):
    with pytest.raises(cost.PriceError, match=fault):
        cost.validate_prices(prices(**broken))


# --- ticket 9a: rerank applicable / applied, a typed gold, the rerank price ---------------------


def staged_retrieve(off: dict[str, list[str]], on: dict[str, list[str]], info: dict[str, dict]):
    """Retrieve with its own ranking per question for rerank off and on, and the ``rerank`` record
    the real retrieve would return for each question when rerank is on."""
    events: list[dict] = []

    def call(event: dict) -> dict:
        events.append(event)
        question, rerank = event["question"], event["rerank"]
        ranked = (on if rerank else off)[question]
        record = {"requested": rerank, "applicable": True, "applied": False, "kind": None,
                  "model": None, "error": None}
        if rerank:
            record.update(info[question])
        return {"passages": [{"id": i} for i in ranked], "rerank": record}

    call.events = events
    return call


def test_compare_rerank_mixing_applied_and_not_applicable_prints_a_real_on_number(
        tmp_path, capsys):
    # "a": evidence, reranked — gold at dense rank 7 (a miss off) moved to rank 1 on.
    # "h": a history plan, not applicable — its rerank-on result (rigged here to miss) must be
    # scored by its OFF ranking, so it counts the same in both lines.
    path = write_set(tmp_path, [q("a", [IDS[6]], "qa"), q("h", [IDS[0]], "qh"), q("r", [], "qr")])
    off = {"qa": IDS, "qh": IDS}
    on = {"qa": [IDS[6]] + IDS[:6], "qh": IDS[5:]}
    info = {"qa": {"applied": True, "kind": "bedrock", "model": RERANK},
            "qh": {"applicable": False, "error": None}}
    retrieve = staged_retrieve(off, on, info)
    argv = ["--set", str(path), "--k", "5", "--compare-rerank"]
    assert recall.main(argv, lambda a: retrieve, lambda: DAY) == 0
    out = capsys.readouterr().out
    assert "recall@5 (set set-x, n=2, rerank off) = 0.50" in out
    assert ("recall@5 (set set-x, n=2, rerank on) = 1.00 "
            "(rerank applied on 1 of 2, not applicable on 1)") in out
    assert "UNPROVEN" not in out
    assert "misses (rerank on): 0 of 2" in out
    assert [(e["question"], e["rerank"]) for e in retrieve.events] == [
        ("qa", False), ("qh", False), ("qa", True), ("qh", True)]  # "r" (no gold) never asked


def test_compare_rerank_an_applicable_question_not_applied_is_unproven_with_its_error(
        tmp_path, capsys):
    path = write_set(tmp_path, [q("a", [IDS[0]], "qa"), q("b", [IDS[1]], "qb"),
                                q("h", [IDS[2]], "qh")])
    ranked = {"qa": IDS, "qb": IDS, "qh": IDS}
    info = {"qa": {"applied": True, "kind": "bedrock", "model": RERANK},
            "qb": {"applied": False, "error": "ThrottlingException: Rate exceeded"},
            "qh": {"applicable": False}}
    argv = ["--set", str(path), "--k", "5", "--compare-rerank"]
    assert recall.main(argv, lambda a: staged_retrieve(ranked, ranked, info), lambda: DAY) == 0
    out = capsys.readouterr().out
    assert "recall@5 (set set-x, n=3, rerank off) = 1.00" in out
    assert "recall@5 (set set-x, n=3, rerank on) = UNPROVEN (rerank: not applied on 1 of 3)" in out
    assert ("rerank not applied where applicable: b (ThrottlingException: Rate exceeded)"
            in out)
    assert "misses (rerank on)" not in out


@pytest.mark.parametrize("gold", ["doi:10.1000/t#1", [1], ["doi:10.1000/t#1", ""], None])
def test_a_gold_that_is_not_a_list_of_strings_is_refused_with_its_line(gold, tmp_path, capsys):
    path = write_set(tmp_path, [q("a", [IDS[0]], "qa"),
                                {"id": "b", "kind": "evidence", "question": "qb", "gold": gold}])
    code = recall.main(["--set", str(path), "--k", "5"], _never, _never)
    assert code == recall.EXIT_CONFIG
    captured = capsys.readouterr()
    assert captured.out == ""
    assert f"{path}:3: gold must be a list of chunk id strings" in captured.err  # line 1 = header


def test_cost_refuses_rerank_calls_priced_at_a_model_the_usage_did_not_use():
    # The usage reranked with another model: refused by that model's name, never Cohere's
    # (or any) rate by default.
    other = [{**USAGES[0], "model_ids": [CHAT, EMBED, "other.rerank-model:0"]}]
    with pytest.raises(cost.PriceError, match="other.rerank-model:0"):
        cost.price(cost.tally(other), cost.validate_prices(prices()), 1)
    # The usage made rerank calls but reports no rerank model: refused naming the priced one.
    unnamed = [{**USAGES[0], "model_ids": [CHAT, EMBED]}]
    with pytest.raises(cost.PriceError, match=f"priced rerank model {RERANK} \\(bedrock\\)"):
        cost.price(cost.tally(unnamed), cost.validate_prices(prices()), 1)
    # An explicit bedrock kind prices the calls per query as the default does.
    bedrock = prices(rerank={"model_id": RERANK, "per_1k_queries": 2.0, "kind": "bedrock"})
    r = cost.price(cost.tally(USAGES), cost.validate_prices(bedrock), 2)
    assert {row["stage"]: row["usd"] for row in r["rows"]}["rerank"] == pytest.approx(0.002)
    assert r["notes"] == []


def test_cost_listwise_rerank_prices_its_calls_at_zero_with_a_note(tmp_path, capsys):
    # The listwise route's tokens already sit in the plan rows (retrieve adds them there);
    # answer._usage still counts rerank_calls = 1, which must cost nothing.
    listwise = prices(rerank={"model_id": CHAT, "kind": "listwise", "per_1k_queries": 2.0})
    usages = [{**USAGES[0], "model_ids": [CHAT, EMBED]}, {**USAGES[1], "model_ids": [EMBED, CHAT]}]
    r = cost.price(cost.tally(usages), cost.validate_prices(listwise), 2)
    rows = {row["stage"]: row for row in r["rows"]}
    assert rows["rerank"]["units"] == 1 and rows["rerank"]["usd"] == 0.0
    assert rows["plan input"]["usd"] == pytest.approx(0.0006)  # at the chat model's rate
    assert r["usd"] == pytest.approx(0.006402 - 0.002)  # the bedrock total less its rerank row
    path = write_set(tmp_path, [q("a", [], "qa")])
    price_file = tmp_path / "prices.json"
    price_file.write_text(json.dumps(listwise), encoding="utf-8")
    argv = ["--n", "1", "--set", str(path), "--prices", str(price_file), "--rerank"]
    assert cost.main(argv, lambda a: lambda question, rerank=False: ({}, {"usage": usages[0]}),
                     lambda: DAY) == 0
    out = capsys.readouterr().out
    assert f"| rerank | {CHAT} | 1 queries | 0.000000 |" in out
    assert (f"note: rerank is listwise on {CHAT}: its tokens are in the plan input/output rows "
            "at that model's rates, so its calls are priced at 0 per query") in out


@pytest.mark.parametrize("rerank, fault", [
    ({"model_id": RERANK, "kind": "listwise"}, "must be a priced chat model for the listwise"),
    ({"model_id": RERANK, "per_1k_queries": 2.0, "kind": "cohere"}, "rerank.kind must be one of"),
    ({"model_id": RERANK, "kind": "bedrock"}, "rerank.per_1k_queries"),
    ({"model_id": CHAT, "kind": "listwise", "per_1k_queries": -1}, "rerank.per_1k_queries"),
])
def test_a_malformed_rerank_price_entry_is_refused_naming_the_fault(rerank, fault):
    with pytest.raises(cost.PriceError, match=fault):
        cost.validate_prices(prices(rerank=rerank))


@pytest.mark.parametrize("make", [recall.boto_session, gate.gate_session])
def test_the_eval_clients_wait_out_throttling(make, monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    client = make(argparse.Namespace(profile="", region="eu-north-1")).client("bedrock-runtime")
    assert client.meta.config.retries["mode"] == "adaptive"
    assert client.meta.config.retries["total_max_attempts"] == 10
    assert client.meta.region_name == "eu-north-1"

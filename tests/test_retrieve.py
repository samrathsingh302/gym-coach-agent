"""Ticket 5: the query plan and the three retrieval paths over fakes (no network).

The fakes here are shared by test_history, test_answer and test_api. Model ids are made up.
"""

from __future__ import annotations

import io
import json
from datetime import UTC, date, datetime, timedelta

import pytest

from gym_coach.models import Chunk, epoch_days
from gym_coach.prompts import PLAN_TOOL_NAME
from gym_coach.retrieve import Deps, coaching_order, london_today, retrieve

TODAY = date(2026, 11, 24)
BUCKET = "test-data"
EMBED = "test.embed-model:0"
PLANNER = "test.answer-model:0"
MIN_SIM = 0.35


def session(n: int, day: date, exercises: list[str]) -> Chunk:
    hevy_id = f"00000000-0000-0000-0000-{n:012d}"
    iso = day.isoformat()
    return Chunk(
        id=f"hevy:{hevy_id}",
        source="hevy",
        text=f"{iso} · Session {n}\n" + "\n".join(f"{e}: 60×8" for e in exercises),
        meta={
            "date": iso,
            "date_epoch_days": epoch_days(iso),
            "title": f"Session {n}",
            "exercises": exercises,
            "best": {},
        },
    )


def paper(n: int, text: str = "Volume and hypertrophy.") -> Chunk:
    return Chunk(
        id=f"doi:10.1000/test.{n}#1",
        source="paper",
        text=text,
        meta={"doi": f"10.1000/test.{n}", "row": f"A{n}", "section": "Results", "title": "T"},
    )


def twelve_week_sessions() -> list[Chunk]:
    """37 sessions inside the last 12 weeks (every 2 days back from yesterday), plus 5 older."""
    recent = [
        session(i, TODAY - timedelta(days=1 + 2 * i),
                ["incline bench press dumbbell" if i % 2 else "lat pulldown cable"])
        for i in range(37)
    ]
    old = [session(100 + i, TODAY - timedelta(days=120 + i), ["incline bench press dumbbell"])
           for i in range(5)]
    return recent + old


def jsonl(chunks: list[Chunk]) -> bytes:
    return "".join(
        json.dumps({"id": c.id, "source": c.source, "text": c.text, "meta": c.meta}) + "\n"
        for c in chunks
    ).encode()


def tool_reply(tool_input: dict, tokens: tuple[int, int] = (120, 30)) -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": [
            {"toolUse": {"toolUseId": "t1", "name": PLAN_TOOL_NAME, "input": tool_input}}
        ]}},
        "stopReason": "tool_use",
        "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1],
                  "totalTokens": sum(tokens)},
    }


def text_reply(text: str, tokens: tuple[int, int] = (900, 80)) -> dict:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": tokens[0], "outputTokens": tokens[1],
                  "totalTokens": sum(tokens)},
    }


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.etags: dict[str, str] = {}
        self.gets: list[str] = []
        self.puts: list[dict] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        return {"ETag": self.etags[Key]}

    def get_object(self, Bucket: str, Key: str) -> dict:
        self.gets.append(Key)
        return {"Body": io.BytesIO(self.objects[Key]), "ETag": self.etags[Key]}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> dict:
        self.puts.append({"Bucket": Bucket, "Key": Key, "Body": Body})
        self.objects[Key] = Body
        return {}


class FakeBedrock:
    """``converse`` replies from a script (a list, or a function of the request); ``invoke_model``
    returns a fixed embedding with a token count."""

    def __init__(self, replies=None, embed_tokens: int = 7) -> None:
        self.replies = replies if replies is not None else []
        self.converse_calls: list[dict] = []
        self.embed_calls: list[dict] = []
        self.embed_tokens = embed_tokens

    def converse(self, **kwargs) -> dict:
        self.converse_calls.append(kwargs)
        if callable(self.replies):
            return self.replies(kwargs)
        return self.replies.pop(0)

    def invoke_model(self, modelId: str, body: str, contentType: str, accept: str) -> dict:
        self.embed_calls.append({"modelId": modelId, **json.loads(body)})
        out = {"embedding": [0.1] * 4, "inputTextTokenCount": self.embed_tokens}
        return {"body": io.BytesIO(json.dumps(out).encode())}


class FakeIndex:
    """Ranked ``(Chunk, score)`` hits, filtered by the S3 Vectors ``$eq``/``$gte``/``$and``
    filters retrieve sends."""

    def __init__(self, hits: list[tuple[Chunk, float]]) -> None:
        self.hits = hits
        self.calls: list[dict] = []

    @staticmethod
    def _match(chunk: Chunk, flt: dict) -> bool:
        if "$and" in flt:
            return all(FakeIndex._match(chunk, f) for f in flt["$and"])
        md = chunk.to_vector_metadata()
        for key, cond in flt.items():
            if "$eq" in cond and md.get(key) != cond["$eq"]:
                return False
            if "$gte" in cond and not md.get(key, -1) >= cond["$gte"]:
                return False
        return True

    def query(self, vector, top_k, filter=None):
        self.calls.append({"top_k": top_k, "filter": filter})
        return [(c, s) for c, s in self.hits if not filter or self._match(c, filter)][:top_k]


def make_deps(sessions=None, hits=None, replies=None) -> Deps:
    from gym_coach import history

    history._CACHE.clear()
    s3 = FakeS3()
    s3.objects["chunks/hevy.jsonl"] = jsonl(sessions if sessions is not None else [])
    s3.etags["chunks/hevy.jsonl"] = '"etag-1"'
    return Deps(
        s3=s3, bucket=BUCKET, bedrock=FakeBedrock(replies), embed_model=EMBED,
        plan_model=PLANNER, index=FakeIndex(hits or []), min_similarity=MIN_SIM,
        today=lambda: TODAY,
    )


PAPER_HITS = [(paper(i), s) for i, s in enumerate([0.81, 0.72, 0.64, 0.41, 0.36, 0.30, 0.12])]


# --- the query plan ---------------------------------------------------------------------------

def test_the_plan_resolves_last_12_weeks_and_an_exercise_against_london_today():
    deps = make_deps(twelve_week_sessions(), replies=[tool_reply({
        "kind": "history", "exercise": "incline press", "last_n": 12, "last_unit": "weeks",
        "query": "incline press progress"})])
    out = retrieve({"question": "What did my incline press do over the last 12 weeks?"}, deps)
    assert out["plan"] == {"kind": "history", "since": "2026-09-01", "until": "2026-11-24",
                           "exercise": "incline press", "query": "incline press progress"}
    (call,) = deps.bedrock.converse_calls
    assert call["modelId"] == PLANNER
    assert "2026-11-24" in call["system"][0]["text"]
    assert call["toolConfig"]["tools"][0]["toolSpec"]["name"] == PLAN_TOOL_NAME
    assert "toolChoice" not in call["toolConfig"]  # no forcing (plan clause f)
    assert out["usage"]["plan_input_tokens"] == 120 and out["usage"]["plan_output_tokens"] == 30


def test_a_planner_reply_without_the_tool_falls_back_to_coaching_on_the_question():
    deps = make_deps([], hits=PAPER_HITS, replies=[text_reply("I think this is evidence.")])
    out = retrieve({"question": "Does volume matter?"}, deps)
    assert out["plan"]["kind"] == "coaching"
    assert out["plan"]["query"] == "Does volume matter?"


def test_explicit_kind_skips_the_planner_and_explicit_dates_win():
    deps = make_deps(twelve_week_sessions())
    out = retrieve({"question": "q", "kind": "history", "since": "2026-11-01",
                    "exercise": "incline"}, deps)
    assert deps.bedrock.converse_calls == []
    assert out["plan"]["since"] == "2026-11-01" and out["plan"]["until"] == "2026-11-24"
    assert all(p["meta"]["date"] >= "2026-11-01" for p in out["passages"])
    with pytest.raises(ValueError, match="kind must be one of"):
        retrieve({"question": "q", "kind": "gossip"}, deps)
    with pytest.raises(ValueError, match="question is required"):
        retrieve({"question": " "}, deps)


def test_london_today_follows_british_summer_time():
    # 2026: BST from 29/03 01:00 UTC to 25/10 01:00 UTC.
    assert london_today(datetime(2026, 7, 1, 23, 30, tzinfo=UTC)) == date(2026, 7, 2)
    assert london_today(datetime(2026, 12, 1, 23, 30, tzinfo=UTC)) == date(2026, 12, 1)
    assert london_today(datetime(2026, 3, 29, 0, 59, tzinfo=UTC)) == date(2026, 3, 29)
    assert london_today(datetime(2026, 3, 28, 23, 30, tzinfo=UTC)) == date(2026, 3, 28)
    assert london_today(datetime(2026, 10, 24, 23, 30, tzinfo=UTC)) == date(2026, 10, 25)
    assert london_today(datetime(2026, 10, 25, 23, 30, tzinfo=UTC)) == date(2026, 10, 25)


# --- history ----------------------------------------------------------------------------------

def test_history_returns_every_session_in_range_newest_first_without_embedding():
    deps = make_deps(twelve_week_sessions())
    out = retrieve({"question": "q", "kind": "history", "since": "2026-09-01"}, deps)
    assert len(out["passages"]) == 37
    dates = [p["meta"]["date"] for p in out["passages"]]
    assert dates == sorted(dates, reverse=True)
    assert deps.bedrock.embed_calls == [] and deps.index.calls == []
    assert all(p["score"] is None and p["source"] == "hevy" for p in out["passages"])
    assert out["passages"][0]["label"] == "2026-11-23 · Session 0 · 00000000-0000-0000-0000-000000000000"


def test_history_with_neither_dates_nor_exercise_is_dense_over_the_last_year_of_sessions():
    old = session(900, TODAY - timedelta(days=400), ["squat"])
    recent = session(901, TODAY - timedelta(days=10), ["squat"])
    deps = make_deps([], hits=[(old, 0.9), (recent, 0.8), (paper(1), 0.95)])
    out = retrieve({"question": "how is my squat", "kind": "history"}, deps)
    floor = epoch_days("2026-11-24") - 365
    assert deps.index.calls[0]["filter"] == {
        "$and": [{"source": {"$eq": "hevy"}}, {"date_epoch_days": {"$gte": floor}}]}
    assert [p["id"] for p in out["passages"]] == [recent.id]
    assert out["usage"]["embed_tokens"] == 7 and out["usage"]["model_ids"] == [EMBED]


# --- evidence ---------------------------------------------------------------------------------

def test_evidence_drops_passages_under_the_threshold():
    deps = make_deps([], hits=PAPER_HITS)
    out = retrieve({"question": "q", "kind": "evidence"}, deps)
    assert deps.index.calls[0]["filter"] == {"source": {"$eq": "paper"}}
    assert [p["score"] for p in out["passages"]] == [0.81, 0.72, 0.64, 0.41, 0.36]
    assert all(p["score"] >= MIN_SIM for p in out["passages"])


def test_evidence_with_nothing_over_the_threshold_returns_no_passages():
    deps = make_deps([], hits=[(paper(1), 0.2), (paper(2), 0.1)])
    out = retrieve({"question": "q", "kind": "evidence"}, deps)
    assert out["passages"] == []


# --- nearest (round 2) ------------------------------------------------------------------------

BELOW = [(paper(i), s) for i, s in enumerate([0.31, 0.27, 0.22, 0.18, 0.05])]


def test_evidence_under_the_threshold_returns_the_top_below_hits_as_nearest_from_one_query():
    deps = make_deps([], hits=BELOW)
    out = retrieve({"question": "Do cold plunges help growth?", "kind": "evidence"}, deps)
    assert out["passages"] == []
    assert [(n["id"], n["score"]) for n in out["nearest"]] == [
        (paper(0).id, 0.31), (paper(1).id, 0.27), (paper(2).id, 0.22)]
    assert out["nearest"][0] == {"id": paper(0).id, "label": paper(0).label(), "source": "paper",
                                 "snippet": paper(0).text, "score": 0.31}
    assert len(deps.index.calls) == 1 and len(deps.bedrock.embed_calls) == 1  # no second query
    json.dumps(out)


def test_coaching_with_no_sessions_and_no_paper_over_the_threshold_returns_nearest_papers():
    deps = make_deps(twelve_week_sessions(), hits=BELOW)
    out = retrieve({"question": "q", "kind": "coaching", "exercise": "zercher squat"}, deps)
    assert out["passages"] == []
    assert [n["id"] for n in out["nearest"]] == [paper(0).id, paper(1).id, paper(2).id]
    assert len(deps.index.calls) == 1


def test_a_history_filter_that_selects_nothing_returns_dense_nearest_sessions():
    sessions = twelve_week_sessions()
    never = "Show my zercher squat over the last 12 weeks"
    old = session(500, TODAY - timedelta(days=800), ["front squat barbell"])
    hits = [(paper(1), 0.9), (old, 0.52), (sessions[0], 0.44), (sessions[1], 0.41),
            (sessions[2], 0.40)]
    deps = make_deps(sessions, hits=hits)
    out = retrieve({"question": never, "kind": "history", "since": "2026-09-01",
                    "exercise": "zercher squat"}, deps)
    assert out["passages"] == []
    (call,) = deps.index.calls
    assert call["filter"] == {"source": {"$eq": "hevy"}}  # sessions only, no date floor
    assert [n["id"] for n in out["nearest"]] == [old.id, sessions[0].id, sessions[1].id]
    assert all(n["source"] == "hevy" for n in out["nearest"])
    assert deps.bedrock.embed_calls[0]["inputText"] == never  # the question itself
    assert out["usage"]["embed_tokens"] == 7 and out["usage"]["model_ids"] == [EMBED]


def test_nearest_is_empty_whenever_passages_exist():
    deps = make_deps([], hits=PAPER_HITS)
    assert retrieve({"question": "q", "kind": "evidence"}, deps)["nearest"] == []
    deps = make_deps(twelve_week_sessions(), hits=PAPER_HITS)
    out = retrieve({"question": "q", "kind": "history", "exercise": "incline"}, deps)
    assert out["passages"] and out["nearest"] == []
    assert deps.index.calls == []  # a filter that selected something makes no dense query
    out = retrieve({"question": "q", "kind": "coaching", "exercise": "incline"}, deps)
    assert out["passages"] and out["nearest"] == []
    deps = make_deps(twelve_week_sessions(), hits=BELOW)  # sessions, no paper over the threshold
    out = retrieve({"question": "q", "kind": "coaching", "exercise": "incline"}, deps)
    assert out["passages"] and out["nearest"] == []


def test_nearest_is_empty_when_nothing_came_back():
    deps = make_deps([], hits=[])
    assert retrieve({"question": "q", "kind": "evidence"}, deps)["nearest"] == []
    out = retrieve({"question": "q", "kind": "history", "exercise": "zercher"}, deps)
    assert out["passages"] == [] and out["nearest"] == []


# --- coaching ---------------------------------------------------------------------------------

def test_coaching_keeps_at_least_two_papers_in_the_first_five_sessions_first():
    deps = make_deps(twelve_week_sessions(), hits=PAPER_HITS)
    out = retrieve({"question": "q", "kind": "coaching", "exercise": "incline"}, deps)
    first5 = [p["source"] for p in out["passages"][:5]]
    assert first5 == ["hevy", "hevy", "hevy", "paper", "paper"]
    assert len(out["passages"]) == 20
    assert all(p["score"] is None or p["score"] >= MIN_SIM for p in out["passages"])


def test_coaching_order_caps_sessions_and_makes_room_for_papers():
    s = [{"id": f"s{i}", "source": "hevy"} for i in range(10)]
    p = [{"id": f"p{i}", "source": "paper"} for i in range(4)]
    assert [x["id"] for x in coaching_order(s, p, 20)][:5] == ["s0", "s1", "s2", "p0", "p1"]
    assert [x["id"] for x in coaching_order(s, p[:1], 20)][:5] == ["s0", "s1", "s2", "p0", "s3"]
    assert [x["id"] for x in coaching_order(s[:1], p, 20)][:5] == ["s0", "p0", "p1", "p2", "p3"]
    assert [x["id"] for x in coaching_order(s, [], 20)][:5] == ["s0", "s1", "s2", "s3", "s4"]
    assert len(coaching_order(s, p, 6)) == 6


# --- the envelope -----------------------------------------------------------------------------

def test_rerank_is_recorded_as_requested_but_not_applied_and_usage_sums_both_stages():
    deps = make_deps(twelve_week_sessions(), hits=PAPER_HITS,
                     replies=[tool_reply({"kind": "coaching", "query": "volume"})])
    out = retrieve({"question": "How much volume should I do?", "rerank": True}, deps)
    assert out["rerank"] == {"requested": True, "applied": False, "model": None, "error": None}
    assert out["usage"] == {"embed_tokens": 7, "plan_input_tokens": 120,
                            "plan_output_tokens": 30, "model_ids": [PLANNER, EMBED]}
    json.dumps(out)  # the Lambda payload must serialise

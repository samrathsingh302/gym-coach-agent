"""Ticket 5: the deterministic history store — load with an ETag cache, select by range and lift."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest

from gym_coach import history
from gym_coach.chunk import sessions as chunk_sessions
from gym_coach.models import normalise_exercise
from tests.test_retrieve import BUCKET, TODAY, FakeS3, jsonl, session, twelve_week_sessions

FX = Path(__file__).parent / "fixtures"


def _s3(chunks) -> FakeS3:
    history._CACHE.clear()
    s3 = FakeS3()
    s3.objects["chunks/hevy.jsonl"] = jsonl(chunks)
    s3.etags["chunks/hevy.jsonl"] = '"v1"'
    return s3


def test_a_12_week_range_over_37_sessions_returns_all_37_newest_first():
    picked = history.select(twelve_week_sessions(), since="2026-09-01", until="2026-11-24")
    assert len(picked) == 37
    days = [c.meta["date_epoch_days"] for c in picked]
    assert days == sorted(days, reverse=True)
    assert {c.id for c in picked}.isdisjoint({f"hevy:00000000-0000-0000-0000-{n:012d}"
                                              for n in range(100, 105)})


def test_the_selection_is_capped_at_40():
    many = [session(i, TODAY - timedelta(days=i), ["squat"]) for i in range(45)]
    picked = history.select(many, since="2026-01-01")
    assert len(picked) == 40
    assert picked[0].meta["date"] == "2026-11-24" and picked[-1].meta["date"] == "2026-10-16"


def test_range_bounds_are_inclusive_and_either_may_be_open():
    s = [session(i, TODAY - timedelta(days=i), ["squat"]) for i in range(10)]
    assert [c.meta["date"] for c in history.select(s, "2026-11-20", "2026-11-22")] == [
        "2026-11-22", "2026-11-21", "2026-11-20"]
    assert len(history.select(s, until="2026-11-16")) == 2
    assert len(history.select(s)) == 10


def test_incline_matches_incline_bench_press_dumbbell_in_the_real_sample():
    chunks, _ = chunk_sessions(FX / "sample-workouts.csv", FX / "sample-sets.csv")
    picked = history.select(chunks, exercise="incline")
    assert picked
    assert all(any("incline" in e for e in c.meta["exercises"]) for c in picked)
    assert any("incline bench press dumbbell" in c.meta["exercises"] for c in picked)
    narrow = history.select(chunks, exercise="Incline Bench Press (Dumbbell)")
    assert narrow and all("incline bench press dumbbell" in c.meta["exercises"] for c in narrow)
    assert len(narrow) < len(chunks)
    assert history.select(chunks, exercise="zercher squat") == []


MATCHES = [
    ("pullup", "Pull Up"),
    ("pull-ups", "Pull Up"),
    ("Pull Ups", "Pull Up (Weighted)"),
    ("pull up", "Ring Pullups"),
    ("pull-ups", "Ring Pullups"),
    ("barbell squat", "Squat (Barbell)"),
    ("squats", "Squat (Barbell)"),
    ("incline press", "Incline Bench Press (Dumbbell)"),
    ("incline dumbbell presses", "Incline Bench Press (Dumbbell)"),
    ("machine lat pull downs", "Lat Pulldown (Machine)"),
    ("skull crushers", "Skullcrusher (Barbell)"),
    ("bicep curl", "Biceps Curl (Cable)"),
    ("hamstring curl", "Nordic Hamstrings Curls"),
    ("chest fly", "Seated Chest Flys (Cable)"),
    ("chest flies", "Chest Fly (Machine)"),
    ("lateral raise", "Super Rom Lateral Raises"),
    ("cable crunches", "Cable Crunch"),
]
MISSES = [
    ("zercher squat", "Squat (Barbell)"),  # a word in no lift name is never dropped
    ("my squat", "Squat (Barbell)"),
    ("dumbbell squat", "Squat (Barbell)"),
    ("pull up", "Lat Pulldown (Machine)"),
    ("pull up", "Push Up"),
    ("press", "Preacher Curl (Barbell)"),
    ("row", "Narrow Push Up"),  # whole words, not a substring
    ("bench presses", "Bench Dip"),
    ("chest press", "Chest Fly (Machine)"),
]


@pytest.mark.parametrize(("asked", "logged"), MATCHES)
def test_a_lift_is_found_by_its_words(asked, logged):
    s = [session(1, TODAY, ["zottman curl", normalise_exercise(logged)])]
    assert history.select(s, exercise=asked) == s


@pytest.mark.parametrize(("asked", "logged"), MISSES)
def test_a_different_lift_is_not_found(asked, logged):
    assert history.select([session(1, TODAY, [normalise_exercise(logged)])], exercise=asked) == []


def test_the_words_must_all_be_in_one_lift_never_across_two_of_a_session():
    s = [session(1, TODAY, ["incline shrug", "chest press machine", "squat barbell"])]
    assert history.select(s, exercise="incline press") == []
    assert history.select(s, exercise="barbell press") == []
    assert history.select(s, exercise="shrug chest") == []


def test_chosen_lifts_select_by_exact_name_and_replace_the_word_match():
    curl, wrist = "preacher curl barbell", "behind the back bicep wrist curl barbell"
    a, b, c = (session(i, TODAY - timedelta(days=i), names)
               for i, names in enumerate([[curl], [wrist], ["squat barbell", curl]]))
    s = [a, b, c]
    assert history.select(s, exercise="barbell bicep curl") == [b]  # what words alone get wrong
    assert history.select(s, exercise="barbell bicep curl", lifts=[]) == []
    assert history.select(s, lifts=[curl]) == [a, c]
    assert history.select(s, lifts=[wrist, "squat barbell"]) == [b, c]  # either lift
    assert history.select(s, lifts=["curl"]) == [] == history.select(s, lifts=["Preacher Curl"])
    assert history.select(s, until=(TODAY - timedelta(days=1)).isoformat(), lifts=[curl]) == [c]
    assert history.lift_names(s) == [wrist, curl, "squat barbell"]


def test_load_sessions_reads_the_jsonl_once_per_etag():
    chunks = twelve_week_sessions()
    s3 = _s3(chunks)
    first = history.load_sessions(BUCKET, s3)
    assert [c.id for c in first] == [c.id for c in chunks] and first[0].meta == chunks[0].meta
    history.load_sessions(BUCKET, s3)
    assert s3.gets == ["chunks/hevy.jsonl"]  # warm: HeadObject only
    s3.objects["chunks/hevy.jsonl"] = jsonl(chunks[:3])
    s3.etags["chunks/hevy.jsonl"] = '"v2"'
    assert len(history.load_sessions(BUCKET, s3)) == 3
    assert s3.gets == ["chunks/hevy.jsonl", "chunks/hevy.jsonl"]

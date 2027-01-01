"""The gate's recall is asked as of the baseline's day, whatever the day it runs."""

from __future__ import annotations

import argparse
from datetime import date
from types import SimpleNamespace

import pytest

from tests.test_gate import gate


@pytest.mark.parametrize("base, day", [
    ({"date": "2026-12-31"}, date(2026, 12, 31)), ({}, None), ({"date": None}, None),
    ({"date": "soon"}, None), ({"date": 20261231}, None)])
def test_the_baseline_names_the_day_or_the_real_day_stands(base, day):
    assert gate.baseline_day(base) == day


@pytest.mark.parametrize("as_of", [date(2026, 12, 31), None])
def test_retrieve_is_told_the_baselines_day(monkeypatch, as_of):
    real = date(2030, 1, 1)
    deps = SimpleNamespace(today=lambda: real)
    monkeypatch.setattr(gate.recall, "local_deps", lambda args, session: deps)
    monkeypatch.setattr("gym_coach.retrieve.retrieve", lambda event, d: d.today())
    ask = gate.make_retrieve(argparse.Namespace(as_of=as_of), object())
    assert ask({"question": "q"}) == (as_of or real)

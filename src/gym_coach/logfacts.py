"""Records and dates of the logged lifts, worked out in code over EVERY matching session.

The model used to find a record by reading up to 40 long passages, and misread them. ``build``
does that reading instead, from the stored session text: ``parse_sets`` undoes ``chunk._set_text``
and ``parse_session`` the lift lines of ``chunk.sessions``, so nothing is ingested again.

Warm-up sets, and sets of 0 reps, never make a record. An assisted lift's weight is assistance: the
least is best and there is no e1RM. A body-weight set has no weight.

An entry is ``{date, id, ...}``; ``cite_only`` empties the id of a session the model is not shown,
so every id left in the facts is a passage id. ``add_tied_days`` completes an answer that names
some of the days a heaviest weight was reached and leaves others out.
"""

from __future__ import annotations

import math
import re
from collections.abc import Collection
from datetime import date
from itertools import zip_longest
from typing import Any

from gym_coach.chunk import _fmt, _is_assisted
from gym_coach.models import Chunk, e1rm, normalise_exercise

# Tied days past this many (the oldest one apart) are given as dates alone: each id costs passage
# and answer tokens.
MAX_TIED_IDS = 12
MAX_RISES = 12

_SET_RE = re.compile(
    r"(?P<weight>bw|[0-9.e+-]+)×(?P<reps>–|-?\d+)(?:@(?P<rpe>[0-9.e+-]+))?(?: \((?P<type>[^()]+)\))?"
)


def parse_sets(text: str) -> list[dict[str, Any]] | None:
    """The sets of ``60×8@9, 20×12 (warmup)``, or None when any part is not a set.
    ``bw`` is weight None (the text does not tell a logged 0 from no weight)."""
    sets = []
    for part in text.split(", "):
        m = _SET_RE.fullmatch(part)
        if m is None:
            return None
        try:
            sets.append({
                "weight": None if m["weight"] == "bw" else float(m["weight"]),
                "reps": None if m["reps"] == "–" else int(m["reps"]),
                "rpe": None if m["rpe"] is None else float(m["rpe"]),
                "set_type": m["type"] or "normal",
            })
        except ValueError:
            return None
    return sets


def parse_session(chunk: Chunk) -> dict[str, tuple[str, list[dict[str, Any]]]] | None:
    """``{normalised name: (name as logged, sets)}``, or None when a lift's line is not found.

    The lifts are the last lines of the text, in ``meta.exercises`` order, so they are read from
    the end: a title that looks like a lift line is never taken for one."""
    found: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    wanted = list(chunk.meta.get("exercises", []))
    for line in reversed(chunk.text.split("\n")):
        if not wanted:
            break
        name, colon, rest = line.rpartition(": ")
        if colon and normalise_exercise(name) == wanted[-1]:
            sets = parse_sets(rest)
            if sets is not None:
                found[wanted.pop()] = (name, sets)
    return None if wanted else found


def _entry(session: Chunk, **more: Any) -> dict[str, Any]:
    return {"date": session.meta["date"], "id": session.id, **more}


def _set(s: dict[str, Any]) -> dict[str, Any]:
    return {"weight_kg": s["weight"], "reps": s["reps"]}


def _lift(name: str, logged: list[tuple[Chunk, list[dict[str, Any]]]]) -> dict[str, Any]:
    """The facts of one lift; ``logged`` is newest first."""
    assisted = _is_assisted(name)
    sign = -1 if assisted else 1

    def rank(s: dict[str, Any]) -> tuple[float, int]:
        return sign * (s["weight"] or 0), s["reps"] or 0

    work = [(c, [s for s in sets if s["set_type"] != "warmup" and s["reps"] != 0])
            for c, sets in logged]
    tops = [(c, max(sets, key=rank)) for c, sets in work if sets]
    best = max((rank(s)[0] for _, s in tops), default=0)
    heaviest = [_entry(c, **_set(s)) for c, s in tops if rank(s)[0] == best]
    if not assisted and not best:
        heaviest = []  # body weight only
    for e in heaviest[MAX_TIED_IDS - 1 : -1]:
        e["id"] = None

    by_day: dict[str, tuple[Chunk, dict[str, Any]]] = {}
    for c, s in reversed(tops):
        day = c.meta["date"]
        if (assisted or s["weight"]) and (day not in by_day or rank(s) > rank(by_day[day][1])):
            by_day[day] = (c, s)
    rises: list[dict[str, Any]] = []
    reached = None
    for c, s in by_day.values():
        if reached is None or rank(s)[0] > reached:
            reached = rank(s)[0]
            rises.append(_entry(c, **_set(s)))

    def record(score: Any, key: str) -> dict[str, Any] | None:
        """The highest ``score`` in a set: the newest session that reached it, the other days."""
        scored = [(score(s), rank(s)[0], c, s) for c, sets in work for s in sets if score(s)]
        if not scored:
            return None
        top = max(value for value, *_ in scored)
        ties = [t for t in scored if t[0] == top]
        _, _, c, s = max(ties, key=lambda t: (t[2].meta["date"], t[1]))
        also = sorted({t[2].meta["date"] for t in ties} - {c.meta["date"]}, reverse=True)
        return _entry(c, **{**_set(s), key: top, "also_on": also})

    # Two sessions on the last day: the one with the heavier set.
    last_day = [t for t in work if t[0].meta["date"] == work[0][0].meta["date"]]
    last, last_sets = max(last_day, key=lambda t: max(map(rank, t[1]), default=(-math.inf, 0)))
    return {
        "assisted": assisted,
        "sessions": len(logged),
        "first": _entry(logged[-1][0]),
        "last": _entry(last, top_set=_set(max(last_sets, key=rank)) if last_sets else None),
        "heaviest": heaviest,
        "rises": rises[-MAX_RISES:],
        "earlier_rises": max(len(rises) - MAX_RISES, 0),
        "best_e1rm": None if assisted else record(
            lambda s: e1rm(s["weight"], s["reps"]), "e1rm_kg"),
        "most_reps": record(lambda s: s["reps"], "reps"),
    }


def build(
    sessions: list[Chunk], names: Collection[str], since: str | None = None,
    until: str | None = None,
) -> dict[str, Any] | None:
    """The facts of ``names`` (normalised) over ``sessions``, EVERY match in ``[since, until]``,
    newest first; None with no session. The lift logged most comes first. A lift with a session
    whose text cannot be read is left out: a record over part of the log would be a wrong one."""
    if not sessions:
        return None
    parsed = {s.id: parse_session(s) for s in sessions} if names else {}
    lifts = []
    searched: dict[str, Any] = {"since": since, "until": until, "lifts": [], "absent": []}
    for name in sorted(names):
        holding = [s for s in sessions if name in s.meta.get("exercises", [])]
        if not holding:
            searched["absent"].append(name)
            continue
        if any(parsed[s.id] is None for s in holding):
            searched["lifts"].append(name)
            continue
        searched["lifts"].append(parsed[holding[0].id][name][0])
        logged = [(s, parsed[s.id][name][1]) for s in holding]
        lifts.append({"lift": parsed[holding[0].id][name][0], **_lift(name, logged)})
    lifts.sort(key=lambda f: -f["sessions"])
    return {"sessions": len(sessions), "first": _entry(sessions[-1]), "last": _entry(sessions[0]),
            "lifts": lifts, "searched": searched}


def _entries(facts: dict[str, Any]) -> list[dict[str, Any]]:
    """Every entry, the ones most asked for first, taking the lifts in turn."""
    if not facts["lifts"]:
        return [facts["last"], facts["first"]]
    per_lift = [
        [f["last"], *f["heaviest"][:1], f["best_e1rm"], f["most_reps"], f["first"],
         *f["heaviest"][1:], *f["rises"][::-1]]
        for f in facts["lifts"]
    ]
    return [e for turn in zip_longest(*per_lift) for e in turn if e]


def session_ids(facts: dict[str, Any]) -> list[str]:
    """The sessions the facts name, the ones most asked for first."""
    return list(dict.fromkeys(e["id"] for e in _entries(facts) if e["id"]))


def cite_only(facts: dict[str, Any], shown: Collection[str]) -> None:
    """Empty every id that is not in ``shown`` (its date stays)."""
    for e in [*_entries(facts), facts["first"], facts["last"]]:
        if e["id"] not in shown:
            e["id"] = None


def _on(e: dict[str, Any]) -> str:
    return f"{e['date']} [{e['id']}]" if e["id"] else e["date"]


def _set_words(s: dict[str, Any], assisted: bool) -> str:
    if s["weight_kg"] is None:
        weight = "body weight"
    else:
        weight = f"{_fmt(s['weight_kg'])} kg{' of assistance' if assisted else ''}"
    return f"{weight} × {s['reps']}" if s["reps"] is not None else f"{weight}, reps not logged"


def _record_words(e: dict[str, Any], assisted: bool) -> str:
    also = f"; the same on {', '.join(e['also_on'])}" if e["also_on"] else ""
    return f"{_set_words(e, assisted)} on {_on(e)}{also}"


def _by_reps(entries: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """The entries by reps, most reps first."""
    groups: dict[int | None, list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(e["reps"], []).append(e)
    return [groups[reps] for reps in sorted(groups, key=lambda r: -(r or 0))]


def as_text(facts: dict[str, Any]) -> str:
    """The facts as plain lines for the prompt (not escaped: the caller does that)."""
    searched = facts["searched"]
    lines = [
        f"Searched: every session from {searched['since'] or 'the start of the log'} to "
        f"{searched['until'] or 'today'}, both days included, with "
        + (f"any of: {', '.join(searched['lifts'])}" if searched["lifts"] else "any lift")
        + ". First, last and every record below are within these days.",
        f"Sessions matching the question: {facts['sessions']}",
    ]
    if facts["shown"] < facts["sessions"]:
        lines[1] += f", of which only {facts['shown']} are among the passages"
    if searched["absent"]:
        lines.append(f"No session in these days: {', '.join(searched['absent'])}")
    if not facts["lifts"]:
        lines.append(f"First: {_on(facts['first'])}. Last: {_on(facts['last'])}")
    for f in facts["lifts"]:
        assisted = f["assisted"]
        top = f["last"]["top_set"]
        lines += [
            "",
            f"Lift: {f['lift']}",
            f"- Sessions with this lift: {f['sessions']}, the first on {_on(f['first'])}",
            f"- Last session: {_on(f['last'])}, "
            + (f"{'hardest' if assisted else 'heaviest'} set {_set_words(top, assisted)}"
               if top else "warm-up sets only"),
        ]
        if f["heaviest"]:
            days = len({e["date"] for e in f["heaviest"]})
            top_kg = f["heaviest"][0]["weight_kg"]
            what = "Least assistance" if assisted else "Heaviest weight"
            weight = "none (body weight)" if top_kg is None else f"{_fmt(top_kg)} kg"
            lines.append(f"- {what}: {weight}, on {days} day{'s' if days > 1 else ''}:")
            by_reps = _by_reps(f["heaviest"])
            if len(by_reps) == 1:
                lines.append(f"  - {_set_words(f['heaviest'][0], assisted)} on "
                             + ", ".join(map(_on, f["heaviest"])))
            else:
                # Every day together first: listed by reps alone, the model told the best and stopped.
                lines.append(f"  - all {days} days: {', '.join(map(_on, f['heaviest']))}")
                lines += [f"  - of these, {_set_words(same[0], assisted)} on "
                          + ", ".join(e["date"] for e in same) for same in by_reps]
        elif not assisted:
            lines.append("- Heaviest weight: none logged, body weight only")
        if f["rises"]:
            lines.append(
                "- Only for a question about when an assistance was first reached, the first day "
                "at each new least assistance:" if assisted else
                "- Only for a question about when a weight was first reached, the first day at each "
                "new heaviest weight (for N kg or more, the first line here with N kg or more):")
            if f["earlier_rises"]:
                n, kg = f["earlier_rises"], f["rises"][0]["weight_kg"]
                lines.append(f"  - {n} earlier rise{'s' if n > 1 else ''}, all "
                             f"{'over' if assisted else 'under'} {_fmt(kg or 0)} kg, "
                             f"{'are' if n > 1 else 'is'} left out")
            lines += [f"  - first day at {_fmt(e['weight_kg'] or 0)} kg or "
                      f"{'less' if assisted else 'more'}: {_on(e)}, with {_set_words(e, assisted)}"
                      for e in f["rises"]]
        if f["best_e1rm"]:
            lines.append(f"- Best estimated 1RM (Epley): {_fmt(f['best_e1rm']['e1rm_kg'])} kg, "
                         f"from {_record_words(f['best_e1rm'], assisted)}")
        if f["most_reps"]:
            lines.append("- Most reps in a set: "
                         f"{f['most_reps']['reps']}, from {_record_words(f['most_reps'], assisted)}")
    return "\n".join(lines)


_ORDINAL = r"(?:st|nd|rd|th)?\b"
_JOIN = r"(?:,? and |, ?| ?& )"


def _names_day(text: str, day: str) -> bool:
    """``day`` is written in ``text``: 2026-03-05, 5/3/2026, 5 March 2026 or March 5, 2026. The
    year may be left out, and days may share a month ("3, 5 and 12 March")."""
    d = date.fromisoformat(day)
    month = f"(?:{d:%B}|{d:%b}|Sept)" if d.month == 9 else f"(?:{d:%B}|{d:%b})"
    this = rf"0?{d.day}{_ORDINAL}"
    others = rf"\d{{1,2}}{_ORDINAL}"
    not_other_year = rf"(?!\.?,? (?!{d.year})\d{{4}})"
    return re.search(
        rf"(?<!\d){day}(?!\d)"
        rf"|(?<!\d)0?{d.day}[/.]0?{d.month}[/.](?:{d.year}|{d.year % 100:02})(?!\d)"
        rf"|(?<![\d/.-])(?<![×x] ){this}(?:{_JOIN}{others})*(?: of)? {month}\b{not_other_year}"
        rf"|\b{month}\.? (?:{others}{_JOIN})*{this}{not_other_year}",
        text, re.IGNORECASE) is not None


def _listed(days: list[str]) -> str:
    return " and ".join(filter(None, [", ".join(days[:-1]), days[-1]]))


def _gives_weight(text: str, weight_kg: float | None) -> bool:
    said = r"body ?weight|no assistance|(?<![\d.])0 ?kg" if weight_kg is None else (
        rf"(?<![\d.]){re.escape(_fmt(weight_kg))}(?:\.0+)? ?(?:kg|kilo|[×x])")
    return re.search(said, text, re.IGNORECASE) is not None


def add_tied_days(
    facts: dict[str, Any], sentences: list[dict[str, Any]], shown: Collection[str]
) -> list[dict[str, Any]]:
    """``sentences`` plus one, for each lift whose heaviest weight is given with two or more of its
    days but not all, that names the days left out. A sentence that gives the weight and cites two
    or more of its days without writing them ("on multiple dates") counts too. The added sentence
    follows the last one with one of those days and cites their sessions. A day whose session is
    not in ``shown`` is said to be so; when none of them is shown, the days the answer names are
    cited, and with none of those, nothing is added."""
    out = list(sentences)
    text = "\n".join(s["sentence"] for s in sentences)
    for f in facts["lifts"]:
        ids: dict[str, list[str]] = {}
        for e in f["heaviest"]:
            ids.setdefault(e["date"], []).extend([e["id"]] if e["id"] in shown else [])
        named = [day for day in ids if _names_day(text, day)]
        left_out = [day for day in ids if day not in named]
        if not left_out:  # also a lift only ever done at body weight: it has no heaviest days
            continue
        weight_kg = f["heaviest"][0]["weight_kg"]
        only_cited = [
            i for i, s in enumerate(out)
            if _gives_weight(s["sentence"], weight_kg)
            and sum(not set(day_ids).isdisjoint(s["citations"]) for day_ids in ids.values()) > 1]
        if len(named) < 2 and not only_cited:
            continue
        # With one lift, "your top weight" is as good as its number.
        if not (_gives_weight(text, weight_kg) or len(facts["lifts"]) == 1 and re.search(
                r"heaviest|(?:top|max\w*|most|best) weight|least assistance", text,
                re.IGNORECASE)):
            continue
        cited = [i for day in left_out for i in ids[day]] or [i for d in named for i in ids[d]]
        if not cited:
            continue
        weight = "body weight" if weight_kg is None else (
            f"{_fmt(weight_kg)} kg{' of assistance' if f['assisted'] else ''}")
        unseen = [day for day in left_out if not ids[day]]
        note = f" (session not shown here: {_listed(unseen)})" if unseen else ""
        after = max([i for i, s in enumerate(out)
                     if any(_names_day(s["sentence"], d) for d in named)] or only_cited)
        same, also = ("The same ", "also ") if named else ("The ", "")
        out.insert(after + 1, {
            "sentence": f"{same}{weight} on {f['lift']} was {also}reached on "
                        f"{_listed(left_out)}{note}.",
            "citations": cited})
    return out

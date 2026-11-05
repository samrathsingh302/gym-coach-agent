"""The chunker (plan ticket 1): Hevy sessions and paper full texts -> ``Chunk`` lists, offline.

``sessions()`` makes one chunk per workout, sets joined on ``hevy_id`` (two workouts can share a
date and a title). ``papers()`` makes ~400-token chunks (``len(text) // 4`` as the estimate) from
the PMC full texts, keeping the nearest preceding heading as ``section``.
"""

from __future__ import annotations

import csv
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

from gym_coach.models import Chunk, e1rm, epoch_days, normalise_exercise

TARGET_CHARS = 1600
MAX_CHARS = 2400
# A heading arriving after this much body text closes the chunk, so sections stay precise.
MIN_BODY_BEFORE_HEADING = TARGET_CHARS // 4
# Headings with no body between them are capped so headings + "\n\n" + one piece <= MAX_CHARS.
MAX_HEADING_RUN = MAX_CHARS - TARGET_CHARS - 2
# A tagged "title" block longer than this is treated as body text, not a heading.
MAX_HEADING_CHARS = 200

_TAG_RE = re.compile(
    r"^\[(?P<area>[A-Za-z]+)\|(?P<kind>[A-Za-z0-9_]+)\]\s*(?P<body>.*)\Z", re.DOTALL
)
_NUMBERED_HEADING_RE = re.compile(r"^\d+(\.\d+)*\.?\s+\w")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")


# --- sessions ---------------------------------------------------------------------------------

def _read_csv(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
        return list(reader.fieldnames or []), rows


def _num(value: str) -> float | None:
    value = (value or "").strip()
    return float(value) if value else None


def _int(value: str) -> int | None:
    n = _num(value)
    return None if n is None else int(n)


def _fmt(n: float) -> str:
    return f"{n:g}"


def _set_text(weight: float | None, reps: int | None, rpe: float | None, set_type: str) -> str:
    text = f"{_fmt(weight) if weight else 'bw'}×{reps if reps is not None else '–'}"
    if rpe is not None:
        text += f"@{_fmt(rpe)}"
    if set_type and set_type != "normal":
        text += f" ({set_type})"
    return text


def _is_assisted(exercise: str) -> bool:
    """``Pull Up (Assisted)``: the logged weight is assistance, so more weight is easier."""
    return "assisted" in normalise_exercise(exercise).split()


def _best(sets: list[dict[str, Any]], assisted: bool = False) -> dict[str, Any]:
    with_reps = [s for s in sets if s["reps"] is not None]
    scored = [s for s in sets if s["e1rm"] is not None]
    if assisted:
        # The most reps at the least assistance; an e1RM of the assistance means nothing.
        top = min(with_reps, key=lambda s: (s["weight"] or 0, -s["reps"])) if with_reps else None
    elif scored:
        top = max(scored, key=lambda s: s["e1rm"])
    else:
        top = max(with_reps, key=lambda s: s["reps"]) if with_reps else None
    if top is None:
        return {"weight_kg": None, "reps": None, "e1rm_kg": None}
    return {"weight_kg": top["weight"] or None, "reps": top["reps"], "e1rm_kg": top["e1rm"]}


def _best_text(best: dict[str, Any], assisted: bool = False) -> str:
    if best["reps"] is None:
        set_part = "–"
    else:
        set_part = f"{_fmt(best['weight_kg']) if best['weight_kg'] else 'bw'}×{best['reps']}"
    if assisted:
        return f"best set {set_part} · assisted (the weight is assistance; no e1RM)"
    kg = "n/a" if best["e1rm_kg"] is None else f"{_fmt(best['e1rm_kg'])} kg"
    return f"best set {set_part} · e1RM (Epley) {kg}"


def sessions(
    workouts_csv: str | Path, sets_csv: str | Path
) -> tuple[list[Chunk], list[dict[str, str]]]:
    """One chunk per workout in the workouts export, its sets joined on ``hevy_id``.

    Returns ``(chunks, orphans)``: ``orphans`` are the set rows whose ``hevy_id`` names no workout
    in the workouts export, returned as read so the caller can count and report them.
    Sets are grouped by normalised exercise name (raw names in first-seen order, each raw name's
    sets ordered by ``set_index``), so ``meta.best`` is the best over the whole group.
    """
    w_fields, workouts = _read_csv(workouts_csv)
    s_fields, set_rows = _read_csv(sets_csv)
    for name, fields in (("sets", s_fields), ("workouts", w_fields)):
        if "hevy_id" not in fields:
            raise ValueError(
                f"{name} export has no hevy_id column: re-export with hevy-brain after "
                "ticket 1b (two workouts can share a date and a title, so only hevy_id joins)"
            )

    workout_ids = {w["hevy_id"] for w in workouts}
    orphans: list[dict[str, str]] = []
    # hevy_id -> normalised name -> raw name -> sets (file order until sorted below)
    by_workout: dict[str, OrderedDict[str, OrderedDict[str, list[dict[str, Any]]]]] = {}
    for row in set_rows:
        if row["hevy_id"] not in workout_ids:
            orphans.append(row)
            continue
        weight, reps = _num(row["weight_kg"]), _int(row["reps"])
        exercises = by_workout.setdefault(row["hevy_id"], OrderedDict())
        raw_names = exercises.setdefault(normalise_exercise(row["exercise"]), OrderedDict())
        raw_names.setdefault(row["exercise"], []).append(
            {
                "index": _int(row.get("set_index", "")),
                "weight": weight,
                "reps": reps,
                "rpe": _num(row.get("rpe", "")),
                "set_type": (row.get("set_type") or "normal").strip(),
                "e1rm": None if _is_assisted(row["exercise"]) else e1rm(weight, reps),
            }
        )

    chunks = []
    for w in workouts:
        hevy_id, day, title = w["hevy_id"], w["date"][:10], w["title"]
        duration, volume = _int(w["duration_min"]), _num(w["volume_kg"])
        lines = [
            f"{day} · {title}",
            (
                f"Duration: {duration if duration is not None else '?'} min · "
                f"Total volume: {_fmt(volume) if volume is not None else '?'} kg · "
                "sets as kg×reps@RPE"
            ),
        ]
        names: list[str] = []
        best: dict[str, dict[str, Any]] = {}
        for norm, raw_names in by_workout.get(hevy_id, OrderedDict()).items():
            sets = [
                s
                for raw_sets in raw_names.values()
                for s in sorted(raw_sets, key=lambda s: (s["index"] is None, s["index"] or 0))
            ]
            assisted = _is_assisted(norm)
            names.append(norm)
            best[norm] = _best(sets, assisted)
            set_list = ", ".join(
                _set_text(s["weight"], s["reps"], s["rpe"], s["set_type"]) for s in sets
            )
            lines.append(f"{next(iter(raw_names))}: {set_list}")
            lines.append(f"  {_best_text(best[norm], assisted)}")
        if not names:
            lines.append("No sets logged.")
        meta = {
            "date": day,
            "date_epoch_days": epoch_days(day),
            "title": title,
            "duration_min": duration,
            "volume_kg": volume,
            "exercises": names,
            "best": best,
        }
        chunks.append(Chunk(id=f"hevy:{hevy_id}", source="hevy", text="\n".join(lines), meta=meta))
    return chunks, orphans


# --- papers -----------------------------------------------------------------------------------

def _corpus_rows(corpus_md: str | Path) -> dict[str, dict[str, Any]]:
    """Parse CORPUS.md's Table A / Table B markdown tables into ``{row: record}``."""
    rows: dict[str, dict[str, Any]] = {}
    table: str | None = None
    header: list[str] | None = None
    for line in Path(corpus_md).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            m = re.match(r"## Table ([AB])\b", line)
            table, header = (m.group(1) if m else None), None
            continue
        if table is None or not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if set("".join(cells)) <= set("-: "):
            continue
        rec = dict(zip(header, cells))
        row = rec.get("#", "")
        if not re.fullmatch(r"[AB]\d+", row):
            continue
        year = rec.get("year", "")
        rows[row] = {
            "table": table,
            "title": rec.get("title", ""),
            "first_author": rec.get("first author", ""),
            "year": int(year) if year.isdigit() else None,
            "doi": rec.get("doi", ""),
            "licence": rec.get("licence (as printed)", ""),
        }
    return rows


def _manifest_rows(manifest_tsv: str | Path) -> list[dict[str, str]]:
    lines = Path(manifest_tsv).read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:] if line.strip()]


def _is_heading(block: str) -> bool:
    """An untagged block is a heading if short, one line, and Title Case, ALL CAPS or numbered."""
    if "\n" in block or len(block) > 100 or block.endswith((".", ",", ";", ":")):
        return False
    if _NUMBERED_HEADING_RE.match(block):
        return True
    letters = [c for c in block if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", block) if len(w) > 3]
    return bool(words) and all(w[0].isupper() for w in words)


def _blocks(text: str) -> list[tuple[bool, str]]:
    """``(is_heading, text)`` per blank-line-separated block, PMC ``[AREA|kind]`` tags stripped."""
    out = []
    for raw in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        raw = raw.strip()
        if not raw:
            continue
        m = _TAG_RE.match(raw)
        if m:
            kind, body = m.group("kind").lower(), m.group("body").strip()
            if body:
                titled = "title" in kind and "caption" not in kind
                out.append((titled and len(body) <= MAX_HEADING_CHARS, body))
        else:
            out.append((_is_heading(raw), raw))
    return out


def _hard_split(text: str, limit: int) -> list[str]:
    pieces, cur = [], ""
    for word in text.split():
        while len(word) > limit:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(word[:limit])
            word = word[limit:]
        if cur and len(cur) + 1 + len(word) > limit:
            pieces.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}" if cur else word
    if cur:
        pieces.append(cur)
    return pieces


def _split_paragraph(text: str, limit: int = TARGET_CHARS) -> list[str]:
    """A paragraph over ``limit`` is split at sentence boundaries, then at words."""
    if len(text) <= limit:
        return [text]
    pieces, cur = [], ""
    for sentence in _SENTENCE_END_RE.split(text):
        for part in [sentence] if len(sentence) <= limit else _hard_split(sentence, limit):
            if cur and len(cur) + 1 + len(part) > limit:
                pieces.append(cur)
                cur = part
            else:
                cur = f"{cur} {part}" if cur else part
    if cur:
        pieces.append(cur)
    return pieces


def _pack(blocks: list[tuple[bool, str]]) -> list[tuple[str, str]]:
    """Greedy packing into ``(section, text)`` chunks of about TARGET_CHARS, never over MAX."""
    out: list[tuple[str, str]] = []
    parts: list[str] = []
    body_chars = 0
    section = "body"
    heading: str | None = None

    def flush() -> None:
        nonlocal parts, body_chars
        if body_chars:
            out.append((section, "\n\n".join(parts)))
        parts, body_chars = [], 0

    for is_heading, text in blocks:
        if is_heading:
            grown = len("\n\n".join(parts + [text]))
            if body_chars >= MIN_BODY_BEFORE_HEADING or (body_chars and grown > TARGET_CHARS):
                flush()
            if not body_chars:
                while parts and len("\n\n".join(parts + [text])) > MAX_HEADING_RUN:
                    parts.pop(0)
                section = text
            parts.append(text)
            heading = text
            continue
        for piece in _split_paragraph(text):
            if body_chars and len("\n\n".join(parts + [piece])) > TARGET_CHARS:
                flush()
            if not parts:
                section = heading or "body"
            parts.append(piece)
            body_chars += len(piece)
    flush()
    return out


def papers(
    text_dir: str | Path,
    manifest_tsv: str | Path,
    corpus_md: str | Path,
    include_nc: bool = False,
) -> tuple[list[Chunk], list[dict[str, str]]]:
    """Chunks for every ingestible manifest row, and ``skipped`` rows with their reason.

    A row is ingested when its manifest status is ``ok`` (``ok (retried)`` included), it is in
    CORPUS.md, its text file ``<row>-<pmcid>.txt`` exists, and it is in Table A (CC BY) or
    ``include_nc`` is set for Table B (NC).
    """
    corpus = _corpus_rows(corpus_md)
    chunks: list[Chunk] = []
    skipped: list[dict[str, str]] = []
    for m in _manifest_rows(manifest_tsv):
        row, doi, status = m["row"], m["doi"], m["status"].strip()
        ref = corpus.get(row)
        path = Path(text_dir) / f"{row}-{m['pmcid']}.txt"
        reason = None
        if status != "ok" and not status.startswith("ok "):
            reason = status
        elif ref is None:
            reason = "not in CORPUS.md"
        elif ref["table"] == "B" and not include_nc:
            reason = "NC licence (CORPUS.md Table B); include_nc is off"
        elif not path.is_file():
            reason = f"no text file {path.name}"
        if reason is not None:
            skipped.append({"row": row, "doi": doi, "reason": reason})
            continue
        packed = _pack(_blocks(path.read_text(encoding="utf-8")))
        for n, (section, text) in enumerate(packed, start=1):
            meta = {
                "row": row,
                "doi": ref["doi"] or doi,
                "pmcid": m["pmcid"],
                "title": ref["title"],
                "first_author": ref["first_author"],
                "year": ref["year"],
                "licence": ref["licence"],
                "section": section,
            }
            chunks.append(
                Chunk(id=f"doi:{meta['doi']}#{n}", source="paper", text=text, meta=meta)
            )
    return chunks, skipped

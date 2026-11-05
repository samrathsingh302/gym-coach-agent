"""Ticket 1: the data contract and the chunker, offline (fixtures only; no network, no AWS)."""

from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

import pytest

from gym_coach.chunk import MAX_CHARS, papers, sessions
from gym_coach.models import (
    CITATION_RE,
    FILTERABLE_LIMIT_BYTES,
    TOTAL_LIMIT_BYTES,
    Chunk,
    Citation,
    e1rm,
    epoch_days,
    normalise_exercise,
)

FX = Path(__file__).parent / "fixtures"
WORKOUTS = FX / "sample-workouts.csv"
SETS = FX / "sample-sets.csv"
A4_DOI = "10.3390/sports9020032"

# The ten fixture sessions: the first session of each of 10 different months, oldest first.
SAMPLE_IDS = [
    "47999d9b-4f00-4cba-9f55-2c15aa9b6ab7",
    "f13ac812-0bae-44ea-b994-fdf4b0c1e0c9",
    "1d6d05f2-7b3b-49f7-b4fd-fc9023eecfe0",
    "4d112bac-712f-4754-9a24-d4145380f584",
    "1de04358-4d7f-4b67-90ec-54438858f305",
    "490663f2-8ea7-4816-84cf-f5953c15458c",
    "a0b61d49-15d8-44ad-b0c0-380f36f502de",
    "f22b85db-2b0b-4abe-812c-4cb714e10fee",
    "a3a720b8-4077-482b-bc2f-492d8728a687",
    "8725c021-7269-451c-940a-b48e61f80eea",
]

# A cut-down CORPUS.md: same table shape as the real one (Table A CC BY, Table B NC).
CORPUS_MD = """# CORPUS

## Table A: CC BY (reuse permitted, commercial included): 2 papers

| # | topic | title | first author | year | DOI | licence (as printed) | OA full-text URL | licence verified at |
|---|---|---|---|---|---|---|---|---|
| A2 | 1 volume | The Resistance Training Dose-Response (PREPRINT, v2) | Pelland J | 2024 | 10.51224/SRXIV.460 | "Creative Commons Attribution 4.0 International License" | https://sportrxiv.org/x | https://sportrxiv.org/x |
| A4 | 2 reps/load | Loading Recommendations for Muscle Strength, Hypertrophy, and Local Endurance: A Re-Examination of the Repetition Continuum | Schoenfeld BJ | 2021 | 10.3390/sports9020032 | "Creative Commons Attribution (CC BY) license" | https://pmc.ncbi.nlm.nih.gov/articles/PMC7927075/ | https://pmc.ncbi.nlm.nih.gov/articles/PMC7927075/ |

---

## Table B: NC only (non-commercial demo use only): 1 paper

| # | topic | title | first author | year | DOI | licence (as printed) | OA full-text URL | licence verified at |
|---|---|---|---|---|---|---|---|---|
| B9 | test | A Synthetic Non-Commercial Paper | Test T | 2020 | 10.9999/nc.test.1 | "Creative Commons Attribution-NonCommercial 4.0" | https://example.org/nc | https://example.org/nc |
"""


def _read(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with open(path, encoding="utf-8", newline="") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), list(r)


def _write(path: Path, fields: list[str], rows: list[dict[str, str]]) -> Path:
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture(scope="module")
def chunks() -> list[Chunk]:
    out, orphans = sessions(WORKOUTS, SETS)
    assert orphans == []
    return out


@pytest.fixture
def paper_dir(tmp_path: Path) -> Path:
    """A papers dir as ingest sees it: <row>-<pmcid>.txt, MANIFEST.tsv, CORPUS.md."""
    shutil.copy(FX / "paper-A4-sample.txt", tmp_path / "A4-PMC7927075.txt")
    shutil.copy(FX / "MANIFEST.tsv", tmp_path / "MANIFEST.tsv")
    (tmp_path / "CORPUS.md").write_text(CORPUS_MD, encoding="utf-8")
    return tmp_path


def _papers(d: Path, **kw):
    return papers(d, d / "MANIFEST.tsv", d / "CORPUS.md", **kw)


# --- sessions ---------------------------------------------------------------------------------

def test_ten_session_chunks_with_hevy_ids_and_labels(chunks):
    _, workouts = _read(WORKOUTS)
    assert [c.id for c in chunks] == [f"hevy:{i}" for i in SAMPLE_IDS]
    assert all(c.source == "hevy" for c in chunks)
    for c, w in zip(chunks, workouts):
        assert c.label() == f"{w['date']} · {w['title']} · {w['hevy_id']}"
    assert chunks[7].label() == "2024-03-01 · Pull · f22b85db-2b0b-4abe-812c-4cb714e10fee"


def test_session_text_lists_every_set_in_order(chunks):
    _, set_rows = _read(SETS)
    for c in chunks:
        hevy_id = c.id.removeprefix("hevy:")
        rows = [r for r in set_rows if r["hevy_id"] == hevy_id]
        lines = c.text.splitlines()
        set_lines = [ln for ln in lines[2:] if not ln.startswith("  best set")]
        rendered = [s.split("@")[0] for ln in set_lines for s in ln.split(": ", 1)[1].split(", ")]
        expected = [
            f"{float(r['weight_kg']):g}×{r['reps']}" if r["weight_kg"] else f"bw×{r['reps']}"
            for r in rows
        ]
        assert rendered == expected, c.id


def test_session_text_golden(chunks):
    assert chunks[7].text == (
        "2024-03-01 · Pull\n"
        "Duration: 35 min · Total volume: 2000 kg · sets as kg×reps@RPE\n"
        "Pull Up: bw×5@6, bw×5@6, bw×5@6\n"
        "  best set bw×5 · e1RM (Epley) n/a\n"
        "Seated Incline Curl (Dumbbell): 30×10@8, 30×10@8\n"
        "  best set 30×10 · e1RM (Epley) 40 kg\n"
        "Rear Delt Reverse Fly (Machine): 50×14@8, 50×14@8\n"
        "  best set 50×14 · e1RM (Epley) 73.5 kg"
    )


def test_an_e1rm_line_per_exercise(chunks):
    _, set_rows = _read(SETS)
    for c in chunks:
        hevy_id = c.id.removeprefix("hevy:")
        exercises = list(dict.fromkeys(r["exercise"] for r in set_rows if r["hevy_id"] == hevy_id))
        lines = c.text.splitlines()
        for ex in exercises:
            i = next(n for n, ln in enumerate(lines) if ln.startswith(f"{ex}: "))
            assert lines[i + 1].startswith("  best set ")
            # Round 2: an assisted exercise says "assisted" in place of its e1RM, nothing else does.
            if "(Assisted)" in ex:
                assert "· assisted " in lines[i + 1] and "e1RM (Epley)" not in lines[i + 1]
            else:
                assert "· e1RM (Epley) " in lines[i + 1]
        assert sum(ln.startswith("  best set ") for ln in lines) == len(exercises)


def test_meta_exercises_and_best_populated(chunks):
    first = chunks[0]
    assert first.meta["exercises"][0] == "pull up assisted"
    # Round 2: the weight of an assisted exercise is assistance, so it carries no e1RM.
    assert first.meta["best"]["pull up assisted"] == {"weight_kg": 27.5, "reps": 12, "e1rm_kg": None}
    assert first.meta["date"] == "2023-07-02" and first.meta["title"] == "Pull"
    assert first.meta["duration_min"] == 80 and first.meta["volume_kg"] == 5796.0
    for c in chunks:
        assert c.meta["exercises"] and set(c.meta["best"]) == set(c.meta["exercises"])
    bw = chunks[7].meta["best"]["pull up"]
    assert bw == {"weight_kg": None, "reps": 5, "e1rm_kg": None}


def test_set_type_shown_when_not_normal(tmp_path):
    w_fields, workouts = _read(WORKOUTS)
    s_fields, set_rows = _read(SETS)
    rows = [dict(r) for r in set_rows if r["hevy_id"] == SAMPLE_IDS[0]]
    rows[0]["set_type"] = "warmup"
    _write(tmp_path / "s.csv", s_fields, rows)
    _write(tmp_path / "w.csv", w_fields, workouts[:1])
    (c,), _ = sessions(tmp_path / "w.csv", tmp_path / "s.csv")
    assert "Pull Up (Assisted): 27.5×12 (warmup), 27.5×10, 27.5×10" in c.text


def test_same_date_and_title_stay_two_chunks(tmp_path):
    w_fields, workouts = _read(WORKOUTS)
    s_fields, set_rows = _read(SETS)
    twin_id = "00000000-0000-4000-8000-000000000001"
    twin = dict(workouts[0], hevy_id=twin_id)
    twin_sets = [dict(r, hevy_id=twin_id, reps="1") for r in set_rows if r["hevy_id"] == SAMPLE_IDS[0]]
    _write(tmp_path / "w.csv", w_fields, workouts + [twin])
    _write(tmp_path / "s.csv", s_fields, set_rows + twin_sets)
    out, _ = sessions(tmp_path / "w.csv", tmp_path / "s.csv")
    a, b = out[0], out[-1]
    assert len(out) == 11
    assert (a.meta["date"], a.meta["title"]) == (b.meta["date"], b.meta["title"])
    assert a.id != b.id and a.label() != b.label()
    assert a.text != b.text  # sets joined on hevy_id, not on (date, title)


def test_sets_file_without_hevy_id_is_refused(tmp_path):
    s_fields, set_rows = _read(SETS)
    fields = [f for f in s_fields if f != "hevy_id"]
    rows = [{k: r[k] for k in fields} for r in set_rows]
    _write(tmp_path / "s.csv", fields, rows)
    with pytest.raises(ValueError, match=r"no hevy_id column.*ticket 1b"):
        sessions(WORKOUTS, tmp_path / "s.csv")


def test_session_with_no_sets_still_appears(tmp_path):
    w_fields, workouts = _read(WORKOUTS)
    lone = dict(workouts[0], hevy_id="00000000-0000-4000-8000-000000000002", title="Rest walk")
    _write(tmp_path / "w.csv", w_fields, workouts + [lone])
    out, _ = sessions(tmp_path / "w.csv", SETS)
    assert len(out) == 11
    assert out[-1].id == f"hevy:{lone['hevy_id']}"
    assert out[-1].meta["exercises"] == [] and out[-1].meta["best"] == {}
    assert "No sets logged." in out[-1].text


def _one_workout(tmp_path: Path, sets: list[dict[str, str]]) -> Chunk:
    """Fixture session 1's workout row with the given set rows (fields filled from session 1)."""
    w_fields, workouts = _read(WORKOUTS)
    s_fields, set_rows = _read(SETS)
    base = next(r for r in set_rows if r["hevy_id"] == SAMPLE_IDS[0])
    _write(tmp_path / "w.csv", w_fields, workouts[:1])
    _write(tmp_path / "s.csv", s_fields, [dict(base, **s) for s in sets])
    (c,), orphans = sessions(tmp_path / "w.csv", tmp_path / "s.csv")
    assert orphans == []
    return c


def test_best_set_is_picked_across_raw_names_that_normalise_alike(tmp_path):
    c = _one_workout(
        tmp_path,
        [
            {"exercise": "Bench Press (Dumbbell)", "set_index": "1", "weight_kg": "100", "reps": "5"},
            {"exercise": "bench press dumbbell", "set_index": "1", "weight_kg": "50", "reps": "5"},
        ],
    )
    assert c.meta["exercises"] == ["bench press dumbbell"]
    assert c.meta["best"]["bench press dumbbell"] == {"weight_kg": 100.0, "reps": 5, "e1rm_kg": 116.5}
    assert "Bench Press (Dumbbell): 100×5, 50×5\n  best set 100×5 · e1RM (Epley) 116.5 kg" in c.text


def test_assisted_exercise_has_no_e1rm_and_least_assistance_is_best(chunks, tmp_path):
    lines = chunks[0].text.splitlines()
    i = lines.index("Pull Up (Assisted): 27.5×12, 27.5×10, 27.5×10")
    assert lines[i + 1] == "  best set 27.5×12 · assisted (the weight is assistance; no e1RM)"
    c = _one_workout(
        tmp_path,
        [
            {"exercise": "Pull Up (Assisted)", "set_index": "1", "weight_kg": "40", "reps": "12"},
            {"exercise": "Pull Up (Assisted)", "set_index": "2", "weight_kg": "20", "reps": "6"},
            {"exercise": "Pull Up (Assisted)", "set_index": "3", "weight_kg": "20", "reps": "8"},
        ],
    )
    assert c.meta["best"]["pull up assisted"] == {"weight_kg": 20.0, "reps": 8, "e1rm_kg": None}


def test_sets_are_ordered_by_set_index(tmp_path):
    c = _one_workout(
        tmp_path,
        [
            {"exercise": "Shrug (Cable)", "set_index": "3", "weight_kg": "30", "reps": "10"},
            {"exercise": "Shrug (Cable)", "set_index": "1", "weight_kg": "10", "reps": "10"},
            {"exercise": "Shrug (Cable)", "set_index": "2", "weight_kg": "20", "reps": "10"},
        ],
    )
    assert "Shrug (Cable): 10×10, 20×10, 30×10\n" in c.text


def test_orphan_set_row_is_returned_not_dropped(tmp_path):
    s_fields, set_rows = _read(SETS)
    orphan = dict(set_rows[0], hevy_id="00000000-0000-4000-8000-000000000003")
    _write(tmp_path / "s.csv", s_fields, set_rows + [orphan])
    out, orphans = sessions(WORKOUTS, tmp_path / "s.csv")
    assert orphans == [orphan]
    assert [c.id for c in out] == [f"hevy:{i}" for i in SAMPLE_IDS]
    assert all(orphan["hevy_id"] not in c.text for c in out)


# --- papers -----------------------------------------------------------------------------------

def test_a4_sample_chunks_sized_with_sections(paper_dir):
    out, _ = _papers(paper_dir)
    assert len(out) >= 4
    for c in out:
        assert c.source == "paper"
        assert 0 < len(c.text) <= MAX_CHARS
        assert c.meta["section"]
        assert "[INTRO|" not in c.text and "[TITLE|" not in c.text
    sections = [c.meta["section"] for c in out]
    assert "2. Strength" in sections and "3. Hypertrophy" in sections


def test_paper_ids_are_doi_numbered_and_deterministic(paper_dir):
    out, _ = _papers(paper_dir)
    assert [c.id for c in out] == [f"doi:{A4_DOI}#{n}" for n in range(1, len(out) + 1)]
    again, _ = _papers(paper_dir)
    assert [(c.id, c.text) for c in again] == [(c.id, c.text) for c in out]


# The A4 sample's chunk boundaries, pinned: gold citations will name these ordinals, so any
# change to packing (target, split, heading rule) must go red here, not shift silently.
A4_GOLDEN = [
    ("doi:10.3390/sports9020032#1", "46f2ef47da4de1c1cbcfd3c34ae5cff8fa9a6f86f06da5172c76f15075892c37"),
    ("doi:10.3390/sports9020032#2", "50fa20cfa03a6614dccb8384a82e26251ab79e24dff94eb6e53d06c1a6ce13fb"),
    ("doi:10.3390/sports9020032#3", "132db617205282cc195f5d95c4f85407eec7be209fa527de83213d6de46b49e7"),
    ("doi:10.3390/sports9020032#4", "1a0d2a11a4f8e58a49cfbf5f288ead10e7e7c05e4993e8de15bf7cdc124ebe61"),
    ("doi:10.3390/sports9020032#5", "33833d1a03dec3930f61839677a252acaf19f141925934676ffffa3e6cef8869"),
    ("doi:10.3390/sports9020032#6", "a5d5ec59b3fdaea0f57a5932bbfd2e426fffafeb95dc5952e4dcd07c106919c3"),
    ("doi:10.3390/sports9020032#7", "48d8e992ae2be007aae60956a807be85b3076be431e24638abf858dd5e48d147"),
    ("doi:10.3390/sports9020032#8", "8ca0cc60c72a80b88288c733bf0512e7932e39a1cd46e486ebf67a68501c142c"),
    ("doi:10.3390/sports9020032#9", "45d665d08cf519a34500e0353dd3ac50f71aeb0be5620043d2687736f6a88d3a"),
    ("doi:10.3390/sports9020032#10", "5225bb24ba8d37c00f46a9bc70d491a605cf3ca0ee1b234816c0dcbb3705a22c"),
]


def test_a4_chunk_boundaries_golden(paper_dir):
    out, _ = _papers(paper_dir)
    got = [(c.id, hashlib.sha256(c.text.encode("utf-8")).hexdigest()) for c in out]
    assert got == A4_GOLDEN


def test_paper_meta_from_corpus_row(paper_dir):
    out, _ = _papers(paper_dir)
    meta = out[0].meta
    assert meta["row"] == "A4" and meta["doi"] == A4_DOI and meta["pmcid"] == "PMC7927075"
    assert meta["first_author"] == "Schoenfeld BJ" and meta["year"] == 2021
    assert meta["title"].startswith("Loading Recommendations for Muscle Strength")
    assert meta["licence"] == '"Creative Commons Attribution (CC BY) license"'
    assert out[0].label() == f"{A4_DOI} · doi:{A4_DOI}#1"


def test_nc_row_skipped_unless_include_nc(paper_dir):
    shutil.copy(paper_dir / "A4-PMC7927075.txt", paper_dir / "B9-PMC0000009.txt")
    with open(paper_dir / "MANIFEST.tsv", "a", encoding="utf-8", newline="\n") as fh:
        fh.write('B9\tPMC0000009\t10.9999/nc.test.1\t"CC BY-NC 4.0"\tok\t12000\n')
    out, skipped = _papers(paper_dir)
    assert {c.meta["row"] for c in out} == {"A4"}
    assert any(s["row"] == "B9" and "NC" in s["reason"] for s in skipped)
    out_nc, skipped_nc = _papers(paper_dir, include_nc=True)
    assert {c.meta["row"] for c in out_nc} == {"A4", "B9"}
    assert all(s["row"] != "B9" for s in skipped_nc)
    assert any(c.id == "doi:10.9999/nc.test.1#1" for c in out_nc)


def test_non_ok_manifest_row_lands_in_skipped_with_reason(paper_dir):
    _, skipped = _papers(paper_dir)
    (a2,) = [s for s in skipped if s["row"] == "A2"]
    assert a2["doi"] == "10.51224/SRXIV.460"
    assert a2["reason"].startswith("skipped: no PMC url")


def test_ok_retried_status_is_ingested(paper_dir):
    manifest = paper_dir / "MANIFEST.tsv"
    manifest.write_text(manifest.read_text(encoding="utf-8").replace("\tok\t", "\tok (retried)\t"))
    out, skipped = _papers(paper_dir)
    assert out and all(s["row"] != "A4" for s in skipped)


# --- the contract -----------------------------------------------------------------------------

def test_session_metadata_round_trips(chunks):
    c = chunks[0]
    md = c.to_vector_metadata()
    assert md["source"] == "hevy" and md["text"] == c.text
    assert isinstance(md["date_epoch_days"], int) and md["date_epoch_days"] == epoch_days("2023-07-02")
    assert md["exercises"] == c.meta["exercises"]
    assert Chunk.from_vector_metadata(c.id, md) == c
    assert isinstance(Chunk.from_vector_metadata(c.id, md).meta["date_epoch_days"], int)


def test_paper_metadata_round_trips(paper_dir):
    out, _ = _papers(paper_dir)
    c = out[1]
    md = c.to_vector_metadata()
    assert md["source"] == "paper" and md["doi"] == A4_DOI and md["row"] == "A4"
    assert md["section"] == c.meta["section"] and md["text"] == c.text
    assert Chunk.from_vector_metadata(c.id, md) == c


def test_citation_re_matches_both_labels(chunks, paper_dir):
    out, _ = _papers(paper_dir)
    hevy, paper = chunks[1].label(), out[2].label()
    m = CITATION_RE.fullmatch(hevy)
    assert m and m["hevy_id"] == SAMPLE_IDS[1] and m["title"] == "Afternoon workout 💪"
    m = CITATION_RE.fullmatch(paper)
    assert m and m["doi"] == A4_DOI and m["chunk_id"] == f"doi:{A4_DOI}#3"
    found = CITATION_RE.findall(f"You pressed more [{hevy}], as the evidence says [{paper}].")
    assert len(found) == 2


def test_citation_re_takes_any_title_and_upper_case_uuid():
    hevy_id = "00000000-0000-4000-8000-0000000000ab"
    c = Chunk(id=f"hevy:{hevy_id}", source="hevy", text="", meta={"date": "2024-01-01", "title": "Push · A"})
    m = CITATION_RE.fullmatch(c.label())
    assert m and m["title"] == "Push · A" and m["hevy_id"] == hevy_id and m["date"] == "2024-01-01"
    upper = f"2024-01-01 · Push · {hevy_id.upper()}"
    m = CITATION_RE.fullmatch(upper)
    assert m and m["hevy_id"] == hevy_id.upper()
    # A date in prose before a label does not swallow it into a title.
    (m,) = CITATION_RE.finditer(f"Since 2023-07-01 · I trained [{c.label()}].")
    assert m["hevy"] == c.label()


def test_citation_re_rejects_a_bare_doi():
    assert CITATION_RE.search(f"See {A4_DOI} for details.") is None
    assert CITATION_RE.search(f"doi:{A4_DOI}#3") is None
    assert CITATION_RE.search(f"10.9999/other · doi:{A4_DOI}#3") is None


def test_epoch_days_e1rm_and_normalise():
    assert epoch_days("1970-01-02") == 1 and epoch_days("2023-07-02") == 19540
    assert e1rm(100, 5) == 116.5  # 116.67 -> nearest 0.5
    assert e1rm(27.5, 12) == 38.5
    assert e1rm(None, 10) is None and e1rm(0, 10) is None and e1rm(50, None) is None
    assert e1rm(11.25, 12) == 16.0  # exact Epley 15.75: a tie rounds half-UP


def test_vector_metadata_over_the_s3_vectors_limits_raises(chunks, paper_dir):
    names = [f"{n:02d}" + "x" * 110 for n in range(20)]
    assert all(len(n.encode("utf-8")) == 112 for n in names)
    wide = Chunk(
        id="hevy:wide", source="hevy", text="t",
        meta={"date": "2024-01-01", "date_epoch_days": 19723, "title": "T", "exercises": names},
    )
    with pytest.raises(ValueError, match=rf"hevy:wide.*{FILTERABLE_LIMIT_BYTES}"):
        wide.to_vector_metadata()
    long = Chunk(
        id="hevy:long", source="hevy", text="t",
        meta={"date": "2024-01-01", "date_epoch_days": 19723, "title": "x" * 41000, "exercises": []},
    )
    with pytest.raises(ValueError, match=rf"hevy:long.*{TOTAL_LIMIT_BYTES}"):
        long.to_vector_metadata()
    out, _ = _papers(paper_dir)
    for c in chunks + out:
        c.to_vector_metadata()  # every fixture chunk is inside both limits
    assert normalise_exercise("Incline Bench Press (Dumbbell)") == "incline bench press dumbbell"
    assert normalise_exercise("Trap 3-Raise") == "trap 3 raise"


def test_citation_dataclass_fields():
    c = Citation(id="hevy:x", label="2023-07-02 · Pull · x", source="hevy", snippet="s")
    assert (c.id, c.label, c.source, c.snippet) == ("hevy:x", "2023-07-02 · Pull · x", "hevy", "s")

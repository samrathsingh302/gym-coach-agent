"""Ticket 4: the ingest handler and script over fixture files and fake clients (no network)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path

import boto3
import pytest
from botocore.exceptions import ClientError

from gym_coach.chunk import sessions
from gym_coach.ingest import Deps, IngestError, handler, ingest, jsonl_key, parse_chunks_jsonl
from gym_coach.models import Chunk
from tests.test_chunk import CORPUS_MD

ROOT = Path(__file__).resolve().parent.parent
FX = Path(__file__).parent / "fixtures"
BUCKET = "test-data"
MODEL = "test.embed-model:0"
NC_TEXT = "Methods\n\nA synthetic non-commercial paragraph about training volume and sleep.\n"
NC_ROW = "B9\tPMC999\t10.9999/nc.test.1\t\"CC BY-NC\"\tok\t80\n"


def _missing(op: str) -> ClientError:
    return ClientError({"Error": {"Code": "NoSuchKey", "Message": "missing"}}, op)


class FakeS3:
    def __init__(self, events: list) -> None:
        self.objects: dict[str, bytes] = {}
        self.events = events
        self.fail_put: set[str] = set()

    def get_object(self, Bucket: str, Key: str) -> dict:
        if Key not in self.objects:
            raise _missing("GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "") -> dict:
        if Key in self.fail_put:
            raise ClientError({"Error": {"Code": "InternalError", "Message": "boom"}}, "PutObject")
        self.events.append(("s3-put", Key))
        self.objects[Key] = Body
        return {}

    def head_object(self, Bucket: str, Key: str) -> dict:
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {"ETag": f'"{hashlib.md5(self.objects[Key]).hexdigest()}"'}

    def list_objects_v2(self, Bucket: str, Prefix: str, ContinuationToken: str = "") -> dict:
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start : start + 1]  # one key per page, so pagination is exercised
        more = start + 1 < len(keys)
        out = {"Contents": [{"Key": k} for k in page], "IsTruncated": more}
        if more:
            out["NextContinuationToken"] = str(start + 1)
        return out


class FakeBedrock:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def invoke_model(self, modelId: str, body: str, contentType: str, accept: str) -> dict:
        req = json.loads(body)
        self.calls.append({"modelId": modelId, **req})
        text = req["inputText"]
        out = {"embedding": [float(len(text) % 7), 1.0], "inputTextTokenCount": len(text) // 4}
        return {"body": io.BytesIO(json.dumps(out).encode())}


class FakeIndex:
    def __init__(self, events: list) -> None:
        self.store: dict[str, dict] = {}
        self.events = events
        self.fail_put = False

    def put_chunks(self, chunks, vectors) -> int:
        metadata = {c.id: c.to_vector_metadata() for c in chunks}
        if self.fail_put:
            raise ClientError({"Error": {"Code": "ServiceUnavailable", "Message": "x"}}, "Put")
        self.events.append(("vectors-put", sorted(metadata)))
        self.store.update(metadata)
        return len(chunks)

    def list_keys(self, source=None) -> list[str]:
        return sorted(k for k, md in self.store.items() if source in (None, md["source"]))

    def delete_keys(self, keys) -> int:
        self.events.append(("vectors-delete", list(keys)))
        for k in keys:
            self.store.pop(k, None)
        return len(keys)


@pytest.fixture
def world():
    """Raw fixture files in a fake bucket, a fake index and a fake Bedrock, one event log."""
    events: list = []
    s3 = FakeS3(events)
    s3.objects["raw/hevy-workouts.csv"] = (FX / "sample-workouts.csv").read_bytes()
    s3.objects["raw/hevy-sets.csv"] = (FX / "sample-sets.csv").read_bytes()
    s3.objects["raw/papers/MANIFEST.tsv"] = (FX / "MANIFEST.tsv").read_bytes()
    s3.objects["raw/papers/CORPUS.md"] = CORPUS_MD.encode()
    s3.objects["raw/papers/text/A4-PMC7927075.txt"] = (FX / "paper-A4-sample.txt").read_bytes()
    index, bedrock = FakeIndex(events), FakeBedrock()
    deps = Deps(s3=s3, bucket=BUCKET, embed_client=bedrock, embed_model=MODEL, index=index,
                sleep=lambda s: None)
    s3.events.clear()
    return deps


def _sample_chunks():
    return sessions(FX / "sample-workouts.csv", FX / "sample-sets.csv")[0]


def _jsonl_ids(deps: Deps, source: str) -> list[str]:
    return [c.id for c in parse_chunks_jsonl(deps.s3.objects[jsonl_key(source)].decode())]


def _rewrite_csv(deps: Deps, key: str, edit) -> None:
    rows = list(csv.DictReader(io.StringIO(deps.s3.objects[key].decode("utf-8"))))
    fields = list(rows[0])
    rows = edit(rows)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    deps.s3.objects[key] = buf.getvalue().encode("utf-8")


# --- the handler ------------------------------------------------------------------------------

def test_handler_on_fixture_csvs_writes_the_jsonl_and_puts_every_session(world, monkeypatch):
    fakes = {"s3": world.s3, "bedrock-runtime": world.embed_client, "s3vectors": object()}
    monkeypatch.setattr(boto3, "client", lambda name, **kw: fakes[name])
    monkeypatch.setattr("gym_coach.ingest.VectorIndex", lambda client, b, i: world.index)
    for k, v in {"GC_BUCKET": BUCKET, "GC_VECTOR_BUCKET": "v", "GC_INDEX": "corpus",
                 "GC_EMBED_MODEL": "env.embed:0"}.items():
        monkeypatch.setenv(k, v)

    out = handler({"source": "hevy"}, None)

    (res,) = out["results"]
    expected = _sample_chunks()
    assert (res["source"], res["chunks"], res["put"], res["pruned"]) == ("hevy", 10, 10, [])
    assert parse_chunks_jsonl(world.s3.objects["chunks/hevy.jsonl"].decode()) == expected
    assert sorted(world.index.store) == sorted(c.id for c in expected)
    assert {c["modelId"] for c in world.embed_client.calls} == {"env.embed:0"}
    assert len(world.embed_client.calls) == 10
    assert out["embed_tokens"] == res["embed_tokens"] == sum(len(c.text) // 4 for c in expected)
    assert out["embed_model"] == "env.embed:0"


def test_put_precedes_prune_and_only_stale_keys_are_deleted(world):
    current = _sample_chunks()
    stale_in_jsonl = Chunk(id="hevy:stale-1", source="hevy", text="old", meta=current[0].meta)
    old = [current[0], current[1], stale_in_jsonl]
    world.s3.objects[jsonl_key("hevy")] = "".join(
        json.dumps({"id": c.id, "source": c.source, "text": c.text, "meta": c.meta}) + "\n"
        for c in old
    ).encode()
    world.index.store.update({c.id: c.to_vector_metadata() for c in old})
    world.index.store["hevy:stale-2"] = {"source": "hevy"}  # listed, not in the old jsonl
    world.index.store["doi:10.9999/other#1"] = {"source": "paper"}  # another source: kept

    res = ingest({"source": "hevy"}, world)["results"][0]

    kinds = [e[0] for e in world.index.events]
    assert kinds == ["vectors-put", "s3-put", "vectors-delete"]
    assert world.index.events[1] == ("s3-put", jsonl_key("hevy"))
    assert res["pruned"] == ["hevy:stale-1", "hevy:stale-2"]
    assert world.index.events[2] == ("vectors-delete", ["hevy:stale-1", "hevy:stale-2"])
    assert sorted(world.index.store) == sorted([c.id for c in current] + ["doi:10.9999/other#1"])


def test_a_failure_after_put_leaves_the_old_jsonl_untouched(world):
    old = b'{"id": "hevy:old-1", "source": "hevy", "text": "t", "meta": {}}\n'
    world.s3.objects[jsonl_key("hevy")] = old
    world.index.store["hevy:old-1"] = {"source": "hevy"}
    world.s3.fail_put.add(jsonl_key("hevy"))

    with pytest.raises(ClientError, match="boom"):
        ingest({"source": "hevy"}, world)

    assert world.s3.objects[jsonl_key("hevy")] == old
    assert [e[0] for e in world.index.events] == ["vectors-put"]  # no prune ran
    assert "hevy:old-1" in world.index.store  # a superset, never an empty index
    assert len(world.index.store) == 11


def test_a_failed_put_writes_nothing_and_prunes_nothing(world):
    old = b'{"id": "hevy:old-1", "source": "hevy", "text": "t", "meta": {}}\n'
    world.s3.objects[jsonl_key("hevy")] = old
    world.index.store["hevy:old-1"] = {"source": "hevy"}
    world.index.fail_put = True

    with pytest.raises(ClientError):
        ingest({"source": "hevy"}, world)

    assert world.s3.objects[jsonl_key("hevy")] == old
    assert world.index.events == []
    assert list(world.index.store) == ["hevy:old-1"]


def test_include_nc_flows_through_to_the_paper_chunker(world):
    world.s3.objects["raw/papers/MANIFEST.tsv"] += NC_ROW.encode()
    world.s3.objects["raw/papers/text/B9-PMC999.txt"] = NC_TEXT.encode()

    off = ingest({"source": "paper"}, world)["results"][0]
    assert off["include_nc"] is False
    assert {"row": "B9", "doi": "10.9999/nc.test.1",
            "reason": "NC licence (CORPUS.md Table B); include_nc is off"} in off["skipped"]
    assert not any(i.startswith("doi:10.9999/nc.test.1#") for i in _jsonl_ids(world, "paper"))

    on = ingest({"source": "paper", "include_nc": True}, world)["results"][0]
    assert on["include_nc"] is True
    assert all(s["row"] != "B9" for s in on["skipped"])
    assert "doi:10.9999/nc.test.1#1" in _jsonl_ids(world, "paper")
    assert "doi:10.9999/nc.test.1#1" in world.index.store


def test_paper_ingest_reports_skipped_rows_and_doi_ids(world):
    res = ingest({"source": "paper"}, world)["results"][0]
    assert res["skipped"] == [{"row": "A2", "doi": "10.51224/SRXIV.460",
                               "reason": "skipped: no PMC url (https://sportrxiv.org/index.php/"
                                         "server/preprint/view/460)"}]
    ids = _jsonl_ids(world, "paper")
    assert res["chunks"] == res["put"] == len(ids) >= 4
    assert ids[:2] == ["doi:10.3390/sports9020032#1", "doi:10.3390/sports9020032#2"]


def test_orphan_set_rows_are_counted_and_named(world):
    def add_orphans(rows):
        ghost = dict(rows[0], hevy_id="00000000-0000-4000-8000-000000000000")
        return rows + [ghost, dict(ghost, set_index="2")]

    _rewrite_csv(world, "raw/hevy-sets.csv", add_orphans)
    res = ingest({"source": "hevy"}, world)["results"][0]
    assert res["orphans"] == 2
    assert res["orphan_hevy_ids"] == ["00000000-0000-4000-8000-000000000000"]
    assert res["chunks"] == 10


def test_an_oversized_chunk_stops_the_run_before_any_embed_or_write(world):
    def giant_title(rows):
        rows[3]["title"] = "T" * 41_000
        return rows

    _rewrite_csv(world, "raw/hevy-workouts.csv", giant_title)
    big_id = _sample_chunks()[3].id
    with pytest.raises(IngestError, match=rf"before any embed or write.*chunk {big_id}"):
        ingest({"source": "hevy"}, world)
    assert world.embed_client.calls == []
    assert world.index.events == []
    assert jsonl_key("hevy") not in world.s3.objects


def test_reingest_is_idempotent(world):
    ingest({"source": "all"}, world)
    first_jsonl = {s: world.s3.objects[jsonl_key(s)] for s in ("hevy", "paper")}
    first_store = dict(world.index.store)

    again = ingest({"source": "all"}, world)

    assert [r["pruned"] for r in again["results"]] == [[], []]
    assert {s: world.s3.objects[jsonl_key(s)] for s in ("hevy", "paper")} == first_jsonl
    assert world.index.store == first_store


def test_source_all_runs_both_and_sums_tokens(world):
    out = ingest({"source": "all"}, world)
    assert [r["source"] for r in out["results"]] == ["hevy", "paper"]
    assert out["embed_tokens"] == sum(r["embed_tokens"] for r in out["results"]) > 0


def test_an_unknown_source_is_refused(world):
    with pytest.raises(ValueError, match="source must be one of"):
        ingest({"source": "notes"}, world)
    assert world.embed_client.calls == []


def test_raw_files_with_no_chunks_refuse_to_prune_to_empty(world):
    world.index.store["hevy:keep-me"] = {"source": "hevy"}
    _rewrite_csv(world, "raw/hevy-workouts.csv", lambda rows: [])
    with pytest.raises(IngestError, match="refusing to prune to empty"):
        ingest({"source": "hevy"}, world)
    assert "hevy:keep-me" in world.index.store
    assert world.index.events == []


def test_a_missing_raw_file_is_named(world):
    del world.s3.objects["raw/hevy-sets.csv"]
    with pytest.raises(IngestError, match=r"s3://test-data/raw/hevy-sets\.csv is missing"):
        ingest({"source": "hevy"}, world)


# --- scripts/ingest.py ------------------------------------------------------------------------

def _script():
    spec = importlib.util.spec_from_file_location("ingest_script", ROOT / "scripts" / "ingest.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def b1(tmp_path) -> Path:
    """A b1 dir shaped like the real one: data/hevy-*.csv, data/papers/{MANIFEST.tsv,text/}."""
    data = tmp_path / "data"
    (data / "papers" / "text").mkdir(parents=True)
    (data / "hevy-workouts.csv").write_bytes((FX / "sample-workouts.csv").read_bytes())
    (data / "hevy-sets.csv").write_bytes((FX / "sample-sets.csv").read_bytes())
    (data / "papers" / "MANIFEST.tsv").write_bytes((FX / "MANIFEST.tsv").read_bytes())
    (data / "papers" / "text" / "A4-PMC7927075.txt").write_bytes(
        (FX / "paper-A4-sample.txt").read_bytes()
    )
    (tmp_path / "CORPUS.md").write_text(CORPUS_MD, encoding="utf-8")
    return tmp_path


def test_dry_run_touches_no_client(b1, monkeypatch, capsys):
    def refuse(*a, **kw):
        raise AssertionError("--dry-run created an AWS client")

    monkeypatch.setattr(boto3, "client", refuse)
    monkeypatch.setattr(boto3, "Session", refuse)
    prices = b1 / "prices.json"
    prices.write_text(json.dumps({"embed": {"per_1k_tokens": 0.00002}}), encoding="utf-8")

    rc = _script().main(["--source", "all", "--dry-run", "--b1", str(b1), "--prices", str(prices)])

    out = capsys.readouterr().out
    assert rc == 0
    assert "hevy: 10 session chunks, 0 orphan set rows" in out
    assert "skipped A2 (10.51224/SRXIV.460)" in out
    assert "estimated embed cost: USD " in out


def test_upload_skips_objects_whose_etag_matches(b1):
    script = _script()
    s3 = FakeS3([])
    files = script.local_files("hevy", b1)
    assert [k for _, k in files] == ["raw/hevy-workouts.csv", "raw/hevy-sets.csv"]
    s3.objects["raw/hevy-workouts.csv"] = files[0][0].read_bytes()  # same bytes -> same ETag
    s3.objects["raw/hevy-sets.csv"] = b"stale"

    assert script.upload(s3, BUCKET, files) == (1, 1)
    assert s3.events == [("s3-put", "raw/hevy-sets.csv")]
    assert s3.objects["raw/hevy-sets.csv"] == files[1][0].read_bytes()

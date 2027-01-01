"""``scripts/public_seed.py`` and ``scripts/public_switch.py`` over fakes: no network, no AWS."""

from __future__ import annotations

import importlib.util
import io
import json
from datetime import UTC, date, datetime
from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber

from gym_coach import fuse, public
from gym_coach.models import Chunk
from gym_coach.vectors import VectorIndex
from tests.test_public import DAY, MONTH, NOW, FakeDynamo, event, make
from tests.test_retrieve import session

ROOT = Path(__file__).resolve().parent.parent
CC_BY = '"Creative Commons Attribution 4.0 International License"'


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


seed, switch = _load("public_seed"), _load("public_switch")


class FakeStore:
    """An ``s3vectors`` client over ``{bucket: {key: vector}}``, with the API's batch limits."""

    def __init__(self, private: list[Chunk]) -> None:
        self.held = {"private": {c.id: self.vector(c) for c in private}, "public": {}}
        self.read: list[str] = []
        self.puts = 0

    @staticmethod
    def vector(c: Chunk) -> dict:
        return {"key": c.id, "data": {"float32": [0.5]}, "metadata": c.to_vector_metadata()}

    def list_vectors(self, vectorBucketName, indexName, maxResults, returnMetadata, nextToken="0"):
        assert not (returnMetadata and vectorBucketName == "private")  # names only, never the log
        keys, start = list(self.held[vectorBucketName]), int(nextToken)
        page = {"vectors": [{"key": k} for k in keys[start:start + 70]]}
        return page | ({"nextToken": str(start + 70)} if start + 70 < len(keys) else {})

    def get_vectors(self, vectorBucketName, indexName, keys, returnData, returnMetadata):
        assert 1 <= len(keys) <= 100
        if vectorBucketName == "private":
            self.read += keys
        fields = ("key", "metadata", "data") if returnData else ("key", "metadata")
        held = self.held[vectorBucketName]
        return {"vectors": [{f: held[k][f] for f in fields} for k in keys if k in held]}

    def put_vectors(self, vectorBucketName, indexName, vectors):
        assert vectorBucketName == "public" and 1 <= len(vectors) <= 500
        self.puts += 1
        self.held["public"].update({v["key"]: v for v in vectors})


class FakeS3:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, Bucket, Key, Body, ContentType):
        assert Bucket == "public-data"
        self.objects[Key] = Body

    def list_objects_v2(self, Bucket):
        return {"Contents": [{"Key": k} for k in self.objects]} if self.objects else {}

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


class FakeEmbed:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def invoke_model(self, modelId, body, contentType, accept):
        self.texts.append(json.loads(body)["inputText"])
        return {"body": io.BytesIO(b'{"embedding": [0.1], "inputTextTokenCount": 5}')}


def paper(n: int, licence: str = CC_BY, **meta) -> Chunk:
    doi = "10.1000/rest.1"
    return Chunk(id=f"doi:{doi}#{n}", source="paper", text=f"Passage {n}.",
                 meta={"doi": doi, "row": "A1", "licence": licence, "section": "Results", **meta})


PRIVATE_LOG = [session(n, date(2026, 11, 1), ["squat barbell"]) for n in range(1, 40)]
PAPERS = [paper(n) for n in range(1, 251)]


def run(store: FakeStore, s3: FakeS3 | None = None) -> tuple[FakeS3, FakeEmbed, str]:
    s3, embed = s3 or FakeS3(), FakeEmbed()
    said = seed.seed(VectorIndex(store, "private", "corpus"), VectorIndex(store, "public", "public"),
                     s3, "public-data", embed, "e")
    return s3, embed, said


def test_only_papers_are_read_from_the_private_index_and_only_samples_join_them():
    store = FakeStore(PRIVATE_LOG + PAPERS)
    s3, embed, said = run(store)
    samples = seed.sample_sessions()
    assert set(store.held["public"]) == {c.id for c in PAPERS} | {c.id for c in samples}
    assert sorted(store.read) == sorted(c.id for c in PAPERS)  # no private session was ever read
    assert store.held["public"][PAPERS[0].id] == store.held["private"][PAPERS[0].id]
    assert embed.texts == [c.text for c in samples] and len(samples) == 10
    assert list(s3.objects) == ["chunks/hevy.jsonl"]
    assert [json.loads(line)["id"] for line in s3.objects["chunks/hevy.jsonl"].splitlines()] == [
        c.id for c in samples]
    assert "250 paper passages" in said
    run(store, s3)  # a second run changes nothing and passes


def test_the_samples_are_the_published_ten():
    published = {line.rsplit(",", 1)[1] for line in (ROOT / "tests" / "fixtures" / "sample-workouts.csv")
                 .read_text(encoding="utf-8").splitlines()[1:]}
    assert {c.id for c in seed.sample_sessions()} == {f"hevy:{i}" for i in published}
    assert len(published) == 10


@pytest.mark.parametrize("bad", [
    paper(3, '"Creative Commons Attribution-NonCommercial 4.0"'), paper(3, "CC BY-NC"),
    paper(3, '"Creative Commons Attribution Non Commercial"'), paper(3, ""),
    paper(3, '"Creative Commons Attribution-NoDerivatives 4.0"'),
    Chunk(id="doi:10.1000/rest.1#3", source="hevy", text="private",
          meta={"date": "2026-01-01", "date_epoch_days": 1, "title": "t"})])
def test_one_wrong_passage_stops_the_copy_before_anything_is_written(bad):
    store = FakeStore(PAPERS[:2] + [bad])
    with pytest.raises(seed.SeedError, match="doi:10.1000/rest.1#3"):
        run(store)
    assert store.puts == 0 and store.held["public"] == {}


def test_a_private_session_left_in_the_public_index_fails_the_run():
    store = FakeStore(PAPERS)
    stray = PRIVATE_LOG[0]
    store.held["public"][stray.id] = store.vector(stray)
    with pytest.raises(seed.SeedError, match="1 keys it must not"):
        run(store)


def test_a_session_whose_words_are_not_the_published_ones_fails_the_check():
    store = FakeStore(PAPERS)
    s3, _, _ = run(store)
    samples = seed.sample_sessions()
    changed = Chunk(samples[0].id, "hevy", "other words", samples[0].meta)
    public_index = VectorIndex(store, "public", "public")
    ids = {c.id for c in PAPERS}
    seed.check(public_index, s3, "public-data", samples, ids)
    store.held["public"][changed.id] = store.vector(changed)
    with pytest.raises(seed.SeedError, match="not its published sample"):
        seed.check(public_index, s3, "public-data", samples, ids)


@pytest.mark.parametrize("break_it, words", [
    (lambda store, s3: store.held["public"].pop(PAPERS[7].id), "lacks 1 keys"),
    (lambda store, s3: s3.objects.update({"raw/hevy-sets.csv": b"x"}), "not only chunks/hevy.jsonl"),
    (lambda store, s3: s3.objects.update({"chunks/hevy.jsonl": b""}), "not the published samples")])
def test_the_read_back_finds_what_is_missing_or_added(break_it, words):
    store = FakeStore(PAPERS)
    s3, _, _ = run(store)
    break_it(store, s3)
    with pytest.raises(seed.SeedError, match=words):
        seed.check(VectorIndex(store, "public", "public"), s3, "public-data",
                   seed.sample_sessions(), {c.id for c in PAPERS})


def test_a_dry_run_makes_no_client(monkeypatch, capsys):
    import boto3

    def refuse(*a, **kw):
        raise AssertionError("a dry run must not touch AWS")

    monkeypatch.setattr(boto3, "Session", refuse)
    assert seed.main(["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert out.count("would write hevy:") == 10 and "Nothing was read or written." in out


def test_the_private_index_can_never_be_the_target(capsys):
    assert seed.main(["--vector-bucket", "gym-coach-vectors"]) == 1
    assert "must differ" in capsys.readouterr().err


# --- the switch ---------------------------------------------------------------------------------


class FakeGateway:
    """API Gateway's two calls, over this page's API and another that must be left alone."""

    def __init__(self, shut: bool = False) -> None:
        self.apis = [{"Name": "another", "ApiId": "other1", "DisableExecuteApiEndpoint": False},
                     {"Name": "gym-coach-public", "ApiId": "page1", "DisableExecuteApiEndpoint": shut}]
        self.updates = []

    def set_alarm_state(self, AlarmName, StateValue, StateReason):
        self.updates.append((AlarmName, StateValue))

    def get_apis(self, MaxResults):
        return {"Items": self.apis}

    def update_api(self, ApiId, DisableExecuteApiEndpoint):
        self.updates.append((ApiId, DisableExecuteApiEndpoint))
        next(a for a in self.apis if a["ApiId"] == ApiId)[
            "DisableExecuteApiEndpoint"] = DisableExecuteApiEndpoint


def test_on_off_and_status_are_what_the_page_reads(capsys):
    deps, table, _ = make(switch=None)
    page = lambda: public.handle(event(method="GET", path="/"), deps)["body"]
    assert "class=\"closed\"" in page()
    assert switch.main(["on"], client=table, gateway=FakeGateway(), alarms=FakeGateway(),
                       now=NOW) == 0
    assert "class=\"closed\"" not in page()
    assert "switch: on" in capsys.readouterr().out
    assert switch.main(["off"], client=table, gateway=FakeGateway(), now=NOW) == 0
    assert "class=\"closed\"" in page()
    assert "switch: off" in capsys.readouterr().out


def test_status_prints_the_month_and_the_day_and_writes_nothing(capsys):
    table = FakeDynamo({"S": "open"})
    table.set(MONTH, "spent", 3_210_000_000)
    table.set(DAY, "spent", 134_615_092)
    assert switch.main(["status"], client=table, gateway=FakeGateway(), now=NOW) == 0
    assert capsys.readouterr().out.splitlines() == [
        "switch: on", "address: up", "this month (12/2026): USD 3.2100", "today (31/12/2026): USD 0.1346"]
    assert set(table.calls) == {"GetItem"}
    assert switch.main(["status"], client=FakeDynamo(), gateway=FakeGateway(), now=datetime(2027, 1, 1, tzinfo=UTC)) == 0
    assert capsys.readouterr().out.splitlines() == [
        "switch: off", "address: up", "this month (01/2027): USD 0.0000", "today (01/01/2027): USD 0.0000"]


def test_a_switch_that_did_not_move_says_so(capsys):
    table = FakeDynamo({"S": "open"})
    table.down.add("PutItem")
    assert switch.main(["off"], client=table, gateway=FakeGateway(), now=NOW) == 1
    got = capsys.readouterr()
    assert "FAILED" in got.err and got.out == ""


def test_shut_stops_the_model_first_and_then_the_address_and_on_puts_both_back(capsys):
    table, gateway = FakeDynamo({"S": "open"}), FakeGateway()
    assert switch.main(["shut"], client=table, gateway=gateway, now=NOW) == 0
    assert gateway.updates == [("page1", True)]
    assert capsys.readouterr().out.splitlines()[:2] == ["switch: off", "address: shut"]
    assert switch.main(["on"], client=table, gateway=gateway, alarms=gateway, now=NOW) == 0
    # The fuse is re-armed before the address is back, under the names infra/public.tf gives.
    assert gateway.updates[1:] == [("gym-coach-public-Count", "OK"),
                                   ("gym-coach-public-DataProcessed", "OK"), ("page1", False)]
    assert capsys.readouterr().out.splitlines()[:2] == ["switch: on", "address: up"]
    table.down.add("PutItem")
    before = list(gateway.updates)
    assert switch.main(["shut"], client=table, gateway=gateway, now=NOW) == 1
    assert "FAILED" in capsys.readouterr().err and gateway.updates == before  # the switch is first


def test_off_and_status_never_touch_the_address():
    gateway = FakeGateway(shut=True)
    for do in ("off", "status"):
        assert switch.main([do], client=FakeDynamo(), gateway=gateway, now=NOW) == 0
    assert gateway.updates == []


def test_the_fuse_only_ever_shuts_and_only_the_page(monkeypatch):
    gateway = FakeGateway()
    monkeypatch.setenv("PUBLIC_API_ID", "page1")
    monkeypatch.setattr("boto3.client", lambda name: {"apigatewayv2": gateway}[name])
    for anything in ({}, {"state": "OK"}, {"open": True}):
        fuse.handler(anything)
    assert gateway.updates == [("page1", True)] * 3


def test_the_gateway_call_is_one_aws_knows():
    client = boto3.client("apigatewayv2", region_name="eu-north-1", aws_access_key_id="x",
                          aws_secret_access_key="x")
    with Stubber(client) as stub:
        stub.add_response("update_api", {}, {"ApiId": "page1", "DisableExecuteApiEndpoint": True})
        fuse.shut(client, "page1")
        stub.assert_no_pending_responses()

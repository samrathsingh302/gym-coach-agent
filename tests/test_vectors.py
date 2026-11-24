"""Ticket 4: the ``s3vectors`` wrapper through a botocore ``Stubber`` (no network, no AWS)."""

from __future__ import annotations

from pathlib import Path

import boto3
import pytest
from botocore.stub import Stubber

from gym_coach.chunk import sessions
from gym_coach.models import Chunk
from gym_coach.vectors import BATCH, VectorIndex

FX = Path(__file__).parent / "fixtures"
WHERE = {"vectorBucketName": "test-vectors", "indexName": "corpus"}


def _index() -> tuple[VectorIndex, Stubber]:
    client = boto3.client(
        "s3vectors",
        region_name="eu-west-2",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )
    return VectorIndex(client, WHERE["vectorBucketName"], WHERE["indexName"]), Stubber(client)


def _paper(n: int, text: str = "Some text.") -> Chunk:
    doi = "10.9999/test.1"
    meta = {"row": "A9", "doi": doi, "pmcid": "PMC1", "title": "T", "first_author": "A",
            "year": 2020, "licence": "CC BY", "section": "Results"}
    return Chunk(id=f"doi:{doi}#{n}", source="paper", text=text, meta=meta)


def _item(c: Chunk, v: list[float]) -> dict:
    return {"key": c.id, "data": {"float32": v}, "metadata": c.to_vector_metadata()}


def test_put_chunks_batches_of_500_keyed_by_chunk_id():
    idx, stub = _index()
    chunks = [_paper(n) for n in range(1, BATCH + 2)]
    vectors = [[float(n), 0.0] for n in range(len(chunks))]
    items = [_item(c, v) for c, v in zip(chunks, vectors)]
    with stub:
        stub.add_response("put_vectors", {}, {**WHERE, "vectors": items[:BATCH]})
        stub.add_response("put_vectors", {}, {**WHERE, "vectors": items[BATCH:]})
        assert idx.put_chunks(chunks, vectors) == BATCH + 1
        stub.assert_no_pending_responses()


def test_metadata_round_trips_through_put_and_query():
    idx, stub = _index()
    session = sessions(FX / "sample-workouts.csv", FX / "sample-sets.csv")[0][0]
    paper = _paper(1, "A paragraph about load and repetitions.")
    with stub:
        stub.add_response(
            "put_vectors",
            {},
            {**WHERE, "vectors": [_item(session, [1.0, 0.0]), _item(paper, [0.0, 1.0])]},
        )
        idx.put_chunks([session, paper], [[1, 0], [0, 1]])
        stub.add_response(
            "query_vectors",
            {
                "vectors": [
                    {"key": paper.id, "distance": 0.25, "metadata": paper.to_vector_metadata()},
                    {"key": session.id, "distance": 0.5, "metadata": session.to_vector_metadata()},
                ],
                "distanceMetric": "cosine",
            },
            {
                **WHERE,
                "topK": 2,
                "queryVector": {"float32": [0.0, 1.0]},
                "returnMetadata": True,
                "returnDistance": True,
            },
        )
        hits = idx.query([0, 1], top_k=2)
        stub.assert_no_pending_responses()
    assert [c for c, _ in hits] == [paper, session]
    assert [s for _, s in hits] == [0.75, 0.5]
    assert isinstance(hits[1][0].meta["date_epoch_days"], int)


def test_query_passes_the_filter_through():
    idx, stub = _index()
    flt = {"$and": [{"source": "hevy"}, {"date_epoch_days": {"$gte": 20000}}]}
    with stub:
        stub.add_response(
            "query_vectors",
            {"vectors": [], "distanceMetric": "cosine"},
            {**WHERE, "topK": 5, "queryVector": {"float32": [0.5]}, "filter": flt,
             "returnMetadata": True, "returnDistance": True},
        )
        assert idx.query([0.5], top_k=5, filter=flt) == []
        stub.assert_no_pending_responses()


def test_list_keys_pages_and_keeps_only_the_source():
    idx, stub = _index()
    with stub:
        stub.add_response(
            "list_vectors",
            {"vectors": [{"key": "hevy:a", "metadata": {"source": "hevy"}},
                         {"key": "doi:x#1", "metadata": {"source": "paper"}}],
             "nextToken": "page2"},
            {**WHERE, "maxResults": 1000, "returnMetadata": True},
        )
        stub.add_response(
            "list_vectors",
            {"vectors": [{"key": "hevy:b", "metadata": {"source": "hevy"}}]},
            {**WHERE, "maxResults": 1000, "returnMetadata": True, "nextToken": "page2"},
        )
        assert idx.list_keys("hevy") == ["hevy:a", "hevy:b"]
        stub.assert_no_pending_responses()


def test_delete_keys_batches_and_skips_the_call_when_empty():
    idx, stub = _index()
    keys = [f"hevy:{n}" for n in range(BATCH + 3)]
    with stub:
        assert idx.delete_keys([]) == 0
        stub.add_response("delete_vectors", {}, {**WHERE, "keys": keys[:BATCH]})
        stub.add_response("delete_vectors", {}, {**WHERE, "keys": keys[BATCH:]})
        assert idx.delete_keys(keys) == BATCH + 3
        stub.assert_no_pending_responses()


def test_an_oversized_chunk_fails_the_put_before_any_call():
    idx, stub = _index()
    big = _paper(2, "x" * 41_000)
    with stub, pytest.raises(ValueError, match=r"doi:10\.9999/test\.1#2"):
        idx.put_chunks([_paper(1), big], [[0.0], [1.0]])  # Stubber raises on any unplanned call


def test_put_refuses_mismatched_or_duplicate_inputs():
    idx, stub = _index()
    with stub:
        with pytest.raises(ValueError, match="2 chunks but 1 vectors"):
            idx.put_chunks([_paper(1), _paper(2)], [[0.0]])
        with pytest.raises(ValueError, match="duplicate"):
            idx.put_chunks([_paper(1), _paper(1)], [[0.0], [1.0]])

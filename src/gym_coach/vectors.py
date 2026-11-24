"""A thin ``s3vectors`` wrapper (plan ticket 4): put, query, list and delete chunk vectors.

Vector keys are chunk ids, so a re-put overwrites. Metadata is ``Chunk.to_vector_metadata()``
(the text and the full meta ride as non-filterable keys), so a query rebuilds whole chunks with no
S3 read. Batch sizes are the API's caps (``PutVectors`` / ``DeleteVectors``: 1-500 per call).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

from gym_coach.models import Chunk

BATCH = 500
LIST_PAGE = 1000


def _batches(items: Sequence[Any], size: int = BATCH) -> Iterable[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class VectorIndex:
    """One S3 Vectors index, addressed by vector bucket and index name."""

    def __init__(self, client: Any, bucket: str, index: str) -> None:
        self.client = client
        self.bucket = bucket
        self.index = index

    def _where(self) -> dict[str, str]:
        return {"vectorBucketName": self.bucket, "indexName": self.index}

    def put_chunks(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        """Put every chunk with its vector; returns the count put.

        Every chunk's metadata is built before the first call, so a chunk over the S3 Vectors
        metadata limits (``to_vector_metadata`` raises naming it) fails the whole put with nothing
        written.
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        ids = [c.id for c in chunks]
        if len(set(ids)) != len(ids):
            dupes = sorted({i for i in ids if ids.count(i) > 1})
            raise ValueError(f"duplicate chunk ids would overwrite each other: {dupes}")
        items = [
            {
                "key": c.id,
                "data": {"float32": [float(x) for x in v]},
                "metadata": c.to_vector_metadata(),
            }
            for c, v in zip(chunks, vectors)
        ]
        for batch in _batches(items):
            self.client.put_vectors(**self._where(), vectors=list(batch))
        return len(items)

    def query(
        self, vector: Sequence[float], top_k: int, filter: dict[str, Any] | None = None
    ) -> list[tuple[Chunk, float]]:
        """``(Chunk, score)`` pairs, nearest first; score = 1 - cosine distance."""
        params: dict[str, Any] = {
            **self._where(),
            "topK": top_k,
            "queryVector": {"float32": [float(x) for x in vector]},
            "returnMetadata": True,
            "returnDistance": True,
        }
        if filter:
            params["filter"] = filter
        resp = self.client.query_vectors(**params)
        return [
            (Chunk.from_vector_metadata(v["key"], v["metadata"]), 1.0 - float(v["distance"]))
            for v in resp["vectors"]
        ]

    def list_keys(self, source: str | None = None) -> list[str]:
        """Every key in the index, or only those whose metadata ``source`` matches."""
        keys: list[str] = []
        token: str | None = None
        while True:
            params: dict[str, Any] = {
                **self._where(),
                "maxResults": LIST_PAGE,
                "returnMetadata": source is not None,
            }
            if token:
                params["nextToken"] = token
            resp = self.client.list_vectors(**params)
            for v in resp["vectors"]:
                if source is None or (v.get("metadata") or {}).get("source") == source:
                    keys.append(v["key"])
            token = resp.get("nextToken")
            if not token:
                return keys

    def delete_keys(self, keys: Sequence[str]) -> int:
        """Delete the keys (no call when empty); returns the count deleted."""
        keys = list(keys)
        for batch in _batches(keys):
            self.client.delete_vectors(**self._where(), keys=list(batch))
        return len(keys)

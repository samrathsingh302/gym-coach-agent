"""The shared data contract (plan ticket 1): read by ingest, retrieve, answer and eval.

A session chunk: id ``hevy:<hevy_id>``, label ``<date> · <title> · <hevy_id>``.
A paper chunk:   id ``doi:<DOI>#<n>`` (n 1-based within the paper), label ``<DOI> · <id>``.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

Source = Literal["hevy", "paper"]

SEP = " · "

# Vector metadata keys that are stored but never filtered on. S3 Vectors caps the
# filterable part of a vector's metadata far below the whole, so the chunk text and
# the full JSON meta ride as non-filterable keys; the index must declare these.
NON_FILTERABLE_KEYS: tuple[str, ...] = ("text", "meta")

_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_DOI = r"10\.\d{4,9}/[^\s·#]+"

# Recognises both citation label shapes; a bare DOI is not a citation.
CITATION_RE = re.compile(
    rf"(?P<hevy>(?P<date>\d{{4}}-\d{{2}}-\d{{2}}) · (?P<title>[^·\n]+?) · (?P<hevy_id>{_UUID}))"
    rf"|(?P<paper>(?P<doi>{_DOI}) · (?P<chunk_id>doi:(?P=doi)#\d+))"
)


@dataclass(frozen=True)
class Chunk:
    id: str
    source: Source
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    def label(self) -> str:
        """The citation label a reader sees for this chunk."""
        if self.source == "hevy":
            hevy_id = self.id.removeprefix("hevy:")
            return SEP.join((self.meta["date"], self.meta["title"], hevy_id))
        if self.source == "paper":
            return SEP.join((self.meta["doi"], self.id))
        raise ValueError(f"unknown chunk source {self.source!r}")

    def to_vector_metadata(self) -> dict[str, Any]:
        """Flat filterable keys plus the text and full meta as non-filterable keys."""
        md: dict[str, Any] = {"source": self.source, "section": self.meta.get("section", "")}
        if self.source == "hevy":
            md["date_epoch_days"] = int(self.meta["date_epoch_days"])
            md["exercises"] = list(self.meta.get("exercises", []))
        else:
            md["doi"] = self.meta["doi"]
            md["row"] = self.meta["row"]
        md["text"] = self.text
        md["meta"] = json.dumps(self.meta, ensure_ascii=False, sort_keys=True)
        return md

    @classmethod
    def from_vector_metadata(cls, key: str, metadata: dict[str, Any]) -> Chunk:
        """Rebuild the chunk from its vector key and metadata (inverse of to_vector_metadata)."""
        return cls(
            id=key,
            source=metadata["source"],
            text=metadata["text"],
            meta=json.loads(metadata["meta"]),
        )


@dataclass(frozen=True)
class Citation:
    id: str
    label: str
    source: Source
    snippet: str


def epoch_days(date_str: str) -> int:
    """Days since 1970-01-01 for a ``YYYY-MM-DD`` date (a time suffix is ignored)."""
    return (date.fromisoformat(date_str[:10]) - date(1970, 1, 1)).days


def e1rm(weight_kg: float | None, reps: int | None) -> float | None:
    """Epley estimated 1RM, rounded to the nearest 0.5 kg; None without a weight or reps."""
    if weight_kg is None or weight_kg <= 0 or reps is None or reps <= 0:
        return None
    return math.floor(weight_kg * (1 + reps / 30) * 2 + 0.5) / 2


def normalise_exercise(name: str) -> str:
    """``Incline Bench Press (Dumbbell)`` -> ``incline bench press dumbbell``."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())

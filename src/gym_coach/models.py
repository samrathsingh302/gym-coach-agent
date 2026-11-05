"""The shared data contract (plan ticket 1): read by ingest, retrieve, answer and eval.

A session chunk: id ``hevy:<hevy_id>``, label ``<date> · <title> · <hevy_id>``.
A paper chunk:   id ``doi:<DOI>#<n>`` (n 1-based within the paper), label ``<DOI> · <id>``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Literal

Source = Literal["hevy", "paper"]

SEP = " · "

# Vector metadata keys that are stored but never filtered on. S3 Vectors caps the
# filterable part of a vector's metadata far below the whole, so the chunk text and
# the full JSON meta ride as non-filterable keys; the index must declare these.
NON_FILTERABLE_KEYS: tuple[str, ...] = ("text", "meta")

# S3 Vectors per-vector metadata limits, "Limitations and restrictions" (read 05/11/2026):
# https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors-limitations.html
# "Filterable metadata per vector: Up to 2 KB"; "Total metadata per vector: Up to 40 KB".
# Measured here as UTF-8 bytes of the JSON encoding; over either limit raises, never truncates.
FILTERABLE_LIMIT_BYTES = 2048
TOTAL_LIMIT_BYTES = 40960

_HEX = "[0-9a-fA-F]"
_UUID = rf"{_HEX}{{8}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{4}}-{_HEX}{{12}}"
_DOI = r"10\.\d{4,9}/[^\s·#]+"
_DATE = r"\d{4}-\d{2}-\d{2}"

# Recognises both citation label shapes; a bare DOI is not a citation. The hevy branch is
# anchored on the trailing UUID, so a title may hold any characters (" · " included) except a
# newline or the start of another label (``<date> · ``), which keeps a date in prose from
# swallowing the real label that follows it.
CITATION_RE = re.compile(
    rf"(?P<hevy>(?P<date>{_DATE}) · (?P<title>(?:(?!{_DATE} · )[^\n])+?) · (?P<hevy_id>{_UUID}))"
    rf"|(?P<paper>(?P<doi>{_DOI}) · (?P<chunk_id>doi:(?P=doi)#\d+))"
)


def _json_bytes(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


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
        """Flat filterable keys plus the text and full meta as non-filterable keys.

        Raises ``ValueError`` naming the chunk when the filterable part or the whole is over the
        S3 Vectors limit (``FILTERABLE_LIMIT_BYTES`` / ``TOTAL_LIMIT_BYTES``).
        """
        md: dict[str, Any] = {"source": self.source, "section": self.meta.get("section", "")}
        if self.source == "hevy":
            md["date_epoch_days"] = int(self.meta["date_epoch_days"])
            md["exercises"] = list(self.meta.get("exercises", []))
        else:
            md["doi"] = self.meta["doi"]
            md["row"] = self.meta["row"]
        md["text"] = self.text
        md["meta"] = json.dumps(self.meta, ensure_ascii=False, sort_keys=True)
        filterable = _json_bytes({k: v for k, v in md.items() if k not in NON_FILTERABLE_KEYS})
        if filterable > FILTERABLE_LIMIT_BYTES:
            raise ValueError(
                f"chunk {self.id}: filterable vector metadata is {filterable} bytes, over the "
                f"S3 Vectors limit of {FILTERABLE_LIMIT_BYTES}"
            )
        total = _json_bytes(md)
        if total > TOTAL_LIMIT_BYTES:
            raise ValueError(
                f"chunk {self.id}: vector metadata is {total} bytes, over the "
                f"S3 Vectors limit of {TOTAL_LIMIT_BYTES}"
            )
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
    """Epley estimated 1RM, rounded half-up to the nearest 0.5 kg; None without a weight or reps.

    Decimal arithmetic, so an exact tie rounds up (``e1rm(11.25, 12)``: 15.75 -> 16.0) instead of
    falling either way on binary floating-point error.
    """
    if weight_kg is None or weight_kg <= 0 or reps is None or reps <= 0:
        return None
    halves = Decimal(str(weight_kg)) * (30 + reps) / 15  # Epley w * (1 + r/30), in 0.5 kg units
    return float(halves.quantize(Decimal(1), rounding=ROUND_HALF_UP) / 2)


def normalise_exercise(name: str) -> str:
    """``Incline Bench Press (Dumbbell)`` -> ``incline bench press dumbbell``."""
    return " ".join(re.sub(r"[^0-9a-z]+", " ", name.lower()).split())

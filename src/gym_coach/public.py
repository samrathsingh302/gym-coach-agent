"""The public Lambda: ``GET /`` is the page, ``POST /ask`` answers one question for a stranger.

It runs retrieve and answer in its own process over its OWN bucket and index (the ten published
sample sessions and the CC BY papers). ``infra/public.tf`` gives its role nothing else, so what a
stranger can reach is settled by IAM, not here. This module settles what they can spend:

1. The switch: item ``switch`` in the table must hold ``state`` = ``open``, read on every request.
2. The reservation: BEFORE any model call one transaction adds ``RESERVE`` (the most one answer can
   cost) to the month and the day, and 1 to the visitor's count. Every part is conditional, so when
   one limit would be passed nothing is written and no model is called.
3. The meter: the model client the answer code gets. It prices the worst case of each call before it
   is made and refuses one that would take the answer over ``RESERVE``.
4. The settlement: the reservation is cut to what the meter counted from each reply's ``usage``. A
   call that failed, or did not say what it used, stays at its worst case. If this process dies, or
   the settlement fails, the whole reservation stays. Mistakes only ever overcount.

Any error reading a limit, the switch or the table means no model call. The question, the answer
and the visitor's address are never stored or logged; an error is logged as its type and place only
(botocore puts request values in some messages).

Money is whole nano-dollars (USD 1e-9), so sums are exact. Environment: retrieve's ``GC_*`` plus
``GC_PUBLIC_TABLE``, ``GC_MONTH_CAP_USD``, ``GC_DAY_CAP_USD``, ``GC_VISITOR_DAILY``.
"""

from __future__ import annotations

import base64
import functools
import hashlib
import io
import ipaddress
import json
import logging
import os
import random
import re
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import PurePath
from typing import Any
from urllib.parse import quote

from botocore.exceptions import ClientError

from gym_coach import retrieve
from gym_coach.answer import MAX_TOKENS, answer
from gym_coach.embed import MAX_RETRIES
from gym_coach.page import CLOSED_PAGE, CSP, PAGE
from gym_coach.prompts import (
    LOG_FACTS_RULE,
    PLAN_TOOL,
    SYSTEM_PROMPT,
    log_second_look_message,
    plan_message,
    plan_system,
    regenerate_message,
    render_passages,
    second_look_message,
)
from gym_coach.vectors import VectorIndex

log = logging.getLogger(__name__)

MAX_QUESTION = 300
MAX_BODY_BYTES = 4096

# --- the most one answer can cost ---------------------------------------------------------------

NANO = 10**9
# Nano-dollars per token, from eval/prices.json (a test compares them): Haiku 4.5 is USD 1.10 per
# million tokens in and 5.50 out, Titan V2 is USD 0.021.
IN_PRICE, OUT_PRICE, EMBED_PRICE = 1100, 5500, 21


def most_tokens(text: str) -> int:
    """More tokens than ``text`` can be: one per 2 English letters or spaces, and one per UTF-8
    BYTE of everything else (digits, punctuation, any other script), which no tokeniser exceeds."""
    easy = len(re.findall(r"[A-Za-z ]", text))
    return (easy + 1) // 2 + len(text.encode("utf-8")) - easy


# Input tokens of the three model calls one answer can make. The prompts are measured, so a longer
# prompt raises the reservation by itself.
# - CALL: what a request adds unseen (Anthropic's tool instructions, about 350, and turn markers)
#   and the JSON quoting the meter counts.
# - LIFTS: the planner's list of lift names. The ten sample sessions hold 23 names, 461 letters.
# - QUESTION: 300 characters at their dearest, an apostrophe written "&#x27;" (6 bytes, 5.5 tokens).
#   A 4-byte character is only 4.
# - PASSAGES: 20 at most (retrieve's top_k; a log question can reach only the ten sessions). A
#   passage is at most 2,400 characters (the chunker's limit), so 1,200 tokens of prose and about
#   150 of id and label. A table of numbers is dearer: the dearest of the 1,058 real passages is
#   1,938 tokens for 1,595 characters. So 2,000 each.
# - FACTS: the records worked out from the log. A question about all 23 lifts of the ten sample
#   sessions, the most there can be, gives 14,094.
# - REPLY: the second call carries the first reply (1,500 tokens at most, dearer when re-counted
#   by the rule above) and may quote it again sentence by sentence.
CALL = 1000
LIFTS = 1000
QUESTION = 11 * MAX_QUESTION // 2
PASSAGES = retrieve.DEFAULT_TOP_K * 2000
FACTS = 15_000
REPLY = 5 * MAX_TOKENS
PLAN_IN = (CALL + LIFTS + QUESTION + most_tokens(plan_system("2026-12-31"))
           + most_tokens(json.dumps(PLAN_TOOL)) + most_tokens(plan_message("", [])))
ANSWER_IN = (CALL + PASSAGES + FACTS + QUESTION + most_tokens(SYSTEM_PROMPT)
             + most_tokens(LOG_FACTS_RULE) + most_tokens(render_passages("", [])))
SECOND_IN = CALL + ANSWER_IN + REPLY + max(most_tokens(regenerate_message([])),
                                           most_tokens(second_look_message([])),
                                           most_tokens(log_second_look_message()))
MODEL_OUT = retrieve.PLAN_MAX_TOKENS + 2 * MAX_TOKENS
# One embedding, retried when throttled, each try priced at the longest text Titan accepts.
EMBED_WORST = 8192 * EMBED_PRICE
RESERVE = ((PLAN_IN + ANSWER_IN + SECOND_IN) * IN_PRICE + MODEL_OUT * OUT_PRICE
           + (1 + MAX_RETRIES) * EMBED_WORST)

# A model call may take READ_S and none starts after START_BY_S, so every path ends inside the
# Lambda's 28 s (infra/public.tf), itself inside the HTTP API's 30 s.
READ_S = 12
START_BY_S = 14


class Refused(Exception):
    """A plain message for the visitor; ``state`` picks how the page shows it."""

    def __init__(self, status: int, state: str, message: str) -> None:
        super().__init__(message)
        self.status, self.state, self.message = status, state, message


class OverBudget(Exception):
    """A model call that was NOT made: too dear for the reservation, too late, or not priced."""


class Meter:
    """The ``bedrock-runtime`` client the answer code gets: it cannot spend over ``limit``.

    ``spent`` is raised by a call's worst case before the call and corrected after it, so a call
    that raises stays at its worst case."""

    def __init__(self, client: Any, answer_model: str, embed_model: str, limit: int,
                 clock: Callable[[], float], start: float) -> None:
        self.client = client
        self.answer_model = answer_model
        self.embed_model = embed_model
        self.limit = limit
        self.clock = clock
        self.start = start  # of the request, not of the first call
        self.spent = 0

    def _hold(self, model_id: str, priced: str, worst: int) -> None:
        if model_id != priced:
            raise OverBudget("no price for this model")
        if self.spent + worst > self.limit:
            raise OverBudget("over the reservation")
        if self.clock() - self.start > START_BY_S:
            raise OverBudget("no time left")
        self.spent += worst

    def converse(self, **request: Any) -> dict[str, Any]:
        sent = {k: v for k, v in request.items() if k not in ("modelId", "inferenceConfig")}
        worst = ((CALL + most_tokens(json.dumps(sent, ensure_ascii=False))) * IN_PRICE
                 + request["inferenceConfig"]["maxTokens"] * OUT_PRICE)
        self._hold(request["modelId"], self.answer_model, worst)
        reply = self.client.converse(**request)
        used = reply["usage"]
        self.spent += (int(used["inputTokens"]) * IN_PRICE
                       + int(used["outputTokens"]) * OUT_PRICE - worst)
        return reply

    def invoke_model(self, **request: Any) -> dict[str, Any]:
        self._hold(request["modelId"], self.embed_model, EMBED_WORST)
        reply = self.client.invoke_model(**request)
        body = reply["body"].read()
        self.spent += int(json.loads(body)["inputTextTokenCount"]) * EMBED_PRICE - EMBED_WORST
        return {**reply, "body": io.BytesIO(body)}


# --- the ledger ---------------------------------------------------------------------------------

SWITCH_KEY = "switch"
OPEN = "open"
TRIES = 5  # two visitors at once touch the same totals, and DynamoDB cancels one of them

LIMIT_MESSAGES = {
    "visitor": "You have asked all your questions for today. Please come back tomorrow.",
    "day": "The coach has reached its spending limit for today. Please come back tomorrow.",
    "month": "The coach has reached its spending limit for this month.",
}


def month_key(now: datetime) -> str:
    return f"month:{now:%Y-%m}"


def day_key(now: datetime) -> str:
    return f"day:{now:%Y-%m-%d}"


def visitor_key(now: datetime, source_ip: str) -> str:
    """A hash of the day and the address; an IPv6 visitor is their /64, the least a home gets."""
    ip = ipaddress.ip_address(source_ip)
    if ip.version == 6:
        ip = ip.ipv4_mapped or ipaddress.IPv6Address(int(ip) >> 64 << 64)
    return "visitor:" + hashlib.sha256(f"{now:%Y-%m-%d} {ip}".encode()).hexdigest()


@dataclass(frozen=True)
class Row:
    """One counter: add ``add`` to ``attr`` only while it is at most ``room``."""

    name: str
    key: str
    attr: str
    add: int
    room: int
    keep: timedelta


@dataclass
class Ledger:
    client: Any
    table: str
    month_cap: int  # nano-dollars
    day_cap: int
    visitor_daily: int
    sleep: Callable[[float], None] = time.sleep

    def is_open(self) -> bool:
        reply = self.client.get_item(TableName=self.table, Key={"pk": {"S": SWITCH_KEY}},
                                     ConsistentRead=True)
        return (reply.get("Item") or {}).get("state") == {"S": OPEN}

    def reserve(self, now: datetime, source_ip: str) -> list[Row]:
        """Count one question by this visitor and hold ``RESERVE``, or raise ``Refused``."""
        rows = [
            Row("visitor", visitor_key(now, source_ip), "asked", 1, self.visitor_daily - 1,
                timedelta(days=2)),
            Row("day", day_key(now), "spent", RESERVE, self.day_cap - RESERVE, timedelta(days=400)),
            Row("month", month_key(now), "spent", RESERVE, self.month_cap - RESERVE,
                timedelta(days=400)),
        ]
        # One read first: it holds the switch, and a flood over a limit then costs reads, not the
        # dearer writes. The transaction below is what enforces the limits.
        reply = self.client.batch_get_item(RequestItems={self.table: {
            "Keys": [{"pk": {"S": k}} for k in (SWITCH_KEY, *(r.key for r in rows))],
            "ConsistentRead": True,
        }})
        if reply.get("UnprocessedKeys"):
            raise RuntimeError("the table did not answer every key")
        items = {i["pk"]["S"]: i for i in reply["Responses"][self.table]}
        if (items.get(SWITCH_KEY) or {}).get("state") != {"S": OPEN}:
            raise Refused(503, "closed", "The coach is closed for now.")
        for r in rows:
            if r.room < 0 or (r.key in items and int(items[r.key][r.attr]["N"]) > r.room):
                raise Refused(429, "limit", LIMIT_MESSAGES[r.name])
        failed = self._transact([
            self._update(
                r.key, r.attr, "SET #e = :e ADD #a :n",
                "attribute_not_exists(pk) OR #a <= :room",
                {":n": r.add, ":room": r.room, ":e": int((now + r.keep).timestamp())},
                {"#e": "expires"},
            ) for r in rows])
        if failed is not None:
            raise Refused(429, "limit", LIMIT_MESSAGES[rows[failed].name])
        return rows

    def settle(self, rows: list[Row], spent: int) -> None:
        """Cut the reservation in ``rows`` to ``spent``, on the same day and month it was made."""
        back = RESERVE - spent
        failed = self._transact([
            self._update(r.key, r.attr, "SET #a = #a - :back", "#a >= :back", {":back": back})
            for r in rows if r.attr == "spent"])
        if failed is not None:
            raise RuntimeError("the reservation is not there to settle")

    def _update(self, key: str, attr: str, update: str, condition: str, values: dict[str, int],
                names: dict[str, str] | None = None) -> dict[str, Any]:
        return {"Update": {
            "TableName": self.table,
            "Key": {"pk": {"S": key}},
            "UpdateExpression": update,
            "ConditionExpression": condition,
            "ExpressionAttributeNames": {"#a": attr, **(names or {})},
            "ExpressionAttributeValues": {k: {"N": str(v)} for k, v in values.items()},
        }}

    def _transact(self, items: list[dict[str, Any]]) -> int | None:
        """All or nothing: ``None`` when written, else the index of the first failed condition.
        One token for every try, so a retry after a lost reply can never count twice."""
        token = str(uuid.uuid4())
        for attempt in range(TRIES):
            try:
                self.client.transact_write_items(TransactItems=items, ClientRequestToken=token)
                return None
            except ClientError as exc:
                codes = [r.get("Code") for r in exc.response.get("CancellationReasons") or []]
                if "ConditionalCheckFailed" in codes:
                    return codes.index("ConditionalCheckFailed")
                if "TransactionConflict" not in codes or attempt == TRIES - 1:
                    raise
                self.sleep(0.05 * 2**attempt * (1 + random.random()))
        raise AssertionError("unreachable")  # pragma: no cover


# --- one request --------------------------------------------------------------------------------


@dataclass
class Deps:
    ledger: Ledger
    bedrock: Any
    retrieval: Callable[[Any], retrieve.Deps]  # the metered client -> retrieve's dependencies
    answer_model: str
    embed_model: str
    clock: Callable[[], float] = time.monotonic
    now: Callable[[], datetime] = lambda: datetime.now(UTC)


def _response(status: int, content_type: str, body: str) -> dict[str, Any]:
    return {
        "statusCode": status,
        "headers": {
            "content-type": content_type,
            "content-security-policy": CSP,
            "x-content-type-options": "nosniff",
            "x-frame-options": "DENY",
            "referrer-policy": "no-referrer",
            "x-robots-tag": "noindex",
            "cache-control": "no-store",
        },
        "body": body,
    }


def _json(status: int, body: dict[str, Any]) -> dict[str, Any]:
    return _response(status, "application/json; charset=utf-8", json.dumps(body, ensure_ascii=False))


def read_question(event: dict[str, Any]) -> str:
    """The one field a visitor sends. Every other field is dropped here, unread."""
    bad = Refused(400, "error", "Send a question as JSON.")
    raw = event.get("body") or ""
    if not isinstance(raw, str) or len(raw) > 2 * MAX_BODY_BYTES:
        raise Refused(413, "error", "That is too long.")
    try:
        data = (base64.b64decode(raw, validate=True) if event.get("isBase64Encoded")
                else raw.encode("utf-8"))
        if len(data) > MAX_BODY_BYTES:
            raise Refused(413, "error", "That is too long.")
        body = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise bad from None
    question = body.get("question") if isinstance(body, dict) else None
    if not isinstance(question, str):
        raise bad
    question = question.strip()
    if not 1 <= len(question) <= MAX_QUESTION:
        raise Refused(400, "error", f"A question is 1 to {MAX_QUESTION} characters.")
    try:
        question.encode("utf-8")  # JSON can spell half of a character, which is not text
    except UnicodeEncodeError:
        raise bad from None
    return question


def _source(passage: dict[str, Any]) -> dict[str, Any]:
    """How the page names a cited passage: a paper with its DOI link, or a sample session."""
    meta = passage["meta"]
    if passage["source"] == "paper":
        number = passage["id"].rpartition("#")[2]
        return {"text": f"{meta['first_author']} ({meta['year']}). {meta['title']}. Passage {number}",
                "link": "https://doi.org/" + quote(meta["doi"], safe="/")}
    return {"text": f"Sample session, {date.fromisoformat(meta['date']):%d/%m/%Y}", "link": None}


def _reply(result: dict[str, Any], passages: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {p["id"]: p for p in passages}
    return {
        "state": "refused" if result["refused"] else "answer",
        "answer": [{"sentence": s["sentence"],
                    "citations": [_source(by_id[i]) for i in s["citations"]]}
                   for s in result["answer"]],
    }


def ask(event: dict[str, Any], deps: Deps) -> dict[str, Any]:
    start = deps.clock()
    question = read_question(event)
    # API Gateway's own record of who connected. No header is read: a visitor can write those.
    source_ip = event["requestContext"]["http"]["sourceIp"]
    rows = deps.ledger.reserve(deps.now(), source_ip)
    meter = Meter(deps.bedrock, deps.answer_model, deps.embed_model, RESERVE, deps.clock, start)
    try:
        found = retrieve.retrieve({"question": question}, deps.retrieval(meter))
        result = answer(question, found, meter, deps.answer_model)
    finally:
        try:
            deps.ledger.settle(rows, meter.spent)
        except Exception as exc:  # the whole reservation stays: an overcount
            log.error("not settled: %s", _where(exc))
    return _reply(result, found["passages"])


def _where(exc: BaseException) -> str:
    """The error's type, AWS code and place. Never its message, which can hold the question."""
    code = exc.response.get("Error", {}).get("Code", "") if isinstance(exc, ClientError) else ""
    frames = traceback.extract_tb(exc.__traceback__)
    return " ".join([type(exc).__name__, code,
                     *(f"{PurePath(f.filename).name}:{f.lineno}" for f in frames[-4:])])


def handle(event: dict[str, Any], deps: Deps | None) -> dict[str, Any]:
    """``deps`` is None when the configuration cannot be read: the page is closed, nothing runs."""
    http = (event.get("requestContext") or {}).get("http") or {}
    route = (http.get("method"), event.get("rawPath"))
    if route == ("GET", "/"):
        try:
            is_open = deps is not None and deps.ledger.is_open()
        except Exception as exc:
            log.error("switch not read: %s", _where(exc))
            is_open = False
        return _response(200, "text/html; charset=utf-8", PAGE if is_open else CLOSED_PAGE)
    if route != ("POST", "/ask"):
        known = route[1] in ("/", "/ask")
        return _json(405 if known else 404, {"state": "error", "message": "There is nothing here."})
    try:
        if deps is None:
            raise Refused(503, "closed", "The coach is closed for now.")
        # Another site's page may not spend its readers' questions.
        if (event.get("headers") or {}).get("sec-fetch-site") == "cross-site":
            raise Refused(400, "error", "Ask from the coach's own page.")
        return _json(200, ask(event, deps))
    except Refused as exc:
        return _json(exc.status, {"state": exc.state, "message": exc.message})
    except Exception as exc:
        log.error("ask failed: %s", _where(exc))
        return _json(500, {"state": "error",
                           "message": "The coach could not answer. Please try again in a minute."})


def _nano(usd: str) -> int:
    """A positive, finite USD amount as nano-dollars; anything else raises."""
    amount = int(Decimal(usd) * NANO)
    if amount <= 0:
        raise ValueError("a cap must be above zero")
    return amount


@functools.cache
def _deps_from_env() -> Deps:
    """Built once per warm container; raises when any setting is missing or is not a number."""
    import boto3
    from botocore.config import Config

    env = os.environ
    ledger = Ledger(
        client=boto3.client("dynamodb", config=Config(
            connect_timeout=2, read_timeout=3, retries={"total_max_attempts": 2})),
        table=env["GC_PUBLIC_TABLE"],
        month_cap=_nano(env["GC_MONTH_CAP_USD"]),
        day_cap=_nano(env["GC_DAY_CAP_USD"]),
        visitor_daily=int(env["GC_VISITOR_DAILY"]),
    )
    stores = Config(connect_timeout=2, read_timeout=4, retries={"total_max_attempts": 2})
    s3, s3vectors = boto3.client("s3", config=stores), boto3.client("s3vectors", config=stores)
    index = VectorIndex(s3vectors, env["GC_VECTOR_BUCKET"], env["GC_INDEX"])
    bucket, min_similarity = env["GC_BUCKET"], float(env["GC_MIN_SIMILARITY"])
    answer_model, embed_model = env["GC_ANSWER_MODEL"], env["GC_EMBED_MODEL"]
    return Deps(
        ledger=ledger,
        # One attempt: a retry of a call that timed out would be billed twice and counted once.
        bedrock=boto3.client("bedrock-runtime", config=Config(
            connect_timeout=2, read_timeout=READ_S, retries={"total_max_attempts": 1})),
        retrieval=lambda bedrock: retrieve.Deps(
            s3=s3, bucket=bucket, bedrock=bedrock, embed_model=embed_model,
            plan_model=answer_model, index=index, min_similarity=min_similarity),
        answer_model=answer_model,
        embed_model=embed_model,
    )


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    """Lambda entry point (``gym_coach.public.handler``)."""
    try:
        deps = _deps_from_env()
    except Exception as exc:
        log.error("not configured: %s", _where(exc))
        deps = None
    return handle(event or {}, deps)

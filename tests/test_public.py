"""The public page: what a stranger may ask, see and spend. Fakes only, no network and no AWS."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import logging
import re
import threading
from datetime import UTC, datetime
from pathlib import Path

import botocore.session
import pytest
from botocore.exceptions import ClientError, ReadTimeoutError
from botocore.validate import validate_parameters

from gym_coach import history, logfacts, public, retrieve
from gym_coach.chunk import MAX_CHARS, sessions
from gym_coach.models import Chunk
from gym_coach.page import CLOSED_PAGE, CSP, EXAMPLES, PAGE
from gym_coach.prompts import REFUSAL
from tests.test_retrieve import (
    EMBED,
    MIN_SIM,
    FakeBedrock,
    FakeIndex,
    FakeS3,
    jsonl,
    text_reply,
    tool_reply,
)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
MODEL = "test.answer-model:0"
NOW = datetime(2026, 12, 31, 12, 0, tzinfo=UTC)
MONTH, DAY = "month:2026-12", "day:2026-12-31"
IP = "203.0.113.7"
QUESTION = "How long should I rest?"
SESSIONS = sessions(FIXTURES / "sample-workouts.csv", FIXTURES / "sample-sets.csv")[0]
PAPER = Chunk(
    id="doi:10.1000/rest.1#3", source="paper", text="Longer rest gave slightly more growth.",
    meta={"doi": "10.1000/rest.1", "row": "A1", "title": "Give it a <rest>", "first_author": "Singer A",
          "year": 2024, "section": "Results"})
PLAN = tool_reply({"kind": "evidence", "query": "rest"}, tokens=(2000, 60))
CITED = text_reply(f"Longer rest gave slightly more growth [{PAPER.id}].", tokens=(7000, 200))


DYNAMODB = botocore.session.get_session().get_service_model("dynamodb")


class FakeDynamo:
    """The table: one lock, the exact expressions the ledger sends, all or nothing. Every request
    is checked against botocore's own model of DynamoDB."""

    def __init__(self, switch: dict | None = None) -> None:
        self.items: dict[str, dict] = {}
        if switch is not None:
            self.items["switch"] = {"pk": {"S": "switch"}, "state": switch}
        self.lock = threading.Lock()
        self.down: set[str] = set()  # operations that fail
        self.conflicts = 0  # transactions to cancel as conflicting first
        self.tokens: list[str] = []
        self.calls: list[str] = []
        self.before_write = lambda: None

    def _call(self, name: str, request: dict) -> None:
        validate_parameters(request, DYNAMODB.operation_model(name).input_shape)
        self.calls.append(name)
        if name in self.down:
            raise ClientError({"Error": {"Code": "ResourceNotFoundException", "Message": "x"}}, name)

    def get_item(self, **kw) -> dict:
        self._call("GetItem", kw)
        assert kw["ConsistentRead"] is True
        item = self.items.get(kw["Key"]["pk"]["S"])
        return {"Item": item} if item else {}

    def batch_get_item(self, **kw) -> dict:
        self._call("BatchGetItem", kw)
        ((table, ask),) = kw["RequestItems"].items()
        assert ask["ConsistentRead"] is True
        found = [dict(self.items[k["pk"]["S"]]) for k in ask["Keys"] if k["pk"]["S"] in self.items]
        return {"Responses": {table: found}, "UnprocessedKeys": {}}

    def put_item(self, **kw) -> dict:
        self._call("PutItem", kw)
        self.items[kw["Item"]["pk"]["S"]] = kw["Item"]
        return {}

    def transact_write_items(self, **kw) -> dict:
        self.before_write()
        with self.lock:
            self._call("TransactWriteItems", kw)
            self.tokens.append(kw["ClientRequestToken"])
            if self.conflicts:
                self.conflicts -= 1
                self._cancel(["TransactionConflict"] + ["None"] * (len(kw["TransactItems"]) - 1))
            updates = [i["Update"] for i in kw["TransactItems"]]
            codes = ["None" if self._holds(u) else "ConditionalCheckFailed" for u in updates]
            if set(codes) != {"None"}:
                self._cancel(codes)
            for u in updates:
                self._apply(u)
            return {}

    @staticmethod
    def _cancel(codes: list[str]) -> None:
        raise ClientError({"Error": {"Code": "TransactionCanceledException", "Message": "x"},
                           "CancellationReasons": [{"Code": c} for c in codes]},
                          "TransactWriteItems")

    def _number(self, u: dict) -> tuple[str, str, int | None]:
        key, attr = u["Key"]["pk"]["S"], u["ExpressionAttributeNames"]["#a"]
        held = self.items.get(key, {}).get(attr)
        return key, attr, None if held is None else int(held["N"])

    def _holds(self, u: dict) -> bool:
        key, _, n = self._number(u)
        value = {k: int(v["N"]) for k, v in u["ExpressionAttributeValues"].items()}
        if u["ConditionExpression"] == "attribute_not_exists(pk) OR #a <= :room":
            return key not in self.items or (n is not None and n <= value[":room"])
        assert u["ConditionExpression"] == "#a >= :back"
        return n is not None and n >= value[":back"]

    def _apply(self, u: dict) -> None:
        key, attr, n = self._number(u)
        value = {k: int(v["N"]) for k, v in u["ExpressionAttributeValues"].items()}
        item = self.items.setdefault(key, {"pk": {"S": key}})
        if u["UpdateExpression"] == "SET #e = :e ADD #a :n":
            item[attr] = {"N": str((n or 0) + value[":n"])}
            item[u["ExpressionAttributeNames"]["#e"]] = {"N": str(value[":e"])}
        else:
            assert u["UpdateExpression"] == "SET #a = #a - :back"
            item[attr] = {"N": str(n - value[":back"])}

    def set(self, key: str, attr: str, n: int) -> None:
        self.items[key] = {"pk": {"S": key}, attr: {"N": str(n)}}

    def spent(self, key: str = DAY) -> int:
        return int(self.items.get(key, {}).get("spent", {"N": "0"})["N"])


OPEN = {"S": "open"}


def make(replies=None, switch=OPEN, hits=((PAPER, 0.8),), sample=None, **limits):
    """``(deps, table, bedrock)`` over the ten sample sessions and one paper."""
    history._CACHE.clear()
    s3 = FakeS3()
    s3.objects["chunks/hevy.jsonl"] = jsonl(SESSIONS if sample is None else sample)
    s3.etags["chunks/hevy.jsonl"] = '"e"'
    table = FakeDynamo(switch)
    bedrock = FakeBedrock(replies if replies is not None else [PLAN, CITED])
    caps = {"month_cap": 10 * public.NANO, "day_cap": public.NANO, "visitor_daily": 10} | limits
    deps = public.Deps(
        ledger=public.Ledger(client=table, table="t-public", sleep=lambda s: None, **caps),
        bedrock=bedrock,
        retrieval=lambda client: retrieve.Deps(
            s3=s3, bucket="test-public", bedrock=client, embed_model=EMBED, plan_model=MODEL,
            index=FakeIndex(list(hits)), min_similarity=MIN_SIM, today=lambda: NOW.date()),
        answer_model=MODEL, embed_model=EMBED, clock=lambda: 0.0, now=lambda: NOW)
    return deps, table, bedrock


def event(body=None, method="POST", path="/ask", ip=IP, **more) -> dict:
    if body is None and method == "POST":
        body = {"question": QUESTION}
    return {"version": "2.0", "rawPath": path, "headers": {"content-type": "application/json"},
            "requestContext": {"http": {"method": method, "path": path, "sourceIp": ip}},
            "body": body if isinstance(body, str) else json.dumps(body), "isBase64Encoded": False,
            **more}


def post(deps, *args, **kw) -> tuple[int, dict]:
    out = public.handle(event(*args, **kw), deps)
    assert out["headers"]["content-type"].startswith("application/json")
    return out["statusCode"], json.loads(out["body"])


def cost(tokens_in: int, tokens_out: int, embed: int) -> int:
    return tokens_in * 1100 + tokens_out * 5500 + embed * 21


# --- a normal question --------------------------------------------------------------------------


def test_a_question_gets_a_cited_answer_and_costs_exactly_what_the_models_reported():
    deps, table, bedrock = make()
    assert public.handle(event(method="GET", path="/"), deps)["body"] == PAGE
    status, reply = post(deps)
    assert status == 200
    assert reply == {"state": "answer", "answer": [{
        "sentence": "Longer rest gave slightly more growth.",
        "citations": [{"text": "Singer A (2024). Give it a <rest>. Passage 3",
                       "link": "https://doi.org/10.1000/rest.1"}]}]}
    assert len(bedrock.converse_calls) == 2 and len(bedrock.embed_calls) == 1
    real = cost(2000 + 7000, 60 + 200, 7)
    assert table.spent(DAY) == table.spent(MONTH) == real < public.RESERVE
    (visitor,) = [v for k, v in table.items.items() if k.startswith("visitor:")]
    assert visitor["asked"] == {"N": "1"}
    # Two days for the visitor, over a year for the totals.
    assert int(visitor["expires"]["N"]) == int(NOW.timestamp()) + 2 * 86400
    assert int(table.items[MONTH]["expires"]["N"]) > int(NOW.timestamp()) + 365 * 86400


def test_a_sample_session_is_cited_by_its_date_with_no_link():
    s = next(c for c in SESSIONS if c.meta["date"] == "2024-04-01")
    deps, _, _ = make([tool_reply({"kind": "history", "since": "2024-04-01", "until": "2024-04-01",
                                   "query": "q"}), text_reply(f"You pressed 55 kg [{s.id}].")])
    _, reply = post(deps)
    assert reply["answer"][0]["citations"] == [{"text": "Sample session, 01/04/2024", "link": None}]


def test_a_refusal_reads_as_one_and_is_settled():
    deps, table, _ = make([PLAN], hits=())
    status, reply = post(deps)
    assert (status, reply["state"]) == (200, "refused")
    assert reply["answer"] == [{"sentence": f"{REFUSAL}.", "citations": []}]
    assert table.spent() == cost(2000, 60, 7)


def test_the_reservation_is_held_while_the_model_works():
    seen = []
    deps, table, _ = make(lambda kw: seen.append((table.spent(DAY), table.spent(MONTH))) or (
        PLAN if "toolConfig" in kw else CITED))
    post(deps)
    assert seen == [(public.RESERVE, public.RESERVE)] * 2


# --- no model call ------------------------------------------------------------------------------


def refuse(deps, table, bedrock, status, state, **kw) -> str:
    before = json.dumps(table.items, sort_keys=True)
    got, reply = post(deps, **kw)
    assert (got, reply["state"]) == (status, state), reply
    assert bedrock.converse_calls == [] and bedrock.embed_calls == []
    assert json.dumps(table.items, sort_keys=True) == before
    return reply["message"]


@pytest.mark.parametrize("switch", [
    None, {"S": "closed"}, {"S": "OPEN"}, {"S": "open "}, {"S": ""}, {"BOOL": True}, {"N": "1"}])
def test_anything_but_exactly_open_is_closed(switch):
    deps, table, bedrock = make(switch=switch)
    assert "closed" in refuse(deps, table, bedrock, 503, "closed")
    page = public.handle(event(method="GET", path="/"), deps)
    assert page["statusCode"] == 200 and page["body"] == CLOSED_PAGE
    assert '<body class="closed">' in CLOSED_PAGE and '<body class="closed">' not in PAGE


@pytest.mark.parametrize("key, cap, word", [(DAY, 1, "later or tomorrow"), (MONTH, 10, "month")])
def test_a_spending_cap_holds_to_the_last_nano_dollar(key, cap, word):
    deps, table, bedrock = make()
    table.set(key, "spent", cap * public.NANO - public.RESERVE + 1)
    assert word in refuse(deps, table, bedrock, 429, "limit")
    table.set(key, "spent", cap * public.NANO - public.RESERVE)
    assert post(deps)[0] == 200


@pytest.mark.parametrize("key, cap", [(DAY, 1), (MONTH, 10)])
def test_the_transaction_alone_holds_each_cap(key, cap):
    """The total moves after the first read: only the condition on the write can stop this one."""
    deps, table, bedrock = make()
    table.before_write = lambda: table.set(key, "spent", cap * public.NANO - public.RESERVE + 1)
    assert post(deps)[0] == 429 and bedrock.converse_calls == []
    assert not [k for k in table.items if k.startswith("visitor:")]  # nothing was half written


def test_the_eleventh_question_of_a_day_is_refused():
    deps, table, bedrock = make(lambda kw: PLAN if "toolConfig" in kw else CITED,
                                day_cap=10 * public.NANO)
    assert [post(deps)[0] for _ in range(10)] == [200] * 10
    bedrock.converse_calls.clear(), bedrock.embed_calls.clear()
    assert "questions" in refuse(deps, table, bedrock, 429, "limit")
    assert post(deps, ip="203.0.113.8")[0] == 200


@pytest.mark.parametrize("limits", [
    {"day_cap": public.RESERVE - 1}, {"month_cap": 1}, {"visitor_daily": 0}])
def test_a_limit_under_one_question_lets_none_through_on_a_fresh_table(limits):
    refuse(*make(**limits), 429, "limit")


@pytest.mark.parametrize("operation", ["BatchGetItem", "TransactWriteItems"])
def test_a_table_error_means_no_model_call(operation):
    deps, table, bedrock = make()
    table.down.add(operation)
    refuse(deps, table, bedrock, 500, "error")


def test_a_half_answered_or_broken_table_means_no_model_call():
    deps, table, bedrock = make()
    table.items[DAY] = {"pk": {"S": DAY}, "spent": {"S": "lots"}}
    refuse(deps, table, bedrock, 500, "error")
    del table.items[DAY]
    table.batch_get_item = lambda **kw: {
        "Responses": {"t-public": [table.items["switch"]]},
        "UnprocessedKeys": {"t-public": {"Keys": [{"pk": {"S": DAY}}]}}}
    refuse(deps, table, bedrock, 500, "error")


def test_an_unreadable_switch_shows_the_closed_page():
    deps, table, _ = make()
    table.down.add("GetItem")
    assert public.handle(event(method="GET", path="/"), deps)["body"] == CLOSED_PAGE


SETTINGS = {
    "GC_BUCKET": "b", "GC_VECTOR_BUCKET": "v", "GC_INDEX": "i", "GC_EMBED_MODEL": "e",
    "GC_ANSWER_MODEL": "a", "GC_MIN_SIMILARITY": "0.35", "GC_PUBLIC_TABLE": "t",
    "GC_MONTH_CAP_USD": "10", "GC_DAY_CAP_USD": "1", "GC_VISITOR_DAILY": "10",
}


@pytest.fixture
def env(monkeypatch):
    # Made-up keys, or boto3 looks for real ones on the network.
    fake = {"AWS_DEFAULT_REGION": "eu-north-1", "AWS_ACCESS_KEY_ID": "testing",
            "AWS_SECRET_ACCESS_KEY": "testing"}
    for k, v in {**SETTINGS, **fake}.items():
        monkeypatch.setenv(k, v)
    public._deps_from_env.cache_clear()
    yield monkeypatch
    public._deps_from_env.cache_clear()


def test_the_settings_become_limits_and_a_model_call_is_never_retried(env):
    deps = public._deps_from_env()
    assert (deps.ledger.month_cap, deps.ledger.day_cap) == (10 * public.NANO, public.NANO)
    assert deps.ledger.visitor_daily == 10 and deps.ledger.table == "t"
    config = deps.bedrock.meta.config
    assert config.retries["total_max_attempts"] == 1
    assert public.START_BY_S + config.read_timeout + config.connect_timeout <= 28
    made = deps.retrieval("metered")
    assert made.bedrock == "metered" and made.rerank_kind is None and made.bucket == "b"


@pytest.mark.parametrize("name, value", [
    *((name, None) for name in SETTINGS), ("GC_DAY_CAP_USD", "NaN"),
    ("GC_DAY_CAP_USD", "Infinity"), ("GC_MONTH_CAP_USD", "0"), ("GC_MONTH_CAP_USD", "-1"),
    ("GC_DAY_CAP_USD", ""), ("GC_VISITOR_DAILY", "many")])
def test_a_missing_or_broken_setting_closes_the_page(env, name, value):
    env.delenv(name) if value is None else env.setenv(name, value)
    assert public.handler(event(method="GET", path="/"))["body"] == CLOSED_PAGE
    assert public.handler(event())["statusCode"] == 503


# --- two at once --------------------------------------------------------------------------------


def test_two_questions_at_the_edge_of_the_cap_let_one_through():
    deps, table, bedrock = make(lambda kw: PLAN if "toolConfig" in kw else CITED)
    table.set(DAY, "spent", public.NANO - public.RESERVE)  # room for exactly one
    both_read = threading.Barrier(2)
    write = threading.local()

    def wait_once():
        if not getattr(write, "done", False):  # the reservation, not the settlement after it
            write.done = True
            both_read.wait(timeout=10)

    table.before_write = wait_once
    got = []
    threads = [threading.Thread(target=lambda i=i: got.append(post(deps, ip=f"203.0.113.{i}")[0]))
               for i in (1, 2)]
    [t.start() for t in threads]
    [t.join(timeout=20) for t in threads]
    assert sorted(got) == [200, 429]
    assert len(bedrock.converse_calls) == 2  # one plan and one answer
    assert table.spent() <= public.NANO


def test_a_conflict_is_tried_again_with_the_same_token():
    deps, table, _ = make()
    table.conflicts = 2
    assert post(deps)[0] == 200
    assert len(set(table.tokens[:3])) == 1 and len(set(table.tokens)) == 2


def test_conflicts_without_end_mean_no_model_call():
    deps, table, bedrock = make()
    table.conflicts = 99
    refuse(deps, table, bedrock, 500, "error")
    assert len(table.tokens) == public.TRIES


# --- mistakes only overcount --------------------------------------------------------------------


def test_a_call_that_fails_is_charged_at_its_worst():
    def boom(kw):
        if "toolConfig" in kw:
            return PLAN
        raise ReadTimeoutError(endpoint_url="x")

    deps, table, _ = make(boom)
    assert post(deps)[0] == 500
    known = cost(2000, 60, 7)
    assert known + 1500 * 5500 < table.spent() < public.RESERVE


def test_a_reply_that_does_not_say_what_it_used_is_charged_at_its_worst():
    silent = {k: v for k, v in PLAN.items() if k != "usage"}
    deps, table, _ = make([silent])
    assert post(deps)[0] == 500 and table.spent() > 300 * 5500


def test_a_settlement_that_fails_leaves_the_whole_reservation():
    deps, table, _ = make()
    writes = []

    def second_fails():
        writes.append(1)
        if len(writes) == 2:
            table.down.add("TransactWriteItems")

    table.before_write = second_fails
    assert post(deps)[0] == 200  # the visitor still gets the answer that was paid for
    assert table.spent(DAY) == table.spent(MONTH) == public.RESERVE


def test_an_answer_that_ends_after_midnight_settles_the_day_it_was_reserved_on():
    deps, table, _ = make()
    times = [datetime(2026, 12, 31, 23, 59, 59, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)]
    deps.now = lambda: times.pop(0) if len(times) > 1 else times[0]
    post(deps)
    assert table.spent(DAY) == table.spent(MONTH) == cost(9000, 260, 7)
    assert "day:2027-01-01" not in table.items


def meter(replies=(), limit=public.RESERVE, now=0.0):
    client = FakeBedrock(list(replies))
    return public.Meter(client, MODEL, EMBED, limit, lambda: now, 0.0), client


CALL = {"modelId": MODEL, "system": [{"text": "s"}], "messages": [],
        "inferenceConfig": {"maxTokens": 100, "temperature": 0}}


def test_the_meter_never_makes_a_call_it_cannot_afford_price_or_finish():
    for m, client in (meter(limit=100 * 5500), meter(now=public.START_BY_S + 1)):
        with pytest.raises(public.OverBudget):
            m.converse(**CALL)
        assert client.converse_calls == [] and m.spent == 0
    m, client = meter()
    with pytest.raises(public.OverBudget):
        m.converse(**{**CALL, "modelId": "a.dearer-model"})
    with pytest.raises(public.OverBudget):
        m.invoke_model(modelId="a.dearer-model", body="{}")
    assert client.converse_calls == [] and client.embed_calls == []


# --- the reservation ----------------------------------------------------------------------------


def test_the_prices_are_the_recorded_ones():
    prices = json.loads((ROOT / "eval" / "prices.json").read_text(encoding="utf-8"))
    haiku = prices["eu.anthropic.claude-haiku-4-5-20251001-v1:0"]
    per_token = lambda per_1k: round(per_1k * public.NANO / 1000)
    assert public.IN_PRICE == per_token(haiku["input_per_1k"]) == 1100
    assert public.OUT_PRICE == per_token(haiku["output_per_1k"]) == 5500
    assert public.EMBED_PRICE == per_token(prices["embed"]["per_1k_tokens"]) == 21


@pytest.mark.parametrize("text, least", [
    ("a" * 100, 50), ("1" * 100, 100), ("&" * 100, 100), ("é" * 100, 200), ("训" * 100, 300),
    ("💪" * 100, 400)])
def test_a_token_is_counted_per_two_letters_and_per_byte_of_anything_dearer(text, least):
    assert public.most_tokens(text) == least >= len(text) / 2


def test_the_reservation_covers_the_dearest_answer_there_can_be():
    """Twenty of the longest passages the chunker makes, the dearest question, the real lift list,
    a full plan, an uncited full-length reply and a second one: every call is allowed, and the
    worst case of all of them together is within the reservation."""
    prose = ("Longer rest gave slightly more growth in trained lifters. " * 60)[:MAX_CHARS]
    long = [Chunk(id=f"doi:10.1186/s40798-023-00554-y#{n}", source="paper", text=prose,
                  meta={**PAPER.meta, "doi": "10.1186/s40798-023-00554-y"}) for n in range(1, 21)]
    uncited = ("Rest is good for growth in all lifters. " * 200)[:6000]  # 1,500 tokens or more
    asked = []

    def dearest(kw):
        asked.append(kw)
        return text_reply(uncited) if "toolConfig" not in kw else tool_reply(
            {"kind": "evidence", "query": "rest"})

    deps, _, _ = make(dearest, hits=[(c, 0.9) for c in long])
    worst = []
    hold = public.Meter._hold
    for question in ("'" * 300, "&" * 300, "💪" * 300):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(public.Meter, "_hold", lambda self, model, priced, most: (
                worst.append(most), hold(self, model, priced, most))[1])
            status, reply = post(deps, {"question": question}, ip=f"203.0.113.{len(worst)}")
        assert (status, reply["state"]) == (200, "refused")
        assert len(asked) == 3 and len(worst) == 4  # plan, embedding and two answers
        assert "".join(p["text"] for p in asked[1]["messages"][0]["content"]).count("<passage ") == 20
        assert sum(worst) <= public.RESERVE
        asked.clear(), worst.clear()


def test_the_reservation_has_room_for_the_records_of_every_sample_lift():
    newest_first = sorted(SESSIONS, key=lambda c: c.meta["date"], reverse=True)
    facts = logfacts.build(newest_first, history.lift_names(SESSIONS), "2023-01-01", "2026-12-31")
    facts["shown"] = len(SESSIONS)
    text = html.escape(logfacts.as_text(facts), quote=True)
    assert len(facts["lifts"]) == 23
    assert 0.8 * public.FACTS < public.most_tokens(text) < public.FACTS


def test_the_reservation_is_the_sum_it_says_and_fits_the_day_five_times():
    assert public.PASSAGES == 20 * 2000 and 2000 > MAX_CHARS / 2
    assert public.QUESTION == public.most_tokens("&#x27;" * 300)
    names = history.lift_names(SESSIONS)
    assert public.most_tokens("\n".join(names)) + 2 * len(names) < public.LIFTS
    assert public.MODEL_OUT == 300 + 2 * 1500
    tokens = public.PLAN_IN + public.ANSWER_IN + public.SECOND_IN
    assert public.RESERVE == tokens * 1100 + 3300 * 5500 + 6 * 8192 * 21
    # Dearer than ten times a typical answer (USD 0.0122), and a small part of the day.
    assert 0.12 * public.NANO < public.RESERVE < public.NANO / 5


# --- who is asking ------------------------------------------------------------------------------


def test_no_header_changes_who_is_counted():
    deps, table, _ = make(lambda kw: PLAN if "toolConfig" in kw else CITED)
    for n in range(3):
        fake = f"198.51.100.{n}"
        post(deps, headers={"x-forwarded-for": fake, "forwarded": f"for={fake}", "x-real-ip": fake})
    (key,) = [k for k in table.items if k.startswith("visitor:")]
    assert table.items[key]["asked"] == {"N": "3"}


def test_a_visitor_is_a_hash_of_the_day_and_an_ipv6_home_is_one_visitor():
    key = lambda ip, now=NOW: public.visitor_key(now, ip)
    assert re.fullmatch(r"visitor:[0-9a-f]{64}", key(IP)) and IP not in key(IP)
    assert key("2001:db8:1:2::1") == key("2001:db8:1:2:ffff:eeee:dddd:cccc")
    assert key("2001:db8:1:2::1") != key("2001:db8:1:3::1")
    assert key(f"::ffff:{IP}") == key(IP) != key("203.0.113.8")
    assert key(IP) != key(IP, datetime(2027, 1, 1, tzinfo=UTC))


@pytest.mark.parametrize("ip", ["", None, "nonsense"])
def test_a_visitor_with_no_address_is_not_answered(ip):
    deps, table, bedrock = make()
    refuse(deps, table, bedrock, 500, "error", ip=ip)


# --- the input ----------------------------------------------------------------------------------


@pytest.mark.parametrize("body, status", [
    ("", 400), ("{", 400), ("[]", 400), ('"q"', 400), ("null", 400), ("[" * 4000, 400),
    ({}, 400), ({"question": None}, 400), ({"question": 7}, 400), ({"question": ["a"]}, 400),
    ({"question": ""}, 400), ({"question": " \n\t "}, 400), ({"question": "a" * 301}, 400),
    ('{"question": "\\ud83d"}', 400), ('{"question": "\ud83d"}', 400),
    ({"question": "a", "pad": "x" * 4096}, 413), ('{"question": "a"}' + " " * 9000, 413)])
def test_bad_input_is_refused_plainly_and_touches_nothing(body, status):
    deps, table, bedrock = make()
    message = refuse(deps, table, bedrock, status, "error", body=body)
    assert table.calls == [] and len(message) < 80


def test_a_question_of_exactly_300_characters_is_asked():
    deps, _, bedrock = make()
    assert post(deps, {"question": "é" * 300})[0] == 200
    assert "é" * 300 in bedrock.converse_calls[0]["messages"][0]["content"][0]["text"]


def test_base64_bodies_are_read_and_held_to_the_same_size():
    encode = lambda b: base64.b64encode(b).decode()
    deps, _, _ = make()
    assert post(deps, encode(json.dumps({"question": "a"}).encode()), isBase64Encoded=True)[0] == 200
    big = json.dumps({"question": "a", "pad": "x" * 4096}).encode()
    for bad, status in ((encode(big), 413), ("%%%", 400), (encode(b"\xff{}"), 400)):
        assert post(deps, bad, isBase64Encoded=True)[0] == status


def test_every_field_but_the_question_is_dropped(monkeypatch):
    seen = []
    real = retrieve.retrieve
    monkeypatch.setattr(retrieve, "retrieve", lambda e, d: seen.append(e) or real(e, d))
    deps, _, bedrock = make()
    status, _ = post(deps, {
        "question": QUESTION, "kind": "history", "rerank": True, "top_k": 500, "since": "2001-01-01",
        "until": "2030-01-01", "exercise": "squat", "bucket": "private"})
    assert status == 200 and seen == [{"question": QUESTION}]
    assert len(bedrock.converse_calls) == 2  # the plan and the answer: no reranker


@pytest.mark.parametrize("method, path, status", [
    ("GET", "/ask", 405), ("PUT", "/ask", 405), ("DELETE", "/ask", 405), ("POST", "/", 405),
    ("GET", "/admin", 404), ("POST", "/ask/", 404), (None, None, 404)])
def test_only_two_routes_exist(method, path, status):
    deps, table, bedrock = make()
    got, _ = post(deps, {"question": "a"}, method=method, path=path)
    assert got == status and table.calls == [] and bedrock.converse_calls == []


def test_an_event_with_nothing_in_it_is_refused():
    assert public.handle({}, make()[0])["statusCode"] == 404


def test_another_site_cannot_spend_its_readers_questions():
    deps, table, bedrock = make()
    refuse(deps, table, bedrock, 400, "error", headers={"sec-fetch-site": "cross-site"})
    assert post(deps, headers={"sec-fetch-site": "same-origin"})[0] == 200


# --- what is said and kept ----------------------------------------------------------------------


def test_errors_say_nothing_and_no_log_holds_the_question_or_the_address(caplog):
    caplog.set_level(logging.DEBUG)
    secret = "ZEBRA arn:aws:iam::123456789012:role/x my-bucket"

    def boom(kw):
        raise ClientError({"Error": {"Code": "ValidationException", "Message": secret}}, "Converse")

    deps, table, _ = make(boom)
    out = public.handle(event({"question": f"{secret} question"}), deps)
    assert out["statusCode"] == 500
    assert json.loads(out["body"]) == {
        "state": "error", "message": "The coach could not answer. Please try again in a minute."}
    assert "ClientError ValidationException" in caplog.text and "public.py:" in caplog.text
    for text in (caplog.text, json.dumps(table.items)):
        assert "ZEBRA" not in text and "my-bucket" not in text and IP not in text


def test_the_log_is_silent_for_an_answered_question(caplog):
    caplog.set_level(logging.DEBUG, logger="gym_coach")
    assert post(make()[0])[0] == 200
    assert caplog.text == ""


# --- the page -----------------------------------------------------------------------------------


def test_every_reply_carries_the_security_headers():
    deps, _, _ = make()
    for e in (event(method="GET", path="/"), event(), event("{"), event(path="/nowhere")):
        headers = public.handle(e, deps)["headers"]
        assert headers["content-security-policy"] == CSP
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["referrer-policy"] == "no-referrer"
        assert headers["x-frame-options"] == "DENY"
        assert headers["x-robots-tag"] == "noindex"
        assert headers["cache-control"] == "no-store"
    assert public.handle(event(method="GET", path="/"), deps)["headers"]["content-type"] == (
        "text/html; charset=utf-8")


@pytest.mark.parametrize("page", [PAGE, CLOSED_PAGE])
def test_the_policy_allows_exactly_the_pages_own_script_and_style(page):
    rules = dict(rule.split(" ", 1) for rule in CSP.split("; "))
    for tag, rule in (("script", "script-src"), ("style", "style-src")):
        (text,) = re.findall(rf"<{tag}>(.*?)</{tag}>", page, re.DOTALL)
        digest = base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()
        assert rules[rule] == f"'sha256-{digest}'"
    assert rules["default-src"] == rules["frame-ancestors"] == rules["base-uri"] == "'none'"
    assert "unsafe" not in CSP and "http" not in CSP and "*" not in CSP
    assert not re.search(r"\son\w+=|\sstyle=|<script\s|<iframe|@import|url\(", page)


def test_the_page_says_what_it_is_and_loads_nothing_from_outside():
    text = " ".join(PAGE.split())
    for words in ("<title>Gym coach</title>", '<html lang="en-GB">', '<meta name="robots" content="noindex">',
                  "25 open-access sports-science papers", "ten sample sessions from Samrath's training log",
                  "every sentence cites its source", "the coach refuses to answer", "full log is private",
                  "limited per visitor and are not saved", "not medical advice", 'maxlength="300"',
                  '<label for="question">', 'aria-live="polite"'):
        assert words in text, words
    assert re.findall(r'(?:src|href)="([^"]+)"', PAGE) == [
        "data:,", "https://github.com/samrathsingh302/gym-coach-agent"]
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in PAGE


def test_the_examples_are_the_recorded_questions_that_work():
    demo = (ROOT / "docs" / "demo.md").read_text(encoding="utf-8")
    assert len(EXAMPLES) == 4
    for question in EXAMPLES:
        assert f"## {question}\n" in demo and f">{question}</button>" in PAGE
    assert "2024-04-01" in {c.meta["date"] for c in SESSIONS}

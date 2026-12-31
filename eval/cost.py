"""Cost per 1,000 answers from a real run (plan ticket 7).

    uv run python eval/cost.py --n 100 --set eval/questions.jsonl [--workers 4] [--rerank]
        [--out eval/results/cost.md]

Asks ``--n`` questions (cycling the set) through the local retrieve + answer code of this checkout,
sums each answer's ``usage`` — the answer call(s), the query planner, the embedding and the rerank
stage — and prices every stage from ``eval/prices.json``. Every model id the usage carries must be
priced there (a chat model as a top-level key, the embedding model as ``embed.model_id``, the
rerank model as ``rerank.model_id``); an unpriced id stops the run rather than costing it at zero.
The planner's tokens are priced at the answer model's rates (it is the same model). Refusals are
answers too, so they stay in the average.

The rerank entry (ticket 9a) carries an optional ``kind``: ``bedrock`` (the default) prices
``rerank_calls`` per query at ``rerank.model_id``, and refuses a run whose usage made rerank calls
without reporting that model id (the usage reranked with some other model); ``listwise`` (the
answer model ranks the passages in one Converse call) names that chat model as ``model_id`` and
prices ``rerank_calls`` at 0 — the call's tokens are already in the plan rows at the answer model's
rates (retrieve adds them there) — and the report says so.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from recall import (
    EXIT_EMPTY,
    QUESTION_KEYS,
    Ask,
    EmptySet,
    add_aws_args,
    boto_session,
    command,
    emit,
    load_jsonl,
    local_ask,
    local_deps,
    set_name,
    today_iso,
)

DEFAULT_PRICES = Path(__file__).resolve().parent / "prices.json"
RESERVED = ("embed", "rerank", "source_url", "read_on", "usd_to_gbp", "rate_source", "notes")
USAGE_KEYS = ("input_tokens", "output_tokens", "plan_input_tokens", "plan_output_tokens",
              "embed_tokens", "rerank_calls")
RERANK_KINDS = ("bedrock", "listwise")


class PriceError(ValueError):
    """The prices file is malformed, or a model id in the usage has no price."""


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise PriceError(f"prices: {where} must be a non-negative number, got {value!r}")
    return float(value)


def validate_prices(prices: dict[str, Any]) -> dict[str, Any]:
    """The ``eval/prices.json`` schema: ``{<model_id>: {input_per_1k, output_per_1k}, embed:
    {model_id, per_1k_tokens}, rerank: {model_id, per_1k_queries, kind?}, source_url, read_on,
    usd_to_gbp, rate_source}`` (``per_1k_queries`` optional for a ``listwise`` rerank, whose
    ``model_id`` must be a priced chat model); raises ``PriceError`` naming the first fault."""
    if not isinstance(prices, dict):
        raise PriceError("prices: the file must hold one JSON object")
    for key in ("embed", "rerank", "source_url", "read_on", "usd_to_gbp", "rate_source"):
        if key not in prices:
            raise PriceError(f"prices: missing {key}")
    if not str(prices["source_url"]).startswith("https://"):
        raise PriceError("prices: source_url must be the https page the prices were read from")
    from datetime import date

    try:
        date.fromisoformat(str(prices["read_on"]))
    except ValueError as exc:
        raise PriceError("prices: read_on must be YYYY-MM-DD") from exc
    if _number(prices["usd_to_gbp"], "usd_to_gbp") == 0:
        raise PriceError("prices: usd_to_gbp must be above zero")
    if not str(prices["rate_source"]).strip():
        raise PriceError("prices: rate_source must name the public rate used")
    for stage in ("embed", "rerank"):
        entry = prices[stage]
        if not isinstance(entry, dict) or not entry.get("model_id"):
            raise PriceError(f"prices: {stage}.model_id is required")
    _number(prices["embed"].get("per_1k_tokens"), "embed.per_1k_tokens")
    kind = rerank_kind(prices)
    if kind not in RERANK_KINDS:
        raise PriceError(f"prices: rerank.kind must be one of {', '.join(RERANK_KINDS)}, "
                         f"got {kind!r}")
    if kind == "bedrock" or "per_1k_queries" in prices["rerank"]:
        _number(prices["rerank"].get("per_1k_queries"), "rerank.per_1k_queries")
    chat = [k for k in prices if k not in RESERVED]
    if not chat:
        raise PriceError("prices: no chat model priced (a top-level <model_id> key)")
    for model in chat:
        entry = prices[model]
        if not isinstance(entry, dict):
            raise PriceError(f"prices: {model} must be an object")
        for field in ("input_per_1k", "output_per_1k"):
            _number(entry.get(field), f"{model}.{field}")
    if kind == "listwise" and prices["rerank"]["model_id"] not in chat:
        raise PriceError("prices: rerank.model_id must be a priced chat model for the listwise "
                         f"route, got {prices['rerank']['model_id']!r}")
    return prices


def rerank_kind(prices: dict[str, Any]) -> Any:
    """The rerank entry's route; ``bedrock`` when the entry names none."""
    return prices["rerank"].get("kind", "bedrock")


def load_prices(path: Path) -> dict[str, Any]:
    return validate_prices(json.loads(path.read_text(encoding="utf-8")))


def tally(usages: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The summed usage of the answers, with every model id any of them carried."""
    totals: dict[str, Any] = {k: 0 for k in USAGE_KEYS}
    models: list[str] = []
    for u in usages:
        for k in USAGE_KEYS:
            totals[k] += int(u.get(k, 0))
        models += [m for m in u.get("model_ids", []) if m not in models]
    totals["model_ids"] = models
    return totals


def price(totals: dict[str, Any], prices: dict[str, Any], n: int) -> dict[str, Any]:
    """Per-stage USD for the ``n`` answers, and the totals per 1,000 answers in USD and £."""
    chat_keys = [k for k in prices if k not in RESERVED]
    embed, rerank = prices["embed"], prices["rerank"]
    known = set(chat_keys) | {embed["model_id"], rerank["model_id"]}
    unpriced = [m for m in totals["model_ids"] if m not in known]
    if unpriced:
        raise PriceError(f"no price in prices.json for model id(s): {', '.join(unpriced)}")
    chat = [m for m in totals["model_ids"] if m in chat_keys]
    chat_tokens = sum(totals[k] for k in USAGE_KEYS[:4])
    if chat_tokens and len(chat) != 1:
        raise PriceError(f"answer and planner tokens need exactly one priced chat model in the "
                         f"usage; found {chat or 'none'}")
    if totals["embed_tokens"] and embed["model_id"] not in totals["model_ids"]:
        raise PriceError(f"embed tokens were used but {embed['model_id']} is not in the usage")
    listwise = rerank_kind(prices) == "listwise"
    if totals["rerank_calls"] and rerank["model_id"] not in totals["model_ids"]:
        raise PriceError(
            f"rerank calls were made but the priced rerank model {rerank['model_id']} "
            f"({rerank_kind(prices)}) is not in the usage (model ids: "
            f"{', '.join(totals['model_ids']) or 'none'}): price the rerank model actually used")
    model = chat[0] if chat else None
    rate_in = prices[model]["input_per_1k"] if model else 0.0
    rate_out = prices[model]["output_per_1k"] if model else 0.0
    stages = [
        ("answer input", model, totals["input_tokens"], "tokens", rate_in),
        ("answer output", model, totals["output_tokens"], "tokens", rate_out),
        ("plan input", model, totals["plan_input_tokens"], "tokens", rate_in),
        ("plan output", model, totals["plan_output_tokens"], "tokens", rate_out),
        ("embed", embed["model_id"], totals["embed_tokens"], "tokens", embed["per_1k_tokens"]),
        ("rerank", rerank["model_id"], totals["rerank_calls"], "queries",
         0.0 if listwise else rerank["per_1k_queries"]),
    ]
    notes = [
        f"rerank is listwise on {rerank['model_id']}: its tokens are in the plan input/output "
        "rows at that model's rates, so its calls are priced at 0 per query"
    ] if listwise else []
    rows = [
        {"stage": s, "model": m, "units": u, "unit": unit, "usd": u / 1000 * rate}
        for s, m, u, unit, rate in stages
    ]
    usd = sum(r["usd"] for r in rows)
    per_1000_usd = usd / n * 1000
    return {
        "rows": rows,
        "usd": usd,
        "per_1000_usd": per_1000_usd,
        "per_1000_gbp": per_1000_usd * prices["usd_to_gbp"],
        "tokens": sum(totals[k] for k in USAGE_KEYS[:5]),
        "notes": notes,
    }


def run(questions: Sequence[dict[str, Any]], ask: Ask, n: int, rerank: bool,
        workers: int = 1) -> list[dict]:
    """The usage of n answers in question order. Never price a partial run."""
    def usage(q: dict[str, Any]) -> dict:
        return ask(q["question"], rerank)[1]["usage"]

    batch = itertools.islice(itertools.cycle(questions), n)
    if workers == 1:
        return [usage(q) for q in batch]
    # Keep at most one request per worker in flight so an error stops further paid calls.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(usage, q) for q in itertools.islice(batch, workers)]
        pending = set(futures)
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()  # propagate any error before submitting more work
            for q in itertools.islice(batch, len(done)):
                future = pool.submit(usage, q)
                futures.append(future)
                pending.add(future)
        return [future.result() for future in futures]


def report(name: str, n: int, r: dict[str, Any], prices: dict[str, Any], cmd: str,
           day: str) -> list[str]:
    lines = [
        f"## cost per 1,000 answers — set {name} — {day}",
        "",
        f"command: `{cmd}`",
        f"date: {day}",
        (f"prices: {prices['source_url']} (read {prices['read_on']}); USD→GBP "
        f"{prices['usd_to_gbp']} ({prices['rate_source']})"),
        "",
        (f"cost per 1,000 answers = £{r['per_1000_gbp']:.2f} (USD {r['per_1000_usd']:.2f}) "
        f"from {n} questions, {r['tokens']} tokens"),
        "",
        f"| stage | model | units ({n} answers) | USD ({n} answers) | USD per 1,000 answers |",
        "|---|---|---|---|---|",
    ]
    for row in r["rows"]:
        lines.append(f"| {row['stage']} | {row['model'] or '-'} | {row['units']} {row['unit']} | "
                     f"{row['usd']:.6f} | {row['usd'] / n * 1000:.4f} |")
    lines += [f"note: {note}" for note in r.get("notes", [])]
    return lines


def make_ask(args: argparse.Namespace) -> Ask:
    def build() -> Ask:
        return local_ask(local_deps(args, boto_session(args)), args.answer_model)

    if args.workers == 1:
        return build()
    # local_deps retains the session to create regional rerank clients. Keep it thread-local.
    worker = threading.local()

    def ask(question: str, rerank: bool) -> tuple[dict[str, Any], dict[str, Any]]:
        if not hasattr(worker, "ask"):
            worker.ask = build()
        return worker.ask(question, rerank)

    return ask


def main(
    argv: list[str] | None = None,
    ask_factory: Callable[[argparse.Namespace], Ask] = make_ask,
    today: Callable[[], str] = today_iso,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=100, help="answers to ask (the set is cycled)")
    p.add_argument("--workers", type=int, default=1, choices=range(1, 9),
                   help="concurrent questions sent directly to Bedrock (default 1)")
    p.add_argument("--set", type=Path, required=True, help="a questions jsonl (eval/README.md)")
    p.add_argument("--rerank", action="store_true", help="ask with rerank on")
    p.add_argument("--prices", type=Path, default=DEFAULT_PRICES)
    p.add_argument("--out", type=Path, help="append the report to this markdown file")
    add_aws_args(p)
    args = p.parse_args(argv)
    if args.n < 1:
        p.error("--n must be at least 1")
    try:
        questions = load_jsonl(args.set, QUESTION_KEYS)
    except EmptySet as exc:
        print(f"cost: {exc}", file=sys.stderr)
        return EXIT_EMPTY
    prices = load_prices(args.prices)  # before any question is asked
    usages = run(questions, ask_factory(args), args.n, args.rerank, args.workers)
    result = price(tally(usages), prices, args.n)
    emit(report(set_name(args.set), args.n, result, prices, command("cost.py", argv), today()),
         args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Cost per 1,000 answers from a real run (plan ticket 7).

    uv run python eval/cost.py --n 100 --set eval/questions.jsonl [--rerank] [--out eval/results/cost.md]

Asks ``--n`` questions (cycling the set) through the local retrieve + answer code of this checkout,
sums each answer's ``usage`` — the answer call(s), the query planner, the embedding and the rerank
stage — and prices every stage from ``eval/prices.json``. Every model id the usage carries must be
priced there (a chat model as a top-level key, the embedding model as ``embed.model_id``, the
rerank model as ``rerank.model_id``); an unpriced id stops the run rather than costing it at zero.
The planner's tokens are priced at the answer model's rates (it is the same model). Refusals are
answers too, so they stay in the average.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Callable, Sequence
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


class PriceError(ValueError):
    """The prices file is malformed, or a model id in the usage has no price."""


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise PriceError(f"prices: {where} must be a non-negative number, got {value!r}")
    return float(value)


def validate_prices(prices: dict[str, Any]) -> dict[str, Any]:
    """The ``eval/prices.json`` schema: ``{<model_id>: {input_per_1k, output_per_1k}, embed:
    {model_id, per_1k_tokens}, rerank: {model_id, per_1k_queries}, source_url, read_on,
    usd_to_gbp, rate_source}``; raises ``PriceError`` naming the first fault."""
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
    for stage, field in (("embed", "per_1k_tokens"), ("rerank", "per_1k_queries")):
        entry = prices[stage]
        if not isinstance(entry, dict) or not entry.get("model_id"):
            raise PriceError(f"prices: {stage}.model_id is required")
        _number(entry.get(field), f"{stage}.{field}")
    chat = [k for k in prices if k not in RESERVED]
    if not chat:
        raise PriceError("prices: no chat model priced (a top-level <model_id> key)")
    for model in chat:
        entry = prices[model]
        if not isinstance(entry, dict):
            raise PriceError(f"prices: {model} must be an object")
        for field in ("input_per_1k", "output_per_1k"):
            _number(entry.get(field), f"{model}.{field}")
    return prices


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
         rerank["per_1k_queries"]),
    ]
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
    }


def run(questions: Sequence[dict[str, Any]], ask: Ask, n: int, rerank: bool) -> list[dict]:
    """The ``usage`` of ``n`` answers, cycling the set."""
    return [ask(q["question"], rerank)[1]["usage"]
            for q in itertools.islice(itertools.cycle(questions), n)]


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
    return lines


def make_ask(args: argparse.Namespace) -> Ask:
    return local_ask(local_deps(args, boto_session(args)), args.answer_model)


def main(
    argv: list[str] | None = None,
    ask_factory: Callable[[argparse.Namespace], Ask] = make_ask,
    today: Callable[[], str] = today_iso,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=100, help="answers to ask (the set is cycled)")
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
    usages = run(questions, ask_factory(args), args.n, args.rerank)
    result = price(tally(usages), prices, args.n)
    emit(report(set_name(args.set), args.n, result, prices, command("cost.py", argv), today()),
         args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The step-2 smoke: ask every question of a set through the endpoint and judge it (plan ticket 6
clause (d), built offline by ticket 6a).

    uv run python scripts/smoke.py --questions eval/questions-20.jsonl --out eval/smoke-20.md
        --require-pass 20 [--baseline eval/baseline.json] [--local] [--url URL]

Each question goes through ``ask.py``'s ``ask()`` (a SigV4-signed request to the function URL). The
PASS rule, exactly as the plan writes it:

    PASS = (expect "answer" AND not refused AND every sentence cited AND at least one gold id among
            the citations)
        OR (expect "refuse" AND refused with the exact sentence AND >= 1 nearest passage)

"Every sentence cited" needs at least one sentence (an empty answer cites nothing); "the
citations" are the ids the answer's sentences cite; "the exact sentence" is ``prompts.REFUSAL``
plus its full stop as the answer's first sentence. A request that fails is a FAIL with its error.

The report (``--out``, overwritten) is one markdown table: question, kind, expect, the answer with
its citations inline, the citation labels, refused?, tokens (answer in + out, query plan, embed),
latency, PASS/FAIL and why. The exit code is 0 only when at least ``--require-pass`` questions pass
(default: all of them); 3 on an empty set.

It also writes ``--baseline`` (default ``eval/baseline.json``):
``{set, date, recall_at_5: {off, on: null}, faithfulness_live: null, injections: null}`` — recall@5
from the retrieve step, computed by ``eval/recall.py``'s own ``evaluate()`` (imported, never a
second formula) over the DEPLOYED retrieve Lambda, or this checkout's code with ``--local``.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ask as ask_mod
import recall

from gym_coach.prompts import REFUSAL

EXIT_BELOW = 1
QUESTION_KEYS = ("id", "kind", "question", "expect", "gold")
EXPECTS = ("answer", "refuse")
REFUSAL_SENTENCE = f"{REFUSAL}."

# ask(question) -> (answer_json, latency_ms)
Asker = Callable[[str], tuple[dict[str, Any], int]]


# --- the PASS rule ------------------------------------------------------------------------------


def cited_ids(result: dict[str, Any]) -> list[str]:
    """The ids the answer's sentences cite, first-use order."""
    out: list[str] = []
    for s in result.get("answer") or []:
        out += [i for i in s.get("citations") or [] if i not in out]
    return out


def judge(question: dict[str, Any], result: dict[str, Any]) -> tuple[bool, str]:
    """``(passed, why)`` for one answer JSON under the PASS rule."""
    sentences = result.get("answer") or []
    refused = bool(result.get("refused"))
    if question["expect"] == "answer":
        if refused:
            return False, "refused where an answer was expected"
        if not sentences:
            return False, "no sentence in the answer"
        uncited = [s.get("sentence", "") for s in sentences if not s.get("citations")]
        if uncited:
            return False, f"uncited sentence: {uncited[0]!r}"
        gold = set(question.get("gold") or [])
        if not gold & set(cited_ids(result)):
            return False, "no gold id among the citations"
        return True, "cited, gold id cited"
    if not refused:
        return False, "answered where a refusal was expected"
    if not sentences or sentences[0].get("sentence") != REFUSAL_SENTENCE:
        return False, f"refused without the exact sentence {REFUSAL_SENTENCE!r}"
    if not result.get("nearest"):
        return False, "refused with no nearest passage"
    return True, "refused with the exact sentence and nearest"


# --- the run ------------------------------------------------------------------------------------


def tokens(result: dict[str, Any]) -> int:
    u = result.get("usage") or {}
    return sum(int(u.get(k, 0) or 0) for k in ("input_tokens", "output_tokens", "plan_tokens",
                                                "embed_tokens"))


def run(questions: Sequence[dict[str, Any]], asker: Asker) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for q in questions:
        try:
            result, latency_ms = asker(q["question"])
        except Exception as exc:  # noqa: BLE001 — one failed request is one FAIL, not the end
            rows.append({"q": q, "result": None, "latency_ms": None, "passed": False,
                         "why": f"request failed: {exc}"})
            continue
        passed, why = judge(q, result)
        rows.append({"q": q, "result": result, "latency_ms": latency_ms, "passed": passed,
                     "why": why})
    return rows


def _cell(value: Any) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|") or "—"


COLUMNS = ("id", "question", "kind", "expect", "answer (citations inline)", "citation labels",
           "refused", "tokens", "latency ms", "result", "why")


def report(name: str, rows: Sequence[dict[str, Any]], require: int, cmd: str, day: str) -> list[str]:
    passed = sum(r["passed"] for r in rows)
    verdict = "PASS" if passed >= require else "FAIL"
    lines = [
        f"# smoke — set {name} — {day}",
        "",
        f"command: `{cmd}`",
        f"date: {day}",
        "",
        f"passed {passed} of {len(rows)} (required {require}): {verdict}",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for r in rows:
        q, res = r["q"], r["result"] or {}
        labels = "; ".join(c.get("label", c.get("id", "")) for c in res.get("citations") or [])
        if res.get("refused") and res.get("nearest"):
            labels = "nearest: " + "; ".join(n.get("label", n.get("id", "")) for n in res["nearest"])
        cells = [
            q["id"], q["question"], q["kind"], q["expect"],
            ask_mod.inline(res) if r["result"] is not None else "",
            labels,
            "—" if r["result"] is None else ("yes" if res.get("refused") else "no"),
            "—" if r["result"] is None else tokens(res),
            "—" if r["latency_ms"] is None else r["latency_ms"],
            "PASS" if r["passed"] else "FAIL",
            r["why"],
        ]
        lines.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    return lines


def baseline(name: str, day: str, recall_off: float | None) -> dict[str, Any]:
    """The shape of ``eval/baseline.json`` until ticket 8 replaces it."""
    return {
        "set": name,
        "date": day,
        "recall_at_5": {"off": recall_off, "on": None},
        "faithfulness_live": None,
        "injections": None,
    }


def recall_off(questions: Sequence[dict[str, Any]], retrieve: recall.Retrieve) -> float | None:
    """recall@5, rerank off, through ``recall.evaluate`` itself; ``None`` when no question has gold."""
    try:
        return recall.evaluate(questions, retrieve, 5, rerank=False).mean
    except recall.EmptySet:
        return None


def make_retrieve(args: argparse.Namespace) -> recall.Retrieve:
    """The deployed retrieve Lambda (default) or this checkout's code (``--local``)."""
    args.remote = not args.local
    return recall.make_retrieve(args)


def make_asker(args: argparse.Namespace) -> Asker:
    url = ask_mod.resolve_url(args.url)
    return lambda question: ask_mod.ask(question, url=url, region=args.region, profile=args.profile)


def main(
    argv: Sequence[str] | None = None,
    asker_factory: Callable[[argparse.Namespace], Asker] = make_asker,
    retrieve_factory: Callable[[argparse.Namespace], recall.Retrieve] = make_retrieve,
    today: Callable[[], str] = recall.today_iso,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--questions", type=Path, required=True, help="a questions jsonl")
    p.add_argument("--out", type=Path, required=True, help="the markdown report (overwritten)")
    p.add_argument("--require-pass", type=int, help="exit 0 only when at least N pass (default all)")
    p.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    p.add_argument("--local", action="store_true",
                   help="baseline recall through this checkout's retrieve, not the deployed Lambda")
    p.add_argument("--retrieve-fn", default=os.environ.get("GC_RETRIEVE_FN", recall.DEFAULT_RETRIEVE_FN))
    ask_mod.add_endpoint_args(p, aws=False)
    recall.add_aws_args(p)  # --profile, --region and the local path's model ids
    args = p.parse_args(argv)
    try:
        questions = recall.load_jsonl(args.questions, QUESTION_KEYS)
    except recall.EmptySet as exc:
        print(f"smoke: {exc}", file=sys.stderr)
        return recall.EXIT_EMPTY
    for q in questions:
        if q["expect"] not in EXPECTS:
            p.error(f"{args.questions}: question {q['id']}: expect must be answer or refuse")
        if not isinstance(q["gold"], list) or not all(isinstance(g, str) for g in q["gold"]):
            p.error(f"{args.questions}: question {q['id']}: gold must be a list of chunk ids")
    require = len(questions) if args.require_pass is None else args.require_pass
    if require < 0:
        p.error("--require-pass must be 0 or more")
    name, day = recall.set_name(args.questions), today()

    rows = run(questions, asker_factory(args))
    cmd = shlex.join(["uv", "run", "python", "scripts/smoke.py", *argv])
    lines = report(name, rows, require, cmd, day)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))

    value = recall_off(questions, retrieve_factory(args))
    args.baseline.parent.mkdir(parents=True, exist_ok=True)
    args.baseline.write_text(json.dumps(baseline(name, day, value), indent=2) + "\n",
                             encoding="utf-8")
    shown = "null (no question carries a gold id)" if value is None else f"{value:.2f}"
    print(f"baseline: {args.baseline} — recall@5 (set {name}, rerank off) = {shown}")

    passed = sum(r["passed"] for r in rows)
    return 0 if passed >= require else EXIT_BELOW


if __name__ == "__main__":
    sys.exit(main())

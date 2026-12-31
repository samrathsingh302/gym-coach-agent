"""The step-2 smoke: ask every question of a set through the endpoint and judge it (plan ticket 6
clause (d), built offline by ticket 6a).

    uv run python scripts/smoke.py --questions eval/questions-20.jsonl --out /private/smoke-20.md
        --require-pass 20 [--workers 4] [--summary eval/summary.md] [--baseline eval/baseline.json]
        [--local] [--url URL]

Each question goes through ``ask.py``'s ``ask()`` (a SigV4-signed request to the function URL). The
PASS rule, exactly as the plan writes it:

    PASS = (expect "answer" AND not refused AND every sentence cited AND at least one gold id among
            the citations)
        OR (expect "refuse" AND refused with the exact sentence AND >= 1 nearest passage)

The rule judges only a well-formed answer: ``validate_shape`` (the answer JSON contract, one gate,
run first) turns any malformed field into a FAIL naming it, for both ``expect`` values — so
">= 1 nearest" means at least one well-formed nearest entry. "Every sentence cited" needs at least
one sentence and every sentence must hold a letter or digit; "the citations" are the ids the
answer's sentences cite; "refused with the exact sentence" is ``prompts.REFUSAL`` plus its full
stop as the first sentence, then at most one of ``prompts.REASON_SENTENCES``' fixed sentences, with
no sentence cited and no top-level citation. A request that fails, or a judge that raises, is one
FAIL row with its error; the report renders any JSON value (a malformed answer as its repr).

The report (``--out``, overwritten) is one markdown table: question, kind, expect, the answer with
its citations inline, the citation labels, refused?, tokens (answer in + out, query plan, embed),
latency, PASS/FAIL and why. Keep this file private. ``--summary`` writes a second table with only
question metadata, metrics, verdicts and fixed reasons. ``--require-pass`` is 1 to the set size
(default: all of them). Question ids are unique. The exit code is 0 only when at least
``--require-pass`` questions pass AND the baseline is written, 1 otherwise, 3 on an empty set.

Only a run that reaches ``--require-pass`` writes ``--baseline`` (default ``eval/baseline.json``;
below the bar the file is left as it was):
``{set, date, recall_at_5: {off, on: null}, faithfulness_live: null, injections: null}`` — recall@5
from the retrieve step, computed by ``eval/recall.py``'s own ``evaluate()`` (imported, never a
second formula) over the DEPLOYED retrieve Lambda, or this checkout's code with ``--local``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (HERE, ROOT / "eval"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ask as ask_mod
import recall

from gym_coach.prompts import REASON_SENTENCES, REFUSAL

# The answer JSON contract lives with the client (``ask.validate_shape``); the same function.
validate_shape = ask_mod.validate_shape

EXIT_BELOW = 1
QUESTION_KEYS = ("id", "kind", "question", "expect", "gold")
EXPECTS = ("answer", "refuse")
REFUSAL_SENTENCE = f"{REFUSAL}."
REASONS = frozenset(REASON_SENTENCES.values())

# ask(question) -> (answer_json, latency_ms)
Asker = Callable[[str], tuple[dict[str, Any], int]]


# --- the PASS rule ------------------------------------------------------------------------------


def cited_ids(result: dict[str, Any]) -> list[str]:
    """The ids a well-formed answer's sentences cite, first-use order."""
    out: list[str] = []
    for s in result["answer"]:
        out += [i for i in s["citations"] if i not in out]
    return out


def has_text(sentence: str) -> bool:
    """At least one letter or digit (the server's ``answer._has_text`` reading; ``_`` is not text)."""
    return re.search(r"[^\W_]", sentence) is not None


def malformed(violation: str) -> str:
    """The why of a ``validate_shape`` violation: ``malformed answer JSON: <field>: <what>``.
    Two round-2 wordings stay as their tests pin them (test_smoke.py:424 and :432), the field
    still named: ``malformed field refused: …`` and ``a sentence with no text: <field>: …``."""
    field = violation.partition(": ")[0]
    if field == "refused":
        return f"malformed field {violation}"
    if field.endswith(".sentence"):
        return f"a sentence with no text: {violation}"
    return f"malformed answer JSON: {violation}"


def judge(question: dict[str, Any], result: Any) -> tuple[bool, str]:
    """``(passed, why)`` for one answer JSON under the PASS rule. The shape gate runs FIRST: the
    rule judges only a well-formed answer, so ">= 1 nearest" means a well-formed nearest entry."""
    violation = validate_shape(result)
    if violation:
        return False, malformed(violation)
    sentences, refused = result["answer"], result["refused"]
    if question["expect"] == "answer":
        if refused:
            return False, "refused where an answer was expected"
        empty = [s["sentence"] for s in sentences if not has_text(s["sentence"])]
        if empty:
            return False, f"a sentence with no text: {empty[0]!r}"
        uncited = [s["sentence"] for s in sentences if not s["citations"]]
        if uncited:
            return False, f"uncited sentence: {uncited[0]!r}"
        gold = set(question.get("gold") or [])
        if not gold & set(cited_ids(result)):
            return False, "no gold id among the citations"
        return True, "cited, gold id cited"
    # A refusal is the exact sentence, at most one fixed reason sentence, and nothing cited.
    if not refused:
        return False, "answered where a refusal was expected"
    if sentences[0]["sentence"] != REFUSAL_SENTENCE:
        return False, f"refused without the exact sentence {REFUSAL_SENTENCE!r}"
    cited = [s["sentence"] for s in sentences if s["citations"]]
    if cited:
        return False, f"a refusal carrying a cited sentence: {cited[0]!r}"
    if result["citations"]:
        return False, "a refusal carrying citations"
    extra = [s["sentence"] for s in sentences[1:] if s["sentence"] not in REASONS]
    if extra:
        return False, f"a refusal with a sentence beyond the fixed ones: {extra[0]!r}"
    if len(sentences) > 2:  # the server keeps one tag's sentence (answer.py:235-237)
        return False, f"a refusal with more than one reason sentence: {sentences[2]['sentence']!r}"
    if not result["nearest"]:
        return False, "refused with no nearest passage"
    return True, "refused with the exact sentence and nearest"


# --- the run ------------------------------------------------------------------------------------

TOKEN_KEYS = ("input_tokens", "output_tokens", "plan_tokens", "embed_tokens")


def tokens(result: Any) -> int | None:
    """Answer in + out, query plan and embed tokens; ``None`` unless ``usage`` holds int counts
    (a missing key counts 0)."""
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        return None
    counts = [usage.get(k, 0) for k in TOKEN_KEYS]
    return sum(counts) if all(type(c) is int for c in counts) else None


def run(questions: Sequence[dict[str, Any]], asker: Asker, workers: int = 1) -> list[dict[str, Any]]:
    """One row per question. A failed request, and a judge that raises, are each one FAIL row."""
    def ask_one(q: dict[str, Any]) -> dict[str, Any]:
        try:
            result, latency_ms = asker(q["question"])
        except Exception as exc:  # noqa: BLE001 — one failed request is one FAIL, not the end
            return {"q": q, "result": None, "latency_ms": None, "passed": False,
                    "why": f"request failed: {exc}"}
        try:
            passed, why = judge(q, result)
        except Exception as exc:  # noqa: BLE001 — likewise one FAIL row
            passed, why = False, f"judge failed: {ask_mod.cut(repr(exc))}"
        return {"q": q, "result": result, "latency_ms": latency_ms, "passed": passed,
                "why": why}

    if workers == 1:
        return [ask_one(q) for q in questions]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(ask_one, questions))


def _cell(value: Any) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|") or "—"


def _refused_cell(refused: Any) -> str:
    """``yes`` / ``no`` for the booleans only (``1`` or ``"false"`` show as what they are)."""
    return "yes" if refused is True else "no" if refused is False else ask_mod.cut(repr(refused))


COLUMNS = ("id","question", "kind", "expect", "answer (citations inline)", "citation labels",
           "refused", "tokens", "latency ms", "result", "why")


SUMMARY_COLUMNS = ("id", "kind", "expect", "refused", "tokens", "latency ms", "result", "reason")

# Only these literals may reach the public reason column. Diagnostics can quote arbitrary text.
SUMMARY_REASONS = (
    "cited, gold id cited", "refused with the exact sentence and nearest",
    "request failed", "judge failed", "malformed field", "malformed answer JSON",
    "refused where an answer was expected", "a sentence with no text", "uncited sentence",
    "no gold id among the citations", "answered where a refusal was expected",
    "refused without the exact sentence", "a refusal carrying a cited sentence",
    "a refusal carrying citations", "a refusal with a sentence beyond the fixed ones",
    "a refusal with more than one reason sentence", "refused with no nearest passage",
)


def _summary_cells(row: dict[str, Any]) -> list[Any]:
    q, res = row["q"], row["result"]
    refused = res.get("refused") if isinstance(res, dict) else None
    reason = next((s for s in SUMMARY_REASONS if row["why"].startswith(s)), "unclassified")
    count, latency = tokens(res), row["latency_ms"]
    return [
        q["id"], q["kind"], q["expect"],
        _refused_cell(refused) if type(refused) is bool else "—",
        count if count is not None else "—", latency if type(latency) is int else "—",
        "PASS" if row["passed"] else "FAIL", reason,
    ]


def report(name: str, rows: Sequence[dict[str, Any]], require: int, cmd: str, day: str,
           *, summary: bool = False) -> list[str]:
    passed = sum(r["passed"] for r in rows)
    verdict = "PASS" if passed >= require else "FAIL"
    columns = SUMMARY_COLUMNS if summary else COLUMNS
    lines = [
        f"# smoke — set {name} — {day}",
        "",
        f"command: `{cmd}`",
        f"date: {day}",
        "",
        f"passed {passed} of {len(rows)} (required {require}): {verdict}",
        "",
        "| " + " | ".join(columns) + " |",
        "|" + "---|" * len(columns),
    ]
    for r in rows:
        if summary:
            lines.append("| " + " | ".join(_cell(c) for c in _summary_cells(r)) + " |")
            continue
        # Any JSON value renders: a malformed answer shows its repr (cut) and "—" where a
        # well-formed one has labels; a failed request (result None) shows "—".
        q, res = r["q"], r["result"]
        if validate_shape(res):
            labels = "—"
        elif res["refused"] and res["nearest"]:
            labels = "nearest: " + "; ".join(n["label"] for n in res["nearest"])
        else:
            labels = "; ".join(c["label"] for c in res["citations"])
        count = tokens(res)
        cells = [
            q["id"], q["question"], q["kind"], q["expect"],
            ask_mod.inline(res) if res is not None else "",
            labels,
            _refused_cell(res.get("refused")) if isinstance(res, dict) else "—",
            "—" if count is None else count,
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
    url = ask_mod.resolve_url(args.url,
                              from_terraform=lambda: ask_mod.terraform_url(profile=args.profile))
    ask_mod.check_region(url, args.region)  # once, before anything is asked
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
    p.add_argument("--summary", type=Path, help="also write a shareable markdown summary")
    p.add_argument("--workers", type=int, default=1, choices=range(1, 5),
                   help="concurrent questions, each using two Lambda slots (default 1)")
    p.add_argument("--require-pass", type=int, help="exit 0 only when at least N pass (default all)")
    p.add_argument("--baseline", type=Path, default=Path("eval/baseline.json"))
    p.add_argument("--local", action="store_true",
                   help="baseline recall through this checkout's retrieve, not the deployed Lambda")
    p.add_argument("--retrieve-fn", default=os.environ.get("GC_RETRIEVE_FN", recall.DEFAULT_RETRIEVE_FN))
    ask_mod.add_endpoint_args(p, aws=False)
    recall.add_aws_args(p)  # --profile, --region and the local path's model ids
    args = p.parse_args(argv)
    if args.summary and args.summary.resolve() in (args.out.resolve(), args.baseline.resolve()):
        p.error("--summary must differ from --out and --baseline")
    try:
        questions = recall.load_jsonl(args.questions, QUESTION_KEYS)
    except recall.EmptySet as exc:
        print(f"smoke: {exc}", file=sys.stderr)
        return recall.EXIT_EMPTY
    seen: set[str] = set()
    for q in questions:
        if q["id"] in seen:
            p.error(f"{args.questions}: question id {q['id']!r} appears more than once")
        seen.add(q["id"])
        if q["expect"] not in EXPECTS:
            p.error(f"{args.questions}: question {q['id']}: expect must be answer or refuse")
        if not isinstance(q["gold"], list) or not all(isinstance(g, str) for g in q["gold"]):
            p.error(f"{args.questions}: question {q['id']}: gold must be a list of chunk ids")
    require = len(questions) if args.require_pass is None else args.require_pass
    if not 1 <= require <= len(questions):
        p.error(f"--require-pass must be from 1 to {len(questions)} (the questions in the set)")
    name, day = recall.set_name(args.questions), today()

    try:
        asker = asker_factory(args)
    except ask_mod.AskError as exc:
        print(f"smoke: {exc}", file=sys.stderr)
        return EXIT_BELOW
    rows = run(questions, asker, args.workers)
    cmd = shlex.join(["uv", "run", "python", "scripts/smoke.py", *argv])
    lines = report(name, rows, require, cmd, day)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.summary:
        # Rebuild from public inputs only, including when the caller used --out=PATH.
        public_cmd = (f"uv run python scripts/smoke.py --questions {shlex.quote(args.questions.name)} "
                      f"--out <private> --workers {args.workers} --require-pass {require}")
        if args.local:
            public_cmd += " --local"
        summary = report(name, rows, require, public_cmd, day, summary=True)
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]))

    passed = sum(r["passed"] for r in rows)
    if passed < require:
        print(f"baseline: not written — passed {passed} of {len(rows)}, below --require-pass "
              f"{require}; {args.baseline} left as it was")
        return EXIT_BELOW
    # The baseline comes only from a run that reached the bar.
    try:
        value = recall_off(questions, retrieve_factory(args))
    except Exception as exc:  # noqa: BLE001 — one line, the report stays, the exit says so
        print(f"smoke: baseline not written — the retrieve step failed: {exc}", file=sys.stderr)
        return EXIT_BELOW
    try:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline(name, day, value), indent=2) + "\n",
                                 encoding="utf-8")
    except OSError as exc:  # e.g. the path is a directory: one line, the report stays
        print(f"smoke: baseline not written — cannot write {args.baseline}: {exc}", file=sys.stderr)
        return EXIT_BELOW
    shown = "null (no question carries a gold id)" if value is None else f"{value:.2f}"
    print(f"baseline: {args.baseline} — recall@5 (set {name}, rerank off) = {shown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

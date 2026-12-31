"""recall@5 over a question set, rerank off and (with ``--compare-rerank``) on (plan ticket 7).

    uv run python eval/recall.py --set eval/questions.jsonl --k 5 [--compare-rerank] [--remote]
        [--out eval/results/recall.md]

For each question the retrieve step runs as a user's request does (no ``kind`` passed, so the
query planner runs): the LOCAL code of this checkout by default (``gym_coach.retrieve.retrieve``
against the live index and Bedrock), or with ``--remote`` the DEPLOYED retrieve Lambda
(``lambda:Invoke`` on ``gym-coach-retrieve`` — the function URL fronts the answer Lambda, whose
JSON carries only the ids it cited, not a ranked list, so it cannot give a top 5).

recall@5 for one question = |gold ∩ top 5| / |gold|, averaged over the questions that HAVE gold
ids (a question with none, e.g. a deliberate refusal, is listed as skipped, never scored). When
every scored question has exactly one gold id the number equals hit@5, and the printout says so.
With ``--compare-rerank`` (ticket 9a) the ``on`` line is a number when, for EVERY scored question,
the retrieve result says the rerank was ``applied`` or not ``applicable`` (a history plan, or no
paper candidates); a not-applicable question scores its ``off`` ranking in both lines, and the line
says how many: ``rerank applied on x of n, not applicable on y``. It reads ``UNPROVEN`` only when
an APPLICABLE question came back not applied (a failure, or no reranker configured), each named with
its ``rerank.error``. A result with no ``applicable`` key counts as applicable. A ``gold`` that is
not a list of strings is refused with the file and line (exit 2), never scored by character.
The local path's reranker comes from ``--rerank-kind/--rerank-model/--rerank-region`` (else
``GC_RERANK_KIND/GC_RERANK_MODEL/GC_RERANK_REGION``), as the deployed Lambda reads them.

This module also holds what the three eval scripts share: the set loader (an empty set is refused
with exit 3, never a number from nothing), the AWS arguments, the local retrieve/answer path.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXIT_EMPTY = 3
EXIT_CONFIG = 2

# Deployed names (ticket 3's storage.tf / lambda.tf); the environment overrides each.
DEFAULT_BUCKET = "gym-coach-data-516296208288"
DEFAULT_VECTOR_BUCKET = "gym-coach-vectors"
DEFAULT_INDEX = "corpus"
DEFAULT_RETRIEVE_FN = "gym-coach-retrieve"
DEFAULT_MIN_SIMILARITY = "0.35"  # ticket 2's infra/variables.tf default

QUESTION_KEYS = ("id", "question", "gold")


class EmptySet(Exception):
    """The set holds no rows: nothing to measure."""


class SetError(ValueError):
    """A row is not in the eval/README.md format."""


# --- shared by recall.py, faithfulness.py and cost.py -------------------------------------------


def gold_fault(row: dict[str, Any]) -> str | None:
    """Why a question row's ``gold`` is not a list of chunk-id strings, or None when it is."""
    gold = row.get("gold")
    if not isinstance(gold, list) or not all(isinstance(g, str) and g for g in gold):
        return f"gold must be a list of chunk id strings, got {json.dumps(gold)[:80]}"
    return None


def load_jsonl(
    path: Path, required: Sequence[str],
    check: Callable[[dict[str, Any]], str | None] | None = None,
) -> list[dict[str, Any]]:
    """The rows of a set file. Blank lines and ``#`` comment lines are skipped; a file with no
    rows raises ``EmptySet``; a row missing a required key, or one ``check`` faults, raises
    ``SetError`` naming the line."""
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SetError(f"{path}:{n}: not JSON ({exc.msg})") from exc
        missing = [k for k in required if k not in row] if isinstance(row, dict) else required
        if missing:
            raise SetError(f"{path}:{n}: missing {', '.join(missing)} (see eval/README.md)")
        fault = check(row) if check else None
        if fault:
            raise SetError(f"{path}:{n}: {fault} (see eval/README.md)")
        rows.append(row)
    if not rows:
        raise EmptySet(
            f"{path} holds no rows (only comments): nothing to measure, so no number is printed "
            "- add rows in the eval/README.md format"
        )
    return rows


def set_name(path: Path) -> str:
    return path.stem


def command(script: str, argv: Sequence[str]) -> str:
    return shlex.join(["uv", "run", "python", f"eval/{script}", *argv])


def today_iso() -> str:
    from gym_coach.retrieve import london_today

    return london_today().isoformat()


def emit(lines: list[str], out: Path | None) -> None:
    """Print the report; with ``--out`` append the same lines to a markdown file."""
    text = "\n".join(lines)
    print(text)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a", encoding="utf-8") as fh:
            fh.write(text + "\n\n")


def add_aws_args(p: argparse.ArgumentParser) -> None:
    env = os.environ.get
    p.add_argument("--profile", default=env("AWS_PROFILE", "gym-coach"))
    p.add_argument("--region", default=env("AWS_REGION", "eu-north-1"))
    p.add_argument("--answer-model", default=env("GC_ANSWER_MODEL"),
                   help="the answer (and query-plan) model id; else GC_ANSWER_MODEL")
    p.add_argument("--embed-model", default=env("GC_EMBED_MODEL"),
                   help="the embedding model id; else GC_EMBED_MODEL")
    p.add_argument("--bucket", default=env("GC_BUCKET", DEFAULT_BUCKET))
    p.add_argument("--vector-bucket", default=env("GC_VECTOR_BUCKET", DEFAULT_VECTOR_BUCKET))
    p.add_argument("--index", default=env("GC_INDEX", DEFAULT_INDEX))
    p.add_argument("--min-similarity", type=float,
                   default=float(env("GC_MIN_SIMILARITY", DEFAULT_MIN_SIMILARITY)))
    p.add_argument("--rerank-kind", default=env("GC_RERANK_KIND"), choices=("bedrock", "listwise"),
                   help="the reranker route; else GC_RERANK_KIND (unset = not configured)")
    p.add_argument("--rerank-model", default=env("GC_RERANK_MODEL"),
                   help="the rerank model id; else GC_RERANK_MODEL")
    p.add_argument("--rerank-region", default=env("GC_RERANK_REGION"),
                   help="the Bedrock rerank route's region; else GC_RERANK_REGION")


def require_models(args: argparse.Namespace, *names: str) -> None:
    """Model ids are read on the day (ticket 2), never literals here: refuse to guess one."""
    for name in names:
        if not getattr(args, name):
            flag, env = "--" + name.replace("_", "-"), "GC_" + name.upper()
            raise SystemExit(f"{flag} (or {env}) is required: the id ticket 2 read from the account")


def boto_session(args: argparse.Namespace) -> Any:
    """A named profile, or the environment's credentials for ``--profile ""`` (CI OIDC). Its clients
    slow down and retry when Bedrock throttles: a refused call is no evidence about the answer."""
    import boto3
    import botocore.session
    from botocore.config import Config

    core = botocore.session.get_session()
    core.set_default_client_config(Config(retries={"mode": "adaptive", "total_max_attempts": 10}))
    return boto3.Session(botocore_session=core, profile_name=args.profile or None,
                         region_name=args.region)


def local_deps(args: argparse.Namespace, session: Any) -> Any:
    """``gym_coach.retrieve.Deps`` for the code of this checkout against the live index."""
    from gym_coach.retrieve import Deps
    from gym_coach.vectors import VectorIndex

    require_models(args, "answer_model", "embed_model")
    return Deps(
        s3=session.client("s3"),
        bucket=args.bucket,
        bedrock=session.client("bedrock-runtime"),
        embed_model=args.embed_model,
        plan_model=args.answer_model,
        index=VectorIndex(session.client("s3vectors"), args.vector_bucket, args.index),
        min_similarity=args.min_similarity,
        rerank_kind=args.rerank_kind or None,
        rerank_model=args.rerank_model or None,
        rerank_region=args.rerank_region or None,
        rerank_client=lambda service, region: session.client(service, region_name=region),
    )


def retrieve_event(question: str, rerank: bool) -> dict[str, Any]:
    """The event a user's request becomes: no ``kind``, so the query planner runs as it does
    behind the endpoint."""
    return {"question": question, "rerank": rerank}


Ask = Callable[[str, bool], tuple[dict[str, Any], dict[str, Any]]]


def local_ask(deps: Any, answer_model: str) -> Ask:
    """``ask(question, rerank) -> (retrieved, answer_json)`` through the local code path."""
    from gym_coach.answer import answer
    from gym_coach.retrieve import retrieve

    def ask(question: str, rerank: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        retrieved = retrieve(retrieve_event(question, rerank), deps)
        return retrieved, answer(question, retrieved, deps.bedrock, answer_model)

    return ask


# --- recall -------------------------------------------------------------------------------------

Retrieve = Callable[[dict[str, Any]], dict[str, Any]]


def recall_at_k(gold: Sequence[str], ranked: Sequence[str], k: int) -> float:
    """|gold ∩ top k| / |gold| (``gold`` non-empty)."""
    wanted = set(gold)
    return len(wanted & set(ranked[:k])) / len(wanted)


@dataclass
class Run:
    rerank: bool
    k: int
    rows: list[dict[str, Any]]  # scored questions: id, gold, top, recall, missing
    skipped: list[str]  # question ids with no gold
    applied: int = 0  # rerank on: questions the rerank was applied to
    not_applicable: int = 0  # rerank on: history plans / no paper candidates (scored as off)
    failed: list[tuple[str, str]] = field(default_factory=list)  # applicable, not applied: (id, error)

    @property
    def mean(self) -> float:
        return sum(r["recall"] for r in self.rows) / len(self.rows)

    @property
    def single_gold(self) -> bool:
        return all(len(set(r["gold"])) == 1 for r in self.rows)


def _row(qid: str, gold: list[str], top: list[str], k: int) -> dict[str, Any]:
    return {"id": qid, "gold": gold, "top": top, "recall": recall_at_k(gold, top, k),
            "missing": [g for g in gold if g not in top]}


def evaluate(
    questions: Sequence[dict[str, Any]], retrieve: Retrieve, k: int, rerank: bool,
    off: Run | None = None,
) -> Run:
    """Score each question with gold ids. With ``rerank`` on, a question whose result says the
    rerank is not ``applicable`` scores ``off``'s ranking for it (when given), so it counts the
    same in both lines."""
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    run = Run(rerank, k, rows, skipped)
    for q in questions:
        gold = list(dict.fromkeys(q.get("gold") or []))
        if not gold:
            skipped.append(str(q["id"]))
            continue
        result = retrieve(retrieve_event(q["question"], rerank))
        top = [p["id"] for p in result.get("passages") or []][:k]
        if rerank:
            info = result.get("rerank") or {}
            if info.get("applied"):
                run.applied += 1
            elif info.get("applicable", True) is False:
                run.not_applicable += 1
                if off is not None and len(off.rows) > len(rows):
                    top = off.rows[len(rows)]["top"]
            else:
                run.failed.append((str(q["id"]), str(info.get("error") or "no error recorded")))
        rows.append(_row(str(q["id"]), gold, top, k))
    if not rows:
        raise EmptySet("no question in the set carries a gold id: recall has nothing to score")
    return run


def report(name: str, off: Run, on: Run | None, cmd: str, day: str) -> list[str]:
    k, n = off.k, len(off.rows)
    lines = [
        f"## recall@{k} — set {name} — {day}",
        "",
        f"command: `{cmd}`",
        f"date: {day}",
        "",
        f"recall@{k} (set {name}, n={n}, rerank off) = {off.mean:.2f}",
    ]
    if on is not None:
        if on.failed:
            lines.append(
                f"recall@{k} (set {name}, n={n}, rerank on) = UNPROVEN "
                f"(rerank: not applied on {len(on.failed)} of {n})"
            )
            lines.append("rerank not applied where applicable: "
                         + "; ".join(f"{qid} ({err})" for qid, err in on.failed))
        else:
            lines.append(
                f"recall@{k} (set {name}, n={n}, rerank on) = {on.mean:.2f} "
                f"(rerank applied on {on.applied} of {n}, not applicable on {on.not_applicable})"
            )
    if off.single_gold:
        lines.append(f"note: every scored question has one gold id, so recall@{k} = hit@{k} here")
    if off.skipped:
        lines.append(f"skipped (no gold ids, not scored): {', '.join(off.skipped)}")
    runs = [off] + ([on] if on is not None and not on.failed else [])
    for run in runs:
        label = "on" if run.rerank else "off"
        misses = [r for r in run.rows if r["missing"]]
        lines += ["", f"misses (rerank {label}): {len(misses)} of {n}"]
        for r in misses:
            lines.append(
                f"- {r['id']}: recall {r['recall']:.2f}; gold not in top {k}: "
                f"{', '.join(r['missing'])}; top {k}: {', '.join(r['top']) or '(none)'}"
            )
    return lines


def remote_retrieve(session: Any, function: str) -> Retrieve:
    """The DEPLOYED retrieve Lambda, invoked synchronously with the profile."""

    client = session.client("lambda")

    def call(event: dict[str, Any]) -> dict[str, Any]:
        resp = client.invoke(
            FunctionName=function,
            InvocationType="RequestResponse",
            Payload=json.dumps(event).encode("utf-8"),
        )
        payload = resp["Payload"].read()
        if resp.get("FunctionError"):
            raise RuntimeError(f"{function} failed: {resp['FunctionError']}: {payload[:500]!r}")
        return json.loads(payload)

    return call


def make_retrieve(args: argparse.Namespace) -> Retrieve:
    session = boto_session(args)
    if args.remote:
        return remote_retrieve(session, args.retrieve_fn)
    from gym_coach.retrieve import retrieve

    deps = local_deps(args, session)
    return lambda event: retrieve(event, deps)


def main(
    argv: list[str] | None = None,
    retrieve_factory: Callable[[argparse.Namespace], Retrieve] = make_retrieve,
    today: Callable[[], str] = today_iso,
) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--set", type=Path, required=True, help="a questions jsonl (eval/README.md)")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--compare-rerank", action="store_true", help="also run with rerank on")
    p.add_argument("--remote", action="store_true", help="the deployed retrieve Lambda")
    p.add_argument("--retrieve-fn", default=os.environ.get("GC_RETRIEVE_FN", DEFAULT_RETRIEVE_FN))
    p.add_argument("--out", type=Path, help="append the report to this markdown file")
    add_aws_args(p)
    args = p.parse_args(argv)
    if args.k < 1:
        p.error("--k must be at least 1")
    try:
        questions = load_jsonl(args.set, QUESTION_KEYS, gold_fault)
    except EmptySet as exc:
        print(f"recall: {exc}", file=sys.stderr)
        return EXIT_EMPTY
    except SetError as exc:
        print(f"recall: {exc}", file=sys.stderr)
        return EXIT_CONFIG
    if not any(q.get("gold") for q in questions):
        print(f"recall: {args.set}: no question carries a gold id: recall has nothing to score",
              file=sys.stderr)
        return EXIT_EMPTY
    retrieve = retrieve_factory(args)
    off = evaluate(questions, retrieve, args.k, rerank=False)
    on = evaluate(questions, retrieve, args.k, rerank=True, off=off) if args.compare_rerank else None
    emit(report(set_name(args.set), off, on, command("recall.py", argv), today()), args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Prove the AWS account before any resource exists (plan tickets 2a / 2).

    uv run python scripts/aws_check.py --profile gym-coach --region eu-west-2 \
        --expect-account 516296208288 [--credits-usd <n>] [--write-vars] [--create-state-bucket] [--json]

Checks, in order; a REFUSED line stops the run before anything else is called (exit 3):
  1. STS identity is the expected account and is not root.
  2. Credits: the month-to-date spend (Cost Explorer) and the Free-plan remaining credit
     (Free Tier ``GetAccountPlanState``). When the API gives no balance it prints
     ``credits: UNKNOWN (console)`` and requires ``--credits-usd`` typed from ledger item 1091;
     below USD 50 is refused (SPEC section 6).
  3. Bedrock: the exact ids of Claude Haiku 5.5 (EU geo inference profile) and Titan Text
     Embeddings V2 (in-region, on demand), READ from list calls - no invoke, nothing typed.
  4. The ``s3vectors`` client exists in the installed boto3 and ``list_vector_buckets`` answers.
  5. The Terraform state bucket exists and is this account's; ``--create-state-bucket`` makes it
     once (LocationConstraint, versioning on, public access blocked) - the only resource made
     outside Terraform. It is a no-op when the bucket already exists and is his.
``--write-vars`` then renders ``infra/variables.tf`` from what was read. Exit 0 only when every
check holds; 1 when a named check FAILs; 3 when refused. No credential is ever printed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
VARS_PATH = ROOT / "infra" / "variables.tf"

CREDIT_FLOOR_USD = 50.0
SPEC_FLOOR_SENTENCE = 'SPEC section 6: "Stop and ask if credits fall below $50."'
PROJECT = "gym-coach"
MIN_SIMILARITY = 0.35
# Cost Explorer and the Free Tier API are account-level services served from us-east-1.
BILLING_REGION = "us-east-1"

# Matchers over normalised names and ids (lower case, every non-alphanumeric run -> "-"), built
# from the plan's own model names. They pick an id out of what the account lists; no model id is
# ever written from them.
ANSWER_MODEL = "Claude Haiku 5.5 (EU geo inference profile)"
ANSWER_RE = re.compile(r"claude-(?:haiku-5-5|5-5-haiku)(?:-|$)")
ANSWER_GEO_PREFIX = "eu."
EMBED_MODEL = "Titan Text Embeddings V2 (in-region, on demand)"
EMBED_RE = re.compile(r"titan-(?:text-embeddings|embed-text)-v2(?:-|$)")

EXIT_OK, EXIT_FAIL, EXIT_REFUSED = 0, 1, 3
NOT_FOUND_CODES = ("404", "NoSuchBucket", "NotFound")


def state_bucket_name(account_id: str) -> str:
    return f"gym-coach-tfstate-{account_id}"


def is_root(arn: str) -> bool:
    """The account root user's ARN is ``arn:aws:iam::<account>:root``."""
    return arn.endswith(":root")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _error_code(exc: Exception) -> str:
    response = getattr(exc, "response", None) or {}
    return str(response.get("Error", {}).get("Code") or type(exc).__name__)


# --- the Bedrock reading -------------------------------------------------------------------------


def find_answer_profile(bedrock: Any) -> tuple[dict | None, str]:
    """The one ACTIVE system-defined EU geo profile for Claude Haiku 5.5: ``(summary, detail)``."""
    profiles: list[dict] = []
    kwargs: dict[str, Any] = {"typeEquals": "SYSTEM_DEFINED"}
    while True:
        page = bedrock.list_inference_profiles(**kwargs)
        profiles += page.get("inferenceProfileSummaries", [])
        if not page.get("nextToken"):
            break
        kwargs["nextToken"] = page["nextToken"]
    hits = [
        p for p in profiles
        if p["inferenceProfileId"].startswith(ANSWER_GEO_PREFIX)
        and p.get("status") == "ACTIVE"
        and (ANSWER_RE.search(_norm(p["inferenceProfileId"]))
             or ANSWER_RE.search(_norm(p.get("inferenceProfileName", ""))))
    ]
    if len(hits) == 1:
        return hits[0], hits[0]["inferenceProfileId"]
    if not hits:
        return None, f"no ACTIVE EU geo inference profile for {ANSWER_MODEL} among {len(profiles)} listed"
    ids = ", ".join(sorted(p["inferenceProfileId"] for p in hits))
    return None, f"ambiguous: {len(hits)} EU geo profiles match ({ids})"


def find_embed_model(bedrock: Any) -> tuple[dict | None, str]:
    """The one ACTIVE on-demand Titan Text Embeddings V2 model in the region: ``(summary, detail)``."""
    models = bedrock.list_foundation_models(byOutputModality="EMBEDDING").get("modelSummaries", [])
    hits = [
        m for m in models
        if "ON_DEMAND" in m.get("inferenceTypesSupported", [])
        and m.get("modelLifecycle", {}).get("status", "ACTIVE") == "ACTIVE"
        and (EMBED_RE.search(_norm(m["modelId"])) or EMBED_RE.search(_norm(m.get("modelName", ""))))
    ]
    if len(hits) == 1:
        return hits[0], hits[0]["modelId"]
    if not hits:
        return None, f"no ACTIVE on-demand {EMBED_MODEL} among {len(models)} embedding models"
    ids = ", ".join(sorted(m["modelId"] for m in hits))
    return None, f"ambiguous: {len(hits)} models match ({ids})"


# --- credits ---------------------------------------------------------------------------------------


def month_to_date_spend(ce: Any, today: date) -> tuple[float | None, str]:
    start, end = today.replace(day=1), today + timedelta(days=1)
    try:
        resp = ce.get_cost_and_usage(
            TimePeriod={"Start": start.isoformat(), "End": end.isoformat()},
            Granularity="MONTHLY",
            Metrics=["UnblendedCost"],
        )
    except Exception as exc:  # noqa: BLE001 - a spend line is information, never the gate
        return None, f"UNKNOWN ({_error_code(exc)})"
    total = sum(float(r["Total"]["UnblendedCost"]["Amount"]) for r in resp["ResultsByTime"])
    return total, f"USD {total:.2f} (Cost Explorer UnblendedCost {start}..{end})"


def remaining_credits(freetier: Any) -> tuple[float | None, str]:
    try:
        resp = freetier.get_account_plan_state()
    except Exception as exc:  # noqa: BLE001 - an unreadable balance falls back to ledger 1091
        return None, _error_code(exc)
    credits = resp.get("accountPlanRemainingCredits") or {}
    if credits.get("unit") == "USD" and credits.get("amount") is not None:
        return float(credits["amount"]), (
            f"API freetier GetAccountPlanState, plan {resp.get('accountPlanType')}"
            f" {resp.get('accountPlanStatus')}"
        )
    return None, f"no remaining credit in GetAccountPlanState (plan {resp.get('accountPlanType')})"


# --- the state bucket ------------------------------------------------------------------------------


def ensure_state_bucket(
    s3: Any, bucket: str, region: str, account_id: str, create: bool
) -> tuple[bool, str]:
    """Check (and with ``create`` make, once) the Terraform state bucket: ``(ok, detail)``."""
    from botocore.exceptions import ClientError

    try:
        s3.head_bucket(Bucket=bucket, ExpectedBucketOwner=account_id)
        return True, f"{bucket} exists, owner {account_id}"
    except ClientError as exc:
        if _error_code(exc) not in NOT_FOUND_CODES:
            return False, (f"{bucket}: head_bucket {_error_code(exc)} - it exists but is not "
                           f"this account's, or access is denied")
    if not create:
        return False, f"{bucket} missing - re-run with --create-state-bucket"
    try:
        s3.create_bucket(Bucket=bucket, CreateBucketConfiguration={"LocationConstraint": region})
    except ClientError as exc:
        if _error_code(exc) != "BucketAlreadyOwnedByYou":
            return False, f"{bucket}: create_bucket {_error_code(exc)}"
    s3.put_bucket_versioning(
        Bucket=bucket, VersioningConfiguration={"Status": "Enabled"}, ExpectedBucketOwner=account_id
    )
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
        ExpectedBucketOwner=account_id,
    )
    return True, f"{bucket} created in {region}: versioning on, public access blocked"


# --- infra/variables.tf ----------------------------------------------------------------------------


@dataclass
class Reading:
    """What the account said; a model id is ``None`` until job ticket 2 reads it."""

    region: str
    account_id: str
    answer_model_id: str | None = None
    embed_model_id: str | None = None


def _block(name: str, description: str, type_: str, default: str | None) -> str:
    lines = [f'variable "{name}" {{', f"  description = {json.dumps(description)}",
             f"  type        = {type_}"]
    if default is not None:
        lines.append(f"  default     = {default}")
    return "\n".join(lines + ["}"])


def _model_block(name: str, what: str, value: str | None) -> str:
    if value is None:
        description = (f"{what}. No default: job ticket 2 fills it from the account with "
                       "scripts/aws_check.py --write-vars; never typed by hand.")
        return _block(name, description, "string", None)
    return _block(name, f"{what}, read from the account by scripts/aws_check.py.", "string",
                  json.dumps(value))


def render_variables(reading: Reading, command: str, day: str) -> str:
    """``infra/variables.tf`` for ``reading``; ``terraform fmt`` clean, one block per variable."""
    blocks = [
        _block("region", "AWS region for every resource.", "string", json.dumps(reading.region)),
        _block("account_id", "The one AWS account every resource lives in.", "string",
               json.dumps(reading.account_id)),
        _block("project", "Name prefix and project tag.", "string", json.dumps(PROJECT)),
        _block("min_similarity", "SPEC section 3 threshold: evidence passages scoring below it "
               "are dropped (GC_MIN_SIMILARITY).", "number", repr(MIN_SIMILARITY)),
        _model_block("answer_model_id", f"{ANSWER_MODEL} id", reading.answer_model_id),
        _model_block("embed_model_id", f"{EMBED_MODEL} id", reading.embed_model_id),
    ]
    header = ("# Generated by scripts/aws_check.py (render_variables); do not edit by hand.\n"
              f"# command: {command}\n# date: {day}\n")
    return header + "\n" + "\n\n".join(blocks) + "\n"


# --- the run ---------------------------------------------------------------------------------------


class Report:
    def __init__(self, as_json: bool) -> None:
        self.as_json = as_json
        self.lines: list[dict[str, Any]] = []
        self.data: dict[str, Any] = {}

    def line(self, name: str, ok: bool | None, detail: str) -> None:
        self.lines.append({"check": name, "ok": ok, "detail": detail})
        if not self.as_json:
            print(f"{name}: {detail}" if ok is not False else f"{name}: FAIL - {detail}")

    def finish(self, code: int, verdict: str) -> int:
        if self.as_json:
            print(json.dumps({"exit": code, "result": verdict, "checks": self.lines, **self.data},
                             indent=2, default=str))
        else:
            print(verdict)
        return code


def check(args: argparse.Namespace, session: Any, today: date, argv: list[str]) -> int:
    rep = Report(args.json)
    region, expected = args.region, args.expect_account

    ident = session.client("sts", region_name=region).get_caller_identity()
    account, arn = ident["Account"], ident["Arn"]
    rep.data.update(account=account, arn=arn)
    if account != expected:
        rep.line("account", False, f"{account} is not the expected {expected}")
        return rep.finish(EXIT_REFUSED, f"REFUSED: wrong account {account} - check --profile")
    if is_root(arn):
        rep.line("account", False, f"{account} is signed in as root ({arn})")
        return rep.finish(EXIT_REFUSED, "REFUSED: root credentials - use the IAM builder user")
    rep.line("account", True, f"{account} ({arn})")

    spend, spend_detail = month_to_date_spend(session.client("ce", region_name=BILLING_REGION), today)
    rep.data["spend_mtd_usd"] = spend
    rep.line("spend month-to-date", None, spend_detail)
    credits, source = remaining_credits(session.client("freetier", region_name=BILLING_REGION))
    if credits is None:
        if args.credits_usd is None:
            rep.line("credits", False, f"UNKNOWN (console) - {source}")
            return rep.finish(EXIT_REFUSED, (
                "REFUSED: credits: UNKNOWN (console) - read the Free-plan credit balance in the "
                "Billing console, write it under ledger item 1091, re-run with --credits-usd <n>"))
        credits, source = args.credits_usd, f"ledger 1091 via --credits-usd (API: {source})"
    rep.data["credits_usd"], rep.data["credits_source"] = credits, source
    if credits < CREDIT_FLOOR_USD:
        rep.line("credits", False, f"USD {credits:.2f} remaining (source: {source})")
        return rep.finish(EXIT_REFUSED, (f"REFUSED: credits USD {credits:.2f} < USD "
                                         f"{CREDIT_FLOOR_USD:.0f} - {SPEC_FLOOR_SENTENCE}"))
    rep.line("credits", True, f"USD {credits:.2f} remaining (source: {source})")

    failed: list[str] = []
    bedrock = session.client("bedrock", region_name=region)
    profile, detail = find_answer_profile(bedrock)
    rep.line(f"answer model, {ANSWER_MODEL}", profile is not None, detail)
    if profile is not None:
        rep.data["answer_model"] = {
            "id": profile["inferenceProfileId"],
            "arn": profile["inferenceProfileArn"],
            "model_arns": [m.get("modelArn") for m in profile.get("models", [])],
        }
    else:
        failed.append("answer model")
    embed, detail = find_embed_model(bedrock)
    rep.line(f"embed model, {EMBED_MODEL}", embed is not None, detail)
    if embed is not None:
        rep.data["embed_model"] = {"id": embed["modelId"], "arn": embed["modelArn"]}
    else:
        failed.append("embed model")

    if "s3vectors" not in session.get_available_services():
        rep.line("s3vectors", False, "no s3vectors client in the installed boto3")
        failed.append("s3vectors")
    else:
        try:
            buckets = session.client("s3vectors", region_name=region).list_vector_buckets()
            rep.line("s3vectors", True, f"ok ({len(buckets.get('vectorBuckets', []))} vector buckets)")
        except Exception as exc:  # noqa: BLE001 - named FAIL, never a traceback
            rep.line("s3vectors", False, f"list_vector_buckets {_error_code(exc)}")
            failed.append("s3vectors")

    bucket = state_bucket_name(account)
    ok, detail = ensure_state_bucket(
        session.client("s3", region_name=region), bucket, region, account, args.create_state_bucket
    )
    rep.line("tfstate bucket", ok, f"ok ({detail})" if ok else detail)
    if not ok:
        failed.append("tfstate bucket")

    if failed:
        return rep.finish(EXIT_FAIL, f"RESULT: FAIL ({', '.join(failed)})")
    if args.write_vars:
        reading = Reading(region, account, profile["inferenceProfileId"], embed["modelId"])
        command = "uv run python scripts/aws_check.py " + " ".join(argv)
        VARS_PATH.parent.mkdir(parents=True, exist_ok=True)
        VARS_PATH.write_text(render_variables(reading, command, today.strftime("%d/%m/%Y")),
                             encoding="utf-8", newline="\n")
        rep.line("vars", True, f"wrote {VARS_PATH}")
    return rep.finish(EXIT_OK, "RESULT: PASS")


def main(argv: list[str] | None = None, session: Any = None, today: date | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profile", required=True)
    p.add_argument("--region", required=True)
    p.add_argument("--expect-account", required=True)
    p.add_argument("--credits-usd", type=float, help="the balance he wrote under ledger 1091")
    p.add_argument("--write-vars", action="store_true", help="render infra/variables.tf")
    p.add_argument("--create-state-bucket", action="store_true")
    p.add_argument("--json", action="store_true")
    args = p.parse_args(argv)
    if session is None:
        import boto3

        session = boto3.Session(profile_name=args.profile, region_name=args.region)
    return check(args, session, today or date.today(), argv)


if __name__ == "__main__":
    sys.exit(main())

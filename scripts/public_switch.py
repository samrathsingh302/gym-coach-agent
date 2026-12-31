"""Open or close the public page, or say how it stands and what it has spent.

    uv run python scripts/public_switch.py on|off|status [--profile gym-coach] [--region eu-north-1]

The switch is one item in the page's DynamoDB table, read on every request, so ``off`` holds from
the next question. While it is absent or anything but ``open``, the page is closed. ``on`` is not
enough by itself: Terraform's ``public_open`` decides whether an unsigned visitor gets in at all.

The totals are this month's and today's (UTC), and count questions being answered now at their
worst case.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from gym_coach.public import NANO, OPEN, SWITCH_KEY, day_key, month_key

DEFAULT_TABLE = "gym-coach-public"  # infra/public.tf


def _item(client: Any, table: str, key: str) -> dict[str, Any]:
    reply = client.get_item(TableName=table, Key={"pk": {"S": key}}, ConsistentRead=True)
    return reply.get("Item") or {}


def status(client: Any, table: str, now: datetime) -> list[str]:
    state = _item(client, table, SWITCH_KEY).get("state")

    def spent(key: str) -> str:
        nano = int(_item(client, table, key).get("spent", {"N": "0"})["N"])
        return f"USD {nano / NANO:.4f}"

    return [
        f"switch: {'on' if state == {'S': OPEN} else 'off'}",
        f"this month ({now:%m/%Y}): {spent(month_key(now))}",
        f"today ({now:%d/%m/%Y}): {spent(day_key(now))}",
    ]


def main(argv: Sequence[str] | None = None, client: Any = None,
         now: datetime | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("do", choices=("on", "off", "status"))
    p.add_argument("--profile", default="gym-coach")
    p.add_argument("--region", default="eu-north-1")
    p.add_argument("--table", default=DEFAULT_TABLE)
    args = p.parse_args(argv)
    try:
        if client is None:
            import boto3

            session = boto3.Session(profile_name=args.profile, region_name=args.region)
            client = session.client("dynamodb")
        if args.do != "status":
            client.put_item(TableName=args.table, Item={
                "pk": {"S": SWITCH_KEY}, "state": {"S": OPEN if args.do == "on" else "closed"}})
        print("\n".join(status(client, args.table, now or datetime.now(UTC))))
    except Exception as exc:  # one line, and never a claim that the switch moved
        print(f"public_switch: FAILED, check with status: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

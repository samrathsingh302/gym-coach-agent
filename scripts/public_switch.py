"""Open or close the public page, or say how it stands and what it has spent.

    uv run python scripts/public_switch.py on|off|shut|status [--profile gym-coach]
        [--region eu-north-1]

The switch is one item in the page's DynamoDB table, read on every request, so ``off`` holds from
the next question. While it is absent or anything but ``open``, the page is closed. ``on`` is not
enough by itself: Terraform's ``public_open`` decides whether an unsigned visitor gets in at all.

``off`` leaves the page up, saying it is closed. ``shut`` also switches the web address itself off,
as the fuse does in a flood (``gym_coach.fuse``), so no visit reaches anything here.
``on`` puts the address back and resets the fuse's alarms, which act only when they change, so a
flood still going on trips it again.

The totals are this month's and today's (UTC), and count questions being answered now at their
worst case.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from gym_coach.fuse import shut
from gym_coach.public import NANO, OPEN, SWITCH_KEY, day_key, month_key

DEFAULT_TABLE = "gym-coach-public"  # infra/public.tf
API_NAME = "gym-coach-public"
ALARMS = ("gym-coach-public-Count", "gym-coach-public-DataProcessed")


def _api(gateway: Any) -> dict[str, Any]:
    (api,) = [a for a in gateway.get_apis(MaxResults="100")["Items"] if a["Name"] == API_NAME]
    return api


def _item(client: Any, table: str, key: str) -> dict[str, Any]:
    reply = client.get_item(TableName=table, Key={"pk": {"S": key}}, ConsistentRead=True)
    return reply.get("Item") or {}


def status(client: Any, gateway: Any, table: str, now: datetime) -> list[str]:
    state = _item(client, table, SWITCH_KEY).get("state")

    def spent(key: str) -> str:
        nano = int(_item(client, table, key).get("spent", {"N": "0"})["N"])
        return f"USD {nano / NANO:.4f}"

    return [
        f"switch: {'on' if state == {'S': OPEN} else 'off'}",
        f"address: {'shut' if _api(gateway).get('DisableExecuteApiEndpoint') else 'up'}",
        f"this month ({now:%m/%Y}): {spent(month_key(now))}",
        f"today ({now:%d/%m/%Y}): {spent(day_key(now))}",
    ]


def main(argv: Sequence[str] | None = None, client: Any = None, gateway: Any = None,
         alarms: Any = None, now: datetime | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("do", choices=("on", "off", "shut", "status"))
    p.add_argument("--profile", default="gym-coach")
    p.add_argument("--region", default="eu-north-1")
    p.add_argument("--table", default=DEFAULT_TABLE)
    args = p.parse_args(argv)
    try:
        if client is None:
            import boto3

            session = boto3.Session(profile_name=args.profile, region_name=args.region)
            client, gateway = session.client("dynamodb"), session.client("apigatewayv2")
            alarms = session.client("cloudwatch")
        if args.do != "status":
            client.put_item(TableName=args.table, Item={
                "pk": {"S": SWITCH_KEY}, "state": {"S": OPEN if args.do == "on" else "closed"}})
        if args.do == "shut":
            shut(gateway, _api(gateway)["ApiId"])
        elif args.do == "on":
            for name in ALARMS:  # before the address is up, so the fuse is never spent while it is
                alarms.set_alarm_state(AlarmName=name, StateValue="OK",
                                       StateReason="public_switch.py on")
            if _api(gateway).get("DisableExecuteApiEndpoint"):
                gateway.update_api(ApiId=_api(gateway)["ApiId"], DisableExecuteApiEndpoint=False)
        print("\n".join(status(client, gateway, args.table, now or datetime.now(UTC))))
    except Exception as exc:  # one line, and never a claim that the switch moved
        print(f"public_switch: FAILED, check with status: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

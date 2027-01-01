"""The fuse on the public page: an hour of traffic far above normal switches its web address off.

The spending cap in ``gym_coach.public`` covers the models. This covers what it cannot: gateway,
Lambda and transfer charges from a flood of requests. Two CloudWatch alarms (``infra/public.tf``)
call this function, and it disables the API's address, so nothing behind it runs. It only ever
closes. ``scripts/public_switch.py on`` or the next ``terraform apply`` puts the address back.
Environment: ``PUBLIC_API_ID``.
"""

from __future__ import annotations

import os
from typing import Any


def shut(client: Any, api_id: str) -> None:
    client.update_api(ApiId=api_id, DisableExecuteApiEndpoint=True)


def handler(event: dict[str, Any], context: Any = None) -> None:
    """Lambda entry point (``gym_coach.fuse.handler``). Any call shuts the address."""
    import boto3

    shut(boto3.client("apigatewayv2"), os.environ["PUBLIC_API_ID"])

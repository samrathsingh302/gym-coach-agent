"""``infra/public.tf``: what the public role can reach, how the door is shut, and what is capped."""

from __future__ import annotations

import re
from pathlib import Path

from tests.test_gate import tf, tf_block, tf_list

ROOT = Path(__file__).resolve().parent.parent
TEXT = tf("public.tf")


def attr(block: str, key: str) -> str:
    (value,) = re.findall(rf"^\s*{key}\s*=\s*(.+)$", block, re.MULTILINE)
    return value.strip()


def test_the_public_role_is_granted_exactly_its_own_things():
    policy = tf_block(TEXT, 'data "aws_iam_policy_document" "public"')
    assert tf_list(policy, "source_policy_documents") == [
        ["data.aws_iam_policy_document.answer_model.json"]]
    grants = list(zip(tf_list(policy, "actions"), tf_list(policy, "resources"), strict=True))
    table = ["aws_dynamodb_table.public.arn"]
    assert grants == [
        (['"logs:CreateLogStream"', '"logs:PutLogEvents"'],
         ['"${aws_cloudwatch_log_group.public.arn}:*"']),
        (['"bedrock:InvokeModel"'], ["local.default_project_arn"]),
        (['"bedrock:InvokeModel"'], ["local.embed_model_arn"]),
        (['"s3:GetObject"'], ['"${aws_s3_bucket.public.arn}/chunks/*"']),
        (['"s3vectors:QueryVectors"', '"s3vectors:GetVectors"'],
         ["aws_s3vectors_index.public.index_arn"]),
        (['"dynamodb:GetItem"', '"dynamodb:BatchGetItem"'], table),
        (['"dynamodb:UpdateItem"'], table)]
    assert policy.count("statement {") == len(grants) and "not_" not in policy
    # It counts, but it cannot open itself.
    assert tf_list(policy, "values") == [['"month:*"', '"day:*"', '"visitor:*"']]
    assert attr(policy, "variable") == '"dynamodb:LeadingKeys"'


def test_nothing_public_names_anything_private():
    for private in (
        "aws_s3_bucket.data", "aws_s3vectors_vector_bucket.vectors", "aws_s3vectors_index.corpus",
        "local.data_bucket", "local.vector_bucket", "local.index_name", "local.index_arn",
        "local.store_env", "local.functions", "local.policies", "aws_iam_role.fn", "aws_iam_role.ci",
        "aws_lambda_function.ingest", "aws_lambda_function.retrieve", "aws_lambda_function.answer",
        "aws_lambda_function_url", "gym-coach",
    ):
        assert private not in TEXT, private


def test_the_public_role_has_one_policy_and_one_user():
    everything = {p.name: tf(p.name) for p in (ROOT / "infra").glob("*.tf")}
    assert [n for n, t in everything.items() if "aws_iam_role.public" in t] == ["public.tf"]
    attached = tf_block(TEXT, 'resource "aws_iam_role_policy" "public"')
    assert attr(attached, "policy") == "data.aws_iam_policy_document.public.json"
    for wider in ("aws_iam_role_policy_attachment", "aws_iam_policy_attachment",
                  "managed_policy_arns", "inline_policy", "aws_s3_bucket_policy"):
        assert not any(wider in t for t in everything.values()), wider
    assert TEXT.count("aws_iam_role.public.arn") == 1
    function = tf_block(TEXT, 'resource "aws_lambda_function" "public"')
    assert attr(function, "role") == "aws_iam_role.public.arn"
    assert attr(function, "handler") == '"gym_coach.public.handler"'
    assert 'filename         = "${local.build_dir}/public.zip"' in function


def test_it_ships_closed_and_one_value_opens_it():
    variable = tf_block(TEXT, 'variable "public_open"')
    assert attr(variable, "type") == "bool" and attr(variable, "default") == "false"
    assert TEXT.count("var.public_open") == 1
    route = tf_block(TEXT, 'resource "aws_apigatewayv2_route" "public"')
    assert attr(route, "authorization_type") == 'var.public_open ? "NONE" : "AWS_IAM"'
    assert attr(route, "for_each") == 'toset(["GET /", "POST /ask"])'
    assert TEXT.count('resource "aws_apigatewayv2_route"') == 1
    assert "cors_configuration" not in TEXT and "access_log_settings" not in TEXT


def test_the_door_is_throttled_and_closes_after_the_function():
    stage = tf_block(TEXT, 'resource "aws_apigatewayv2_stage" "public"')
    assert attr(stage, "throttling_rate_limit") == "2"
    assert attr(stage, "throttling_burst_limit") == "5"
    assert attr(stage, "auto_deploy") == "true"
    function = tf_block(TEXT, 'resource "aws_lambda_function" "public"')
    assert attr(function, "timeout") == "28"
    permission = tf_block(TEXT, 'resource "aws_lambda_permission" "public"')
    assert attr(permission, "principal") == '"apigateway.amazonaws.com"'
    assert attr(permission, "source_arn") == '"${aws_apigatewayv2_api.public.execution_arn}/*/*"'


def test_the_limits_reach_the_function_under_the_names_it_reads():
    for name, value in (("month_cap_usd", "10"), ("day_cap_usd", "1"), ("visitor_daily", "10")):
        assert attr(tf_block(TEXT, f'variable "public_{name}"'), "default") == value
        assert re.search(rf"GC_{name.upper()}\s*=\s*tostring\(var\.public_{name}\)", TEXT)
    given = set(re.findall(r"^\s+(GC_\w+)\s*=", TEXT, re.MULTILINE))
    code = (ROOT / "src" / "gym_coach" / "public.py").read_text(encoding="utf-8")
    assert given == set(re.findall(r'env\["(GC_\w+)"\]', code)) and len(given) == 10


def test_the_public_data_is_blocked_from_the_web_and_the_counts_expire():
    block = tf_block(TEXT, 'resource "aws_s3_bucket_public_access_block" "public"')
    for key in ("block_public_acls", "block_public_policy", "ignore_public_acls",
                "restrict_public_buckets"):
        assert attr(block, key) == "true"
    assert attr(block, "bucket") == "aws_s3_bucket.public.id"
    table = tf_block(TEXT, 'resource "aws_dynamodb_table" "public"')
    assert attr(table, "billing_mode") == '"PAY_PER_REQUEST"' and attr(table, "hash_key") == '"pk"'
    assert attr(table, "attribute_name") == '"expires"' and attr(table, "enabled") == "true"
    log = tf_block(TEXT, 'resource "aws_cloudwatch_log_group" "public"')
    assert attr(log, "retention_in_days") == "14"
    index = tf_block(TEXT, 'resource "aws_s3vectors_index" "public"')
    private = tf_block(tf("storage.tf"), 'resource "aws_s3vectors_index" "corpus"')
    for key in ("data_type", "dimension", "distance_metric", "non_filterable_metadata_keys"):
        assert attr(index, key) == attr(private, key)


def test_the_private_link_stays_signed_and_is_the_only_output_named_url():
    url = tf_block(tf("lambda.tf"), 'resource "aws_lambda_function_url" "answer"')
    assert attr(url, "authorization_type") == '"AWS_IAM"'
    names = [n for p in (ROOT / "infra").glob("*.tf")
             for n in re.findall(r'^output "(\w+)"', tf(p.name), re.MULTILINE)]
    assert "public_link" in names
    assert [n for n in names if n.lower().endswith("url")] == ["function_url"]


def test_a_flood_shuts_the_address_through_a_role_that_can_do_nothing_else():
    alarm = tf_block(TEXT, 'resource "aws_cloudwatch_metric_alarm" "public_flood"')
    assert re.search(r"for_each = \{ Count = 1000, DataProcessed = 20000000 \}", alarm)
    assert attr(alarm, "namespace") == '"AWS/ApiGateway"' and attr(alarm, "statistic") == '"Sum"'
    assert attr(alarm, "metric_name") == "each.key"
    assert attr(alarm, "alarm_name") == '"${local.public_name}-${each.key}"'
    assert attr(alarm, "period") == "3600" and attr(alarm, "evaluation_periods") == "1"
    assert attr(alarm, "comparison_operator") == '"GreaterThanThreshold"'
    assert attr(alarm, "dimensions") == "{ ApiId = aws_apigatewayv2_api.public.id }"
    assert attr(alarm, "alarm_actions") == "[aws_lambda_function.public_fuse.arn]"
    allowed = tf_block(TEXT, 'resource "aws_lambda_permission" "public_fuse"')
    assert attr(allowed, "principal") == '"lambda.alarms.cloudwatch.amazonaws.com"'
    assert attr(allowed, "source_arn") == "each.value.arn"
    policy = tf_block(TEXT, 'data "aws_iam_policy_document" "public_fuse"')
    assert list(zip(tf_list(policy, "actions"), tf_list(policy, "resources"), strict=True)) == [
        (['"logs:CreateLogStream"', '"logs:PutLogEvents"'],
         ['"${aws_cloudwatch_log_group.public_fuse.arn}:*"']),
        (['"apigateway:PATCH"'], ["aws_apigatewayv2_api.public.arn"])]
    function = tf_block(TEXT, 'resource "aws_lambda_function" "public_fuse"')
    assert attr(function, "handler") == '"gym_coach.fuse.handler"'
    assert attr(function, "role") == "aws_iam_role.public_fuse.arn"
    api = tf_block(TEXT, 'resource "aws_apigatewayv2_api" "public"')
    assert attr(api, "disable_execute_api_endpoint") == "false"

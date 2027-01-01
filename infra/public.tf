# The public page: one Lambda, its own role, its own data and one HTTP API. It ships closed twice:
# `public_open` is false, so both routes need a signed request (a stranger gets 403), and the switch
# item is absent, which the function reads as closed (scripts/public_switch.py on|off|status).
#
# Nothing here reads the private bucket, the private index or the other functions. This file holds
# only published material: the ten sample sessions in tests/fixtures and the CC BY paper passages,
# written by scripts/public_seed.py.

# In this file, not variables.tf: scripts/aws_check.py rewrites that one whole.
variable "public_open" {
  description = "false: the public link answers only signed requests. true: anyone may use it."
  type        = bool
  default     = false
}

variable "public_month_cap_usd" {
  description = "The most the public page may spend on models in a calendar month (UTC), in USD."
  type        = number
  default     = 10
}

variable "public_day_cap_usd" {
  description = "The most the public page may spend on models in a day (UTC), in USD."
  type        = number
  default     = 1
}

variable "public_visitor_daily" {
  description = "Questions one visitor may ask in a day (UTC)."
  type        = number
  default     = 10
}

locals {
  public_name = "${var.project}-public"
}

# --- its own data -------------------------------------------------------------------------------

# force_destroy: everything in it is a copy that public_seed.py can write again.
resource "aws_s3_bucket" "public" {
  bucket        = "${local.public_name}-data-${var.account_id}"
  force_destroy = true
}

resource "aws_s3_bucket_public_access_block" "public" {
  bucket = aws_s3_bucket.public.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3vectors_vector_bucket" "public" {
  vector_bucket_name = "${local.public_name}-vectors"
}

# The same shape as aws_s3vectors_index.corpus, so the paper vectors copy across as they are.
resource "aws_s3vectors_index" "public" {
  index_name         = "public"
  vector_bucket_name = aws_s3vectors_vector_bucket.public.vector_bucket_name

  data_type       = "float32"
  dimension       = 1024
  distance_metric = "cosine"

  metadata_configuration {
    non_filterable_metadata_keys = ["text", "meta"]
  }
}

# --- the switch, the totals and the visitor counts ----------------------------------------------

resource "aws_dynamodb_table" "public" {
  name         = local.public_name
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "pk"

  attribute {
    name = "pk"
    type = "S"
  }

  ttl {
    attribute_name = "expires"
    enabled        = true
  }
}

# --- the role -----------------------------------------------------------------------------------

resource "aws_cloudwatch_log_group" "public" {
  name              = "/aws/lambda/${local.public_name}"
  retention_in_days = 14
}

resource "aws_iam_role" "public" {
  name               = "${local.public_name}-role"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

# answer_model is iam.tf's: Haiku 4.5 through its EU profile and nothing else.
data "aws_iam_policy_document" "public" {
  source_policy_documents = [data.aws_iam_policy_document.answer_model.json]

  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.public.arn}:*"]
  }

  statement {
    sid       = "DefaultProject"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.default_project_arn]
  }

  statement {
    sid       = "Embed"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.embed_model_arn]
  }

  statement {
    sid       = "ReadPublicChunks"
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.public.arn}/chunks/*"]
  }

  statement {
    sid       = "QueryPublicIndex"
    actions   = ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
    resources = [aws_s3vectors_index.public.index_arn]
  }

  statement {
    sid       = "ReadTable"
    actions   = ["dynamodb:GetItem", "dynamodb:BatchGetItem"]
    resources = [aws_dynamodb_table.public.arn]
  }

  # The counters only: the function can read its switch but never set it.
  statement {
    sid       = "Count"
    actions   = ["dynamodb:UpdateItem"]
    resources = [aws_dynamodb_table.public.arn]

    condition {
      test     = "ForAllValues:StringLike"
      variable = "dynamodb:LeadingKeys"
      values   = ["month:*", "day:*", "visitor:*"]
    }
  }
}

resource "aws_iam_role_policy" "public" {
  name   = "${local.public_name}-policy"
  role   = aws_iam_role.public.id
  policy = data.aws_iam_policy_document.public.json
}

# --- the function -------------------------------------------------------------------------------

resource "aws_lambda_function" "public" {
  function_name    = local.public_name
  role             = aws_iam_role.public.arn
  handler          = "gym_coach.public.handler"
  runtime          = "python3.13"
  architectures    = ["arm64"]
  filename         = "${local.build_dir}/public.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/public.zip")
  timeout          = 28 # the HTTP API gives up at 30
  memory_size      = 512

  environment {
    variables = {
      GC_BUCKET         = aws_s3_bucket.public.bucket
      GC_VECTOR_BUCKET  = aws_s3vectors_vector_bucket.public.vector_bucket_name
      GC_INDEX          = aws_s3vectors_index.public.index_name
      GC_EMBED_MODEL    = var.embed_model_id
      GC_ANSWER_MODEL   = var.answer_model_id
      GC_MIN_SIMILARITY = tostring(var.min_similarity)
      GC_PUBLIC_TABLE   = aws_dynamodb_table.public.name
      GC_MONTH_CAP_USD  = tostring(var.public_month_cap_usd)
      GC_DAY_CAP_USD    = tostring(var.public_day_cap_usd)
      GC_VISITOR_DAILY  = tostring(var.public_visitor_daily)
    }
  }

  depends_on = [aws_cloudwatch_log_group.public, aws_iam_role_policy.public]
}

# --- the door -----------------------------------------------------------------------------------

# An HTTP API, not a function URL: a URL has no limit on requests. No access log is set, so no
# visitor's address is written down.
resource "aws_apigatewayv2_api" "public" {
  name          = local.public_name
  protocol_type = "HTTP"

  # The fuse sets this to true; an apply puts the address back.
  disable_execute_api_endpoint = false
}

resource "aws_apigatewayv2_integration" "public" {
  api_id                 = aws_apigatewayv2_api.public.id
  integration_type       = "AWS_PROXY"
  integration_uri        = aws_lambda_function.public.invoke_arn
  payload_format_version = "2.0"
}

resource "aws_apigatewayv2_route" "public" {
  for_each = toset(["GET /", "POST /ask"])

  api_id             = aws_apigatewayv2_api.public.id
  route_key          = each.value
  target             = "integrations/${aws_apigatewayv2_integration.public.id}"
  authorization_type = var.public_open ? "NONE" : "AWS_IAM"
}

resource "aws_apigatewayv2_stage" "public" {
  api_id      = aws_apigatewayv2_api.public.id
  name        = "$default"
  auto_deploy = true

  default_route_settings {
    throttling_rate_limit  = 2
    throttling_burst_limit = 5
  }
}

resource "aws_lambda_permission" "public" {
  statement_id  = "PublicApi"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.public.function_name
  principal     = "apigateway.amazonaws.com"
  source_arn    = "${aws_apigatewayv2_api.public.execution_arn}/*/*"
}

# --- the fuse -----------------------------------------------------------------------------------

# The model cap does not cover gateway, Lambda and transfer charges, and a throttle is only a
# target. So an hour far above normal use calls a function that switches the address off
# (src/gym_coach/fuse.py). Use just under both limits all month adds about USD 4.
resource "aws_cloudwatch_log_group" "public_fuse" {
  name              = "/aws/lambda/${local.public_name}-fuse"
  retention_in_days = 14
}

resource "aws_iam_role" "public_fuse" {
  name               = "${local.public_name}-fuse-role"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

data "aws_iam_policy_document" "public_fuse" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.public_fuse.arn}:*"]
  }

  statement {
    sid       = "ShutTheAddress"
    actions   = ["apigateway:PATCH"]
    resources = [aws_apigatewayv2_api.public.arn]
  }
}

resource "aws_iam_role_policy" "public_fuse" {
  name   = "${local.public_name}-fuse-policy"
  role   = aws_iam_role.public_fuse.id
  policy = data.aws_iam_policy_document.public_fuse.json
}

resource "aws_lambda_function" "public_fuse" {
  function_name    = "${local.public_name}-fuse"
  role             = aws_iam_role.public_fuse.arn
  handler          = "gym_coach.fuse.handler"
  runtime          = "python3.13"
  architectures    = ["arm64"]
  filename         = "${local.build_dir}/public.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/public.zip")
  timeout          = 30
  memory_size      = 256

  environment {
    variables = { PUBLIC_API_ID = aws_apigatewayv2_api.public.id }
  }

  depends_on = [aws_cloudwatch_log_group.public_fuse, aws_iam_role_policy.public_fuse]
}

resource "aws_cloudwatch_metric_alarm" "public_flood" {
  for_each = { Count = 1000, DataProcessed = 20000000 } # requests, and bytes, in one hour

  alarm_name          = "${local.public_name}-${each.key}"
  alarm_description   = "Far above normal use: shuts the public page's address."
  namespace           = "AWS/ApiGateway"
  metric_name         = each.key
  dimensions          = { ApiId = aws_apigatewayv2_api.public.id }
  statistic           = "Sum"
  period              = 3600
  evaluation_periods  = 1
  comparison_operator = "GreaterThanThreshold"
  threshold           = each.value
  treat_missing_data  = "notBreaching"
  alarm_actions       = [aws_lambda_function.public_fuse.arn]
}

resource "aws_lambda_permission" "public_fuse" {
  for_each = aws_cloudwatch_metric_alarm.public_flood

  statement_id  = "Alarm${each.key}"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.public_fuse.function_name
  principal     = "lambda.alarms.cloudwatch.amazonaws.com"
  source_arn    = each.value.arn
}

# Not named "…url": scripts/ask.py takes the one output that is, and signs questions to it.
output "public_link" {
  description = "The public page. While public_open is false, sign requests for service execute-api."
  value       = aws_apigatewayv2_api.public.api_endpoint
}

output "public_table" {
  description = "DynamoDB table with the public page's switch, totals and visitor counts."
  value       = aws_dynamodb_table.public.name
}

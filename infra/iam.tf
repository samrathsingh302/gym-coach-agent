# One execution role per Lambda, least privilege, plus its log group (14-day retention).
#
# Bedrock ARNs are built from variables, never typed:
# - the answer model is an EU geo inference profile, so a call needs the profile ARN AND the
#   foundation model in every region the profile routes to. The model id is exact (the profile id
#   with its geo prefix removed); the region is `*` because the profile's destination regions are
#   AWS's, not this config's, and the `bedrock:InferenceProfileArn` condition limits the
#   foundation-model grant to calls made THROUGH this one profile (Bedrock user guide,
#   "Prerequisites for inference profiles").
# - the embed model is in-region on demand: one foundation-model ARN.
# - every bedrock-runtime call also needs bedrock:InvokeModel on the account's default project,
#   `arn:aws:bedrock:<region>:<account-id>:project/default` (Bedrock API reference, InvokeModel
#   and Converse: "on both the inference target and the project"; user guide, "Projects").

locals {
  default_project_arn     = "arn:aws:bedrock:${var.region}:${var.account_id}:project/default"
  answer_profile_arn      = "arn:aws:bedrock:${var.region}:${var.account_id}:inference-profile/${var.answer_model_id}"
  answer_foundation_model = replace(var.answer_model_id, "/^(eu|us|apac|global|jp|au|ca)\\./", "")
  answer_foundation_arn   = "arn:aws:bedrock:*::foundation-model/${local.answer_foundation_model}"
  embed_model_arn         = "arn:aws:bedrock:${var.region}::foundation-model/${var.embed_model_id}"
  data_bucket_arn         = aws_s3_bucket.data.arn
  index_arn               = aws_s3vectors_index.corpus.index_arn
}

data "aws_iam_policy_document" "assume_lambda" {
  statement {
    actions = ["sts:AssumeRole"]

    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "fn" {
  for_each = local.functions

  name               = "${each.value}-role"
  assume_role_policy = data.aws_iam_policy_document.assume_lambda.json
}

resource "aws_cloudwatch_log_group" "fn" {
  for_each = local.functions

  name              = "/aws/lambda/${each.value}"
  retention_in_days = 14
}

# What every role needs: its own log group, and the default Bedrock project (all three invoke).
data "aws_iam_policy_document" "base" {
  for_each = local.functions

  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.fn[each.key].arn}:*"]
  }

  statement {
    sid       = "DefaultProject"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.default_project_arn]
  }
}

# The answer model through its EU profile: the profile (GetInferenceProfile is "Required to run
# inference with an inference profile" — user guide, "Prerequisites for running model inference"),
# and its regional foundation models only when reached through that profile.
data "aws_iam_policy_document" "answer_model" {
  statement {
    sid       = "AnswerProfile"
    actions   = ["bedrock:InvokeModel", "bedrock:GetInferenceProfile"]
    resources = [local.answer_profile_arn]
  }

  statement {
    sid       = "AnswerRegionalModels"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.answer_foundation_arn]

    condition {
      test     = "StringEquals"
      variable = "bedrock:InferenceProfileArn"
      values   = [local.answer_profile_arn]
    }
  }
}

# Ingest: list the data bucket (a missing raw/ or chunks/ object must read as NoSuchKey, which S3
# returns only with s3:ListBucket on the bucket), read raw/, read and write chunks/, put / get /
# list / delete vectors in the one index, embed.
data "aws_iam_policy_document" "ingest" {
  source_policy_documents = [data.aws_iam_policy_document.base["ingest"].json]

  statement {
    sid       = "ListData"
    actions   = ["s3:ListBucket"]
    resources = [local.data_bucket_arn]
  }

  statement {
    sid       = "ReadRaw"
    actions   = ["s3:GetObject"]
    resources = ["${local.data_bucket_arn}/raw/*"]
  }

  statement {
    sid       = "ReadWriteChunks"
    actions   = ["s3:GetObject", "s3:PutObject"]
    resources = ["${local.data_bucket_arn}/chunks/*"]
  }

  statement {
    sid = "Vectors"
    actions = [
      "s3vectors:PutVectors",
      "s3vectors:GetVectors",
      "s3vectors:ListVectors",
      "s3vectors:DeleteVectors",
    ]
    resources = [local.index_arn]
  }

  statement {
    sid       = "Embed"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.embed_model_arn]
  }
}

# Retrieve: read chunks/ (GetObject covers HeadObject), query the index with metadata (QueryVectors
# with returnMetadata also needs GetVectors — S3 Vectors API reference, QueryVectors), embed the
# question, and the answer model for the query plan.
data "aws_iam_policy_document" "retrieve" {
  source_policy_documents = [
    data.aws_iam_policy_document.base["retrieve"].json,
    data.aws_iam_policy_document.answer_model.json,
  ]

  statement {
    sid       = "ReadChunks"
    actions   = ["s3:GetObject"]
    resources = ["${local.data_bucket_arn}/chunks/*"]
  }

  statement {
    sid       = "Query"
    actions   = ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
    resources = [local.index_arn]
  }

  statement {
    sid       = "Embed"
    actions   = ["bedrock:InvokeModel"]
    resources = [local.embed_model_arn]
  }
}

# Answer: invoke retrieve, the answer model, write one usage object per request.
data "aws_iam_policy_document" "answer" {
  source_policy_documents = [
    data.aws_iam_policy_document.base["answer"].json,
    data.aws_iam_policy_document.answer_model.json,
  ]

  statement {
    sid       = "InvokeRetrieve"
    actions   = ["lambda:InvokeFunction"]
    resources = [aws_lambda_function.retrieve.arn]
  }

  statement {
    sid       = "WriteUsage"
    actions   = ["s3:PutObject"]
    resources = ["${local.data_bucket_arn}/eval/usage/*"]
  }
}

locals {
  policies = {
    ingest   = data.aws_iam_policy_document.ingest.json
    retrieve = data.aws_iam_policy_document.retrieve.json
    answer   = data.aws_iam_policy_document.answer.json
  }
}

resource "aws_iam_role_policy" "fn" {
  for_each = local.functions

  name   = "${each.value}-policy"
  role   = aws_iam_role.fn[each.key].id
  policy = local.policies[each.key]

  lifecycle {
    precondition {
      condition     = startswith(var.answer_model_id, "eu.")
      error_message = "answer_model_id must be the EU geo inference profile id (eu.…); iam.tf builds its profile and regional ARNs from it."
    }
  }
}

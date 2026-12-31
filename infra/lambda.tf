# Three Python 3.13 arm64 Lambdas from the zips scripts/package.py builds into build/, and one
# function URL on answer with AWS_IAM auth (plan Q4 default). The zips are deterministic, so
# source_code_hash only changes when the shipped bytes do.
# Run `uv run python scripts/package.py` first: on a fresh clone build/*.zip do not exist yet, and
# validate/plan fail at filebase64sha256 ("open ../build/<fn>.zip").

locals {
  build_dir = "${path.module}/../build"

  store_env = {
    GC_BUCKET        = aws_s3_bucket.data.bucket
    GC_VECTOR_BUCKET = aws_s3vectors_vector_bucket.vectors.vector_bucket_name
    GC_INDEX         = aws_s3vectors_index.corpus.index_name
    GC_EMBED_MODEL   = var.embed_model_id
  }
}

resource "aws_lambda_function" "ingest" {
  function_name    = local.functions.ingest
  role             = aws_iam_role.fn["ingest"].arn
  handler          = "gym_coach.ingest.handler"
  runtime          = "python3.13"
  architectures    = ["arm64"]
  filename         = "${local.build_dir}/ingest.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/ingest.zip")
  timeout          = 900
  memory_size      = 1024

  environment {
    variables = local.store_env
  }

  depends_on = [aws_cloudwatch_log_group.fn, aws_iam_role_policy.fn]
}

resource "aws_lambda_function" "retrieve" {
  function_name    = local.functions.retrieve
  role             = aws_iam_role.fn["retrieve"].arn
  handler          = "gym_coach.retrieve.handler"
  runtime          = "python3.13"
  architectures    = ["arm64"]
  filename         = "${local.build_dir}/retrieve.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/retrieve.zip")
  timeout          = 30
  memory_size      = 512

  environment {
    variables = merge(local.store_env, {
      GC_ANSWER_MODEL   = var.answer_model_id
      GC_MIN_SIMILARITY = tostring(var.min_similarity)
      GC_RERANK_KIND    = "listwise" # used only when a request asks: rerank true
    })
  }

  # Not on aws_iam_role_policy.fn: the answer policy names this function's ARN (a cycle).
  depends_on = [aws_cloudwatch_log_group.fn]
}

# No reserved concurrency: the account's limit is 10 concurrent executions and Lambda keeps 10
# unreserved, so reserving any is refused ("decreases account's UnreservedConcurrentExecution
# below its minimum value of [10]", job ticket 3's first apply, 26/11/2026). The account limit of
# 10 is itself the cap on what a stranger or a loop could spend.
resource "aws_lambda_function" "answer" {
  function_name    = local.functions.answer
  role             = aws_iam_role.fn["answer"].arn
  handler          = "gym_coach.api.handler"
  runtime          = "python3.13"
  architectures    = ["arm64"]
  filename         = "${local.build_dir}/answer.zip"
  source_code_hash = filebase64sha256("${local.build_dir}/answer.zip")
  timeout          = 60
  memory_size      = 512

  environment {
    variables = {
      GC_BUCKET       = aws_s3_bucket.data.bucket
      GC_RETRIEVE_FN  = aws_lambda_function.retrieve.function_name
      GC_ANSWER_MODEL = var.answer_model_id
    }
  }

  depends_on = [aws_cloudwatch_log_group.fn, aws_iam_role_policy.fn]
}

resource "aws_lambda_function_url" "answer" {
  function_name      = aws_lambda_function.answer.function_name
  authorization_type = "AWS_IAM"
}

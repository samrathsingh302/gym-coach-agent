# The eval gate's identity: GitHub Actions signs in with a short-lived OIDC token (no stored key) and
# assumes `gym-coach-ci`, which can read what `eval/gate.py` reads and call the two models it calls.

resource "aws_iam_openid_connect_provider" "github" {
  url            = "https://token.actions.githubusercontent.com"
  client_id_list = ["sts.amazonaws.com"]
}

locals {
  # The numbers are GitHub's ids for the owner and the repository. This repository's tokens carry
  # them in the subject (immutable subjects), so a deleted name that someone else registers again
  # cannot sign in here. A subject without them never matches.
  ci_subject = "repo:samrathsingh302@138598207/gym-coach-agent@1446525437"
}

# Exact pushes to two branches: no pattern, no pull request, no tag and no environment.
data "aws_iam_policy_document" "ci_trust" {
  statement {
    sid     = "GitHubPush"
    actions = ["sts:AssumeRoleWithWebIdentity"]

    principals {
      type        = "Federated"
      identifiers = [aws_iam_openid_connect_provider.github.arn]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:aud"
      values   = ["sts.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "token.actions.githubusercontent.com:sub"
      values = [
        "${local.ci_subject}:ref:refs/heads/main",
        "${local.ci_subject}:ref:refs/heads/ci-proof",
      ]
    }
  }
}

resource "aws_iam_role" "ci" {
  name                 = "${var.project}-ci"
  description          = "GitHub Actions eval gate (.github/workflows/eval.yml)."
  assume_role_policy   = data.aws_iam_policy_document.ci_trust.json
  max_session_duration = 3600 # one hour: the least IAM allows here
}

# What the gate does from the runner: retrieve's reads plus the answer model. Not `base` (its log
# writes are the Lambdas'), and no ListBucket: a missing chunks/hevy.jsonl reads as 403, not 404.
data "aws_iam_policy_document" "ci" {
  source_policy_documents = [data.aws_iam_policy_document.answer_model.json]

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
    sid       = "ReadHistory"
    actions   = ["s3:GetObject"]
    resources = ["${local.data_bucket_arn}/chunks/hevy.jsonl"]
  }

  statement {
    sid       = "Query"
    actions   = ["s3vectors:QueryVectors", "s3vectors:GetVectors"]
    resources = [local.index_arn]
  }
}

resource "aws_iam_role_policy" "ci" {
  name   = "${var.project}-ci-policy"
  role   = aws_iam_role.ci.id
  policy = data.aws_iam_policy_document.ci.json
}

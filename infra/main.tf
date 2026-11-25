# B1 infrastructure (plan ticket 3 (a); written and validated offline by ticket 3a).
# Provider docs read on 25/11/2026 for v6.74.0 (the version pinned in .terraform.lock.hcl).

terraform {
  required_version = ">= 1.9"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.74"
    }
  }
}

provider "aws" {
  region              = var.region
  allowed_account_ids = [var.account_id]

  default_tags {
    tags = {
      project = var.project
      chain   = "20261105-x-gym-coach-agent"
    }
  }
}

locals {
  data_bucket   = "${var.project}-data-${var.account_id}"
  vector_bucket = "${var.project}-vectors"
  index_name    = "corpus"

  functions = {
    ingest   = "${var.project}-ingest"
    retrieve = "${var.project}-retrieve"
    answer   = "${var.project}-answer"
  }
}

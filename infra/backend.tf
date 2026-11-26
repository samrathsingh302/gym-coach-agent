# Terraform state lives in S3 in the same account, never in git (plan ticket 2 (c)).
# The bucket is the one resource made outside Terraform, once and idempotently, by:
#   uv run python scripts/aws_check.py --profile gym-coach --region eu-north-1 \
#     --expect-account 516296208288 --create-state-bucket
terraform {
  backend "s3" {
    bucket       = "gym-coach-tfstate-516296208288"
    key          = "b1/terraform.tfstate"
    region       = "eu-north-1"
    use_lockfile = true
  }
}

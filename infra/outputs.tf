# `function_url` is the ONLY output whose name ends in `url`: scripts/ask.py reads the one such
# output holding an https value from `terraform -chdir=infra output -json`.

output "function_url" {
  description = "The answer endpoint (AWS_IAM auth; sign with scripts/ask.py)."
  value       = aws_lambda_function_url.answer.function_url
}

output "data_bucket" {
  description = "S3 bucket for raw/, chunks/ and eval/."
  value       = aws_s3_bucket.data.bucket
}

output "vector_bucket" {
  description = "S3 Vectors bucket."
  value       = aws_s3vectors_vector_bucket.vectors.vector_bucket_name
}

output "vector_index" {
  description = "S3 Vectors index."
  value       = aws_s3vectors_index.corpus.index_name
}

output "ingest_function" {
  description = "Ingest Lambda name."
  value       = aws_lambda_function.ingest.function_name
}

output "retrieve_function" {
  description = "Retrieve Lambda name."
  value       = aws_lambda_function.retrieve.function_name
}

output "answer_function" {
  description = "Answer Lambda name (behind function_url)."
  value       = aws_lambda_function.answer.function_name
}

output "ci_role_arn" {
  description = "Role GitHub Actions assumes for the eval gate (repository variable AWS_ROLE_ARN)."
  value       = aws_iam_role.ci.arn
}

# The data bucket (raw/, chunks/, eval/) and the S3 Vectors bucket with its one index.

resource "aws_s3_bucket" "data" {
  bucket = local.data_bucket
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id

  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket = aws_s3_bucket.data.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3vectors_vector_bucket" "vectors" {
  vector_bucket_name = local.vector_bucket
}

# 1024 dimensions, cosine, float32 (Titan Text Embeddings V2, normalised). `text` and `meta` are
# non-filterable: they are carried for the answer, never filtered on
# (gym_coach.models.NON_FILTERABLE_KEYS).
resource "aws_s3vectors_index" "corpus" {
  index_name         = local.index_name
  vector_bucket_name = aws_s3vectors_vector_bucket.vectors.vector_bucket_name

  data_type       = "float32"
  dimension       = 1024
  distance_metric = "cosine"

  metadata_configuration {
    non_filterable_metadata_keys = ["text", "meta"]
  }
}

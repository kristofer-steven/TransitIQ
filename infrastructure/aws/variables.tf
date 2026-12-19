variable "aws_region" {
  description = "AWS region for TransitIQ lakehouse and ECS Fargate deployment."
  type        = string
  default     = "us-east-1"
}

variable "project_name" {
  description = "Resource naming prefix."
  type        = string
  default     = "transitiq"
}

variable "environment" {
  description = "Deployment environment (dev, staging, prod)."
  type        = string
  default     = "prod"
}

variable "lakehouse_bucket_name" {
  description = "Globally unique S3 bucket name for curated Parquet and DuckDB snapshots."
  type        = string
  default     = "transitiq-lakehouse-prod"
}

variable "container_image_tag" {
  description = "Docker image tag pushed to ECR."
  type        = string
  default     = "v1.0.0"
}

variable "monthly_budget_limit_usd" {
  description = "Monthly AWS spend cap guardrail (USD) per PRD §14/§16."
  type        = string
  default     = "50"
}

variable "alert_email" {
  description = "Email address for AWS Budgets spend threshold alerts."
  type        = string
  default     = "ops@example.com"
}

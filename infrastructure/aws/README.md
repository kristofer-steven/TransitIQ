# TransitIQ AWS Cloud Deployment (S3 + ECS Fargate)

This directory contains Terraform Infrastructure-as-Code (`>= 1.6`) to deploy TransitIQ to AWS:

- **Amazon S3 (`aws_s3_bucket.lakehouse`):** Versioned, private bucket storing curated Yellow/Green/HVFHV Parquet partitions and DuckDB snapshots.
- **Amazon ECR (`aws_ecr_repository.app`):** Immutable container registry with vulnerability scanning enabled.
- **Amazon ECS Fargate (`aws_ecs_cluster.main`, `aws_ecs_task_definition.transitiq`):** Runs the FastAPI backend (`:8000`, healthcheck `/api/v1/health`) and Streamlit frontend (`:8501`) with least-privilege read-only S3 IAM roles and Secrets Manager injection for `GEMINI_API_KEY` & `DATABASE_URL`.
- **AWS Budgets (`aws_budgets_budget.monthly_spend_cap`):** Enforces a \$50/month spend threshold alert guardrail.

## Deployment Commands

```bash
cd infrastructure/aws
terraform init
terraform plan -var="lakehouse_bucket_name=transitiq-lakehouse-<unique-id>" -var="alert_email=you@domain.com"
terraform apply
```

## Teardown

```bash
terraform destroy
```

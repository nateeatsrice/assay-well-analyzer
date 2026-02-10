terraform {
  required_version = ">= 1.5.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

# ── Variables ────────────────────────────────────────────────────────────────

variable "aws_region" {
  default     = "us-east-1"
  description = "AWS region for all resources"
}

variable "project_name" {
  default     = "assay-well-analyzer"
  description = "Project name used for resource naming"
}

variable "db_password" {
  sensitive   = true
  description = "Password for the RDS PostgreSQL instance"
}

# ── S3 bucket for plate images ───────────────────────────────────────────────

resource "aws_s3_bucket" "plate_images" {
  bucket = "${var.project_name}-plate-images"

  tags = {
    Project = var.project_name
  }
}

resource "aws_s3_bucket_versioning" "plate_images" {
  bucket = aws_s3_bucket.plate_images.id
  versioning_configuration {
    status = "Enabled"
  }
}

# ── ECR repository for Docker images ─────────────────────────────────────────

resource "aws_ecr_repository" "api" {
  name                 = "${var.project_name}-api"
  image_tag_mutability = "MUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }

  tags = {
    Project = var.project_name
  }
}

# ── RDS PostgreSQL (TimescaleDB-compatible) ──────────────────────────────────

resource "aws_db_instance" "assay_db" {
  identifier     = "${var.project_name}-db"
  engine         = "postgres"
  engine_version = "16.3"
  instance_class = "db.t3.micro"

  allocated_storage     = 20
  max_allocated_storage = 50
  storage_type          = "gp3"

  db_name  = "assay_db"
  username = "assay"
  password = var.db_password

  publicly_accessible = false
  skip_final_snapshot = true

  tags = {
    Project = var.project_name
  }
}

# ── Outputs ──────────────────────────────────────────────────────────────────

output "s3_bucket_name" {
  value = aws_s3_bucket.plate_images.bucket
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "rds_endpoint" {
  value = aws_db_instance.assay_db.endpoint
}

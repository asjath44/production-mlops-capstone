# Terraform skeleton — example only, NOT applied. Shows the cloud resources
# a production version would provision: container registry, managed
# Kubernetes/ECS service, object storage for artifacts, and a database
# for experiment tracking / model registry metadata.
terraform {
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.0" }
  }
}

variable "region" { default = "ap-south-1" }
variable "image_tag" { default = "latest" }

provider "aws" { region = var.region }

resource "aws_ecr_repository" "api" {
  name = "production-mlops-capstone"
}

resource "aws_s3_bucket" "artifacts" {
  bucket = "mlops-capstone-artifacts-example"
}

resource "aws_db_instance" "registry" {
  identifier     = "mlops-registry-example"
  engine         = "postgres"
  instance_class = "db.t4g.micro"
  # credentials via Secrets Manager in a real deployment
}

output "registry_url" { value = aws_ecr_repository.api.repository_url }

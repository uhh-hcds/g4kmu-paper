terraform {
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "4.43.1"
    }
  }
  backend "gcs" {
    bucket = "tf-state-g4k"
    prefix = "terraform/state"
  }
}

locals {
  project = "dida-infrastructure"
  region  = "europe-west3"
  zone    = "europe-west3-b"
}


provider "google" {
  project = local.project
  region  = local.region
  zone    = local.zone
}

resource "google_artifact_registry_repository" "image_repo_g4k" {
  location      = local.region
  repository_id = "image-repo-g4k"
  description   = "Registry for docker images maintained by mlops circle"
  format        = "DOCKER"
}

locals {
  mlflow_image = join("/", [
    "${local.region}-docker.pkg.dev",
    "${local.project}",
    "${google_artifact_registry_repository.image_repo_g4k.repository_id}",
    "mlflow:latest"
  ])
}

output "mlflow_image" {
  value       = local.mlflow_image
  description = "Location of the mlflow docker image."
}

module "mlflow" {
  source  = "./tf/mlflow"
  project = local.project
  region  = local.region
  image   = local.mlflow_image
}


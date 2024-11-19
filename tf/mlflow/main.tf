resource "google_storage_bucket" "artifact_bucket" {
  name     = "${var.project}-mlflow-artifacts-g4k"
  project  = var.project
  location = var.region
}

locals {
  db_connection = "dida-infrastructure:europe-west3:cluster-db"
}

resource "google_cloud_run_service" "main" {
  name     = var.serving_name
  project  = var.project
  location = var.region
  template {
    spec {
      containers {
        image = var.image
        ports {
          container_port = 8080
        }
        args = ["--backend-store-uri",
          join("", [
            "postgresql://",
            "${var.db_user_name}:${var.db_user_password}",
            "@/${var.db_name}",
            "?host=/cloudsql/",
            "${local.db_connection}"
          ]),
          "--artifacts-destination",
          "gs://${google_storage_bucket.artifact_bucket.name}/artifacts",
	  "--serve-artifacts",
	  "--default-artifact-root", 
	  "mlflow-artifacts:/"
        ]
        resources {
          limits = { cpu = "1000m", memory = "2Gi" }
        }
      }
    }
    metadata {
      annotations = {
        "autoscaling.knative.dev/maxScale"      = "5"
        "run.googleapis.com/cloudsql-instances" = local.db_connection
      }
    }

  }
  traffic {
    percent         = 100
    latest_revision = true
  }
  autogenerate_revision_name = true
}


resource "google_cloud_run_service_iam_member" "run_all_users" {
  project  = google_cloud_run_service.main.project
  service  = google_cloud_run_service.main.name
  location = google_cloud_run_service.main.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}

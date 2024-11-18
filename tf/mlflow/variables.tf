variable "image" {
  description = "Location of mlflow docker image"
  type        = string
}
variable "db_name" {
  description = "Name of mlflow database"
  type        = string
  default     = "mlflow-g4k"
}

variable "db_user_name" {
  description = "Name of mlflow database user"
  type        = string
  default     = "mlflow-g4k"
}

variable "db_user_password" {
  description = "Password of mlflow database user"
  type        = string
  default     = "secret-please-put-good-password"
}

variable "db_size_gb" {
  description = "Size of mlflow database disk (in GB)"
  type        = string
  default     = 10
}


variable "serving_name" {
  description = "Name of mlflow serving service"
  type        = string
  default     = "mlflow-g4k-serving"
}

variable "project" {
  description = "Project id of GCP project"
  type        = string
}

variable "region" {
  description = "Location of deployed resources"
  type        = string
}

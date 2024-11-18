# MLFlow terraform module

This module deploys an [mlflow]( https://mlflow.org/docs/latest/tracking.html) tracking server to GCP.

## MLFlow deployment

### Deployed resources
We are implementing scenario 4 outlined [here](https://www.mlflow.org/docs/latest/tracking.html#scenario-4-mlflow-with-remote-tracking-server-backend-and-artifact-stores)
This consists of the following resources
- A remote tracking server, implemented as a Cloud Run service
- A backend store, implemented as a Cloud SQL Postgres instance
- An artifact store, implemented as a GCP bucket

### Using this module
A minimal configuration for this module looks as follows:

```terraform
module "mlflow" {
  source  = "./modules/mlflow"
  project = "<project"
  region  = "<region>"
  image   = "<image>"
}
```
Here `project` and `region` are the names of the GCP project resp. region where the resources should be deployed.
The image variable should point to the path of an mlflow image uploaded to a GCP artifact registry.

This mlflow image can be conveniently created as follows:
1. Extend your terraform configuration to include an artifact registry resource and an output for the image link:
```terraform
locals {
  project = "<project>"
  region  = "<region>"
}

resource "google_artifact_registry_repository" "image_repo" {
  location      = local.region
  repository_id = "image-repo"
  description   = "Registry for docker images maintained by mlops circle"
  format        = "DOCKER"
}

locals {
  mlflow_image = join("/", [
    "${local.region}-docker.pkg.dev",
    "${local.project}",
    "${google_artifact_registry_repository.image_repo.repository_id}",
    "mlflow"
  ])
}

output "mlflow_image" {
  value       = local.mlflow_image
  description = "Location of the mlflow docker image."
}
```

2. Run `terraform apply` to create the artifact registry.
3. Build and push the image by running
```bash
./push_image.sh
```
4. Enable the mlflow module by adding
```terraform
module "mlflow" {
  source  = "./modules/mlflow"
  project = local.project
  region  = local.region
  image   = local.mlflow_image
}
```
5. Deploy the mlflow service by running `terraform apply`.


## Logging experiments with mlflow
Logging experiments requires the [mlflow](https://github.com/mlflow/mlflow) python module.

### Client example
A convenient wrapper around the `mlflow` client could look as follows:
```python
import logging

import mlflow
from mlflow.exceptions import MlflowException

logger = logging.getLogger(__name__)


class MLFlowLogger:
    """Wrapped mlflow logger."""

    def log(
        self, name: str, value: float | int, global_step: int | None = None
    ) -> None:
        """Log scalar metrics.

        Args:
            name: The metric name
            value: The metric value
            global_step: The training step at which the value was obtained.
        """
        try:
            mlflow.log_metric(key=name, value=float(value), step=global_step)
        except MlflowException as e:
            logger.warning("mlflow exception: %s", str(e))
            
    def log_dict(
        self, values_dict: dict[str, float | int], global_step: int | None = None
    ) -> None:
        """Log dictionary of metrics.

        Args:
            values_dict: Dictionary of metric names and values.
            global_step: The training step at which the values was obtained.
        """
        try:
            mlflow.log_metrics(values_dict, global_step=global_step)
        except MlflowException as e:
            logger.warning("mlflow exception: %s", str(e))

    def log_hparams(self, hparams: Mapping[str, str | int | float | None]) -> None:
        """Log model hyperparameters with performance metrics."""
        try:
            mlflow.log_params(hparams)
        except MlflowException as e:
            logger.warning("mlflow exception: %s", str(e))

    def log_model(self, model: str) -> None:
        """Log model as artifacts."""
        try:
            mlflow.log_artifact(model)
        except MlflowException as e:
            logger.warning("mlflow exception: %s", str(e))

    def get_runid(self) -> str:
        """Get current run id."""
        return mlflow.active_run().info.run_id  # type: ignore[no-any-return]

    def artifact_uri(self) -> str:
        """Get current artifact uri."""
        return mlflow.get_artifact_uri()  # type: ignore[no-any-return]
```

`mlflow` requires starting and stopping experiments explicitly. A convenient way to do this is via a context manager:
```python
def mlflow_run(
    experiment_name: str,
    tags: Optional[dict[str, str]] = None,
    mlflow_uri: str | None = None,
) -> Generator[MLFlowLogger, None, None]:
    """Create new mlflow run.

    Args:
        experiment_name: Name of the experiment
        mlflow_uri: URI to mlflow tracking server.
            If not provided, read it from the global settings.

    Yields:
        Configured mlflow logger.
    """
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment(experiment_name=experiment_name)

    with mlflow.start_run():
        if tags is not None:
            for key, value in tags.items():
                mlflow.set_tag(key, value)
        yield MLFlowLogger()
```

Metrics and hyperparameters for a new run within an experiment can then be logged as follows:
```python
with mlflow_run(experiment_name, tags, mlflow_uri) as mlflow_logger:
    ...
    mlflow_logger.log("loss", loss.item, global_step=global_step) # Log metrics
    mlflow_logger.log_hparams(hparams) # Log hyperparameters
```
## Accessing the Database
The underlying Cloud SQL database sits behind the [Cloud SQL Auth Proxy]( https://cloud.google.com/sql/docs/postgres/sql-proxy).

To access the database locally, one must first connect to the proxy as outlined [here](https://cloud.google.com/sql/docs/postgres/connect-auth-proxy):

1. Download the proxy script and make it executable:
```sh
curl -o cloud-sql-proxy https://storage.googleapis.com/cloud-sql-connectors/cloud-sql-proxy/v2.1.2/cloud-sql-proxy.linux.amd64
chmod +x cloud-sql-proxy
```

2. Start the proxy with the connection name of the Cloud SQL instance
```sh
./cloud-sql-proxy <connection-name>
```
The script uses the gcloud application-default credentials. If the command can't find the credentials, run `gcloud auth application-default login`.

3. The database should now be accessible on `127.0.0.1:5432` and we can use e.g. psql to login:
```sh
psql -U <db_user_name> -h 127.0.0.1 -p 5432 <db_name>
```

### Running database migrations
Sometimes updating the mlflow backend requires manually running the migrations. To do this:
1. Create a backup of the current database state.
2. Set up the proxy as outlined above.
3. Run the `mlflow db` migration with:
```
 mlflow db upgrade "postgresql://<db_user_name>:<db_user_password>@127.0.0.1:5432/<db_name>"
```


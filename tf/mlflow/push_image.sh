#!/bin/bash

set -euo pipefail

if [ -z "${TAG:-}" ]; then
   TERRAFORM_MAIN_DIR="$(dirname "$0")/../../"
   TAG="$(terraform -chdir="$TERRAFORM_MAIN_DIR" output -raw mlflow_image)"
fi

BASE_DOMAIN="$(echo "$TAG" | cut -d '/' -f 1)"

echo $TAG
echo $BASE_DOMAIN

gcloud auth configure-docker "$BASE_DOMAIN"
docker build -t "$TAG" .
docker push "$TAG"

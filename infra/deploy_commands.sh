#!/usr/bin/env bash
#
# End-to-end deploy runbook: Azure ML training/registry + Container Apps serving.
# Run from anywhere AFTER `az login` — the script cd's to the repo root itself.
# Nothing here is destructive.
#
# Prereqs:
#   az login
#   az account set --subscription "<sub id>"
#   az extension add -n ml
#   az extension add -n containerapp
#   az provider register -n Microsoft.App
#   az provider register -n Microsoft.OperationalInsights
#
set -euo pipefail
cd "$(dirname "$0")/.."          # repo root

# ---- Config (edit these) ---------------------------------------------------
export LOCATION="eastus"
export RG="fraud-detection-rg"
export WORKSPACE="fraud-ml-ws"
export COMPUTE="cpu-cluster"
export ACR="frauddetacr$RANDOM"     # must be globally unique, lowercase alnum
export IMAGE="fraud-scoring"
export TAG="v1"
export ACA_ENV="fraud-aca-env"
export ACA_APP="fraud-scoring-api"

# ---- Step 1: Resource group ------------------------------------------------
az group create -n "$RG" -l "$LOCATION"

# ---- Step 2: Azure ML workspace + compute ----------------------------------
az ml workspace create -n "$WORKSPACE" -g "$RG" -l "$LOCATION"
az ml compute create -n "$COMPUTE" -g "$RG" -w "$WORKSPACE" \
  --type AmlCompute --size Standard_DS2_v2 --min-instances 0 --max-instances 1

# ---- Step 3: Register the training data as a data asset --------------------
az ml data create -g "$RG" -w "$WORKSPACE" \
  --name fraud_detection_csv --version 1 --type uri_file \
  --path data/fraud_detection.csv

# ---- Step 4: Submit training job, capture name, confirm completion ---------
JOB_NAME=$(az ml job create -f infra/train_job.yml -g "$RG" -w "$WORKSPACE" \
  --query name -o tsv)
echo "JOB_NAME=$JOB_NAME"
az ml job stream -n "$JOB_NAME" -g "$RG" -w "$WORKSPACE"
az ml job show -n "$JOB_NAME" -g "$RG" -w "$WORKSPACE" --query status -o tsv

# ---- Step 5: Register the model from the completed job, download locally ----
az ml model create -g "$RG" -w "$WORKSPACE" \
  --name fraud-detection-logreg --version 1 --type custom_model \
  --path "azureml://jobs/$JOB_NAME/outputs/model_dir"
az ml model download -g "$RG" -w "$WORKSPACE" \
  --name fraud-detection-logreg --version 1 --download-path ./_registered
find ./_registered -name model.pkl -exec cp {} ./models/model.pkl \;

# ---- Step 6: Build the serving image and push to ACR -----------------------
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled true
SERVER=$(az acr show -n "$ACR" --query loginServer -o tsv)
# Preferred (needs ACR Tasks — NOT available on Free Trial subscriptions):
#   az acr build -r "$ACR" -t "$IMAGE:$TAG" -f infra/Dockerfile .
# Portable fallback used here — build locally (linux/amd64) and push:
ACR_USER=$(az acr credential show -n "$ACR" --query username -o tsv)
ACR_PASS=$(az acr credential show -n "$ACR" --query 'passwords[0].value' -o tsv)
echo "$ACR_PASS" | docker login "$SERVER" -u "$ACR_USER" --password-stdin
docker buildx build --platform linux/amd64 \
  -t "$SERVER/$IMAGE:$TAG" -f infra/Dockerfile --push .

# ---- Step 7: Container Apps deploy (scale to zero) -------------------------
az containerapp env create -g "$RG" -n "$ACA_ENV" -l "$LOCATION"
az containerapp create -g "$RG" -n "$ACA_APP" --environment "$ACA_ENV" \
  --image "$SERVER/$IMAGE:$TAG" \
  --registry-server "$SERVER" \
  --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
  --target-port 8000 --ingress external \
  --min-replicas 0 --max-replicas 1 \
  --cpu 0.5 --memory 1.0Gi

# ---- Step 8: Get the live URL and verify -----------------------------------
FQDN=$(az containerapp show -g "$RG" -n "$ACA_APP" \
  --query properties.configuration.ingress.fqdn -o tsv)
echo "LIVE URL: https://$FQDN"
curl -sS "https://$FQDN/health"; echo
curl -sS -X POST "https://$FQDN/predict" \
  -H 'Content-Type: application/json' \
  -d '{"type":"TRANSFER","amount":181.0,"oldbalanceOrg":181.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
echo

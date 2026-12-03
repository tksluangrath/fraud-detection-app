# fraud-detection-app

A fraud detection model for mobile money transactions. It is trained on the PaySim dataset (6.36 million synthetic transactions) and served as a small FastAPI app. I trained it on Azure ML and deployed the API to Azure Container Apps.

This started as a Statistical Learning class project. The original version was a notebook and a Streamlit demo.

## Model

A scikit-learn pipeline:

- `StandardScaler` on `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`
- `OneHotEncoder` on `type`
- `LogisticRegression(class_weight="balanced")`

The target is `isFraud`. Only 0.13% of rows are fraud, so the model uses balanced class weights.

## Results

Trained on all 6,362,620 rows with an 80/20 split and `random_state=42`. The local run and the Azure ML run gave the same numbers.

| Metric | Value |
|---|---|
| 5-fold CV recall (train split) | 0.938 (std 0.012) |
| Test recall | 0.943 |
| Test ROC-AUC | 0.990 |
| Test precision | 0.022 |
| Test confusion matrix | TP 1,550, FN 93, FP 68,501, TN 1,202,380 |

What this means:

- The model catches about 94% of fraud and ranks fraud well (ROC-AUC 0.99).
- Precision is low. At the default 0.5 cutoff, catching 1,550 frauds also flags about 68,500 normal transactions.
- In practice you would raise the cutoff or use the probability to rank cases for review. That is why `/predict` returns `fraud_probability`.

The full numbers are in `models/metrics.json`.

## Project layout

```
src/
  features.py        Feature columns and the sklearn pipeline
  train.py           Trains the model and writes model.pkl and metrics.json
  score.py           FastAPI app with /health and /predict
infra/
  Dockerfile         Serving image (build from the repo root)
  conda_env.yml      Azure ML training environment
  train_job.yml      Azure ML training job
  deploy_commands.sh Azure setup and deploy steps
notebooks/
  analysis_model.ipynb  Original analysis and model work
models/
  model.pkl          Trained model
  metrics.json       Metrics from the training run
```

## Setup

```bash
pip install -r requirements.txt
```

The dataset is not in the repo. Download [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1). The download is one file, `PS_20174392719_1491204439457_log.csv`. Rename it to `data/fraud_detection.csv`.

## Train

```bash
python src/train.py --data data/fraud_detection.csv --model_output models --cv_folds 5
```

Other options: `--test_size` (default 0.2) and `--random_state` (default 42). `--data` can also be a folder; the script uses the first CSV it finds.

## Run the API

With Docker:

```bash
docker build -f infra/Dockerfile -t fraud-scoring .
docker run -p 8000:8000 fraud-scoring
```

Or without Docker:

```bash
cd src && uvicorn score:app --port 8000
```

Then:

```bash
curl localhost:8000/health
# {"status":"ok","model_loaded":true}

curl -X POST localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"type":"TRANSFER","amount":181.0,"oldbalanceOrg":181.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
# {"prediction":1,"label":"Fraudulent","fraud_probability":0.754884}
```

The API has no authentication. Add it before exposing it publicly.

## Deploy to Azure

After `az login`, run:

```bash
bash infra/deploy_commands.sh
```

The script:

1. Creates a resource group, an Azure ML workspace, and a compute cluster that scales to zero.
2. Uploads the CSV as a data asset and runs `infra/train_job.yml`.
3. Registers the trained model and copies it to `models/model.pkl`.
4. Builds the Docker image locally and pushes it to Azure Container Registry. (`az acr build` is not available on Free Trial accounts.)
5. Deploys it to Container Apps with scale to zero and prints the URL.

Edit the names at the top of the script first. To delete everything:

```bash
az group delete -n fraud-detection-rg --yes --no-wait
```

The deployed endpoint I used is no longer online.

## Cost

I ran this on an Azure Free Trial with a spending limit. Training cost less than $1. When idle, the main cost is the Basic container registry at about $5 per month, since the compute and the app both scale to zero.

## Notes

- The model is plain logistic regression, the same as the original class project.
- The original pipeline built two extra columns, `balanceDiffOrig` and `balanceDiffDest`, but never passed them to the model. I removed them. Predictions did not change.

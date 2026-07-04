# fraud-detection-app

A fraud-detection ML pipeline trained on the PaySim synthetic transaction
dataset (6.36M transactions), deployed to Azure ML for training/registry and
Azure Container Apps for live serving.

Originally built from Statistical Learning coursework; this repo takes it from
a local model and Streamlit demo to a cloud-deployed HTTPS scoring API.

## Model

A scikit-learn `Pipeline`:

```
ColumnTransformer(
  StandardScaler        on [amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest],
  OneHotEncoder(drop='first') on [type]
) -> LogisticRegression(class_weight='balanced', max_iter=1000)
```

The target is `isFraud`. Fraud is only 0.13% of rows, so the pipeline leans on
`class_weight='balanced'` to handle the imbalance.

## Verified metrics

Measured on all 6,362,620 rows. The local run and the Azure ML job produce
identical numbers (deterministic, `random_state=42`), logged via MLflow in the
training job:

| Metric | Value |
|---|---|
| 5-fold stratified CV recall | **0.938** (mean; folds 0.951/0.922/0.932/0.951/0.935, std 0.012) |
| Held-out test recall | **0.943** |
| Held-out test ROC-AUC | **0.990** |
| Held-out test precision | **0.022** |
| Test confusion matrix | TP 1,550 · FN 93 · FP 68,501 · TN 1,202,380 |

Recall near 94% matches the original pipeline's ~95% target, and an ROC-AUC of
0.990 means the model ranks fraud well. Precision is the catch. At the default
0.5 threshold it is only 2.2%, so catching about 1,550 frauds also flags about
68,500 legitimate transactions. That is the expected price of
`class_weight='balanced'` on a dataset that is 0.13% fraud. In production you
would tune the threshold, or use the returned probability for ranking and
analyst triage, rather than hard-blocking at 0.5. That is why `/predict` returns
the raw `fraud_probability`: the tradeoff stays visible to the caller.

## Live deployment

- **Endpoint:** `https://fraud-scoring-api.thankfulsand-5a167f38.eastus.azurecontainerapps.io`
- **Registered model:** Azure ML `fraud-detection-logreg:1` (registered from training job `frank_pear_svlx95b9qx`)
- **Image:** `frauddetacr27406.azurecr.io/fraud-scoring:v1` (linux/amd64)

```bash
# health
curl https://fraud-scoring-api.thankfulsand-5a167f38.eastus.azurecontainerapps.io/health
# {"status":"ok","model_loaded":true}

# predict — classic fraud pattern (TRANSFER draining the origin balance)
curl -X POST https://fraud-scoring-api.thankfulsand-5a167f38.eastus.azurecontainerapps.io/predict \
  -H 'Content-Type: application/json' \
  -d '{"type":"TRANSFER","amount":181.0,"oldbalanceOrg":181.0,"newbalanceOrig":0.0,"oldbalanceDest":0.0,"newbalanceDest":0.0}'
# {"prediction":1,"label":"Fraudulent","fraud_probability":0.754884}
```

> The endpoint is public and unauthenticated (fine for a demo). For production
> you'd add authentication and rate limiting.

## Architecture

```
fraud_detection.csv (6.36M rows)
      │  registered as Azure ML data asset (fraud_detection_csv:1)
      ▼
Azure ML training job (src/train.py on cpu-cluster, scale-to-zero)
      │  logs CV recall / precision / ROC-AUC via MLflow
      ▼
Azure ML model registry  ──►  fraud-detection-logreg:1
      │  model.pkl baked into image
      ▼
ACR (frauddetacr27406)  ──►  fraud-scoring:v1
      ▼
Azure Container Apps (external ingress, min-replicas=0)  ──►  live HTTPS /predict
```

## Project structure

```
fraud-detection-app/
├── README.md                  this file
├── requirements.txt           core: training + FastAPI serving (used by Docker)
├── src/
│   ├── features.py            SHARED schema + pipeline + predict helpers
│   ├── train.py               training — runs locally AND as the Azure ML job
│   └── score.py               FastAPI scoring service (/health, /predict)
├── infra/
│   ├── Dockerfile             linux/amd64 serving image (build context = repo root)
│   ├── conda_env.yml          Azure ML training environment
│   ├── train_job.yml          Azure ML command job spec
│   └── deploy_commands.sh     full Azure provisioning/deploy runbook
├── notebooks/
│   └── analysis_model.ipynb   original EDA + model development
├── models/
│   ├── model.pkl              canonical model (matches Azure fraud-detection-logreg:1)
│   └── metrics.json           verified metrics from the training run
└── data/
    └── fraud_detection.csv    PaySim dataset, 6.36M rows (gitignored — see below)
```

`src/features.py` is the single source of truth for the feature schema and the
sklearn pipeline; both `train.py` and `score.py` import it, so training
and serving cannot drift apart.

Most of it runs locally as well as on Azure. `src/train.py` trains from a local
CSV or as the Azure ML job on the same code, and `src/score.py` serves from
local Docker or from Container Apps. Only `infra/deploy_commands.sh` is
Azure-only, since it provisions the workspace, compute, registry, and Container
App.

The 6.36M-row `data/fraud_detection.csv` is not committed (gitignored to keep
the repo lean). Drop the PaySim CSV there before local training; the Azure path
uses the registered data asset `fraud_detection_csv:1`.

## Reproduce

```bash
# --- Local ---
pip install -r requirements.txt

# Train + verify metrics (writes models/model.pkl + models/metrics.json)
python src/train.py --data data/fraud_detection.csv --model_output models --cv_folds 5

# Serving image — build from repo root with the infra Dockerfile, then smoke test
docker build -f infra/Dockerfile -t fraud-scoring:local .
docker run -p 8000:8000 fraud-scoring:local
curl localhost:8000/health

# --- Azure (after `az login`) ---
bash infra/deploy_commands.sh
```

## Deviations from the original plan

A few things came out differently from the original build brief. The model is
plain `LogisticRegression`, not the XGBoost or RandomForest the brief guessed,
and it is reproduced as-is. The target column is `isFraud`, not `is_fraud`. The
original pipeline also carried two engineered columns, `balanceDiffOrig` and
`balanceDiffDest`, that its `ColumnTransformer` is never fed to the classifier, so
I dropped them; `/predict` now takes only the six real inputs and the
predictions are unaffected.

The rest comes down to the subscription. This runs on an Azure Free Trial ($200
credit, spending limit on) rather than Azure for Students, which was the
subscription available to me; with the spending limit on it cannot run up
charges beyond the credit. And since server-side `az acr build` (ACR Tasks) is
blocked on Free Trial, I built the image locally for linux/amd64 and pushed it.

## Cost

The consumption API does not return exact spend on Free Trial offers, so this is
by SKU. Spend to date is under $1, a few minutes of DS2_v2 training compute.
Idle cost is basically just ACR Basic at about $5/mo, plus negligible storage
and log analytics, since the ML compute and the Container App both scale to
zero. For the exact remaining credit, check the Azure portal under
*Subscriptions → Cost Management*.
```bash
# tear everything down when done:
az group delete -n fraud-detection-rg --yes --no-wait
```

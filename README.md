---
noteId: "dfe56c30764d11f1af701b9e7bbbcb28"
tags: []

---

# fraud-detection-app

A fraud-detection ML pipeline trained on the PaySim synthetic transaction
dataset (6.36M transactions), deployed to Azure ML for training/registry and
Azure Container Apps for live serving.

Originally built from Statistical Learning coursework; this repo takes it from
a local model + Streamlit demo to a cloud-deployed HTTPS scoring API.

## Model

An scikit-learn `Pipeline`:

```
ColumnTransformer(
  StandardScaler        on [amount, oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest],
  OneHotEncoder(drop='first') on [type]
) -> LogisticRegression(class_weight='balanced', max_iter=1000)
```

- **Target:** `isFraud`
- **Class imbalance** (fraud rate 0.13%) handled via `class_weight='balanced'`.

## Verified metrics

Measured on all 6,362,620 rows — identical from the local run and the Azure ML
job (deterministic, `random_state=42`), logged via MLflow in the training job:

| Metric | Value |
|---|---|
| 5-fold stratified CV recall | **0.938** (mean; folds 0.951/0.922/0.932/0.951/0.935, std 0.012) |
| Held-out test recall | **0.943** |
| Held-out test ROC-AUC | **0.990** |
| Held-out test precision | **0.022** |
| Test confusion matrix | TP 1,550 · FN 93 · FP 68,501 · TN 1,202,380 |

**Honest read of these numbers.** Recall (~94%) matches the original pipeline's
~95% target, and ROC-AUC 0.990 shows the model *ranks* fraud very well. But at
the default 0.5 threshold, **precision is only 2.2%** — to catch ~1,550 frauds it
raises ~68,500 false positives. That is the expected consequence of
`class_weight='balanced'` on a 0.13%-fraud dataset. A production deployment would
tune the decision threshold (or use the returned probability for analyst triage /
ranking) rather than hard-blocking at 0.5. The `/predict` endpoint returns the raw
`fraud_probability` precisely so this tradeoff is visible to the caller.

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
> you'd add authentication + rate limiting.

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

### Runs locally vs. requires Azure

| Component | Where it runs |
|---|---|
| `src/train.py` (training + metrics) | **Local** (`--data data/fraud_detection.csv`) *or* **Azure ML** (`infra/train_job.yml`) — same code |
| `src/score.py` + `infra/Dockerfile` (API) | **Local** Docker *or* **Azure** Container Apps |
| `infra/deploy_commands.sh` | **Azure** (workspace, compute, ACR, Container Apps) |
| `notebooks/analysis_model.ipynb` | **Local** |

The 6.36M-row `data/fraud_detection.csv` is **not committed** (gitignored to keep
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

- **Model class:** the original pipeline was **LogisticRegression** (not XGBoost/
  RandomForest as the build brief guessed). Reproduced faithfully.
- **Target column** is `isFraud` (brief said `is_fraud`).
- **Dropped features:** the original pipeline carried two engineered columns
  (`balanceDiffOrig`, `balanceDiffDest`) that its `ColumnTransformer` never fed to
  the classifier. They were removed, so `/predict` needs only the 6 real inputs.
  Predictions are unaffected (those columns never influenced the model).
- **Subscription:** deployed on an **Azure Free Trial** ($200 credit, spending
  limit ON) rather than Azure for Students — that was the eligible subscription
  available. Spending limit ON means it cannot incur charges beyond the credit.
- **ACR build:** built the image locally for linux/amd64 and pushed, because
  server-side `az acr build` (ACR Tasks) is blocked on Free Trial subscriptions.

## Cost

Exact spend isn't queryable via the consumption API on Free Trial offers. By SKU,
spend to date is **< $1** (a few minutes of DS2_v2 training compute); ongoing idle
cost is dominated by **ACR Basic (~$5/mo)** plus negligible storage / log
analytics — ML compute and the Container App both **scale to zero**. Check exact
remaining credit in the Azure portal → *Subscriptions → Cost Management*.
```bash
# tear everything down when done:
az group delete -n fraud-detection-rg --yes --no-wait
```

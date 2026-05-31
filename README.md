[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/NZbV6Puz)

# MLOps End-to-End Pipeline

**Course:** Machine Learning Operations (MLOps) — FAST NUCES, Spring 2026  
**Student:** Hammad Amer — 22i0877

---

## Video Demo

[Watch the full system demo on Google Drive](https://drive.google.com/file/d/1S7NeVeNS2Q-Md0CocdJulGwNF_IVz4SY/view?usp=sharing)

The video covers: live data ingestion, auto-retraining trigger, Grafana dashboard with live metrics, Slack alerts firing, and a passing GitHub Actions CI/CD run.

---

## Overview

A production-grade MLOps pipeline that continuously ingests live data, trains and versions ML models, serves predictions via a REST API deployed on AWS EC2, and monitors everything with Prometheus, Grafana, and Slack alerting — all wired together with a GitHub Actions CI/CD pipeline.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         LOCAL MACHINE                               │
│                                                                     │
│  ┌─────────────────┐    ┌──────────────────┐                       │
│  │  ingestion.py   │───▶│  data/records.csv│                       │
│  │  (polls API     │    │  (local storage) │                       │
│  │   every 30s)    │    └──────────────────┘                       │
│  └────────┬────────┘                                               │
│           │ drift / schema / volume trigger                        │
│           ▼                                                         │
│  ┌─────────────────┐    ┌──────────────────┐                       │
│  │ retrain_trigger │───▶│  model_vN.pkl    │                       │
│  │   train.py      │    │  metadata.json   │                       │
│  └─────────────────┘    └──────────────────┘                       │
│                                                                     │
│  ┌──────────────────────────────────────────┐                      │
│  │         Docker Compose Stack             │                      │
│  │  ┌───────────┐ ┌─────────┐ ┌──────────┐ │                      │
│  │  │Prometheus │ │ Grafana │ │Alert Mgr │ │                      │
│  │  │:9090      │ │ :3000   │ │ :9093    │ │                      │
│  │  └─────┬─────┘ └────┬────┘ └────┬─────┘ │                      │
│  └────────┼────────────┼───────────┼───────┘                      │
└───────────┼────────────┼───────────┼──────────────────────────────┘
            │ scrape      │ query     │ route alerts
            ▼            ▼           ▼
┌─────────────────────────────────────────────────────────────────────┐
│                        AWS EC2 (t3.micro)                           │
│                                                                     │
│  ┌──────────────────────────────────────┐                          │
│  │     Docker: mlops-model:latest       │                          │
│  │                                      │                          │
│  │   POST /predict  ──▶ RandomForest    │                          │
│  │   GET  /metrics  ──▶ Prometheus text │                          │
│  │   GET  /health   ──▶ {"status":"ok"} │                          │
│  │                  :8000               │                          │
│  └──────────────────────────────────────┘                          │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    GitHub Actions CI/CD                             │
│                                                                     │
│  push to main                                                       │
│       │                                                             │
│       ▼                                                             │
│  [lint-test] ──▶ [accuracy-gate] ──▶ [build-push] ──▶ [deploy]    │
│  flake8+pytest    acc >= 0.80         Docker Hub      SSH→EC2      │
└─────────────────────────────────────────────────────────────────────┘
            │
            ▼
    Slack #mlops-alerts
```

---

## Project Structure

```
course-project-Hammad-Amer/
├── ingestion/
│   ├── ingestion.py          # Data polling, schema tracking, drift detection
│   └── drift_detector.py     # Statistical drift detection (mean/std baseline)
├── model/
│   ├── train.py              # RandomForest training with iterative hyperparameter tuning
│   ├── retrain_trigger.py    # Auto-retraining orchestrator
│   ├── model_vN.pkl          # Versioned model files (joblib)
│   └── model_metadata.json   # Current version + accuracy (read by Prometheus)
├── serving/
│   ├── app.py                # FastAPI: /predict, /metrics, /health
│   └── Dockerfile            # python:3.10-slim image
├── exporter/
│   └── metrics.py            # All 8 Prometheus metric objects
├── deploy/
│   └── deploy.sh             # Build → push → SSH → pull → restart
├── prometheus/
│   ├── prometheus.yml        # Scrape config (15s interval, EC2 target)
│   └── alert_rules.yml       # 7 alert rules
├── alertmanager/
│   └── alertmanager.yml      # Slack routing via SLACK_WEBHOOK_URL
├── grafana/
│   └── dashboards/
│       └── mlops_dashboard.json
├── tests/
│   ├── test_schema.py        # Schema change detection tests
│   ├── test_drift.py         # Drift detector tests
│   └── test_predict.py       # FastAPI /predict endpoint tests
├── .github/
│   └── workflows/
│       └── mlops-ci.yml      # 4-job CI/CD pipeline
├── docker-compose.yml        # Prometheus + Grafana + Alertmanager
├── requirements.txt
└── .env.example              # Template for required environment variables
```

---

## Prerequisites

| Tool | Version | Install |
|------|---------|---------|
| Python | 3.10+ | python.org |
| Docker Desktop | latest | docker.com |
| AWS CLI | any | `pip install awscli` |
| Git | any | git-scm.com |

---

## Local Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/course-project-Hammad-Amer.git
cd course-project-Hammad-Amer
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env and set your SLACK_WEBHOOK_URL
```

### 3. Run data ingestion

Starts polling the live data API every 30 seconds, saving records to `data/records.csv`:

```bash
cd ingestion
python ingestion.py
```

Stop with `Ctrl+C` once you have enough data (200+ records triggers the first auto-retrain).

### 4. Train the model manually (optional)

```bash
python model/train.py
```

Trains a RandomForest classifier, saves `model/model_vN.pkl` and updates `model/model_metadata.json`.

### 5. Start the monitoring stack

```bash
docker compose up -d
```

| Service | URL | Credentials |
|---------|-----|-------------|
| Prometheus | http://localhost:9090 | — |
| Grafana | http://localhost:3000 | admin / admin |
| Alertmanager | http://localhost:9093 | — |

---

## AWS Deployment

### EC2 Setup

1. Launch a `t3.micro` instance (Ubuntu 24.04 LTS) in the AWS console
2. Configure Security Group inbound rules:

   | Port | Protocol | Purpose |
   |------|----------|---------|
   | 22 | TCP | SSH access |
   | 8000 | TCP | Model API |
   | 9090 | TCP | Prometheus |
   | 3000 | TCP | Grafana |

3. Download the key pair `.pem` file and set permissions:

```bash
chmod 400 /path/to/key.pem
```

### Deploy the model server

```bash
# SSH into the instance
ssh -i /path/to/key.pem ubuntu@<EC2_PUBLIC_IP>

# On the instance
sudo apt update && sudo apt install -y docker.io
sudo systemctl start docker
sudo docker pull <DOCKERHUB_USERNAME>/mlops-model:latest
sudo docker run -d --name mlops-serving --restart unless-stopped \
    -p 8000:8000 <DOCKERHUB_USERNAME>/mlops-model:latest
```

### Verify deployment

```bash
curl http://<EC2_PUBLIC_IP>:8000/health
# Expected: {"status":"ok"}
```

---

## Testing the API

### Health check

```bash
curl http://<EC2_PUBLIC_IP>:8000/health
```

```json
{"status": "ok"}
```

### Run a prediction

```bash
curl -X POST http://<EC2_PUBLIC_IP>:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [0.5, 0.3]}'
```

```json
{"prediction": 1, "confidence": 0.97}
```

The number of features in the request must match the model's expected input (determined at training time from the data schema).

### View Prometheus metrics

```bash
curl http://<EC2_PUBLIC_IP>:8000/metrics
```

Returns all 8 metrics in Prometheus text format.

---

## Prometheus Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `model_accuracy` | Gauge | Validation accuracy of the deployed model |
| `records_processed_total` | Counter | Total records ingested from the API |
| `retrain_count_total` | Counter | Number of retraining events triggered |
| `distribution_drift_detected` | Gauge | 1 if drift detected in latest batch, 0 otherwise |
| `feature_added` | Counter | Schema change: features added |
| `feature_removed` | Counter | Schema change: features removed |
| `datalake_unavailable` | Counter | API 503 / unreachable events |
| `response_delay_seconds` | Histogram | Latency of /predict requests |

---

## Slack Alerting

### Configuration

1. Create a Slack app at [api.slack.com/apps](https://api.slack.com/apps)
2. Enable **Incoming Webhooks** and add it to a `#mlops-alerts` channel
3. Copy the webhook URL and set it in your environment:

```bash
# .env (never commit this file)
SLACK_WEBHOOK_URL=https://hooks.slack.com/services/YOUR/WEBHOOK/URL
```

For GitHub Actions, add `SLACK_WEBHOOK_URL` as a repository secret.

### Alert Rules

| Alert | Trigger Condition | Severity | How to trigger |
|-------|------------------|----------|----------------|
| `DataLakeUnavailable` | Data API returns 503 or is unreachable | Critical | Stop the data source or block network access |
| `FeatureAdded` | New feature column appears in API response | Warning | Data source adds a feature to its schema |
| `FeatureRemoved` | Feature column disappears from API response | Warning | Data source removes a feature from its schema |
| `DistributionDrift` | `distribution_drift_detected == 1` | Warning | Run ingestion on heavily shifted data |
| `FeatureDriftDetected` | `distribution_drift_detected > 0` | Warning | Same as above |
| `HighResponseLatency` | P95 latency > 1 second | Warning | Send many concurrent requests to /predict |
| `LowModelAccuracy` | `model_accuracy < 0.80` | Critical | Deploy a model trained on insufficient data |

---

## CI/CD Pipeline

Every push to `main` triggers a 4-job workflow:

```
lint-test → accuracy-gate → build-push → deploy
```

| Job | What it does |
|-----|-------------|
| `lint-test` | Runs `flake8` linting and `pytest` unit tests |
| `accuracy-gate` | Reads `model_metadata.json` — fails build if accuracy < 0.80 |
| `build-push` | Builds Docker image, pushes to Docker Hub with `:latest` and `:<git-sha>` tags |
| `deploy` | SSHes into EC2, pulls new image, restarts container, verifies `/health` |

### Required GitHub Secrets

| Secret | Description |
|--------|-------------|
| `DOCKER_USERNAME` | Docker Hub username |
| `DOCKER_PASSWORD` | Docker Hub access token |
| `EC2_HOST` | EC2 public IP address |
| `EC2_USER` | SSH user (`ubuntu`) |
| `EC2_SSH_KEY` | Full contents of the `.pem` private key |
| `SLACK_WEBHOOK_URL` | Slack incoming webhook URL |

---

## Auto-Retraining Triggers

The model retrains automatically when any of the following occur:

| Trigger | Condition |
|---------|-----------|
| Accuracy drop | Model accuracy on the latest batch falls below 0.80 |
| Distribution drift | Any feature's mean shifts more than 2× the baseline standard deviation |
| Schema change | A feature is added or removed from the data source |
| Volume threshold | 200 new records ingested since the last retrain |

On retrain: a new versioned `model_vN.pkl` is saved, metadata is updated, the container is redeployed via `deploy.sh`, and a Slack notification is sent.

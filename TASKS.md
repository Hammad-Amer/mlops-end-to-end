# MLOps Project — Task Breakdown
**Course:** Machine Learning Operations (MLOps), FAST NUCES Spring 2026  
**Total Marks:** 100 + 10 Bonus  
**Estimated Total Time:** 8–10 hours (see per-phase estimates)

---

## Prerequisites — Install Everything First (30–45 min)

Before writing a single line of code, get your environment ready.

### Local Machine
- [ ] **Python 3.10+** — `python --version` to verify
- [ ] **pip packages** — create `requirements.txt` with:
  ```
  fastapi
  uvicorn
  scikit-learn
  pandas
  numpy
  joblib
  prometheus-client
  requests
  python-dotenv
  pytest
  flake8
  httpx        # for testing FastAPI
  ```
- [ ] **Docker Desktop** — install from docker.com, verify with `docker --version`
- [ ] **Docker Compose** — comes with Docker Desktop, verify with `docker compose version`
- [ ] **Git** — already installed (you have a repo)
- [ ] **AWS CLI** — `pip install awscli` then `aws configure` with your credentials
- [ ] **SSH client** — built into Windows 10/11 (PowerShell)

### Accounts / Services to Set Up
- [ ] **AWS Account** — free tier is enough; create an IAM user with EC2 + ECR access
- [ ] **Docker Hub account** — free at hub.docker.com (to push images)
- [ ] **Slack workspace** — create a free workspace if you don't have one
- [ ] **GitHub repository secrets** — set these up after AWS/Slack are ready (see Phase 7)

---

## Phase 1 — Data Ingestion & Schema Monitoring
**Marks: 15 | Estimated Time: 1.5 h**

The data endpoint is `http://149.40.228.124:6500/records`. Only call this URL — calling anything else on that server can disqualify you.

### Files to Create
- `ingestion/ingestion.py`
- `ingestion/drift_detector.py`

### Tasks
- [ ] **1.1** Call `GET /records` every 30–60 seconds; parse the JSON response which contains `schema` (list of feature names) and `records` (rows of data)
- [ ] **1.2** Append/save each successful batch to a local CSV file (e.g., `data/records.csv`) so data persists across runs
- [ ] **1.3** Store the "last known schema" and compare it against the new batch's schema on every fetch:
  - If a new feature column appears → log it + increment `feature_added` Prometheus counter + trigger Slack alert
  - If a feature column disappears → log it + increment `feature_removed` Prometheus counter + trigger Slack alert
- [ ] **1.4** Handle HTTP 503 responses: log the failure, increment `datalake_unavailable` Prometheus counter, trigger Slack alert, and retry after a backoff
- [ ] **1.5** In `drift_detector.py`: compute mean and std per feature on the first successful batch as a baseline; on each subsequent batch, compare stats — if any feature's mean shifts by more than a configurable threshold (e.g., 2× std), set `distribution_drift_detected` gauge to 1 and trigger Slack alert
- [ ] **1.6** If drift or schema change is detected, call the retraining trigger (Phase 2 function)

---

## Phase 2 — ML Model Training & Auto-Retraining
**Marks: 15 (training) + 10 (auto-retrain) = 25 | Estimated Time: 1.5 h**

### Files to Create
- `model/train.py`
- `model/retrain_trigger.py`
- `model/model_v1.pkl` (generated, not written manually)

### Tasks
- [ ] **2.1** In `train.py`: load the saved CSV from Phase 1, split into train/validation (80/20), train a classifier of your choice (Random Forest or Gradient Boosting recommended for ≥0.80 accuracy)
- [ ] **2.2** Keep training/tuning until validation accuracy ≥ 0.80; if it cannot be reached within a max-iterations limit, log a warning and save the best model anyway
- [ ] **2.3** Save the trained model with a versioned filename: `model/model_v1.pkl`, `model_v2.pkl`, etc. using `joblib.dump()`
- [ ] **2.4** Record the model's version number and accuracy — these will be read by the Prometheus exporter (Phase 4)
- [ ] **2.5** In `retrain_trigger.py`: implement a function that checks these three conditions and triggers retraining if any is true:
  1. Validation accuracy falls below 0.80
  2. `distribution_drift_detected` is flagged by the drift detector
  3. Schema change has been logged
- [ ] **2.6** When retraining runs: increment `retrain_count_total` Prometheus counter, log the reason, call the deploy script (Phase 3), and send a Slack notification with reason + new accuracy

---

## Phase 3 — AWS Deployment
**Marks: 15 | Estimated Time: 1.5 h**

### Files to Create
- `serving/app.py`
- `serving/Dockerfile`
- `deploy/deploy.sh`

### Tasks
- [ ] **3.1** Write `serving/app.py` as a FastAPI app with three endpoints:
  - `POST /predict` — accepts JSON with feature values, loads the latest model, returns `{"prediction": ..., "confidence": ...}`
  - `GET /metrics` — returns Prometheus metrics in text format (from Phase 4)
  - `GET /health` — returns `{"status": "ok"}`
- [ ] **3.2** Write `serving/Dockerfile`:
  - Base image: `python:3.10-slim`
  - Copy `requirements.txt`, run `pip install`
  - Copy `serving/` and `model/` directories
  - Expose port 8000
  - CMD: `uvicorn app:app --host 0.0.0.0 --port 8000`
- [ ] **3.3** Launch an AWS EC2 instance:
  - AMI: Ubuntu 22.04 LTS
  - Instance type: `t2.micro` (free tier)
  - Create/download a key pair (`.pem` file) — keep this safe
  - Configure Security Group: allow inbound TCP on ports 22 (SSH), 8000 (API), 9090 (Prometheus), 3000 (Grafana)
- [ ] **3.4** Push Docker image to Docker Hub:
  ```
  docker build -t <your-dockerhub-username>/mlops-model:latest ./serving
  docker push <your-dockerhub-username>/mlops-model:latest
  ```
- [ ] **3.5** SSH into EC2, install Docker, pull and run the container:
  ```
  ssh -i key.pem ubuntu@<ec2-ip>
  sudo apt update && sudo apt install -y docker.io
  sudo docker pull <your-dockerhub-username>/mlops-model:latest
  sudo docker run -d -p 8000:8000 <your-dockerhub-username>/mlops-model:latest
  ```
- [ ] **3.6** Verify: `curl http://<ec2-ip>:8000/health` should return `{"status":"ok"}`
- [ ] **3.7** Write `deploy/deploy.sh` that automates build → push → SSH → pull → restart container (this script is reused by GitHub Actions in Phase 7)
- [ ] **3.8** Note your EC2 public IP — add it to README.md

---

## Phase 4 — Prometheus Metrics Exporter
**Marks: 10 | Estimated Time: 0.5 h**

### Files to Create
- `exporter/metrics.py`

### Tasks
- [ ] **4.1** In `exporter/metrics.py`, define all 8 required metrics using `prometheus_client`:
  | Metric | Type |
  |--------|------|
  | `model_accuracy` | Gauge |
  | `records_processed_total` | Counter |
  | `retrain_count_total` | Counter |
  | `distribution_drift_detected` | Gauge |
  | `feature_added` | Counter |
  | `feature_removed` | Counter |
  | `datalake_unavailable` | Counter |
  | `response_delay_seconds` | Histogram |
- [ ] **4.2** Import and use these metric objects in `ingestion.py`, `retrain_trigger.py`, and `serving/app.py` — they must reflect real live values, not hardcoded numbers
- [ ] **4.3** In `serving/app.py`, wire the `/metrics` endpoint to return `generate_latest()` from `prometheus_client`
- [ ] **4.4** Wrap every `/predict` call with `response_delay_seconds.time()` to auto-record latency
- [ ] **4.5** Test: `curl http://<ec2-ip>:8000/metrics` — you should see Prometheus text format output. Take a screenshot.

---

## Phase 5 — Prometheus + Grafana + Alertmanager Stack
**Marks: 15 | Estimated Time: 1.0 h**

### Files to Create
- `docker-compose.yml`
- `prometheus/prometheus.yml`
- `prometheus/alert_rules.yml`
- `alertmanager/alertmanager.yml`
- `grafana/dashboards/mlops_dashboard.json`

### Tasks
- [ ] **5.1** Create `docker-compose.yml` with three services: `prometheus` (port 9090), `grafana` (port 3000), `alertmanager` (port 9093) — mount config files as volumes
- [ ] **5.2** Create `prometheus/prometheus.yml`:
  - Set `scrape_interval: 15s`
  - Add scrape target pointing to `http://<ec2-ip>:8000/metrics`
  - Reference `alert_rules.yml` under `rule_files`
  - Add `alertmanagers` config pointing to `alertmanager:9093`
- [ ] **5.3** Run `docker compose up -d` locally; open `http://localhost:9090` and confirm Prometheus is scraping your EC2 target (Status → Targets should show it as UP)
- [ ] **5.4** Open Grafana at `http://localhost:3000` (default login: admin/admin):
  - Add Prometheus as a data source (`http://prometheus:9090`)
  - Create a dashboard with these 6 panels:
    1. `model_accuracy` — line chart over time
    2. `rate(records_processed_total[1m])` — counter-rate graph
    3. `retrain_count_total` — stat panel
    4. `distribution_drift_detected` — status/indicator panel
    5. `datalake_unavailable` — stat panel
    6. `histogram_quantile(0.95, rate(response_delay_seconds_bucket[5m]))` — gauge/graph
- [ ] **5.5** Export the dashboard as JSON: Dashboard settings → JSON Model → copy to `grafana/dashboards/mlops_dashboard.json`
- [ ] **5.6** Take a screenshot of the running Grafana dashboard with live data

---

## Phase 6 — Slack Alerting
**Marks: 10 | Estimated Time: 0.5 h**

### Files to Create/Update
- `prometheus/alert_rules.yml`
- `alertmanager/alertmanager.yml`
- `.env.example`

### Tasks
- [ ] **6.1** Create a Slack app and incoming webhook: go to api.slack.com → Your Apps → Create App → Incoming Webhooks → enable → add to a channel named `#mlops-alerts` → copy the webhook URL
- [ ] **6.2** Store the webhook URL as an environment variable `SLACK_WEBHOOK_URL` (never commit it). Add it to a `.env` file locally and to GitHub Secrets
- [ ] **6.3** Create `.env.example` with `SLACK_WEBHOOK_URL=your_webhook_url_here` (no real value)
- [ ] **6.4** Write all 7 alert rules in `prometheus/alert_rules.yml`:
  | # | Alert Name | Trigger |
  |---|-----------|---------|
  | 1 | `DataLakeUnavailable` | `increase(datalake_unavailable[1m]) > 0` |
  | 2 | `FeatureAdded` | `increase(feature_added[1m]) > 0` |
  | 3 | `FeatureRemoved` | `increase(feature_removed[1m]) > 0` |
  | 4 | `DistributionDrift` | `distribution_drift_detected == 1` |
  | 5 | `FeatureDriftDetected` | `distribution_drift_detected > 0` |
  | 6 | `HighResponseLatency` | `histogram_quantile(0.95, response_delay_seconds_bucket) > 1.0` |
  | 7 | `LowModelAccuracy` | `model_accuracy < 0.8` |
- [ ] **6.5** Configure `alertmanager/alertmanager.yml` with a Slack receiver using `${SLACK_WEBHOOK_URL}` (environment variable substitution)
- [ ] **6.6** Demonstrate all 7 alerts firing: you may temporarily inject artificial conditions (manually set a metric value, lower the accuracy threshold, etc.)
- [ ] **6.7** Take a screenshot of each of the 7 alerts in your Slack channel (7 screenshots total)

---

## Phase 7 — GitHub Actions CI/CD
**Marks: 5 | Estimated Time: 1.0 h**

### Files to Create
- `.github/workflows/mlops-ci.yml`
- `tests/test_schema.py`
- `tests/test_drift.py`
- `tests/test_predict.py`

### Tasks
- [ ] **7.1** Write the 3 unit tests:
  - `tests/test_schema.py`: create two fake schema lists with a difference, call your schema-detection function, assert `feature_added` and `feature_removed` flags are raised
  - `tests/test_drift.py`: pass a reference distribution and a heavily shifted one to your drift detector, assert it returns drift=True
  - `tests/test_predict.py`: use FastAPI's `TestClient`, mock the model, call `POST /predict` with a JSON body, assert the response contains a `prediction` key
- [ ] **7.2** Configure GitHub repository secrets (Settings → Secrets → Actions):
  - `DOCKER_USERNAME` — your Docker Hub username
  - `DOCKER_PASSWORD` — Docker Hub access token (not your password)
  - `EC2_SSH_KEY` — full content of your `.pem` private key
  - `EC2_HOST` — your EC2 public IP
  - `EC2_USER` — `ubuntu`
  - `SLACK_WEBHOOK_URL` — your Slack webhook URL
- [ ] **7.3** Create `.github/workflows/mlops-ci.yml` with 3 jobs that run on every push to `main`:
  - **Job 1 (lint-test):** checkout → setup Python 3.10 → `pip install -r requirements.txt` → `flake8 .` → `pytest tests/`
  - **Job 2 (build-push):** depends on Job 1 → build Docker image → login to Docker Hub → push with `:latest` and `:<git-sha>` tags
  - **Job 3 (deploy):** depends on Job 2 → SSH into EC2 → pull new image → stop old container → start new container → `curl /health` and assert 200
- [ ] **7.4** Push to `main` and verify all 3 jobs pass (green checkmarks in GitHub Actions tab)
- [ ] **7.5** Take a screenshot of the passing workflow run

---

## Phase 8 — Documentation & Submission
**Marks: 5 | Estimated Time: 0.5 h**

### Tasks
- [ ] **8.1** Write `README.md` covering:
  - Your name and roll number
  - Short project description
  - Local setup: `git clone` → `pip install -r requirements.txt` → `docker compose up`
  - AWS EC2 public IP + how to test `/predict`, `/metrics`, `/health`
  - How to set `SLACK_WEBHOOK_URL` (point to `.env.example`)
  - Description of each alert and how to trigger/demo it
- [ ] **8.2** Create a `screenshots/` folder with:
  - EC2 instance running + `/health` returning 200
  - Raw `/metrics` output (browser or curl)
  - Grafana dashboard with live data
  - All 7 Slack alert screenshots
  - GitHub Actions run showing all jobs green
- [ ] **8.3** Record a 3–5 minute screen recording showing: data ingestion running, an alert firing in Slack, Grafana dashboard with live data, and a green CI/CD run. Upload to Google Drive or YouTube (unlisted) and add the link to README.md
- [ ] **8.4** Final checklist before submitting:
  - No hardcoded credentials anywhere in the code
  - `.env` is in `.gitignore`
  - All files follow the recommended project structure from Section 10 of the PDF
  - GitHub repository is public (or shared with instructor/TA)

---

## Bonus Tasks (Optional, +10 marks)

- [ ] **B1 (+3)** Add extra Grafana panels: annotations marking when retraining happened, alert state overlays on the accuracy chart
- [ ] **B2 (+4)** Provision the EC2 instance using Terraform (`main.tf`) instead of clicking through the AWS console — automates the entire infra setup
- [ ] **B3 (+3)** Add a 4th GitHub Actions job that runs after training, checks if accuracy < 0.80, and fails the build if true — prevents a degraded model from being deployed

---

## Summary: What Needs to Be Installed

| Tool | How to Install | Why |
|------|---------------|-----|
| Python 3.10+ | python.org or `winget install Python.Python.3.10` | All scripts |
| Docker Desktop | docker.com/products/docker-desktop | Running containers locally |
| AWS CLI | `pip install awscli` | Managing EC2/ECR |
| All pip packages | `pip install -r requirements.txt` | Python dependencies |
| Slack workspace | api.slack.com (free) | Alert notifications |
| AWS account | aws.amazon.com/free | Hosting the model |
| Docker Hub account | hub.docker.com (free) | Storing Docker images |

---

## Time Estimate

| Phase | Task | Marks | Time |
|-------|------|-------|------|
| Prerequisites | Install tools + set up accounts | — | 0.5–1 h |
| 1 | Data ingestion + schema + drift | 15 | 1.5 h |
| 2 | Model training + auto-retraining | 25 | 1.5 h |
| 3 | AWS EC2 + Dockerfile + deploy script | 15 | 1.5 h |
| 4 | Prometheus metrics exporter | 10 | 0.5 h |
| 5 | Docker Compose stack + Grafana | 15 | 1.0 h |
| 6 | Slack alerting | 10 | 0.5 h |
| 7 | GitHub Actions + unit tests | 5 | 1.0 h |
| 8 | Docs + README + screenshots + video | 5 | 0.5–1 h |
| **Total** | | **100** | **~9–10 h** |

> The PDF estimates 8 hours but the AWS setup and debugging typically add 1–2 hours for first-timers. Budget 10 hours to be safe.

---

## Recommended Order of Work

Follow phases in order — each one feeds the next:

1. **Set up accounts first** (AWS, Docker Hub, Slack) before writing code, so you're not blocked later
2. **Phase 1 → 2** build the core data + model pipeline locally, test it works before touching AWS
3. **Phase 4** (metrics exporter) should be coded alongside Phase 2, since the metrics objects are used by both ingestion and serving
4. **Phase 3** (AWS) comes after the model is working — deploy something that already works
5. **Phase 5 → 6** (Prometheus stack + alerts) come after the `/metrics` endpoint is live on EC2
6. **Phase 7** (CI/CD) is last because it automates steps you've already done manually
7. **Phase 8** (docs + screenshots) — do this as you go, not all at the end

# EcoSort — Adaptive Multi-Tier Inference Gateway for Automated Waste Classification

**Course:** MLOps | **Instructor:** Sir Usman Anwer  
**Team:** Muhammad Basim Irfan (`23L-0846`) & Umer Karamat (`23L-0873`) — BCS-7B  
**Deliverable:** Deliverable 1 & 2

---

[![EcoSort Eval-Gated CI/CD](https://github.com/NotPerfidious/EcoSort/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/NotPerfidious/EcoSort/actions/workflows/ci-cd.yml)

**EcoSort** is an end-to-end production MLOps system that classifies waste imagery into **Recycle**, **Compost**, and **Landfill** using a two-tier adaptive inference architecture—combining a fine-tuned **MobileNetV4 (ONNX Runtime FP32 + Spatial CAM)** fast path with a zero-shot **OpenAI CLIP (`ViT-B/32`)** escalation arbiter, protected by an SLA circuit breaker, async INT8 shadow mirroring, S3 active learning ingestion, live Prometheus/Grafana observability, Eval-Gated GitHub Actions CI/CD, and closed-loop drift-triggered retraining with safe rollback.

---

## Live AWS EC2 Deployment (`ap-south-1` — `m7i-flex.large`)

| Service | Live Public URL | Notes |
| :--- | :--- | :--- |
| **Explainable Web UI & Inference API** | `http://3.111.215.187:8000` | Live image upload, 3-class probabilities, Spatial CAM heatmap, live $\tau$ hot-reload |
| **Interactive Swagger API Docs** | `http://3.111.215.187:8000/docs` | `POST /predict`, `GET/PUT /admin/config`, `GET /health`, `GET /metrics` |
| **Grafana Live Observability** | `http://3.111.215.187:3000` | Login: `admin` / `admin` $\rightarrow$ *EcoSort — Live Inference & Drift Observability* |

---

## How EcoSort Works

EcoSort is built around a central FastAPI **API Gateway (`:8000`)** that coordinates two specialized inference microservices to balance edge-grade speed with high accuracy on ambiguous waste items:

1. **Tier-1 Fast Path & Spatial CAM Explainability (`tier1-service`, `:8001`):**
   * Every uploaded image first hits `tier1-service`, which runs our custom fine-tuned **MobileNetV4 (`mobilenetv4_conv_small.e2400_r224_in1k`)** exported to a dual-output **FP32 ONNX** model on CPU via ONNX Runtime (zero PyTorch overhead).
   * In a single forward pass, Tier-1 returns both the 3-class probabilities (`Recycle`, `Compost`, `Landfill`) and a $7 \times 7$ **Spatial Class Activation Map (CAM)**, upsampled and blended onto the original image so users can see exactly which visual regions drove the prediction.

2. **Adaptive Tier-1 $\rightarrow$ Tier-2 Confidence Routing (`tier2-service`, `:8002`):**
   * The gateway compares Tier-1's top prediction confidence against a dynamic confidence threshold $\tau$ (default `0.75`, hot-reloadable at runtime without restarting containers).
   * **High Confidence ($\text{conf} \ge \tau$):** The gateway immediately returns the Tier-1 decision (`tier1-mobilenetv4-onnx`), keeping end-to-end latency in the tens of milliseconds.
   * **Low Confidence ($\text{conf} < \tau$):** The gateway automatically escalates the image to `tier2-service`, which runs zero-shot **OpenAI CLIP (`ViT-B/32`)** with waste-domain text prompts (`tier2-clip-vit-b32`) to arbitrate blurry, occluded, or out-of-distribution items.

3. **SLA Circuit Breaker & Safe-Default Fallback:**
   * All Tier-2 calls are wrapped in a strict latency SLA timeout (`sla_timeout_ms`, default `1500 ms`) and a stateful Circuit Breaker (`CLOSED` $\rightarrow$ `OPEN` $\rightarrow$ `HALF_OPEN`).
   * After `3` consecutive Tier-2 timeouts or errors, the circuit trips to `OPEN` for `30` seconds and immediately returns a deterministic safe default (`Landfill`, `tier_used: "sla-fallback-safe-default"`, `fallback_triggered: true`) so sorting operations never stall.

4. **Async INT8 Shadow Traffic Mirroring:**
   * When enabled, the gateway fires a non-blocking background request to `tier1-service/predict/shadow` on every inference, running a dynamically quantized **INT8 ONNX** version of MobileNetV4 (~3.69 MB vs. ~14.2 MB FP32).
   * Shadow predictions are never shown to the client and add **zero client-facing latency**; instead, the gateway compares INT8 vs. FP32 agreement rates and latency deltas in Prometheus/Grafana to safely benchmark quantization in live production.

5. **Active Learning Flywheel (AWS S3):**
   * Whenever Tier-1 confidence drops below $\tau$, the gateway asynchronously uploads the raw image and prediction metadata JSON to `s3://ecosort-mlops-dvc-23l0846/active-learning/incoming/`, continuously capturing hard edge cases for future retraining.

---

## How to Use EcoSort (General User Guide)

### Option 1: Using the Live Web UI (No Installation Required)
1. Open **`http://3.111.215.187:8000`** in any modern web browser (desktop or mobile).
2. Under **1. Submit Waste Image**, drag and drop a waste photo (`JPG`, `PNG`, or `WEBP`)—or click the dropzone to select one from your device—and click **Classify & Explain**.
3. Review **3. Inference Result & Visual Explanation**:
   * **Predicted Bin & Confidence:** Top badge showing `Recycle`, `Compost`, or `Landfill`, confidence percentage, and per-class probability bars.
   * **Visual Explanation:** Side-by-side comparison of your original photo and the **Spatial CAM Saliency Overlay** highlighting the regions the model focused on.
   * **Routing & Telemetry Badges:** Shows which model served the request (`tier1-mobilenetv4-onnx`, `tier2-clip-vit-b32`, or `sla-fallback-safe-default`), Circuit Breaker state (`CB: CLOSED/OPEN`), Tier-1/Tier-2 latency breakdown, and whether Shadow Mirroring or S3 Active Learning triggered.
4. *(Optional)* Experiment with **2. Dynamic Runtime Config (Hot-Reload)**:
   * Adjust the **Confidence Threshold ($\tau$)** slider (e.g., raise to `0.99` to force Tier-2 CLIP escalation on uncertain images), modify **Tier-2 SLA Timeout (ms)**, or toggle **INT8 Shadow Mirror** and **S3 Active Learning**, then click **Apply Live Config**—changes take effect immediately with zero downtime.

### Option 2: Calling the REST API Programmatically
Any application, script, or conveyor-belt camera can call `POST /predict` directly:

```bash
curl -X POST "http://3.111.215.187:8000/predict?explain=true" \
  -F "file=@path/to/waste_image.jpg"
```

Full interactive request/response schemas (including `GET/PUT /admin/config` and `GET /health`) are available at **`http://3.111.215.187:8000/docs`**.

---

## End-to-End System Architecture

```text
  [Deliverable 1: Reproducible Training & Registry]
  DVC (AWS S3) -> validate_data.py -> pHash Leakage-Free Splits -> MobileNetV4 (Partial Unfreezing)
                                                                          |
                                                   MLflow Model Registry (@champion / @challenger)
                                                                          |
                                                   export_onnx.py (FP32 + Spatial CAM, INT8, Ref Stats)
                                                                          v
  [Deliverable 2: Production Multi-Tier Serving & Closed-Loop MLOps (AWS EC2)]
                       +-------------------------------------------+
                       |  User / Conveyor Camera / Drift Simulator |
                       +---------------------+---------------------+
                                             | POST /predict | GET / (Explainable UI)
                                             v
+---------------------------------------------------------------------------------+
|                         api-gateway (FastAPI :8000)                             |
|  * Confidence Router (tau)       * Dynamic Hot-Reload (GET/PUT /admin/config)   |
|  * SLA Timeout + Circuit Breaker * Rolling Drift Metrics + /metrics (Prom)      |
|  * Explainable Web UI (/)        * Async Background Tasks (Shadow + S3)         |
+----------+-----------------------------+---------------------------+------------+
           | Sync Fast-Path              | Conditional Escalation    | Async (Non-Blocking)
           | (FP32 + CAM Saliency)       | (if conf < tau & CB ok)   |
           v                             v                           +----> AWS S3 Bucket
+-----------------------+     +-----------------------+              |      (active-learning/)
| tier1-service (:8001) |     | tier2-service (:8002) |              |
| * ONNX Runtime (CPU)  |     | * OpenAI CLIP ViT-B/32|              +----> tier1-service
| * MobileNetV4 FP32    |     | * Zero-Shot Arbiter   |                     /predict/shadow
| * MobileNetV4 INT8    |     | * Waste Text Prompts  |                     (INT8 Benchmark)
| * Spatial CAM Heatmap |     +-----------------------+
+-----------------------+
                                         ^
                                         | Scrapes /metrics every 5s
                       +-----------------+-----------------+
                       |  Prometheus (:9090) -> Grafana (:3000)
                       +-----------------+-----------------+
                                         | reports/inference_telemetry.jsonl
                                         v
            drift_detector.py (KS/PSI) -> retrain_and_promote.py -> rollback.py -> POST /reload
```

---

## Model Benchmarks & Lifecycle Performance

| Stage / Model | Evaluation Scope | Test Accuracy | Test Macro-F1 | Registry / Gate Status |
| :--- | :--- | :---: | :---: | :--- |
| Classical Baseline (`RandomForest`) | Held-out pHash-disjoint test set | `0.8089` | `0.8083` | Deliverable 1 Baseline |
| **Deliverable 1 Champion (`MobileNetV4`, v2)** | Held-out pHash-disjoint test set | **`0.8800`** | **`0.8807`** | **`@champion` (Locked Benchmark)** |
| Closed-Loop Challenger (`MobileNetV4`, v8) | Drift-triggered adaptation run (64-sample slice) | `0.9219` | `0.9203` | Promoted $\rightarrow$ Safely Rolled Back to `v2` |

---

## Live UI, Observability & Active Learning Evidence

* **Live Explainable Web UI (Spatial CAM Saliency + Dynamic $\tau$ Tuning):**
  ![Live UI Explainability](docs/deliverable2/01_live_ui_explainability.png)
* **Live Grafana Observability (Latency, Routing Tiers, Circuit Breaker, Shadow INT8 & Drift Spike):**
  ![Grafana Live Observability](docs/deliverable2/04_grafana_live_observability.png)
* **AWS S3 Active Learning Flywheel (`s3://ecosort-mlops-dvc-23l0846/active-learning/incoming/`):**
  ![S3 Active Learning](docs/deliverable2/06_s3_active_learning_bucket.png)

---

## Eval-Gated CI/CD (GitHub Actions)

Every pull request and push to `main` triggers `.github/workflows/ci-cd.yml` with three sequential gates:
1. **`tests-and-validation`:** Runs `pytest -v tests/` (data validation, pHash zero-leakage assertions, hot-reload, Tier-2 escalation, and circuit breaker tripping) and syntax checks.
2. **`model-eval-gate`:** Runs `python -m src.models.ci_eval_gate` and exits non-zero if candidate Test Macro-F1 regresses below the locked benchmark—**blocking PR merge and skipping Docker builds**.
3. **`docker-build-check`:** Verifies container builds for `api-gateway`, `tier1-service`, and `tier2-service` only after Jobs 1 and 2 pass.

| Blocked PR on Regression (`model-eval-gate` FAIL) | Passed PR (`3/3` Checks Green) |
| :---: | :---: |
| ![Blocked PR](docs/deliverable2/02_ci_cd_blocked_pr.png) | ![Passed PR](docs/deliverable2/03_ci_cd_passed_pr.png) |

---

## Closed-Loop Drift Detection, Retraining, Promotion & Rollback

![MLflow Champion Challenger Rollback](docs/deliverable2/05_mlflow_champion_challenger_rollback.png)

Run the full closed-loop lifecycle end-to-end against the live EC2 deployment:

```bash
# 1. Establish healthy baseline traffic in Grafana
python scripts/simulate_drift.py --mode normal --count 25 --url http://3.111.215.187:8000 --delay 0.05

# 2. Inject synthetic conveyor drift (underexposure, blur, contrast/color shift)
python scripts/simulate_drift.py --mode drift --count 35 --url http://3.111.215.187:8000 --delay 0.05

# 3. Run formal KS/PSI drift detection -> auto-trigger Challenger retraining, ONNX re-export & /reload
python -m src.monitoring.drift_detector --window-size 35 --auto-retrain

# 4. Safely roll back @champion to @previous-champion, restore backed-up ONNX weights & /reload
python -m src.pipeline.rollback
```

Generated audit artifacts: `reports/drift_report.json`, `reports/drift_report.html`, and `reports/deployment_audit.json`.

---

## Local & Cloud Quickstart

### Local Development (Docker Compose)
```bash
git clone https://github.com/NotPerfidious/EcoSort.git && cd EcoSort
dvc pull -j 16
cp .env.example .env   # Add AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION, S3_BUCKET_NAME
docker compose up --build -d
```

### AWS EC2 Deployment (Ubuntu 24.04 LTS)
```bash
git clone https://github.com/NotPerfidious/EcoSort.git && cd EcoSort
chmod +x deploy/ec2_setup.sh && ./deploy/ec2_setup.sh
newgrp docker && source venv/bin/activate
dvc pull models/mobilenetv4_fp32.onnx.dvc models/mobilenetv4_int8.onnx.dvc
cp .env.example .env   # Populate AWS credentials
docker compose build tier1-service && docker compose build tier2-service && docker compose build api-gateway
chmod +x scripts/deploy_ec2.sh && ./scripts/deploy_ec2.sh
```

To tear down containers cleanly: `./scripts/deploy_ec2.sh --down`.

### Deliverable 1 One-Command Pipeline Reproduction
```bash
bash reproduce.sh
```

---

## Team Contributions

| Team Member | Roll No. | Deliverable 1 Ownership | Deliverable 2 Ownership |
| :--- | :---: | :--- | :--- |
| **Muhammad Basim Irfan** | `23L-0846` | Data engineering, DVC S3 versioning, automated validation gate, pHash leakage-free splits, classical baseline | Dual-output ONNX FP32+CAM & INT8 export, `tier1-service`, `tier2-service` (CLIP), `api-gateway` (routing, SLA circuit breaker, shadow mirroring, S3 active learning, Explainable UI), Prometheus/Grafana stack, pipeline seam fixes, AWS EC2 deployment & demo |
| **Umer Karamat** | `23L-0873` | MobileNetV4 partial unfreezing transfer learning, MLflow tracking & Model Registry promotion gate, Docker/one-command reproduction | `pytest` unit & resilience test suite, `ci_eval_gate.py` & GitHub Actions Eval-Gated CI/CD, `simulate_drift.py`, `drift_detector.py` (KS/PSI), `retrain_and_promote.py`, `rollback.py`, `scripts/deploy_ec2.sh` |
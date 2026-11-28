# EcoSort — Deliverable 2 Summary

## 1. System Overview
EcoSort is an adaptive multi-tier waste classification platform (`Recycle`, `Compost`, `Landfill`) combining:
- **Tier-1 Edge Inference (`tier1-service`, port `8001`):** Dual-output MobileNetV4 ONNX models (`mobilenetv4_fp32.onnx` and `mobilenetv4_int8.onnx`) with spatial CAM output and shadow traffic support.
- **Tier-2 Semantic Arbiter (`tier2-service`, port `8002`):** Vision-language fallback (`openai/clip-vit-base-patch32`) when Tier-1 confidence falls below the runtime threshold ($\tau$).
- **API Gateway (`api-gateway`, port `8000`):** Handles confidence routing, zero-downtime hot configuration (`/admin/config`), circuit-breaker protection with safe-default fallback, asynchronous active-learning S3 ingestion, telemetry logging, and `/metrics` for Prometheus (`9090`) and Grafana (`3000`).

## 2. Testing & Eval-Gated CI/CD
- **Unit & Resilience Tests (`tests/`):** Verified image validation (accepting valid RGB images; rejecting zero-byte and corrupt files), split leakage assertions (`assert_zero_leakage` across `filepath`, `md5`, and `cluster_id`), dynamic $\tau$ hot-reloading, Tier-2 escalation, safe-default fallback, and circuit breaker tripping.
- **CI Evaluation Gate (`src/models/ci_eval_gate.py` & `.github/workflows/ci-cd.yml`):** Automated test execution, syntax checks, non-regression Macro-F1 gating against baseline/champion benchmarks, and container image build verification.

## 3. Drift Detection, Challenger Promotion & Rollback
- **Drift Simulation (`scripts/simulate_drift.py`):** Generates `normal` and `drift` traffic (underexposure, blur, contrast/color shifts) against `/predict` or offline telemetry (`reports/inference_telemetry.jsonl`).
- **Drift Detector (`src/monitoring/drift_detector.py`):** Evaluates recent telemetry against `models/reference_stats.json` (450 reference samples; baseline brightness mean `0.62012`, confidence mean `0.98328`) using two-sample KS tests, class PSI, and confidence thresholds, outputting `reports/drift_report.json` and `reports/drift_report.html`.
- **Challenger Promotion & Rollback (`src/pipeline/retrain_and_promote.py` & `src/pipeline/rollback.py`):** Registered challenger `v5` (`0.8857` Test Macro-F1 vs `0.8807` champion), promoted `v5` to `@champion` while preserving `v2` as `@previous-champion`, and verified rollback restoring `@champion` to `v2` with full audit logging in `reports/deployment_audit.json`.

## 4. Cloud / Container Deployment & Teardown
- **Deployment Script (`scripts/deploy_ec2.sh`):** Builds and starts all services via `docker compose up -d --build`, polls `/health` across Tier-1, Tier-2, and the API Gateway, runs live drift/detector checks, and supports clean teardown via `./scripts/deploy_ec2.sh --down`.
#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

MODE="${1:-up}"

if [ "$MODE" = "--down" ] || [ "$MODE" = "down" ]; then
  echo "[deploy_ec2] Stopping and removing EcoSort containers..."
  docker compose down
  echo "[deploy_ec2] Stack stopped cleanly."
  exit 0
fi

echo "[deploy_ec2] Checking Docker and Docker Compose..."
command -v docker >/dev/null 2>&1 || { echo "Docker is not installed or not in PATH."; exit 1; }
docker compose version >/dev/null 2>&1 || { echo "Docker Compose v2 is required."; exit 1; }

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "[deploy_ec2] Created .env from .env.example (update secrets if using S3/OpenAI)."
fi

for req_file in "models/mobilenetv4_fp32.onnx" "models/mobilenetv4_int8.onnx" "models/reference_stats.json"; do
  if [ ! -f "$req_file" ]; then
    echo "[deploy_ec2] Missing required artifact: $req_file (run dvc pull or export_onnx first)."
    exit 1
  fi
done

mkdir -p reports

echo "[deploy_ec2] Building and starting services..."
docker compose up -d --build

echo "[deploy_ec2] Waiting for Tier-1 (8001), Tier-2 (8002), and Gateway (8000) healthchecks..."
for port in 8001 8002 8000; do
  attempt=1
  max_attempts=30
  until curl -fsS "http://localhost:${port}/health" >/dev/null 2>&1; do
    if [ "$attempt" -ge "$max_attempts" ]; then
      echo "[deploy_ec2] Timed out waiting for http://localhost:${port}/health"
      docker compose ps
      exit 1
    fi
    sleep 3
    attempt=$((attempt + 1))
  done
  echo "[deploy_ec2] Port ${port} is healthy."
done

echo "[deploy_ec2] Running live smoke & drift verification..."
python3 scripts/simulate_drift.py --mode normal --count 10 --url http://localhost:8000 --delay 0.02 || true
python3 scripts/simulate_drift.py --mode drift --count 15 --url http://localhost:8000 --delay 0.02 || true
python3 -m src.monitoring.drift_detector --window-size 25 || true

echo "[deploy_ec2] Active containers:"
docker compose ps
echo "[deploy_ec2] Deployment verification complete. Use './scripts/deploy_ec2.sh --down' when done to tear down."
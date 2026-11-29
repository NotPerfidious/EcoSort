#!/usr/bin/env bash
set -euo pipefail

echo "[ec2_setup] 1/4: Configuring 4 GB swapfile for CLIP ViT-B/32 memory headroom..."
if [ ! -f /swapfile ]; then
  sudo fallocate -l 4G /swapfile
  sudo chmod 600 /swapfile
  sudo mkswap /swapfile
  sudo swapon /swapfile
  echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
  echo "[ec2_setup] 4 GB swapfile active."
else
  echo "[ec2_setup] Swapfile already exists, skipping."
fi

echo "[ec2_setup] 2/4: Installing base utilities (git, curl, python3-venv)..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg git python3-venv python3-pip

echo "[ec2_setup] 3/4: Installing Docker Engine & Docker Compose v2..."
if ! command -v docker >/dev/null 2>&1; then
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
  sudo usermod -aG docker "$USER"
  echo "[ec2_setup] Docker installed. Re-login or run 'newgrp docker' before docker commands."
else
  echo "[ec2_setup] Docker already installed."
fi

echo "[ec2_setup] 4/4: Creating lightweight host venv for DVC pull & smoke/drift scripts..."
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip -q
pip install -q "dvc[s3]" httpx pillow numpy

echo "[ec2_setup] Bootstrap complete!"
echo "Next steps:"
echo "  1. Run: newgrp docker  (or reconnect SSH)"
echo "  2. Run: source venv/bin/activate"
echo "  3. Configure DVC S3 creds: dvc remote modify --local s3remote access_key_id <KEY> && dvc remote modify --local s3remote secret_access_key <SECRET>"
echo "  4. Pull ONNX models: dvc pull models/mobilenetv4_fp32.onnx.dvc models/mobilenetv4_int8.onnx.dvc"
echo "  5. Copy .env.example -> .env and fill in AWS credentials"
echo "  6. Build sequentially & launch: docker compose build tier1-service && docker compose build tier2-service && docker compose build api-gateway && chmod +x scripts/deploy_ec2.sh && ./scripts/deploy_ec2.sh"
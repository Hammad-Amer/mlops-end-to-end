#!/bin/bash
# deploy.sh — build, push, and redeploy the serving container to EC2.
#
# Usage:
#   ./deploy/deploy.sh [version-tag]   e.g. deploy.sh v7
#
# Required env vars:
#   DOCKER_USERNAME   — Docker Hub username
#   EC2_HOST          — EC2 public IP
#   EC2_USER          — SSH user (ubuntu)
#   EC2_SSH_KEY_PATH  — local path to .pem key  (default: ~/mlops-key.pem)

set -euo pipefail

VERSION_TAG="${1:-latest}"
DOCKER_USERNAME="${DOCKER_USERNAME:-22i0877}"
EC2_HOST="${EC2_HOST:-34.207.181.82}"
EC2_USER="${EC2_USER:-ubuntu}"
KEY_PATH="${EC2_SSH_KEY_PATH:-$HOME/Downloads/hammad-mlops-key.pem}"
IMAGE="${DOCKER_USERNAME}/mlops-model"

echo "=== Building image ==="
docker build -t "${IMAGE}:latest" -t "${IMAGE}:${VERSION_TAG}" \
    -f "$(dirname "$0")/../serving/Dockerfile" \
    "$(dirname "$0")/.."

echo "=== Pushing to Docker Hub ==="
docker push "${IMAGE}:latest"
docker push "${IMAGE}:${VERSION_TAG}"

echo "=== Deploying to EC2 (${EC2_HOST}) ==="
ssh -i "${KEY_PATH}" -o StrictHostKeyChecking=no "${EC2_USER}@${EC2_HOST}" bash <<EOF
  set -e
  sudo docker pull ${IMAGE}:latest
  sudo docker stop mlops-serving 2>/dev/null || true
  sudo docker rm   mlops-serving 2>/dev/null || true
  sudo docker run -d --name mlops-serving \
      --restart unless-stopped \
      -p 8000:8000 \
      ${IMAGE}:latest
  sleep 3
  curl -sf http://localhost:8000/health && echo "Health check passed"
EOF

echo "=== Deploy complete: http://${EC2_HOST}:8000/health ==="

#!/usr/bin/env bash
# Bootstrap script for Ubuntu 22.04/24.04 AWS EC2 instances.
# Installs Docker + Docker Compose plugin, generates a .env if missing, and starts the server.
set -euo pipefail

if ! command -v docker >/dev/null 2>&1; then
  sudo apt-get update -y
  sudo apt-get install -y ca-certificates curl gnupg
  sudo install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
  sudo chmod a+r /etc/apt/keyrings/docker.gpg
  echo \
    "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
    $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
    sudo tee /etc/apt/sources.list.d/docker.list >/dev/null
  sudo apt-get update -y
  sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin
  sudo usermod -aG docker "$USER"
fi

if [ ! -f .env ]; then
  cp .env.example .env
  GENERATED_KEY=$(openssl rand -hex 24)
  sed -i "s|change-me-to-a-strong-secret|${GENERATED_KEY}|g" .env
  echo "Created .env with generated G4F_API_KEY=${GENERATED_KEY}"
fi

sudo docker compose up -d --build
echo "LLM server is running on port 8080. Check health: curl http://127.0.0.1:8080/health"

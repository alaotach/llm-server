# Own LLM Server (gpt4free + AWS Deployment)

An OpenAI-compatible LLM API server powered by `gpt4free` (`g4f`), with API key authentication, custom `config.yaml` model routing/fallbacks, Docker support, and AWS deployment templates.

## Project Structure

- `server.py` — FastAPI/Uvicorn entrypoint wrapping `g4f.api.create_app()` with `/health` and `/healthz` endpoints and `G4F_COOKIES_DIR` configuration.
- `cookies/config.yaml` — Custom model routes (`app-default`, `openclaw`) with provider fallbacks.
- `Dockerfile` & `docker-compose.yml` — Containerized production setup.
- `deploy/ec2-setup.sh` — Bootstrap script for AWS EC2 (Ubuntu).
- `deploy/ecs-task-definition.json` — AWS ECS Fargate task definition template.
- `examples/client_example.py` — Example Python client using `/v1/chat/completions`.

## Quick Start (Local)

1. Copy `.env.example` to `.env` and set a strong `G4F_API_KEY`:
   ```bash
   cp .env.example .env
   ```
2. Start the server:
   ```bash
   .venv/bin/python server.py
   ```
   Or with Docker Compose:
   ```bash
   docker compose up --build
   ```
3. Test the endpoints:
   ```bash
   curl http://localhost:8080/health
   curl http://localhost:8080/v1/models -H "Authorization: Bearer change-me-to-a-strong-secret"
   curl http://localhost:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer change-me-to-a-strong-secret" \
     -d '{"model":"app-default","messages":[{"role":"user","content":"Hello!"}]}'
   ```

## Connecting Your Application (OpenAI SDK Compatible)

Point any OpenAI-compatible SDK (Python `openai`, Node `openai`, LangChain, Clawbot/OpenClaw) to:
- **Base URL:** `https://your-aws-domain-or-alb/v1`
- **API Key:** your `G4F_API_KEY`
- **Model:** `"app-default"` (or `"openclaw"`, or any `g4f` model name)

## Deploying to AWS

### Option 1: AWS App Runner (Fastest, Managed HTTPS)
1. Push the Docker image to Amazon ECR:
   ```bash
   aws ecr create-repository --repository-name g4f-llm-server --region us-east-1
   aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com
   docker build -t g4f-llm-server .
   docker tag g4f-llm-server:latest <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/g4f-llm-server:latest
   docker push <ACCOUNT_ID>.dkr.ecr.us-east-1.amazonaws.com/g4f-llm-server:latest
   ```
2. In the AWS App Runner console, create a service from that ECR image:
   - Port: `8080`
   - Health check path: `/health`
   - Environment variables: `G4F_API_KEY=<your-strong-secret>`, `G4F_COOKIES_DIR=/app/cookies`

### Option 2: AWS EC2 (Lowest Cost)
1. Launch an Ubuntu 22.04/24.04 EC2 instance (`t3.small` or larger) and open port `8080` (or `443` behind Caddy/Nginx) in the Security Group.
2. Copy this repo to the instance and run:
   ```bash
   chmod +x deploy/ec2-setup.sh
   ./deploy/ec2-setup.sh
   ```

### Option 3: AWS ECS Fargate + ALB
1. Push the image to ECR (same as Option 1).
2. Store `G4F_API_KEY` in AWS Secrets Manager (`g4f-llm-server/api-key`).
3. Update `<ACCOUNT_ID>` and `<REGION>` in `deploy/ecs-task-definition.json`, register it, and attach an Application Load Balancer with health check path `/health`.

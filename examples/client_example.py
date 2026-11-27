"""Example client showing how your application calls your AWS-hosted LLM server."""

from __future__ import annotations

import os
import httpx

BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1")
API_KEY = os.environ.get("G4F_API_KEY", "change-me-to-a-strong-secret")


def chat(prompt: str, model: str = "app-default") -> str:
    """Send an OpenAI-compatible chat completion request."""
    response = httpx.post(
        f"{BASE_URL}/chat/completions",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(chat("Say hello in one short sentence."))

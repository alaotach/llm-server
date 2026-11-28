"""Production-ready OpenAI-compatible LLM server.

Primary: NVIDIA NIM API (40 RPM sliding-window rate limiter).
Fallback: gpt4free (g4f) with config.yaml multi-provider routing.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from collections import deque
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# Load environment variables from .env before importing g4f modules
load_dotenv()

import httpx
import uvicorn
from fastapi import Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

import g4f.debug
from g4f.api import create_app
from g4f.config import AppConfig
from g4f.cookies import CookiesConfig, read_cookie_files
from gateway_store import GatewayStore

logger = logging.getLogger("llm_server")

CURATED_NVIDIA_MODELS = [
    "nvidia/nemotron-3.5-lightning-30b-a3b",
    "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "minimaxai/minimax-m3.1-flash",
    "mistralai/mistral-large-4-1t-a52b",
    "z-ai/glm-5.3-flash",
    "moonshotai/kimi-k3.1-pro",
]


class SlidingWindowRateLimiter:
    """In-memory sliding-window RPM limiter for NVIDIA NIM API."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    def _evict_expired(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    async def acquire(self) -> bool:
        """Return True and record a slot if under RPM limit, else False."""
        if self.max_requests <= 0:
            return False
        async with self._lock:
            now = time.monotonic()
            self._evict_expired(now)
            if len(self._timestamps) >= self.max_requests:
                return False
            self._timestamps.append(now)
            return True

    def current_usage(self) -> int:
        """Return number of requests made in the active 60-second window."""
        self._evict_expired(time.monotonic())
        return len(self._timestamps)


def configure_server() -> None:
    """Apply environment configuration for g4f and cookies/config.yaml routing."""
    base_dir = Path(__file__).resolve().parent
    env_cookies_dir = os.environ.get("G4F_COOKIES_DIR")
    if env_cookies_dir:
        cookies_dir = Path(env_cookies_dir).resolve()
    elif (Path.home() / ".g4f" / "cookies").exists():
        # Locally reuse ~/.g4f/cookies (e.g. auth_GithubCopilot.json from `g4f auth`)
        cookies_dir = (Path.home() / ".g4f" / "cookies").resolve()
    else:
        cookies_dir = (base_dir / "cookies").resolve()

    cookies_dir.mkdir(parents=True, exist_ok=True)
    CookiesConfig.cookies_dir = str(cookies_dir)

    g4f.debug.logging = os.environ.get("G4F_DEBUG", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    AppConfig.load_from_env()
    read_cookie_files(str(cookies_dir))

    # If using ~/.g4f/cookies and it has no config.yaml yet, also load repo cookies/config.yaml
    repo_config = base_dir / "cookies" / "config.yaml"
    if not (cookies_dir / "config.yaml").exists() and repo_config.exists():
        from g4f.providers.config_provider import RouterConfig

        RouterConfig.load(str(repo_config))


class GatewayOuterMiddleware:
    """Serve /health, /healthz, /, /dashboard and validate managed API keys."""

    def __init__(self, app: Any, store: GatewayStore, dashboard_html: str) -> None:
        self.app = app
        self.store = store
        self.dashboard_html = dashboard_html

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET")

        if path in ("/health", "/healthz"):
            response = JSONResponse({"status": "ok"})
            await response(scope, receive, send)
            return

        if method == "GET" and path in ("/", "/dashboard"):
            response = HTMLResponse(self.dashboard_html)
            await response(scope, receive, send)
            return

        # Allow managed sk-llm-* keys on /v1/* and /portal/* by translating to master G4F_API_KEY
        if AppConfig.g4f_api_key:
            headers = list(scope.get("headers") or [])
            auth_val = ""
            for k, v in headers:
                if k.lower() == b"authorization":
                    auth_val = v.decode("latin1")
                    break
            if auth_val.startswith("Bearer "):
                token = auth_val[7:].strip()
                if token == AppConfig.g4f_api_key:
                    scope = dict(scope)
                    scope["gateway_role"] = "admin"
                elif path.startswith(("/v1/", "/portal/")):
                    key_meta = self.store.verify_key(token)
                    if key_meta:
                        scope = dict(scope)
                        scope["gateway_role"] = "user"
                        scope["gateway_key"] = key_meta
                        new_headers = [
                            (k, v)
                            for k, v in headers
                            if k.lower() != b"authorization"
                        ]
                        new_headers.append(
                            (
                                b"authorization",
                                f"Bearer {AppConfig.g4f_api_key}".encode("latin1"),
                            )
                        )
                        scope["headers"] = new_headers

        await self.app(scope, receive, send)


def _make_receive(body_bytes: bytes):
    """Build an ASGI receive callable yielding a single request body."""
    sent = False

    async def receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body_bytes, "more_body": False}
        return {"type": "http.disconnect"}

    return receive


_COUNTRY_CACHE: dict[str, str] = {}


def _extract_client_ip(request: Request) -> str:
    """Extract client IP from proxy headers or socket address."""
    for header in ("cf-connecting-ip", "x-real-ip", "x-forwarded-for"):
        val = request.headers.get(header)
        if val:
            return val.split(",")[0].strip()
    return request.client.host if request.client else ""


async def _resolve_country(request: Request, client_ip: str) -> str:
    """Resolve 2-letter country code or name from CDN headers or cached IP lookup."""
    for header in ("cf-ipcountry", "cloudfront-viewer-country", "x-country-code"):
        val = request.headers.get(header)
        if val and val.upper() not in ("XX", "T1"):
            return val.upper()
    if not client_ip or client_ip.startswith(("127.", "10.", "192.168.", "::1", "testclient")):
        return "LOCAL"
    if client_ip in _COUNTRY_CACHE:
        return _COUNTRY_CACHE[client_ip]
    try:
        async with httpx.AsyncClient(timeout=1.5) as client:
            resp = await client.get(f"http://ip-api.com/json/{client_ip}?fields=countryCode")
        if resp.status_code == 200:
            code = resp.json().get("countryCode") or ""
            if code:
                _COUNTRY_CACHE[client_ip] = code
                return code
    except httpx.HTTPError:
        pass
    return ""


def _extract_prompt_text(messages: Any) -> str:
    """Extract readable prompt text from OpenAI messages list."""
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, list):
            text_bits = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("type") == "text":
                        text_bits.append(str(item.get("text", "")))
                    elif item.get("type") == "image_url":
                        text_bits.append("[image]")
            content_str = " ".join(b for b in text_bits if b)
        else:
            content_str = str(content or "")
        if content_str:
            parts.append(f"{role}: {content_str}")
    return "\n".join(parts)


def _estimate_tokens(text: str) -> int:
    """Fallback token estimator (~4 chars/token) when provider omits usage."""
    return max(1, len(text) // 4) if text else 0


def _parse_sse_metrics(raw_bytes: bytes) -> tuple[str, dict[str, int]]:
    """Extract assistant response text and token usage from buffered SSE bytes."""
    text_parts: list[str] = []
    usage: dict[str, int] = {}
    for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
        if not line.startswith("data: "):
            continue
        data_str = line[6:].strip()
        if not data_str or data_str == "[DONE]":
            continue
        try:
            obj = json.loads(data_str)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("usage"), dict):
            u = obj["usage"]
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens") or 0),
                "completion_tokens": int(u.get("completion_tokens") or 0),
                "total_tokens": int(u.get("total_tokens") or 0),
            }
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                text_parts.append(str(delta["content"]))
    return "".join(text_parts), usage


def _has_multimodal_content(messages: Any) -> bool:
    """Return True if any message contains image_url/multimodal content parts."""
    if not isinstance(messages, list):
        return False
    for msg in messages:
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            for item in msg["content"]:
                if isinstance(item, dict) and item.get("type") in ("image_url", "input_image"):
                    return True
    return False


async def _inline_remote_images(messages: Any) -> Any:
    """Download http(s) image_url entries server-side and inline as base64 data URIs.

    Prevents NVIDIA NIM 422 ('media could not be downloaded') when image hosts
    block NVIDIA's datacenter IPs or require a standard User-Agent.
    """
    if not isinstance(messages, list):
        return messages

    new_messages = []
    async with httpx.AsyncClient(
        timeout=10.0,
        follow_redirects=True,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
    ) as client:
        for msg in messages:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), list):
                new_messages.append(msg)
                continue
            new_parts = []
            for item in msg["content"]:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "image_url"
                    and isinstance(item.get("image_url"), dict)
                ):
                    url = str(item["image_url"].get("url") or "")
                    if url.startswith(("http://", "https://")):
                        try:
                            resp = await client.get(url)
                            if resp.status_code == 200 and len(resp.content) <= 10 * 1024 * 1024:
                                ctype = (resp.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
                                if not ctype.startswith("image/"):
                                    ctype = "image/jpeg"
                                b64 = base64.b64encode(resp.content).decode("ascii")
                                item = {
                                    **item,
                                    "image_url": {**item["image_url"], "url": f"data:{ctype};base64,{b64}"},
                                }
                        except httpx.HTTPError as exc:
                            logger.warning("Failed to prefetch image %s: %s", url[:120], exc)
                new_parts.append(item)
            new_messages.append({**msg, "content": new_parts})
    return new_messages


def _resolve_nvidia_model(
    requested_model: str,
    default_model: str,
    vision_model: str = "nvidia/nemotron-3.5-super-vl-120b-a12b",
    is_multimodal: bool = False,
) -> str:
    """Map generic/alias models to NVIDIA text or vision model."""
    if not requested_model or requested_model in ("app-default", "openclaw", "auto"):
        return vision_model if is_multimodal else default_model
    if is_multimodal and requested_model == default_model:
        return vision_model
    return requested_model


def _resolve_g4f_model(requested_model: str, fallback_model: str) -> str:
    """Map NVIDIA org/model IDs to the g4f fallback route."""
    if not requested_model or "/" in requested_model or requested_model == "auto":
        return fallback_model
    return requested_model


def build_app():
    """Create and configure the FastAPI application."""
    configure_server()
    base_dir = Path(__file__).resolve().parent
    store = GatewayStore(os.environ.get("GATEWAY_DB_PATH", base_dir / "data" / "gateway.db"))
    dashboard_path = base_dir / "static" / "dashboard.html"
    dashboard_html = (
        dashboard_path.read_text(encoding="utf-8")
        if dashboard_path.exists()
        else "<h1>Dashboard not found</h1>"
    )

    g4f_app = create_app()

    nvidia_api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    nvidia_base_url = os.environ.get(
        "NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1"
    ).rstrip("/")
    nvidia_default_model = os.environ.get(
        "NVIDIA_DEFAULT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"
    )
    nvidia_vision_model = os.environ.get(
        "NVIDIA_VISION_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b"
    )
    nvidia_rpm_limit = int(os.environ.get("NVIDIA_RPM_LIMIT", "40"))
    g4f_fallback_model = os.environ.get("G4F_FALLBACK_MODEL", "app-default")
    request_timeout = float(os.environ.get("G4F_TIMEOUT", "120"))

    nvidia_limiter = SlidingWindowRateLimiter(max_requests=nvidia_rpm_limit)
    nvidia_models_cache: dict[str, Any] = {"models": [], "expires_at": 0.0}

    async def get_nvidia_models() -> list[str]:
        """Fetch and cache all available models from NVIDIA NIM API (5-min TTL)."""
        if not nvidia_api_key:
            return []
        now = time.monotonic()
        if now < nvidia_models_cache["expires_at"] and nvidia_models_cache["models"]:
            return nvidia_models_cache["models"]
        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.get(
                    f"{nvidia_base_url}/models",
                    headers={"Authorization": f"Bearer {nvidia_api_key}"},
                )
            if resp.status_code == 200:
                models = sorted(
                    m["id"] for m in resp.json().get("data", []) if "id" in m
                )
                nvidia_models_cache["models"] = models
                nvidia_models_cache["expires_at"] = now + 300.0
                return models
        except httpx.HTTPError as exc:
            logger.warning("Failed to fetch NVIDIA models: %s", exc)
        return nvidia_models_cache["models"] or CURATED_NVIDIA_MODELS

    # Extract g4f's native /v1/chat/completions and /v1/models handlers
    orig_chat_route = None
    orig_models_route = None
    remaining_routes = []
    for route in g4f_app.router.routes:
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", set())
        if path == "/v1/chat/completions" and "POST" in methods and orig_chat_route is None:
            orig_chat_route = route
        elif path == "/v1/models" and "GET" in methods and orig_models_route is None:
            orig_models_route = route
        else:
            remaining_routes.append(route)
    g4f_app.router.routes[:] = remaining_routes

    if orig_chat_route is None:
        raise RuntimeError("Could not locate /v1/chat/completions route in g4f app")

    orig_chat_handler = orig_chat_route.get_route_handler()
    orig_models_handler = (
        orig_models_route.get_route_handler() if orig_models_route else None
    )

    @g4f_app.post("/v1/chat/completions", tags=["chat"])
    async def chat_completions_router(request: Request) -> Response:
        """Route chat completions to NVIDIA NIM first (40 RPM), then fall back to g4f."""
        t0 = time.monotonic()
        key_meta = request.scope.get("gateway_key") or {}
        key_id = key_meta.get("id")
        key_name = key_meta.get("name", "master")

        raw_body = await request.body()
        try:
            payload = json.loads(raw_body)
        except json.JSONDecodeError:
            return JSONResponse(
                {"error": {"message": "Invalid JSON body"}}, status_code=400
            )

        requested_model = str(payload.get("model", "app-default"))
        is_stream = bool(payload.get("stream", False))
        is_multimodal = _has_multimodal_content(payload.get("messages"))
        client_ip = _extract_client_ip(request)
        country = await _resolve_country(request, client_ip)
        prompt_text = _extract_prompt_text(payload.get("messages"))

        if nvidia_api_key and await nvidia_limiter.acquire():
            nvidia_model = _resolve_nvidia_model(
                requested_model,
                nvidia_default_model,
                vision_model=nvidia_vision_model,
                is_multimodal=is_multimodal,
            )
            nvidia_payload = dict(payload)
            nvidia_payload["model"] = nvidia_model
            if is_multimodal:
                nvidia_payload["messages"] = await _inline_remote_images(
                    nvidia_payload.get("messages")
                )
            if is_stream and "stream_options" not in nvidia_payload:
                nvidia_payload["stream_options"] = {"include_usage": True}
            headers = {
                "Authorization": f"Bearer {nvidia_api_key}",
                "Content-Type": "application/json",
            }
            target_url = f"{nvidia_base_url}/chat/completions"

            try:
                if is_stream:
                    client = httpx.AsyncClient(timeout=request_timeout)
                    req = client.build_request(
                        "POST", target_url, headers=headers, json=nvidia_payload
                    )
                    upstream = await client.send(req, stream=True)
                    if upstream.status_code == 200:
                        sse_chunks: list[bytes] = []

                        async def stream_and_close():
                            try:
                                async for chunk in upstream.aiter_bytes():
                                    sse_chunks.append(chunk)
                                    yield chunk
                            finally:
                                await upstream.aclose()
                                await client.aclose()
                                resp_text, usage = _parse_sse_metrics(b"".join(sse_chunks))
                                p_tok = usage.get("prompt_tokens") or _estimate_tokens(prompt_text)
                                c_tok = usage.get("completion_tokens") or _estimate_tokens(resp_text)
                                t_tok = usage.get("total_tokens") or (p_tok + c_tok)
                                store.record_request(
                                    model=nvidia_model,
                                    backend="nvidia",
                                    status_code=200,
                                    latency_ms=round((time.monotonic() - t0) * 1000),
                                    prompt_tokens=p_tok,
                                    completion_tokens=c_tok,
                                    total_tokens=t_tok,
                                    key_id=key_id,
                                    key_name=key_name,
                                    stream=True,
                                    country=country,
                                    client_ip=client_ip,
                                    prompt_text=prompt_text,
                                    response_text=resp_text,
                                )

                        return StreamingResponse(
                            stream_and_close(),
                            media_type="text/event-stream",
                            headers={"X-LLM-Backend": "nvidia"},
                        )
                    err_body = await upstream.aread()
                    await upstream.aclose()
                    await client.aclose()
                    logger.warning(
                        "NVIDIA stream returned %s (%s); falling back to g4f",
                        upstream.status_code,
                        err_body[:200],
                    )
                else:
                    async with httpx.AsyncClient(timeout=request_timeout) as client:
                        upstream = await client.post(
                            target_url, headers=headers, json=nvidia_payload
                        )
                    if upstream.status_code == 200:
                        usage = {}
                        resp_text = ""
                        try:
                            up_json = upstream.json()
                            usage = up_json.get("usage") or {}
                            resp_text = str(
                                (up_json.get("choices") or [{}])[0]
                                .get("message", {})
                                .get("content")
                                or ""
                            )
                        except Exception:
                            pass
                        p_tok = int(usage.get("prompt_tokens") or 0) or _estimate_tokens(prompt_text)
                        c_tok = int(usage.get("completion_tokens") or 0) or _estimate_tokens(resp_text)
                        t_tok = int(usage.get("total_tokens") or 0) or (p_tok + c_tok)
                        store.record_request(
                            model=nvidia_model,
                            backend="nvidia",
                            status_code=200,
                            latency_ms=round((time.monotonic() - t0) * 1000),
                            prompt_tokens=p_tok,
                            completion_tokens=c_tok,
                            total_tokens=t_tok,
                            key_id=key_id,
                            key_name=key_name,
                            stream=False,
                            country=country,
                            client_ip=client_ip,
                            prompt_text=prompt_text,
                            response_text=resp_text,
                        )
                        return Response(
                            content=upstream.content,
                            status_code=200,
                            media_type="application/json",
                            headers={"X-LLM-Backend": "nvidia"},
                        )
                    logger.warning(
                        "NVIDIA returned %s (%s); falling back to g4f",
                        upstream.status_code,
                        upstream.text[:200],
                    )
            except httpx.HTTPError as exc:
                logger.warning("NVIDIA request error (%s); falling back to g4f", exc)

        # Fallback to g4f
        fb_model = _resolve_g4f_model(requested_model, g4f_fallback_model)
        fallback_payload = dict(payload)
        fallback_payload["model"] = fb_model
        fallback_bytes = json.dumps(fallback_payload).encode("utf-8")
        fallback_request = Request(request.scope, receive=_make_receive(fallback_bytes))
        response = await orig_chat_handler(fallback_request)
        response.headers["X-LLM-Backend"] = "g4f-fallback"

        if is_stream and hasattr(response, "body_iterator"):
            fb_chunks: list[bytes] = []
            orig_iter = response.body_iterator

            async def tee_g4f_stream():
                try:
                    async for chunk in orig_iter:
                        b = chunk if isinstance(chunk, bytes) else chunk.encode("utf-8", errors="replace")
                        fb_chunks.append(b)
                        yield chunk
                finally:
                    resp_text, usage = _parse_sse_metrics(b"".join(fb_chunks))
                    p_tok = usage.get("prompt_tokens") or _estimate_tokens(prompt_text)
                    c_tok = usage.get("completion_tokens") or _estimate_tokens(resp_text)
                    t_tok = usage.get("total_tokens") or (p_tok + c_tok)
                    store.record_request(
                        model=fb_model,
                        backend="g4f-fallback",
                        status_code=response.status_code,
                        latency_ms=round((time.monotonic() - t0) * 1000),
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        key_id=key_id,
                        key_name=key_name,
                        stream=True,
                        country=country,
                        client_ip=client_ip,
                        prompt_text=prompt_text,
                        response_text=resp_text,
                    )

            response.body_iterator = tee_g4f_stream()
            return response

        usage = {}
        resp_text = ""
        if hasattr(response, "body"):
            try:
                fb_json = json.loads(response.body)
                usage = fb_json.get("usage") or {}
                resp_text = str(
                    (fb_json.get("choices") or [{}])[0]
                    .get("message", {})
                    .get("content")
                    or ""
                )
            except Exception:
                pass
        p_tok = int(usage.get("prompt_tokens") or 0) or _estimate_tokens(prompt_text)
        c_tok = int(usage.get("completion_tokens") or 0) or _estimate_tokens(resp_text)
        t_tok = int(usage.get("total_tokens") or 0) or (p_tok + c_tok)
        store.record_request(
            model=fb_model,
            backend="g4f-fallback",
            status_code=response.status_code,
            latency_ms=round((time.monotonic() - t0) * 1000),
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=t_tok,
            key_id=key_id,
            key_name=key_name,
            stream=False,
            country=country,
            client_ip=client_ip,
            prompt_text=prompt_text,
            response_text=resp_text,
        )
        return response

    @g4f_app.get("/v1/models", tags=["models"])
    async def list_all_models(request: Request) -> JSONResponse:
        """Return OpenAI-compatible list of custom routes, NVIDIA NIM models, and g4f models."""
        from g4f.providers.config_provider import RouterConfig

        entries: list[dict[str, Any]] = []
        seen: set[str] = set()

        for route_name in RouterConfig.routes:
            if route_name not in seen:
                seen.add(route_name)
                entries.append(
                    {
                        "id": route_name,
                        "object": "model",
                        "created": 0,
                        "owned_by": "custom-route",
                    }
                )

        for model_id in await get_nvidia_models():
            if model_id not in seen:
                seen.add(model_id)
                entries.append(
                    {
                        "id": model_id,
                        "object": "model",
                        "created": 0,
                        "owned_by": "nvidia",
                    }
                )

        if orig_models_handler is not None:
            orig_resp = await orig_models_handler(request)
            try:
                g4f_data = json.loads(orig_resp.body).get("data", [])
            except Exception:
                g4f_data = []
            for item in g4f_data:
                model_id = item.get("id")
                if model_id and model_id not in seen:
                    seen.add(model_id)
                    entries.append(item)

        return JSONResponse({"object": "list", "data": entries})

    @g4f_app.get("/v1/routes", tags=["models"])
    async def list_model_routes():
        """List NVIDIA primary config, custom g4f fallback routes, and available models."""
        from g4f.providers.any_model_map import model_map
        from g4f.providers.config_provider import RouterConfig

        custom_routes = {
            name: [
                {
                    "provider": p.provider,
                    "model": p.model,
                    "condition": p.condition,
                }
                for p in route.providers
            ]
            for name, route in RouterConfig.routes.items()
        }
        nvidia_models = await get_nvidia_models()
        g4f_models = sorted(model_map.keys())
        return JSONResponse(
            {
                "primary": {
                    "provider": "nvidia",
                    "enabled": bool(nvidia_api_key),
                    "default_model": nvidia_default_model,
                    "rpm_limit": nvidia_rpm_limit,
                    "rpm_used_last_60s": nvidia_limiter.current_usage(),
                    "recommended_models": CURATED_NVIDIA_MODELS,
                    "all_models": nvidia_models,
                    "total_models": len(nvidia_models),
                },
                "g4f_fallback_model": g4f_fallback_model,
                "custom_routes": custom_routes,
                "available_g4f_models": g4f_models,
                "total_g4f_models": len(g4f_models),
            }
        )

    @g4f_app.get("/portal/me", tags=["portal"])
    async def portal_me(request: Request):
        """Return current caller role (admin or user) and key identity."""
        role = request.scope.get("gateway_role", "admin")
        key_meta = request.scope.get("gateway_key") or {}
        if role == "user":
            return JSONResponse(
                {
                    "role": "user",
                    "name": key_meta.get("name", "API User"),
                    "key_prefix": key_meta.get("key_prefix", ""),
                }
            )
        return JSONResponse({"role": "admin", "name": "Admin", "key_prefix": "master"})

    @g4f_app.get("/portal/stats", tags=["portal"])
    async def portal_stats(request: Request):
        """Return stats (global for admin, scoped to caller's key for users)."""
        role = request.scope.get("gateway_role", "admin")
        if role == "user":
            key_meta = request.scope.get("gateway_key") or {}
            return JSONResponse(store.get_stats(key_name=key_meta.get("name")))
        return JSONResponse(store.get_stats())

    @g4f_app.get("/portal/activity", tags=["portal"])
    async def portal_activity(request: Request, limit: int = 50):
        """Return recent logs (global for admin, scoped to caller's key for users)."""
        role = request.scope.get("gateway_role", "admin")
        if role == "user":
            key_meta = request.scope.get("gateway_key") or {}
            return JSONResponse(
                {
                    "activity": store.get_activity(
                        limit=min(limit, 200), key_name=key_meta.get("name")
                    )
                }
            )
        return JSONResponse({"activity": store.get_activity(limit=min(limit, 200))})

    @g4f_app.get("/admin/stats", tags=["admin"])
    async def admin_stats():
        """Return aggregate request and token statistics."""
        return JSONResponse(store.get_stats())

    @g4f_app.get("/admin/activity", tags=["admin"])
    async def admin_activity(limit: int = 50):
        """Return recent request logs."""
        return JSONResponse({"activity": store.get_activity(limit=min(limit, 200))})

    @g4f_app.get("/admin/keys", tags=["admin"])
    async def admin_list_keys():
        """List managed API keys."""
        return JSONResponse({"keys": store.list_keys()})

    @g4f_app.post("/admin/keys", tags=["admin"])
    async def admin_create_key(request: Request):
        """Create a new managed API key."""
        body = await request.json()
        meta, raw_key = store.create_key(str(body.get("name", "Default Key")))
        return JSONResponse({"key": meta, "api_key": raw_key}, status_code=201)

    @g4f_app.delete("/admin/keys/{key_id}", tags=["admin"])
    async def admin_revoke_key(key_id: str):
        """Revoke a managed API key."""
        if not store.revoke_key(key_id):
            return JSONResponse({"error": "Key not found"}, status_code=404)
        return JSONResponse({"revoked": True})

    return GatewayOuterMiddleware(g4f_app, store=store, dashboard_html=dashboard_html)


app = build_app()


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8080"))
    workers = int(os.environ.get("WORKERS", "1"))
    uvicorn.run(
        "server:app",
        host=host,
        port=port,
        workers=workers,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )

"""
Interceptor proxy for capturing what agent SDKs actually send to model APIs.

It is a transparent reverse proxy. Point an SDK's base URL at it and every
request is forwarded upstream (streaming SSE straight through, so the SDK keeps
working) while a pretty-printed JSON copy is written to ./captured/.

Routing (by request path):
    /v1/messages*   ->  https://api.anthropic.com   (Claude Agent SDK / Claude Code)
    everything else ->  https://api.openai.com       (OpenAI Agents SDK)

The interesting bits — the **system prompt** and the **tool definitions** — live
in the request body, so each capture also includes a `captured_system_and_tools`
summary pulled out for easy reading.

Run it:   uv run python proxy.py        (listens on http://127.0.0.1:8080)
"""
from __future__ import annotations

import json
import os
import pathlib
import time
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

HERE = pathlib.Path(__file__).resolve().parent
CAPTURE_DIR = HERE / "captured"
CAPTURE_DIR.mkdir(exist_ok=True)

# Upstreams are overridable via env so the proxy can sit in front of a LOCAL
# model instead of the cloud APIs, e.g.:
#   OPENAI_UPSTREAM=http://127.0.0.1:8080 ANTHROPIC_UPSTREAM=http://127.0.0.1:8080 PROXY_PORT=8081
UPSTREAMS = {
    "anthropic": os.environ.get("ANTHROPIC_UPSTREAM", "https://api.anthropic.com"),
    "openai": os.environ.get("OPENAI_UPSTREAM", "https://api.openai.com"),
}
PORT = int(os.environ.get("PROXY_PORT", "8080"))
# When set to "1", also store the raw SSE events/text in each capture. Off by
# default so captures stay small and the reply is a single readable object.
VERBOSE = os.environ.get("PROXY_VERBOSE") == "1"

# Hop-by-hop / encoding headers we must NOT forward upstream as-is.
# Accept-Encoding is dropped so the upstream replies uncompressed and loggable.
DROP_REQUEST_HEADERS = {
    "host", "content-length", "connection", "keep-alive",
    "transfer-encoding", "te", "trailer", "upgrade", "accept-encoding",
}
# Response headers we must not echo back to the SDK client (we re-stream chunked).
DROP_RESPONSE_HEADERS = {
    "content-encoding", "content-length", "transfer-encoding", "connection",
}
# Header values masked in the saved JSON (auth is still forwarded upstream intact).
SECRET_HEADERS = {"authorization", "x-api-key", "openai-api-key", "api-key"}

app = FastAPI(title="agent-sdk-interceptor")
# read=None -> no read timeout, so long model streams are not cut off.
# accept-encoding=identity is REQUIRED: httpx otherwise re-adds a default gzip
# Accept-Encoding even if we strip it per-request, so the upstream could reply
# compressed -> corrupt stream to the SDK and an unreadable capture. Identity
# gives plain, loggable bytes. (Paired with aiter_bytes() below.)
client = httpx.AsyncClient(
    timeout=httpx.Timeout(connect=15.0, read=None, write=None, pool=None),
    headers={"accept-encoding": "identity"},
)
_counter = 0


def pick_upstream(path: str, headers) -> tuple[str, str]:
    # Anthropic requests always carry an `anthropic-version` header; the path
    # check is a fallback so plain curl tests still route correctly.
    if "anthropic-version" in headers or path.startswith("/v1/messages"):
        return "anthropic", UPSTREAMS["anthropic"]
    return "openai", UPSTREAMS["openai"]


def _mask(value: str) -> str:
    if not value:
        return value
    return (value[:10] + "…REDACTED") if len(value) > 12 else "REDACTED"


def redact_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: (_mask(v) if k.lower() in SECRET_HEADERS else v) for k, v in headers.items()}


def parse_sse(text: str) -> list[Any]:
    """Best-effort: pull the JSON payloads out of an SSE stream for readability."""
    events: list[Any] = []
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("data:"):
            payload = line[len("data:"):].strip()
            if payload and payload != "[DONE]":
                try:
                    events.append(json.loads(payload))
                except json.JSONDecodeError:
                    events.append(payload)
    return events


def _try_json(text: str) -> Any:
    try:
        return json.loads(text) if text else None
    except json.JSONDecodeError:
        return text


def summarize_request(provider: str, body: Any) -> dict[str, Any]:
    """Lift the system prompt + tools out of the request body into one block."""
    if not isinstance(body, dict):
        return {}
    out: dict[str, Any] = {"model": body.get("model")}
    if provider == "anthropic":
        out["system"] = body.get("system")
        out["tools"] = body.get("tools")
        out["tool_names"] = [t.get("name") for t in (body.get("tools") or []) if isinstance(t, dict)]
        out["num_messages"] = len(body.get("messages") or [])
    else:
        # OpenAI Responses API -> "instructions"; Chat Completions -> system message.
        out["instructions"] = body.get("instructions")
        if body.get("messages"):
            out["system_messages"] = [
                m for m in body["messages"]
                if isinstance(m, dict) and m.get("role") in ("system", "developer")
            ]
        out["tools"] = body.get("tools")
        out["tool_names"] = [
            (t.get("name") or (t.get("function") or {}).get("name"))
            for t in (body.get("tools") or []) if isinstance(t, dict)
        ]
    return out


def reconstruct_response(provider: str, is_sse: bool, events, raw_text: str) -> Any:
    """Assemble a streamed (or plain) model reply into one readable message:
    visible text, thinking/reasoning, tool calls, and the stop/finish reason."""
    try:
        if provider == "anthropic":
            return _reconstruct_anthropic(is_sse, events, raw_text)
        return _reconstruct_openai(is_sse, events, raw_text)
    except Exception as exc:  # never let logging break the proxy
        return {"_reconstruct_error": repr(exc)}


def _reconstruct_openai(is_sse: bool, events, raw_text: str) -> dict[str, Any]:
    text_parts: list[str] = []
    reason_parts: list[str] = []
    tools: dict[int, dict[str, Any]] = {}
    finish = None
    if is_sse and events:
        for e in events:
            if not isinstance(e, dict):
                continue
            for ch in e.get("choices", []) or []:
                d = ch.get("delta", {}) or {}
                if d.get("content"):
                    text_parts.append(d["content"])
                if d.get("reasoning_content"):
                    reason_parts.append(d["reasoning_content"])
                for tc in d.get("tool_calls", []) or []:
                    slot = tools.setdefault(tc.get("index", 0), {"name": None, "arguments": ""})
                    fn = tc.get("function", {}) or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["arguments"] += fn["arguments"]
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
    else:
        data = json.loads(raw_text) if raw_text else {}
        for ch in data.get("choices", []) or []:
            m = ch.get("message", {}) or {}
            if m.get("content"):
                text_parts.append(m["content"])
            if m.get("reasoning_content"):
                reason_parts.append(m["reasoning_content"])
            for j, tc in enumerate(m.get("tool_calls", []) or []):
                fn = tc.get("function", {}) or {}
                tools[j] = {"name": fn.get("name"), "arguments": fn.get("arguments", "")}
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
    out: dict[str, Any] = {"finish_reason": finish}
    if reason_parts:
        out["reasoning"] = "".join(reason_parts)
    if text_parts:
        out["text"] = "".join(text_parts)
    if tools:
        out["tool_calls"] = [tools[i] for i in sorted(tools)]
    return out


def _reconstruct_anthropic(is_sse: bool, events, raw_text: str) -> dict[str, Any]:
    blocks: dict[int, dict[str, Any]] = {}
    stop_reason = None
    if is_sse and events:
        for e in events:
            if not isinstance(e, dict):
                continue
            t = e.get("type")
            if t == "content_block_start":
                cb = e.get("content_block", {}) or {}
                blocks[e.get("index", 0)] = {"type": cb.get("type"), "buf": "", "name": cb.get("name")}
            elif t == "content_block_delta":
                d = e.get("delta", {}) or {}
                slot = blocks.setdefault(e.get("index", 0), {"type": None, "buf": "", "name": None})
                slot["buf"] += d.get("text") or d.get("thinking") or d.get("partial_json") or ""
            elif t == "message_delta":
                stop_reason = (e.get("delta", {}) or {}).get("stop_reason", stop_reason)
    else:
        data = json.loads(raw_text) if raw_text else {}
        stop_reason = data.get("stop_reason")
        for i, cb in enumerate(data.get("content", []) or []):
            kind = cb.get("type")
            buf = cb.get("text") or cb.get("thinking") or (json.dumps(cb.get("input")) if kind == "tool_use" else "")
            blocks[i] = {"type": kind, "buf": buf or "", "name": cb.get("name")}
    text = "".join(b["buf"] for b in blocks.values() if b["type"] == "text")
    thinking = "".join(b["buf"] for b in blocks.values() if b["type"] == "thinking")
    tool_uses = [{"name": b["name"], "input": b["buf"]} for b in blocks.values() if b["type"] == "tool_use"]
    out: dict[str, Any] = {"stop_reason": stop_reason}
    if thinking:
        out["thinking"] = thinking
    if text:
        out["text"] = text
    if tool_uses:
        out["tool_calls"] = tool_uses
    return out


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
async def proxy(full_path: str, request: Request) -> StreamingResponse:
    global _counter
    _counter += 1
    n = _counter

    path = "/" + full_path
    provider, base = pick_upstream(path, request.headers)
    url = base + path
    if request.url.query:
        url += "?" + request.url.query

    body = await request.body()
    fwd_headers = {k: v for k, v in request.headers.items() if k.lower() not in DROP_REQUEST_HEADERS}

    try:
        req_json: Any = json.loads(body) if body else None
    except json.JSONDecodeError:
        req_json = body.decode("utf-8", "replace") if body else None

    ts = time.strftime("%Y%m%dT%H%M%S")
    upstream_req = client.build_request(request.method, url, headers=fwd_headers, content=body)
    upstream_resp = await client.send(upstream_req, stream=True)

    resp_headers = {k: v for k, v in upstream_resp.headers.items() if k.lower() not in DROP_RESPONSE_HEADERS}
    content_type = upstream_resp.headers.get("content-type", "")

    async def stream_and_capture():
        collected = bytearray()
        try:
            # aiter_bytes() (decoded) — correct pairing with dropping
            # content-encoding/length from the response headers below.
            async for chunk in upstream_resp.aiter_bytes():
                collected.extend(chunk)
                yield chunk
        finally:
            await upstream_resp.aclose()
            text = collected.decode("utf-8", "replace")
            is_sse = "text/event-stream" in content_type
            events = parse_sse(text) if is_sse else None
            record = {
                "n": n,
                "timestamp": ts,
                "provider": provider,
                "method": request.method,
                "url": url,
                "streamed": is_sse,
                "request_headers": redact_headers(dict(request.headers)),
                "request_body": req_json,
                "captured_system_and_tools": summarize_request(provider, req_json),
                "response_status": upstream_resp.status_code,
                # The clean, single-object view of the reply — read this one.
                "response_message": reconstruct_response(provider, is_sse, events, text),
            }
            # Non-streamed replies are already one JSON object; keep it verbatim.
            if not is_sse:
                record["response_body"] = _try_json(text)
            # Raw SSE events/text are noisy — only kept when PROXY_VERBOSE=1.
            if VERBOSE:
                record["response_events"] = events
                if is_sse:
                    record["response_sse_text"] = text
            fname = CAPTURE_DIR / f"{n:03d}-{provider}-{ts}.json"
            fname.write_text(json.dumps(record, indent=2, ensure_ascii=False))
            print(
                f"[capture] #{n} {provider} {request.method} {path} "
                f"-> {fname.name} (status {upstream_resp.status_code})",
                flush=True,
            )

    return StreamingResponse(
        stream_and_capture(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
        media_type=content_type or None,
    )


if __name__ == "__main__":
    print(f"Interceptor on http://127.0.0.1:{PORT}  ->  captures land in {CAPTURE_DIR}")
    print(f"  openai    -> {UPSTREAMS['openai']}")
    print(f"  anthropic -> {UPSTREAMS['anthropic']}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")

# test-agent-sdks

Capture the **system prompt**, **tool definitions**, and **model responses** that
two agent SDKs exchange with a model API — by routing their traffic through a
small local proxy that saves every request/response as JSON.

* **OpenAI Agents SDK** (`openai-agents`) → OpenAI-style `/v1/chat/completions`
* **Claude Agent SDK** (`claude-agent-sdk`) → Anthropic-style `/v1/messages`

Configured by default to inspect a **local model** (e.g. a `llama.cpp` server),
but the same setup works against the real cloud APIs by overriding two env vars.

## How it works

```
 SDK  ──HTTP──►  proxy.py (127.0.0.1:8081)  ──HTTP──►  local model (127.0.0.1:8080)
                      │                                 (or api.openai.com / api.anthropic.com)
                      └──► ./captured/NNN-<provider>-<ts>.json
```

`proxy.py` is a transparent reverse proxy (FastAPI + httpx). It streams SSE
responses straight through so the SDKs keep working, and writes a pretty JSON
copy of each exchange. Routing is by path/header:

| Request                                   | Upstream (`*_UPSTREAM` env)         | Driven by         |
| ----------------------------------------- | ----------------------------------- | ----------------- |
| `/v1/messages` or an `anthropic-version` header | `ANTHROPIC_UPSTREAM`          | Claude Agent SDK  |
| anything else under `/v1/*`               | `OPENAI_UPSTREAM`                   | OpenAI Agents SDK |

The upstreams and listen port are env-configurable (defaults in parens):

| Env var             | Default                  | Meaning                          |
| ------------------- | ------------------------ | -------------------------------- |
| `PROXY_PORT`        | `8080`                   | Port the proxy listens on        |
| `OPENAI_UPSTREAM`   | `https://api.openai.com` | Where non-`/v1/messages` go      |
| `ANTHROPIC_UPSTREAM`| `https://api.anthropic.com` | Where `/v1/messages` go       |

`run.sh` sets the local-model defaults (`PROXY_PORT=8081`, both upstreams →
`http://127.0.0.1:8080`) so the proxy lands in front of your model at `:8080`.

## Run it (local model at :8080)

```bash
# Terminal 1 — proxy in front of the local model
./run.sh proxy            # PROXY_PORT=8081, upstreams -> 127.0.0.1:8080

# Terminal 2 — drive the local model through it
./run.sh openai           # OpenAI Agents SDK  -> /v1/chat/completions
./run.sh claude           # Claude Agent SDK   -> /v1/messages
./run.sh show             # pretty-print captured replies (./run.sh show 4 for one)
```

Both test scripts default to `http://localhost:8081` and read the model id from
the running server. Captures land in `./captured/`.

## What a capture contains

```jsonc
{
  "provider": "anthropic",
  "url": "http://127.0.0.1:8080/v1/messages",
  "streamed": true,
  "request_body": { /* system, tools, messages */ },
  "captured_system_and_tools": { "model": "...", "tool_names": [...] },
  "response_status": 200,
  "response_message": {              // <- the reply as ONE readable object
    "stop_reason": "tool_use",
    "thinking": "...",
    "text": "...",
    "tool_calls": [ { "name": "Bash", "input": "{...}" } ]
  },
  "response_body": { /* raw JSON — present only for non-streamed replies */ }
}
```

`response_message` is the reply assembled into a single object (text / thinking /
reasoning / tool calls / stop reason) — **read this regardless of whether the wire
was streamed**. OpenAI SDK calls are non-streamed, so they also carry the raw
`response_body`. The Claude CLI always streams, but the proxy reconstructs it so
the capture still reads like a plain response. Set `PROXY_VERBOSE=1` to also store
the raw SSE (`response_events` / `response_sse_text`).

## Per-SDK notes

* **OpenAI** (`openai_agent_test.py`): uses an explicit `OpenAIChatCompletionsModel`
  object (not a model string) because (a) llama.cpp has no `/v1/responses`, and
  (b) a model id containing `/` (e.g. `LiquidAI/...`) is otherwise parsed as a
  `provider/model` prefix and rejected. Override the id with `OPENAI_MODEL=...`.
* **Claude** (`claude_agent_test.py`): sets `ANTHROPIC_BASE_URL` via
  `ClaudeAgentOptions.env`, uses `system_prompt={"type":"preset","preset":"claude_code"}`
  to send the full Claude Code system prompt, and `setting_sources=[]` to avoid
  loading `~/.claude` (no MCP startup). Note the request's `model` field is
  `claude-opus-4-7` (what the CLI asks for) — llama.cpp ignores it and serves
  whatever model it has loaded.

## Point at the real cloud APIs instead

```bash
OPENAI_UPSTREAM=https://api.openai.com \
ANTHROPIC_UPSTREAM=https://api.anthropic.com \
PROXY_PORT=8081 uv run python proxy.py

# OpenAI: real key + Responses API + a real model
OPENAI_API_KEY=sk-... OPENAI_MODEL=gpt-5.4-mini uv run python openai_agent_test.py
# Claude: bundled CLI uses your existing login / ANTHROPIC_API_KEY
uv run python claude_agent_test.py
```

The proxy logs the request even when the upstream returns 401, so you can
capture system prompts + tools without valid keys.

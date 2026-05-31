"""
Claude Agent SDK (Python) example, pinned to the local interceptor proxy.

`ClaudeAgentOptions.env` is merged on top of os.environ for the spawned
(bundled) Claude Code CLI, so setting ANTHROPIC_BASE_URL there makes every
/v1/messages call hit http://localhost:8080, which the proxy forwards to
api.anthropic.com. The system prompt is configurable via CLAUDE_SYSTEM_PROMPT
(default: a short custom string, NOT the giant Claude Code preset).

Start proxy.py first, then:  uv run python claude_agent_test.py

Auth notes:
  * The bundled CLI inherits your environment, so existing Claude Code creds /
    an exported ANTHROPIC_API_KEY are used automatically -> full round-trip.
  * Even with no/invalid creds the first /v1/messages request is still sent and
    therefore captured (the upstream just answers 401). To force a key, set
    ANTHROPIC_API_KEY in `proxy_env` below.
"""
import asyncio
import os

from claude_agent_sdk import ClaudeAgentOptions, query

PROXY_BASE = os.environ.get("PROXY_BASE", "http://localhost:8081")  # proxy in front of local model

proxy_env = {
    "ANTHROPIC_BASE_URL": PROXY_BASE,
    # A custom base URL puts the CLI in API-key auth mode, so a key must be
    # present for the request to actually be sent. A real key (inherited from
    # your environment) gives a full round-trip; the placeholder still gets the
    # request captured by the proxy (the upstream just answers 401).
    "ANTHROPIC_API_KEY": os.environ.get("ANTHROPIC_API_KEY", "sk-ant-placeholder-capture-only"),
}

PROMPT = os.environ.get(
    "CLAUDE_PROMPT",
    "Read three files one at a time — proxy.py, show.py, and run.sh — then tell me "
    "in one sentence each what they do, and which file is the longest.",
)
MAX_TURNS = int(os.environ.get("MAX_TURNS", "12"))

# The point of this example: control the system prompt instead of always sending
# the giant Claude Code preset.
#   (unset) / "custom"  -> the short custom string below (recommended for non-coding agents)
#   "minimal"           -> omit it -> the SDK's minimal default ("You are a Claude agent…")
#   "preset"            -> the full claude_code preset (~26k chars of CLI instructions)
#   "<any other text>"  -> use that text verbatim as the system prompt
_sp = os.environ.get("CLAUDE_SYSTEM_PROMPT", "custom")
if _sp == "preset":
    SYSTEM_PROMPT = {"type": "preset", "preset": "claude_code"}
elif _sp == "minimal":
    SYSTEM_PROMPT = None
elif _sp == "custom":
    SYSTEM_PROMPT = "You are a concise assistant. Use the available tools when needed, then answer directly."
else:
    SYSTEM_PROMPT = _sp


def show(message) -> None:
    """Print a compact, live turn-by-turn trace of the agent loop."""
    name = type(message).__name__
    content = getattr(message, "content", None)
    if isinstance(content, list):
        for b in content:
            bt = type(b).__name__
            if getattr(b, "text", None) is not None:           # TextBlock
                print(f"  [{name}/{bt}] {b.text[:400]}")
            elif getattr(b, "thinking", None) is not None:     # ThinkingBlock
                print(f"  [{name}/{bt}] (thinking) {b.thinking[:400]}")
            elif getattr(b, "name", None) is not None:         # ToolUseBlock
                print(f"  [{name}/{bt}] -> tool {b.name}({getattr(b, 'input', {})})")
            else:                                              # ToolResultBlock, etc.
                print(f"  [{name}/{bt}] {str(getattr(b, 'content', b))[:400]}")
    elif hasattr(message, "result"):
        print(f"  [{name}] result={message.result!r} "
              f"turns={getattr(message, 'num_turns', None)} "
              f"cost=${getattr(message, 'total_cost_usd', 0) or 0:.4f}")


async def main() -> None:
    try:
        sp_desc = ("preset:claude_code" if isinstance(SYSTEM_PROMPT, dict)
                   else "minimal default (None)" if SYSTEM_PROMPT is None
                   else f"custom string ({len(SYSTEM_PROMPT)} chars)")
        print(f"PROMPT: {PROMPT}\nsystem_prompt: {sp_desc}\n(max_turns={MAX_TURNS})\n")
        async for message in query(
            prompt=PROMPT,
            options=ClaudeAgentOptions(
                allowed_tools=["Bash", "Glob", "Read"],
                system_prompt=SYSTEM_PROMPT,            # configurable — see SYSTEM_PROMPT above
                permission_mode="bypassPermissions",  # non-interactive: never block on a prompt
                max_turns=MAX_TURNS,                    # let the model run a multi-step loop
                setting_sources=[],                     # SDK isolation: skip ~/.claude (no MCP startup/hangs)
                env=proxy_env,
            ),
        ):
            show(message)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[note] SDK raised: {type(exc).__name__}: {exc}")
        print("[note] Fine for capturing — see ./captured/ for the /v1/messages request.")


if __name__ == "__main__":
    asyncio.run(main())

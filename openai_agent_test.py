"""
OpenAI Agents SDK (Python) example, pinned to the local interceptor proxy.

All model traffic goes through the proxy at http://localhost:8081/v1 (which
forwards to the local model), with tracing disabled. This example forces several
sequential tool calls (a nested arithmetic expression) so you can watch the
model drive a multi-step tool loop.

Start proxy.py first, then:  uv run python openai_agent_test.py
"""
import asyncio
import os

# --- Pin everything to the proxy BEFORE importing the SDK --------------------
PROXY = os.environ.get("PROXY_URL", "http://localhost:8081/v1")  # proxy in front of local model
os.environ["OPENAI_BASE_URL"] = PROXY
# The local llama.cpp server needs no key; any non-empty string works. (For real
# OpenAI, export your real key — the request still flows through the proxy.)
os.environ.setdefault("OPENAI_API_KEY", "sk-local-no-key-needed")
os.environ["OPENAI_AGENTS_DISABLE_TRACING"] = "1"

from agents import (  # noqa: E402  (import after env is set)
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_default_openai_client,
    set_tracing_disabled,
)
from openai import AsyncOpenAI  # noqa: E402

# Pin the client to the proxy and kill tracing.
set_tracing_disabled(True)
client = AsyncOpenAI(base_url=PROXY, api_key=os.environ["OPENAI_API_KEY"])
set_default_openai_client(client, use_for_tracing=False)

MODEL = os.environ.get("OPENAI_MODEL", "LiquidAI/LFM2.5-8B-A1B-GGUF:BF16")

# Hand the Agent an explicit Chat Completions model object built on our client:
#   1. llama.cpp speaks /v1/chat/completions, not the Responses API the SDK
#      defaults to.
#   2. A bare model string containing "/" (e.g. "LiquidAI/...") is otherwise
#      parsed as a "<provider>/<model>" prefix and rejected ("Unknown prefix:
#      LiquidAI"). A model object bypasses that provider routing entirely.
model = OpenAIChatCompletionsModel(
    model=MODEL,
    openai_client=client,
    # By default the SDK only replays reasoning_content back to DeepSeek models,
    # so the local model's per-turn thinking is dropped between turns. Forcing
    # True injects each turn's reasoning into the NEXT request's assistant
    # message, so prior thinking shows up in the later captures' `messages`.
    should_replay_reasoning_content=lambda ctx: True,
)


# Opaque-data tools: the model CANNOT answer without calling them (unlike
# arithmetic, which it would just do in its head), so it is forced to make
# several dependent tool calls. Each prints when called — watch them live.
DEPARTMENTS = {"alice": "engineering", "bob": "sales", "carol": "marketing"}
BUDGETS = {"engineering": 120000, "sales": 80000, "marketing": 50000}


@function_tool
def get_department(person: str) -> str:
    """Return which department a person works in."""
    dept = DEPARTMENTS.get(person.lower().strip(), "unknown")
    print(f"  [tool] get_department({person!r}) -> {dept}")
    return dept


@function_tool
def get_budget(department: str) -> int:
    """Return the annual budget in USD for a department."""
    amount = BUDGETS.get(department.lower().strip(), 0)
    print(f"  [tool] get_budget({department!r}) -> {amount}")
    return amount


@function_tool
def add(a: float, b: float) -> float:
    """Add two numbers and return their sum."""
    out = a + b
    print(f"  [tool] add({a}, {b}) -> {out}")
    return out


agent = Agent(
    name="HR analyst",
    instructions=(
        "You answer questions about staff using ONLY the tools — you do not know any "
        "departments or budgets yourself. Look things up step by step."
    ),
    model=model,
    tools=[get_department, get_budget, add],
)

# Forces a dependent chain the model can't shortcut: get_department(alice) ->
# get_budget(that dept), get_department(bob) -> get_budget(that dept), then add.
PROMPT = os.environ.get(
    "OPENAI_PROMPT",
    "What is the combined annual budget of Alice's and Bob's departments? "
    "For each person, look up their department, then that department's budget, "
    "then add the two budgets and give the total.",
)


async def main() -> None:
    try:
        print(f"PROMPT: {PROMPT}\n")
        result = await Runner.run(agent, PROMPT, max_turns=12)
        n_calls = sum(1 for it in result.new_items if type(it).__name__ == "ToolCallItem")
        print(f"\n({n_calls} tool call(s) made)")
        print("Final output:", result.final_output)
    except Exception as exc:  # noqa: BLE001
        print(f"\n[note] SDK raised: {type(exc).__name__}: {exc}")
        print("[note] Fine for capturing — see ./captured/ for the requests that were sent.")


if __name__ == "__main__":
    asyncio.run(main())

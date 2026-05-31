"""Pretty-print captured exchanges so you can eyeball the model's output fast.

  uv run python show.py        # one-line-ish summary of every capture
  uv run python show.py 4      # full response_message for capture #4
  ./run.sh show [N]
"""
import glob
import json
import os
import sys
import textwrap

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.join(HERE, "captured")


def short(s: str, n: int) -> str:
    s = (s or "").replace("\n", " ").strip()
    return textwrap.shorten(s, width=n, placeholder=" …") if s else ""


def main() -> None:
    pick = None
    if len(sys.argv) > 1 and sys.argv[1]:
        try:
            pick = int(sys.argv[1])
        except ValueError:
            pick = None

    files = sorted(glob.glob(os.path.join(CAP, "*.json")))
    if not files:
        print("no captures yet in", CAP)
        return

    for f in files:
        d = json.load(open(f))
        if pick is not None and d.get("n") != pick:
            continue
        rm = d.get("response_message") or {}
        cst = d.get("captured_system_and_tools") or {}
        cap = 4000 if pick is not None else 300

        print("─" * 74)
        print(f"#{d['n']}  {d['provider']}  {d['method']} {d['url']}")
        print(f"    status {d['response_status']} | streamed={d.get('streamed')} | "
              f"model={cst.get('model')} | tools={len(cst.get('tools') or [])}")
        if rm.get("reasoning"):
            print("    reasoning:", short(rm["reasoning"], cap))
        if rm.get("thinking"):
            print("    thinking :", short(rm["thinking"], cap))
        for tc in rm.get("tool_calls") or []:
            arg = tc.get("input") if tc.get("input") is not None else tc.get("arguments")
            print(f"    →tool    : {tc.get('name')}({short(str(arg), 300)})")
        if rm.get("text"):
            print("    text     :", short(rm["text"], cap))
        if not any(k in rm for k in ("reasoning", "thinking", "tool_calls", "text")):
            print(f"    (no message content — status {d['response_status']})")
        print("    stop     :", rm.get("stop_reason") or rm.get("finish_reason"))


if __name__ == "__main__":
    main()

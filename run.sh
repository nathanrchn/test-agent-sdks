#!/usr/bin/env bash
# Convenience launcher. Usage:
#   ./run.sh proxy     # start the interceptor (foreground; Ctrl-C to stop)
#   ./run.sh openai    # run the OpenAI Agents SDK example through the proxy
#   ./run.sh claude    # run the Claude Agent SDK example through the proxy
set -euo pipefail
cd "$(dirname "$0")"

case "${1:-proxy}" in
  # Defaults wire the proxy in front of the local model at :8080, listening on
  # :8081 (which both test scripts target). Override any of these env vars to
  # point at the real cloud APIs instead, e.g. OPENAI_UPSTREAM=https://api.openai.com
  proxy)
    exec env \
      PROXY_PORT="${PROXY_PORT:-8081}" \
      OPENAI_UPSTREAM="${OPENAI_UPSTREAM:-http://127.0.0.1:8080}" \
      ANTHROPIC_UPSTREAM="${ANTHROPIC_UPSTREAM:-http://127.0.0.1:8080}" \
      uv run python proxy.py ;;
  openai) exec uv run python openai_agent_test.py ;;
  claude) exec uv run python claude_agent_test.py ;;
  show)   shift; exec uv run python show.py "$@" ;;   # pretty-print captures
  *) echo "usage: $0 {proxy|openai|claude|show [N]}" >&2; exit 2 ;;
esac

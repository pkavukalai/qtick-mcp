#!/usr/bin/env bash
# Start Ollama (optional) and then run the FastAPI app with uvicorn.
# Usage:
#   ./scripts/start_with_ollama.sh
# Environment variables (optional):
#   OLLAMA_URL - base URL of Ollama (default: http://localhost:11434)
#   OLLAMA_MODEL - model name to ensure/pull (default: llama3)
#   OLLAMA_AUTO_START - if "true", start `ollama serve` locally when not running
#   OLLAMA_PULL - if "true", run `ollama pull $OLLAMA_MODEL` before starting
#   VENV_PATH - path to Python venv to activate (default: ./jsr_env)
#   UVIICORN_CMD - override uvicorn command

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
OLLAMA_MODEL="${OLLAMA_MODEL:-llama3}"
OLLAMA_AUTO_START="${OLLAMA_AUTO_START:-true}"
OLLAMA_PULL="${OLLAMA_PULL:-false}"
VENV_PATH="${VENV_PATH:-$ROOT_DIR/jsr_env}"
UVICORN_CMD="${UVICORN_CMD:-$VENV_PATH/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000}"

# Helper: check if Ollama HTTP API is reachable
check_ollama() {
  if curl --silent --fail --max-time 2 "$OLLAMA_URL/" >/dev/null 2>&1; then
    return 0
  fi
  # also try /api/health
  if curl --silent --fail --max-time 2 "$OLLAMA_URL/api/health" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

# Optionally pull model
if [ "$OLLAMA_PULL" = "true" ]; then
  if command -v ollama >/dev/null 2>&1; then
    echo "Pulling Ollama model: $OLLAMA_MODEL"
    ollama pull "$OLLAMA_MODEL" || echo "Warning: ollama pull failed"
  else
    echo "ollama executable not found; skipping pull"
  fi
fi

# Start ollama serve if requested and not running
if ! check_ollama; then
  if [ "$OLLAMA_AUTO_START" = "true" ]; then
    if command -v ollama >/dev/null 2>&1; then
      echo "Starting ollama serve in background..."
      # start ollama serve in background and detach
      ollama serve &
      OLLAMA_PID=$!
      echo "ollama serve started (pid=$OLLAMA_PID)"
    else
      echo "ollama not installed or not in PATH. Please install Ollama or set OLLAMA_URL to a running server."
    fi
  else
    echo "Ollama is not reachable at $OLLAMA_URL and OLLAMA_AUTO_START is not true."
  fi
else
  echo "Ollama already reachable at $OLLAMA_URL"
fi

# Wait for Ollama to be healthy (timeout 60s)
if ! check_ollama; then
  echo -n "Waiting for Ollama at $OLLAMA_URL"
  SECONDS_WAITED=0
  while ! check_ollama; do
    sleep 1
    SECONDS_WAITED=$((SECONDS_WAITED + 1))
    echo -n "."
    if [ $SECONDS_WAITED -ge 60 ]; then
      echo "\nTimed out waiting for Ollama. Proceeding anyway."
      break
    fi
  done
  echo ""
fi

# Activate venv if present
if [ -f "$VENV_PATH/bin/activate" ]; then
  echo "Activating venv: $VENV_PATH"
  # shellcheck disable=SC1090
  source "$VENV_PATH/bin/activate"
else
  echo "Virtualenv not found at $VENV_PATH; will use system python"
fi

# Run the app
echo "Starting uvicorn..."
exec $UVICORN_CMD

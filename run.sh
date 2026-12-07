#!/usr/bin/env bash
# Run AdaptiveCoach locally, isolated from everything else on this machine.
#
#   ./run.sh               start on http://localhost:8502
#   PORT=8600 ./run.sh     start on another port
#
# What it keeps separate from other projects:
#   - Python:  its own virtualenv in .venv/ (rebuilt only when requirements change)
#   - Port:    8502, not Streamlit's shared default 8501; refuses to start if taken
#   - Config:  only this project's .env. AdaptiveCoach settings exported in your
#              shell (LLM_PROVIDER, OPENAI_API_KEY, LANGFUSE_*, ...) are dropped,
#              so another project's variables can never switch its model or keys
#   - Files:   data/, rag/faiss_index/ and the embedding model cache (.cache/)
#              all live inside this folder
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PORT:-8502}"
VENV=".venv"

say() { printf '\033[1;32m[adaptive-coach]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[adaptive-coach]\033[0m %s\n' "$*" >&2; exit 1; }

# 1. Own virtualenv + dependencies
if [ ! -x "$VENV/bin/python" ]; then
  say "Creating virtualenv in $VENV/"
  python3 -m venv "$VENV" || die "python3 -m venv failed (Python 3.11+ is required)"
fi
PY="$VENV/bin/python"
REQ_HASH=$("$PY" -c "import hashlib; print(hashlib.sha256(open('requirements.txt','rb').read()).hexdigest())")
if [ "$(cat "$VENV/.requirements.sha" 2>/dev/null || true)" != "$REQ_HASH" ]; then
  say "Installing dependencies (first run, or requirements.txt changed)..."
  "$PY" -m pip install --quiet --upgrade pip
  "$PY" -m pip install --quiet -r requirements.txt
  echo "$REQ_HASH" > "$VENV/.requirements.sha"
fi

# 2. Own config: drop AdaptiveCoach variables inherited from the shell
for var in $(compgen -e); do
  case "$var" in
    LLM_*|EMBEDDING_*|LANGFUSE_*|OPENAI_API_KEY|GROQ_API_KEY|TOGETHER_API_KEY|OPENROUTER_API_KEY|\
    DEMO_MODE|MAX_AI_RUNS_PER_SESSION|OWNER_TOKEN|FASTEMBED_CACHE_PATH)
      unset "$var" ;;
  esac
done
if [ ! -f .env ]; then
  say "No .env found: the site will load, but plans need an API key."
  say "  cp .env.example .env   then add OPENAI_API_KEY (or another provider's key)"
fi
export FASTEMBED_CACHE_PATH="$PWD/.cache/fastembed"

# 3. Own search index (built once, about 5-10 minutes on first run)
if [ ! -f rag/faiss_index/index.faiss ]; then
  say "Building the paper search index (first run only, takes a few minutes)..."
  "$PY" -m rag.ingest
fi

# 4. Own port: fail clearly instead of silently sharing one
if ! "$PY" -c "import socket,sys; s=socket.socket(); sys.exit(s.connect_ex(('127.0.0.1', int(sys.argv[1]))) == 0)" "$PORT"; then
  die "Port $PORT is already in use. See what holds it with: lsof -i :$PORT
     or start on another port: PORT=8600 ./run.sh"
fi

say "Starting on http://localhost:$PORT  (Ctrl+C to stop)"
exec "$VENV/bin/streamlit" run app.py --server.port "$PORT"

#!/usr/bin/env bash
# One-command setup: Python environment, SDKs, .env file, offline tests, credential check.
# Safe to re-run. Never prints key values.
set -euo pipefail
cd "$(dirname "$0")"

echo "== Python environment"
PY=$(command -v python3.11 || command -v python3)
"$PY" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ needed"'
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -c 'import anthropic, openai; print(f"anthropic {anthropic.__version__}, openai {openai.__version__}")'

echo "== .env"
if [ -e .env ]; then
  echo ".env already exists (kept)"
else
  cp .env.example .env
  echo "created .env from .env.example"
fi
chmod 600 .env

echo "== Offline tests"
.venv/bin/python -m unittest discover -s tests 2>&1 | tail -1

echo "== Credentials (set / not set only)"
.venv/bin/python - <<'EOF'
import os, sys
sys.path.insert(0, ".")
from fawcl.envfile import load_env
from pathlib import Path
load_env(Path(".env"))
g = os.environ.get
print(f"  ANTHROPIC_API_KEY  {'set' if g('ANTHROPIC_API_KEY') else 'not set'}")
print(f"  OPENAI_API_KEY     {'set' if g('OPENAI_API_KEY') else 'not set'}")
print(f"  OPENAI_MODEL       {g('OPENAI_MODEL') or 'not set'}")
print(f"  OPENAI_PRICE       {g('OPENAI_PRICE') or 'not set'}")
print(f"  MAX_COST           {g('MAX_COST') or 'not set'}")
EOF
if command -v ant >/dev/null; then
  if ant auth status 2>/dev/null | grep -q '(active) \* Profile'; then
    echo "  ant sign-in        signed in"
  else
    echo "  ant sign-in        not signed in (run: ant auth login)"
  fi
else
  echo "  ant CLI            not installed (macOS: brew install anthropics/tap/ant)"
fi

cat <<'EOF'

Next:
  Claude:  ant auth login            (or put ANTHROPIC_API_KEY in .env)
  OpenAI:  fill OPENAI_API_KEY, OPENAI_MODEL and OPENAI_PRICE in .env
  Then:    .venv/bin/python run_experiment.py --backend claude --preset smoke
           .venv/bin/python run_experiment.py --backend openai --preset smoke
EOF

#!/usr/bin/env bash
# Start the Indic NMT local app on macOS / Linux:  bash run.sh [--demo] [--port 8000]
set -e
cd "$(dirname "$0")"

PY=""
for c in python3 python; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer was not found. Install it from https://www.python.org/downloads/ and run this again."
  exit 1
fi

if [ ! -x ".venv/bin/python" ]; then
  echo "Creating a virtual environment in .venv ..."
  "$PY" -m venv .venv
fi

if [ ! -f ".venv/.deps-installed" ]; then
  echo "Installing requirements. This can take several minutes the first time ..."
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/python -m pip install -r requirements.txt
  echo ok > .venv/.deps-installed
fi

exec .venv/bin/python run.py "$@"

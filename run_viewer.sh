#!/bin/sh
set -eu

PROJECT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON="$PROJECT_DIR/.venv/bin/python"
MJPYTHON="$PROJECT_DIR/.venv/bin/mjpython"

if [ ! -x "$PYTHON" ] || [ ! -x "$MJPYTHON" ]; then
  echo "uv environment not found; run 'uv sync' first" >&2
  exit 1
fi

PYTHON_LIBDIR=$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
DYLD_FALLBACK_LIBRARY_PATH="$PYTHON_LIBDIR${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export DYLD_FALLBACK_LIBRARY_PATH

exec "$MJPYTHON" -m simulation.viewer "$@"

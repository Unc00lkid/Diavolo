#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd)"
PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
    printf 'DIAVOLO is not installed. Run %s/install.sh first.\n' "$ROOT" >&2
    exit 1
fi

cd "$ROOT"
exec "$PYTHON" -m src.main "$@"

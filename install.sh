#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(readlink -f -- "${BASH_SOURCE[0]}")"
ROOT="$(cd -- "$(dirname -- "$SCRIPT_PATH")" && pwd)"
BIN_DIR="${HOME}/.local/bin"
VENV="$ROOT/.venv"

if [[ ! -f "$ROOT/assets/reference/scene.mp4" ]]; then
    printf 'Missing scene video: %s/assets/reference/scene.mp4\n' "$ROOT" >&2
    printf 'Place your legally obtained scene.mp4 there, then run install.sh again.\n' >&2
    exit 1
fi

if [[ -f /etc/arch-release ]] && command -v pacman >/dev/null 2>&1; then
    sudo pacman -S --needed python python-pip ffmpeg
else
    printf 'Install Python 3, FFmpeg (ffmpeg/ffprobe/ffplay), and venv support using your distro package manager.\n'
fi

if [[ ! -d "$VENV" ]]; then
    python3 -m venv "$VENV"
fi

"$VENV/bin/python" -m pip install --upgrade pip
"$VENV/bin/python" -m pip install -r "$ROOT/requirements.txt"

mkdir -p "$BIN_DIR"
printf -v ROOT_Q '%q' "$ROOT"

cat > "$BIN_DIR/diavolo" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT=$ROOT_Q
cd "\$ROOT"
exec "\$ROOT/.venv/bin/python" -m src.main "\$@"
EOF

cat > "$BIN_DIR/doppio" <<EOF
#!/usr/bin/env bash
set -euo pipefail
ROOT=$ROOT_Q
cd "\$ROOT"
exec "\$ROOT/.venv/bin/python" -m src.main --no-audio "\$@"
EOF

chmod +x "$BIN_DIR/diavolo" "$BIN_DIR/doppio" "$ROOT/run.sh"
printf '\nInstalled successfully. Commands:\n  diavolo  - play with audio\n  doppio   - play without audio\n'
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
    printf '\nAdd this to ~/.bashrc or ~/.zshrc if ~/.local/bin is not in PATH:\n  export PATH="$HOME/.local/bin:$PATH"\n'
fi

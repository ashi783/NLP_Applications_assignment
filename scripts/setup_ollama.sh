#!/usr/bin/env bash
# Install Ollama on the BITS Virtual Lab / Colab / any Linux box, start the server and pull models.
# Works WITHOUT root: if sudo is unavailable it installs into ~/ollama.
#
#   bash scripts/setup_ollama.sh                     # default models
#   GEN_MODEL=llama3.2:3b JUDGE_MODEL=qwen2.5:3b bash scripts/setup_ollama.sh   # low-VRAM option
set -euo pipefail

GEN_MODEL="${GEN_MODEL:-llama3.1:8b}"
JUDGE_MODEL="${JUDGE_MODEL:-qwen2.5:7b}"
PREFIX="${OLLAMA_PREFIX:-$HOME/ollama}"

if command -v ollama >/dev/null 2>&1; then
  OLLAMA="$(command -v ollama)"
elif [ -x "$PREFIX/bin/ollama" ]; then
  OLLAMA="$PREFIX/bin/ollama"
elif [ "$(id -u)" = "0" ] || sudo -n true 2>/dev/null; then
  echo ">> Installing Ollama system-wide (official installer)"
  command -v zstd >/dev/null 2>&1 || (apt-get install -y zstd >/dev/null 2>&1 || sudo apt-get install -y zstd >/dev/null 2>&1 || true)
  curl -fsSL https://ollama.com/install.sh | sh
  OLLAMA="$(command -v ollama)"
else
  echo ">> No root access: installing Ollama into $PREFIX"
  mkdir -p "$PREFIX"
  ARCH=amd64; [ "$(uname -m)" = "aarch64" ] && ARCH=arm64
  if curl -fsSL "https://ollama.com/download/ollama-linux-${ARCH}.tar.zst" -o /tmp/ollama.tar.zst 2>/dev/null \
     && command -v zstd >/dev/null 2>&1; then
    zstd -dc /tmp/ollama.tar.zst | tar -x -C "$PREFIX"
  else
    curl -fsSL "https://ollama.com/download/ollama-linux-${ARCH}.tgz" | tar -xz -C "$PREFIX"
  fi
  OLLAMA="$PREFIX/bin/ollama"
fi
echo ">> Using $OLLAMA ($("$OLLAMA" --version 2>/dev/null | tail -1))"

if ! curl -fs http://localhost:11434/api/tags >/dev/null; then
  echo ">> Starting ollama serve (log: ~/ollama_serve.log)"
  nohup "$OLLAMA" serve > "$HOME/ollama_serve.log" 2>&1 &
  for _ in $(seq 1 30); do curl -fs http://localhost:11434/api/tags >/dev/null && break; sleep 1; done
fi

for m in "$GEN_MODEL" "$JUDGE_MODEL"; do
  echo ">> Pulling $m"
  "$OLLAMA" pull "$m"
done
"$OLLAMA" list
echo ">> Ollama ready at http://localhost:11434"

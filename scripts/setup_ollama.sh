#!/usr/bin/env bash
# OPTIONAL. The Part B notebook already installs Ollama, starts it and pulls the models by itself.
# Use this only to prepare a machine from a terminal before opening the notebook.
# No root needed: installs into ~/ollama with the same code the notebook uses (src/qa/llm.py).
#
#   bash scripts/setup_ollama.sh
#   GEN_MODEL=llama3.2:3b JUDGE_MODEL=qwen2.5:3b bash scripts/setup_ollama.sh   # low-VRAM option
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q requests
GEN_MODEL="${GEN_MODEL:-llama3.1:8b}" JUDGE_MODEL="${JUDGE_MODEL:-qwen2.5:7b}" python3 - <<'EOF'
import os, sys
sys.path.insert(0, "src")
from qa.llm import ensure_ollama
ensure_ollama([os.environ["GEN_MODEL"], os.environ["JUDGE_MODEL"]],
              log_path=os.path.expanduser("~/ollama_serve.log"))
print("Ollama ready at http://localhost:11434")
EOF

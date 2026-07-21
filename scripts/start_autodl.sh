#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ -f .env ]]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
else
  echo "[X] 缺少 .env。请先执行: cp .env.example .env" >&2
  exit 1
fi

export RAG_USE_BUNDLED_LIBS="${RAG_USE_BUNDLED_LIBS:-0}"
export GRADIO_SERVER_NAME="${GRADIO_SERVER_NAME:-0.0.0.0}"
export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-6006}"
export RAG_RERANKER_DEVICE="${RAG_RERANKER_DEVICE:-cuda}"
export NO_PROXY="127.0.0.1,localhost,::1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

bash scripts/check_autodl.sh
echo "[OK] 自检通过，启动 Gradio: http://${GRADIO_SERVER_NAME}:${GRADIO_SERVER_PORT}"
exec python -u app.py

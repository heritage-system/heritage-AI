#!/bin/sh
set -eu
# SageMaker đôi khi thêm 'serve'
if [ "${1:-}" = "serve" ]; then shift; fi
PORT="${SAGEMAKER_SERVE_PORT:-8080}"
WORKERS="${WORKERS:-1}"
# dùng app.main thay vì server.py
exec uvicorn app.main:app --host 0.0.0.0 --port "$PORT" --workers "$WORKERS"

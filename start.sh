#!/usr/bin/env bash
# Control script for MiMo-V2.6-Distill-Qwen-9B-4bit Bare-Metal Metal 4.1 + NAX Engine
# (MLX Q4 g64 + Half-NAX Split-K + Q4_0 NAX DFlash Block-16 + 4-Branch Caterpillar Tree + Bayes-Optimal Pruner).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"

HOST="${HOST:-${MIMO9B_HOST:-0.0.0.0}}"
PORT="${PORT:-${MIMO9B_PORT:-8117}}"
MAX_CTX="${MAX_CTX:-${MIMO9B_MAX_CTX:-32768}}"
MODEL_NAME="${MODEL_NAME:-${MIMO9B_MODEL_NAME:-mimo-v2.6-distill-qwen-9b}}"
detect_dir() {
  for p in "$@"; do
    if [[ -n "$p" && -d "$p" ]]; then echo "$p"; return 0; fi
  done
  echo "$1"
}

if [[ -n "${MODEL_DIR:-}" ]]; then
  MODEL_DIR="$MODEL_DIR"
elif [[ -n "${MIMO9B_MODEL_DIR:-}" ]]; then
  MODEL_DIR="$MIMO9B_MODEL_DIR"
else
  MODEL_DIR="$(detect_dir     "$HOME/apps/ai/models/mlx-serve/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"     "$HOME/apps/ai/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"     "/Users/Shared/ai/models/mlx-serve/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit"     "$HOME/models/ddalcu/MiMo-V2.6-Distill-Qwen-9B-MLX-Serve-4bit")"
fi

if [[ -n "${DRAFT_DIR:-}" ]]; then
  DFLASH_DIR="$DRAFT_DIR"
elif [[ -n "${MIMO9B_DFLASH_DIR:-}" ]]; then
  DFLASH_DIR="$MIMO9B_DFLASH_DIR"
else
  DFLASH_DIR="$(detect_dir     "$HOME/apps/ai/models/z-lab/Qwen3.5-9B-DFlash"     "/Users/Shared/ai/models/z-lab/Qwen3.5-9B-DFlash"     "$HOME/models/z-lab/Qwen3.5-9B-DFlash")"
  [[ -d "$DFLASH_DIR" ]] || DFLASH_DIR=""
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
  PYTHON_BIN="$PYTHON_BIN"
elif [[ -n "${MIMO9B_PYTHON:-}" ]]; then
  PYTHON_BIN="$MIMO9B_PYTHON"
elif [[ -x "${DIR}/.venv/bin/python" ]]; then
  PYTHON_BIN="${DIR}/.venv/bin/python"
else
  PYTHON_BIN="python3"
fi

usage() {
  cat <<EOF
Usage: $0 {start|run|stop|restart|status} [options]

Commands:
  start     Start the HTTP server in the background and wait for /health
  run       Run the HTTP server in the foreground
  stop      Stop the running HTTP server on PORT
  restart   Stop then start the HTTP server
  status    Check whether the HTTP server is responding on /health

Options:
  --host HOST             Bind host (default: $HOST)
  --port PORT             Bind port (default: $PORT)
  --model-dir PATH        Target model weights directory (default: $MODEL_DIR)
  --draft-dir PATH        DFlash drafter weights directory (alias: --dflash-dir)
  --max-ctx TOKENS        Maximum context length (default: $MAX_CTX)
  --model-name NAME       Served OpenAI/Anthropic model ID (default: $MODEL_NAME)
  -h, --help              Show this help message

Environment variables:
  MODEL_DIR / MIMO9B_MODEL_DIR, DRAFT_DIR / MIMO9B_DFLASH_DIR, HOST / MIMO9B_HOST,
  PORT / MIMO9B_PORT, MAX_CTX / MIMO9B_MAX_CTX, MODEL_NAME / MIMO9B_MODEL_NAME,
  MIMO9B_DF_OPT, MIMO9B_DF_ALPHA, MIMO9B_DF_C1_BS, MIMO9B_DF_C4_BS, MIMO9B_DF_PRUNE_V,
  MIMO9B_SPLITK_WIDE, MIMO9B_SPLITK_NARROW, MIMO9B_BK128_MAX_M, MIMO9B_C4_MAX_B,
  MIMO9B_MAX_TREE_BR, MIMO9B_C4_DRAFT_M16, MIMO9B_DISABLE_DFLASH
EOF
}

CMD=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    start|run|stop|restart|status)
      CMD="$1"; shift ;;
    --host) HOST="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --model-dir) MODEL_DIR="$2"; shift 2 ;;
    --draft-dir|--dflash-dir) DFLASH_DIR="$2"; shift 2 ;;
    --max-ctx) MAX_CTX="$2"; shift 2 ;;
    --model-name) MODEL_NAME="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$CMD" ]] || { usage >&2; exit 2; }

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

# Auto-detect GPU core count so M5 Ultra (80 cores) gets Move 37 R10 Split-K 6/6 + Single-Pass BM=128/256 + 64 lazy slots while M5 Max (40 cores) keeps 4/6/16 + 32 slots
GPU_CORES="$(ioreg -rc AGXAccelerator -d 2 2>/dev/null | awk -F= '/"gpu-core-count"/{gsub(/[^0-9]/,"",$2); v=$2} END{print v+0}' || true)"
if [[ "${GPU_CORES:-0}" -ge 60 ]]; then
  DEF_SW=6; DEF_SN=6; DEF_BM=128; DEF_C16=64; DEF_C32=64; DEF_C64_SPEC=0; DEF_SLOTS=64
else
  DEF_SW=4; DEF_SN=6; DEF_BM=16; DEF_C16=32; DEF_C32=32; DEF_C64_SPEC=0; DEF_SLOTS=32
fi

# Tuned defaults (Move 37 R10 Winner: Single-Pass BM=128/256 Batched DFlash + 8-Worker posix_spawn TokenizerPool + Zero-Blit 3D Ragged GDN + Shared-KV GQA-4 + Zero-Split Inline GDN Checkpoint + MTL4 waitForEvent CB Chaining)
export MIMO9B_SLOTS="${MIMO9B_SLOTS:-$DEF_SLOTS}"
export MIMO9B_DF_OPT="${MIMO9B_DF_OPT:-1}"
export MIMO9B_DF_ALPHA="${MIMO9B_DF_ALPHA:-1.0}"
export MIMO9B_DF_C1_BS="${MIMO9B_DF_C1_BS:-16}"
export MIMO9B_DF_C4_BS="${MIMO9B_DF_C4_BS:-8}"
export MIMO9B_DF_PRUNE_V="${MIMO9B_DF_PRUNE_V:-98304}"
export MIMO9B_SPLITK_WIDE="${MIMO9B_SPLITK_WIDE:-$DEF_SW}"
export MIMO9B_SPLITK_NARROW="${MIMO9B_SPLITK_NARROW:-$DEF_SN}"
export MIMO9B_BK128_MAX_M="${MIMO9B_BK128_MAX_M:-$DEF_BM}"
export MIMO9B_GEMV_MAX_M="${MIMO9B_GEMV_MAX_M:-8}"
export MIMO9B_DF_L5_TRUNC="${MIMO9B_DF_L5_TRUNC:-1}"
export MIMO9B_C4_MAX_B="${MIMO9B_C4_MAX_B:-16}"
export MIMO9B_C16_MAX_B="${MIMO9B_C16_MAX_B:-$DEF_C16}"
export MIMO9B_C32_MAX_B="${MIMO9B_C32_MAX_B:-$DEF_C32}"
export MIMO9B_C64_SPEC="${MIMO9B_C64_SPEC:-$DEF_C64_SPEC}"
export MIMO9B_MAX_TREE_BR="${MIMO9B_MAX_TREE_BR:-4}"
export MIMO9B_C4_DRAFT_M16="${MIMO9B_C4_DRAFT_M16:-1}"

HTTP_BIN="$DIR/build/mimo9b-http"
USE_PY="${MIMO9B_USE_PYTHON_SERVER:-0}"
export MIMO9B_PYTHON="$PYTHON_BIN"

ensure_built() {
  if [[ "$USE_PY" == "1" ]]; then
    if [[ ! -f "$DIR/build/libmimo9b_metal.dylib" ]]; then
      echo "Building libmimo9b_metal.dylib..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 dylib
    fi
  else
    if [[ ! -x "$HTTP_BIN" ]]; then
      echo "Building mimo9b-http..."
      if xcrun --find metal >/dev/null 2>&1; then make -j4 metallib; fi
      make -j4 http
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_start() {
  if url_ready; then echo "mimo-9b-metal already running at ${URL}"; return 0; fi
  ensure_built
  if [[ "$USE_PY" == "1" ]]; then
    nohup "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --max-ctx "$MAX_CTX" \
      --model-name "$MODEL_NAME" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup /usr/sbin/taskpolicy -a -t 0 -l 0 "$HTTP_BIN" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --max-ctx "$MAX_CTX" \
      --model-name "$MODEL_NAME" \
      --repo-dir "$DIR" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  SERVER_PID=$!
  echo "$SERVER_PID" >"$PID_FILE"
  if command -v caffeinate >/dev/null 2>&1; then
    nohup caffeinate -dims -w "$SERVER_PID" </dev/null >/dev/null 2>&1 &
  fi
  for _ in $(seq 1 120); do
    if url_ready; then echo "mimo-9b-metal ready at ${URL}"; return 0; fi
    sleep 0.15
  done
  echo "ERROR: mimo-9b-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  return 1
}

cmd_run() {
  ensure_built
  if [[ "$USE_PY" == "1" ]]; then
    exec "$PYTHON_BIN" "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --max-ctx "$MAX_CTX" \
      --model-name "$MODEL_NAME"
  else
    exec /usr/sbin/taskpolicy -a -t 0 -l 0 "$HTTP_BIN" \
      --host "$HOST" --port "$PORT" \
      --model-dir "$MODEL_DIR" \
      --dflash-dir "$DFLASH_DIR" \
      --max-ctx "$MAX_CTX" \
      --model-name "$MODEL_NAME" \
      --repo-dir "$DIR"
  fi
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || return 0
    sleep 0.25
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
}

case "$CMD" in
  start) cmd_start ;;
  run) cmd_run ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
esac

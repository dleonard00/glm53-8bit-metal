#!/usr/bin/env bash
# Dual-Mac Control Script for GLM-5.3-MLX-8bit Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA Engine
# Rank 0 (local): Native C++20 glm53-8bit-http server (GLM53_USE_PYTHON_SERVER=1 fallback to server.py)
#                 + TP=2 half + Zero-Disk RDMA-Streamed Rank-0 4-bit MTP
# Rank 1 (PEER_HOST): Native C++ worker (0% idle CPU + Zero-Disk MTP RDMA streamer + Bank-0 Keepalive)
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -f "$DIR/.env" ]]; then set -a; source "$DIR/.env"; set +a; fi
cd "$DIR"

HOST="${HOST:-${GLM53_HOST:-0.0.0.0}}"
PORT="${PORT:-${GLM53_PORT:-8125}}"
MAX_CTX="${MAX_CTX:-${GLM53_MAX_CTX:-524288}}"
SLOTS="${SLOTS:-${GLM53_SLOTS:-16}}"
RDMA_PORT="${RDMA_PORT:-${GLM53_RDMA_PORT:-52565}}"
PEER_IP="${RANK0_IP:-${GLM53_PEER_IP:-192.168.0.1}}"
DEV0="${RDMA_DEV0:-${GLM53_DEV0:-rdma_en13}}"
DEV1="${RDMA_DEV1:-${GLM53_DEV1:-rdma_en4}}"
DEV2="${RDMA_DEV2:-${GLM53_DEV2:-rdma_en3}}"
DEV3="${RDMA_DEV3:-${GLM53_DEV3:-rdma_en2}}"

REMOTE_HOST="${PEER_HOST:-${GLM53_REMOTE:-mac-rank1}}"
REMOTE_DIR="${PEER_ROOT:-${GLM53_REMOTE_DIR:-\$HOME/glm53-8bit-metal}}"
MODEL_DIR_R0="${MODEL_DIR:-${GLM53_MODEL_DIR:-$HOME/models/GLM-5.3-MLX-8bit}}"
MODEL_DIR_R1="${PEER_MODEL_DIR:-${GLM53_REMOTE_MODEL_DIR:-$MODEL_DIR_R0}}"
MTP_DIR_R0="${MTP_DIR:-${GLM53_MTP_DIR:-}}"
MTP_DIR_R1="${PEER_MTP_DIR:-${GLM53_REMOTE_MTP_DIR:-$HOME/models/GLM-5.3-MTP-MLX}}"
PYTHON_BIN="${PYTHON_BIN:-${GLM53_PYTHON:-$DIR/.venv/bin/python}}"
USE_PY_SERVER="${GLM53_USE_PYTHON_SERVER:-0}"

LOG_DIR="$DIR/logs"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/server-${PORT}.log"
WORKER_LOG_FILE="$LOG_DIR/worker-${PORT}.log"
PID_FILE="$LOG_DIR/server-${PORT}.pid"
WORKER_SSH_PID_FILE="$LOG_DIR/worker-ssh-${PORT}.pid"
URL="http://127.0.0.1:${PORT}"

export GLM53_MTP_K="${GLM53_MTP_K:-5}"
export GLM53_C4_MTP_K="${GLM53_C4_MTP_K:-3}"
export GLM53_C8_MTP_K="${GLM53_C8_MTP_K:-3}"
export GLM53_C16_MTP_K="${GLM53_C16_MTP_K:-2}"
export GLM53_PIPE_CB="${GLM53_PIPE_CB:-1}"
export GLM53_RDMA_STREAM="${GLM53_RDMA_STREAM:-1}"
export GLM53_GPU_RDMA_FUSE="${GLM53_GPU_RDMA_FUSE:-1}"
export GLM53_DB_PREFILL="${GLM53_DB_PREFILL:-1}"
export GLM53_MOE192="${GLM53_MOE192:-0}"
export GLM53_MOE_SPLIT_TH="${GLM53_MOE_SPLIT_TH:-2}"
export GLM53_PLD="${GLM53_PLD:-1}"
export GLM53_CPU_NORM="${GLM53_CPU_NORM:-1}"
export GLM53_INT8_NAX="${GLM53_INT8_NAX:-1}"
export GLM53_INT8_MOE="${GLM53_INT8_MOE:-0}"
export GLM53_R2_NONABS="${GLM53_R2_NONABS:-1}"
export GLM53_R1_KEEPALIVE="${GLM53_R1_KEEPALIVE:-16}"
export GLM53_SPIN_WAIT_MS="${GLM53_SPIN_WAIT_MS:-5}"
export GLM53_LOAD_THREADS="${GLM53_LOAD_THREADS:-16}"
export GLM53_RUNTIME_METAL="${GLM53_RUNTIME_METAL:-0}"

resolve_remote_dir() {
  if [[ "$REMOTE_DIR" == '$HOME/'* ]]; then
    local rhome
    rhome="$(ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" 'printf %s "$HOME"' 2>/dev/null || true)"
    if [[ -n "$rhome" ]]; then
      REMOTE_DIR="${rhome}${REMOTE_DIR#\$HOME}"
    fi
  fi
}

url_ready() { curl -sf -m 3 "${URL}/health" >/dev/null 2>&1; }

cmd_build() {
  make -j8
}

cmd_sync() {
  resolve_remote_dir
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "mkdir -p '$REMOTE_DIR'"
  rsync -a --exclude .venv --exclude .git --exclude logs --exclude .DS_Store ./ "$REMOTE_HOST:$REMOTE_DIR/"
  echo "Synced glm53-8bit-metal to $REMOTE_HOST:$REMOTE_DIR/"
}

cmd_start() {
  if url_ready; then echo "glm53-8bit-metal already running at ${URL}"; return 0; fi
  resolve_remote_dir

  caffeinate -u -t 2 >/dev/null 2>&1 </dev/null &
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "caffeinate -u -t 2 >/dev/null 2>&1 </dev/null &" >/dev/null 2>&1 || true

  local local_metal="$DIR/build/glm53_8bit.metallib"
  [[ -r "$local_metal" ]] || local_metal="$DIR/metal"

  if [[ "$USE_PY_SERVER" == "1" || ! -x "$DIR/build/glm53-8bit-http" ]]; then
    nohup /usr/bin/caffeinate -dis taskpolicy -a -t 0 -l 0 "$PYTHON_BIN" -u "$DIR/server.py" \
      --host "$HOST" --port "$PORT" \
      --model "$MODEL_DIR_R0" \
      --mtp-dir "$MTP_DIR_R0" \
      --model-name "GLM-5.3-8bit" \
      --max-ctx "$MAX_CTX" --slots "$SLOTS" \
      --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" \
      --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  else
    nohup /usr/bin/caffeinate -dis taskpolicy -a -t 0 -l 0 "$DIR/build/glm53-8bit-http" \
      --host "$HOST" --port "$PORT" \
      --model "$MODEL_DIR_R0" \
      --mtp-dir "$MTP_DIR_R0" \
      --model-name "GLM-5.3-8bit" \
      --metallib "$local_metal" \
      --repo-dir "$DIR" \
      --python "$PYTHON_BIN" \
      --max-ctx "$MAX_CTX" --slots "$SLOTS" \
      --peer-ip "$PEER_IP" --rdma-port "$RDMA_PORT" \
      --dev0 "$DEV0" --dev1 "$DEV1" --dev2 "$DEV2" --dev3 "$DEV3" \
      </dev/null >>"$LOG_FILE" 2>&1 &
  fi
  local r0_pid=$!
  echo "$r0_pid" >"$PID_FILE"
  nohup /usr/bin/caffeinate -dis -w "$r0_pid" >/dev/null 2>&1 </dev/null &

  for _ in $(seq 1 80); do
    lsof -nP -iTCP:"$RDMA_PORT" -sTCP:LISTEN >/dev/null 2>&1 && break
    sleep 0.25
  done

  nohup ssh -o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=15 "$REMOTE_HOST" \
    "RMETAL='$REMOTE_DIR/build/glm53_8bit.metallib'; [ -r \"\$RMETAL\" ] || RMETAL='$REMOTE_DIR/metal'; \
     GLM53_PIPE_CB='$GLM53_PIPE_CB' GLM53_RDMA_STREAM='$GLM53_RDMA_STREAM' GLM53_GPU_RDMA_FUSE='$GLM53_GPU_RDMA_FUSE' \
     GLM53_DB_PREFILL='$GLM53_DB_PREFILL' GLM53_MOE192='$GLM53_MOE192' GLM53_MOE_SPLIT_TH='$GLM53_MOE_SPLIT_TH' GLM53_RUNTIME_METAL='$GLM53_RUNTIME_METAL' \
     GLM53_CPU_NORM='$GLM53_CPU_NORM' GLM53_INT8_NAX='$GLM53_INT8_NAX' GLM53_INT8_MOE='$GLM53_INT8_MOE' GLM53_R2_NONABS='$GLM53_R2_NONABS' \
     GLM53_SPIN_WAIT_MS='$GLM53_SPIN_WAIT_MS' GLM53_LOAD_THREADS='$GLM53_LOAD_THREADS' \
     GLM53_KV_POOL_TOKENS='${GLM53_KV_POOL_TOKENS:-}' GLM53_KV_LAZY='${GLM53_KV_LAZY:-}' \
     /usr/bin/caffeinate -dis taskpolicy -a -t 0 -l 0 '$REMOTE_DIR/build/glm53-8bit-test' \
      --rank 1 --world-size 2 --worker \
      --model '$MODEL_DIR_R1' \
      --mtp-dir '$MTP_DIR_R1' \
      --metallib \"\$RMETAL\" \
      --max-ctx '$MAX_CTX' --slots '$SLOTS' \
      --peer-ip '$PEER_IP' --rdma-port '$RDMA_PORT' \
      --dev0 '$DEV0' --dev1 '$DEV1' --dev2 '$DEV2' --dev3 '$DEV3'" \
    </dev/null >>"$WORKER_LOG_FILE" 2>&1 &
  echo $! >"$WORKER_SSH_PID_FILE"

  for _ in $(seq 1 360); do
    if url_ready; then echo "glm53-8bit-metal ready at ${URL}"; return 0; fi
    if ! kill -0 "$r0_pid" 2>/dev/null; then
      echo "ERROR: Rank 0 exited early!" >&2
      tail -n 30 "$LOG_FILE" >&2 || true
      tail -n 30 "$WORKER_LOG_FILE" >&2 || true
      return 1
    fi
    sleep 0.5
  done
  echo "ERROR: glm53-8bit-metal did not become ready on ${URL}" >&2
  tail -n 30 "$LOG_FILE" >&2 || true
  tail -n 30 "$WORKER_LOG_FILE" >&2 || true
  return 1
}

cmd_stop() {
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    [[ -n "$pid" ]] && kill "$pid" 2>/dev/null || true
    rm -f "$PID_FILE"
  fi
  if [[ -f "$WORKER_SSH_PID_FILE" ]]; then
    wpid="$(cat "$WORKER_SSH_PID_FILE" 2>/dev/null || true)"
    [[ -n "$wpid" ]] && kill "$wpid" 2>/dev/null || true
    rm -f "$WORKER_SSH_PID_FILE"
  fi
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill "$lp" 2>/dev/null || true
  done
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "pkill -f 'glm53-8bit-test.*--worker' 2>/dev/null || true" 2>/dev/null || true

  for _ in $(seq 1 20); do
    lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1 || break
    sleep 0.5
  done
  for lp in $(lsof -t -nP -iTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true); do
    kill -9 "$lp" 2>/dev/null || true
  done
  pkill -9 -f "glm53-8bit-metal/build/glm53-8bit-http" 2>/dev/null || true
  pkill -9 -f "glm53-8bit-metal/server.py" 2>/dev/null || true
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$REMOTE_HOST" "pkill -9 -f 'glm53-8bit-test.*--worker' 2>/dev/null || true" 2>/dev/null || true
}

usage() {
  cat <<'EOF'
Usage: ./start.sh {build|sync|start|stop|restart|status|logs}

Environment Variables:
  PEER_HOST / GLM53_REMOTE              Rank 1 SSH alias (default: mac-rank1)
  PEER_ROOT / GLM53_REMOTE_DIR          Rank 1 install dir (default: $HOME/glm53-8bit-metal)
  MODEL_DIR / GLM53_MODEL_DIR           GLM-5.3-MLX-8bit dir on Rank 0 (default: $HOME/models/GLM-5.3-MLX-8bit)
  PEER_MODEL_DIR / GLM53_REMOTE_MODEL_DIR  Model dir on Rank 1 (default: MODEL_DIR)
  MTP_DIR / GLM53_MTP_DIR               Optional 4-bit MTP dir on Rank 0 (empty streams over TB5 RDMA from Rank 1!)
  PEER_MTP_DIR / GLM53_REMOTE_MTP_DIR   Optional 4-bit MTP dir on Rank 1 (default: $HOME/models/GLM-5.3-MTP-MLX)
  HOST / PORT / MAX_CTX / SLOTS         HTTP bind host (0.0.0.0), port (8125), ctx (524288), max slots (16)
  RANK0_IP / RDMA_PORT / RDMA_DEV0..3   TB5 RDMA handshake IP (192.168.0.1), port (52565), HCAs
  GLM53_MTP_K / GLM53_C4_MTP_K          Max MTP speculative depth c1 (4) / c4 (2)
  GLM53_USE_PYTHON_SERVER               Set 1 to fall back to FastAPI server.py instead of native C++20 HTTP server
  GLM53_INT8_NAX / GLM53_R2_NONABS      Hardware INT8 NAX QMM (1) & Non-Absorbed Masked FlashMLA D=256+256 (1)
  GLM53_RDMA_STREAM / GLM53_GPU_RDMA_FUSE Zero-Barrier Ping-Pong RDMA (1) & Zero-Copy GPU-Fused Prefill RDMA (1)
  GLM53_R1_KEEPALIVE                    Rank-1 Bank-0 Resident GPU Keepalive base sweeps (12)
EOF
}

case "${1:-}" in
  build) cmd_build ;;
  sync) cmd_sync ;;
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; sleep 8; cmd_start ;;
  status) url_ready && echo "running at ${URL}" || { echo "stopped"; exit 1; } ;;
  logs) tail -f "$LOG_FILE" "$WORKER_LOG_FILE" ;;
  -h|--help|help) usage ;;
  *) usage >&2; exit 2 ;;
esac

#!/bin/bash
# Start the looped Flash Next server (v0.2 binary: T=2 and MTP on by default).
# Does not touch the root server on port 8887. Does not start if the GPU is busy.
#
# usage: start_looped.sh [--port PORT] [--passes T] [--no-drafts] [--host ADDR]
#                        [--context N] [--session NAME] [--bin PATH]
#                        [--adapter PATH] [--snap PATH]
#
# env overrides: PORT (default 18080), LOOP_PASSES (default 2), NO_DRAFTS=1,
#                HOST (default 0.0.0.0, all interfaces), CONTEXT (default 8192),
#                SESSION (default tf-looped), BIN, ADAPTER, SNAP, LOGDIR.
set -euo pipefail

usage() {
  sed -n '2,14p' "$0" | sed 's/^# \?//'
}

PORT=${PORT:-18080}
PASSES=${LOOP_PASSES:-2}
NO_DRAFTS=${NO_DRAFTS:-0}
HOST=${HOST:-0.0.0.0}
CONTEXT=${CONTEXT:-8192}
SESSION=${SESSION:-tf-looped}
BIN=${BIN:-$HOME/tf-setup/releases/v0.2/tensorfold-native}
ADAPTER=${ADAPTER:-$HOME/models/looped-adapter/ckpt_final.safetensors}
SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/2b170fa6309d5d1ee380b35636075fac7945f286}
LOGDIR=${LOGDIR:-$HOME/tf-setup/logs}

while [ $# -gt 0 ]; do
  case $1 in
    --port) PORT=$2; shift 2 ;;
    --passes) PASSES=$2; shift 2 ;;
    --no-drafts) NO_DRAFTS=1; shift ;;
    --host) HOST=$2; shift 2 ;;
    --context) CONTEXT=$2; shift 2 ;;
    --session) SESSION=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    --adapter) ADAPTER=$2; shift 2 ;;
    --snap) SNAP=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case $PORT in
  *[!0-9]*|'') echo "PORT must be an integer, not: $PORT" >&2; exit 2 ;;
esac
if [ "$PORT" -eq 8887 ]; then
  echo "refusing port 8887: that is the root server; pick another port" >&2
  exit 2
fi
case $PASSES in
  *[!0-9]*|'') echo "LOOP_PASSES must be an integer 1..8, not: $PASSES" >&2; exit 2 ;;
esac
if [ "$PASSES" -lt 1 ] || [ "$PASSES" -gt 8 ]; then
  echo "LOOP_PASSES must be 1..8, not: $PASSES" >&2
  exit 2
fi

for p in "$BIN" "$ADAPTER" "$SNAP"; do
  if [ ! -e "$p" ]; then
    echo "missing: $p" >&2
    exit 2
  fi
done

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' is already running; stop it with: stop_looped.sh --session $SESSION" >&2
  exit 1
fi

if ss -ltn | awk '{print $4}' | grep -E "[:.]$PORT\$" >/dev/null; then
  echo "port $PORT is already in use; pick another with --port, or stop the process that holds it" >&2
  echo "(this script will not free port 8887 or any other server it did not start)" >&2
  ss -ltnp 2>/dev/null | grep -E "[:.]$PORT " || true
  exit 1
fi

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
if [ -z "$(command -v nvidia-smi)" ]; then
  echo "nvidia-smi not found; refusing to start" >&2
  exit 1
fi
if [ -n "$apps" ]; then
  echo "GPU is busy; refusing to start:" >&2
  echo "$apps" >&2
  echo "stop your other job, or run stop_looped.sh if this is a leftover looped server" >&2
  exit 1
fi

mkdir -p "$LOGDIR"
LOG=$LOGDIR/${SESSION}.log
PIDFILE=$LOGDIR/${SESSION}.pid
WRAP=$LOGDIR/${SESSION}.run.sh
URL_HOST=$HOST
if [ "$HOST" = "0.0.0.0" ] || [ "$HOST" = "::" ]; then URL_HOST=127.0.0.1; fi

EXTRA=()
if [ "$NO_DRAFTS" = "1" ]; then EXTRA+=(--no-drafts); fi

# the flags that passed the v0.2 Spark identity run (context 8192, prompt cache off, MTP on unless --no-drafts)
cat > "$WRAP" <<EOS
#!/bin/bash
echo \$\$ > "$PIDFILE"
exec "$BIN" serve "$SNAP" \\
  --name flash-next --host "$HOST" --port $PORT --context $CONTEXT \\
  --temperature 0 --no-thinking --prompt-cache-gib 0 --no-update-check \\
  --loop-adapter "$ADAPTER" --loop-passes $PASSES ${EXTRA[@]+"${EXTRA[@]}"}
EOS
chmod +x "$WRAP"
: > "$LOG"
tmux new-session -d -s "$SESSION" "bash '$WRAP' >> '$LOG' 2>&1"

echo "starting session $SESSION (T=$PASSES, drafts=$([ "$NO_DRAFTS" = 1 ] && echo off || echo on), port $PORT)"
echo "log: $LOG"

for i in $(seq 1 360); do
  if curl -sf -m 2 "http://${URL_HOST}:${PORT}/v1/models" >/dev/null; then
    echo "ready $(date +%T)"
    echo "URL: http://${URL_HOST}:${PORT}/v1"
    [ "$URL_HOST" = 127.0.0.1 ] && echo "LAN: http://$(hostname).local:${PORT}/v1"
    echo "stop with: stop_looped.sh --session $SESSION"
    exit 0
  fi
  if ! tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "server died during startup; last log lines:" >&2
    tail -20 "$LOG" >&2
    rm -f "$PIDFILE"
    exit 1
  fi
  sleep 5
done

echo "timed out waiting for the server; last log lines:" >&2
tail -20 "$LOG" >&2
exit 1

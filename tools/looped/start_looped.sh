#!/bin/bash
# Start the looped Flash Next server (v0.2 binary).
# Defaults: T=1, MTP on, context 262144, thinking on, official Qwen3.8-Flash-Next
# thinking sampling (from generation_config.json / the model card), listen on all
# interfaces, port 18080, tmux session tf-looped.
# Does not touch the root server on port 8887. Does not start if the GPU is busy
# (except that stop_looped.sh must be used first if this session is already up).
#
# usage: start_looped.sh [--port PORT] [--passes T] [--no-drafts] [--host ADDR]
#                        [--context N] [--max-tokens N] [--session NAME]
#                        [--thinking | --no-thinking] [--greedy]
#                        [--temperature T] [--top-p P] [--top-k K] [--min-p P]
#                        [--instruct-sampling SET] [--bin PATH]
#                        [--adapter PATH] [--snap PATH]
#
# --greedy restores the old identity-run behavior: temperature 0, thinking off.
# Without it, thinking-on chats use generation_config.json (temperature 1.0,
# top_p 0.95, top_k 20, min_p 0, presence_penalty 0) unless you pass sampling
# flags. Thinking-off chats use --instruct-sampling card (0.7 / 0.8 / 20 /
# presence_penalty 1.5). The client may override all of these per request.
#
# env: PORT (18080), LOOP_PASSES (1), NO_DRAFTS, HOST (0.0.0.0), CONTEXT (262144),
#      MAX_TOKENS (32768), TEMPERATURE, TOP_P, TOP_K, MIN_P, GREEDY=1,
#      THINKING=0 to disable, INSTRUCT_SAMPLING (card), SESSION, BIN, ADAPTER,
#      SNAP, LOGDIR.
set -euo pipefail

usage() {
  sed -n '2,25p' "$0" | sed 's/^# \?//'
}

PORT=${PORT:-18080}
PASSES=${LOOP_PASSES:-1}
NO_DRAFTS=${NO_DRAFTS:-0}
HOST=${HOST:-0.0.0.0}
CONTEXT=${CONTEXT:-262144}
MAX_TOKENS=${MAX_TOKENS:-32768}
SESSION=${SESSION:-tf-looped}
BIN=${BIN:-$HOME/tf-setup/releases/v0.2/tensorfold-native}
ADAPTER=${ADAPTER:-$HOME/models/looped-adapter/ckpt_final.safetensors}
SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/2b170fa6309d5d1ee380b35636075fac7945f286}
LOGDIR=${LOGDIR:-$HOME/tf-setup/logs}
GREEDY=${GREEDY:-0}
# empty: thinking on (the model's default and the card's recommendation for agents)
if [ "${THINKING-}" = "0" ]; then THINKING=0; else THINKING=${THINKING:-1}; fi
TEMPERATURE=${TEMPERATURE-}
TOP_P=${TOP_P-}
TOP_K=${TOP_K-}
MIN_P=${MIN_P-}
INSTRUCT_SAMPLING=${INSTRUCT_SAMPLING:-card}

while [ $# -gt 0 ]; do
  case $1 in
    --port) PORT=$2; shift 2 ;;
    --passes) PASSES=$2; shift 2 ;;
    --no-drafts) NO_DRAFTS=1; shift ;;
    --host) HOST=$2; shift 2 ;;
    --context) CONTEXT=$2; shift 2 ;;
    --max-tokens) MAX_TOKENS=$2; shift 2 ;;
    --session) SESSION=$2; shift 2 ;;
    --bin) BIN=$2; shift 2 ;;
    --adapter) ADAPTER=$2; shift 2 ;;
    --snap) SNAP=$2; shift 2 ;;
    --greedy) GREEDY=1; shift ;;
    --thinking) THINKING=1; shift ;;
    --no-thinking) THINKING=0; shift ;;
    --temperature) TEMPERATURE=$2; shift 2 ;;
    --top-p) TOP_P=$2; shift 2 ;;
    --top-k) TOP_K=$2; shift 2 ;;
    --min-p) MIN_P=$2; shift 2 ;;
    --instruct-sampling) INSTRUCT_SAMPLING=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ "$GREEDY" = "1" ]; then
  TEMPERATURE=0
  THINKING=0
fi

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
case $CONTEXT in
  *[!0-9]*|'') echo "CONTEXT must be an integer, not: $CONTEXT" >&2; exit 2 ;;
esac
case $MAX_TOKENS in
  *[!0-9]*|'') echo "MAX_TOKENS must be an integer, not: $MAX_TOKENS" >&2; exit 2 ;;
esac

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
if [ "$THINKING" = "1" ]; then EXTRA+=(--thinking); else EXTRA+=(--no-thinking); fi
if [ -n "$TEMPERATURE" ]; then EXTRA+=(--temperature "$TEMPERATURE"); fi
if [ -n "$TOP_P" ]; then EXTRA+=(--top-p "$TOP_P"); fi
if [ -n "$TOP_K" ]; then EXTRA+=(--top-k "$TOP_K"); fi
if [ -n "$MIN_P" ]; then EXTRA+=(--min-p "$MIN_P"); fi
if [ -n "$INSTRUCT_SAMPLING" ]; then EXTRA+=(--instruct-sampling "$INSTRUCT_SAMPLING"); fi

# Coding/agent defaults: official thinking sampling comes from generation_config.json
# unless flags override it; --max-tokens raises the 4096 server default so long
# coding replies can finish; --instruct-sampling card is for thinking-off chats.
cat > "$WRAP" <<EOS
#!/bin/bash
echo \$\$ > "$PIDFILE"
exec "$BIN" serve "$SNAP" \\
  --name flash-next --host "$HOST" --port $PORT --context $CONTEXT --max-tokens $MAX_TOKENS \\
  --prompt-cache-gib 0 --no-update-check \\
  --loop-adapter "$ADAPTER" --loop-passes $PASSES ${EXTRA[@]+"${EXTRA[@]}"}
EOS
chmod +x "$WRAP"
: > "$LOG"
tmux new-session -d -s "$SESSION" "bash '$WRAP' >> '$LOG' 2>&1"

if [ "$GREEDY" = "1" ]; then
  MODE="greedy, thinking off"
elif [ "$THINKING" = "1" ]; then
  MODE="thinking on, card sampling (1.0/0.95/20 unless overridden)"
else
  MODE="thinking off, instruct-sampling ${INSTRUCT_SAMPLING:-none}"
fi
echo "starting session $SESSION (T=$PASSES, drafts=$([ "$NO_DRAFTS" = 1 ] && echo off || echo on), context $CONTEXT, max_tokens $MAX_TOKENS, $MODE, port $PORT)"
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

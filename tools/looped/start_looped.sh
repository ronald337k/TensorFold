#!/bin/bash
# Start the looped Flash Next server.
# Defaults: T=2, MTP on, context 262144, thinking on, official Qwen3.8-Flash-Next
# thinking sampling (from generation_config.json / the model card), prompt cache on,
# --loop-guard and --tool-think-close on, listen on all interfaces, port 18080,
# tmux session tf-looped, binary v0.6-rc (penalties, graphs and keep-late on by default). At T=1 the adapter is not loaded (stock
# model), so --loop-adapter is left off and the stock prompt cache serves. At T>=2
# the prompt cache stays on only if a LOOP_PROMPT_CACHE file sits next to the
# binary (the operator accepted this on 2026-12-03 despite a strict token-identity FAIL
# from chunk-variant T=2 prefill). With an older binary, or without that file,
# the script serves T>=2 with --prompt-cache-gib 0.
# Does not touch the root server on port 8887. Does not start if the GPU is busy
# (except that stop_looped.sh must be used first if this session is already up).
#
# usage: start_looped.sh [--port PORT] [--passes T] [--no-drafts] [--host ADDR]
#                        [--context N] [--max-tokens N] [--session NAME]
#                        [--thinking | --no-thinking] [--greedy]
#                        [--temperature T] [--top-p P] [--top-k K] [--min-p P]
#                        [--instruct-sampling SET] [--bin PATH]
#                        [--adapter PATH] [--snap PATH]
#                        [--prompt-cache-gib N | --no-prompt-cache]
#                        [--no-loop-guard] [--no-tool-think-close]
#                        [--thinking-reserve N] [--api-key-file FILE] [--dry-run]
#
# --greedy restores the old identity-run behavior: temperature 0, thinking off.
# Without it, thinking-on chats use generation_config.json (temperature 1.0,
# top_p 0.95, top_k 20, min_p 0, presence_penalty 0) unless you pass sampling
# flags. Thinking-off chats use --instruct-sampling card (0.7 / 0.8 / 20 /
# presence_penalty 1.5). The client may override all of these per request.
#
# env: PORT (18080), LOOP_PASSES (2), NO_DRAFTS, HOST (0.0.0.0), CONTEXT (262144),
#      MAX_TOKENS (32768), TEMPERATURE, TOP_P, TOP_K, MIN_P, GREEDY=1,
#      THINKING=0 to disable, INSTRUCT_SAMPLING (card), PROMPT_CACHE_GIB (auto:
#      the engine's budget; 0 off), LOOP_GUARD=0, TOOL_THINK_CLOSE=0,
#      THINKING_RESERVE, API_KEY_FILE (default ~/tf-setup/api-key if it exists),
#      SESSION, BIN, ADAPTER, SNAP, LOGDIR. --dry-run (DRY_RUN=1) prints the
#      server command and starts nothing. TF_FLASHNEXT_LOOP_GRAPHS,
#      TF_FLASHNEXT_LOOP_LATE, TF_FLASHNEXT_KEEP_LATE, TF_FLASHNEXT_WINDOW_GRAPH
#      (0 or 1) are written into the server's wrapper when set.
set -euo pipefail

usage() {
  sed -n '2,39p' "$0" | sed 's/^# \?//'
}

PORT=${PORT:-18080}
PASSES=${LOOP_PASSES:-2}
NO_DRAFTS=${NO_DRAFTS:-0}
HOST=${HOST:-0.0.0.0}
CONTEXT=${CONTEXT:-262144}
MAX_TOKENS=${MAX_TOKENS:-32768}
SESSION=${SESSION:-tf-looped}
BIN=${BIN:-$HOME/tf-setup/releases/v0.6-rc/tensorfold-native}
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
PROMPT_CACHE_GIB=${PROMPT_CACHE_GIB:-auto}
LOOP_GUARD=${LOOP_GUARD:-1}
TOOL_THINK_CLOSE=${TOOL_THINK_CLOSE:-1}
THINKING_RESERVE=${THINKING_RESERVE-}
API_KEY_FILE=${API_KEY_FILE-$HOME/tf-setup/api-key}
DRY_RUN=${DRY_RUN:-0}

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
    --prompt-cache-gib) PROMPT_CACHE_GIB=$2; shift 2 ;;
    --no-prompt-cache) PROMPT_CACHE_GIB=0; shift ;;
    --no-loop-guard) LOOP_GUARD=0; shift ;;
    --no-tool-think-close) TOOL_THINK_CLOSE=0; shift ;;
    --thinking-reserve) THINKING_RESERVE=$2; shift 2 ;;
    --api-key-file) API_KEY_FILE=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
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

# T=1 serves the stock model: the adapter is not loaded, so it is not named (the stock prompt cache serves)
NEED_ADAPTER=0
if [ "$PASSES" -ge 2 ]; then NEED_ADAPTER=1; fi
CACHE_NOTE=""
if [ "$NEED_ADAPTER" = 1 ] && [ "$PROMPT_CACHE_GIB" != 0 ] && [ ! -e "$(dirname "$BIN")/LOOP_PROMPT_CACHE" ]; then
  CACHE_NOTE="prompt cache off: $BIN predates the looped prompt cache (v0.4); T=$PASSES serves with --prompt-cache-gib 0"
  PROMPT_CACHE_GIB=0
fi
case $PROMPT_CACHE_GIB in
  auto) ;;
  ''|*[!0-9.]*) echo "PROMPT_CACHE_GIB must be auto or a number of GiB, not: $PROMPT_CACHE_GIB" >&2; exit 2 ;;
esac
if [ -n "$API_KEY_FILE" ] && [ ! -e "$API_KEY_FILE" ]; then API_KEY_FILE=""; fi

for p in "$BIN" "$SNAP" $([ "$NEED_ADAPTER" = 1 ] && echo "$ADAPTER"); do
  [ "$DRY_RUN" = 1 ] && break
  if [ ! -e "$p" ]; then
    echo "missing: $p" >&2
    exit 2
  fi
done

if [ "$DRY_RUN" = 1 ]; then :; elif tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session '$SESSION' is already running; stop it with: stop_looped.sh --session $SESSION" >&2
  exit 1
fi

if [ "$DRY_RUN" = 1 ]; then :; elif ss -ltn | awk '{print $4}' | grep -E "[:.]$PORT\$" >/dev/null; then
  echo "port $PORT is already in use; pick another with --port, or stop the process that holds it" >&2
  echo "(this script will not free port 8887 or any other server it did not start)" >&2
  ss -ltnp 2>/dev/null | grep -E "[:.]$PORT " || true
  exit 1
fi

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
if [ "$DRY_RUN" = 1 ]; then :; elif [ -z "$(command -v nvidia-smi)" ]; then
  echo "nvidia-smi not found; refusing to start" >&2
  exit 1
fi
if [ "$DRY_RUN" != 1 ] && [ -n "$apps" ]; then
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
if [ "$PROMPT_CACHE_GIB" != auto ]; then EXTRA+=(--prompt-cache-gib "$PROMPT_CACHE_GIB"); fi
if [ "$LOOP_GUARD" = 1 ]; then EXTRA+=(--loop-guard); fi
if [ "$TOOL_THINK_CLOSE" = 1 ]; then EXTRA+=(--tool-think-close); fi
if [ -n "$THINKING_RESERVE" ]; then EXTRA+=(--thinking-reserve "$THINKING_RESERVE"); fi
if [ -n "$API_KEY_FILE" ]; then EXTRA+=(--api-key-file "$API_KEY_FILE"); fi
if [ "$NEED_ADAPTER" = 1 ]; then EXTRA+=(--loop-adapter "$ADAPTER" --loop-passes "$PASSES"); fi

if [ "$DRY_RUN" = 1 ]; then
  echo "$BIN serve $SNAP --name flash-next --host $HOST --port $PORT --context $CONTEXT --max-tokens $MAX_TOKENS --no-update-check ${EXTRA[*]-}"
  [ -n "$CACHE_NOTE" ] && echo "$CACHE_NOTE"
  exit 0
fi
# Coding/agent defaults: official thinking sampling comes from generation_config.json
# unless flags override it; --max-tokens raises the 4096 server default so long
# coding replies can finish; --instruct-sampling card is for thinking-off chats.
# engine switches set in this shell are written into the wrapper (tmux does not pass the caller's environment on)
ENV_LINES=""
for v in TF_FLASHNEXT_LOOP_GRAPHS TF_FLASHNEXT_LOOP_LATE TF_FLASHNEXT_KEEP_LATE TF_FLASHNEXT_WINDOW_GRAPH; do
  if [ -n "${!v+x}" ]; then
    case ${!v} in 0|1) ENV_LINES+="export $v=${!v}"$'\n' ;; *) echo "$v must be 0 or 1, not: ${!v}" >&2; exit 2 ;; esac
  fi
done
cat > "$WRAP" <<EOS
#!/bin/bash
echo \$\$ > "$PIDFILE"
${ENV_LINES}exec "$BIN" serve "$SNAP" \\
  --name flash-next --host "$HOST" --port $PORT --context $CONTEXT --max-tokens $MAX_TOKENS \\
  --no-update-check ${EXTRA[@]+"${EXTRA[@]}"}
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
echo "prompt cache: $([ "$PROMPT_CACHE_GIB" = auto ] && echo "on (engine budget)" || { [ "$PROMPT_CACHE_GIB" = 0 ] && echo off || echo "$PROMPT_CACHE_GIB GiB"; }); adapter: $([ "$NEED_ADAPTER" = 1 ] && echo "loaded, T=$PASSES" || echo "not loaded (T=1 is the stock model)"); api key: $([ -n "$API_KEY_FILE" ] && echo "$API_KEY_FILE" || echo none)"
[ -n "$CACHE_NOTE" ] && echo "$CACHE_NOTE"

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

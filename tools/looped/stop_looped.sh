#!/bin/bash
# Stop the looped Flash Next server started by start_looped.sh.
# Kills only that tmux session and its tensorfold process (SIGTERM, then SIGKILL).
# Never touches the root server on port 8887, or any other process.
#
# usage: stop_looped.sh [--session NAME] [--port PORT]
# env: SESSION (default tf-looped), PORT (optional, used to confirm the pid), LOGDIR.
set -euo pipefail

usage() {
  sed -n '2,8p' "$0" | sed 's/^# \?//'
}

SESSION=${SESSION:-tf-looped}
PORT=${PORT:-}
LOGDIR=${LOGDIR:-$HOME/tf-setup/logs}
PIDFILE=$LOGDIR/${SESSION}.pid
PROTECTED=8887

while [ $# -gt 0 ]; do
  case $1 in
    --session) SESSION=$2; PIDFILE=$LOGDIR/${SESSION}.pid; shift 2 ;;
    --port) PORT=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -n "$PORT" ] && [ "$PORT" -eq "$PROTECTED" ]; then
  echo "refusing to target port $PROTECTED" >&2
  exit 2
fi

pid_of() {
  local pid=$1 cmd
  if [ -z "$pid" ] || ! kill -0 "$pid" 2>/dev/null; then
    return 1
  fi
  cmd=$(ps -p "$pid" -o args= 2>/dev/null || true)
  case $cmd in
    *tensorfold-native*) ;;
    *) echo "pid $pid is not tensorfold-native: $cmd" >&2; return 1 ;;
  esac
  case $cmd in
    *"--port $PROTECTED"*|*"--port=$PROTECTED"*)
      echo "refusing to signal pid $pid: it serves port $PROTECTED" >&2
      return 1
      ;;
  esac
  if [ -n "$PORT" ]; then
    case $cmd in
      *"--port $PORT"*|*"--port=$PORT"*) ;;
      *) echo "pid $pid is not the server on port $PORT: $cmd" >&2; return 1 ;;
    esac
  fi
  echo "$pid"
}

PID=""
if [ -f "$PIDFILE" ]; then
  PID=$(pid_of "$(cat "$PIDFILE")" || true)
fi
if [ -z "$PID" ] && [ -n "$PORT" ]; then
  # only processes whose command line names our port, never 8887
  for p in $(pgrep -f "tensorfold-native serve" || true); do
    if got=$(pid_of "$p"); then PID=$got; break; fi
  done
fi

if [ -z "$PID" ] && ! tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "no session '$SESSION' and no matching server process; already stopped"
  rm -f "$PIDFILE"
  exit 0
fi

if [ -n "$PID" ]; then
  echo "sending SIGTERM to pid $PID (session $SESSION)"
  kill -TERM "$PID" 2>/dev/null || true
  for i in $(seq 1 20); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    echo "still running after 20s; sending SIGKILL to pid $PID"
    kill -KILL "$PID" 2>/dev/null || true
    sleep 1
  fi
  if kill -0 "$PID" 2>/dev/null; then
    echo "pid $PID did not exit" >&2
    exit 1
  fi
  echo "process $PID has exited"
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux kill-session -t "$SESSION"
  echo "tmux session $SESSION closed"
fi
rm -f "$PIDFILE"
sleep 3

left=$(pgrep -af "tensorfold-native serve" | grep -v pgrep || true)
if [ -n "$left" ]; then
  echo "other tensorfold-native serve processes still running (left alone):"
  echo "$left"
fi

apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)
if [ -z "$apps" ]; then
  echo "GPU is free (no compute processes)"
else
  echo "our looped server is stopped; other GPU compute processes remain (left alone):"
  echo "$apps"
fi
exit 0

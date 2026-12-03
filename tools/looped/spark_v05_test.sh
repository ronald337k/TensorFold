#!/bin/bash
# v0.5 (T=2 speed) on the DGX Spark: build v0.5-rc, then greedy token identity with the adapter's graphs and pending
# DeltaNet rows on vs off, v0.5 vs v0.4, MTP vs no-draft at T=1 and T=2, two streams at once vs alone, and tok/s and
# MTP acceptance against v0.4. About an hour: build ~10-30 min, then 9 servers at ~5 min each.
# Run on the GPU host only after the operator OKs the GPU and the live server is stopped (~/tf-setup/stop_looped.sh).
# No sudo; never port 8887; the prompt cache is off in every run (identity without chunk variance).
#   usage: spark_v05_test.sh [--skip-build] [--restart-after]
#   --restart-after: start the default server again at the end (~/tf-setup/start_looped.sh, unchanged).
# Needs beside it: client_v05.py, compare_v05.py, looped-adapter-v0.5-rc1.bundle (tag looped-adapter-v0.5-rc1).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HOME/tensorfold-looped
REL=$HOME/tf-setup/releases/v0.5-rc
NEW=$REL/tensorfold-native
OLD=${OLD:-$HOME/tf-setup/releases/v0.4-rc/tensorfold-native}
A=$HOME/models/looped-adapter/ckpt_final.safetensors
SNAP=$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/2b170fa6309d5d1ee380b35636075fac7945f286
OUT=$REL/results-$(date +%Y%m%d-%H%M)
PORT=18081
CTX=${CTX:-65536}
ZIG=${ZIG:-$HOME/.local/zig/zig}
NV=${NV:-/usr/local/cuda/bin/nvcc}
TAG=looped-adapter-v0.5-rc1
SKIP_BUILD=0
RESTART=0
for a in "$@"; do
  case $a in
    --skip-build) SKIP_BUILD=1 ;;
    --restart-after) RESTART=1 ;;
    *) echo "unknown argument: $a"; exit 2 ;;
  esac
done
mkdir -p "$REL" "$OUT"

# ---- the GPU must be free: no compute process, no tensorfold of ours, the port unused ----
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
if [ -n "$apps" ]; then echo "GPU busy, not starting (stop the live server with ~/tf-setup/stop_looped.sh first):"; echo "$apps"; exit 2; fi
if pgrep -u "$USER" -f "tensorfold-native serve" >/dev/null; then echo "a tensorfold-native server of ours is running; stop it first"; exit 2; fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT in use"; exit 2; fi
avail=$(free -g | awk '/^Mem:/{print $7}')
if [ "$avail" -lt 95 ]; then echo "only ${avail} GiB available; the model needs ~80 GiB plus caches"; exit 2; fi
[ -x "$OLD" ] || { echo "missing the v0.4 binary $OLD"; exit 2; }

# ---- build v0.5-rc from the bundle (same commit as the box) ----
if [ "$SKIP_BUILD" = 0 ]; then
  cd "$SRC" || exit 1
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "$SRC has local changes; not checking out"; exit 1; fi
  git fetch -q "$HERE/$TAG.bundle" "refs/tags/$TAG:refs/tags/$TAG" || exit 1
  git checkout -q -B looped-adapter "$TAG" || exit 1
  echo "commit $(git rev-parse HEAD)"
  nice -n 15 "$ZIG" build native -Dsm=121 -Dnvcc="$NV" -j6 > "$OUT/build.log" 2>&1 || { echo "build failed: $OUT/build.log"; tail -30 "$OUT/build.log"; exit 1; }
  cp -p zig-out/native/bin/tensorfold-native "$NEW"
  [ -e "$REL/libtfgrammar.so" ] || cp -p "$HOME/tf-setup/releases/lib/libtfgrammar.so" "$REL/" 2>/dev/null || true
fi
sha256sum "$NEW" "$OLD" | tee "$OUT/binaries.sha256"

# run TAG BIN [ENV=V ...] -- [flags...]: serve, run the client, stop the server (always)
run() {
  local tag=$1 bin=$2; shift 2
  local envs=()
  while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
  [ "${1:-}" = -- ] && shift
  local pair=""
  [ "$tag" = T2-both ] && pair=--pair
  echo "[$tag] start $(date +%T) ${envs[*]-}"
  env ${envs[@]+"${envs[@]}"} "$bin" serve "$SNAP" --name flash-next --host 127.0.0.1 --port $PORT --context $CTX --temperature 0 --no-thinking \
    --prompt-cache-gib 0 --no-update-check "$@" > "$OUT/serve-$tag.log" 2>&1 &
  local sp=$!
  trap "kill $sp 2>/dev/null" EXIT INT TERM
  for i in $(seq 1 360); do
    curl -sf -m 2 localhost:$PORT/v1/models >/dev/null && break
    kill -0 $sp 2>/dev/null || { echo "[$tag] SERVER DIED"; tail -20 "$OUT/serve-$tag.log"; trap - EXIT INT TERM; return 1; }
    sleep 5
  done
  grep -m1 "serving flash-next" "$OUT/serve-$tag.log"
  python3 "$HERE/client_v05.py" $PORT "$tag" "$OUT/$tag.json" $pair
  kill $sp; wait $sp 2>/dev/null
  trap - EXIT INT TERM
  grep -E "graphs: |graphs off" "$OUT/serve-$tag.log" | tail -4
  sleep 10 # the driver hands the memory back before the next server sizes its budget
}

L1=(--loop-adapter "$A" --loop-passes 1)
L2=(--loop-adapter "$A" --loop-passes 2)
# T=1: the stock model (the adapter named, not loaded); v0.5 must equal v0.4
run T1-v04-mtp "$OLD" -- "${L1[@]}"
run T1-mtp     "$NEW" -- "${L1[@]}"
run T1-nodraft "$NEW" -- --no-drafts "${L1[@]}"
# T=2: v0.4, then v0.5 with each switch
run T2-v04-mtp "$OLD" -- "${L2[@]}"
run T2-base    "$NEW" TF_FLASHNEXT_LOOP_GRAPHS=0 TF_FLASHNEXT_LOOP_LATE=0 -- "${L2[@]}"
run T2-graphs  "$NEW" TF_FLASHNEXT_LOOP_GRAPHS=1 TF_FLASHNEXT_LOOP_LATE=0 -- "${L2[@]}"
run T2-late    "$NEW" TF_FLASHNEXT_LOOP_GRAPHS=0 TF_FLASHNEXT_LOOP_LATE=1 -- "${L2[@]}"
run T2-both    "$NEW" -- "${L2[@]}"
run T2-nodraft "$NEW" -- --no-drafts "${L2[@]}"

python3 "$HERE/compare_v05.py" "$OUT" | tee "$OUT/summary.txt"
echo "GPU after: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) compute processes"
if [ "$RESTART" = 1 ]; then
  echo "restarting the default server (~/tf-setup/start_looped.sh)"
  "$HOME/tf-setup/start_looped.sh"
fi
echo "DONE $OUT"

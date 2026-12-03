#!/bin/bash
# v0.4 prompt cache on the DGX Spark: build v0.4-rc, then cold vs warm multi-turn identity, cache hits and TTFT
# at T=1 and T=2, with and without MTP, plus two concurrent conversations at T=2 + MTP.
# Run on the GPU host only when the live server is stopped (the GPU must be free). No sudo; never 8887.
#   usage: spark_cache_test.sh [--skip-build]
# Needs beside it: client_cache.py, compare_cache.py, looped-adapter-v0.4-rc1.bundle (tag looped-adapter-v0.4-rc1).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HOME/tensorfold-looped
REL=$HOME/tf-setup/releases/v0.4-rc
NEW=$REL/tensorfold-native
A=$HOME/models/looped-adapter/ckpt_final.safetensors
SNAP=$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/2b170fa6309d5d1ee380b35636075fac7945f286
OUT=$REL/results-$(date +%Y%m%d-%H%M)
PORT=18081
CTX=${CTX:-65536}
ZIG=${ZIG:-$HOME/.local/zig/zig}
NV=${NV:-/usr/local/cuda/bin/nvcc}
TAG=looped-adapter-v0.4-rc1
mkdir -p "$REL" "$OUT"

# ---- the GPU must be free: no compute process, no tensorfold of ours, the port unused ----
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
if [ -n "$apps" ]; then echo "GPU busy, not starting (stop the live server with stop_looped.sh first):"; echo "$apps"; exit 2; fi
if pgrep -u "$USER" -f "tensorfold-native serve" >/dev/null; then echo "a tensorfold-native server of ours is running; stop it first"; exit 2; fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT in use"; exit 2; fi
avail=$(free -g | awk '/^Mem:/{print $7}')
if [ "$avail" -lt 95 ]; then echo "only ${avail} GiB available; the model needs ~80 GiB plus caches"; exit 2; fi

# ---- build v0.4-rc from the bundle (same commit as the box) ----
if [ "${1:-}" != "--skip-build" ]; then
  cd "$SRC" || exit 1
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "$SRC has local changes; not checking out"; exit 1; fi
  git fetch -q "$HERE/$TAG.bundle" "refs/tags/$TAG:refs/tags/$TAG" || exit 1
  git checkout -q -B looped-adapter "$TAG" || exit 1
  echo "commit $(git rev-parse HEAD)"
  nice -n 15 "$ZIG" build native -Dsm=121 -Dnvcc="$NV" -j6 > "$OUT/build.log" 2>&1 || { echo "build failed: $OUT/build.log"; tail -30 "$OUT/build.log"; exit 1; }
  cp -p zig-out/native/bin/tensorfold-native "$NEW"
  # the grammar library beside it, as the v0.2 release has it
  mkdir -p "$REL/../lib"
  [ -e "$REL/libtfgrammar.so" ] || cp -p "$HOME/tf-setup/releases/lib/libtfgrammar.so" "$REL/" 2>/dev/null || true
fi
sha256sum "$NEW" | tee "$OUT/binaries.sha256"

# run TAG CACHE_GIB [flags...]: serve, run the client, stop the server (always)
run() {
  local tag=$1 gib=$2; shift 2
  local pair=""
  [ "$tag" = T2-mtp-warm ] && pair=--pair
  echo "[$tag] start $(date +%T)"
  "$NEW" serve "$SNAP" --name flash-next --host 127.0.0.1 --port $PORT --context $CTX --temperature 0 --no-thinking \
    --prompt-cache-gib "$gib" --no-update-check "$@" > "$OUT/serve-$tag.log" 2>&1 &
  local sp=$!
  trap "kill $sp 2>/dev/null" EXIT INT TERM
  for i in $(seq 1 360); do
    curl -sf -m 2 localhost:$PORT/v1/models >/dev/null && break
    kill -0 $sp 2>/dev/null || { echo "[$tag] SERVER DIED"; tail -20 "$OUT/serve-$tag.log"; trap - EXIT INT TERM; return 1; }
    sleep 5
  done
  grep -m1 "serving flash-next" "$OUT/serve-$tag.log"
  python3 "$HERE/client_cache.py" $PORT "$tag" "$OUT/$tag.json" $pair
  kill $sp; wait $sp 2>/dev/null
  trap - EXIT INT TERM
  sleep 10 # the driver hands the memory back before the next server sizes its budget
}

# T=1: named but not loaded (stock model; the prompt cache is the stock path, which v0.2 refused with the flag)
run T1-nodraft-cold 0 --no-drafts --loop-adapter "$A" --loop-passes 1
run T1-nodraft-warm 8 --no-drafts --loop-adapter "$A" --loop-passes 1
run T1-mtp-cold     0 --loop-adapter "$A" --loop-passes 1
run T1-mtp-warm     8 --loop-adapter "$A" --loop-passes 1
# T=2: the extra passes' slots ride in each prompt state
run T2-nodraft-cold 0 --no-drafts --loop-adapter "$A" --loop-passes 2
run T2-nodraft-warm 8 --no-drafts --loop-adapter "$A" --loop-passes 2
run T2-mtp-cold     0 --loop-adapter "$A" --loop-passes 2
run T2-mtp-warm     8 --loop-adapter "$A" --loop-passes 2

python3 "$HERE/compare_cache.py" "$OUT" | tee "$OUT/summary.txt"
if grep -q "RESULT PASS" "$OUT/summary.txt"; then touch "$REL/LOOP_PROMPT_CACHE"; echo "marked $REL/LOOP_PROMPT_CACHE (start_looped.sh --bin $NEW keeps the cache at T>=2)"; fi
echo "GPU after: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) compute processes"
echo "DONE $OUT"

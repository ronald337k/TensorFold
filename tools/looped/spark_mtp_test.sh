#!/bin/bash
# Looped adapter + MTP on the DGX Spark: build v0.2, then identity, speed and draft acceptance.
# Run on the GPU host only when the GPU is free. No sudo; never touches port 8887.
#   usage: spark_mtp_test.sh [--skip-build]
# Needs beside it: client_mtp.py, compare_mtp.py, looped-adapter-v0.2.bundle (tag looped-adapter-v0.2).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$HOME/tensorfold-looped
STOCK=$HOME/tensorfold-stock/zig-out/native/bin/tensorfold-native
REL=$HOME/tf-setup/releases/v0.2
NEW=$REL/tensorfold-native
A=$HOME/models/looped-adapter/ckpt_final.safetensors
SNAP=$HOME/.cache/huggingface/hub/models--TensorFold--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/2b170fa6309d5d1ee380b35636075fac7945f286
OUT=$REL/results-$(date +%Y%m%d-%H%M)
PORT=18080
ZIG=${ZIG:-$HOME/.local/zig/zig}
NV=${NV:-/usr/local/cuda/bin/nvcc}
mkdir -p "$REL" "$OUT"

# ---- the GPU must be free: no other compute process, no tensorfold of ours, the port unused ----
apps=$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null)
if [ -n "$apps" ]; then echo "GPU busy, not starting:"; echo "$apps"; exit 2; fi
if pgrep -u "$USER" -f tensorfold-native >/dev/null; then echo "a tensorfold-native of ours is running; stop it first"; exit 2; fi
if ss -ltn | grep -q ":$PORT "; then echo "port $PORT in use"; exit 2; fi
avail=$(free -g | awk '/^Mem:/{print $7}')
if [ "$avail" -lt 95 ]; then echo "only ${avail} GiB available; the model needs ~80 GiB plus caches"; exit 2; fi

# ---- build v0.2 from the bundle (same commit hash as the box) ----
if [ "${1:-}" != "--skip-build" ]; then
  cd "$SRC" || exit 1
  git fetch -q "$HERE/looped-adapter-v0.2.bundle" "refs/tags/looped-adapter-v0.2:refs/tags/looped-adapter-v0.2" || exit 1
  if [ -n "$(git status --porcelain --untracked-files=no)" ]; then echo "$SRC has local changes; not checking out"; exit 1; fi
  git checkout -q -B looped-adapter looped-adapter-v0.2 || exit 1
  echo "commit $(git rev-parse HEAD)"
  nice -n 15 "$ZIG" build native -Dsm=121 -Dnvcc="$NV" -j6 > "$OUT/build.log" 2>&1 || { echo "build failed: $OUT/build.log"; tail -30 "$OUT/build.log"; exit 1; }
  cp -p zig-out/native/bin/tensorfold-native "$NEW"
fi
sha256sum "$NEW" "$STOCK" | tee "$OUT/binaries.sha256"

# run TAG BIN [flags...]: serve, run the client, stop the server (always)
run() {
  local tag=$1 bin=$2; shift 2
  echo "[$tag] start $(date +%T)"
  "$bin" serve "$SNAP" --name flash-next --host 127.0.0.1 --port $PORT --context 8192 --temperature 0 --no-thinking \
    --prompt-cache-gib 0 --no-update-check "$@" > "$OUT/serve-$tag.log" 2>&1 &
  local sp=$!
  trap "kill $sp 2>/dev/null" EXIT INT TERM
  for i in $(seq 1 360); do
    curl -sf -m 2 localhost:$PORT/v1/models >/dev/null && break
    kill -0 $sp 2>/dev/null || { echo "[$tag] SERVER DIED"; tail -20 "$OUT/serve-$tag.log"; trap - EXIT INT TERM; return 1; }
    sleep 5
  done
  python3 "$HERE/client_mtp.py" $PORT "$tag" "$OUT/$tag.json"
  kill $sp; wait $sp 2>/dev/null
  trap - EXIT INT TERM
  sleep 10 # the driver hands the memory back before the next server sizes its budget
}

run stock-nodraft  "$STOCK" --no-drafts
run stock-mtp      "$STOCK"
run v02-nodraft    "$NEW" --no-drafts
run v02-mtp        "$NEW"
run v02-T1-nodraft "$NEW" --no-drafts --loop-adapter "$A" --loop-passes 1
run v02-T1-mtp     "$NEW" --loop-adapter "$A" --loop-passes 1
run v02-T2-nodraft "$NEW" --no-drafts --loop-adapter "$A" --loop-passes 2
run v02-T2-mtp     "$NEW" --loop-adapter "$A" --loop-passes 2
run v02-T3-nodraft "$NEW" --no-drafts --loop-adapter "$A" --loop-passes 3
run v02-T3-mtp     "$NEW" --loop-adapter "$A" --loop-passes 3

python3 "$HERE/compare_mtp.py" "$OUT" | tee "$OUT/summary.txt"
echo "GPU after: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) compute processes"
echo "DONE $OUT"

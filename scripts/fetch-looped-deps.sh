#!/usr/bin/env bash
# Download the Hugging Face revisions pinned for the looped-adapter fork
# and verify SHA-256 of the key files listed in docs/looped-deps.sha256.
#
# Usage:
#   scripts/fetch-looped-deps.sh
#   scripts/fetch-looped-deps.sh --adapter-only
#   scripts/fetch-looped-deps.sh --base-only
#   scripts/fetch-looped-deps.sh --dest DIR
#
# Requires `hf` (huggingface_hub) or `huggingface-cli`. Does not write to git.
set -euo pipefail

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \?//'
}

here() {
  local src=${BASH_SOURCE[0]}
  cd "$(dirname "$src")"
  pwd
}

SCRIPT_DIR=$(here)
# When this file lives in a TensorFold checkout: repo/scripts/fetch-looped-deps.sh
# When it lives in the docs-draft staging dir: docs-draft/scripts/...
if [ -f "$SCRIPT_DIR/../docs/looped-deps.pins" ]; then
  ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
elif [ -f "$SCRIPT_DIR/../../docs/looped-deps.pins" ]; then
  ROOT=$(cd "$SCRIPT_DIR/../.." && pwd)
else
  echo "cannot find docs/looped-deps.pins next to this script" >&2
  exit 2
fi

PINS=$ROOT/docs/looped-deps.pins
SUMS=$ROOT/docs/looped-deps.sha256
DEST=${LOOPED_DEPS_DIR:-$ROOT/models}
ADAPTER_ONLY=0
BASE_ONLY=0

while [ $# -gt 0 ]; do
  case $1 in
    --adapter-only) ADAPTER_ONLY=1; shift ;;
    --base-only) BASE_ONLY=1; shift ;;
    --dest) DEST=$2; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done
if [ "$ADAPTER_ONLY" = 1 ] && [ "$BASE_ONLY" = 1 ]; then
  echo "choose at most one of --adapter-only and --base-only" >&2
  exit 2
fi

hf_download() {
  local repo=$1 rev=$2 dest=$3
  shift 3
  if command -v hf >/dev/null 2>&1; then
    hf download "$repo" --revision "$rev" --local-dir "$dest" "$@"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$repo" --revision "$rev" --local-dir "$dest" "$@"
  else
    echo "need the Hugging Face CLI: pip install -U 'huggingface_hub[cli]'" >&2
    echo "then retry (hf download … or huggingface-cli download …)" >&2
    exit 2
  fi
}

pin_field() {
  local kind=$1 field=$2
  awk -v k="$kind" -v f="$field" '
    $1 == k && $1 !~ /^#/ {
      if (f == "repo") print $2
      else if (f == "rev") print $3
      else if (f == "license") print $4
    }
  ' "$PINS"
}

ADAPTER_REPO=$(pin_field adapter repo)
ADAPTER_REV=$(pin_field adapter rev)
BASE_REPO=$(pin_field base repo)
BASE_REV=$(pin_field base rev)
if [ -z "$ADAPTER_REPO" ] || [ -z "$ADAPTER_REV" ] || [ -z "$BASE_REPO" ] || [ -z "$BASE_REV" ]; then
  echo "failed to parse $PINS" >&2
  exit 2
fi

# Hard pins also appear here so a drifted script is obvious to fork-release.sh.
# Keep these identical to docs/looped-deps.pins.
EXPECTED_ADAPTER_REPO=alesha-pro/Looped-Qwen3.8-Flash-Next
EXPECTED_ADAPTER_REV=6dd1db3e9e66ae80e29cfc816f604cc0960e0cec
EXPECTED_BASE_REPO=TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP
EXPECTED_BASE_REV=2b170fa6309d5d1ee380b35636075fac7945f286
if [ "$ADAPTER_REPO" != "$EXPECTED_ADAPTER_REPO" ] || [ "$ADAPTER_REV" != "$EXPECTED_ADAPTER_REV" ] \
   || [ "$BASE_REPO" != "$EXPECTED_BASE_REPO" ] || [ "$BASE_REV" != "$EXPECTED_BASE_REV" ]; then
  echo "docs/looped-deps.pins does not match the pins embedded in $0" >&2
  echo "  pins adapter $ADAPTER_REPO @$ADAPTER_REV" >&2
  echo "  script adapter $EXPECTED_ADAPTER_REPO @$EXPECTED_ADAPTER_REV" >&2
  echo "  pins base $BASE_REPO @$BASE_REV" >&2
  echo "  script base $EXPECTED_BASE_REPO @$EXPECTED_BASE_REV" >&2
  exit 2
fi

verify_sums() {
  local prefix=$1 dir=$2
  local tmp
  tmp=$(mktemp)
  awk -v p="$prefix/" '
    $0 !~ /^#/ && $0 != "" && $2 ~ "^" p {
      rel = $2
      sub("^" p, "", rel)
      print $1 "  " rel
    }
  ' "$SUMS" > "$tmp"
  if [ ! -s "$tmp" ]; then
    echo "no checksums for prefix $prefix in $SUMS" >&2
    rm -f "$tmp"
    exit 2
  fi
  (cd "$dir" && sha256sum -c "$tmp")
  rm -f "$tmp"
}

mkdir -p "$DEST"
echo "pins file: $PINS"
echo "checksums: $SUMS"
echo "destination: $DEST"

if [ "$BASE_ONLY" != 1 ]; then
  ADAPTER_DIR=$DEST/looped-adapter
  echo "fetching $ADAPTER_REPO @$ADAPTER_REV -> $ADAPTER_DIR"
  mkdir -p "$ADAPTER_DIR"
  hf_download "$ADAPTER_REPO" "$ADAPTER_REV" "$ADAPTER_DIR" ckpt_final.safetensors ckpt_final.json
  verify_sums adapter "$ADAPTER_DIR"
fi

if [ "$ADAPTER_ONLY" != 1 ]; then
  BASE_DIR=$DEST/Qwen3.8-Flash-Next-MLX-4bit-MTP
  echo "fetching $BASE_REPO @$BASE_REV -> $BASE_DIR"
  echo "(this is about 113 GB of weight shards plus tokenizer files)"
  mkdir -p "$BASE_DIR"
  hf_download "$BASE_REPO" "$BASE_REV" "$BASE_DIR"
  verify_sums base "$BASE_DIR"
fi

echo "ok: pinned revisions downloaded and key-file checksums matched"

#!/bin/sh
# Imajev 4B: an open, image-capable decision model that runs on this Mac.
#
#   scripts/imajev.sh install   download pinned code and weights (about 10 GB)
#   scripts/imajev.sh serve     serve it on 127.0.0.1:8766 (the brain does this itself)
#
# Apple silicon only (MLX). Everything goes to FREEFALL_IMAJEV_HOME, by default
# ~/Library/Application Support/Freefall/imajev. Set `decider = "imajev"` in
# ~/.config/freefall/config.toml, or pick it in the app, to use it.
# Code: github.com/mohit67890/imajev (Apache-2.0). Base model: Qwen3.5-4B.
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${FREEFALL_IMAJEV_HOME:-$HOME/Library/Application Support/Freefall/imajev}"
CODE_REPO=https://github.com/mohit67890/imajev
CODE_REV=318e8dad55c12a1c6faddbec5f30489d2ee529ff
ADAPTER_REPO=mohit67890/imajev-4b
ADAPTER_REV=27d4e54fc11efeea2ea4d10e910643440d2333b5
CONSTRAINTS="$ROOT/scripts/imajev-constraints.txt"
PORT=8766

fail() { printf 'error: %s\n' "$1" >&2; exit 1; }

install() {
  [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ] || fail "Imajev needs an Apple silicon Mac."
  command -v git >/dev/null 2>&1 || fail "git is missing"
  UV="$(command -v uv || true)"
  [ -n "$UV" ] || fail "uv is missing: https://docs.astral.sh/uv/"

  mkdir -p "$DEST/code"
  cd "$DEST/code"
  [ -d .git ] || { git init --quiet; git remote add origin "$CODE_REPO"; }
  git fetch --quiet --depth 1 origin "$CODE_REV"
  git checkout --quiet --detach "$CODE_REV"
  echo "==> code at $(git rev-parse --short HEAD)"

  [ -x "$DEST/venv/bin/python" ] || "$UV" venv --quiet --python 3.12 "$DEST/venv"
  if [ -f "$CONSTRAINTS" ]; then
    "$UV" pip install --quiet --python "$DEST/venv/bin/python" -c "$CONSTRAINTS" -e ".[serve,mlx]"
  else
    "$UV" pip install --quiet --python "$DEST/venv/bin/python" -e ".[serve,mlx]"
  fi
  echo "==> dependencies installed"

  echo "==> base model (Qwen3.5-4B, pinned by the Imajev repo)"
  "$DEST/venv/bin/python" scripts/download_model.py --model 4b
  echo "==> Imajev adapter"
  "$DEST/venv/bin/python" -c 'import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir="adapters/imajev-4b",
                  ignore_patterns=["assets/*"])' "$ADAPTER_REPO" "$ADAPTER_REV"
  # Check every downloaded file the publisher listed a hash for.
  (
    cd adapters/imajev-4b
    [ -f SHA256SUMS ] || fail "SHA256SUMS is missing from the adapter download"
    while read -r sum file; do
      file="${file#\*}"
      [ -f "$file" ] || continue
      [ "$(shasum -a 256 "$file" | cut -d' ' -f1)" = "$sum" ] || fail "hash mismatch: $file"
    done < SHA256SUMS
  )
  echo "==> hashes match. Installed in $DEST"
}

# serve [--parent PID]: with a parent, stop when that process is gone.
serve() {
  [ -x "$DEST/venv/bin/python" ] && [ -f "$DEST/code/artifacts/model-qwen4b.json" ] \
    || fail "Imajev is not installed: run scripts/imajev.sh install"
  PARENT=""
  [ "${1:-}" = "--parent" ] && PARENT="${2:-}"
  cd "$DEST/code"
  # Weights are on disk: never reach for the network while serving.
  export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
  set -- "$DEST/venv/bin/python" scripts/playground/server.py --backend mlx \
    --model-bundle artifacts/model-qwen4b.json \
    --adapter adapters/imajev-4b/mlx \
    --calibration adapters/imajev-4b/calibration.json \
    --model-name imajev-4b --host 127.0.0.1 --port "$PORT"
  [ -n "$PARENT" ] || exec "$@"
  "$@" &
  SERVER=$!
  trap 'kill "$SERVER" 2>/dev/null || true' EXIT INT TERM
  while kill -0 "$PARENT" 2>/dev/null && kill -0 "$SERVER" 2>/dev/null; do sleep 1; done
}

case "${1:-}" in
  install) install ;;
  serve) shift; serve "$@" ;;
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac

#!/bin/bash
# Downloads every Python package the exhibit PC needs (Windows, Python 3.11, CUDA torch) into a
# folder, so kurulum/install.ps1 can install without internet. About 3.5 GB.
#
#   scripts/paket_indir.sh /Volumes/USB/YapayZekaAynasi/paketler
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:?Kullanim: scripts/paket_indir.sh <klasor>}"
PY="$ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
mkdir -p "$DEST"

# The CUDA index is an extra source: torch/torchvision resolve to the +cu128 builds there.
"$PY" -m pip download -r "$ROOT/requirements.txt" pip \
  --dest "$DEST" \
  --platform win_amd64 --python-version 3.11 --implementation cp --only-binary=:all: \
  --extra-index-url https://download.pytorch.org/whl/cu128

ls "$DEST"/torch-*cu128*.whl >/dev/null 2>&1 || { echo "UYARI: CUDA'li torch indirilemedi."; exit 1; }
du -sh "$DEST"

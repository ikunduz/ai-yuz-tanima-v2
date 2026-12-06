#!/bin/bash
# Copies only what the exhibit PC needs onto a USB stick, laid out for kurulum/usb-kok/*.bat.
# exFAT/FAT32 cannot hold symlinks, so the Hugging Face cache is copied as real files.
#
#   scripts/usb_hazirla.sh /Volumes/USB
#
# Result: /Volumes/USB/YapayZekaAynasi/{1_KUR.bat, 2_TANI.bat, 3_KALDIR.bat, 4_GUNCELLE.bat,
#         OKU_BENI.txt, uygulama/, python/, chrome/, rustdesk/, paketler/, rapor/}
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:?Kullanim: scripts/usb_hazirla.sh /Volumes/USB}"
[ -d "$TARGET" ] || { echo "Klasor yok: $TARGET"; exit 1; }
DEST="$TARGET/YapayZekaAynasi"
APP="$DEST/uygulama"

missing=0
for f in models/face_landmarker.task models/pose_landmarker_full.task models/emotiefflib/enet_b2_7.onnx; do
  [ -f "$ROOT/$f" ] || { echo "Eksik model: $f"; missing=1; }
done
ls "$ROOT"/models/mivolo_v2/models--iitolstykh--mivolo_v2/snapshots/*/model.safetensors >/dev/null 2>&1 \
  || { echo "Eksik model: models/mivolo_v2 (yas)"; missing=1; }
[ "$missing" = 0 ] || exit 1

mkdir -p "$APP/models" "$DEST/rapor" "$DEST/python" "$DEST/chrome" "$DEST/rustdesk" "$DEST/paketler"
EXCLUDES=(--exclude '__pycache__' --exclude '*.pyc' --exclude '.DS_Store')

for dir in src web config assets kurulum; do
  echo "  $dir/"
  rsync -rt --delete "${EXCLUDES[@]}" "$ROOT/$dir/" "$APP/$dir/"
done
cp "$ROOT/requirements.txt" "$APP/requirements.txt"

echo "  models/"
cp "$ROOT/models/face_landmarker.task" "$ROOT/models/pose_landmarker_full.task" "$APP/models/"
rsync -rt --delete "${EXCLUDES[@]}" "$ROOT/models/emotiefflib/" "$APP/models/emotiefflib/"
# -L: snapshot symlinks become real files; blobs/ and lock files are not needed then.
rsync -rtL --delete "${EXCLUDES[@]}" --exclude 'blobs/' --exclude '.locks/' \
  "$ROOT/models/mivolo_v2/" "$APP/models/mivolo_v2/"

echo "  kok dosyalari"
cp "$ROOT"/kurulum/usb-kok/* "$DEST/"

du -sh "$APP" | awk '{print "Uygulama: " $1}'
echo "Hazir: $DEST"
[ -n "$(ls "$DEST/rustdesk" 2>/dev/null)" ] || echo "Not: uzak bakim icin RustDesk kurulum dosyasini $DEST/rustdesk/ icine koyun."
[ -n "$(ls "$DEST/paketler" 2>/dev/null)" ] || echo "Not: ag indirmeyi engellerse: scripts/paket_indir.sh \"$DEST/paketler\""

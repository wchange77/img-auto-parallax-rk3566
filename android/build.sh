#!/usr/bin/env bash
# Build the on-board viewer APK with the plain SDK tools (no Gradle, no AndroidX).
#   ./android/build.sh          -> android/build/parallax-viewer.apk
set -euo pipefail
SDK="${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}"
PLATFORM="$SDK/platforms/android-34/android.jar"
BT="$SDK/build-tools/37.0.0"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/build"
KS="$HERE/debug.keystore"   # kept across builds so `adb install -r` updates in place

rm -rf "$OUT"; mkdir -p "$OUT/classes" "$OUT/dex" "$OUT/assets"

# the gallery ships inside the APK, so the app needs no server / no adb reverse
rsync -a --delete --exclude README.md "$HERE/../gallery/" "$OUT/assets/gallery/"

"$BT/aapt2" link -o "$OUT/base.apk" -I "$PLATFORM" --manifest "$HERE/AndroidManifest.xml" -A "$OUT/assets" || true

javac --release 11 -nowarn -classpath "$PLATFORM" -d "$OUT/classes" \
  "$HERE/src/com/wchange/parallax/MainActivity.java"

set -- $(find "$OUT/classes" -name '*.class')
"$BT/d8" --min-api 30 --lib "$PLATFORM" --output "$OUT/dex" "$@"

cp "$OUT/base.apk" "$OUT/unsigned.apk"
(cd "$OUT/dex" && zip -q "$OUT/unsigned.apk" classes.dex)

"$BT/zipalign" -f -p 4 "$OUT/unsigned.apk" "$OUT/aligned.apk"

if [ ! -f "$KS" ]; then
  keytool -genkeypair -keystore "$KS" -storepass android -keypass android \
    -alias androiddebugkey -keyalg RSA -keysize 2048 -validity 10000 \
    -dname "CN=Android Debug,O=Android,C=US" >/dev/null 2>&1
fi

"$BT/apksigner" sign --ks "$KS" --ks-pass pass:android --key-pass pass:android \
  --out "$OUT/parallax-viewer.apk" "$OUT/aligned.apk"

echo "built: $OUT/parallax-viewer.apk ($(du -k "$OUT/parallax-viewer.apk" | cut -f1) KB)"

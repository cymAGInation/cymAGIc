#!/bin/bash
# Builds Cymagic.app. SwiftPM makes the binary; this wraps it in a bundle so the
# camera TCC prompt has an Info.plist and a stable signed identity to attach to.
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${1:-debug}"
swift build -c "$CONFIG"
BIN="$(swift build -c "$CONFIG" --show-bin-path)"

APP="build/Cymagic.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN/Cymagic" "$APP/Contents/MacOS/Cymagic"
cp Resources/Info.plist "$APP/Contents/Info.plist"

codesign --force --sign - "$APP"

echo "built $APP"

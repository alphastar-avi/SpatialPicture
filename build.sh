#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [[ -z "${DEVELOPER_DIR:-}" ]]; then
  selected="$(xcode-select -p 2>/dev/null || true)"
  if [[ "$selected" == *".app/Contents/Developer" ]]; then
    export DEVELOPER_DIR="$selected"
  elif [[ -d "/Applications/Xcode.app/Contents/Developer" ]]; then
    export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
  else
    echo "ERROR: Full Xcode with the macOS 27 SDK is required." >&2
    exit 1
  fi
fi

app="$PWD/build/SpatialPicture.app"
tmp="$PWD/build/obj"
rm -rf "$app" "$tmp"
mkdir -p "$tmp" "$app/Contents/MacOS"

echo "Using DEVELOPER_DIR=$DEVELOPER_DIR"
echo "Compiling GaussianRenderer.mm..."
xcrun clang++ -O2 -std=c++17 -target arm64-apple-macos27.0 -fobjc-arc \
  -c Sources/GaussianRenderer.mm -o "$tmp/GaussianRenderer.o"

echo "Compiling SpatialPicture..."
xcrun swiftc -O -parse-as-library -target arm64-apple-macos27.0 \
  -I Stubs -L Stubs -lAlchemistBase \
  -framework IOKit -framework CoreMotion \
  -import-objc-header Sources/GaussianRenderer.h \
  "$tmp/GaussianRenderer.o" -lc++ \
  Sources/SpatialPipeline.swift \
  Sources/MotionSensor.swift \
  Sources/WallpaperHost.swift \
  Sources/SpatialPictureApp.swift \
  -o "$app/Contents/MacOS/SpatialPicture"

version="${SPATIAL_VERSION:-0.3.0}"
build_number="${SPATIAL_BUILD:-1}"

cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleIdentifier</key><string>local.spatialpicture</string>
  <key>CFBundleName</key><string>SpatialPicture</string>
  <key>CFBundleExecutable</key><string>SpatialPicture</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>$version</string>
  <key>CFBundleVersion</key><string>$build_number</string>
  <key>LSMinimumSystemVersion</key><string>27.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSMotionUsageDescription</key><string>Use AirPods head motion to drive live 3D depth parallax on the preview and desktop wallpaper.</string>
</dict></plist>
PLIST

codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
rm -rf "$tmp"
echo "Built: $app"

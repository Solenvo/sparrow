#!/usr/bin/env bash
# Produce a hardware build without signing credentials. Installation requires signing.
set -euo pipefail
cd "$(dirname "$0")/.."
bash tools/prepare.sh
output="${RUNNER_TEMP:-$PWD/DerivedData}/Sparrow-iOS"
xcodebuild -project SparrowField.xcodeproj -scheme SparrowField -configuration Release \
    -destination 'generic/platform=iOS' -derivedDataPath "$output" CODE_SIGNING_ALLOWED=NO -quiet build
xcodebuild -project SparrowField.xcodeproj -scheme SparrowPhoto -configuration Release \
    -destination 'generic/platform=iOS' -derivedDataPath "$output" CODE_SIGNING_ALLOWED=NO -quiet build
test -d "$output/Build/Products/Release-iphoneos/SparrowPhoto.app/Objects640.mlmodelc"
app="$output/Build/Products/Release-iphoneos/SparrowField.app"
for file in Models/*.mlpackage; do
    test -d "$app/$(basename "$file" .mlpackage).mlmodelc"
done
test -f "$app/scene_skate_raw.jpg"
test -x "$app/SparrowField"
mkdir -p "$output/Payload"
ditto "$app" "$output/Payload/SparrowField.app"
# Extended attributes in AppleDouble files can invalidate downstream signatures.
ditto -c -k --norsrc --noextattr --keepParent "$output/Payload" "$output/SparrowField-unsigned.ipa"
(cd "$output" && shasum -a 256 SparrowField-unsigned.ipa > SHA256SUMS.txt)

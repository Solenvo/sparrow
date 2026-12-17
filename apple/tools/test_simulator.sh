#!/usr/bin/env bash
# Exercise the packaged app, models, sample image, UI and exported report together.
# Only launch in an iPhone Simulator. Its timings have no hardware significance.
set -euo pipefail
cd "$(dirname "$0")/.."
dest="${RUNNER_TEMP:-$PWD/DerivedData}/Sparrow-Simulator"
device=$(xcrun simctl list devices available -j | python3 -c '
import json, sys
devices = json.load(sys.stdin)["devices"]
phones = [phone for runtime, entries in devices.items() if "iOS-" in runtime
          for phone in entries if phone["name"].startswith("iPhone")]
print(next((p for p in phones if p["state"] == "Booted"), phones[0])["udid"])
')
xcodebuild -project SparrowField.xcodeproj -scheme SparrowField -configuration Release \
    -destination "id=$device" -derivedDataPath "$dest" -quiet build
# Release the hosted runner's memory before the full sports evaluation.
if [[ "${GITHUB_ACTIONS:-}" == true ]]; then
    trap 'xcrun simctl shutdown "$device" || true' EXIT
fi
xcrun simctl bootstatus "$device" -b
xcrun simctl install "$device" "$dest/Build/Products/Release-iphonesimulator/SparrowField.app"
bundle=com.solenvo.sparrow.field
xcrun simctl launch "$device" "$bundle" --sample
container=$(xcrun simctl get_app_container "$device" "$bundle" data)
for iteration in {1..120}; do
    report=$(find "$container/tmp" -name 'Sparrow-Refined512-*.json' -print -quit)
    if [[ -n "$report" ]]; then
        python3 - "$report" <<'PY'
import json
import sys
with open(sys.argv[1]) as source:
    report = json.load(source)
assert report["timing"]["frames"] == 100
assert report["warmupFrames"] == 10
assert report["timing"]["totalMS"]["p95"] >= report["timing"]["totalMS"]["p50"] > 0
assert report["sourceWidth"] == 1280 and report["sourceHeight"] == 715
assert report["settings"]["camera"] is False
assert report["lastFramePeople"] >= 1
print("The offline run completed and exported a 100-frame report.")
PY
        sleep 1
        xcrun simctl io "$device" screenshot "$dest/preview.png"
        # Successful inference does not guarantee that the viewfinder is visible.
        python3 - "$dest/preview.png" <<'PYTEST'
import sys
import numpy as np
from PIL import Image

image = Image.open(sys.argv[1]).convert("RGB")
if image.width < image.height:
    # simctl may capture in the hardware orientation. The app uses landscape right.
    image = image.transpose(Image.Transpose.ROTATE_90)
    image.save(sys.argv[1])
w, h = image.size
viewfinder = np.asarray(image)[h // 4:3 * h // 4, w // 6:w // 2]
color = np.ptp(viewfinder, axis=2)
assert (color > 15).mean() > 0.1, "The sample photograph is missing from the viewfinder"
PYTEST
        exit 0
    fi
    sleep 1
done
xcrun simctl io "$device" screenshot "$dest/preview.png"
echo "The sample run did not finish in two minutes." >&2
exit 1

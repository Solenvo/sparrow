#!/usr/bin/env bash
# Use the public COCO 2017 archives on a clean macOS runner.
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
base=https://s3.amazonaws.com/images.cocodataset.org
curl -fsSL --retry 3 "$base/annotations/annotations_trainval2017.zip" -o "$work/annotations.zip"
curl -fsSL --retry 3 "$base/zips/val2017.zip" -o "$work/val2017.zip"
unzip -q "$work/annotations.zip" annotations/instances_val2017.json -d "$work"
(
    cd "$work"
    echo 'e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f  annotations/instances_val2017.json' | shasum -a 256 -c -
)
unzip -q "$work/val2017.zip" 'val2017/*.jpg' -d "$work"
python apple/tools/evaluate_people.py --sports --packages apple/Models \
    --images "$work/val2017" --annotations "$work/annotations/instances_val2017.json" \
    --output "$work/sports-coreml.json"
# The evaluator checkpoints after each model. Only publish complete runs.
python - "$work/sports-coreml.json" <<'PYTEST'
import json
import sys
with open(sys.argv[1]) as source:
    report = json.load(source)
with open("apple/benchmarks/sports-people-fp32.json") as source:
    reference = json.load(source)
assert report["runtime"] == "Core ML" and report["sports"]
assert report["images"] == reference["images"]
assert report["confidence"] == reference["confidence"]
assert report["models"].keys() == reference["models"].keys()
for name, metrics in report["models"].items():
    assert metrics["people"] == reference["models"][name]["people"]
    print(f"{name} person AP {metrics['ap']:.2f}   small recall {metrics['recall50_small']:.2f}%")
PYTEST
mv "$work/sports-coreml.json" apple/sports-coreml.json

#!/usr/bin/env bash
# Run after exporting the camera models. The resulting project is self-contained.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Resources
cp ../docs/media/scene_skate_raw.jpg ../docs/media/sparrow_mark.png Resources/
for graph in Person Refined; do
    for shape in 416 512 640 Wide512; do
        test -f "Models/$graph$shape.mlpackage/Manifest.json" || {
            echo "Missing $graph$shape. Run apple/tools/export_models.py first." >&2
            exit 1
        }
    done
done
xcodegen generate

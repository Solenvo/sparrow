#!/usr/bin/env bash
# Run after exporting the camera models. The resulting project is self-contained.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p Resources
cp ../docs/media/scene_skate_raw.jpg ../docs/media/sparrow_mark.png Resources/
# Package the existing Sparrow home screen icon for the iOS asset catalog.
icons=Resources/Assets.xcassets/AppIcon.appiconset
mkdir -p "$icons"
sips -z 1024 1024 Artwork/AppIcon.png --out "$icons/AppIcon.png" >/dev/null
echo '{"info":{"author":"xcode","version":1}}' > Resources/Assets.xcassets/Contents.json
cat > "$icons/Contents.json" <<'JSON'
{
  "images": [{"filename":"AppIcon.png","idiom":"universal","platform":"ios","size":"1024x1024"}],
  "info": {"version":1,"author":"xcode"}
}
JSON
for graph in Person Refined; do
    for shape in 416 512 640 Wide512; do
        test -f "Models/$graph$shape.mlpackage/Manifest.json" || {
            echo "Missing $graph$shape. Run apple/tools/export_models.py first." >&2
            exit 1
        }
    done
done
test -f PhotoModels/Objects640.mlpackage/Manifest.json || {
    echo "Missing Objects640. See the photo model export in apple/README.md." >&2
    exit 1
}
xcodegen generate

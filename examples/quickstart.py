"""Minimal end-to-end Sparrow quickstart (runs anywhere: GPU, Apple MPS, or CPU)."""

from pathlib import Path
from tempfile import mkdtemp

from sparrow import Sparrow


def main() -> None:
    # 1. Print hardware & environment diagnostics
    doc = Sparrow.doctor()
    print("Recommended backend:", doc["recommended_backend"])

    # 2. Load flagship Sparrow (uses local weights if present, or downloads automatically)
    model = Sparrow("sparrow")
    info = model.info()
    print(
        f"Loaded {info['model']} ({info['deployed_parameters']:,} deployed params) "
        f"on {info['device']} [{info['active_backend']}]"
    )

    # 3. Use the same photo as the live demo, then save each object on transparency.
    photo = Path(__file__).resolve().parents[1] / "docs" / "media" / "scene_sparrow_raw.jpg"
    result = model(photo, conf=0.25)[0]
    if not len(result):
        print("No objects found. Try a different photo or lower the confidence threshold.")
        return
    Path("runs").mkdir(exist_ok=True)
    folder = Path(mkdtemp(prefix="sparrow-cutouts-", dir="runs"))
    for item in result.crops(mask_cutout=True, save_dir=folder):
        print(f"{item['name']} ({item['confidence']:.0%})  {item['saved_path']}")
    print(f"Saved {len(result)} cutouts to {folder}")


if __name__ == "__main__":
    main()

"""Assemble local mobile starters from known assets. No network or signing required."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "mobile" / "web"
ANDROID = ROOT / "android"


def archive(out: Path, name: str, files: dict[str, bytes]):
    """Give every platform the same contents, timestamps and script permissions."""
    target = out / f"{name}.zip"
    files = {**files, **{n: (ROOT / n).read_bytes() for n in ("LICENSE", "NOTICE")}}
    with ZipFile(target, "w") as z:
        for path, data in sorted(files.items()):
            info = ZipInfo(path)
            info.create_system = 3
            mode = 0o755 if path.endswith(("gradlew", ".sh")) else 0o644
            info.external_attr = (stat.S_IFREG | mode) << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=5)
    return target


def web(out: Path):
    # Share the site decoder, preprocessing and names with Sparrow Offline.
    docs = ROOT / "docs"
    site = (docs / "index.html").read_text(encoding="utf-8")

    def section(begin, end):
        start = site.index(begin)
        return site[start : site.index(end, start)]

    decoder = section("var COCO_NAMES =", "var sparrowWebSessionPromise") + section(
        "function decodeSparrowOnnx", "function canvasToObjectUrl"
    )
    prepare = section(
        "var workW = photoCanvas.width;\n      var workH = photoCanvas.height;\n      var inSize",
        "var inputName =",
    )
    preprocess = (
        "export function prepare(photoCanvas) {\n      "
        + prepare
        + "return {inputArr, geom: {workW, workH, nw, nh, left, top}};\n}\n"
    )
    files = {n: (WEB / n).read_bytes() for n in ("index.html", "worker.js", "sparrow.js", "README.md")}
    files.update({"preprocess.js": preprocess.encode(), "decoder.js": decoder.encode()})
    for target, source in (
        ("skate.jpg", "scene_skate_raw.jpg"),
        ("mark.png", "sparrow_mark.png"),
        ("sparrow_web.onnx", "sparrow_web.onnx"),
    ):
        files[target] = (docs / "media" / source).read_bytes()
    for name in ("ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm", "LICENSE"):
        files[f"ort/{name}"] = (docs / "vendor" / "ort" / name).read_bytes()
    yield archive(out, "Sparrow-Web", files)
    folder = out / "web"
    for name, data in files.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def android(out: Path, individual: bool):
    names = [
        "gradle/wrapper/gradle-wrapper.jar",
        "gradle/wrapper/gradle-wrapper.properties",
        "gradlew",
        "gradlew.bat",
        "build.gradle",
        "gradle.properties",
        "settings.gradle",
        "core/build.gradle",
        "accelerated/build.gradle",
        "accelerated/consumer-rules.pro",
        "camera/build.gradle",
        "camera/consumer-rules.pro",
        "app/build.gradle",
        "README.md",
        "app/src/main/assets/skate.jpg",
        "app/src/main/assets/Sparrow416.onnx",
        "app/src/androidTestOnnx/assets/PersonWide512.onnx",
        "app/src/main/res/drawable-nodpi/sparrow.png",
    ]
    for root in ("app/src", "camera/src", "core/src", "accelerated/src"):
        for suffix in ("java", "xml", "cpp"):
            names += [p.relative_to(ANDROID).as_posix() for p in (ANDROID / root).rglob(f"*.{suffix}")]
    data = {n: (ANDROID / n).read_bytes() for n in names}
    libraries = {}
    for module in ("core", "camera", "accelerated"):
        path = ANDROID / f"{module}/build/outputs/aar/{module}-release.aar"
        if module == "accelerated":
            # Never package outdated models or kernels from an earlier Gradle build.
            with ZipFile(path) as aar:
                main = ANDROID / "accelerated/src/main"
                expected = {
                    "assets/sparrow/Sparrow416.sp",
                    "assets/sparrow/classes.json",
                    "assets/sparrow/skate.jpg",
                    *(f"assets/sparrow/scene_{scene}_raw.jpg" for scene in ("avenue", "nook", "sparrow")),
                    *(f"jni/{abi}/libsparrow_lite.so" for abi in ("arm64-v8a", "x86_64")),
                }
                packed = {n for n in aar.namelist() if n.startswith(("assets/", "jni/")) and not n.endswith("/")}
                if packed != expected:
                    raise ValueError(f"Unexpected Android assets or kernels: {packed ^ expected}")
                for item in expected:
                    src = main / item.replace("jni/", "jniLibs/", 1)
                    if src.read_bytes() != aar.read(item):
                        raise ValueError(f"Stale Android library. Rebuild {module} before packaging.")
        libraries[f"sparrow-{module}.aar"] = path.read_bytes()
    yield archive(out, "Sparrow-Android", {**data, **{f"library/{k}": v for k, v in libraries.items()}})
    if not individual:
        return
    accelerated_guide = data["README.md"].decode().split("## GPU and CPU with LiteRT\n", 1)[1]
    accelerated_guide = accelerated_guide.split("## CPU and custom models", 1)[0].replace("from `library/` ", "")
    camera_guide = (
        data["README.md"]
        .decode()
        .split("### Live CameraX preview", 1)[1]
        .split("## Build from a source checkout", 1)[0]
    )
    guide = (
        "# Sparrow416 for Android\n\nUse JDK 17 and Android SDK 35.\n"
        + accelerated_guide
        + "### Live CameraX preview"
        + camera_guide
    )
    yield archive(
        out,
        "Android-SparrowLite",
        {
            "sparrow-core.aar": libraries["sparrow-core.aar"],
            "sparrow-accelerated.aar": libraries["sparrow-accelerated.aar"],
            "README.md": guide.encode(),
        },
    )
    for model, folder in (("Sparrow416", "main"), ("PersonWide512", "androidTestOnnx")):
        name = f"{model}.onnx"
        # Start each standalone download at the app integration instructions, with its own filename.
        guide = data["README.md"].decode().split("## CPU and custom models with ONNX Runtime\n", 1)[1]
        guide = guide.split("## Build from a source checkout", 1)[0].replace("Sparrow416.onnx", name)
        guide = guide.replace(
            " In the Android Studio ZIP, both libraries are in `library/` and the sample model is in `app/src/main/assets/`.",
            "",
        )
        intro = (
            "Detect people in landscape video. This model returns boxes only and its mask field is null."
            if model.startswith("Person")
            else "Detect and segment objects in 80 COCO classes. The sample below returns boxes and soft masks."
        )
        guide = f"# {model} for Android\n\n{intro}\n\nUse JDK 17 and compile SDK 35.\n{guide.strip()}\n"
        yield archive(
            out,
            f"Android-{model}",
            {
                "sparrow-core.aar": libraries["sparrow-core.aar"],
                "sparrow-camera.aar": libraries["sparrow-camera.aar"],
                name: data[f"app/src/{folder}/assets/{name}"],
                "README.md": guide.encode(),
            },
        )


def apple(out: Path, source: Path, individual: bool):
    # Package the already compiled project without copying any provisioning profiles or personal settings.
    with ZipFile(source) as z:

        def read(name):
            return z.read(f"apple/{name}")

        project = {}
        for name in (
            "SparrowField.xcodeproj/project.pbxproj",
            "SparrowField.xcodeproj/project.xcworkspace/contents.xcworkspacedata",
            "SparrowField.xcodeproj/xcshareddata/xcschemes/SparrowField.xcscheme",
            "Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png",
            "Resources/Assets.xcassets/AppIcon.appiconset/Contents.json",
            "Resources/Assets.xcassets/Contents.json",
            "Resources/scene_skate_raw.jpg",
            "Resources/sparrow_mark.png",
            "Package.swift",
        ):
            project[f"apple/{name}"] = read(name)
        for folder in ("App", "Sources", "Tests"):
            for path in (ROOT / "apple" / folder).rglob("*.swift"):
                name = path.relative_to(ROOT).as_posix()
                if z.read(name).replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
                    raise ValueError(f"{name} has changed since the Xcode build")
                project[name] = z.read(name)
        for prefix in ("Person", "Refined"):
            for suffix in ("416", "512", "640", "Wide512"):
                model = prefix + suffix
                package = model + ".mlpackage"
                assets = {}
                for part in (
                    "Manifest.json",
                    "Data/com.apple.CoreML/model.mlmodel",
                    "Data/com.apple.CoreML/weights/weight.bin",
                ):
                    name = f"{package}/{part}"
                    assets[name] = read(f"Models/{name}")
                manifest = json.loads(assets[f"{package}/Manifest.json"])
                for entry in manifest["itemInfoEntries"].values():
                    # The manifest references the weights directory, not weight.bin itself.
                    path = f"{package}/Data/{entry['path']}"
                    if not (assets.get(path) or assets.get(path + "/weight.bin")):
                        raise ValueError(f"Missing Core ML component in {package}")
                metadata = model + ".metadata.json"
                assets[metadata] = read(f"Models/{metadata}")
                project.update({f"apple/Models/{key}": data for key, data in assets.items()})
                if not individual:
                    continue
                library = {
                    k: v
                    for k, v in project.items()
                    if k.startswith(("apple/Sources/SparrowCamera/", "apple/Tests/SparrowCameraTests/"))
                }
                library["Package.swift"] = (ROOT / "Package.swift").read_bytes()
                guide = (ROOT / "mobile/Swift.md").read_text(encoding="utf-8").replace("MODEL_NAME", model)
                yield archive(out, f"Swift-{model}", {**assets, **library, "README.md": guide.encode()})
        project["README.md"] = (ROOT / "mobile/Xcode.md").read_bytes()
        yield archive(out, "Sparrow-Xcode", project)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build/mobile")
    parser.add_argument("--xcode", type=Path, help="Local Sparrow-Field-Xcode.zip from the macOS build")
    parser.add_argument("--individual", action="store_true", help="Also make one smaller archive per native model")
    parser.add_argument(
        "--android", action="store_true", help="Include the built Android library and model assets"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = list(web(args.out))
    if args.android:
        paths.extend(android(args.out, args.individual))
    if args.xcode:
        paths.extend(apple(args.out, args.xcode, args.individual))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(paths)]
    (args.out / "MOBILE-SHA256SUMS.txt").write_bytes("".join(lines).encode())
    print(f"Built {len(paths)} archives in {args.out}")


if __name__ == "__main__":
    main()

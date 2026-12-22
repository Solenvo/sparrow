"""Assemble local mobile starters from known assets. No network or signing required."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import stat
import subprocess
import shutil
import sys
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


def web(out: Path, ort_dist: Path | None = None):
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
    sources = ("index.html", "inspect.html", "assets.mjs", "worker.js", "sparrow.js", "sparrow.d.ts", "package.json", "README.md")
    files = {n: (WEB / n).read_bytes() for n in sources}
    files.update({"preprocess.js": preprocess.encode(), "decoder.js": decoder.encode()})
    for target, source in (
        ("skate.jpg", "scene_skate_raw.jpg"),
        ("mark.png", "sparrow_mark.png"),
        ("sparrow_web.onnx", "sparrow_web.onnx"),
    ):
        files[target] = (docs / "media" / source).read_bytes()
    ort = docs / "vendor" / "ort"
    if ort_dist is not None:
        # Ship one graph and runtime for both backends. The standalone app
        # already checks the pooling, binding-count and MatMul constraints.
        sys.path.insert(0, str(ROOT))
        try:
            from offline.compat import compatible_model, load_runtime
        finally:
            sys.path.pop(0)
        runtime = load_runtime(ort_dist)
        files["sparrow_web.onnx"], _, _ = compatible_model(files["sparrow_web.onnx"])
        script = "ort.webgpu.min.js"
    else:
        # Keep the no-download CPU example buildable with the standard library.
        script = "ort.wasm.min.js"
        names = (script, "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
        runtime = {name: (ort / name).read_bytes() for name in names}
    runtime["LICENSE"] = (ort / "LICENSE").read_bytes()
    assets = {f"ort/{key}": data for key, data in runtime.items()}
    files.update(assets)
    package = json.loads(files["package.json"])
    if ort_dist is None:
        package["private"] = True
        package["files"] = [p for p in package["files"] if not p.startswith("ort/")] + list(assets)
        files["package.json"] = json.dumps(package, indent=2).encode()
    if {p for p in package["files"] if p.startswith("ort/")} != set(assets):
        raise ValueError("The browser package must include exactly the runtime files used by the worker.")
    header = (
        f'const webGPUEnabled = {json.dumps(ort_dist is not None)};\n'
        f'importScripts("./ort/{script}", "./decoder.js");\n'
    )
    files["worker.js"] = b"\n".join(
        (header.encode(), (WEB / "metadata.js").read_bytes(), (WEB / "resize.js").read_bytes(), files["worker.js"])
    )
    yield archive(out, "Sparrow-Web", files)
    files.update({name: (ROOT / name).read_bytes() for name in ("LICENSE", "NOTICE")})
    folder = out / "web"
    for name, data in files.items():
        dest = folder / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def npm(out: Path) -> Path:
    """Build the same package for npm and direct installs from GitHub Releases."""
    cmd = shutil.which("npm")
    if not cmd:
        raise RuntimeError("Building the browser package requires npm.")
    raw = subprocess.check_output(
        [cmd, "pack", "--offline", "--ignore-scripts", "--json", "--pack-destination", str(out.resolve())],
        cwd=out / "web", text=True,
    )
    return out / json.loads(raw)[0]["filename"]


def maven(out: Path, version: str) -> Path:
    """Package one local publication without other versions or mutable metadata."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", version):
        raise ValueError(f"Invalid Android version {version!r}")
    files = {}
    for module in ("core", "camera", "accelerated"):
        base = f"repository/com/solenvo/sparrow/{module}/{version}/{module}-{version}"
        for suffix in (".aar", ".module", ".pom", "-sources.jar", "-javadoc.jar"):
            name = base + suffix
            files[name] = (ANDROID / "build" / name).read_bytes()
        aar = ANDROID / module / "build/outputs/aar" / f"{module}-release.aar"
        if files[base + ".aar"] != aar.read_bytes():
            raise ValueError(f"Stale {module} publication. Run :{module}:publish again.")
    return archive(out, f"Sparrow-Android-Maven-{version}", files)


def android(out: Path, individual: bool, photo: Path | None):
    names = [
        "gradle/wrapper/gradle-wrapper.jar",
        "gradle/wrapper/gradle-wrapper.properties",
        "gradlew",
        "gradlew.bat",
        "build.gradle",
        "gradle.properties",
        "library.gradle",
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
    if photo:
        data["app/src/main/assets/photos/sparrow.onnx"] = photo.read_bytes()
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
            "SparrowField.xcodeproj/xcshareddata/xcschemes/SparrowPhoto.xcscheme",
            "Resources/Assets.xcassets/AppIcon.appiconset/AppIcon.png",
            "Resources/Assets.xcassets/AppIcon.appiconset/Contents.json",
            "Resources/Assets.xcassets/Contents.json",
            "Resources/scene_skate_raw.jpg",
            "Resources/sparrow_mark.png",
            "Package.swift",
        ):
            project[f"apple/{name}"] = read(name)
        for folder in ("App", "Photo", "Sources", "Tests"):
            for path in (ROOT / "apple" / folder).rglob("*.swift"):
                name = path.relative_to(ROOT).as_posix()
                if z.read(name).replace(b"\r\n", b"\n") != path.read_bytes().replace(b"\r\n", b"\n"):
                    raise ValueError(f"{name} has changed since the Xcode build")
                project[name] = z.read(name)
        camera = [p + s for p in ("Person", "Refined") for s in ("416", "512", "640", "Wide512")]
        for model in [*camera, "Objects640"]:
            folder = "PhotoModels" if model == "Objects640" else "Models"
            package = model + ".mlpackage"
            assets = {}
            for part in (
                "Manifest.json",
                "Data/com.apple.CoreML/model.mlmodel",
                "Data/com.apple.CoreML/weights/weight.bin",
            ):
                name = f"{package}/{part}"
                assets[name] = read(f"{folder}/{name}")
            manifest = json.loads(assets[f"{package}/Manifest.json"])
            for entry in manifest["itemInfoEntries"].values():
                # The manifest references the weights directory, not weight.bin itself.
                path = f"{package}/Data/{entry['path']}"
                if not (assets.get(path) or assets.get(path + "/weight.bin")):
                    raise ValueError(f"Missing Core ML component in {package}")
            metadata = model + ".metadata.json"
            assets[metadata] = read(f"{folder}/{metadata}")
            project.update({f"apple/{folder}/{key}": data for key, data in assets.items()})
            if not individual:
                continue
            library = {
                k: v
                for k, v in project.items()
                if k.startswith(("apple/Sources/SparrowCamera/", "apple/Tests/SparrowCameraTests/"))
            }
            library["Package.swift"] = (ROOT / "Package.swift").read_bytes()
            source_guide = "Photo.md" if model == "Objects640" else "Swift.md"
            guide = (ROOT / "mobile" / source_guide).read_text(encoding="utf-8").replace("MODEL_NAME", model)
            if model == "Objects640":
                assets["scene_skate_raw.jpg"] = project["apple/Resources/scene_skate_raw.jpg"]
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
    parser.add_argument("--maven-version", help="Bundle a version published to android/build/repository")
    parser.add_argument("--photo-onnx", type=Path, help="Bundle the standard Refined 640 model for Android photos")
    parser.add_argument("--ort-dist", type=Path, help="Enable WebGPU using onnxruntime-web@1.22.0/dist")
    parser.add_argument("--npm", action="store_true", help="Build the installable browser package with WebGPU")
    args = parser.parse_args()
    if args.photo_onnx and not args.android:
        parser.error("--photo-onnx requires --android")
    if args.maven_version and not args.android:
        parser.error("--maven-version requires --android")
    if args.npm and args.ort_dist is None:
        args.ort_dist = ROOT / "build/runtime/package/dist"
    if args.ort_dist is not None and not args.ort_dist.is_dir():
        parser.error("Pass --ort-dist pointing to onnxruntime-web@1.22.0/dist (see mobile/README.md)")
    args.out.mkdir(parents=True, exist_ok=True)
    paths = list(web(args.out, args.ort_dist))
    if args.npm:
        paths.append(npm(args.out))
    if args.android:
        paths.extend(android(args.out, args.individual, args.photo_onnx))
    if args.maven_version:
        paths.append(maven(args.out, args.maven_version))
    if args.xcode:
        paths.extend(apple(args.out, args.xcode, args.individual))
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(paths)]
    (args.out / "MOBILE-SHA256SUMS.txt").write_bytes("".join(lines).encode())
    print(f"Built {len(paths)} archives in {args.out}")


if __name__ == "__main__":
    main()

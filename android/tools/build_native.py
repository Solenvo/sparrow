"""Build the two 64-bit JNI libraries for the accelerated Android kit."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
HEADERS = {
    "compiler/mlir/lite/core/c/tflite_types.h": "11b64f1ec5e013e39953ffdae21a6cc139ba1ca500a302ebfff76df2681ea4b7",
    "lite/builtin_ops.h": "78ac84e3366abcc22be656580a3f4e5701902d30769e5749fda5079cce826e3d",
    "lite/core/c/common.h": "21ac2ebaeb10d96248509f15aaa15b9488b206b5ba2658dda94ad8b1c235e967",
    "lite/core/c/c_api_types.h": "25b8817967aa0249e7f07f7b2296d8be500d057b1220e17072aac5e6df55d57a",
}


def headers():
    for name, digest in HEADERS.items():
        dest = ROOT / "build/lite-headers/tensorflow" / name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == digest:
            continue
        url = f"https://raw.githubusercontent.com/tensorflow/tensorflow/v2.19.0/tensorflow/{name}"
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected header from {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)


def build(ndk):
    compilers = [
        p
        for p in (ndk / "toolchains/llvm/prebuilt").glob("*/bin/clang++*")
        if p.name in ("clang++", "clang++.exe")
    ]
    if len(compilers) != 1:
        raise SystemExit("Pass --ndk pointing at an installed Android NDK (tested with 27.1.12297006)")
    headers()
    main = Path("accelerated/src/main")
    for abi, cpu in (("arm64-v8a", "aarch64"), ("x86_64", "x86_64")):
        dest = main / "jniLibs" / abi / "libsparrow_lite.so"
        (ROOT / dest).parent.mkdir(exist_ok=True, parents=True)
        subprocess.run(
            [
                compilers[0].absolute(),
                f"--target={cpu}-linux-android26",
                "-std=c++17",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fPIC",
                "-O3",
                "-ffp-contract=off",
                "-fno-exceptions",
                "-fno-rtti",
                "-fvisibility=hidden",
                "-static-libstdc++",
                "-shared",
                "-Ibuild/lite-headers",
                main / "cpp/inference.cpp",
                main / "cpp/unpack.cpp",
                "-lz",
                "-Wl,-z,max-page-size=16384,-z,defs,--gc-sections",
                "-s",
                "-ljnigraphics",
                "-o",
                dest,
            ],
            check=True,
            cwd=ROOT,
        )
        print(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ndk", type=Path, default=Path(os.environ.get("ANDROID_NDK_HOME", ".")))
    build(parser.parse_args().ndk)

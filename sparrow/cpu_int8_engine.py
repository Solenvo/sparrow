"""Native NHWC AVX-VNNI + int16-DW + Sparse Stencil CPU INT8 Engine for Sparrow-Next.

Executes the entire Sparrow-Next pipeline (backbone, 2D-RoPE pooled global context,
unshuffle-free BiFPN, FP32-epilogue NHWC prototype generator, dual-tower readouts,
3x3 sparse stencil head, mode coalescing, per-mode fused 2-pass Vernier +
2-pass BoxProtoSolver, and parallel tight-ROI mask decoding) inside a single
persistent OpenMP parallel region in C++17 (`_cpu_int8_kernels.cpp`).

License: Apache-2.0. Zero external library dependencies beyond standard g++ & OpenMP.
"""

from __future__ import annotations

import copy
import ctypes
import hashlib
import math
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .cpu_masks import RoiMask
from .next_deploy import DeployedNextHead
from .next_model import ProtoResBlock

OP_STEM0 = 0
OP_PW_VNNI = 1
OP_CONV3X3_VNNI = 2
OP_CONV2X2_S2_VNNI = 3
OP_DW_I16 = 4
OP_GN_POOL = 5
OP_ROPE_ATTN = 6
OP_ADD_UP2X = 7
OP_STEM0_F32 = 8
OP_PW_F16C = 9
OP_CONV3X3_F16C = 10
OP_CONV2X2_S2_F16C = 11
OP_DW_F32 = 12
OP_GN_POOL_F32 = 13
OP_ROPE_ATTN_F32 = 14
OP_ADD_UP2X_F32 = 15
OP_DWPW_F16C = 16
OP_PW_DYN_I8 = 17
OP_CONV3X3_DYN_I8 = 18
OP_CONV2X2_S2_DYN_I8 = 19
OP_DWPW_DYN_I8 = 20

OUT_U8 = 0
OUT_F32 = 1
OUT_CLS0_F32 = 2
OUT_F32_ADD_MAP = 3
OUT_CPE_F32 = 4
OUT_U8_PER_CH = 5


class _OpDescC(ctypes.Structure):
    _fields_ = [
        ("kind", ctypes.c_int32),
        ("H", ctypes.c_int32),
        ("W", ctypes.c_int32),
        ("C_in", ctypes.c_int32),
        ("C_out", ctypes.c_int32),
        ("K_sz", ctypes.c_int32),
        ("stride", ctypes.c_int32),
        ("x_stride", ctypes.c_int32),
        ("x_ch_off", ctypes.c_int32),
        ("y_stride", ctypes.c_int32),
        ("src_off", ctypes.c_int32),
        ("dst_off", ctypes.c_int32),
        ("res1_off", ctypes.c_int32),
        ("res2_off", ctypes.c_int32),
        ("up2x_off", ctypes.c_int32),
        ("aux_dst_off", ctypes.c_int32),
        ("aux2_dst_off", ctypes.c_int32),
        ("w_off", ctypes.c_int32),
        ("sc_off", ctypes.c_int32),
        ("bi_off", ctypes.c_int32),
        ("extra_w_off", ctypes.c_int32),
        ("out_mode", ctypes.c_int32),
        ("has_silu", ctypes.c_int32),
        ("x_zp", ctypes.c_int32),
        ("x_scale", ctypes.c_float),
        ("out_inv_scale", ctypes.c_float),
        ("out_zp", ctypes.c_float),
        ("r1_scale", ctypes.c_float),
        ("r2_scale", ctypes.c_float),
        ("up_scale", ctypes.c_float),
        ("aux_inv_scale", ctypes.c_float),
        ("aux_zp", ctypes.c_float),
        ("dw_w_off", ctypes.c_int32),
        ("dw_bi_off", ctypes.c_int32),
        ("dw_save_off", ctypes.c_int32),
        ("dw_has_silu", ctypes.c_int32),
        ("split_dst2_off", ctypes.c_int32),
        ("split_nb", ctypes.c_int32),
        ("x2_stride", ctypes.c_int32),
    ]


class _TailDescC(ctypes.Structure):
    _fields_ = [
        ("protos_off", ctypes.c_int32),
        ("cls0_max_off", ctypes.c_int32),
        ("ct_off", ctypes.c_int32 * 3),
        ("gt_off", ctypes.c_int32 * 3),
        ("cls0_off", ctypes.c_int32 * 3),
        ("gr_off", ctypes.c_int32 * 3),
        ("tail_scratch_off", ctypes.c_int32),
        ("ct_scale", ctypes.c_float * 3),
        ("ct_zp", ctypes.c_int32 * 3),
        ("gt_scale", ctypes.c_float * 3),
        ("gt_zp", ctypes.c_int32 * 3),
        ("w_dfl0_off", ctypes.c_int32 * 3),
        ("b_dfl0_off", ctypes.c_int32 * 3),
        ("w_cbc_off", ctypes.c_int32 * 3),
        ("b_cbc_off", ctypes.c_int32 * 3),
        ("w_cbg_off", ctypes.c_int32 * 3),
        ("w_cpb_off", ctypes.c_int32 * 3),
        ("xy_bias_off", ctypes.c_int32 * 3),
        ("w_cm8_off", ctypes.c_int32 * 3),
        ("cs_dw_w_off", ctypes.c_int32 * 3),
        ("cs_dw_b_off", ctypes.c_int32 * 3),
        ("cs_pw_w_off", ctypes.c_int32 * 3),
        ("cs_pw_b_off", ctypes.c_int32 * 3),
        ("cr_w_off", ctypes.c_int32 * 3),
        ("cr_b_off", ctypes.c_int32 * 3),
        ("cneg_w_off", ctypes.c_int32 * 3),
        ("cneg_b_off", ctypes.c_int32 * 3),
        ("center_off", ctypes.c_int32 * 3),
        ("box_scale", ctypes.c_float * 12),
        ("v_passes", ctypes.c_int32),
        ("v_bins", ctypes.c_int32),
        ("v_sign_split", ctypes.c_int32),
        ("v_h_edge", ctypes.c_int32),
        ("v_h_box", ctypes.c_int32),
        ("v_tau_off", ctypes.c_int32),
        ("v_nu_off", ctypes.c_int32),
        ("v_grid_off", ctypes.c_int32),
        ("v_w_pr_off", ctypes.c_int32 * 3),
        ("v_b_pr_off", ctypes.c_int32 * 3),
        ("v_w_e0_off", ctypes.c_int32 * 3),
        ("v_b_e0_off", ctypes.c_int32 * 3),
        ("v_w_e2_off", ctypes.c_int32 * 3),
        ("v_b_e2_off", ctypes.c_int32 * 3),
        ("v_w_b0_off", ctypes.c_int32 * 3),
        ("v_b_b0_off", ctypes.c_int32 * 3),
        ("v_w_b2_off", ctypes.c_int32 * 3),
        ("v_b_b2_off", ctypes.c_int32 * 3),
        ("v_w_vd_off", ctypes.c_int32 * 3),
        ("v_b_vd_off", ctypes.c_int32 * 3),
        ("v_w_ao_off", ctypes.c_int32 * 3),
        ("v_b_ao_off", ctypes.c_int32 * 3),
        ("s_passes", ctypes.c_int32),
        ("s_sign_split", ctypes.c_int32),
        ("s_has_gs", ctypes.c_int32),
        ("s_c_hid", ctypes.c_int32),
        ("s_x_hid", ctypes.c_int32),
        ("s_gu_off", ctypes.c_int32),
        ("s_gv_off", ctypes.c_int32),
        ("s_gs_off", ctypes.c_int32),
        ("s_w_sp_off", ctypes.c_int32),
        ("s_w_spm_off", ctypes.c_int32),
        ("s_w_c_off", ctypes.c_int32),
        ("s_w_rms_off", ctypes.c_int32),
        ("s_b0_off", ctypes.c_int32),
        ("s_ln_w_off", ctypes.c_int32),
        ("s_ln_b_off", ctypes.c_int32),
        ("s_ln_eps", ctypes.c_float),
        ("s_ct_w_off", ctypes.c_int32),
        ("s_ct_b_off", ctypes.c_int32),
        ("s_cb0_w_off", ctypes.c_int32),
        ("s_cb0_b_off", ctypes.c_int32),
        ("s_cbln_w_off", ctypes.c_int32),
        ("s_cbln_b_off", ctypes.c_int32),
        ("s_cbln_eps", ctypes.c_float),
        ("s_cb3_w_off", ctypes.c_int32),
        ("s_cb3_b_off", ctypes.c_int32),
        ("s_cc_w_off", ctypes.c_int32),
        ("s_cc_b_off", ctypes.c_int32),
        ("s_cls_w_off", ctypes.c_int32),
        ("s_cls_b_off", ctypes.c_int32),
        ("has_dual_silu_coef", ctypes.c_int32),
        ("nms_iou", ctypes.c_float),
        ("c_hid", ctypes.c_int32),
        ("c_coef", ctypes.c_int32),
        ("is_float_engine", ctypes.c_int32),
        ("num_classes", ctypes.c_int32),
        ("cls0_stride", ctypes.c_int32),
        ("in_h", ctypes.c_int32),
        ("in_w", ctypes.c_int32),
    ]


_LIB_CACHE: dict[str, ctypes.CDLL] = {}
_CXX_CACHE: tuple[str, str, str | None] | None = None
_CXX_TRIED = False
_DLL_DIRS: list[Any] = []


def find_native_cxx() -> tuple[str, str, str | None] | None:
    """Locate a C++17 compiler `(kind, cxx_path, vcvars_bat)` across Linux, macOS, and Windows."""
    global _CXX_CACHE, _CXX_TRIED
    if _CXX_TRIED:
        return _CXX_CACHE
    _CXX_TRIED = True

    import platform
    import shutil

    def _probe_gnu_or_clang(cxx_bin: str) -> tuple[str, str, str | None]:
        if os.name == "nt":
            try:
                out = subprocess.check_output(
                    [cxx_bin, "-dumpmachine"],
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                )
                triple = out.decode("utf-8", errors="ignore").lower()
                if "msvc" in triple:
                    return ("clang-msvc", cxx_bin, None)
            except Exception:
                if "clang" in Path(cxx_bin).stem.lower() and not shutil.which("g++"):
                    return ("clang-msvc", cxx_bin, None)
        return ("gnu", cxx_bin, None)

    def _find_vcvars() -> str | None:
        if os.name != "nt":
            return None
        mach = platform.machine().lower()
        is_arm = mach in ("arm64", "aarch64", "arm64ec")
        bat_name = "vcvarsarm64.bat" if is_arm else "vcvars64.bat"
        req_comp = (
            "Microsoft.VisualStudio.Component.VC.Tools.ARM64"
            if is_arm
            else "Microsoft.VisualStudio.Component.VC.Tools.x86.x64"
        )
        vswhere = (
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
            / "Microsoft Visual Studio"
            / "Installer"
            / "vswhere.exe"
        )
        if vswhere.is_file():
            try:
                inst = (
                    subprocess.check_output(
                        [str(vswhere), "-latest", "-products", "*", "-requires", req_comp, "-property", "installationPath"],
                        stderr=subprocess.DEVNULL,
                        timeout=5.0,
                    )
                    .decode("utf-8", errors="ignore")
                    .strip()
                )
                if inst:
                    cand = Path(inst.splitlines()[0].strip()) / "VC" / "Auxiliary" / "Build" / bat_name
                    if cand.is_file():
                        return str(cand)
            except Exception:
                pass
        for year in ("2022", "2019"):
            for ed in ("BuildTools", "Community", "Professional", "Enterprise"):
                for root_env in ("ProgramFiles(x86)", "ProgramFiles"):
                    base = os.environ.get(root_env)
                    if base:
                        cand = Path(base) / "Microsoft Visual Studio" / year / ed / "VC" / "Auxiliary" / "Build" / bat_name
                        if cand.is_file():
                            return str(cand)
        return None

    env_cxx = os.environ.get("SPARROW_CXX", "").strip()
    if env_cxx:
        resolved = shutil.which(env_cxx) or (env_cxx if Path(env_cxx).is_file() else None)
        if resolved:
            if Path(resolved).stem.lower() == "cl":
                vcvars = None if os.environ.get("INCLUDE") else _find_vcvars()
                if os.environ.get("INCLUDE") or vcvars:
                    _CXX_CACHE = ("msvc", resolved, vcvars)
            else:
                _CXX_CACHE = _probe_gnu_or_clang(resolved)
            if _CXX_CACHE is not None:
                return _CXX_CACHE

    for tool in ("g++", "clang++"):
        found = shutil.which(tool)
        if found:
            _CXX_CACHE = _probe_gnu_or_clang(found)
            return _CXX_CACHE

    if os.name == "nt":
        cl_path = shutil.which("cl")
        if cl_path:
            vcvars = None if os.environ.get("INCLUDE") else _find_vcvars()
            if os.environ.get("INCLUDE") or vcvars:
                _CXX_CACHE = ("msvc", cl_path, vcvars)
                return _CXX_CACHE
        vcvars = _find_vcvars()
        if vcvars:
            _CXX_CACHE = ("msvc", "cl.exe", vcvars)
            return _CXX_CACHE

    return None


def _load_cpu_int8_lib() -> ctypes.CDLL:
    import platform
    import sys
    from .utils import default_cache_dir, detect_cpu_isa

    isa = detect_cpu_isa()
    if not (isa.get("x86_64") or isa.get("arm64")):
        raise RuntimeError("Native C++ CPU engine requires an x86_64 or ARM64 CPU.")
    cxx_info = find_native_cxx()
    if cxx_info is None:
        raise RuntimeError(
            "Native C++17 compiler (g++/clang++/cl.exe) unavailable; falling back to ONNX Runtime / PyTorch."
        )
    cxx_kind, cxx, vcvars_bat = cxx_info

    cpp_path = Path(__file__).resolve().parent / "_cpu_int8_kernels.cpp"
    src_bytes = cpp_path.read_bytes()
    if cxx_kind == "msvc":
        if isa.get("arm64"):
            isa_tag = "arm64_msvc"
            flag_candidates: list[list[str]] = [[]]
        else:
            proc_clean = "".join(ch if ch.isalnum() else "_" for ch in (platform.processor() or "cpu"))[:24] or "cpu"
            vnni_tag = "avx512" if isa.get("avx512f") else "avx2"
            isa_tag = f"x86_{proc_clean}_{vnni_tag}"
            flag_candidates = ([["/arch:AVX512"]] if isa.get("avx512f") else []) + [["/arch:AVX2"]]
    elif isa.get("arm64"):
        isa_tag = (
            "arm64_dotprod"
            if isa.get("arm64_dotprod")
            else ("arm64_fp16" if isa.get("arm64_fp16") else "arm64_neon")
        )
        flag_candidates = []
        if sys.platform == "darwin":
            flag_candidates.append(["-mcpu=apple-m1", "-funroll-loops"])
        if isa.get("arm64_dotprod"):
            flag_candidates.append(["-march=armv8.2-a+fp16+dotprod", "-funroll-loops"])
        flag_candidates.extend(
            [
                ["-march=native", "-funroll-loops"],
                ["-march=armv8.2-a+fp16", "-funroll-loops"],
                ["-funroll-loops"],
            ]
        )
    else:
        proc_clean = "".join(ch if ch.isalnum() else "_" for ch in (platform.processor() or "cpu"))[:24] or "cpu"
        vnni_tag = (
            "avx512vnni"
            if isa.get("avx512_vnni")
            else ("avx512f" if isa.get("avx512f") else ("vnni" if isa.get("avx_vnni") else "avx2"))
        )
        isa_tag = f"x86_{proc_clean}_{vnni_tag}"
        avx512_flags = (
            [
                "-mavx512f",
                "-mavx512dq",
                "-mavx512bw",
                "-mavx512vl",
                *(["-mavx512vnni"] if isa.get("avx512_vnni") else []),
                "-mfma",
                "-mf16c",
                "-mprefer-vector-width=512",
            ]
            if isa.get("avx512f")
            else []
        )
        flag_candidates = [
            ["-march=native", "-funroll-loops", *avx512_flags, *(["-mavxvnni"] if isa.get("avx_vnni") else [])],
            *(
                [[*avx512_flags, "-funroll-loops"]]
                if avx512_flags
                else []
            ),
            ["-mavx2", "-mfma", "-mf16c", "-funroll-loops"],
        ]
    if os.name == "nt" and cxx_kind == "gnu" and isa.get("x86_64") and "clang" not in Path(cxx).stem.lower():
        # MinGW GCC can spill YMM/ZMM registers with aligned moves on a
        # 16-byte Win64 stack. Keep the CPU's SIMD width and tolerate that alignment.
        flag_candidates = [flags + ["-Wa,-muse-unaligned-vector-move"] for flags in flag_candidates]
        isa_tag += "_unaligned"
    digest = hashlib.sha1(
        src_bytes + f"{sys.platform}|{cxx_kind}|{isa_tag}|v5_l2_nano_x2048_mt".encode("ascii")
    ).hexdigest()[:16]
    if digest in _LIB_CACHE:
        return _LIB_CACHE[digest]

    env_cache = os.environ.get("SPARROW_CPU_CACHE_DIR")
    if env_cache:
        cache_dir = Path(env_cache).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = default_cache_dir("cpu_ext")
    ext = ".dll" if os.name == "nt" else (".dylib" if sys.platform == "darwin" else ".so")
    so_path = cache_dir / f"_cpu_int8_kernels_{isa_tag}_{digest}{ext}"
    if not so_path.exists():
        tmp_path = cache_dir / f"_cpu_int8_kernels_{isa_tag}_{digest}.{os.getpid()}.tmp{ext}"
        tmp_obj = tmp_path.with_suffix(".obj")
        tmp_lib = tmp_path.with_suffix(".lib")
        tmp_exp = tmp_path.with_suffix(".exp")
        last_err: Exception | None = None
        try:
            if cxx_kind == "msvc":
                for arch_flags in flag_candidates:
                    cl_args = [
                        cxx,
                        "/nologo",
                        "/O2",
                        "/EHsc",
                        "/std:c++17",
                        *arch_flags,
                        "/LD",
                        str(cpp_path),
                        f"/Fe:{tmp_path}",
                        f"/Fo:{tmp_obj}",
                        "/link",
                        f"/IMPLIB:{tmp_lib}",
                    ]
                    try:
                        if vcvars_bat:
                            tmp_bat = tmp_path.with_suffix(".bat")
                            bat_lines = [
                                "@echo off\n",
                                f'call "{vcvars_bat}" >nul || exit /b %errorlevel%\n',
                                f"{subprocess.list2cmdline(cl_args)}\n",
                            ]
                            tmp_bat.write_text("".join(bat_lines), encoding="utf-8")
                            try:
                                subprocess.run(
                                    ["cmd.exe", "/d", "/c", str(tmp_bat)],
                                    check=True,
                                    stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE,
                                )
                            finally:
                                tmp_bat.unlink(missing_ok=True)
                        else:
                            subprocess.run(cl_args, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                        last_err = None
                        break
                    except subprocess.CalledProcessError as exc:
                        last_err = exc
            elif cxx_kind == "clang-msvc":
                for arch_flags in flag_candidates:
                    cmd = [cxx, "-O3", "-std=c++17", *arch_flags, "-shared", str(cpp_path), "-o", str(tmp_path)]
                    try:
                        subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
                        last_err = None
                        break
                    except subprocess.CalledProcessError as exc:
                        last_err = exc
            else:
                pic_flags = [] if os.name == "nt" else ["-fPIC"]
                link_variants = (
                    [
                        ["-shared", "-static-libgcc", "-static-libstdc++", "-Wl,-Bstatic", "-lwinpthread", "-Wl,-Bdynamic"],
                        ["-pthread", "-shared"],
                    ]
                    if os.name == "nt"
                    else ([["-shared"]] if sys.platform == "darwin" else [["-pthread", "-shared"]])
                )
                for link_flags in link_variants:
                    for arch_flags in flag_candidates:
                        cmd = [cxx, "-O3", "-std=c++17", *arch_flags, *link_flags, *pic_flags, str(cpp_path), "-o", str(tmp_path)]
                        try:
                            subprocess.run(cmd, check=True, stderr=subprocess.PIPE)
                            last_err = None
                            break
                        except subprocess.CalledProcessError as exc:
                            last_err = exc
                    if last_err is None:
                        break
            if last_err is not None:
                raise last_err
            try:
                os.replace(tmp_path, so_path)
            except PermissionError:
                if not so_path.exists():
                    raise
        finally:
            for aux in (tmp_path, tmp_obj, tmp_lib, tmp_exp):
                aux.unlink(missing_ok=True)

    if os.name == "nt" and cxx_kind == "gnu" and hasattr(os, "add_dll_directory"):
        cxx_dir = Path(cxx).resolve().parent
        if cxx_dir.is_dir():
            try:
                _DLL_DIRS.append(os.add_dll_directory(str(cxx_dir)))
            except Exception:
                pass
    lib = ctypes.CDLL(str(so_path))
    lib.sparrow_cpu_int8_infer.argtypes = [
        ctypes.POINTER(_OpDescC),
        ctypes.c_int32,
        ctypes.POINTER(_TailDescC),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
    ]
    lib.sparrow_cpu_int8_infer.restype = ctypes.c_int32
    if os.name == "nt":
        # Windows can terminate worker threads before the DLL's static
        # destructors run. Join them while the Python runtime is still alive.
        import atexit

        lib.sparrow_cpu_stop_workers.argtypes = []
        lib.sparrow_cpu_stop_workers.restype = None
        atexit.register(lib.sparrow_cpu_stop_workers)
    _LIB_CACHE[digest] = lib
    return lib


def _invert_single_dcls_floor(target_after: float, margin: float, sign_split: bool) -> float:
    if margin <= 0.0:
        return target_after
    if not sign_split:
        return target_after - margin
    lo = target_after - margin - 1.0
    hi = target_after
    for _ in range(36):
        mid = 0.5 * (lo + hi)
        fg_gate = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, 2.0 * (mid + 2.2)))))
        if mid + fg_gate * margin >= target_after:
            hi = mid
        else:
            lo = mid
    return lo


def _invert_dcls_floor(
    target_logit: float,
    stage_margins: tuple[float, ...],
    stage_splits: tuple[bool, ...],
) -> float:
    cur = target_logit
    for m, sp in zip(reversed(stage_margins), reversed(stage_splits)):
        cur = _invert_single_dcls_floor(cur, m, sp)
    return cur


def _unwrap_conv(mod: nn.Module) -> nn.Conv2d:
    if isinstance(mod, nn.Conv2d):
        return mod
    if hasattr(mod, "reparam") and isinstance(mod.reparam, nn.Conv2d):
        return mod.reparam
    if isinstance(mod, nn.Sequential):
        return _unwrap_conv(mod[0])
    raise TypeError(f"Expected Conv2d-like module, got {type(mod)}")


def _pack_vnni_weights(
    w_out_in: np.ndarray,
    x_scale: float | np.ndarray,
    x_zp: int,
    bias_f32: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[N, K]` weights (with scalar or per-ch `x_scale`) to symmetric int8 `[N//16, K//4, 16, 4]`."""
    w64 = np.asarray(w_out_in, dtype=np.float64)
    n_out, k_in = w64.shape
    assert n_out % 16 == 0 and k_in % 4 == 0, f"Invalid VNNI shape {(n_out, k_in)}"
    xs64 = np.asarray(x_scale, dtype=np.float64)
    w_eff = w64 * (xs64[None, :] if xs64.ndim == 1 else xs64)
    w_amax = np.maximum(np.max(np.abs(w_eff), axis=1), 1.0e-10)
    w_scale = w_amax / 127.0
    w_i8 = np.clip(np.round(w_eff / w_scale[:, None]), -127, 127).astype(np.int8)
    w_sum = w_i8.astype(np.int64).sum(axis=1)
    b64 = np.zeros(n_out, dtype=np.float64) if bias_f32 is None else np.asarray(bias_f32, dtype=np.float64)
    eff_scale = w_scale.astype(np.float32)
    eff_bias = (b64 - float(x_zp) * w_scale * w_sum).astype(np.float32)
    w_packed = np.ascontiguousarray(w_i8.reshape(n_out // 16, 16, k_in // 4, 4).transpose(0, 2, 1, 3))
    return w_packed, np.ascontiguousarray(eff_scale), np.ascontiguousarray(eff_bias)


_DW_PERM16 = np.array([0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15], dtype=np.int64)


def _pack_dw_i16_weights(
    w_c_taps: np.ndarray,
    x_scale: float | np.ndarray,
    x_zp: int,
    bias_f32: np.ndarray | None,
    add_cpe_self: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize `[C, K*K]` depthwise weights to 15-bit int16 and pack `[n_pairs, C*2]` for AVX2 madd_epi16."""
    w64 = np.asarray(w_c_taps, dtype=np.float64)
    c_out, n_taps = w64.shape
    assert c_out % 16 == 0, f"Invalid DW channel count {c_out}"
    w_amax = np.maximum(np.max(np.abs(w64), axis=1), 1.0e-8)
    w_scale = w_amax / 32767.0
    w_i16 = np.clip(np.round(w64 / w_scale[:, None]), -32767, 32767).astype(np.int16)
    w_sum = w_i16.astype(np.int64).sum(axis=1)
    b64 = np.zeros(c_out, dtype=np.float64) if bias_f32 is None else np.asarray(bias_f32, dtype=np.float64)
    xs64 = np.asarray(x_scale, dtype=np.float64)
    eff_scale = (xs64 * w_scale).astype(np.float32)
    eff_bias = b64 - float(x_zp) * xs64 * w_scale * w_sum
    if add_cpe_self:
        eff_bias = eff_bias - float(x_zp) * xs64

    n_pairs = (n_taps + 1) // 2
    if n_taps % 2 == 1:
        w_pad = np.zeros((c_out, 2 * n_pairs), dtype=np.int16)
        w_pad[:, :n_taps] = w_i16
    else:
        w_pad = w_i16
    w_blk = w_pad.reshape(c_out // 16, 16, n_pairs, 2)[:, _DW_PERM16, :, :]
    w_pairs = np.ascontiguousarray(w_blk.transpose(2, 0, 1, 3).reshape(n_pairs, c_out * 2))
    return w_pairs, np.ascontiguousarray(eff_scale), np.ascontiguousarray(eff_bias.astype(np.float32))


class _BlobWriter:
    def __init__(self) -> None:
        self._buf = bytearray()

    def add(self, arr: np.ndarray, align: int = 64) -> int:
        rem = len(self._buf) % align
        if rem:
            self._buf.extend(b"\x00" * (align - rem))
        off = len(self._buf)
        raw = np.ascontiguousarray(arr).view(np.uint8).ravel()
        self._buf.extend(raw.tobytes())
        return off

    def finalize(self) -> np.ndarray:
        rem = len(self._buf) % 64
        if rem:
            self._buf.extend(b"\x00" * (64 - rem))
        return np.frombuffer(bytes(self._buf), dtype=np.uint8).copy()


class SparrowCpuInt8Engine:
    """Single-call native C++17 AVX-VNNI + int16-DW + Sparse Stencil CPU INT8 inference engine."""

    def __init__(
        self,
        model: nn.Module,
        calib_images: torch.Tensor | np.ndarray,
        n_threads: int = 4,
        certified_margin: float | None = None,
        solver_margin: float = 1.20,
        cls0_margin: float = 2.65,
    ) -> None:
        from .utils import detect_cpu_isa

        if not detect_cpu_isa().get("x86_64"):
            raise RuntimeError(
                "Static calibrated SparrowCpuInt8Engine requires x86_64; use SparrowCpuDynamicInt8Engine or SparrowCpuFloatEngine on ARM64."
            )
        self._lib = _load_cpu_int8_lib()
        self.n_threads = int(n_threads)
        self.certified_margin = certified_margin
        self.solver_margin = float(solver_margin)
        self.cls0_margin = float(cls0_margin)
        self._floor_cache: dict[tuple[float, float, float, float], tuple[float, float, float]] = {}
        self._infer_lock = threading.Lock()

        if not hasattr(model, "_deploy_inv_std"):
            m_work = copy.deepcopy(model).cpu().float().eval()
            if hasattr(m_work, "canonicalize_scaffolds"):
                m_work.canonicalize_scaffolds()
            dep = m_work.deploy()
        else:
            if not isinstance(model.head, DeployedNextHead):
                raise ValueError(
                    "Pass either a raw SparrowNext model or model.deploy() (prior to GPU upgrade_deployed_next)."
                )
            dep = copy.deepcopy(model)
        dep = dep.cpu().float().eval()

        if isinstance(calib_images, np.ndarray):
            cal_t = torch.from_numpy(np.ascontiguousarray(calib_images, dtype=np.float32))
        else:
            cal_t = calib_images.detach().cpu().float().contiguous()
        if cal_t.ndim == 3:
            cal_t = cal_t.unsqueeze(0)
        assert cal_t.shape[1:] == (3, 640, 640), f"Expected [N, 3, 640, 640] calib_images, got {tuple(cal_t.shape)}"

        qparams, ch_qparams = self._calibrate_graph(dep, cal_t)
        self._build_engine(dep, qparams, ch_qparams)

        # Pre-allocate reusable output buffers (zero per-frame heap allocations!)
        self._out_dets = np.zeros((100, 6), dtype=np.float32)
        self._out_hyps = np.zeros((256, 38), dtype=np.float32)
        self._out_roi_xywh = np.zeros((100, 4), dtype=np.int32)
        self._out_mask_offs = np.zeros((101,), dtype=np.int32)
        self._mask_buf_cap = 16 * 1024 * 1024  # 16 MB reusable mask slab
        self._out_mask_buf = np.empty((self._mask_buf_cap,), dtype=np.uint8)

    @torch.inference_mode()
    def _calibrate_graph(
        self, dep: nn.Module, cal_t: torch.Tensor
    ) -> tuple[dict[str, tuple[float, int]], dict[str, tuple[np.ndarray, int]]]:
        """Run exact FP32 graph on calibration images to record optimal uint8 (scale, zp) & per-ch DW scales."""
        ranges: dict[str, list[float]] = {}
        ch_ranges: dict[str, tuple[np.ndarray, np.ndarray]] = {}

        bb = dep.backbone
        fus = dep.fusion
        pg = dep.proto_gen
        hd = dep.head

        # Structural weight-norm capacity per channel for DW-only tensors: prevents sparse semantic
        # channels (e.g. P5 class-specific channels) from under-estimating range on small calib sets,
        # while preserving 10-30x finer scales on genuinely small-weight channels!
        def _conv_cap(cm: nn.Module, sl: slice = slice(None), in_cap: np.ndarray | float = 1.0) -> np.ndarray:
            c = _unwrap_conv(cm)
            w = c.weight.detach()[sl].double().reshape(c.weight[sl].shape[0], -1).numpy()
            b = np.zeros(w.shape[0], dtype=np.float64) if c.bias is None else c.bias.detach()[sl].double().numpy()
            return np.linalg.norm(w, axis=1) * in_cap + 0.25 * np.maximum(b, 0.0) + 1.0e-6

        c_hid = int(hd.c_hid)
        dw_w_caps: dict[str, np.ndarray] = {}
        for lvl, stg in enumerate(bb.stages):
            for bi, blk in enumerate(stg):
                dw_w_caps[f"stg{lvl}_b{bi}_pw0"] = _conv_cap(blk.layers[0])
        for ci, ctx in enumerate(bb.context):
            dw_w_caps[f"ctx{ci}_ffn0"] = _conv_cap(ctx.ffn[0])
        dw_w_caps["pg_fused"] = _conv_cap(pg.detail) + _conv_cap(pg.p3_ctx)
        dw_w_caps["pg_r1"] = _conv_cap(pg.refine[1])
        ref_kids_cal = list(pg.refine.children())
        if len(ref_kids_cal) == 6 and isinstance(ref_kids_cal[4], ProtoResBlock):
            # When trailing ProtoResBlock.pw is folded into linear refine[-1], pg_res0_dw is consumed ONLY by (r_last @ rpw)!
            pass
        for l in range(3):
            dt = hd.dual_towers[l]
            dw_w_caps[f"hd{l}_t0"] = _conv_cap(dt[0])
            dw_w_caps[f"hd{l}_t2c"] = _conv_cap(dt[4], slice(0, c_hid))
            dw_w_caps[f"hd{l}_t2g"] = _conv_cap(dt[4], slice(c_hid, 2 * c_hid))

        samples: dict[str, list[np.ndarray]] = {}

        # Tensors consumed EXCLUSIVELY by DW_I16 -> eligible for exact per-channel uint8 quantization!
        dw_only_silu = set(dw_w_caps.keys()) - {"pg_fused"}
        dw_only_signed = {"pg_fused"}

        def rec(name: str, t: torch.Tensor) -> torch.Tensor:
            lo = float(t.amin().item())
            hi = float(t.amax().item())
            if name not in ranges:
                ranges[name] = [min(lo, 0.0), max(hi, 0.0)]
            else:
                ranges[name][0] = min(ranges[name][0], lo, 0.0)
                ranges[name][1] = max(ranges[name][1], hi, 0.0)
            flat = t.reshape(-1)
            step = max(1, flat.numel() // 16384)
            samples.setdefault(name, []).append(flat[::step].numpy().astype(np.float32))
            if name in dw_only_silu or name in dw_only_signed:
                clo = t.amin(dim=(0, 2, 3)).numpy().astype(np.float64)
                chi = t.amax(dim=(0, 2, 3)).numpy().astype(np.float64)
                clo = np.minimum(clo, 0.0)
                chi = np.maximum(chi, 0.0)
                if name not in ch_ranges:
                    ch_ranges[name] = (clo, chi)
                else:
                    old_lo, old_hi = ch_ranges[name]
                    ch_ranges[name] = (np.minimum(old_lo, clo), np.maximum(old_hi, chi))
            return t

        # Process calibration in mini-batches of 4 to keep peak RAM tiny
        for b0 in range(0, cal_t.shape[0], 4):
            imgs = cal_t[b0 : b0 + 4]
            normed = imgs * dep._deploy_inv_std + dep._deploy_neg_mean_std
            x = rec("stem0", bb.stem[0](normed))
            x = rec("stem1", bb.stem[1](x))

            maps = []
            for lvl, stg in enumerate(bb.stages):
                if lvl > 0:
                    d_dw = rec(f"down{lvl - 1}_dw", bb.down[lvl - 1][0](x))
                    x = rec(f"down{lvl - 1}_pw", bb.down[lvl - 1][1](d_dw))
                for bi, blk in enumerate(stg):
                    h0 = rec(f"stg{lvl}_b{bi}_pw0", blk.layers[0](x))
                    h1 = rec(f"stg{lvl}_b{bi}_dw", blk.layers[1](h0))
                    x = rec(f"stg{lvl}_b{bi}_out", x + blk.layers[2](h1))
                if lvl >= 2:
                    ci = lvl - 2
                    ctx = bb.context[ci]
                    x_cpe = rec(f"ctx{ci}_xcpe", x + ctx.cpe(x))
                    # Isotropic unit-variance GroupNorm(1) scalar normalization (affine folded into Q/KV!)
                    mean = x_cpe.mean(dim=(1, 2, 3), keepdim=True)
                    var = x_cpe.var(dim=(1, 2, 3), unbiased=False, keepdim=True)
                    z_iso = rec(f"ctx{ci}_z", (x_cpe - mean) / torch.sqrt(var + ctx.norm.eps))
                    z_pool = rec(f"ctx{ci}_zpool", ctx.pool(z_iso))
                    z_aff = z_iso * ctx.norm.weight.view(1, -1, 1, 1) + ctx.norm.bias.view(1, -1, 1, 1)
                    zp_aff = z_pool * ctx.norm.weight.view(1, -1, 1, 1) + ctx.norm.bias.view(1, -1, 1, 1)
                    b_sz, _, h_c, w_c = x_cpe.shape
                    hk, wk = z_pool.shape[-2:]
                    q = ctx.query(z_aff).permute(0, 2, 3, 1).reshape(b_sz, h_c * w_c, ctx.heads, ctx.head_dim).transpose(1, 2)
                    kv = ctx.key_value(zp_aff).permute(0, 2, 3, 1).reshape(b_sz, hk * wk, 2, ctx.heads, ctx.head_dim)
                    k, v = kv.unbind(2)
                    k, v = k.transpose(1, 2), v.transpose(1, 2)
                    q = ctx._rope(q, ctx.sin_q0, ctx.cos_q0)
                    k = ctx._rope(k, ctx.sin_k0, ctx.cos_k0)
                    val = F.scaled_dot_product_attention(q, k, v)
                    val_4d = rec(f"ctx{ci}_val", val.transpose(1, 2).reshape(b_sz, h_c, w_c, ctx.dimension).permute(0, 3, 1, 2))
                    x_attn = rec(f"ctx{ci}_xattn", x_cpe + ctx.project(val_4d))
                    f0 = rec(f"ctx{ci}_ffn0", ctx.ffn[0](x_attn))
                    f1 = rec(f"ctx{ci}_ffn1", ctx.ffn[1](f0))
                    x = rec(f"ctx{ci}_out", x_attn + ctx.ffn[2](f1))
                maps.append(x)

            c2, c3, c4, c5 = maps

            def run_prb(tag: str, xin: torch.Tensor, blk: nn.Module) -> torch.Tensor:
                p = blk.partial
                a, b_id = xin.split([p, xin.shape[1] - p], dim=1)
                sa = rec(f"{tag}_sa", blk.spatial(a))
                m0_conv = _unwrap_conv(blk.mix[0])
                w0 = m0_conv.weight
                b0_m = m0_conv.bias
                m0a = rec(f"{tag}_m0a", F.conv2d(sa, w0[:, :p], bias=b0_m))
                m0 = rec(f"{tag}_m0", F.silu(m0a + F.conv2d(b_id, w0[:, p:], bias=None)))
                m1_conv = _unwrap_conv(blk.mix[1])
                return rec(f"{tag}_out", xin + m1_conv(m0))

            p5_0 = rec("fus_p5_0", fus.p5_in(c5))
            p5 = run_prb("fus_top2", p5_0, fus.top[2])
            p4_0 = rec("fus_p4_0", fus.p4_in(c4))
            t1_in = rec("fus_t1_in", p4_0 + F.interpolate(p5, size=p4_0.shape[-2:], mode="nearest"))
            p4 = run_prb("fus_top1", t1_in, fus.top[1])

            c2r = rec("fus_c2r", fus.c2_reduce(c2))
            c2r_ch = int(c2r.shape[1])
            p3_in_conv = _unwrap_conv(fus.p3_in)
            c3_ch = int(p3_in_conv.in_channels) - 4 * c2r_ch
            p3_part = rec("fus_p3_part", F.conv2d(c3, p3_in_conv.weight[:, :c3_ch], bias=p3_in_conv.bias))
            c2_fold = F.pixel_unshuffle(c2r, 2)
            p3_0_lin = p3_part + F.conv2d(c2_fold, p3_in_conv.weight[:, c3_ch:], bias=None)
            t0_in = rec("fus_t0_in", F.silu(p3_0_lin) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest"))
            p3 = run_prb("fus_top0", t0_in, fus.top[0])

            d0_dw = rec("fus_d0_dw", fus.down[0][0](p3))
            b0_in = rec("fus_b0_in", fus.down[0][1](d0_dw) + p4 + p4_0)
            p4_out = run_prb("fus_bot0", b0_in, fus.bottom[0])

            d1_dw = rec("fus_d1_dw", fus.down[1][0](p4_out))
            b1_in = rec("fus_b1_in", fus.down[1][1](d1_dw) + p5 + p5_0)
            p5_out = run_prb("fus_bot1", b1_in, fus.bottom[1])
            feats = (p3, p4_out, p5_out)

            # ProtoGenerator
            if pg.p5_ctx is not None:
                p5_h = rec("pg_p5_0", pg.p5_ctx[0](p5_out))
                p5_c = rec("pg_p5_1", pg.p5_ctx[1](p5_h))
                p4_feat = rec("pg_p4_feat", pg.p4_ctx(p4_out) + F.interpolate(p5_c, size=p4_out.shape[-2:], mode="nearest"))
            else:
                p4_feat = rec("pg_p4_feat", pg.p4_ctx(p4_out))
            ctx_80 = rec("pg_ctx80", pg.p3_ctx(p3) + F.interpolate(p4_feat, size=p3.shape[-2:], mode="nearest"))
            pg_fused = rec("pg_fused", pg.detail(c2) + F.interpolate(ctx_80, size=c2.shape[-2:], mode="nearest"))
            r0 = rec("pg_r0", pg.refine[0](pg_fused))
            r1 = rec("pg_r1", pg.refine[1](r0))
            r2 = rec("pg_r2", pg.refine[2](r1))
            prev_pg = rec("pg_r3", pg.refine[3](r2))
            for ri, r_blk in enumerate(list(pg.refine.children())[4:-1]):
                if isinstance(r_blk, ProtoResBlock):
                    rdw = rec(f"pg_res{ri}_dw", r_blk.dw(prev_pg))
                    prev_pg = rec(f"pg_res{ri}", prev_pg + r_blk.pw(rdw))

            # Dual towers per level
            for l in range(3):
                dt = hd.dual_towers[l]
                u0 = rec(f"hd{l}_t0", F.silu(dt[0](feats[l])))
                u1 = rec(f"hd{l}_t1", F.silu(dt[2](u0)))
                u2 = F.silu(dt[4](u1))
                u2_c = rec(f"hd{l}_t2c", u2[:, :c_hid])
                u2_g = rec(f"hd{l}_t2g", u2[:, c_hid:])
                u3 = F.silu(dt[6](torch.cat((u2_c, u2_g), dim=1)))
                rec(f"hd{l}_ct", u3[:, :c_hid])
                rec(f"hd{l}_gt", u3[:, c_hid:])

        qparams: dict[str, tuple[float, int]] = {}
        ratios = np.linspace(0.70, 1.04, 18, dtype=np.float32)[:, None]
        for name, (lo, hi) in ranges.items():
            v = np.concatenate(samples[name])
            if lo >= -0.30:
                # Post-SiLU tensor: keep exact negative floor (-0.2785), OMSE-optimize positive ceiling
                lo_cs = np.full_like(ratios, float(lo))
                hi_cs = ratios * float(hi)
            else:
                lo_cs = ratios * float(lo)
                hi_cs = ratios * float(hi)
            spans = np.maximum(hi_cs - lo_cs, 1.0e-6)
            scs = spans / 255.0
            zps = np.clip(np.rint(-lo_cs / scs), 0.0, 255.0)
            q = np.clip(np.rint(v[None, :] / scs + zps), 0.0, 255.0)
            deq = (q - zps) * scs
            mse = np.mean((deq - v[None, :]) ** 2, axis=1)
            best_k = int(np.argmin(mse))
            qparams[name] = (float(scs[best_k, 0]), int(zps[best_k, 0]))

        ch_qparams: dict[str, tuple[np.ndarray, int]] = {}
        zp_cands = np.arange(1, 255, dtype=np.float64)[:, None]  # [254, 1]
        for name, (clo, chi) in ch_ranges.items():
            w_cap = dw_w_caps[name]
            exc = chi / w_cap
            exc_ref = float(np.percentile(exc, 92))
            chi_safe = np.maximum(chi * 1.10, 0.82 * exc_ref * w_cap)
            clo_safe = clo * 1.05 if name in dw_only_signed else np.minimum(clo, -0.2785)
            spans = np.maximum(chi_safe - clo_safe, 1.0e-4)  # [C]
            sc_grid = np.maximum(-clo_safe[None, :] / zp_cands, chi_safe[None, :] / (255.0 - zp_cands))
            rel_err = (sc_grid / spans[None, :]).mean(axis=1)
            best_idx = int(np.argmin(rel_err))
            best_zp = best_idx + 1
            best_sc = np.maximum(sc_grid[best_idx], 1.0e-6).astype(np.float32)
            ch_qparams[name] = (best_sc, best_zp)

        return qparams, ch_qparams

    def _build_engine(
        self,
        dep: nn.Module,
        qp: dict[str, tuple[float, int]],
        ch_qp: dict[str, tuple[np.ndarray, int]] | None = None,
    ) -> None:
        if ch_qp is None:
            ch_qp = {}
        blob = _BlobWriter()
        ops_spec: list[dict] = []
        buf_sizes: dict[str, int] = {}

        def def_buf(name: str, nbytes: int) -> str:
            buf_sizes[name] = ((int(nbytes) + 63) // 64) * 64
            return name

        def add_op(**kw) -> None:
            ops_spec.append(kw)

        bb = dep.backbone
        fus = dep.fusion
        pg = dep.proto_gen
        hd = dep.head

        # 1. Stem[0]: [3, 640, 640] -> NHWC uint8 [320, 320, 32]
        s0_conv = _unwrap_conv(bb.stem[0])
        s0_meta = np.concatenate(
            [
                dep._deploy_inv_std.view(3).numpy().astype(np.float32),
                dep._deploy_neg_mean_std.view(3).numpy().astype(np.float32),
            ]
        )
        # W layout in exec_stem0_omp: (ic * 9 + ky * 3 + kx) * 24 + oc -> [3, 3, 3, 24]
        s0_w = s0_conv.weight.detach().permute(1, 2, 3, 0).reshape(27, 24).numpy().astype(np.float32)
        s0_b = s0_conv.bias.detach().numpy().astype(np.float32)
        s0_sc, s0_zp = qp["stem0"]
        def_buf("stem0", 320 * 320 * 32)
        add_op(
            kind=OP_STEM0, H=320, W=320, C_in=3, C_out=32, K_sz=3, stride=2,
            dst="stem0", w_off=blob.add(s0_w), bi_off=blob.add(s0_b), extra_w_off=blob.add(s0_meta),
            out_mode=OUT_U8, has_silu=1, out_inv_scale=1.0 / s0_sc, out_zp=float(s0_zp),
        )

        # Helper to emit VNNI PW / 3x3 / 2x2s2 ops with exact pre/post-SiLU residual zero-point folding
        def emit_vnni(
            kind: int,
            H: int,
            W: int,
            src: str,
            dst: str,
            w_2d: np.ndarray,
            b_1d: np.ndarray | None,
            has_silu: int,
            out_mode: int = OUT_U8,
            x_stride: int | None = None,
            x_ch_off: int = 0,
            y_stride: int | None = None,
            stride: int = 1,
            res1: str | None = None,
            res2: str | None = None,
            up2x: str | None = None,
            aux_dst: str | None = None,
            extra_w_off: int = -1,
        ) -> None:
            n_out, k_tot = w_2d.shape
            c_in = k_tot // 9 if kind == OP_CONV3X3_VNNI else (k_tot // 4 if kind == OP_CONV2X2_S2_VNNI else k_tot)
            if src in ch_qp:
                xs_ch, xzp = ch_qp[src]
                xs_sub = xs_ch[x_ch_off : x_ch_off + c_in]
                if kind == OP_CONV3X3_VNNI:
                    xs_vec: float | np.ndarray = np.tile(xs_sub, 9)
                elif kind == OP_CONV2X2_S2_VNNI:
                    xs_vec = np.tile(xs_sub, 4)
                else:
                    xs_vec = xs_sub
                xs_scalar = 0.0
            else:
                xs_vec, xzp = qp[src]
                xs_scalar = float(xs_vec)
            wp, sc, bi = _pack_vnni_weights(w_2d, xs_vec, xzp, b_1d)
            bi = bi.copy()

            r1_s, r1_zp = qp[res1] if (res1 is not None and out_mode != OUT_F32_ADD_MAP) else (0.0, 0)
            r2_s, r2_zp = qp[res2] if res2 is not None else (0.0, 0)
            up_s, up_zp = qp[up2x] if up2x is not None else (0.0, 0)

            out_ivs, out_zp_f = 0.0, 0.0
            use_per_ch = (out_mode == OUT_U8) and (dst in ch_qp) and (extra_w_off < 0)
            ch_ivs_arr: np.ndarray | None = None
            ch_ozp_arr: np.ndarray | None = None
            if use_per_ch:
                out_mode = OUT_U8_PER_CH
                ch_sc, ch_zp = ch_qp[dst]
                ch_ivs_arr = (1.0 / ch_sc).astype(np.float32)
                ch_ozp_arr = np.full(n_out, float(ch_zp), dtype=np.float32)
            elif out_mode == OUT_U8:
                osc, ozp = qp[dst]
                out_ivs = 1.0 / osc
                out_zp_f = float(ozp)

            # Exact pre-SiLU vs post-SiLU residual zero-point folding
            shift = 0.0
            if has_silu in (0, 1):
                if res1 is not None:
                    bi -= float(r1_zp) * float(r1_s)
                if res2 is not None:
                    bi -= float(r2_zp) * float(r2_s)
                if up2x is not None:
                    bi -= float(up_zp) * float(up_s)
            elif has_silu == 2:
                if res1 is not None:
                    shift += float(r1_zp) * float(r1_s)
                if res2 is not None:
                    shift += float(r2_zp) * float(r2_s)
                if up2x is not None:
                    shift += float(up_zp) * float(up_s)
                out_zp_f -= shift * out_ivs
            elif has_silu == 3:
                if res1 is not None:
                    bi -= float(r1_zp) * float(r1_s)
                if res2 is not None:
                    shift += float(r2_zp) * float(r2_s)
                if up2x is not None:
                    shift += float(up_zp) * float(up_s)
                out_zp_f -= shift * out_ivs

            if use_per_ch and ch_ivs_arr is not None and ch_ozp_arr is not None:
                if shift != 0.0:
                    ch_ozp_arr = ch_ozp_arr - float(shift) * ch_ivs_arr
                extra_w_off = blob.add(np.concatenate([ch_ivs_arr, ch_ozp_arr]))

            elem_sz = 1 if out_mode in (OUT_U8, OUT_U8_PER_CH) else 4
            ys = n_out if y_stride is None else y_stride
            if dst not in buf_sizes:
                def_buf(dst, H * W * ys * elem_sz)

            add_op(
                kind=kind, H=H, W=W, C_in=c_in, C_out=n_out,
                K_sz=(3 if kind == OP_CONV3X3_VNNI else (2 if kind == OP_CONV2X2_S2_VNNI else 1)),
                stride=stride, x_stride=(c_in if x_stride is None else x_stride), x_ch_off=x_ch_off,
                y_stride=ys, src=src, dst=dst, res1=res1, res2=res2, up2x=up2x, aux_dst=aux_dst,
                w_off=blob.add(wp), sc_off=blob.add(sc), bi_off=blob.add(bi), extra_w_off=extra_w_off,
                out_mode=out_mode, has_silu=has_silu, x_zp=xzp, x_scale=xs_scalar,
                out_inv_scale=out_ivs, out_zp=out_zp_f, r1_scale=r1_s, r2_scale=r2_s, up_scale=up_s,
            )

        def emit_dw(
            H_out: int,
            W_out: int,
            src: str,
            dst: str,
            conv: nn.Conv2d,
            has_silu: int,
            out_mode: int = OUT_U8,
        ) -> None:
            c_out = conv.out_channels
            k_sz = conv.kernel_size[0]
            st = conv.stride[0]
            w_taps = conv.weight.detach().reshape(c_out, k_sz * k_sz).numpy()
            b_1d = None if conv.bias is None else conv.bias.detach().numpy()
            if src in ch_qp:
                xs, xzp = ch_qp[src]
                xs_scalar = 0.0
            else:
                xs, xzp = qp[src]
                xs_scalar = float(xs)
            wp, sc, bi = _pack_dw_i16_weights(w_taps, xs, xzp, b_1d, add_cpe_self=(out_mode == OUT_CPE_F32))
            out_ivs, out_zp_f = 0.0, 0.0
            dw_extra_off = -1
            if out_mode == OUT_U8 and dst in ch_qp:
                out_mode = OUT_U8_PER_CH
                ch_sc, ch_zp = ch_qp[dst]
                dw_extra_off = blob.add((1.0 / ch_sc).astype(np.float32))
                out_zp_f = float(ch_zp)
            elif out_mode == OUT_U8:
                osc, ozp = qp[dst]
                out_ivs = 1.0 / osc
                out_zp_f = float(ozp)
            elem_sz = 4 if out_mode == OUT_CPE_F32 else 1
            if dst not in buf_sizes:
                def_buf(dst, H_out * W_out * c_out * elem_sz)
            add_op(
                kind=OP_DW_I16, H=H_out, W=W_out, C_in=c_out, C_out=c_out, K_sz=k_sz, stride=st,
                src=src, dst=dst, w_off=blob.add(wp), sc_off=blob.add(sc), bi_off=blob.add(bi),
                extra_w_off=dw_extra_off, out_mode=out_mode, has_silu=has_silu, x_zp=xzp, x_scale=xs_scalar,
                out_inv_scale=out_ivs, out_zp=out_zp_f,
            )

        # 2. Stem[1]: [320, 320, 32] (first 24 valid) -> [160, 160, 32]
        s1_conv = _unwrap_conv(bb.stem[1])
        s1_w_pad = np.zeros((32, 32, 3, 3), dtype=np.float32)
        s1_w_pad[:, :24, :, :] = s1_conv.weight.detach().numpy()
        s1_w_2d = s1_w_pad.transpose(0, 2, 3, 1).reshape(32, 9 * 32)
        emit_vnni(
            OP_CONV3X3_VNNI, 160, 160, "stem0", "stem1",
            s1_w_2d, s1_conv.bias.detach().numpy(), has_silu=1, x_stride=32, stride=2,
        )

        # 3. Backbone stages + Global RoPE Context
        cur = "stem1"
        stage_hws = [(160, 160), (80, 80), (40, 40), (20, 20)]
        map_names: list[str] = []
        for lvl, stg in enumerate(bb.stages):
            H, W = stage_hws[lvl]
            if lvl > 0:
                dw_c = _unwrap_conv(bb.down[lvl - 1][0])
                pw_c = _unwrap_conv(bb.down[lvl - 1][1])
                dw_name = f"down{lvl - 1}_dw"
                pw_name = f"down{lvl - 1}_pw"
                emit_dw(H, W, cur, dw_name, dw_c, has_silu=1)
                emit_vnni(
                    OP_PW_VNNI, H, W, dw_name, pw_name,
                    pw_c.weight.detach().reshape(pw_c.out_channels, pw_c.in_channels).numpy(),
                    pw_c.bias.detach().numpy(), has_silu=1,
                )
                cur = pw_name

            for bi, blk in enumerate(stg):
                c0 = _unwrap_conv(blk.layers[0])
                c1 = _unwrap_conv(blk.layers[1])
                c2_b = _unwrap_conv(blk.layers[2])
                n0 = f"stg{lvl}_b{bi}_pw0"
                n1 = f"stg{lvl}_b{bi}_dw"
                n2 = f"stg{lvl}_b{bi}_out"
                emit_vnni(
                    OP_PW_VNNI, H, W, cur, n0,
                    c0.weight.detach().reshape(c0.out_channels, c0.in_channels).numpy(),
                    c0.bias.detach().numpy(), has_silu=1,
                )
                emit_dw(H, W, n0, n1, c1, has_silu=1)
                emit_vnni(
                    OP_PW_VNNI, H, W, n1, n2,
                    c2_b.weight.detach().reshape(c2_b.out_channels, c2_b.in_channels).numpy(),
                    c2_b.bias.detach().numpy(), has_silu=0, res1=cur,
                )
                cur = n2

            if lvl >= 2:
                ci = lvl - 2
                ctx = bb.context[ci]
                c_ch = ctx.dimension if False else _unwrap_conv(ctx.cpe).out_channels
                kv_s = ctx.kv_stride
                Hk, Wk = H // kv_s, W // kv_s

                # x_cpe_f32 = x + cpe(x)
                cpe_f32 = f"ctx{ci}_xcpe_f32"
                emit_dw(H, W, cur, cpe_f32, _unwrap_conv(ctx.cpe), has_silu=0, out_mode=OUT_CPE_F32)

                # Isotropic GroupNorm(1): fold (gamma, beta) into Q and KV so z_u8 & z_pool_u8 have unit variance!
                z_name = f"ctx{ci}_z"
                zp_name = f"ctx{ci}_zpool" if kv_s > 1 else z_name
                xcpe_u8 = f"ctx{ci}_xcpe"
                def_buf(z_name, H * W * c_ch)
                if kv_s > 1:
                    def_buf(zp_name, Hk * Wk * c_ch)
                def_buf(xcpe_u8, H * W * c_ch)

                z_sc, z_zp = qp[z_name]
                zp_sc, zp_zp = qp[zp_name]
                xc_sc, xc_zp = qp[xcpe_u8]
                ones_w = np.ones(c_ch, dtype=np.float32)
                zeros_b = np.zeros(c_ch, dtype=np.float32)
                add_op(
                    kind=OP_GN_POOL, H=H, W=W, C_in=c_ch, C_out=c_ch, stride=kv_s,
                    src=cpe_f32, dst=z_name, aux_dst=(zp_name if kv_s > 1 else None), aux2_dst=xcpe_u8,
                    w_off=blob.add(ones_w), bi_off=blob.add(zeros_b),
                    x_scale=float(ctx.norm.eps),
                    out_inv_scale=1.0 / z_sc, out_zp=float(z_zp),
                    aux_inv_scale=1.0 / xc_sc, aux_zp=float(xc_zp),
                    r1_scale=1.0 / zp_sc, r2_scale=float(zp_zp),
                )

                gamma = ctx.norm.weight.detach().double().numpy()
                beta = ctx.norm.bias.detach().double().numpy()

                def fold_gn_conv(conv_mod: nn.Conv2d) -> tuple[np.ndarray, np.ndarray]:
                    w64 = conv_mod.weight.detach().double().reshape(conv_mod.out_channels, conv_mod.in_channels).numpy()
                    b64 = (
                        np.zeros(conv_mod.out_channels, dtype=np.float64)
                        if conv_mod.bias is None
                        else conv_mod.bias.detach().double().numpy()
                    )
                    return (w64 * gamma[None, :]).astype(np.float32), (b64 + w64 @ beta).astype(np.float32)

                qw, qb = fold_gn_conv(ctx.query)
                kvw, kvb = fold_gn_conv(ctx.key_value)
                q_buf = f"ctx{ci}_q_f32"
                k_buf = f"ctx{ci}_k_f32"
                v_buf = f"ctx{ci}_v_f32"
                emit_vnni(OP_PW_VNNI, H, W, z_name, q_buf, qw, qb, has_silu=0, out_mode=OUT_F32)
                emit_vnni(OP_PW_VNNI, Hk, Wk, zp_name, k_buf, kvw[:128], kvb[:128], has_silu=0, out_mode=OUT_F32)
                emit_vnni(OP_PW_VNNI, Hk, Wk, zp_name, v_buf, kvw[128:], kvb[128:], has_silu=0, out_mode=OUT_F32)

                # Pre-scaled RoPE tables: cos_q * (1/sqrt(32)), sin_q_signed * (1/sqrt(32)), cos_k, sin_k_signed
                attn_scale = 1.0 / math.sqrt(float(ctx.head_dim))
                cq = (ctx.cos_q0[0, 0].detach().numpy() * attn_scale).astype(np.float32)
                sq = (ctx.sin_q0[0, 0].detach().numpy() * attn_scale).astype(np.float32)
                sq[:, :16] = -sq[:, :16]
                ck = ctx.cos_k0[0, 0].detach().numpy().astype(np.float32)
                sk = ctx.sin_k0[0, 0].detach().numpy().astype(np.float32)
                sk[:, :16] = -sk[:, :16]
                rope_blob = np.concatenate([cq.ravel(), sq.ravel(), ck.ravel(), sk.ravel()])

                val_u8 = f"ctx{ci}_val"
                val_sc, val_zp = qp[val_u8]
                def_buf(val_u8, H * W * 128)
                add_op(
                    kind=OP_ROPE_ATTN, H=H, W=W, C_in=128, C_out=128, K_sz=Hk * Wk,
                    src=q_buf, res1=k_buf, res2=v_buf, dst=val_u8, extra_w_off=blob.add(rope_blob),
                    out_mode=OUT_U8, out_inv_scale=1.0 / val_sc, out_zp=float(val_zp),
                )

                xattn = f"ctx{ci}_xattn"
                proj_c = _unwrap_conv(ctx.project)
                emit_vnni(
                    OP_PW_VNNI, H, W, val_u8, xattn,
                    proj_c.weight.detach().reshape(c_ch, 128).numpy(),
                    None if proj_c.bias is None else proj_c.bias.detach().numpy(),
                    has_silu=0, res1=xcpe_u8,
                )

                ffn0 = _unwrap_conv(ctx.ffn[0])
                ffn1 = _unwrap_conv(ctx.ffn[1])
                ffn2 = _unwrap_conv(ctx.ffn[2])
                fn0 = f"ctx{ci}_ffn0"
                fn1 = f"ctx{ci}_ffn1"
                fn2 = f"ctx{ci}_out"
                emit_vnni(OP_PW_VNNI, H, W, xattn, fn0, ffn0.weight.detach().reshape(c_ch, c_ch).numpy(), ffn0.bias.detach().numpy(), has_silu=1)
                emit_dw(H, W, fn0, fn1, ffn1, has_silu=1)
                emit_vnni(
                    OP_PW_VNNI, H, W, fn1, fn2,
                    ffn2.weight.detach().reshape(c_ch, c_ch).numpy(),
                    None if ffn2.bias is None else ffn2.bias.detach().numpy(),
                    has_silu=0, res1=xattn,
                )
                cur = fn2

            map_names.append(cur)

        c2_n, c3_n, c4_n, c5_n = map_names

        # 4. Unshuffle-Free NextBiFPN + Split PreActPartialRepBlock
        def emit_prb(tag: str, H: int, W: int, xin: str, blk: nn.Module) -> str:
            p = int(blk.partial)
            sp_c = _unwrap_conv(blk.spatial)
            m0_c = _unwrap_conv(blk.mix[0])
            m1_c = _unwrap_conv(blk.mix[1])
            c_tot = int(m0_c.in_channels)
            hid = int(m0_c.out_channels)
            sa_n = f"{tag}_sa"
            m0a_n = f"{tag}_m0a"
            m0_n = f"{tag}_m0"
            out_n = f"{tag}_out"

            sp_w = sp_c.weight.detach().permute(0, 2, 3, 1).reshape(p, 9 * p).numpy()
            emit_vnni(OP_CONV3X3_VNNI, H, W, xin, sa_n, sp_w, sp_c.bias.detach().numpy(), has_silu=1, x_stride=c_tot, x_ch_off=0)

            w0 = m0_c.weight.detach().reshape(hid, c_tot).numpy()
            emit_vnni(OP_PW_VNNI, H, W, sa_n, m0a_n, w0[:, :p], m0_c.bias.detach().numpy(), has_silu=0)
            emit_vnni(OP_PW_VNNI, H, W, xin, m0_n, w0[:, p:], None, has_silu=1, x_stride=c_tot, x_ch_off=p, res1=m0a_n)

            w1 = m1_c.weight.detach().reshape(c_tot, hid).numpy()
            emit_vnni(OP_PW_VNNI, H, W, m0_n, out_n, w1, m1_c.bias.detach().numpy(), has_silu=0, res1=xin)
            return out_n

        p5_in_c = _unwrap_conv(fus.p5_in)
        emit_vnni(OP_PW_VNNI, 20, 20, c5_n, "fus_p5_0", p5_in_c.weight.detach().reshape(p5_in_c.out_channels, p5_in_c.in_channels).numpy(), p5_in_c.bias.detach().numpy(), has_silu=1)
        p5_n = emit_prb("fus_top2", 20, 20, "fus_p5_0", fus.top[2])

        p4_in_c = _unwrap_conv(fus.p4_in)
        emit_vnni(OP_PW_VNNI, 40, 40, c4_n, "fus_p4_0", p4_in_c.weight.detach().reshape(p4_in_c.out_channels, p4_in_c.in_channels).numpy(), p4_in_c.bias.detach().numpy(), has_silu=1)

        # t1_in = p4_0 + up2x(p5)
        def_buf("fus_t1_in", 40 * 40 * 128)
        a_sc, a_zp = qp["fus_p4_0"]
        b_sc, b_zp = qp[p5_n]
        t1_sc, t1_zp = qp["fus_t1_in"]
        t1_ivs = 1.0 / t1_sc
        t1_ozp = float(t1_zp) - (float(a_zp) * a_sc + float(b_zp) * b_sc) * t1_ivs
        add_op(
            kind=OP_ADD_UP2X, H=40, W=40, C_in=128, C_out=128,
            src="fus_p4_0", up2x=p5_n, dst="fus_t1_in",
            x_scale=a_sc, up_scale=b_sc, out_inv_scale=t1_ivs, out_zp=t1_ozp,
        )
        p4_n = emit_prb("fus_top1", 40, 40, "fus_t1_in", fus.top[1])

        # Unshuffle-free P3 fusion + fused + up2x(p4) in registers (has_silu=3)!
        c2r_c = _unwrap_conv(fus.c2_reduce)
        c2r_ch = int(c2r_c.out_channels)
        c2r_pad = ((c2r_ch + 15) // 16) * 16
        c2r_w_pad = np.zeros((c2r_pad, c2r_c.in_channels), dtype=np.float32)
        c2r_w_pad[:c2r_ch] = c2r_c.weight.detach().reshape(c2r_ch, c2r_c.in_channels).numpy()
        c2r_b_pad = np.zeros((c2r_pad,), dtype=np.float32)
        c2r_b_pad[:c2r_ch] = c2r_c.bias.detach().numpy()
        emit_vnni(OP_PW_VNNI, 160, 160, c2_n, "fus_c2r", c2r_w_pad, c2r_b_pad, has_silu=1)

        p3_in_c = _unwrap_conv(fus.p3_in)
        c3_ch = int(p3_in_c.in_channels) - 4 * c2r_ch
        p3_w = p3_in_c.weight.detach().numpy()
        emit_vnni(OP_PW_VNNI, 80, 80, c3_n, "fus_p3_part", p3_w[:, :c3_ch, 0, 0], p3_in_c.bias.detach().numpy(), has_silu=0)

        w_c2_2x2 = p3_w[:, c3_ch:, 0, 0].reshape(128, c2r_ch, 2, 2).transpose(0, 2, 3, 1).reshape(128, 4 * c2r_ch)
        emit_vnni(
            OP_CONV2X2_S2_VNNI, 80, 80, "fus_c2r", "fus_t0_in", w_c2_2x2, None,
            has_silu=3, x_stride=c2r_pad, stride=2, res1="fus_p3_part", up2x=p4_n,
        )
        p3_n = emit_prb("fus_top0", 80, 80, "fus_t0_in", fus.top[0])

        # Bottom-up BiFPN with post-SiLU 3-way residual fusion (has_silu=2)!
        emit_dw(40, 40, p3_n, "fus_d0_dw", _unwrap_conv(fus.down[0][0]), has_silu=1)
        d0_pw = _unwrap_conv(fus.down[0][1])
        emit_vnni(
            OP_PW_VNNI, 40, 40, "fus_d0_dw", "fus_b0_in",
            d0_pw.weight.detach().reshape(128, 128).numpy(), d0_pw.bias.detach().numpy(),
            has_silu=2, res1=p4_n, res2="fus_p4_0",
        )
        p4_out_n = emit_prb("fus_bot0", 40, 40, "fus_b0_in", fus.bottom[0])

        emit_dw(20, 20, p4_out_n, "fus_d1_dw", _unwrap_conv(fus.down[1][0]), has_silu=1)
        d1_pw = _unwrap_conv(fus.down[1][1])
        emit_vnni(
            OP_PW_VNNI, 20, 20, "fus_d1_dw", "fus_b1_in",
            d1_pw.weight.detach().reshape(128, 128).numpy(), d1_pw.bias.detach().numpy(),
            has_silu=2, res1=p5_n, res2="fus_p5_0",
        )
        p5_out_n = emit_prb("fus_bot1", 20, 20, "fus_b1_in", fus.bottom[1])
        feat_names = (p3_n, p4_out_n, p5_out_n)

        # 5. ProtoGenerator -> direct NHWC float32 [160, 160, 32] (+ coord_basis0 fused!)
        p4c = _unwrap_conv(pg.p4_ctx)
        if pg.p5_ctx is not None:
            p5c0 = _unwrap_conv(pg.p5_ctx[0])
            p5c1 = _unwrap_conv(pg.p5_ctx[1])
            emit_vnni(OP_PW_VNNI, 20, 20, p5_out_n, "pg_p5_0", p5c0.weight.detach().reshape(48, 128).numpy(), p5c0.bias.detach().numpy(), has_silu=1)
            emit_vnni(OP_PW_VNNI, 20, 20, "pg_p5_0", "pg_p5_1", p5c1.weight.detach().reshape(48, 48).numpy(), p5c1.bias.detach().numpy(), has_silu=0)
            emit_vnni(OP_PW_VNNI, 40, 40, p4_out_n, "pg_p4_feat", p4c.weight.detach().reshape(48, 128).numpy(), p4c.bias.detach().numpy(), has_silu=2, up2x="pg_p5_1")
        else:
            emit_vnni(OP_PW_VNNI, 40, 40, p4_out_n, "pg_p4_feat", p4c.weight.detach().reshape(48, 128).numpy(), p4c.bias.detach().numpy(), has_silu=1)

        p3c = _unwrap_conv(pg.p3_ctx)
        emit_vnni(OP_PW_VNNI, 80, 80, p3_n, "pg_ctx80", p3c.weight.detach().reshape(48, 128).numpy(), p3c.bias.detach().numpy(), has_silu=2, up2x="pg_p4_feat")

        detc = _unwrap_conv(pg.detail)
        emit_vnni(OP_PW_VNNI, 160, 160, c2_n, "pg_fused", detc.weight.detach().reshape(detc.out_channels, detc.in_channels).numpy(), detc.bias.detach().numpy(), has_silu=2, up2x="pg_ctx80")

        emit_dw(160, 160, "pg_fused", "pg_r0", _unwrap_conv(pg.refine[0]), has_silu=1)
        r1c = _unwrap_conv(pg.refine[1])
        ref_kids = list(pg.refine.children())
        cb_nhwc = pg.coord_basis0[0].detach().permute(1, 2, 0).contiguous().numpy().astype(np.float32)  # [160, 160, 32]
        r_last = _unwrap_conv(ref_kids[-1])

        if any(isinstance(c, ProtoResBlock) for c in ref_kids):
            # Mixed-precision VNNI -> F16C/FP32 bridge for high-gain ProtoResBlock sharpening cascade (S2):
            # pg_r1 outputs exact FP32, and pg_r2..protos_f32 run in F16C+AVX2 FP32 (0 quantization amplification!).
            def emit_pg_f16c(
                src: str, dst: str, w_2d: np.ndarray, b_1d: np.ndarray | None,
                has_silu: int, out_mode: int = OUT_F32, res1: str | None = None, extra_w_off: int = -1,
            ) -> None:
                n_out, c_in = w_2d.shape
                wp, bi = _pack_f16c_weights(w_2d, b_1d)
                if dst not in buf_sizes:
                    def_buf(dst, 160 * 160 * n_out * 4)
                add_op(
                    kind=OP_PW_F16C, H=160, W=160, C_in=c_in, C_out=n_out, K_sz=1, stride=1,
                    x_stride=c_in, x_ch_off=0, y_stride=n_out, src=src, dst=dst, res1=res1,
                    w_off=blob.add(wp), bi_off=(-1 if bi is None else blob.add(bi)), extra_w_off=extra_w_off,
                    out_mode=out_mode, has_silu=has_silu,
                )

            def emit_pg_dw_f32(src: str, dst: str, conv: nn.Conv2d, has_silu: int) -> None:
                c_out = conv.out_channels
                k_sz = conv.kernel_size[0]
                w_taps = conv.weight.detach().reshape(c_out, k_sz * k_sz).t().contiguous().numpy().astype(np.float32)
                b_1d = None if conv.bias is None else conv.bias.detach().numpy().astype(np.float32)
                if dst not in buf_sizes:
                    def_buf(dst, 160 * 160 * c_out * 4)
                add_op(
                    kind=OP_DW_F32, H=160, W=160, C_in=c_out, C_out=c_out, K_sz=k_sz, stride=1,
                    src=src, dst=dst, w_off=blob.add(w_taps), bi_off=(-1 if b_1d is None else blob.add(b_1d)),
                    out_mode=OUT_F32, has_silu=has_silu,
                )

            emit_vnni(OP_PW_VNNI, 160, 160, "pg_r0", "pg_r1", r1c.weight.detach().reshape(48, 48).numpy(), r1c.bias.detach().numpy(), has_silu=1, out_mode=OUT_F32)
            emit_pg_dw_f32("pg_r1", "pg_r2", _unwrap_conv(pg.refine[2]), has_silu=1)
            r3c = _unwrap_conv(pg.refine[3])
            emit_pg_f16c("pg_r2", "pg_r3", r3c.weight.detach().reshape(48, 48).numpy(), r3c.bias.detach().numpy(), has_silu=1)

            prev_pg_n = "pg_r3"
            for ri, r_blk in enumerate(ref_kids[4:-1]):
                if isinstance(r_blk, ProtoResBlock):
                    rdw_n = f"pg_res{ri}_dw"
                    rout_n = f"pg_res{ri}"
                    emit_pg_dw_f32(prev_pg_n, rdw_n, _unwrap_conv(r_blk.dw), has_silu=1)
                    rpw = _unwrap_conv(r_blk.pw)
                    emit_pg_f16c(
                        rdw_n, rout_n,
                        rpw.weight.detach().reshape(rpw.out_channels, rpw.in_channels).numpy(),
                        None if rpw.bias is None else rpw.bias.detach().numpy(),
                        has_silu=0, res1=prev_pg_n,
                    )
                    prev_pg_n = rout_n

            emit_pg_f16c(
                prev_pg_n, "protos_f32",
                r_last.weight.detach().reshape(32, r_last.in_channels).numpy(),
                None if r_last.bias is None else r_last.bias.detach().numpy(),
                has_silu=0, out_mode=OUT_F32_ADD_MAP, extra_w_off=blob.add(cb_nhwc),
            )
        else:
            emit_vnni(OP_PW_VNNI, 160, 160, "pg_r0", "pg_r1", r1c.weight.detach().reshape(48, 48).numpy(), r1c.bias.detach().numpy(), has_silu=1)
            emit_dw(160, 160, "pg_r1", "pg_r2", _unwrap_conv(pg.refine[2]), has_silu=1)
            r3c = _unwrap_conv(pg.refine[3])
            emit_vnni(OP_PW_VNNI, 160, 160, "pg_r2", "pg_r3", r3c.weight.detach().reshape(48, 48).numpy(), r3c.bias.detach().numpy(), has_silu=1)
            emit_vnni(
                OP_PW_VNNI, 160, 160, "pg_r3", "protos_f32",
                r_last.weight.detach().reshape(32, r_last.in_channels).numpy(),
                None if r_last.bias is None else r_last.bias.detach().numpy(),
                has_silu=0, out_mode=OUT_F32_ADD_MAP, extra_w_off=blob.add(cb_nhwc),
            )

        # 6. Dual Towers + True-Bias cls0 (OUT_CLS0_F32) + Padded geo_reduce (OUT_F32)
        c_hid = int(hd.c_hid)
        c_coef = int(hd.c_coef)
        n_cls = int(hd.num_classes)
        n_cls_pad = ((n_cls + 15) // 16) * 16
        def_buf("cls0_max_all", 8400 * 4)
        def_buf("cls0_all", 8400 * n_cls_pad * 4)
        lvl_hws = [(80, 80), (40, 40), (20, 20)]
        anch_offs = (0, 6400, 8000)

        for l in range(3):
            H, W = lvl_hws[l]
            dt = hd.dual_towers[l]
            t0_c: nn.Conv2d = dt[0]
            t1_c: nn.Conv2d = dt[2]
            t2_c: nn.Conv2d = dt[4]  # groups=2: [2*c_hid, c_hid, 1, 1]
            t3_c: nn.Conv2d = dt[6]  # groups=2*c_hid: [2*c_hid, 1, 5, 5]

            emit_vnni(OP_PW_VNNI, H, W, feat_names[l], f"hd{l}_t0", t0_c.weight.detach().reshape(2 * c_hid, t0_c.in_channels).numpy(), t0_c.bias.detach().numpy(), has_silu=1)
            emit_dw(H, W, f"hd{l}_t0", f"hd{l}_t1", t1_c, has_silu=1)

            # Split groups=2 t2 and t3 into independent c_hid cls & geo streams (50% fewer MACs + independent scales!)
            emit_vnni(
                OP_PW_VNNI, H, W, f"hd{l}_t1", f"hd{l}_t2c",
                t2_c.weight.detach()[:c_hid].reshape(c_hid, c_hid).numpy(), t2_c.bias.detach()[:c_hid].numpy(),
                has_silu=1, x_stride=2 * c_hid, x_ch_off=0,
            )
            emit_vnni(
                OP_PW_VNNI, H, W, f"hd{l}_t1", f"hd{l}_t2g",
                t2_c.weight.detach()[c_hid:].reshape(c_hid, c_hid).numpy(), t2_c.bias.detach()[c_hid:].numpy(),
                has_silu=1, x_stride=2 * c_hid, x_ch_off=c_hid,
            )

            t3_cls = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=True)
            t3_cls.weight.data.copy_(t3_c.weight.data[:c_hid])
            t3_cls.bias.data.copy_(t3_c.bias.data[:c_hid])
            t3_geo = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=True)
            t3_geo.weight.data.copy_(t3_c.weight.data[c_hid:])
            t3_geo.bias.data.copy_(t3_c.bias.data[c_hid:])
            emit_dw(H, W, f"hd{l}_t2c", f"hd{l}_ct", t3_cls, has_silu=1)
            emit_dw(H, W, f"hd{l}_t2g", f"hd{l}_gt", t3_geo, has_silu=1)

            # cls0 with restored true cls_preds[l].bias (~ -4.5) so pre-stencil cls0_max filter is ultra-tight!
            clr = hd.cls_readout[l]
            cls0_b_raw = getattr(hd, f"cls0_bias_{l}").detach().numpy().astype(np.float32)
            cls0_w_raw = clr.weight.detach()[c_coef:].reshape(n_cls, c_hid).numpy().astype(np.float32)
            cls0_w = np.zeros((n_cls_pad, c_hid), dtype=np.float32)
            cls0_b = np.full((n_cls_pad,), -1000.0, dtype=np.float32)
            cls0_w[:n_cls] = cls0_w_raw
            cls0_b[:n_cls] = cls0_b_raw
            emit_vnni(
                OP_PW_VNNI, H, W, f"hd{l}_ct", f"hd{l}_cls0",
                cls0_w, cls0_b, has_silu=0, out_mode=OUT_CLS0_F32, aux_dst=f"hd{l}_cmax",
            )

            # geo_reduce (12 channels padded to 16)
            ger = hd.geo_readout[l]
            gr_w_pad = np.zeros((16, c_hid), dtype=np.float32)
            gr_b_pad = np.zeros((16,), dtype=np.float32)
            if hd.vernier is not None:
                gr_w_pad[:12] = ger.weight.detach()[c_coef + 64 :].reshape(12, c_hid).numpy()
                gr_b_pad[:12] = ger.bias.detach()[c_coef + 64 :].numpy()
            emit_vnni(OP_PW_VNNI, H, W, f"hd{l}_gt", f"hd{l}_gr", gr_w_pad, gr_b_pad, has_silu=0, out_mode=OUT_F32)

        # 7. Liveness-based Arena Allocator (keeps working set ~6.8 MB inside L2/L3 cache!)
        pinned = {
            "protos_f32",
            "cls0_max_all",
            "cls0_all",
            "hd0_ct", "hd1_ct", "hd2_ct",
            "hd0_gt", "hd1_gt", "hd2_gt",
            "hd0_gr", "hd1_gr", "hd2_gr",
            "hd0_cls0", "hd1_cls0", "hd2_cls0",
            "hd0_cmax", "hd1_cmax", "hd2_cmax",
        }
        last_use: dict[str, int] = {}
        for idx, spec in enumerate(ops_spec):
            for k in ("src", "dst", "res1", "res2", "up2x", "aux_dst", "aux2_dst"):
                bname = spec.get(k)
                if bname is not None:
                    last_use[bname] = idx

        arena_offs: dict[str, int] = {}
        arena_top = 0

        def alloc_static(sz: int) -> int:
            nonlocal arena_top
            sz64 = ((int(sz) + 63) // 64) * 64
            off = arena_top
            arena_top += sz64
            return off

        # Place contiguous 8400-anchor cls0_max and cls0 slices at exact sub-offsets!
        cmax_base = alloc_static(8400 * 4)
        cls0_base = alloc_static(8400 * n_cls_pad * 4)
        arena_offs["cls0_max_all"] = cmax_base
        arena_offs["cls0_all"] = cls0_base
        for l in range(3):
            arena_offs[f"hd{l}_cmax"] = cmax_base + anch_offs[l] * 4
            arena_offs[f"hd{l}_cls0"] = cls0_base + anch_offs[l] * n_cls_pad * 4

        for bname in ("protos_f32", "hd0_ct", "hd1_ct", "hd2_ct", "hd0_gt", "hd1_gt", "hd2_gt", "hd0_gr", "hd1_gr", "hd2_gr"):
            arena_offs[bname] = alloc_static(buf_sizes[bname])

        free_blocks: list[tuple[int, int]] = []  # (offset, size)

        def acquire_buf(bname: str) -> tuple[int, int]:
            if bname in arena_offs:
                return arena_offs[bname], buf_sizes[bname]
            need = buf_sizes[bname]
            best_i = -1
            best_sz = 1 << 60
            for fi, (_, fsz) in enumerate(free_blocks):
                if fsz >= need and fsz < best_sz:
                    best_sz = fsz
                    best_i = fi
            if best_i >= 0:
                off, alloc_sz = free_blocks.pop(best_i)
            else:
                alloc_sz = ((int(need) + 63) // 64) * 64
                off = alloc_static(alloc_sz)
            arena_offs[bname] = off
            return off, alloc_sz

        active_temp: dict[str, tuple[int, int]] = {}
        for idx, spec in enumerate(ops_spec):
            for k in ("dst", "aux_dst", "aux2_dst"):
                bname = spec.get(k)
                if bname is not None and bname not in pinned and bname not in arena_offs:
                    active_temp[bname] = acquire_buf(bname)
            for bname in list(active_temp.keys()):
                if last_use.get(bname, -1) <= idx:
                    free_blocks.append(active_temp.pop(bname))

        # Reuse freed trunk scratch blocks for the sparse tail stencil (adds 0 bytes to arena!)
        def_buf(
            "_tail_scratch",
            8400 * 2 + 8400 * 2 + 9216 * 4 + 9216 * c_coef * 4 + 1024 * c_coef * 4 + 1024 * 64 * 4 + 4096,
        )
        tail_scratch_off, _ = acquire_buf("_tail_scratch")

        # Materialize C OpDesc array
        n_ops = len(ops_spec)
        c_ops = (_OpDescC * n_ops)()
        for idx, s in enumerate(ops_spec):
            op = c_ops[idx]
            op.kind = int(s["kind"])
            op.H = int(s["H"])
            op.W = int(s["W"])
            op.C_in = int(s.get("C_in", 0))
            op.C_out = int(s.get("C_out", 0))
            op.K_sz = int(s.get("K_sz", 1))
            op.stride = int(s.get("stride", 1))
            op.x_stride = int(s.get("x_stride", op.C_in))
            op.x_ch_off = int(s.get("x_ch_off", 0))
            op.y_stride = int(s.get("y_stride", op.C_out))
            op.src_off = arena_offs[s["src"]] if s.get("src") is not None else -1
            op.dst_off = arena_offs[s["dst"]]
            op.res1_off = arena_offs[s["res1"]] if s.get("res1") is not None else -1
            op.res2_off = arena_offs[s["res2"]] if s.get("res2") is not None else -1
            op.up2x_off = arena_offs[s["up2x"]] if s.get("up2x") is not None else -1
            op.aux_dst_off = arena_offs[s["aux_dst"]] if s.get("aux_dst") is not None else -1
            op.aux2_dst_off = arena_offs[s["aux2_dst"]] if s.get("aux2_dst") is not None else -1
            op.w_off = int(s.get("w_off", -1))
            op.sc_off = int(s.get("sc_off", -1))
            op.bi_off = int(s.get("bi_off", -1))
            op.extra_w_off = int(s.get("extra_w_off", -1))
            op.out_mode = int(s.get("out_mode", OUT_U8))
            op.has_silu = int(s.get("has_silu", 0))
            op.x_zp = int(s.get("x_zp", 0))
            op.x_scale = float(s.get("x_scale", 0.0))
            op.out_inv_scale = float(s.get("out_inv_scale", 0.0))
            op.out_zp = float(s.get("out_zp", 0.0))
            op.r1_scale = float(s.get("r1_scale", 0.0))
            op.r2_scale = float(s.get("r2_scale", 0.0))
            op.up_scale = float(s.get("up_scale", 0.0))
            op.aux_inv_scale = float(s.get("aux_inv_scale", 0.0))
            op.aux_zp = float(s.get("aux_zp", 0.0))

        # 8. Populate TailDesc (FP32 Stencil + Vernier + BoxProtoSolver)
        td = _TailDescC()
        td.protos_off = arena_offs["protos_f32"]
        td.cls0_max_off = arena_offs["cls0_max_all"]
        td.tail_scratch_off = tail_scratch_off
        self._default_nms_iou = float(getattr(dep.config, "nms_iou", 0.6))
        td.nms_iou = self._default_nms_iou
        td.has_dual_silu_coef = 1 if hd.coef_neg_out is not None else 0
        td.c_hid = c_hid
        td.c_coef = c_coef
        td.is_float_engine = 0
        td.num_classes = n_cls
        td.cls0_stride = n_cls_pad

        for l in range(3):
            H, W = lvl_hws[l]
            td.ct_off[l] = arena_offs[f"hd{l}_ct"]
            td.gt_off[l] = arena_offs[f"hd{l}_gt"]
            td.cls0_off[l] = arena_offs[f"hd{l}_cls0"]
            td.gr_off[l] = arena_offs[f"hd{l}_gr"]
            ct_s, ct_z = qp[f"hd{l}_ct"]
            gt_s, gt_z = qp[f"hd{l}_gt"]
            td.ct_scale[l] = ct_s
            td.ct_zp[l] = ct_z
            td.gt_scale[l] = gt_s
            td.gt_zp[l] = gt_z

            clr = hd.cls_readout[l]
            ger = hd.geo_readout[l]
            td.w_cbc_off[l] = blob.add(clr.weight.detach()[:c_coef].reshape(c_coef, c_hid).numpy().astype(np.float32))
            td.b_cbc_off[l] = blob.add(clr.bias.detach()[:c_coef].numpy().astype(np.float32))
            td.w_cbg_off[l] = blob.add(ger.weight.detach()[:c_coef].reshape(c_coef, c_hid).numpy().astype(np.float32))
            td.w_dfl0_off[l] = blob.add(ger.weight.detach()[c_coef : c_coef + 64].reshape(64, c_hid).numpy().astype(np.float32))
            td.b_dfl0_off[l] = blob.add(ger.bias.detach()[c_coef : c_coef + 64].numpy().astype(np.float32))
            td.w_cpb_off[l] = blob.add(hd.coef_proto_bn[l].weight.detach().reshape(c_coef, 32).numpy().astype(np.float32))

            cm_w = hd.coef_geom_bn[l].weight.detach()  # [c_coef, 10, 1, 1]
            xa0 = getattr(hd, f"xa_{l}")  # [1, HW, 1]
            ya0 = getattr(hd, f"ya_{l}")  # [1, HW, 1]
            xy_hw2 = torch.cat((xa0[0], ya0[0]), dim=-1).double()  # [HW, 2]
            xy_b_hw = (xy_hw2 @ cm_w[:, :2, 0, 0].double().t()).float().contiguous().numpy()  # [HW, c_coef]
            td.xy_bias_off[l] = blob.add(xy_b_hw)
            td.w_cm8_off[l] = blob.add(cm_w[:, 2:, 0, 0].contiguous().numpy().astype(np.float32))

            cs_dw = _unwrap_conv(hd.coef_spatial[l][0])
            cs_pw = _unwrap_conv(hd.coef_spatial[l][1])
            td.cs_dw_w_off[l] = blob.add(cs_dw.weight.detach().reshape(c_coef, 9).t().contiguous().numpy().astype(np.float32))
            td.cs_dw_b_off[l] = blob.add(cs_dw.bias.detach().numpy().astype(np.float32))
            td.cs_pw_w_off[l] = blob.add(cs_pw.weight.detach().reshape(c_coef, c_coef).numpy().astype(np.float32))
            td.cs_pw_b_off[l] = blob.add(cs_pw.bias.detach().numpy().astype(np.float32))

            cr = hd.coef_readout[l]
            cr_b = cr.bias.detach().clone().numpy().astype(np.float32)
            # Subtract cls0_bias from cr_b[32:32+n_cls] because cls0 already includes cls0_bias!
            cls0_b = getattr(hd, f"cls0_bias_{l}").detach().numpy().astype(np.float32)
            cr_b[32 : 32 + n_cls] = (cr_b[32 : 32 + n_cls].astype(np.float64) - cls0_b.astype(np.float64)).astype(np.float32)
            td.cr_w_off[l] = blob.add(cr.weight.detach().reshape(100 + n_cls, c_coef).numpy().astype(np.float32))
            td.cr_b_off[l] = blob.add(cr_b)

            if hd.coef_neg_out is not None:
                cn = hd.coef_neg_out[l]
                td.cneg_w_off[l] = blob.add(cn.weight.detach().reshape(32, c_coef).numpy().astype(np.float32))
                td.cneg_b_off[l] = blob.add(cn.bias.detach().numpy().astype(np.float32))
            else:
                td.cneg_w_off[l] = -1
                td.cneg_b_off[l] = -1

            td.center_off[l] = blob.add(getattr(hd, f"center_{l}").detach().numpy().astype(np.float32))
            sc_l = hd.box_scale[l].detach().clamp(min=0.2, max=hd.scale_max[l]).reshape(4).numpy().astype(np.float32)
            for j in range(4):
                td.box_scale[l * 4 + j] = float(sc_l[j])

        # Vernier (DeployedVernierAlign stores Linear weights transposed as [3, in_dim, out_dim]!)
        v = hd.vernier
        td.v_passes = int(v.passes)
        td.v_bins = int(v.bins)
        td.v_sign_split = 1 if v.sign_split_dcls else 0
        td.v_h_edge = int(v.w_e0.shape[2])
        td.v_h_box = int(v.w_b0.shape[2])
        td.v_tau_off = blob.add(v.tau.detach().numpy().astype(np.float32))
        td.v_nu_off = blob.add(v.nu.detach().numpy().astype(np.float32))
        td.v_grid_off = blob.add(v.dfl_grid.detach().numpy().astype(np.float32))
        for l in range(3):
            td.v_w_pr_off[l] = blob.add(v.w_pr[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_pr_off[l] = blob.add(v.b_pr[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_e0_off[l] = blob.add(v.w_e0[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_e0_off[l] = blob.add(v.b_e0[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_e2_off[l] = blob.add(v.w_e2[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_e2_off[l] = blob.add(v.b_e2[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_b0_off[l] = blob.add(v.w_b0[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_b0_off[l] = blob.add(v.b_b0[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_b2_off[l] = blob.add(v.w_b2[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_b2_off[l] = blob.add(v.b_b2[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_vd_off[l] = blob.add(v.w_vd[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_vd_off[l] = blob.add(v.b_vd[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_ao_off[l] = blob.add(v.w_ao[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_ao_off[l] = blob.add(v.b_ao[l].detach().reshape(-1).numpy().astype(np.float32))

        # BoxProtoSolver
        s = hd.proto_solver
        if s is not None:
            td.s_passes = int(s.passes)
            td.s_sign_split = 1 if s.sign_split_dcls else 0
            td.s_has_gs = 1 if s.gs_scale is not None else 0
            td.s_c_hid = int(s.w_sp.shape[0])
            td.s_x_hid = int(s.hidden)
            td.s_gu_off = blob.add(s.grid_u.detach().numpy().astype(np.float32))
            td.s_gv_off = blob.add(s.grid_v.detach().numpy().astype(np.float32))
            td.s_gs_off = blob.add(s.gs_scale.detach().numpy().astype(np.float32)) if s.gs_scale is not None else -1
            td.s_w_sp_off = blob.add(s.w_sp.detach().numpy().astype(np.float32))
            td.s_w_spm_off = blob.add(s.w_spm.detach().numpy().astype(np.float32))
            td.s_w_c_off = blob.add(s.w_c.detach().numpy().astype(np.float32))
            td.s_w_rms_off = blob.add(s.w_rms.detach().numpy().astype(np.float32))
            td.s_b0_off = blob.add(s.b_0.detach().numpy().astype(np.float32))

            ct_ln: nn.LayerNorm = s.chan_tail[0]
            ct_lin: nn.Linear = s.chan_tail[2]
            td.s_ln_w_off = blob.add(ct_ln.weight.detach().numpy().astype(np.float32))
            td.s_ln_b_off = blob.add(ct_ln.bias.detach().numpy().astype(np.float32))
            td.s_ln_eps = float(ct_ln.eps)
            td.s_ct_w_off = blob.add(ct_lin.weight.detach().numpy().astype(np.float32))
            td.s_ct_b_off = blob.add(ct_lin.bias.detach().numpy().astype(np.float32))

            cb0: nn.Linear = s.cross_body[0]
            cbln: nn.LayerNorm = s.cross_body[1]
            cb3: nn.Linear = s.cross_body[3]
            td.s_cb0_w_off = blob.add(cb0.weight.detach().numpy().astype(np.float32))
            td.s_cb0_b_off = blob.add(cb0.bias.detach().numpy().astype(np.float32))
            td.s_cbln_w_off = blob.add(cbln.weight.detach().numpy().astype(np.float32))
            td.s_cbln_b_off = blob.add(cbln.bias.detach().numpy().astype(np.float32))
            td.s_cbln_eps = float(cbln.eps)
            td.s_cb3_w_off = blob.add(cb3.weight.detach().numpy().astype(np.float32))
            td.s_cb3_b_off = blob.add(cb3.bias.detach().numpy().astype(np.float32))
            td.s_cc_w_off = blob.add(s.cross_coef.weight.detach().numpy().astype(np.float32))
            td.s_cc_b_off = blob.add(s.cross_coef.bias.detach().numpy().astype(np.float32))
            td.s_cls_w_off = blob.add(s.cls_out.weight.detach().reshape(-1).numpy().astype(np.float32))
            td.s_cls_b_off = blob.add(s.cls_out.bias.detach().reshape(-1).numpy().astype(np.float32))
        else:
            td.s_passes = 0

        self._c_ops = c_ops
        self._n_ops = n_ops
        self._td = td
        self._blob = blob.finalize()
        self._arena = np.zeros((arena_top,), dtype=np.uint8)
        self._arena_offs = arena_offs
        self._v_sign_split = bool(v.sign_split_dcls)
        self._s_sign_split = bool(s.sign_split_dcls) if s is not None else False

    @property
    def arena_bytes(self) -> int:
        return int(self._arena.nbytes)

    @property
    def blob_bytes(self) -> int:
        return int(self._blob.nbytes)

    def _get_floors(self, confidence: float) -> tuple[float, float, float]:
        # A fine-tuned head can raise a candidate's score by more than the
        # margins measured on COCO. Keep the top-K budgets, but only prune
        # by intermediate score when a caller supplies a checkpoint bound.
        if self.certified_margin is None:
            return -math.inf, -math.inf, -math.inf
        f_key = (round(float(confidence), 6), self.certified_margin, self.solver_margin, self.cls0_margin)
        cached = self._floor_cache.get(f_key)
        if cached is not None:
            return cached
        t_logit = math.log(max(confidence, 1.0e-4) / (1.0 - min(confidence, 1.0 - 1.0e-4)))
        half_m = max(0.5 * self.certified_margin, 1.10) if self.certified_margin > 0.0 else 0.0
        l_floor = _invert_dcls_floor(t_logit, (half_m, half_m), (self._v_sign_split, self._s_sign_split))
        s_floor = _invert_dcls_floor(t_logit, (self.solver_margin,), (self._s_sign_split,))
        cls0_floor = l_floor - self.cls0_margin
        res = (l_floor, s_floor, cls0_floor)
        if len(self._floor_cache) >= 8:
            self._floor_cache.clear()
        self._floor_cache[f_key] = res
        return res

    def _run_infer_ptr(
        self,
        x_ptr: Any,
        u8_ptr: Any,
        is_bgr: int,
        *,
        confidence: float = 0.25,
        iou: float | None = None,
        max_modes: int = 64,
        pre_cand_cap: int = 300,
        decode_masks: bool = True,
        transform: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
        original_size: tuple[int, int] = (640, 640),
    ) -> tuple[np.ndarray, list[RoiMask]]:
        with self._infer_lock:
            default_iou = float(getattr(self, "_default_nms_iou", 0.6))
            self._td.nms_iou = float(np.clip(iou, 0.0, 1.0)) if iou is not None else default_iou
            l_floor, s_floor, cls0_floor = self._get_floors(confidence)
            sx, sy, left, top = transform
            orig_w, orig_h = original_size

            n_final = int(
                self._lib.sparrow_cpu_int8_infer(
                    self._c_ops,
                    self._n_ops,
                    ctypes.byref(self._td),
                    self._blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    self._arena.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    x_ptr,
                    self.n_threads,
                    float(confidence),
                    float(l_floor),
                    float(s_floor),
                    float(cls0_floor),
                    int(max_modes),
                    int(pre_cand_cap),
                    1 if decode_masks else 0,
                    float(sx),
                    float(sy),
                    int(left),
                    int(top),
                    int(orig_w),
                    int(orig_h),
                    self._out_dets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._out_roi_xywh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._out_mask_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._out_mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    self._mask_buf_cap,
                    u8_ptr,
                    int(is_bgr),
                )
            )
            if n_final <= 0:
                return np.zeros((0, 6), dtype=np.float32), []

            if decode_masks and int(self._out_mask_offs[n_final]) > self._mask_buf_cap:
                self._mask_buf_cap = int(self._out_mask_offs[n_final]) + 4 * 1024 * 1024
                self._out_mask_buf = np.empty((self._mask_buf_cap,), dtype=np.uint8)
                n_final = int(
                    self._lib.sparrow_cpu_int8_infer(
                        self._c_ops,
                        self._n_ops,
                        ctypes.byref(self._td),
                        self._blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        self._arena.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        x_ptr,
                        self.n_threads,
                        float(confidence),
                        float(l_floor),
                        float(s_floor),
                        float(cls0_floor),
                        int(max_modes),
                        int(pre_cand_cap),
                        1,
                        float(sx),
                        float(sy),
                        int(left),
                        int(top),
                        int(orig_w),
                        int(orig_h),
                        self._out_dets.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        self._out_roi_xywh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        self._out_mask_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        self._out_mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                        self._mask_buf_cap,
                        u8_ptr,
                        int(is_bgr),
                    )
                )
                if n_final <= 0:
                    return np.zeros((0, 6), dtype=np.float32), []

            dets = self._out_dets[:n_final].copy()
            masks: list[RoiMask] = []
            if decode_masks:
                total_mask_bytes = int(self._out_mask_offs[n_final])
                slab = self._out_mask_buf[:total_mask_bytes].copy().view(bool)
                xywh = self._out_roi_xywh[:n_final].copy()
                offs = self._out_mask_offs[: n_final + 1].copy()
                for i in range(n_final):
                    rx = int(xywh[i, 0])
                    ry = int(xywh[i, 1])
                    rh = int(xywh[i, 2])
                    rw = int(xywh[i, 3])
                    b0 = int(offs[i])
                    b1 = int(offs[i + 1])
                    masks.append(RoiMask(rx, ry, slab[b0:b1].reshape(rh, rw), original_size))
            return dets, masks

    def __call__(
        self,
        images_np_or_t: np.ndarray | torch.Tensor,
        confidence: float = 0.25,
        iou: float | None = None,
        max_modes: int = 64,
        pre_cand_cap: int = 512,
        decode_masks: bool = True,
        transform: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
        original_size: tuple[int, int] = (640, 640),
    ) -> tuple[np.ndarray, list[RoiMask]]:
        if isinstance(images_np_or_t, torch.Tensor):
            x_np = images_np_or_t.detach().numpy()
        else:
            x_np = images_np_or_t
        if x_np.ndim == 4:
            x_np = x_np[0]
        if x_np.dtype != np.float32 or not x_np.flags.c_contiguous:
            x_np = np.ascontiguousarray(x_np, dtype=np.float32)

        return self._run_infer_ptr(
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,
            0,
            confidence=confidence,
            iou=iou,
            max_modes=max_modes,
            pre_cand_cap=pre_cand_cap,
            decode_masks=decode_masks,
            transform=transform,
            original_size=original_size,
        )

    def infer_u8_canvas(
        self,
        canvas_hwc_u8: np.ndarray,
        *,
        is_bgr: bool = True,
        confidence: float = 0.25,
        iou: float | None = None,
        max_modes: int = 64,
        pre_cand_cap: int = 512,
        decode_masks: bool = True,
        transform: tuple[float, float, float, float] = (1.0, 1.0, 0.0, 0.0),
        original_size: tuple[int, int] = (640, 640),
    ) -> tuple[np.ndarray, list[RoiMask]]:
        c_u8 = canvas_hwc_u8
        if c_u8.dtype != np.uint8 or not c_u8.flags.c_contiguous:
            c_u8 = np.ascontiguousarray(c_u8, dtype=np.uint8)
        if c_u8.shape != (self.in_h, self.in_w, 3):
            raise ValueError(f"Expected HWC uint8 canvas {(self.in_h, self.in_w, 3)}, got {c_u8.shape}")
        return self._run_infer_ptr(
            None,
            c_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            1 if is_bgr else 0,
            confidence=confidence,
            iou=iou,
            max_modes=max_modes,
            pre_cand_cap=pre_cand_cap,
            decode_masks=decode_masks,
            transform=transform,
            original_size=original_size,
        )

    def debug_get_protos_nhwc(self) -> np.ndarray:
        ph = getattr(self, "in_h", 640) // 4
        pw = getattr(self, "in_w", 640) // 4
        off = self._td.protos_off
        return np.frombuffer(self._arena[off : off + ph * pw * 32 * 4], dtype=np.float32).reshape(ph, pw, 32).copy()

    def infer_refined_hypotheses(
        self,
        images_np_or_t: np.ndarray | torch.Tensor,
        *,
        confidence: float = 0.001,
        iou: float | None = None,
        max_modes: int = 256,
        pre_cand_cap: int = 1024,
    ) -> np.ndarray:
        """Return up to `max_modes` (`<= 256`) post-Vernier/post-Solver `[x1, y1, x2, y2, score, cls, coef(32)]` hypotheses."""
        if isinstance(images_np_or_t, torch.Tensor):
            x_np = images_np_or_t.detach().numpy()
        else:
            x_np = images_np_or_t
        if x_np.ndim == 4:
            x_np = x_np[0]
        if x_np.dtype != np.float32 or not x_np.flags.c_contiguous:
            x_np = np.ascontiguousarray(x_np, dtype=np.float32)

        with self._infer_lock:
            default_iou = float(getattr(self, "_default_nms_iou", 0.6))
            self._td.nms_iou = float(np.clip(iou, 0.0, 1.0)) if iou is not None else default_iou
            l_floor, s_floor, cls0_floor = self._get_floors(confidence)
            n_hyps = int(
                self._lib.sparrow_cpu_int8_infer(
                    self._c_ops,
                    self._n_ops,
                    ctypes.byref(self._td),
                    self._blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    self._arena.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self.n_threads,
                    float(confidence),
                    float(l_floor),
                    float(s_floor),
                    float(cls0_floor),
                    int(max_modes),
                    int(pre_cand_cap),
                    2,
                    1.0,
                    1.0,
                    0,
                    0,
                    int(getattr(self, "in_w", 640)),
                    int(getattr(self, "in_h", 640)),
                    self._out_hyps.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    self._out_roi_xywh.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._out_mask_offs.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    self._out_mask_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    self._mask_buf_cap,
                    None,
                    0,
                )
            )
            if n_hyps <= 0:
                return np.zeros((0, 38), dtype=np.float32)
            return self._out_hyps[:n_hyps].copy()

    def debug_get_cls0_max(self) -> np.ndarray:
        ih = getattr(self, "in_h", 640)
        iw = getattr(self, "in_w", 640)
        n_anch = (ih // 8) * (iw // 8) + (ih // 16) * (iw // 16) + (ih // 32) * (iw // 32)
        off = self._td.cls0_max_off
        return np.frombuffer(self._arena[off : off + n_anch * 4], dtype=np.float32).copy()


def _pack_f16c_weights(
    w_out_in: np.ndarray,
    bias_f32: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack `[N, K]` weights into L1/L2-compact aligned IEEE FP16 `[N // 16, K, 16]` tiles."""
    w16 = np.asarray(w_out_in, dtype=np.float16)
    n_out, k_in = w16.shape
    assert n_out % 16 == 0, f"Invalid FP16 packed output channels {n_out}"
    w_packed = np.ascontiguousarray(w16.reshape(n_out // 16, 16, k_in).transpose(0, 2, 1))
    b_out = None if bias_f32 is None else np.ascontiguousarray(bias_f32, dtype=np.float32)
    return w_packed, b_out


def _pack_dyn_i8_weights(
    w_out_in: np.ndarray,
    bias_f32: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Pack `[N, K]` weights into per-channel symmetric int8 `[N // 16, ceil(K/4), 16, 4]` + `(w_scale, w_zp_i32)`."""
    w64 = np.asarray(w_out_in, dtype=np.float64)
    n_out, k_in = w64.shape
    assert n_out % 16 == 0, f"Invalid DynINT8 packed output channels {n_out}"
    k_pad = ((k_in + 3) // 4) * 4
    k4 = k_pad // 4
    if k_pad > k_in:
        w_pad = np.zeros((n_out, k_pad), dtype=np.float64)
        w_pad[:, :k_in] = w64
        w64 = w_pad
    w_scale = (np.maximum(np.max(np.abs(w64), axis=1), 1.0e-10) / 127.0).astype(np.float32)
    w_i8 = np.clip(np.rint(w64 / w_scale.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    w_zp_i32 = (-128 * w_i8.astype(np.int64).sum(axis=1)).astype(np.int32)
    w_packed = np.ascontiguousarray(w_i8.reshape(n_out // 16, 16, k4, 4).transpose(0, 2, 1, 3))
    sc_zp_bytes = np.ascontiguousarray(w_scale).tobytes() + np.ascontiguousarray(w_zp_i32).tobytes()
    sc_zp = np.frombuffer(sc_zp_bytes, dtype=np.uint8).copy()
    b_out = None if bias_f32 is None else np.ascontiguousarray(bias_f32, dtype=np.float32)
    return w_packed, sc_zp, b_out


class SparrowCpuFloatEngine(SparrowCpuInt8Engine):
    """Zero-loss bare-metal C++17 AVX-512 / AVX2 / NEON Exact-FP32 CPU Engine (S1 & S2).

    Pre-packs weights in cache-blocked IEEE FP16 `[N // 16, K, 16]` tiles (or W8A8 dynamic
    INT8 in `SparrowCpuDynamicInt8Engine`), runs L1-unpacked AVX-512 / AVX2 / ARM64 NEON
    microkernels with zero-halo DW->PW fusion, DualTowers split output, zero-copy uint8 HWC
    Stem0, coalescing best-fit arena, and parallel 2-pass Vernier/Solver + ROI masks.
    """

    def __init__(
        self,
        model: nn.Module,
        n_threads: int = 8,
        in_hw: tuple[int, int] = (640, 640),
        certified_margin: float | None = None,
        solver_margin: float = 1.20,
        cls0_margin: float = 2.65,
        use_dyn_int8: bool = False,
    ) -> None:
        self._lib = _load_cpu_int8_lib()
        self.n_threads = int(n_threads)
        self.in_h = int(in_hw[0])
        self.in_w = int(in_hw[1])
        self.certified_margin = certified_margin
        self.solver_margin = float(solver_margin)
        self.cls0_margin = float(cls0_margin)
        self.use_dyn_int8 = bool(use_dyn_int8)
        self._floor_cache = {}
        self._infer_lock = threading.Lock()

        if not hasattr(model, "_deploy_inv_std"):
            m_work = copy.deepcopy(model).cpu().float().eval()
            if hasattr(m_work, "canonicalize_scaffolds"):
                m_work.canonicalize_scaffolds()
            dep = m_work.deploy(default_size=max(self.in_h, self.in_w))
        else:
            if not isinstance(model.head, DeployedNextHead):
                raise ValueError(
                    "Pass either a raw SparrowNext model or model.deploy() (prior to GPU upgrade_deployed_next)."
                )
            dep = model
        dep = dep.cpu().float().eval()

        self._build_float_engine(dep, in_h=self.in_h, in_w=self.in_w, use_dyn_int8=self.use_dyn_int8)

        self._out_dets = np.zeros((100, 6), dtype=np.float32)
        self._out_hyps = np.zeros((256, 38), dtype=np.float32)
        self._out_roi_xywh = np.zeros((100, 4), dtype=np.int32)
        self._out_mask_offs = np.zeros((101,), dtype=np.int32)
        self._mask_buf_cap = max(16 * 1024 * 1024, self.in_h * self.in_w * 8)
        self._out_mask_buf = np.empty((self._mask_buf_cap,), dtype=np.uint8)

    def _build_float_engine(
        self,
        dep: nn.Module,
        in_h: int = 640,
        in_w: int = 640,
        use_dyn_int8: bool = False,
    ) -> None:
        blob = _BlobWriter()
        ops_spec: list[dict] = []
        buf_sizes: dict[str, int] = {}

        def def_buf(name: str, nbytes: int) -> str:
            buf_sizes[name] = ((int(nbytes) + 63) // 64) * 64
            return name

        def add_op(**kw) -> None:
            ops_spec.append(kw)

        bb = dep.backbone
        fus = dep.fusion
        pg = dep.proto_gen
        hd = dep.head

        h2, w2 = in_h // 2, in_w // 2
        h4, w4 = in_h // 4, in_w // 4

        # 1. Stem[0]: [3, in_h, in_w] -> NHWC float32 [h2, w2, s0_ch]
        s0_conv = _unwrap_conv(bb.stem[0])
        s0_ch = int(s0_conv.out_channels)
        s0_meta = np.concatenate(
            [
                dep._deploy_inv_std.view(3).numpy().astype(np.float32),
                dep._deploy_neg_mean_std.view(3).numpy().astype(np.float32),
            ]
        )
        s0_w = s0_conv.weight.detach().permute(1, 2, 3, 0).reshape(27, s0_ch).numpy().astype(np.float32)
        s0_b = s0_conv.bias.detach().numpy().astype(np.float32)
        def_buf("stem0", h2 * w2 * s0_ch * 4)
        add_op(
            kind=OP_STEM0_F32, H=h2, W=w2, C_in=3, C_out=s0_ch, K_sz=3, stride=2,
            dst="stem0", w_off=blob.add(s0_w), bi_off=blob.add(s0_b), extra_w_off=blob.add(s0_meta),
            out_mode=OUT_F32, has_silu=1,
        )

        def emit_f16c(
            kind: int,
            H: int,
            W: int,
            src: str,
            dst: str,
            w_2d: np.ndarray,
            b_1d: np.ndarray | None,
            has_silu: int,
            out_mode: int = OUT_F32,
            x_stride: int | None = None,
            x_ch_off: int = 0,
            y_stride: int | None = None,
            stride: int = 1,
            res1: str | None = None,
            res2: str | None = None,
            up2x: str | None = None,
            aux_dst: str | None = None,
            extra_w_off: int = -1,
            src2: str | None = None,
            c_in2: int = 0,
            x2_stride: int | None = None,
            x2_ch_off: int = 0,
            split_dst2: str | None = None,
            split_nb: int = 0,
            force_f16c: bool = False,
        ) -> None:
            n_out, k_tot = w_2d.shape
            c_in = k_tot // 9 if kind == OP_CONV3X3_F16C else (k_tot // 4 if kind == OP_CONV2X2_S2_F16C else (k_tot - int(c_in2)))
            dyn = bool(use_dyn_int8 and (not force_f16c) and out_mode not in (OUT_CLS0_F32, OUT_F32_ADD_MAP))
            if dyn:
                eff_kind = {
                    OP_PW_F16C: OP_PW_DYN_I8,
                    OP_CONV3X3_F16C: OP_CONV3X3_DYN_I8,
                    OP_CONV2X2_S2_F16C: OP_CONV2X2_S2_DYN_I8,
                }[kind]
                wp, sc_zp, bi = _pack_dyn_i8_weights(w_2d, b_1d)
                sc_off = blob.add(sc_zp)
            else:
                eff_kind = kind
                wp, bi = _pack_f16c_weights(w_2d, b_1d)
                sc_off = -1

            if split_dst2 is not None:
                split_nb_eff = int(split_nb)
                c_main = split_nb_eff * 16
                ys = c_main if y_stride is None else int(y_stride)
                c_split2 = n_out - c_main
                if dst not in buf_sizes:
                    def_buf(dst, H * W * ys * 4)
                if split_dst2 not in buf_sizes:
                    def_buf(split_dst2, H * W * c_split2 * 4)
            else:
                split_nb_eff = 0
                ys = n_out if y_stride is None else int(y_stride)
                if dst not in buf_sizes:
                    def_buf(dst, H * W * ys * 4)

            add_op(
                kind=eff_kind, H=H, W=W, C_in=c_in, C_out=n_out,
                K_sz=(3 if kind == OP_CONV3X3_F16C else (2 if kind == OP_CONV2X2_S2_F16C else 1)),
                stride=stride, x_stride=(c_in if x_stride is None else x_stride), x_ch_off=x_ch_off,
                y_stride=ys, src=src, dst=dst, res1=res1, res2=res2, up2x=up2x, aux_dst=aux_dst,
                aux2_src=src2, c_in2=int(c_in2), x2_stride=(int(c_in2) if x2_stride is None else int(x2_stride)),
                x2_ch_off=int(x2_ch_off), w_off=blob.add(wp), sc_off=sc_off,
                bi_off=(-1 if bi is None else blob.add(bi)),
                extra_w_off=extra_w_off, out_mode=out_mode, has_silu=has_silu,
                split_dst2=split_dst2, split_nb=split_nb_eff,
            )

        def emit_dw_f32(
            H_out: int,
            W_out: int,
            src: str,
            dst: str,
            conv: nn.Conv2d,
            has_silu: int,
            out_mode: int = OUT_F32,
        ) -> None:
            c_out = conv.out_channels
            k_sz = conv.kernel_size[0]
            st = conv.stride[0]
            w_taps = conv.weight.detach().reshape(c_out, k_sz * k_sz).t().contiguous().numpy().astype(np.float32)
            b_1d = None if conv.bias is None else conv.bias.detach().numpy().astype(np.float32)
            if dst not in buf_sizes:
                def_buf(dst, H_out * W_out * c_out * 4)
            add_op(
                kind=OP_DW_F32, H=H_out, W=W_out, C_in=c_out, C_out=c_out, K_sz=k_sz, stride=st,
                src=src, dst=dst, w_off=blob.add(w_taps), bi_off=(-1 if b_1d is None else blob.add(b_1d)),
                out_mode=out_mode, has_silu=has_silu,
            )

        def emit_dwpw(
            H_out: int,
            W_out: int,
            src: str,
            dst: str,
            dw_conv: nn.Conv2d,
            pw_w_2d: np.ndarray,
            pw_b_1d: np.ndarray | None,
            dw_has_silu: int,
            pw_has_silu: int,
            out_mode: int = OUT_F32,
            x_ch_off: int = 0,
            res1: str | None = None,
            res2: str | None = None,
            up2x: str | None = None,
            aux_dst: str | None = None,
            extra_w_off: int = -1,
            dw_save: str | None = None,
            force_f16c: bool = False,
        ) -> None:
            c_mid = dw_conv.out_channels
            k_sz = dw_conv.kernel_size[0]
            st = dw_conv.stride[0]
            dw_w_taps = dw_conv.weight.detach().reshape(c_mid, k_sz * k_sz).t().contiguous().numpy().astype(np.float32)
            dw_b = None if dw_conv.bias is None else dw_conv.bias.detach().numpy().astype(np.float32)
            n_out, k_pw = pw_w_2d.shape
            assert k_pw == c_mid, f"DW->PW mismatch: {k_pw} vs {c_mid}"
            dyn = bool(use_dyn_int8 and (not force_f16c) and out_mode not in (OUT_CLS0_F32, OUT_F32_ADD_MAP))
            if dyn:
                eff_kind = OP_DWPW_DYN_I8
                wp, sc_zp, bi = _pack_dyn_i8_weights(pw_w_2d, pw_b_1d)
                sc_off = blob.add(sc_zp)
            else:
                eff_kind = OP_DWPW_F16C
                wp, bi = _pack_f16c_weights(pw_w_2d, pw_b_1d)
                sc_off = -1
            if dst not in buf_sizes:
                def_buf(dst, H_out * W_out * n_out * 4)
            if dw_save is not None and dw_save not in buf_sizes:
                def_buf(dw_save, H_out * W_out * c_mid * 4)
            add_op(
                kind=eff_kind, H=H_out, W=W_out, C_in=c_mid, C_out=n_out, K_sz=k_sz, stride=st,
                x_stride=c_mid, x_ch_off=x_ch_off, y_stride=n_out,
                src=src, dst=dst, res1=res1, res2=res2, up2x=up2x, aux_dst=aux_dst,
                w_off=blob.add(wp), sc_off=sc_off, bi_off=(-1 if bi is None else blob.add(bi)),
                extra_w_off=extra_w_off, out_mode=out_mode, has_silu=pw_has_silu,
                dw_w_off=blob.add(dw_w_taps), dw_bi_off=(-1 if dw_b is None else blob.add(dw_b)),
                dw_save=dw_save, dw_has_silu=int(dw_has_silu),
            )

        # 2. Stem[1]: [h2, w2, s0_ch] -> [h4, w4, s1_ch]
        s1_conv = _unwrap_conv(bb.stem[1])
        s1_ch = int(s1_conv.out_channels)
        s1_w_2d = s1_conv.weight.detach().permute(0, 2, 3, 1).reshape(s1_ch, 9 * s0_ch).numpy()
        emit_f16c(OP_CONV3X3_F16C, h4, w4, "stem0", "stem1", s1_w_2d, s1_conv.bias.detach().numpy(), has_silu=1, x_stride=s0_ch, stride=2)

        # 3. Backbone stages + Global RoPE Context
        cur = "stem1"
        stage_hws = [(in_h // 4, in_w // 4), (in_h // 8, in_w // 8), (in_h // 16, in_w // 16), (in_h // 32, in_w // 32)]
        map_names: list[str] = []
        for lvl, stg in enumerate(bb.stages):
            H, W = stage_hws[lvl]
            if lvl > 0:
                dw_c = _unwrap_conv(bb.down[lvl - 1][0])
                pw_c = _unwrap_conv(bb.down[lvl - 1][1])
                pw_name = f"down{lvl - 1}_pw"
                emit_dwpw(
                    H, W, cur, pw_name, dw_c,
                    pw_c.weight.detach().reshape(pw_c.out_channels, pw_c.in_channels).numpy(),
                    pw_c.bias.detach().numpy(), dw_has_silu=1, pw_has_silu=1,
                )
                cur = pw_name

            for bi, blk in enumerate(stg):
                c0 = _unwrap_conv(blk.layers[0])
                c1 = _unwrap_conv(blk.layers[1])
                c2_b = _unwrap_conv(blk.layers[2])
                n0 = f"stg{lvl}_b{bi}_pw0"
                n2 = f"stg{lvl}_b{bi}_out"
                emit_f16c(
                    OP_PW_F16C, H, W, cur, n0,
                    c0.weight.detach().reshape(c0.out_channels, c0.in_channels).numpy(),
                    c0.bias.detach().numpy(), has_silu=1,
                )
                emit_dwpw(
                    H, W, n0, n2, c1,
                    c2_b.weight.detach().reshape(c2_b.out_channels, c2_b.in_channels).numpy(),
                    c2_b.bias.detach().numpy(), dw_has_silu=1, pw_has_silu=0, res1=cur,
                )
                cur = n2

            if lvl >= 2:
                ci = lvl - 2
                ctx = bb.context[ci]
                c_ch = _unwrap_conv(ctx.cpe).out_channels
                attn_dim = int(ctx.dimension)
                kv_s = ctx.kv_stride
                Hk, Wk = (H + kv_s - 1) // kv_s, (W + kv_s - 1) // kv_s

                cpe_f32 = f"ctx{ci}_xcpe_f32"
                emit_dw_f32(H, W, cur, cpe_f32, _unwrap_conv(ctx.cpe), has_silu=0, out_mode=OUT_CPE_F32)

                z_name = f"ctx{ci}_z"
                zp_name = f"ctx{ci}_zpool" if kv_s > 1 else z_name
                def_buf(z_name, H * W * c_ch * 4)
                if kv_s > 1:
                    def_buf(zp_name, Hk * Wk * c_ch * 4)
                add_op(
                    kind=OP_GN_POOL_F32, H=H, W=W, C_in=c_ch, C_out=c_ch, stride=kv_s,
                    src=cpe_f32, dst=z_name, aux_dst=(zp_name if kv_s > 1 else None),
                    x_scale=float(ctx.norm.eps),
                )

                gamma = ctx.norm.weight.detach().double().numpy()
                beta = ctx.norm.bias.detach().double().numpy()

                def fold_gn_conv(conv_mod: nn.Conv2d) -> tuple[np.ndarray, np.ndarray]:
                    w64 = conv_mod.weight.detach().double().reshape(conv_mod.out_channels, conv_mod.in_channels).numpy()
                    b64 = (
                        np.zeros(conv_mod.out_channels, dtype=np.float64)
                        if conv_mod.bias is None
                        else conv_mod.bias.detach().double().numpy()
                    )
                    return (w64 * gamma[None, :]).astype(np.float32), (b64 + w64 @ beta).astype(np.float32)

                qw, qb = fold_gn_conv(ctx.query)
                kvw, kvb = fold_gn_conv(ctx.key_value)
                q_buf = f"ctx{ci}_q_f32"
                k_buf = f"ctx{ci}_k_f32"
                v_buf = f"ctx{ci}_v_f32"
                emit_f16c(OP_PW_F16C, H, W, z_name, q_buf, qw, qb, has_silu=0)
                emit_f16c(OP_PW_F16C, Hk, Wk, zp_name, k_buf, kvw[:attn_dim], kvb[:attn_dim], has_silu=0)
                emit_f16c(OP_PW_F16C, Hk, Wk, zp_name, v_buf, kvw[attn_dim:], kvb[attn_dim:], has_silu=0)

                attn_scale = 1.0 / math.sqrt(float(ctx.head_dim))
                if (H, W) == getattr(ctx, "default_hw", None) and getattr(ctx, "cos_k0", None) is not None and ctx.cos_k0.shape[-2] == Hk * Wk:
                    cq_t, sq_t = ctx.cos_q0[0, 0], ctx.sin_q0[0, 0]
                    ck_t, sk_t = ctx.cos_k0[0, 0], ctx.sin_k0[0, 0]
                else:
                    sq_full, cq_full = ctx._build_rope(H, W, ctx.inv_freq)
                    sk_full, ck_full = ctx._build_rope(Hk, Wk, ctx.inv_freq)
                    cq_t, sq_t = cq_full[0, 0], sq_full[0, 0]
                    ck_t, sk_t = ck_full[0, 0], sk_full[0, 0]
                cq = (cq_t.detach().numpy() * attn_scale).astype(np.float32)
                sq = (sq_t.detach().numpy() * attn_scale).astype(np.float32)
                sq[:, :16] = -sq[:, :16]
                ck = ck_t.detach().numpy().astype(np.float32)
                sk = sk_t.detach().numpy().astype(np.float32)
                sk[:, :16] = -sk[:, :16]
                rope_blob = np.concatenate([cq.ravel(), sq.ravel(), ck.ravel(), sk.ravel()])

                val_f32 = f"ctx{ci}_val"
                def_buf(val_f32, H * W * attn_dim * 4)
                add_op(
                    kind=OP_ROPE_ATTN_F32, H=H, W=W, C_in=attn_dim, C_out=attn_dim, K_sz=Hk * Wk,
                    src=q_buf, res1=k_buf, res2=v_buf, dst=val_f32, extra_w_off=blob.add(rope_blob),
                )

                xattn = f"ctx{ci}_xattn"
                proj_c = _unwrap_conv(ctx.project)
                emit_f16c(
                    OP_PW_F16C, H, W, val_f32, xattn,
                    proj_c.weight.detach().reshape(c_ch, attn_dim).numpy(),
                    None if proj_c.bias is None else proj_c.bias.detach().numpy(),
                    has_silu=0, res1=cpe_f32,
                )

                ffn0 = _unwrap_conv(ctx.ffn[0])
                ffn1 = _unwrap_conv(ctx.ffn[1])
                ffn2 = _unwrap_conv(ctx.ffn[2])
                fn0 = f"ctx{ci}_ffn0"
                fn2 = f"ctx{ci}_out"
                emit_f16c(OP_PW_F16C, H, W, xattn, fn0, ffn0.weight.detach().reshape(ffn0.out_channels, ffn0.in_channels).numpy(), ffn0.bias.detach().numpy(), has_silu=1)
                emit_dwpw(
                    H, W, fn0, fn2, ffn1,
                    ffn2.weight.detach().reshape(ffn2.out_channels, ffn2.in_channels).numpy(),
                    None if ffn2.bias is None else ffn2.bias.detach().numpy(),
                    dw_has_silu=1, pw_has_silu=0, res1=xattn,
                )
                cur = fn2

            map_names.append(cur)

        c2_n, c3_n, c4_n, c5_n = map_names
        (h_c2, w_c2), (h_c3, w_c3), (h_c4, w_c4), (h_c5, w_c5) = stage_hws

        # 4. Unshuffle-Free NextBiFPN
        def emit_prb_f32(tag: str, H: int, W: int, xin: str, blk: nn.Module) -> str:
            p = int(blk.partial)
            sp_c = _unwrap_conv(blk.spatial)
            m0_c = _unwrap_conv(blk.mix[0])
            m1_c = _unwrap_conv(blk.mix[1])
            c_tot = int(m0_c.in_channels)
            hid = int(m0_c.out_channels)
            sa_n = f"{tag}_sa"
            m0_n = f"{tag}_m0"
            out_n = f"{tag}_out"

            sp_w = sp_c.weight.detach().permute(0, 2, 3, 1).reshape(p, 9 * p).numpy()
            emit_f16c(OP_CONV3X3_F16C, H, W, xin, sa_n, sp_w, sp_c.bias.detach().numpy(), has_silu=1, x_stride=c_tot, x_ch_off=0)

            w0 = m0_c.weight.detach().reshape(hid, c_tot).numpy()
            emit_f16c(
                OP_PW_F16C, H, W, sa_n, m0_n, w0, m0_c.bias.detach().numpy(),
                has_silu=1, src2=xin, c_in2=c_tot - p, x2_stride=c_tot, x2_ch_off=p,
            )

            w1 = m1_c.weight.detach().reshape(c_tot, hid).numpy()
            emit_f16c(OP_PW_F16C, H, W, m0_n, out_n, w1, m1_c.bias.detach().numpy(), has_silu=0, res1=xin)
            return out_n

        p5_in_c = _unwrap_conv(fus.p5_in)
        neck_ch = int(p5_in_c.out_channels)
        emit_f16c(OP_PW_F16C, h_c5, w_c5, c5_n, "fus_p5_0", p5_in_c.weight.detach().reshape(neck_ch, p5_in_c.in_channels).numpy(), p5_in_c.bias.detach().numpy(), has_silu=1)
        p5_n = emit_prb_f32("fus_top2", h_c5, w_c5, "fus_p5_0", fus.top[2])

        p4_in_c = _unwrap_conv(fus.p4_in)
        emit_f16c(OP_PW_F16C, h_c4, w_c4, c4_n, "fus_p4_0", p4_in_c.weight.detach().reshape(neck_ch, p4_in_c.in_channels).numpy(), p4_in_c.bias.detach().numpy(), has_silu=1)

        def_buf("fus_t1_in", h_c4 * w_c4 * neck_ch * 4)
        add_op(kind=OP_ADD_UP2X_F32, H=h_c4, W=w_c4, C_in=neck_ch, C_out=neck_ch, src="fus_p4_0", up2x=p5_n, dst="fus_t1_in")
        p4_n = emit_prb_f32("fus_top1", h_c4, w_c4, "fus_t1_in", fus.top[1])

        c2r_c = _unwrap_conv(fus.c2_reduce)
        c2r_ch = int(c2r_c.out_channels)
        c2r_pad = ((c2r_ch + 15) // 16) * 16
        c2r_w_pad = np.zeros((c2r_pad, c2r_c.in_channels), dtype=np.float32)
        c2r_w_pad[:c2r_ch] = c2r_c.weight.detach().reshape(c2r_ch, c2r_c.in_channels).numpy()
        c2r_b_pad = np.zeros((c2r_pad,), dtype=np.float32)
        c2r_b_pad[:c2r_ch] = c2r_c.bias.detach().numpy()
        emit_f16c(OP_PW_F16C, h_c2, w_c2, c2_n, "fus_c2r", c2r_w_pad, c2r_b_pad, has_silu=1)

        p3_in_c = _unwrap_conv(fus.p3_in)
        c3_ch = int(p3_in_c.in_channels) - 4 * c2r_ch
        p3_w = p3_in_c.weight.detach().numpy()
        emit_f16c(OP_PW_F16C, h_c3, w_c3, c3_n, "fus_p3_part", p3_w[:, :c3_ch, 0, 0], p3_in_c.bias.detach().numpy(), has_silu=0)

        w_c2_2x2 = p3_w[:, c3_ch:, 0, 0].reshape(neck_ch, c2r_ch, 2, 2).transpose(0, 2, 3, 1).reshape(neck_ch, 4 * c2r_ch)
        emit_f16c(
            OP_CONV2X2_S2_F16C, h_c3, w_c3, "fus_c2r", "fus_t0_in", w_c2_2x2, None,
            has_silu=3, x_stride=c2r_pad, stride=2, res1="fus_p3_part", up2x=p4_n,
        )
        p3_n = emit_prb_f32("fus_top0", h_c3, w_c3, "fus_t0_in", fus.top[0])

        d0_pw = _unwrap_conv(fus.down[0][1])
        emit_dwpw(
            h_c4, w_c4, p3_n, "fus_b0_in", _unwrap_conv(fus.down[0][0]),
            d0_pw.weight.detach().reshape(neck_ch, neck_ch).numpy(), d0_pw.bias.detach().numpy(),
            dw_has_silu=1, pw_has_silu=2, res1=p4_n, res2="fus_p4_0",
        )
        p4_out_n = emit_prb_f32("fus_bot0", h_c4, w_c4, "fus_b0_in", fus.bottom[0])

        d1_pw = _unwrap_conv(fus.down[1][1])
        emit_dwpw(
            h_c5, w_c5, p4_out_n, "fus_b1_in", _unwrap_conv(fus.down[1][0]),
            d1_pw.weight.detach().reshape(neck_ch, neck_ch).numpy(), d1_pw.bias.detach().numpy(),
            dw_has_silu=1, pw_has_silu=2, res1=p5_n, res2="fus_p5_0",
        )
        p5_out_n = emit_prb_f32("fus_bot1", h_c5, w_c5, "fus_b1_in", fus.bottom[1])
        feat_names = (p3_n, p4_out_n, p5_out_n)

        # 5. ProtoGenerator
        p4c = _unwrap_conv(pg.p4_ctx)
        pg_hid = int(p4c.out_channels)
        if pg.p5_ctx is not None:
            p5c0 = _unwrap_conv(pg.p5_ctx[0])
            p5c1 = _unwrap_conv(pg.p5_ctx[1])
            emit_f16c(OP_PW_F16C, h_c5, w_c5, p5_out_n, "pg_p5_0", p5c0.weight.detach().reshape(pg_hid, neck_ch).numpy(), p5c0.bias.detach().numpy(), has_silu=1)
            emit_f16c(OP_PW_F16C, h_c5, w_c5, "pg_p5_0", "pg_p5_1", p5c1.weight.detach().reshape(pg_hid, pg_hid).numpy(), p5c1.bias.detach().numpy(), has_silu=0)
            emit_f16c(OP_PW_F16C, h_c4, w_c4, p4_out_n, "pg_p4_feat", p4c.weight.detach().reshape(pg_hid, neck_ch).numpy(), p4c.bias.detach().numpy(), has_silu=2, up2x="pg_p5_1")
        else:
            emit_f16c(OP_PW_F16C, h_c4, w_c4, p4_out_n, "pg_p4_feat", p4c.weight.detach().reshape(pg_hid, neck_ch).numpy(), p4c.bias.detach().numpy(), has_silu=1)

        p3c = _unwrap_conv(pg.p3_ctx)
        emit_f16c(OP_PW_F16C, h_c3, w_c3, p3_n, "pg_ctx80", p3c.weight.detach().reshape(pg_hid, neck_ch).numpy(), p3c.bias.detach().numpy(), has_silu=2, up2x="pg_p4_feat")

        detc = _unwrap_conv(pg.detail)
        emit_f16c(OP_PW_F16C, h_c2, w_c2, c2_n, "pg_fused", detc.weight.detach().reshape(detc.out_channels, detc.in_channels).numpy(), detc.bias.detach().numpy(), has_silu=2, up2x="pg_ctx80")

        r1c = _unwrap_conv(pg.refine[1])
        emit_dwpw(h_c2, w_c2, "pg_fused", "pg_r1", _unwrap_conv(pg.refine[0]), r1c.weight.detach().reshape(pg_hid, pg_hid).numpy(), r1c.bias.detach().numpy(), dw_has_silu=1, pw_has_silu=1)
        r3c = _unwrap_conv(pg.refine[3])
        emit_dwpw(h_c2, w_c2, "pg_r1", "pg_r3", _unwrap_conv(pg.refine[2]), r3c.weight.detach().reshape(pg_hid, pg_hid).numpy(), r3c.bias.detach().numpy(), dw_has_silu=1, pw_has_silu=1)

        prev_pg_n = "pg_r3"
        ref_kids_f = list(pg.refine.children())
        for ri, r_blk in enumerate(ref_kids_f[4:-2] if (len(ref_kids_f) >= 6 and isinstance(ref_kids_f[-2], ProtoResBlock)) else ref_kids_f[4:-1]):
            if isinstance(r_blk, ProtoResBlock):
                rout_n = f"pg_res{ri}"
                rpw = _unwrap_conv(r_blk.pw)
                emit_dwpw(
                    h_c2, w_c2, prev_pg_n, rout_n, _unwrap_conv(r_blk.dw),
                    rpw.weight.detach().reshape(rpw.out_channels, rpw.in_channels).numpy(),
                    None if rpw.bias is None else rpw.bias.detach().numpy(),
                    dw_has_silu=1, pw_has_silu=0, res1=prev_pg_n,
                )
                prev_pg_n = rout_n

        r_last = _unwrap_conv(ref_kids_f[-1])
        if (h_c2, w_c2) == getattr(pg, "default_hw", (h_c2, w_c2)):
            cb_t = pg.coord_basis0[0]
        else:
            coords_hw = pg._build_coords(h_c2, w_c2, pg.coord_proj.weight.device, pg.coord_proj.weight.dtype)
            cb_t = pg.coord_proj(coords_hw)[0]
        cb_nhwc = cb_t.detach().permute(1, 2, 0).contiguous().numpy().astype(np.float32)
        if len(ref_kids_f) >= 6 and isinstance(ref_kids_f[-2], ProtoResBlock):
            last_ri = len(ref_kids_f) - 6
            last_blk_f: ProtoResBlock = ref_kids_f[-2]
            rdw_n = f"pg_res{last_ri}_dw"
            emit_dw_f32(h_c2, w_c2, prev_pg_n, rdw_n, _unwrap_conv(last_blk_f.dw), has_silu=1)
            rpw = _unwrap_conv(last_blk_f.pw)
            w_u64 = r_last.weight.detach().double().reshape(32, r_last.in_channels).numpy()
            b_u64 = np.zeros(32, dtype=np.float64) if r_last.bias is None else r_last.bias.detach().double().numpy()
            w_pw64 = rpw.weight.detach().double().reshape(rpw.out_channels, rpw.in_channels).numpy()
            b_pw64 = np.zeros(rpw.out_channels, dtype=np.float64) if rpw.bias is None else rpw.bias.detach().double().numpy()
            w_comb = np.concatenate([w_u64, w_u64 @ w_pw64], axis=1).astype(np.float32)
            b_comb = (b_u64 + w_u64 @ b_pw64).astype(np.float32)
            emit_f16c(
                OP_PW_F16C, h_c2, w_c2, prev_pg_n, "protos_f32",
                w_comb, b_comb, has_silu=0, out_mode=OUT_F32_ADD_MAP, extra_w_off=blob.add(cb_nhwc),
                src2=rdw_n, c_in2=int(rpw.in_channels), x2_stride=int(rpw.in_channels), x2_ch_off=0,
            )
        else:
            emit_f16c(
                OP_PW_F16C, h_c2, w_c2, prev_pg_n, "protos_f32",
                r_last.weight.detach().reshape(32, r_last.in_channels).numpy(),
                None if r_last.bias is None else r_last.bias.detach().numpy(),
                has_silu=0, out_mode=OUT_F32_ADD_MAP, extra_w_off=blob.add(cb_nhwc),
            )

        # 6. Disjoint Dual Towers (contiguous CLS then GEO streams) + True-Bias cls0 + Padded geo_reduce
        c_hid = int(hd.c_hid)
        c_coef = int(hd.c_coef)
        n_cls = int(hd.num_classes)
        n_cls_pad = ((n_cls + 15) // 16) * 16
        lvl_hws = [(in_h // 8, in_w // 8), (in_h // 16, in_w // 16), (in_h // 32, in_w // 32)]
        a0, a1, a2 = (h_i * w_i for h_i, w_i in lvl_hws)
        n_anch = a0 + a1 + a2
        n_anch_even = (n_anch + 1) & ~1
        anch_offs = (0, a0, a0 + a1)
        def_buf("cls0_max_all", n_anch * 4)
        def_buf("cls0_all", n_anch * n_cls_pad * 4)

        for l in range(3):
            H, W = lvl_hws[l]
            dt = hd.dual_towers[l]
            t0_c: nn.Conv2d = dt[0]
            t1_c: nn.Conv2d = dt[2]
            t2_c: nn.Conv2d = dt[4]
            t3_c: nn.Conv2d = dt[6]
            in_ch_dt = int(t0_c.in_channels)
            t0_w = t0_c.weight.detach().reshape(2 * c_hid, in_ch_dt).numpy()
            t0_b_c = None if t0_c.bias is None else t0_c.bias.detach()[:c_hid].numpy()
            t0_b_g = None if t0_c.bias is None else t0_c.bias.detach()[c_hid:].numpy()

            t1_cls = nn.Conv2d(
                c_hid, c_hid, int(t1_c.kernel_size[0]), padding=int(t1_c.padding[0]),
                groups=c_hid, bias=(t1_c.bias is not None),
            )
            t1_cls.weight.data.copy_(t1_c.weight.data[:c_hid])
            if t1_c.bias is not None:
                t1_cls.bias.data.copy_(t1_c.bias.data[:c_hid])
            t3_cls = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=(t3_c.bias is not None))
            t3_cls.weight.data.copy_(t3_c.weight.data[:c_hid])
            if t3_c.bias is not None:
                t3_cls.bias.data.copy_(t3_c.bias.data[:c_hid])

            t0_b_full = None if t0_c.bias is None else t0_c.bias.detach().reshape(2 * c_hid).numpy()
            if (c_hid % 16) == 0:
                emit_f16c(
                    OP_PW_F16C, H, W, feat_names[l], f"hd{l}_t0c", t0_w, t0_b_full,
                    has_silu=1, y_stride=c_hid, split_dst2=f"hd{l}_t0g", split_nb=c_hid // 16,
                )
            else:
                emit_f16c(OP_PW_F16C, H, W, feat_names[l], f"hd{l}_t0c", t0_w[:c_hid], t0_b_c, has_silu=1)
                emit_f16c(OP_PW_F16C, H, W, feat_names[l], f"hd{l}_t0g", t0_w[c_hid:], t0_b_g, has_silu=1)

            emit_dwpw(
                H, W, f"hd{l}_t0c", f"hd{l}_t2c", t1_cls,
                t2_c.weight.detach()[:c_hid].reshape(c_hid, c_hid).numpy(),
                None if t2_c.bias is None else t2_c.bias.detach()[:c_hid].numpy(),
                dw_has_silu=1, pw_has_silu=1,
            )

            clr = hd.cls_readout[l]
            cls0_b_raw = getattr(hd, f"cls0_bias_{l}").detach().numpy().astype(np.float32)
            cls0_w_raw = clr.weight.detach()[c_coef:].reshape(n_cls, c_hid).numpy().astype(np.float32)
            cls0_w = np.zeros((n_cls_pad, c_hid), dtype=np.float32)
            cls0_b = np.full((n_cls_pad,), -1000.0, dtype=np.float32)
            cls0_w[:n_cls] = cls0_w_raw
            cls0_b[:n_cls] = cls0_b_raw
            emit_dwpw(
                H, W, f"hd{l}_t2c", f"hd{l}_cls0", t3_cls,
                cls0_w, cls0_b, dw_has_silu=1, pw_has_silu=0,
                out_mode=OUT_CLS0_F32, aux_dst=f"hd{l}_cmax", dw_save=f"hd{l}_ct", force_f16c=True,
            )

            t1_geo = nn.Conv2d(
                c_hid, c_hid, int(t1_c.kernel_size[0]), padding=int(t1_c.padding[0]),
                groups=c_hid, bias=(t1_c.bias is not None),
            )
            t1_geo.weight.data.copy_(t1_c.weight.data[c_hid:])
            if t1_c.bias is not None:
                t1_geo.bias.data.copy_(t1_c.bias.data[c_hid:])
            t3_geo = nn.Conv2d(c_hid, c_hid, 5, padding=2, groups=c_hid, bias=(t3_c.bias is not None))
            t3_geo.weight.data.copy_(t3_c.weight.data[c_hid:])
            if t3_c.bias is not None:
                t3_geo.bias.data.copy_(t3_c.bias.data[c_hid:])

            emit_dwpw(
                H, W, f"hd{l}_t0g", f"hd{l}_t2g", t1_geo,
                t2_c.weight.detach()[c_hid:].reshape(c_hid, c_hid).numpy(),
                None if t2_c.bias is None else t2_c.bias.detach()[c_hid:].numpy(),
                dw_has_silu=1, pw_has_silu=1,
            )

            ger = hd.geo_readout[l]
            gr_w_pad = np.zeros((16, c_hid), dtype=np.float32)
            gr_b_pad = np.zeros((16,), dtype=np.float32)
            if hd.vernier is not None:
                gr_w_pad[:12] = ger.weight.detach()[c_coef + 64 :].reshape(12, c_hid).numpy()
                gr_b_pad[:12] = ger.bias.detach()[c_coef + 64 :].numpy()
            emit_dwpw(
                H, W, f"hd{l}_t2g", f"hd{l}_gr", t3_geo,
                gr_w_pad, gr_b_pad, dw_has_silu=1, pw_has_silu=0, dw_save=f"hd{l}_gt", force_f16c=True,
            )

        # 7. Exact Lifetime Interval Arena Packer (reuses trunk RAM across stages & tail!)
        sub_aliases = {f"hd{l}_cmax" for l in range(3)} | {f"hd{l}_cls0" for l in range(3)}
        pinned = {
            "protos_f32",
            "cls0_max_all",
            "cls0_all",
            "hd0_ct", "hd1_ct", "hd2_ct",
            "hd0_gt", "hd1_gt", "hd2_gt",
            "hd0_gr", "hd1_gr", "hd2_gr",
        }
        n_ops = len(ops_spec)
        first_use: dict[str, int] = {}
        last_use: dict[str, int] = {}
        for idx, spec in enumerate(ops_spec):
            for k in ("dst", "aux_dst", "aux2_dst", "dw_save", "split_dst2"):
                bname = spec.get(k)
                if bname is not None:
                    canon = (
                        "cls0_max_all" if bname.endswith("_cmax") and bname.startswith("hd")
                        else ("cls0_all" if bname.endswith("_cls0") and bname.startswith("hd") else bname)
                    )
                    if canon not in first_use:
                        first_use[canon] = idx
            for k in ("src", "dst", "res1", "res2", "up2x", "aux_dst", "aux2_dst", "aux2_src", "dw_save", "split_dst2"):
                bname = spec.get(k)
                if bname is not None:
                    canon = (
                        "cls0_max_all" if bname.endswith("_cmax") and bname.startswith("hd")
                        else ("cls0_all" if bname.endswith("_cls0") and bname.startswith("hd") else bname)
                    )
                    last_use[canon] = idx

        tail_end_t = n_ops + 2
        for bname in pinned:
            if bname in first_use:
                last_use[bname] = tail_end_t
            else:
                first_use[bname] = n_ops
                last_use[bname] = tail_end_t

        def_buf(
            "_tail_scratch",
            n_anch * 4 + 2 * n_anch_even * 2 + 9216 * 4 + 9216 * c_coef * 4 + 1024 * c_coef * 4 + 1024 * 64 * 4 + 4096,
        )
        first_use["_tail_scratch"] = n_ops + 1
        last_use["_tail_scratch"] = tail_end_t

        intervals: list[tuple[int, int, int, str]] = []
        for bname, nbytes in buf_sizes.items():
            if bname in sub_aliases:
                continue
            sz64 = ((int(nbytes) + 63) // 64) * 64
            t0_b = first_use.get(bname, 0)
            t1_b = last_use.get(bname, t0_b)
            intervals.append((t0_b, t1_b, sz64, bname))

        # Place longest-lived / largest buffers first for minimal fragmentation
        intervals.sort(key=lambda x: (-x[2], -(x[1] - x[0]), x[0], x[3]))
        placed: list[tuple[int, int, int, int]] = []  # (off, off+sz, t0, t1)
        arena_offs: dict[str, int] = {}
        arena_top = 0

        for t0_b, t1_b, sz_b, bname in intervals:
            overlaps = sorted(
                (p_off, p_end)
                for p_off, p_end, pt0, pt1 in placed
                if pt0 <= t1_b and t0_b <= pt1
            )
            cand = 0
            for p_off, p_end in overlaps:
                if cand + sz_b <= p_off:
                    break
                if p_end > cand:
                    cand = p_end
            arena_offs[bname] = cand
            placed.append((cand, cand + sz_b, t0_b, t1_b))
            if cand + sz_b > arena_top:
                arena_top = cand + sz_b

        cmax_base = arena_offs["cls0_max_all"]
        cls0_base = arena_offs["cls0_all"]
        for l in range(3):
            arena_offs[f"hd{l}_cmax"] = cmax_base + anch_offs[l] * 4
            arena_offs[f"hd{l}_cls0"] = cls0_base + anch_offs[l] * n_cls_pad * 4
        tail_scratch_off = arena_offs["_tail_scratch"]
        c_ops = (_OpDescC * n_ops)()
        for idx, s in enumerate(ops_spec):
            op = c_ops[idx]
            op.kind = int(s["kind"])
            op.H = int(s["H"])
            op.W = int(s["W"])
            op.C_in = int(s.get("C_in", 0))
            op.C_out = int(s.get("C_out", 0))
            op.K_sz = int(s.get("K_sz", 1))
            op.stride = int(s.get("stride", 1))
            op.x_stride = int(s.get("x_stride", op.C_in))
            op.x_ch_off = int(s.get("x_ch_off", 0))
            op.y_stride = int(s.get("y_stride", op.C_out))
            op.src_off = arena_offs[s["src"]] if s.get("src") is not None else -1
            op.dst_off = arena_offs[s["dst"]]
            op.res1_off = arena_offs[s["res1"]] if s.get("res1") is not None else -1
            op.res2_off = arena_offs[s["res2"]] if s.get("res2") is not None else -1
            op.up2x_off = arena_offs[s["up2x"]] if s.get("up2x") is not None else -1
            op.aux_dst_off = arena_offs[s["aux_dst"]] if s.get("aux_dst") is not None else -1
            op.sc_off = int(s.get("sc_off", -1))
            if s.get("aux2_src") is not None:
                op.aux2_dst_off = arena_offs[s["aux2_src"]] + int(s.get("x2_ch_off", 0)) * 4
                op.x_zp = int(s.get("c_in2", 0))
                op.x2_stride = int(s.get("x2_stride", op.x_zp))
            else:
                op.aux2_dst_off = arena_offs[s["aux2_dst"]] if s.get("aux2_dst") is not None else -1
                op.x_zp = 0
                op.x2_stride = 0
            op.w_off = int(s.get("w_off", -1))
            op.bi_off = int(s.get("bi_off", -1))
            op.extra_w_off = int(s.get("extra_w_off", -1))
            op.out_mode = int(s.get("out_mode", OUT_F32))
            op.has_silu = int(s.get("has_silu", 0))
            op.x_scale = float(s.get("x_scale", 0.0))
            op.dw_w_off = int(s.get("dw_w_off", -1))
            op.dw_bi_off = int(s.get("dw_bi_off", -1))
            op.dw_save_off = arena_offs[s["dw_save"]] if s.get("dw_save") is not None else -1
            op.dw_has_silu = int(s.get("dw_has_silu", 0))
            op.split_dst2_off = arena_offs[s["split_dst2"]] if s.get("split_dst2") is not None else -1
            op.split_nb = int(s.get("split_nb", 0))

        # 8. Populate TailDesc
        td = _TailDescC()
        td.protos_off = arena_offs["protos_f32"]
        td.cls0_max_off = arena_offs["cls0_max_all"]
        td.tail_scratch_off = tail_scratch_off
        self._default_nms_iou = float(getattr(dep.config, "nms_iou", 0.6))
        td.nms_iou = self._default_nms_iou
        td.has_dual_silu_coef = 1 if hd.coef_neg_out is not None else 0
        td.c_hid = c_hid
        td.c_coef = c_coef
        td.is_float_engine = 1
        td.num_classes = n_cls
        td.cls0_stride = n_cls_pad
        td.in_h = int(in_h)
        td.in_w = int(in_w)

        def_hws = getattr(hd, "default_hws", None)
        for l in range(3):
            td.ct_off[l] = arena_offs[f"hd{l}_ct"]
            td.gt_off[l] = arena_offs[f"hd{l}_gt"]
            td.cls0_off[l] = arena_offs[f"hd{l}_cls0"]
            td.gr_off[l] = arena_offs[f"hd{l}_gr"]

            clr = hd.cls_readout[l]
            ger = hd.geo_readout[l]
            td.w_cbc_off[l] = blob.add(clr.weight.detach()[:c_coef].reshape(c_coef, c_hid).numpy().astype(np.float32))
            td.b_cbc_off[l] = blob.add(clr.bias.detach()[:c_coef].numpy().astype(np.float32))
            td.w_cbg_off[l] = blob.add(ger.weight.detach()[:c_coef].reshape(c_coef, c_hid).numpy().astype(np.float32))
            td.w_dfl0_off[l] = blob.add(ger.weight.detach()[c_coef : c_coef + 64].reshape(64, c_hid).numpy().astype(np.float32))
            td.b_dfl0_off[l] = blob.add(ger.bias.detach()[c_coef : c_coef + 64].numpy().astype(np.float32))
            td.w_cpb_off[l] = blob.add(hd.coef_proto_bn[l].weight.detach().reshape(c_coef, 32).numpy().astype(np.float32))

            cm_w = hd.coef_geom_bn[l].weight.detach()
            h_l, w_l = lvl_hws[l]
            if def_hws is not None and (h_l, w_l) == tuple(def_hws[l]):
                center_t = getattr(hd, f"center_{l}")
                xa0 = getattr(hd, f"xa_{l}")
                ya0 = getattr(hd, f"ya_{l}")
            else:
                center_t, xa0, ya0 = hd._build_grid(h_l, w_l, 8 * (2 ** l), cm_w.device)
            xy_hw2 = torch.cat((xa0[0], ya0[0]), dim=-1).double()
            xy_b_hw = (xy_hw2 @ cm_w[:, :2, 0, 0].double().t()).float().contiguous().numpy()
            td.xy_bias_off[l] = blob.add(xy_b_hw)
            td.w_cm8_off[l] = blob.add(cm_w[:, 2:, 0, 0].contiguous().numpy().astype(np.float32))

            cs_dw = _unwrap_conv(hd.coef_spatial[l][0])
            cs_pw = _unwrap_conv(hd.coef_spatial[l][1])
            td.cs_dw_w_off[l] = blob.add(cs_dw.weight.detach().reshape(c_coef, 9).t().contiguous().numpy().astype(np.float32))
            td.cs_dw_b_off[l] = blob.add(cs_dw.bias.detach().numpy().astype(np.float32))
            td.cs_pw_w_off[l] = blob.add(cs_pw.weight.detach().reshape(c_coef, c_coef).numpy().astype(np.float32))
            td.cs_pw_b_off[l] = blob.add(cs_pw.bias.detach().numpy().astype(np.float32))

            cr = hd.coef_readout[l]
            cr_b = cr.bias.detach().clone().numpy().astype(np.float32)
            cls0_b = getattr(hd, f"cls0_bias_{l}").detach().numpy().astype(np.float32)
            cr_b[32 : 32 + n_cls] = (cr_b[32 : 32 + n_cls].astype(np.float64) - cls0_b.astype(np.float64)).astype(np.float32)
            td.cr_w_off[l] = blob.add(cr.weight.detach().reshape(100 + n_cls, c_coef).numpy().astype(np.float32))
            td.cr_b_off[l] = blob.add(cr_b)

            if hd.coef_neg_out is not None:
                cn = hd.coef_neg_out[l]
                td.cneg_w_off[l] = blob.add(cn.weight.detach().reshape(32, c_coef).numpy().astype(np.float32))
                td.cneg_b_off[l] = blob.add(cn.bias.detach().numpy().astype(np.float32))
            else:
                td.cneg_w_off[l] = -1
                td.cneg_b_off[l] = -1

            td.center_off[l] = blob.add(center_t.detach().numpy().astype(np.float32))
            sc_l = hd.box_scale[l].detach().clamp(min=0.2, max=hd.scale_max[l]).reshape(4).numpy().astype(np.float32)
            for j in range(4):
                td.box_scale[l * 4 + j] = float(sc_l[j])

        v = hd.vernier
        td.v_passes = int(v.passes)
        td.v_bins = int(v.bins)
        td.v_sign_split = 1 if v.sign_split_dcls else 0
        td.v_h_edge = int(v.w_e0.shape[2])
        td.v_h_box = int(v.w_b0.shape[2])
        td.v_tau_off = blob.add(v.tau.detach().numpy().astype(np.float32))
        td.v_nu_off = blob.add(v.nu.detach().numpy().astype(np.float32))
        td.v_grid_off = blob.add(v.dfl_grid.detach().numpy().astype(np.float32))
        for l in range(3):
            td.v_w_pr_off[l] = blob.add(v.w_pr[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_pr_off[l] = blob.add(v.b_pr[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_e0_off[l] = blob.add(v.w_e0[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_e0_off[l] = blob.add(v.b_e0[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_e2_off[l] = blob.add(v.w_e2[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_e2_off[l] = blob.add(v.b_e2[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_b0_off[l] = blob.add(v.w_b0[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_b0_off[l] = blob.add(v.b_b0[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_b2_off[l] = blob.add(v.w_b2[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_b2_off[l] = blob.add(v.b_b2[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_vd_off[l] = blob.add(v.w_vd[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_vd_off[l] = blob.add(v.b_vd[l].detach().reshape(-1).numpy().astype(np.float32))
            td.v_w_ao_off[l] = blob.add(v.w_ao[l].detach().t().contiguous().numpy().astype(np.float32))
            td.v_b_ao_off[l] = blob.add(v.b_ao[l].detach().reshape(-1).numpy().astype(np.float32))

        s = hd.proto_solver
        if s is not None:
            td.s_passes = int(s.passes)
            td.s_sign_split = 1 if s.sign_split_dcls else 0
            td.s_has_gs = 1 if s.gs_scale is not None else 0
            td.s_c_hid = int(s.w_sp.shape[0])
            td.s_x_hid = int(s.hidden)
            td.s_gu_off = blob.add(s.grid_u.detach().numpy().astype(np.float32))
            td.s_gv_off = blob.add(s.grid_v.detach().numpy().astype(np.float32))
            td.s_gs_off = blob.add(s.gs_scale.detach().numpy().astype(np.float32)) if s.gs_scale is not None else -1
            td.s_w_sp_off = blob.add(s.w_sp.detach().numpy().astype(np.float32))
            td.s_w_spm_off = blob.add(s.w_spm.detach().numpy().astype(np.float32))
            td.s_w_c_off = blob.add(s.w_c.detach().numpy().astype(np.float32))
            td.s_w_rms_off = blob.add(s.w_rms.detach().numpy().astype(np.float32))
            td.s_b0_off = blob.add(s.b_0.detach().numpy().astype(np.float32))

            ct_ln: nn.LayerNorm = s.chan_tail[0]
            ct_lin: nn.Linear = s.chan_tail[2]
            td.s_ln_w_off = blob.add(ct_ln.weight.detach().numpy().astype(np.float32))
            td.s_ln_b_off = blob.add(ct_ln.bias.detach().numpy().astype(np.float32))
            td.s_ln_eps = float(ct_ln.eps)
            td.s_ct_w_off = blob.add(ct_lin.weight.detach().numpy().astype(np.float32))
            td.s_ct_b_off = blob.add(ct_lin.bias.detach().numpy().astype(np.float32))

            cb0: nn.Linear = s.cross_body[0]
            cbln: nn.LayerNorm = s.cross_body[1]
            cb3: nn.Linear = s.cross_body[3]
            td.s_cb0_w_off = blob.add(cb0.weight.detach().numpy().astype(np.float32))
            td.s_cb0_b_off = blob.add(cb0.bias.detach().numpy().astype(np.float32))
            td.s_cbln_w_off = blob.add(cbln.weight.detach().numpy().astype(np.float32))
            td.s_cbln_b_off = blob.add(cbln.bias.detach().numpy().astype(np.float32))
            td.s_cbln_eps = float(cbln.eps)
            td.s_cb3_w_off = blob.add(cb3.weight.detach().numpy().astype(np.float32))
            td.s_cb3_b_off = blob.add(cb3.bias.detach().numpy().astype(np.float32))
            td.s_cc_w_off = blob.add(s.cross_coef.weight.detach().numpy().astype(np.float32))
            td.s_cc_b_off = blob.add(s.cross_coef.bias.detach().numpy().astype(np.float32))
            td.s_cls_w_off = blob.add(s.cls_out.weight.detach().reshape(-1).numpy().astype(np.float32))
            td.s_cls_b_off = blob.add(s.cls_out.bias.detach().reshape(-1).numpy().astype(np.float32))
        else:
            td.s_passes = 0

        self._c_ops = c_ops
        self._n_ops = n_ops
        self._td = td
        self._blob = blob.finalize()
        self._arena = np.zeros((arena_top,), dtype=np.uint8)
        self._arena_offs = arena_offs
        self._v_sign_split = bool(v.sign_split_dcls)
        self._s_sign_split = bool(s.sign_split_dcls) if s is not None else False


class SparrowCpuDynamicInt8Engine(SparrowCpuFloatEngine):
    """Zero-calibration, shape-agnostic W8A8 Dynamic-INT8 CPU Engine (`backend="cpu-int8"`).

    Quantizes dense trunk/neck activations per-pixel dynamically (`x_absmax / 127`) with
    exact int32 zero-point folded before float conversion for bitwise parity across x86
    AVX-512 VNNI/BW, AVX-VNNI/AVX2, ARM64 SDOT (Pi 5), and ARMv8 NEON (Pi 4), while
    keeping Stem0, Context CPE/GN/RoPE, AddUp2x, Class-0 logits, Vernier geo, and mask
    coordinates in exact FP32/FP16.
    """

    def __init__(
        self,
        model: nn.Module,
        n_threads: int = 8,
        in_hw: tuple[int, int] = (640, 640),
        certified_margin: float | None = None,
        solver_margin: float = 1.20,
        cls0_margin: float = 2.65,
    ) -> None:
        super().__init__(
            model=model,
            n_threads=n_threads,
            in_hw=in_hw,
            certified_margin=certified_margin,
            solver_margin=solver_margin,
            cls0_margin=cls0_margin,
            use_dyn_int8=True,
        )

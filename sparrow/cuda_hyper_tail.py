"""Bare-Metal CUDA C++ Loader & L2 Persisting SRAM Weight Pinner for Sparrow-HyperEngine."""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from torch import nn

from .utils import default_cache_dir, is_rocm_available


class _CudaAccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
    ]


class _CudaStreamAttrValue(ctypes.Union):
    _fields_ = [("accessPolicyWindow", _CudaAccessPolicyWindow), ("pad", ctypes.c_byte * 64)]


_CUDART_LIB: ctypes.CDLL | None = None
_CUDART_TRIED = False
_HYPER_TAIL_LIBS: dict[tuple[str, str], ctypes.CDLL] = {}


def _shared_lib_ext() -> str:
    if os.name == "nt":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _default_cuda_cache_dir() -> Path:
    env_dir = os.environ.get("SPARROW_CUDA_CACHE_DIR")
    if env_dir:
        p = Path(env_dir).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p
    return default_cache_dir("cuda_ext")


def _get_cudart() -> ctypes.CDLL | None:
    global _CUDART_LIB, _CUDART_TRIED
    if _CUDART_TRIED:
        return _CUDART_LIB
    _CUDART_TRIED = True
    if not torch.cuda.is_available() or is_rocm_available():
        return None
    patterns = ("cudart64_*.dll",) if os.name == "nt" else ("libcudart.so*", "libcudart*.dylib")
    for mod_name in ("nvidia.cu13.lib", "nvidia.cuda_runtime.lib"):
        try:
            mod = __import__(mod_name, fromlist=["__file__"])
            if getattr(mod, "__file__", None):
                lib_dir = Path(mod.__file__).resolve().parent
                for pat in patterns:
                    cands = sorted(lib_dir.glob(pat))
                    if cands:
                        mode = getattr(ctypes, "RTLD_GLOBAL", 0)
                        _CUDART_LIB = ctypes.CDLL(str(cands[0]), mode=mode) if os.name != "nt" else ctypes.CDLL(str(cands[0]))
                        return _CUDART_LIB
        except Exception:
            pass
    fallback_names = (
        ("cudart64_13.dll", "cudart64_12.dll", "cudart64_110.dll")
        if os.name == "nt"
        else ("libcudart.so.13", "libcudart.so.12", "libcudart.so.11.0", "libcudart.so")
    )
    for name in fallback_names:
        try:
            mode = getattr(ctypes, "RTLD_GLOBAL", 0)
            _CUDART_LIB = ctypes.CDLL(name, mode=mode) if os.name != "nt" else ctypes.CDLL(name)
            return _CUDART_LIB
        except Exception:
            pass
    return None


def pack_and_pin_model_weights_in_l2(
    model: nn.Module,
    stream: torch.cuda.Stream | None = None,
    dev_idx: int = 0,
) -> tuple[torch.Tensor | None, int]:
    """Pack all model parameters & buffers into 1 contiguous aligned slab and pin in L2 Persisting SRAM.

    Gracefully skips L2 policy pinning on GPUs without persisting L2 (e.g. Turing sm_75, ROCm, MIG).
    """
    seen_ptrs: set[int] = set()
    tensors: list[torch.Tensor] = []
    for p in model.parameters():
        if p.is_cuda and p.numel() > 0 and p.data_ptr() not in seen_ptrs and p.is_contiguous():
            seen_ptrs.add(p.data_ptr())
            # set_ must rebind the actual parameter, not a temporary .data alias.
            tensors.append(p)
    for b in model.buffers():
        if b.is_cuda and b.numel() > 0 and b.data_ptr() not in seen_ptrs and b.is_contiguous():
            seen_ptrs.add(b.data_ptr())
            tensors.append(b)
    for m in model.modules():
        for cache_attr in ("_pw_cache", "_dw_cache", "_tc_cache", "_p3_cache", "_typed_cache", "_hyper_w_cache"):
            cache = m.__dict__.get(cache_attr)
            if isinstance(cache, dict):
                for val in cache.values():
                    items = val if isinstance(val, (tuple, list)) else (val,)
                    for t in items:
                        if isinstance(t, torch.Tensor) and t.is_cuda and t.numel() > 0 and t.is_contiguous():
                            if t.data_ptr() not in seen_ptrs:
                                seen_ptrs.add(t.data_ptr())
                                tensors.append(t)

    if not tensors:
        return None, 0

    total_bytes = sum(((t.numel() * t.element_size() + 255) // 256) * 256 for t in tensors)
    slab = torch.empty((total_bytes,), device=tensors[0].device, dtype=torch.uint8)
    off = 0
    # Warm-up caches can be inference tensors. Their storage can only be
    # rebound inside inference mode, even when the caller uses no_grad.
    with torch.inference_mode():
        for t in tensors:
            nbytes = t.numel() * t.element_size()
            view_u8 = slab[off : off + nbytes]
            # A contiguous 1x1 or depthwise convolution can also be channels-last.
            # Preserve singleton strides so packing doesn't change CUDA dispatch.
            typed_view = view_u8.view(t.dtype).as_strided(t.shape, t.stride())
            typed_view.copy_(t)
            t.set_(typed_view.untyped_storage(), typed_view.storage_offset(), typed_view.shape, typed_view.stride())
            off += ((nbytes + 255) // 256) * 256

    pinned = 0
    if stream is not None and not is_rocm_available():
        try:
            cudart = _get_cudart()
            if cudart is not None:
                max_l2 = ctypes.c_int(0)
                if cudart.cudaDeviceGetAttribute(ctypes.byref(max_l2), 108, int(dev_idx)) == 0 and max_l2.value > 0:
                    cudart.cudaDeviceSetLimit(0x06, int(max_l2.value))
                    pin_bytes = min(int(max_l2.value), int(total_bytes))
                    attr = _CudaStreamAttrValue()
                    attr.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(slab.data_ptr()))
                    attr.accessPolicyWindow.num_bytes = int(pin_bytes)
                    attr.accessPolicyWindow.hitRatio = 1.0
                    attr.accessPolicyWindow.hitProp = 2   # cudaAccessPropertyPersisting
                    attr.accessPolicyWindow.missProp = 1  # cudaAccessPropertyStreaming
                    rc = cudart.cudaStreamSetAttribute(ctypes.c_void_p(int(stream.cuda_stream)), 1, ctypes.byref(attr))
                    if rc == 0:
                        pinned = pin_bytes
        except Exception:
            pinned = 0
    return slab, pinned


def _find_nvcc() -> str | None:
    if is_rocm_available():
        return None
    exe = "nvcc.exe" if os.name == "nt" else "nvcc"
    cands: list[str | None] = [
        os.environ.get("CUDACXX"),
        shutil.which("nvcc"),
    ]
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_var)
        if val:
            cands.append(str(Path(val) / "bin" / exe))
    cands.append(str(Path(sys.prefix) / ("Library/bin/nvcc.exe" if os.name == "nt" else "bin/nvcc")))
    for mod_name in ("nvidia.cuda_nvcc", "nvidia.cu13"):
        try:
            mod = __import__(mod_name, fromlist=["__file__"])
            if getattr(mod, "__file__", None):
                cands.append(str(Path(mod.__file__).resolve().parent / "bin" / exe))
        except Exception:
            pass
    if os.name != "nt":
        cands.append("/usr/local/cuda/bin/nvcc")
        for p_ver in sorted(Path("/usr/local").glob("cuda-*"), reverse=True):
            cands.append(str(p_ver / "bin" / exe))
        conda_prefix = os.environ.get("CONDA_PREFIX")
        if conda_prefix:
            cands.append(str(Path(conda_prefix) / "bin" / exe))
    for c in cands:
        if c and Path(c).exists():
            return str(c)
    return None


def _compile_nvcc_shared(nvcc_bin: str, cu_path: Path, out_path: Path, cc_maj: int, cc_min: int) -> bool:
    """Compile CUDA shared library targeting exact device SM, with forward-compatible PTX fallback."""
    arch_exact = f"{cc_maj}{cc_min}"
    # Candidate gencode specs: exact cubin+PTX first, then PTX virtual arches <= device SM for older nvcc toolkits
    gencode_trials: list[list[str]] = [
        ["-gencode", f"arch=compute_{arch_exact},code=sm_{arch_exact}", "-gencode", f"arch=compute_{arch_exact},code=compute_{arch_exact}"],
    ]
    for ptx_arch in ("90", "89", "86", "80", "75"):
        if int(ptx_arch) <= int(arch_exact):
            gencode_trials.append(["-gencode", f"arch=compute_{ptx_arch},code=compute_{ptx_arch}"])
            break

    tmp_out = out_path.with_name(f"{out_path.stem}.{os.getpid()}.tmp{out_path.suffix}")
    host_flags = ["-Xcompiler", "/MD"] if os.name == "nt" else ["-Xcompiler", "-fPIC"]
    inc_dirs: list[Path] = []
    nvcc_root = Path(nvcc_bin).resolve().parent.parent
    inc_dirs.extend([nvcc_root / "include", nvcc_root / "targets" / "x86_64-linux" / "include"])
    for mod_name in ("nvidia.cuda_runtime", "nvidia.cu13"):
        try:
            mod = __import__(mod_name, fromlist=["__file__"])
            if getattr(mod, "__file__", None):
                inc_dirs.append(Path(mod.__file__).resolve().parent / "include")
        except Exception:
            pass
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        inc_dirs.append(Path(conda_prefix) / "targets" / "x86_64-linux" / "include")
    if Path(sys.prefix) != nvcc_root:
        inc_dirs.append(Path(sys.prefix) / "targets" / "x86_64-linux" / "include")

    seen_inc: set[Path] = set()
    extra_inc: list[str] = []
    has_header = Path("/usr/include/cuda_runtime.h").exists() or Path("/usr/local/cuda/include/cuda_runtime.h").exists()
    for d in inc_dirs:
        if d.exists() and d not in seen_inc:
            seen_inc.add(d)
            extra_inc.append(f"-I{d}")
            if (d / "cuda_runtime.h").exists():
                has_header = True
    if not has_header:
        return False

    for gencode in gencode_trials:
        cmd = [
            nvcc_bin,
            "-O3",
            "-std=c++17",
            "-cudadevrt",
            "none",
            *gencode,
            *host_flags,
            *extra_inc,
            "-shared",
            str(cu_path),
            "-o",
            str(tmp_out),
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            os.replace(tmp_out, out_path)
            return True
        except Exception:
            try:
                tmp_out.unlink(missing_ok=True)
            except Exception:
                pass
    return False


def load_cuda_hyper_tail(dev: torch.device | int = 0) -> ctypes.CDLL | None:
    """Compile (if needed) and load `sparrow/_cuda_hyper_tail.cu` as a shared library, or None on fallback."""
    if not torch.cuda.is_available() or is_rocm_available() or os.name == "nt":
        # Note: .cu extern "C" functions without __declspec(dllexport) use POSIX visibility; Windows uses CUDAGraph/ATen cleanly
        return None
    cc_maj, cc_min = torch.cuda.get_device_capability(dev)
    if cc_maj < 7:
        return None
    arch_str = f"{cc_maj}{cc_min}"
    cu_path = Path(__file__).resolve().parent / "_cuda_hyper_tail.cu"
    if not cu_path.exists():
        return None

    digest = hashlib.sha1(cu_path.read_bytes()).hexdigest()[:16]
    key = (digest, arch_str)
    if key in _HYPER_TAIL_LIBS:
        return _HYPER_TAIL_LIBS[key]

    cache_dir = _default_cuda_cache_dir()
    ext = _shared_lib_ext()
    so_path = cache_dir / f"libsparrow_hyper_tail_{digest}_sm{arch_str}{ext}"

    if not so_path.exists():
        nvcc_bin = _find_nvcc()
        if nvcc_bin is None:
            return None
        if not _compile_nvcc_shared(nvcc_bin, cu_path, so_path, cc_maj, cc_min):
            return None

    try:
        _get_cudart()
        lib = ctypes.CDLL(str(so_path))
    except Exception:
        return None

    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    i64 = ctypes.c_int64
    f32 = ctypes.c_float

    lib.sparrow_launch_vernier_2pass.argtypes = [
        i32, i32,
        vp, vp,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, i64, i64, i64, i64, i32, i32,
        vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32,
        i32, i32, i32,
        i32, i32, f32, f32,
        i32, i32, i32, i32, i32,
        i32, i32,
        vp,
    ]
    lib.sparrow_launch_vernier_2pass.restype = None

    lib.sparrow_launch_solver_2pass.argtypes = [
        i32, i32,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, vp,
        vp,
        i32, i32, i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        i32, i32, f32, f32,
        f32, f32, f32,
        i32, i32, i32, i32,
        f32, f32, i32, i32,
        vp,
    ]
    lib.sparrow_launch_solver_2pass.restype = None

    lib.sparrow_launch_tta2_merge.argtypes = [
        i32,
        vp, vp, vp,
        vp, vp, vp,
        i32, i32, i32,
        i32, i32, i32, i32, i32, i32,
        f32, f32, f32, f32,
        vp,
    ]
    lib.sparrow_launch_tta2_merge.restype = None

    _HYPER_TAIL_LIBS[key] = lib
    return lib

"""Cross-platform device resolution, environment diagnostics, EMA, and atomic persistence."""

from __future__ import annotations

import copy
import json
import math
import os
import platform
import random
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


def _is_cuda_usable() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES", "0").strip() in ("", "-1", "none", "None"):
        return False
    try:
        return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)
    except Exception:
        return False


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if _is_cuda_usable():
        torch.cuda.manual_seed_all(seed)


def is_rocm_available() -> bool:
    return bool(_is_cuda_usable() and getattr(torch.version, "hip", None) is not None)


def is_mps_available() -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps is not None and mps.is_available() and mps.is_built())


def resolve_device(value: str | int | torch.device | None = "auto") -> torch.device:
    """Resolve user device specifier across NVIDIA CUDA, AMD ROCm, Apple MPS, and CPU."""
    cuda_ok = _is_cuda_usable()
    if isinstance(value, torch.device):
        dev = value
    elif value is None or str(value).strip().lower() in ("", "auto"):
        if cuda_ok:
            dev = torch.device("cuda:0")
        elif is_mps_available():
            dev = torch.device("mps")
        else:
            dev = torch.device("cpu")
    else:
        s = str(value).strip().lower()
        if s.isdigit():
            s = f"cuda:{s}"
        elif s in ("gpu", "rocm", "hip"):
            s = "cuda:0"
        elif s in ("metal", "apple"):
            s = "mps"
        dev = torch.device(s)

    if dev.type == "cuda" and not cuda_ok:
        raise RuntimeError(
            f"GPU device '{dev}' was requested, but no visible CUDA/ROCm GPU is available. "
            "Use device='auto' or device='cpu', or install a CUDA/ROCm-enabled PyTorch build."
        )
    if dev.type == "mps" and not is_mps_available():
        raise RuntimeError(
            "Apple MPS device was requested, but Metal Performance Shaders is unavailable on this machine."
        )
    return dev


def detect_cpu_brand() -> str:
    """Best-effort human-readable CPU name across Linux, macOS, and Windows."""
    try:
        if sys.platform.startswith("linux"):
            cpu_info = Path("/proc/cpuinfo")
            if cpu_info.exists():
                for line in cpu_info.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("model name") and ":" in line:
                        return line.split(":", 1)[1].strip()
        elif sys.platform == "darwin":
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            txt = out.decode("utf-8", errors="ignore").strip()
            if txt:
                return txt
        elif os.name == "nt":
            env_name = os.environ.get("PROCESSOR_IDENTIFIER", "").strip()
            if env_name:
                return env_name
    except Exception:
        pass
    return platform.processor() or platform.machine() or "Unknown CPU"


def detect_cpu_isa() -> dict[str, bool]:
    """Safely detect host CPU SIMD extensions without ever executing illegal instructions."""
    machine = platform.machine().lower()
    is_x86 = machine in ("x86_64", "amd64", "x64")
    is_arm = machine in ("arm64", "aarch64", "arm64ec")
    flags_str = ""
    try:
        if sys.platform.startswith("linux") and Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("flags") and ":" in line:
                    flags_str = line.split(":", 1)[1].lower()
                    break
        elif sys.platform == "darwin" and is_x86:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.features", "machdep.cpu.leaf7_features"],
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            flags_str = out.decode("utf-8", errors="ignore").lower()
        elif os.name == "nt":
            import ctypes

            is_feat = ctypes.windll.kernel32.IsProcessorFeaturePresent  # type: ignore[attr-defined]
            win_flags: list[str] = []
            if is_x86:
                if is_feat(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
                    win_flags.extend(["avx2", "fma", "f16c"])
                if is_feat(41):  # PF_AVX512F_INSTRUCTIONS_AVAILABLE
                    win_flags.extend(["avx512f", "avx512bw"])
            elif is_arm:
                if is_feat(43):  # PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
                    win_flags.extend(["asimddp", "fphp"])
            flags_str = " ".join(win_flags)
    except Exception:
        pass

    if is_x86 and ("avx2" not in flags_str):
        try:
            cap_fn = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
            if callable(cap_fn):
                cap = str(cap_fn()).lower()
                if "avx512" in cap:
                    flags_str = f"{flags_str} avx512f avx2 fma f16c"
                elif "avx2" in cap:
                    flags_str = f"{flags_str} avx2 fma f16c"
        except Exception:
            pass

    toks = set(flags_str.replace("_", "").split()) | set(flags_str.split())
    return {
        "x86_64": is_x86,
        "arm64": is_arm,
        "avx2": bool(is_x86 and ("avx2" in toks)),
        "avx512f": bool(is_x86 and ("avx512f" in toks)),
        "avx512bw": bool(is_x86 and ("avx512bw" in toks)),
        "fma": bool(is_x86 and ("fma" in toks)),
        "f16c": bool(is_x86 and ("f16c" in toks)),
        "avx_vnni": bool(is_x86 and ("avxvnni" in toks or "avx_vnni" in toks)),
        "avx512_vnni": bool(is_x86 and ("avx512vnni" in toks or "avx512_vnni" in toks)),
        "arm64_fp16": bool(is_arm and (sys.platform == "darwin" or os.name == "nt" or "fphp" in toks or "asimdhp" in toks)),
        "arm64_dotprod": bool(is_arm and (sys.platform == "darwin" or "asimddp" in toks)),
        "neon": is_arm,
    }


def physical_cpu_count(max_threads: int = 16) -> int:
    """Return physical core count so ARM64 SBCs use all cores while x86 avoids HT contention."""
    cap = max(1, int(max_threads))
    env_t = os.environ.get("SPARROW_CPU_THREADS", "").strip()
    if env_t.isdigit() and int(env_t) > 0:
        return min(cap, int(env_t))
    logical = os.cpu_count() or 4
    machine = platform.machine().lower()
    is_arm = machine in ("arm64", "aarch64")
    n_phys: int | None = None
    try:
        if sys.platform.startswith("linux"):
            leaders: set[str] = set()
            sys_cpu = Path("/sys/devices/system/cpu")
            if sys_cpu.is_dir():
                for sib in sys_cpu.glob("cpu[0-9]*/topology/thread_siblings_list"):
                    try:
                        val = sib.read_text(encoding="utf-8", errors="ignore").strip()
                        if val:
                            leaders.add(val.split(",")[0].split("-")[0])
                    except Exception:
                        pass
            if leaders:
                n_phys = len(leaders)
        elif sys.platform == "darwin":
            for key in ("hw.perflevel0.physicalcpu", "hw.physicalcpu"):
                try:
                    out = subprocess.check_output(["sysctl", "-n", key], stderr=subprocess.DEVNULL, timeout=1.5)
                    parsed = int(out.decode("utf-8", errors="ignore").strip())
                    if parsed > 0:
                        n_phys = parsed
                        break
                except Exception:
                    pass
    except Exception:
        pass
    if n_phys is None:
        n_phys = logical if is_arm else max(1, logical // 2)
    return max(1, min(cap, int(n_phys)))


def default_cache_dir(*parts: str, create: bool = True) -> Path:
    """User-writable cross-platform cache directory (`SPARROW_CACHE_DIR` override)."""
    override = os.environ.get("SPARROW_CACHE_DIR")
    if override:
        base = Path(override).expanduser()
    elif os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        base = (Path(local_app) if local_app else (Path.home() / "AppData" / "Local")) / "sparrow"
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches" / "sparrow"
    else:
        xdg = os.environ.get("XDG_CACHE_HOME")
        base = (Path(xdg) if xdg else (Path.home() / ".cache")) / "sparrow"
    out = base.joinpath(*parts)
    if create:
        out.mkdir(parents=True, exist_ok=True)
    return out


def environment(device: str | torch.device = "auto") -> dict[str, Any]:
    dev = resolve_device(device)
    isa = detect_cpu_isa()
    result: dict[str, Any] = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "os": platform.system(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": str(dev),
        "cpu": detect_cpu_brand(),
        "logical_cpus": os.cpu_count() or 1,
        "cpu_threads": torch.get_num_threads(),
        "cpu_isa": [k for k, v in isa.items() if v],
        "cuda_runtime": getattr(torch.version, "cuda", None),
        "rocm_runtime": getattr(torch.version, "hip", None),
        "mps_available": is_mps_available(),
    }
    if dev.type == "cuda" and _is_cuda_usable():
        idx = dev.index if dev.index is not None else 0
        if 0 <= idx < torch.cuda.device_count():
            props = torch.cuda.get_device_properties(idx)
            result.update(
                gpu=torch.cuda.get_device_name(idx),
                capability=[int(props.major), int(props.minor)],
                vram_mib=int(round(props.total_memory / (1024 * 1024))),
                gpu_vendor="AMD (ROCm)" if is_rocm_available() else "NVIDIA (CUDA)",
            )
    elif dev.type == "mps":
        result.update(gpu="Apple Metal (MPS)", gpu_vendor="Apple")
    return result


def _atomic_replace(temporary: Path, dest: Path) -> None:
    """Atomically replace `dest` with `temporary`, retrying once for transient Windows file locks."""
    try:
        os.replace(temporary, dest)
    except PermissionError:
        if os.name != "nt":
            raise
        time.sleep(0.02)
        os.replace(temporary, dest)


def atomic_save(value: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        _atomic_replace(temporary, p)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return p


def write_json(value: Any, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        _atomic_replace(temporary, p)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return p


_TORCH_TO_SAFETENSORS_DTYPE: dict[torch.dtype, str] = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float64: "F64",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
}
_SAFETENSORS_TO_TORCH_DTYPE: dict[str, torch.dtype] = {v: k for k, v in _TORCH_TO_SAFETENSORS_DTYPE.items()}


def save_safetensors_file(
    tensors: dict[str, torch.Tensor],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Write a standard `.safetensors` file atomically with zero mandatory external dependencies."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temporary = p.with_suffix(p.suffix + f".{os.getpid()}.tmp")
    meta_clean = {str(k): str(v) for k, v in (metadata or {}).items()}
    try:
        try:
            from safetensors.torch import save_file as _st_save  # type: ignore

            contig = {k: v.detach().contiguous().cpu() for k, v in tensors.items()}
            _st_save(contig, str(temporary), metadata=meta_clean or None)
        except ImportError:
            header: dict[str, Any] = {}
            if meta_clean:
                header["__metadata__"] = meta_clean
            chunks: list[bytes] = []
            offset = 0
            for name in sorted(tensors.keys()):
                t = tensors[name].detach().contiguous().cpu()
                if sys.byteorder != "little" and t.element_size() > 1:
                    raise RuntimeError("Pure-Python safetensors writer requires a little-endian host.")
                dt_code = _TORCH_TO_SAFETENSORS_DTYPE.get(t.dtype)
                if dt_code is None:
                    raise TypeError(f"Unsupported tensor dtype for safetensors: {t.dtype}")
                raw = b"" if t.numel() == 0 else t.reshape(-1).view(torch.uint8).numpy().tobytes()
                end = offset + len(raw)
                header[name] = {"dtype": dt_code, "shape": list(t.shape), "data_offsets": [offset, end]}
                chunks.append(raw)
                offset = end
            hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            if pad:
                hdr_bytes += b" " * pad
            with temporary.open("wb") as f:
                f.write(struct.pack("<Q", len(hdr_bytes)))
                f.write(hdr_bytes)
                for ch in chunks:
                    if ch:
                        f.write(ch)
        _atomic_replace(temporary, p)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return p


def load_safetensors_file(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, str]]:
    """Load `(tensors_dict, metadata_dict)` from a `.safetensors` file without pickle execution."""
    p = Path(path)
    try:
        from safetensors import safe_open  # type: ignore

        tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(p), framework="pt", device="cpu") as f:
            meta = dict(f.metadata() or {})
            for k in f.keys():
                tensors[k] = f.get_tensor(k)
        return tensors, meta
    except ImportError:
        pass

    with p.open("rb") as f:
        len_buf = f.read(8)
        if len(len_buf) < 8:
            raise ValueError(f"Invalid safetensors file (truncated header): {p}")
        (hdr_len,) = struct.unpack("<Q", len_buf)
        if hdr_len == 0 or hdr_len > 100 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header size ({hdr_len} bytes): {p}")
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        payload = bytearray(f.read())

    meta_raw = header.pop("__metadata__", None)
    meta_out = {str(k): str(v) for k, v in meta_raw.items()} if isinstance(meta_raw, dict) else {}
    mv = memoryview(payload)
    out: dict[str, torch.Tensor] = {}
    for name, info in header.items():
        dt = _SAFETENSORS_TO_TORCH_DTYPE.get(str(info["dtype"]))
        if dt is None:
            raise TypeError(f"Unsupported safetensors dtype '{info['dtype']}' for tensor '{name}'")
        shape = [int(d) for d in info["shape"]]
        begin, end = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        if begin < 0 or end < begin or end > len(payload):
            raise ValueError(f"Corrupt safetensors data_offsets [{begin}, {end}] for tensor '{name}'")
        if end == begin:
            out[name] = torch.empty(shape, dtype=dt)
        else:
            out[name] = torch.frombuffer(mv[begin:end], dtype=torch.uint8).clone().view(dt).reshape(shape)
    return out, meta_out


class EMA:
    """Warmup-ramped Exponential Moving Average with cached multi-tensor `foreach` updates."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9998, tau: float = 2000.0):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay = float(decay)
        self.tau = float(max(1.0, tau))
        self.updates = 0
        self._cached_sig: tuple[int, int, torch.device] | None = None
        self._float_groups: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []
        self._nonfloat_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _rebuild_cache(self, model: torch.nn.Module) -> None:
        ema_sd = self.model.state_dict()
        src_sd = model.state_dict()
        by_key: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        nonfloat: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, dst in ema_sd.items():
            if name not in src_sd:
                continue
            src = src_sd[name].detach()
            if dst.is_floating_point():
                if dst.device == src.device and dst.dtype == src.dtype:
                    grp = by_key.setdefault((dst.device, dst.dtype), ([], []))
                    grp[0].append(dst)
                    grp[1].append(src)
                else:
                    nonfloat.append((dst, src))
            else:
                nonfloat.append((dst, src))
        self._float_groups = list(by_key.values())
        self._nonfloat_pairs = nonfloat
        first_p = next(self.model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cpu")
        self._cached_sig = (id(model), first_p.data_ptr() if first_p is not None else 0, dev)

    @torch.no_grad()
    def update(self, model: torch.nn.Module, steps: int = 1) -> None:
        self.updates += int(max(1, steps))
        d_single = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        d = d_single ** steps if steps > 1 else d_single
        first_p = next(self.model.parameters(), None)
        sig = (id(model), first_p.data_ptr() if first_p is not None else 0, first_p.device if first_p is not None else torch.device("cpu"))
        if self._cached_sig != sig:
            self._rebuild_cache(model)
        one_minus_d = 1.0 - d
        for dst_list, src_list in self._float_groups:
            torch._foreach_lerp_(dst_list, src_list, one_minus_d)
        for dst, src in self._nonfloat_pairs:
            if dst.is_floating_point():
                dst.mul_(d).add_(src.to(dtype=dst.dtype, device=dst.device), alpha=one_minus_d)
            else:
                dst.copy_(src.to(device=dst.device))


def capture_rng(generator: torch.Generator | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if generator is not None:
        state["loader"] = generator.get_state()
    numpy_state = np.random.get_state()
    state["numpy"] = [numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]]
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state: dict[str, Any], generator: torch.Generator | None = None) -> None:
    if "python" in state:
        random.setstate(state["python"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if generator is not None and "loader" in state:
        generator.set_state(state["loader"].cpu())
    if "numpy" in state:
        numpy_state = state["numpy"]
        np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    if "cuda" in state and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
        except Exception:
            pass

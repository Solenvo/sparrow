"""Official Sparrow Model Registry, Resilient Weight Downloader, and Universal Checkpoint Loader.

Model Lineup:
  - `sparrow` (Default Flagship, 2.72M deployed params):
      Distilled max-ceiling COCO-80 model (34.86% Mask AP / 40.37% v5 [40.25% v4] Box AP, ~0.56ms GPU latency).
  - `sparrow-l` (High-Accuracy Large, 13.67M deployed params):
      100% pure COCO-scratch Apache-2.0 model & KD teacher (39.82% Mask AP / 45.92% Box AP, ~1.15ms GPU latency).
  - `sparrow-scratch` (Pure Scratch Nano Reference, 2.79M deployed params):
      100% teacher-free, pure random-init COCO-80 training (32.73% 1-pass / 34.34% 4-view Mask AP).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from typing import Any
import warnings

import torch
from torch import nn

from .next_model import (
    NextConfig,
    SparrowNext,
    make_sparrow_l2_config,
    make_sparrow_large_config,
    make_sparrow_nano_config,
    make_sparrow_s2_config,
)
from .ui import AdaptiveProgressBar
from .utils import default_cache_dir, load_safetensors_file

COCO80_NAMES: list[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard",
    "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

COCO80_CATEGORY_IDS: list[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    status: str  # "stable" | "preview"
    params_m: float
    coco_mask_ap: float
    coco_box_ap: float
    description: str
    sha256: str | None
    local_vault_relpath: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "sparrow": ModelSpec(
        key="sparrow",
        filename="sparrow.pt",
        status="stable",
        params_m=2.72,
        coco_mask_ap=34.86,
        coco_box_ap=40.37,
        description="Flagship Sparrow (2.72M, distilled max-ceiling COCO-80 segmentation & detection)",
        sha256="81e9e1a48e9da1e424fcd0b65857b7b5094c8460493db6066847e5922081c777",
        local_vault_relpath="runs/sparrow-next-s2-max-ceiling-apache/official_sparrow_s2_apache_champion.pt",
    ),
    "sparrow-scratch": ModelSpec(
        key="sparrow-scratch",
        filename="sparrow-scratch.pt",
        status="stable",
        params_m=2.79,
        coco_mask_ap=32.73,
        coco_box_ap=38.32,
        description="Pure COCO-from-scratch Sparrow (2.79M, 100% teacher-free & pretraining-free)",
        sha256="91774e71bcdae3d212664a822efb38901d9596efb21af752272ae6689771d349",
        local_vault_relpath="runs/sparrow-next-clean172-settle/official_sparrow_small_clean160_champion.pt",
    ),
    "sparrow-l": ModelSpec(
        key="sparrow-l",
        filename="sparrow-l.pt",
        status="stable",
        params_m=13.67,
        coco_mask_ap=39.82,
        coco_box_ap=45.92,
        description="High-Accuracy Sparrow-L (13.67M, 100% pure COCO-scratch segmentation, detection & KD teacher)",
        sha256="03d7417cc76fcde31e17d30aa633a65e0cd07bd03bd0075e713a83fb0a0cc293",
        local_vault_relpath="runs/sparrow-l2-hyper-apache/official_sparrow_l2_apache_champion.pt",
    ),
}

HISTORICAL_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "sparrow-l1-historical": ModelSpec(
        key="sparrow-l1-historical",
        filename="sparrow-l1-historical.pt",
        status="archive",
        params_m=16.39,
        coco_mask_ap=38.69,
        coco_box_ap=44.52,
        description="Historical Cycle-5 Sparrow-Large teacher used for shipped sparrow.pt (16.39M, Apache-2.0)",
        sha256="d258d35b177f94191460052c50243fc5be6b528f0943bebb3fff2bc94629ea8f",
        local_vault_relpath="runs/sparrow-next-cycle5-family-apache/official_sparrow_large_apache_champion.pt",
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "sparrow": "sparrow",
    "sparrow.pt": "sparrow",
    "sparrow-s": "sparrow",
    "sparrow-s.pt": "sparrow",
    "sparrow-s2": "sparrow",
    "sparrow-s2.pt": "sparrow",
    "default": "sparrow",
    "sparrow-scratch": "sparrow-scratch",
    "sparrow-scratch.pt": "sparrow-scratch",
    "sparrow-clean": "sparrow-scratch",
    "sparrow-clean.pt": "sparrow-scratch",
    "sparrow-base": "sparrow-scratch",
    "sparrow-s1": "sparrow-scratch",
    "sparrow-l": "sparrow-l",
    "sparrow-l.pt": "sparrow-l",
    "sparrow-l2": "sparrow-l",
    "sparrow-l2.pt": "sparrow-l",
    "l2": "sparrow-l",
    "sparrow-large": "sparrow-l",
    "sparrow-large.pt": "sparrow-l",
}

HISTORICAL_MODEL_ALIASES: dict[str, str] = {
    "sparrow-l1": "sparrow-l1-historical",
    "sparrow-l1.pt": "sparrow-l1-historical",
    "sparrow-l1-historical": "sparrow-l1-historical",
    "sparrow-l1-historical.pt": "sparrow-l1-historical",
    "sparrow-large-v1": "sparrow-l1-historical",
    "official_sparrow_large_apache_champion.pt": "sparrow-l1-historical",
}

DEFAULT_GITHUB_RELEASE_BASE = "https://github.com/Solenvo/sparrow/releases/download/v1.2.2"
DEFAULT_HF_RESOLVE_BASE = "https://huggingface.co/Solenvo/sparrow/resolve/main"


def make_preset_config(preset: str = "sparrow", num_classes: int = 80, task: str = "segment") -> NextConfig:
    """Create a fresh architectural config for `sparrow`, `sparrow-nano`, `sparrow-scratch`, `sparrow-l2`, or legacy `sparrow-l`."""
    raw = preset.strip().lower()
    canonical = MODEL_ALIASES.get(raw) or HISTORICAL_MODEL_ALIASES.get(raw) or raw
    is_detect = task.strip().lower() in ("detect", "detection", "bbox", "box")
    if canonical in ("sparrow-nano", "sparrow-n", "nano", "sparrow-nano.pt", "sparrow-n.pt"):
        cfg = make_sparrow_nano_config(
            num_classes=num_classes,
            post_geom_coef=is_detect,
            proto_boundary_aux=not is_detect,
        )
        if is_detect:
            cfg.box_proto_coef = 0
    elif canonical in ("sparrow-l", "sparrow-l2", "sparrow-large-v2", "l2"):
        cfg = make_sparrow_l2_config(
            num_classes=num_classes,
            post_geom_coef=is_detect,
            proto_boundary_aux=not is_detect,
        )
        if is_detect:
            cfg.box_proto_coef = 0
    elif canonical in ("sparrow-l1", "sparrow-l1-historical", "sparrow-large-v1"):
        cfg = make_sparrow_large_config(num_classes=num_classes, post_geom_coef=True)
    elif canonical == "sparrow-scratch":
        cfg = NextConfig(
            num_classes=num_classes,
            channels=(32, 64, 128, 256),
            depths=(1, 2, 4, 2),
            vernier_align=48,
            box_proto_coef=0 if is_detect else 64,
            proto_p5=True,
            post_geom_coef=is_detect,
            gs_bleed=True,
            dual_silu_coef=True,
            detach_aux_proto=True,
            const_proto=True,
            rep_extra_branches=True,
            proto_boundary_aux=not is_detect,
        )
    else:
        cfg = make_sparrow_s2_config(
            num_classes=num_classes,
            post_geom_coef=is_detect,
            proto_boundary_aux=not is_detect,
        )
        if is_detect:
            cfg.box_proto_coef = 0
    return cfg


def _verify_sha256(path: Path, expected: str | None) -> bool:
    if not expected:
        return True
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower() == expected.lower()


def _download_with_fallback(spec: ModelSpec, dest: Path, quiet: bool = False) -> Path:
    gh_base = os.environ.get("SPARROW_GITHUB_RELEASE_URL", DEFAULT_GITHUB_RELEASE_BASE).rstrip("/")
    hf_repo = os.environ.get("SPARROW_HF_REPO_ID", "").strip()
    if hf_repo:
        hf_base = f"https://huggingface.co/{hf_repo.strip('/')}/resolve/main"
    else:
        hf_base = os.environ.get("SPARROW_HF_RESOLVE_URL", DEFAULT_HF_RESOLVE_BASE).rstrip("/")

    urls = [f"{gh_base}/{spec.filename}", f"{hf_base}/{spec.filename}"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(f".{os.getpid()}.part")
    errors: list[str] = []

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "sparrow-vision/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                total = int(resp.headers.get("Content-Length") or 0)
                pbar = AdaptiveProgressBar(
                    max(1, total),
                    prefix=f"Downloading {spec.filename}",
                    quiet=quiet or total <= 0,
                )
                done = 0
                with tmp.open("wb") as out_f:
                    while True:
                        buf = resp.read(1024 * 1024)
                        if not buf:
                            break
                        out_f.write(buf)
                        done += len(buf)
                        if total > 0:
                            pbar.update(done, {"MB": f"{done / 1e6:.1f}/{total / 1e6:.1f}"})
                pbar.close()
            if not _verify_sha256(tmp, spec.sha256):
                tmp.unlink(missing_ok=True)
                raise ValueError(f"SHA-256 mismatch on downloaded {spec.filename} from {url}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            errors.append(f"{url} ({exc})")

    raise FileNotFoundError(
        f"Could not resolve weights '{spec.filename}' locally or from remote mirrors:\n  - "
        + "\n  - ".join(errors)
        + "\nTip: pass a local `.pt` file path, place weights in `./weights/`, "
        "or pass `pretrained=False` to initialize from scratch."
    )


def pretrained_filenames(repo_name: str) -> tuple[str, ...]:
    """Prefer standard exports, then a checkpoint named after the repository."""
    names = ("model.safetensors", "sparrow.safetensors", f"{repo_name}.safetensors", "sparrow.pt", f"{repo_name}.pt")
    return tuple(dict.fromkeys(names))


def validate_checkpoint_filename(filename: str) -> None:
    if not re.fullmatch(r"[\w.-]+\.(?:pt|safetensors)", filename, re.IGNORECASE):
        raise ValueError("filename must be a .pt or .safetensors filename without a directory")


def download_hub_checkpoint(repo_id: str, filename: str | None = None) -> Path:
    """Resolve a single checkpoint, using the optional Hub client when installed."""
    if not re.fullmatch(r"[\w][\w.-]*/[\w][\w.-]*", repo_id):
        raise ValueError(f"Expected a Hugging Face repository ID like 'Solenvo/sparrow', got {repo_id!r}")
    if filename is not None:
        validate_checkpoint_filename(filename)
    names = (filename,) if filename else pretrained_filenames(repo_id.split("/")[1])
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError
    except ImportError:
        # The base install can fetch public checkpoints without a Hub client.
        cache = default_cache_dir("hf_hub", repo_id.replace("/", "__"))
        for name in names:
            if (cache / name).is_file():
                return cache / name
        for name in names:
            url = f"https://huggingface.co/{repo_id}/resolve/main/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "sparrow-vision/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=30) as resp, tempfile.TemporaryDirectory(dir=cache) as tmp:
                    path = Path(tmp) / name
                    with path.open("wb") as out:
                        shutil.copyfileobj(resp, out)
                    return path.replace(cache / name)
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise
    else:
        for name in names:
            try:
                return Path(hf_hub_download(repo_id=repo_id, filename=name))
            except (EntryNotFoundError, FileNotFoundError):
                continue
    raise FileNotFoundError(f"No Sparrow checkpoint found in '{repo_id}'. Tried {', '.join(names)}.")


def resolve_weights_path(
    model_or_path: str | Path,
    *,
    auto_download: bool = True,
    quiet: bool = False,
    verify_hash: bool = True,
) -> Path | None:
    """Locate a local `.pt` file or resolve an official preset from cache / local vault / GitHub / HF."""
    p = Path(model_or_path).expanduser()
    raw_key = str(model_or_path).strip().lower()

    if raw_key in ("sparrow-nano", "sparrow-n", "nano"):
        repo_root = Path(__file__).resolve().parent.parent
        for cand_n in (Path.cwd() / "sparrow-nano.pt", Path.cwd() / "weights" / "sparrow-nano.pt", repo_root / "weights" / "sparrow-nano.pt"):
            if cand_n.is_file():
                return cand_n.resolve()
        if auto_download:
            raise FileNotFoundError(
                "Preset 'sparrow-nano' (~1.0M ultra-edge architecture) does not ship pre-trained COCO weights yet; "
                "initialize with `Sparrow('sparrow-nano', pretrained=False)` or distill from `teacher='sparrow'` / `'sparrow-l'`."
            )
        return None

    all_specs: dict[str, ModelSpec] = {**MODEL_REGISTRY, **HISTORICAL_MODEL_REGISTRY}
    canonical = MODEL_ALIASES.get(raw_key) or HISTORICAL_MODEL_ALIASES.get(raw_key)
    if canonical is None and not p.is_file():
        norm_rel = str(model_or_path).strip().replace("\\", "/").lstrip("./")
        for spec_cand in all_specs.values():
            if norm_rel in (f"weights/{spec_cand.filename}", spec_cand.local_vault_relpath):
                canonical = spec_cand.key
                break

    if canonical is None:
        if p.is_file():
            resolved = p.resolve()
            if verify_hash:
                cache_weights_dir = default_cache_dir("weights", create=False).resolve()
                if resolved.parent == cache_weights_dir:
                    for spec_cand in all_specs.values():
                        if resolved.name == spec_cand.filename and not _verify_sha256(resolved, spec_cand.sha256):
                            raise ValueError(
                                f"SHA-256 checksum mismatch for cached official preset '{spec_cand.key}' at '{resolved}'. "
                                "Delete the corrupted file to re-download, or pass `verify_hash=False` if intentional."
                            )
            # Hub snapshots link to extensionless blobs. Keep the filename
            # for format dispatch after checking the actual file above.
            if p.suffix.lower() == ".safetensors":
                return p.absolute()
            return resolved
        if p.suffix.lower() in (".pt", ".safetensors"):
            raise FileNotFoundError(f"Checkpoint file not found: {model_or_path}")
        return None

    spec = all_specs[canonical]
    repo_root = Path(__file__).resolve().parent.parent
    weights_env = os.environ.get("SPARROW_WEIGHTS_DIR")
    search_candidates: list[Path] = []
    if weights_env:
        search_candidates.append(Path(weights_env).expanduser() / spec.filename)
    search_candidates.extend(
        [
            Path.cwd() / spec.filename,
            Path.cwd() / "weights" / spec.filename,
            repo_root / "weights" / spec.filename,
            default_cache_dir("weights", create=False) / spec.filename,
            repo_root / spec.local_vault_relpath,
        ]
    )
    for cand in search_candidates:
        if cand.is_file():
            resolved = cand.resolve()
            if verify_hash and not _verify_sha256(resolved, spec.sha256):
                raise ValueError(
                    f"SHA-256 checksum mismatch for official preset '{canonical}' at '{resolved}'. "
                    "Remove or replace the modified file, pass an explicit custom checkpoint path, "
                    "or pass `verify_hash=False` if intentional."
                )
            return resolved

    if not auto_download:
        return None
    cache_target = default_cache_dir("weights") / spec.filename
    return _download_with_fallback(spec, cache_target, quiet=quiet)


def _parse_torch_major_minor() -> tuple[int, int]:
    raw = str(getattr(torch, "__version__", "0.0")).split("+", 1)[0].split("-", 1)[0]
    parts = raw.split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return 0, 0


def _safe_load_checkpoint(
    ckpt_path: Path,
    *,
    map_location: str | torch.device = "cpu",
    allow_unsafe_pickle: bool = False,
) -> dict[str, Any]:
    """Load `.safetensors` or `.pt` checkpoints safely (`torch>=2.6` + `weights_only=True` enforced by default)."""
    if ckpt_path.suffix.lower() == ".safetensors":
        state, st_meta = load_safetensors_file(ckpt_path)
        ckpt_st: dict[str, Any] = {
            "format": st_meta.get("format", "sparrow-safetensors-v1"),
            "state_dict": state,
            "variant": st_meta.get("preset", "s2"),
        }
        if "task" in st_meta:
            ckpt_st["task"] = st_meta["task"]
        for jk in ("config", "class_names", "category_ids"):
            if jk in st_meta:
                try:
                    ckpt_st[jk] = json.loads(st_meta[jk])
                except Exception:
                    pass
        return ckpt_st

    if _parse_torch_major_minor() < (2, 6) and not allow_unsafe_pickle:
        raise RuntimeError(
            f"Safe `.pt` checkpoint loading requires PyTorch >= 2.6.0 (found torch {torch.__version__}; "
            "earlier `weights_only=True` implementations are affected by GHSA-53q9-r3pm-6pq6). "
            "Upgrade to `torch>=2.6`, load a `.safetensors` file, or pass `allow_unsafe_pickle=True` only for trusted files."
        )

    last_exc: Exception | None = None
    if _parse_torch_major_minor() >= (2, 6):
        try:
            loaded = torch.load(ckpt_path, map_location=map_location, weights_only=True)
            if isinstance(loaded, dict):
                return loaded
        except Exception as exc:
            last_exc = exc
            safe_globals = getattr(torch.serialization, "safe_globals", None)
            if callable(safe_globals):
                try:
                    with safe_globals([NextConfig]):
                        loaded = torch.load(ckpt_path, map_location=map_location, weights_only=True)
                        if isinstance(loaded, dict):
                            return loaded
                except Exception as inner_exc:
                    last_exc = inner_exc
    else:
        last_exc = RuntimeError(f"PyTorch {torch.__version__} < 2.6.0")

    if last_exc is not None:
        if not allow_unsafe_pickle:
            raise RuntimeError(
                f"Checkpoint '{ckpt_path.name}' could not be loaded safely with `weights_only=True` ({last_exc}). "
                "Unrestricted pickle loading (`weights_only=False`) is disabled by default; re-export with "
                "`format='safetensors'` or `format='deployed'`, or pass `allow_unsafe_pickle=True` only for trusted legacy files."
            ) from last_exc
        warnings.warn(
            f"Loading checkpoint '{ckpt_path.name}' with `weights_only=False` because `allow_unsafe_pickle=True` was set; "
            "re-export with `format='safetensors'` for pickle-free loading.",
            UserWarning,
            stacklevel=2,
        )
        loaded = torch.load(ckpt_path, map_location=map_location, weights_only=False)
        if isinstance(loaded, dict):
            return loaded
    raise ValueError(f"Unsupported checkpoint payload in '{ckpt_path}'")


def _extract_state_and_config(ckpt: dict[str, Any]) -> tuple[dict[str, torch.Tensor], dict[str, Any] | None, bool]:
    """Extract `(state_dict, config_dict_or_none, is_already_deployed)` from any Sparrow checkpoint."""
    cfg_dict = ckpt.get("config") or ckpt.get("model_config")
    if isinstance(cfg_dict, NextConfig):
        cfg_dict = asdict(cfg_dict)

    state = None
    for k in ("ema", "ema_state_dict", "model", "model_state_dict", "state_dict"):
        val = ckpt.get(k)
        if isinstance(val, dict) and any(isinstance(v, torch.Tensor) for v in val.values()):
            state = val
            break
    if state is None and all(isinstance(v, torch.Tensor) for v in ckpt.values()):
        state = ckpt

    if state is None:
        raise ValueError(f"Unrecognized checkpoint structure with keys: {list(ckpt.keys())}")

    # Detect already-deployed checkpoints (e.g. RepDWConv fused to `.reparam` or `head.vernier` instead of `vernier_align`)
    has_reparam = any(".reparam." in k for k in state.keys())
    has_dep_head = any(k.startswith("head.vernier.") or k.startswith("head.proto_solver.") for k in state.keys())
    is_deployed = bool(has_reparam or has_dep_head or ("deployed_params" in ckpt and cfg_dict is None))
    return state, cfg_dict, is_deployed


def _infer_config_from_deployed_state(state: dict[str, torch.Tensor], variant_hint: str = "s2") -> NextConfig:
    """Reconstruct NextConfig from a deployed state_dict when `config` was omitted."""
    # Infer num_classes from head.cls_readout.0.weight [C_cls, C_hid, 1, 1] or tower_readout
    num_classes = 80
    if "head.cls_readout.0.weight" in state:
        num_classes = int(state["head.cls_readout.0.weight"].shape[0])
    elif "head.coef_readout.0.weight" in state:
        # coef_readout out_channels = mask_dim + num_classes + 4 * reg_max (or similar)
        pass
    post_geom = any(k.startswith("head.post_coef_geom.") for k in state.keys())
    has_solver = any(k.startswith("head.proto_solver.") or k.startswith("head.box_proto_solver.") for k in state.keys())
    stem_ch = int(state["backbone.stem.0.reparam.weight"].shape[0]) if "backbone.stem.0.reparam.weight" in state else 24
    if stem_ch == 16 or variant_hint in ("nano", "sparrow-nano", "sparrow-n"):
        cfg = make_sparrow_nano_config(num_classes=num_classes, post_geom_coef=post_geom, proto_boundary_aux=False)
        if not has_solver:
            cfg.box_proto_coef = 0
    elif stem_ch in (32, 40) or variant_hint in ("l2", "sparrow-l", "sparrow-l2", "sparrow-next-l2"):
        cfg = make_sparrow_l2_config(num_classes=num_classes, post_geom_coef=post_geom, proto_boundary_aux=False)
        if not has_solver:
            cfg.box_proto_coef = 0
    elif stem_ch == 48 or variant_hint == "large":
        cfg = make_sparrow_large_config(num_classes=num_classes, post_geom_coef=post_geom)
    else:
        cfg = make_sparrow_s2_config(num_classes=num_classes, post_geom_coef=post_geom, proto_boundary_aux=False)
        if not has_solver:
            cfg.box_proto_coef = 0
    return cfg


def init_detection_prior_bias_(model: SparrowNext, prior_prob: float = 0.001) -> None:
    """Calibrate classification readout biases to prior foreground probability `p0`."""
    b_val = -math.log((1.0 - prior_prob) / max(prior_prob, 1e-6))
    for hd in (model.head, getattr(model, "aux_head", None)):
        if hd is None:
            continue
        for attr in ("cls_preds", "cls_readout"):
            ml = getattr(hd, attr, None)
            if ml is not None:
                for m in ml:
                    if hasattr(m, "bias") and m.bias is not None:
                        nn.init.constant_(m.bias, b_val)
    sem = getattr(model, "semantic_head", None)
    if sem is not None and hasattr(sem, "bias") and sem.bias is not None:
        nn.init.constant_(sem.bias, b_val)


def load_sparrow_model(
    model_or_path: str | Path = "sparrow",
    *,
    num_classes: int | None = None,
    class_names: list[str] | None = None,
    task: str | None = None,
    pretrained: bool = True,
    device: str | torch.device = "cpu",
    quiet: bool = False,
    verify_hash: bool = True,
    allow_unsafe_pickle: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Universal loader returning `(model, metadata)` for inference or fine-tuning."""
    spec_str = str(model_or_path).strip()
    canonical = MODEL_ALIASES.get(spec_str.lower()) or HISTORICAL_MODEL_ALIASES.get(spec_str.lower())
    spec_info = (MODEL_REGISTRY.get(canonical) or HISTORICAL_MODEL_REGISTRY.get(canonical)) if canonical else None

    ckpt_path: Path | None = None
    if pretrained or Path(spec_str).expanduser().is_file():
        ckpt_path = resolve_weights_path(
            model_or_path,
            auto_download=pretrained,
            quiet=quiet,
            verify_hash=verify_hash,
        )

    if ckpt_path is None:
        nc = int(num_classes or (len(class_names) if class_names else 80))
        eff_task = task or "segment"
        preset_key = canonical or spec_str.lower() or "sparrow"
        cfg = make_preset_config(preset_key, num_classes=nc, task=eff_task)
        model = SparrowNext(cfg)
        if eff_task in ("detect", "detection"):
            model.head.enable_denoise_funnel = True
            init_detection_prior_bias_(model, prior_prob=0.0005 if nc <= 10 else 0.01)
        names = list(class_names) if class_names else (COCO80_NAMES if nc == 80 else [f"class_{i}" for i in range(nc)])
        meta = {
            "source": "scratch-init",
            "preset": preset_key,
            "status": spec_info.status if spec_info else "custom",
            "task": eff_task,
            "num_classes": nc,
            "class_names": names,
            "category_ids": COCO80_CATEGORY_IDS if nc == 80 and names == COCO80_NAMES else list(range(nc)),
            "is_deployed": False,
            "transferred_tensors": 0,
            "total_tensors": len(model.state_dict()),
        }
        return model.to(device), meta

    ckpt = _safe_load_checkpoint(ckpt_path, allow_unsafe_pickle=allow_unsafe_pickle)
    state, cfg_dict, is_deployed = _extract_state_and_config(ckpt)

    saved_names = ckpt.get("class_names") or (ckpt.get("metadata") or {}).get("class_names")
    saved_cat_ids = ckpt.get("category_ids") or (ckpt.get("metadata") or {}).get("category_ids")

    if is_deployed:
        variant_hint = str(ckpt.get("variant", "s2")).lower()
        base_cfg = NextConfig(**cfg_dict) if cfg_dict else _infer_config_from_deployed_state(state, variant_hint)
        if num_classes is not None and num_classes != int(base_cfg.num_classes):
            raise ValueError("A deployed checkpoint has a fixed class count. For training use best.pt, last.pt or a preset.")
        dep_shell = SparrowNext(base_cfg).eval().deploy(default_size=640)
        dep_shell.load_state_dict(state, strict=False)
        nc = int(base_cfg.num_classes)
        names = list(class_names or saved_names or (COCO80_NAMES if nc == 80 else [f"class_{i}" for i in range(nc)]))
        meta = {
            "source": str(ckpt_path),
            "preset": canonical or variant_hint,
            "status": spec_info.status if spec_info else "custom",
            "task": task or ckpt.get("task") or ("detect" if base_cfg.post_geom_coef and base_cfg.box_proto_coef == 0 else "segment"),
            "num_classes": nc,
            "class_names": names,
            "category_ids": list(saved_cat_ids) if saved_cat_ids else (COCO80_CATEGORY_IDS if nc == 80 and names == COCO80_NAMES else list(range(nc))),
            "is_deployed": True,
            "transferred_tensors": len(state),
            "total_tensors": len(state),
        }
        return dep_shell.to(device).eval(), meta

    if cfg_dict is None:
        raise ValueError(
            f"Checkpoint '{ckpt_path.name}' is a fused deployment artifact without training branches; "
            "use a training/EMA checkpoint (or official `sparrow` preset) to fine-tune on new classes."
        )

    work_cfg_dict = dict(cfg_dict)
    saved_nc = int(work_cfg_dict.get("num_classes", 80))
    target_nc = int(num_classes) if num_classes is not None else (len(class_names) if class_names else saved_nc)
    eff_task = (task or ckpt.get("task") or ("detect" if work_cfg_dict.get("post_geom_coef") and work_cfg_dict.get("box_proto_coef", 64) == 0 else "segment")).lower()
    is_detect = eff_task in ("detect", "detection", "bbox", "box")

    work_cfg_dict["num_classes"] = target_nc
    if is_detect and (target_nc != saved_nc or task is not None):
        work_cfg_dict["post_geom_coef"] = True
        work_cfg_dict["rep_extra_branches"] = True
        if target_nc != saved_nc:
            work_cfg_dict["box_proto_coef"] = 0
            work_cfg_dict["proto_boundary_aux"] = False

    # Filter out any unknown legacy keys before instantiating NextConfig
    valid_fields = set(NextConfig.__dataclass_fields__.keys())
    filtered_cfg = {k: v for k, v in work_cfg_dict.items() if k in valid_fields}
    cfg = NextConfig(**filtered_cfg)
    model = SparrowNext(cfg)

    dst_sd = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            compatible[k] = v
    model.load_state_dict(compatible, strict=False)

    if target_nc != saved_nc or (is_detect and not cfg_dict.get("post_geom_coef", False)):
        if is_detect:
            model.head.enable_denoise_funnel = True
            for hd in (model.head, getattr(model, "aux_head", None)):
                if hd is None:
                    continue
                for attr in ("coef_out", "coef_neg_out"):
                    ml = getattr(hd, attr, None)
                    if ml is not None:
                        for conv in ml:
                            nn.init.zeros_(conv.weight)
                            if conv.bias is not None:
                                nn.init.zeros_(conv.bias)
        if target_nc != saved_nc:
            init_detection_prior_bias_(model, prior_prob=0.0005 if (is_detect and target_nc <= 10) else 0.01)

    if class_names is not None:
        names = list(class_names)
    elif saved_names and len(saved_names) == target_nc:
        names = list(saved_names)
    elif target_nc == 80:
        names = list(COCO80_NAMES)
    else:
        names = [f"class_{i}" for i in range(target_nc)]

    cat_ids = (
        list(saved_cat_ids)
        if (saved_cat_ids and len(saved_cat_ids) == target_nc and target_nc == saved_nc)
        else (COCO80_CATEGORY_IDS if target_nc == 80 and names == COCO80_NAMES else list(range(target_nc)))
    )

    meta = {
        "source": str(ckpt_path),
        "preset": canonical or ckpt_path.stem,
        "status": spec_info.status if spec_info else ckpt.get("status", "custom"),
        "task": "detect" if is_detect else "segment",
        "num_classes": target_nc,
        "class_names": names,
        "category_ids": cat_ids,
        "is_deployed": False,
        "transferred_tensors": len(compatible),
        "total_tensors": len(dst_sd),
    }
    return model.to(device), meta


def verify_release_readiness(*, check_remote: bool = False, timeout: float = 5.0) -> dict[str, Any]:
    """Audit packaging name, `SHA256SUMS.txt`, local checkpoint integrity, `weights_only=True` safety, and optional remote URLs."""
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent
    pyproject_p = repo_root / "pyproject.toml"
    pkg_name = "sparrow-vision"
    if pyproject_p.is_file():
        for line in pyproject_p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("name") and "=" in s:
                pkg_name = s.split("=", 1)[1].strip().strip('"').strip("'")
                break
    else:
        try:
            import importlib.metadata as _im

            pkg_name = str(_im.metadata("sparrow-vision").get("Name") or "sparrow-vision")
        except Exception:
            pkg_name = "sparrow-vision"

    repo_sums_p = repo_root / "weights" / "SHA256SUMS.txt"
    pkg_sums_p = pkg_dir / "SHA256SUMS.txt"
    sums_p = repo_sums_p if repo_sums_p.is_file() else pkg_sums_p
    sums_map: dict[str, str] = {}
    if sums_p.is_file():
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                sums_map[parts[1].lstrip("*")] = parts[0].lower()

    sums_ok = True
    warnings_list: list[str] = []
    if repo_sums_p.is_file() and pkg_sums_p.is_file():
        if repo_sums_p.read_text(encoding="utf-8").strip() != pkg_sums_p.read_text(encoding="utf-8").strip():
            sums_ok = False
            warnings_list.append("weights/SHA256SUMS.txt and sparrow/SHA256SUMS.txt are out of sync")
    if sums_map:
        for spec in (*MODEL_REGISTRY.values(), *HISTORICAL_MODEL_REGISTRY.values()):
            if spec.sha256 and sums_map.get(spec.filename) != spec.sha256.lower():
                sums_ok = False
                warnings_list.append(f"SHA256SUMS.txt mismatch for {spec.filename}")
    else:
        sums_ok = False
        warnings_list.append("SHA256SUMS.txt manifest not found in weights/ or sparrow/")

    gh_base = os.environ.get("SPARROW_GITHUB_RELEASE_URL", DEFAULT_GITHUB_RELEASE_BASE).rstrip("/")
    hf_repo = os.environ.get("SPARROW_HF_REPO_ID", "").strip()
    hf_base = (
        f"https://huggingface.co/{hf_repo.strip('/')}/resolve/main"
        if hf_repo
        else os.environ.get("SPARROW_HF_RESOLVE_URL", DEFAULT_HF_RESOLVE_BASE).rstrip("/")
    )

    def _head_ok(url: str) -> bool:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "sparrow-vision/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= int(getattr(resp, "status", 200)) < 400
        except Exception:
            return False

    models_rep: dict[str, dict[str, Any]] = {}
    historical_rep: dict[str, dict[str, Any]] = {}
    all_local_ok = True
    all_remote_ok: bool | None = True if check_remote else None
    torch_safe = _parse_torch_major_minor() >= (2, 6)
    if not torch_safe:
        warnings_list.append(
            f"PyTorch {torch.__version__} < 2.6.0 does not provide hardened weights_only=True (GHSA-53q9-r3pm-6pq6)"
        )

    for key, spec in MODEL_REGISTRY.items():
        local_p = resolve_weights_path(key, auto_download=False, quiet=True, verify_hash=False)
        exists = local_p is not None and local_p.is_file()
        sha_ok = bool(exists and local_p is not None and _verify_sha256(local_p, spec.sha256))
        wo_safe = False
        if exists and local_p is not None and torch_safe:
            try:
                _ = torch.load(local_p, map_location="cpu", weights_only=True)
                wo_safe = True
            except Exception as exc:
                warnings_list.append(f"{spec.filename} failed weights_only=True load: {exc}")
        elif not exists:
            warnings_list.append(f"{spec.filename} not found locally")

        if not (exists and sha_ok and wo_safe):
            all_local_ok = False

        entry: dict[str, Any] = {
            "filename": spec.filename,
            "local_path": str(local_p) if local_p else None,
            "local_exists": exists,
            "sha256_ok": sha_ok,
            "weights_only_safe": wo_safe,
            "expected_sha256": spec.sha256,
        }
        if check_remote:
            gh_url = f"{gh_base}/{spec.filename}"
            hf_url = f"{hf_base}/{spec.filename}"
            gh_ok = _head_ok(gh_url)
            hf_ok = _head_ok(hf_url)
            entry["remote_github_ok"] = gh_ok
            entry["remote_hf_ok"] = hf_ok
            if not (gh_ok or hf_ok):
                all_remote_ok = False
                warnings_list.append(f"Remote mirrors unreachable for {spec.filename} ({gh_url}, {hf_url})")
        models_rep[key] = entry

    for key, spec in HISTORICAL_MODEL_REGISTRY.items():
        local_p = resolve_weights_path(key, auto_download=False, quiet=True, verify_hash=False)
        exists = local_p is not None and local_p.is_file()
        sha_ok = bool(exists and local_p is not None and _verify_sha256(local_p, spec.sha256))
        wo_safe = False
        if exists and local_p is not None and torch_safe:
            try:
                _ = torch.load(local_p, map_location="cpu", weights_only=True)
                wo_safe = True
            except Exception as exc:
                warnings_list.append(f"{spec.filename} failed weights_only=True load: {exc}")
        if exists and not (sha_ok and wo_safe):
            all_local_ok = False
        hist_entry: dict[str, Any] = {
            "filename": spec.filename,
            "local_path": str(local_p) if local_p else None,
            "local_exists": exists,
            "sha256_ok": sha_ok if exists else None,
            "weights_only_safe": wo_safe if exists else None,
            "expected_sha256": spec.sha256,
        }
        if check_remote:
            gh_url = f"{gh_base}/{spec.filename}"
            hf_url = f"{hf_base}/{spec.filename}"
            gh_ok = _head_ok(gh_url)
            hf_ok = _head_ok(hf_url)
            hist_entry["remote_github_ok"] = gh_ok
            hist_entry["remote_hf_ok"] = hf_ok
            if not (gh_ok or hf_ok):
                all_remote_ok = False
                warnings_list.append(f"Remote mirrors unreachable for {spec.filename} ({gh_url}, {hf_url})")
        historical_rep[key] = hist_entry

    if pkg_name != "sparrow-vision":
        warnings_list.append(f"Expected distribution name 'sparrow-vision', found '{pkg_name}'")

    return {
        "package_name": pkg_name,
        "import_name": "sparrow",
        "sha256sums_consistent": sums_ok,
        "local_ready": bool(all_local_ok and sums_ok and pkg_name == "sparrow-vision"),
        "remote_ready": all_remote_ok,
        "models": models_rep,
        "historical_models": historical_rep,
        "warnings": warnings_list,
    }

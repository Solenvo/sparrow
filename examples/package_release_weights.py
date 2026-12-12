"""Package clean, deduplicated, SHA-256 verified release `.pt` files into `./weights/` for GitHub Releases & HF Hub."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import torch

from sparrow.hub import MODEL_REGISTRY, _safe_load_checkpoint


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sanitize_checkpoint_metadata(raw_meta: Any) -> dict[str, Any]:
    """Flatten nested selection metadata, strip any duplicate `model` tensor dicts, and normalize keys."""
    if not isinstance(raw_meta, dict):
        return {}

    outer_keep = {
        k: v
        for k, v in raw_meta.items()
        if k not in ("format", "config", "model", "metadata", "training_state")
        and not isinstance(v, torch.Tensor)
    }
    inner = raw_meta.get("metadata")
    if isinstance(inner, dict):
        merged = {
            k: v
            for k, v in inner.items()
            if k not in ("model", "training_state") and not isinstance(v, torch.Tensor)
        }
        merged.update(outer_keep)
    else:
        merged = outer_keep

    if "yolo_teacher" in merged:
        val = merged.pop("yolo_teacher")
        if val is not None:
            merged["distill_teacher"] = val
        else:
            merged.setdefault("distill_teacher", None)

    merged["license"] = "Apache-2.0"
    return merged


def main() -> None:
    ap = argparse.ArgumentParser(description="Package clean, SHA-256 verified release weights.")
    ap.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Opt into unrestricted pickle loading for trusted legacy source checkpoints only",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = repo_root / "weights"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_lines: list[str] = []
    for key, spec in MODEL_REGISTRY.items():
        src = repo_root / spec.local_vault_relpath
        dst = out_dir / spec.filename
        if not src.is_file():
            if dst.is_file():
                digest = sha256_file(dst)
                size_mb = dst.stat().st_size / (1024 * 1024)
                print(f"[KEEP] {spec.filename:<22} ({size_mb:6.2f} MB)  sha256={digest}")
                manifest_lines.append(f"{digest}  {spec.filename}\n")
            else:
                print(f"[SKIP] {key}: vault source not found at {src}")
            continue

        ckpt = _safe_load_checkpoint(src, allow_unsafe_pickle=bool(args.allow_unsafe_pickle))
        src_weights = ckpt.get("model") if isinstance(ckpt.get("model"), dict) else ckpt["ema"]
        clean_payload = {
            "format": ckpt.get("format", "sparrow-next-v1"),
            "config": ckpt["config"],
            "model": src_weights,
            "metadata": sanitize_checkpoint_metadata(ckpt.get("metadata", {})),
        }

        tmp = dst.with_suffix(".pt.tmp")
        torch.save(clean_payload, tmp)
        tmp.replace(dst)

        # Verify bit-identical weight tensors
        reloaded = torch.load(dst, map_location="cpu", weights_only=True)
        assert list(reloaded["model"].keys()) == list(src_weights.keys())
        for t_key, t_val in src_weights.items():
            assert torch.equal(reloaded["model"][t_key], t_val), f"Tensor mismatch on {t_key}"

        digest = sha256_file(dst)
        size_mb = dst.stat().st_size / (1024 * 1024)
        tag = " [Preview / Beta]" if spec.status == "preview" else ""
        print(f"[OK] {spec.filename:<22} ({size_mb:6.2f} MB){tag}  sha256={digest}")
        manifest_lines.append(f"{digest}  {spec.filename}\n")

    if manifest_lines:
        manifest_txt = "".join(manifest_lines)
        sums_path = out_dir / "SHA256SUMS.txt"
        sums_path.write_text(manifest_txt, encoding="utf-8")
        pkg_sums_path = repo_root / "sparrow" / "SHA256SUMS.txt"
        pkg_sums_path.write_text(manifest_txt, encoding="utf-8")
        print(f"\nWrote release checksums -> {sums_path} and {pkg_sums_path}")


if __name__ == "__main__":
    main()

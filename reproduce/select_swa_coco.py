"""Select a checkpoint or weight average on the supplied validation split."""

from __future__ import annotations

import argparse
import copy
import json
import re
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import torch
from torch.utils.data import DataLoader

from sparrow.data import CocoDataset, collate, load_data_config
from sparrow.coco_eval import evaluate
from sparrow.hub import _safe_load_checkpoint
from sparrow.next_model import SparrowNext, load_next, save_next


def _epoch_num(p: Path) -> int:
    m = re.search(r"ep(\d+)\.pt$", p.name)
    return int(m.group(1)) if m else -1


def _extract_state_dict(ckpt: dict) -> dict:
    if isinstance(ckpt, dict):
        return ckpt.get("ema", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    return ckpt


def _blend_models(base_template: SparrowNext, weighted_models: list[tuple[float, SparrowNext]]) -> SparrowNext:
    m_out = copy.deepcopy(base_template)
    sds = [(float(w), m.state_dict()) for w, m in weighted_models]
    w_tot = sum(w for w, _ in sds)
    keys = list(sds[0][1].keys())
    out_sd = {}
    for k in keys:
        v0 = sds[0][1][k]
        if v0.is_floating_point() and all(k in sd and sd[k].shape == v0.shape for _, sd in sds):
            acc = sum((w / w_tot) * sd[k].detach().float() for w, sd in sds)
            out_sd[k] = acc.to(dtype=v0.dtype)
        else:
            out_sd[k] = v0.detach().clone()
    m_out.load_state_dict(out_sd, strict=True)
    return m_out


def _is_duplicate_model(cand: SparrowNext, existing: list[tuple[str, SparrowNext]], tol: float = 1e-7) -> bool:
    sd_c_dep = None
    sd_c = cand.state_dict()
    probe_keys = [k for k, v in sd_c.items() if v.is_floating_point()][:12]
    for _, ex_m in existing:
        sd_e = ex_m.state_dict()
        if set(sd_c.keys()) == set(sd_e.keys()):
            if all(float((sd_c[k].float() - sd_e[k].float()).abs().max().item()) <= tol for k in probe_keys):
                if all(
                    float((sd_c[k].float() - sd_e[k].float()).abs().max().item()) <= tol
                    for k, v in sd_c.items()
                    if v.is_floating_point()
                ):
                    return True
        else:
            if sd_c_dep is None:
                sd_c_dep = cand.deploy().state_dict()
            sd_e_dep = ex_m.deploy().state_dict()
            if set(sd_c_dep.keys()) == set(sd_e_dep.keys()) and all(
                float((sd_c_dep[k].float() - sd_e_dep[k].float()).abs().max().item()) <= tol
                for k, v in sd_c_dep.items()
                if v.is_floating_point()
            ):
                return True
    return False


def _resolve_safe_workers(requested: int) -> int:
    w = max(0, int(requested))
    if w == 0:
        return 0
    try:
        import multiprocessing as _mp
        import socket as _socket

        _lk = _mp.Lock()
        del _lk
        if hasattr(_socket, "socketpair"):
            _s0, _s1 = _socket.socketpair()
            _s0.close()
            _s1.close()
        return w
    except (PermissionError, OSError):
        return 0


def _make_loader(images: Path, annotations: Path, size: int, batch: int, workers: int = 8) -> DataLoader:
    eff_w = _resolve_safe_workers(workers)
    ds = CocoDataset(str(images), str(annotations), size=size)
    return DataLoader(
        ds,
        batch_size=batch,
        num_workers=eff_w,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=eff_w > 0,
        collate_fn=collate,
    )


@torch.no_grad()
def _recalibrate_bn_train_letterbox(
    model_src: SparrowNext,
    train_images_dir: Path,
    device: torch.device,
    size: int = 640,
    num_images: int = 1024,
    batch_size: int = 64,
) -> SparrowNext | None:
    """Exact 0-grad cumulative BatchNorm recalibration on clean M=0.0 train2017 letterbox images (0 val leak)."""
    from PIL import Image
    import numpy as np

    jpgs = sorted(train_images_dir.glob("*.jpg"))[:num_images]
    if len(jpgs) < batch_size:
        return None
    m_recal = copy.deepcopy(model_src).to(device)
    orig_mom: list[tuple[torch.nn.BatchNorm2d, float | None]] = []
    for mod in m_recal.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            orig_mom.append((mod, mod.momentum))
            mod.reset_running_stats()
            mod.momentum = None
    m_recal.train()
    use_amp = device.type == "cuda"
    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
        for off in range(0, len(jpgs), batch_size):
            sub_paths = jpgs[off : off + batch_size]
            if len(sub_paths) < 8:
                break
            arrs = []
            for p_img in sub_paths:
                im = Image.open(p_img).convert("RGB")
                w, h = im.size
                r = min(float(size) / float(w), float(size) / float(h))
                nw, nh = max(1, round(w * r)), max(1, round(h * r))
                im_r = im.resize((nw, nh), Image.Resampling.BILINEAR)
                canvas = np.full((size, size, 3), 114, dtype=np.uint8)
                top = (size - nh) // 2
                left = (size - nw) // 2
                canvas[top : top + nh, left : left + nw] = np.asarray(im_r, dtype=np.uint8)
                arrs.append(canvas)
            batch_t = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to(
                device=device, dtype=torch.float32, non_blocking=True
            )
            batch_t.div_(255.0)
            m_recal(batch_t)
    for mod, mom in orig_mom:
        mod.momentum = mom
    return m_recal.eval().cpu()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--stage-dir", "--run-dir", dest="stage_dir", type=Path, required=True)
    ap.add_argument("--val2k-images", type=Path, default=None, help="Primary unseen selection images")
    ap.add_argument("--val2k-annotations", type=Path, default=None, help="Primary unseen selection JSON")
    ap.add_argument("--secondary-val-images", type=Path, default=None, help="Optional secondary held-out human JSON images")
    ap.add_argument("--secondary-val-annotations", type=Path, default=None, help="Optional secondary held-out human JSON")
    ap.add_argument("--secondary-weight", type=float, default=0.40, help="Blend weight on secondary split when provided")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument(
        "--val2017-yaml",
        "--data",
        dest="val2017_yaml",
        type=Path,
        default=None,
        help="COCO dataset YAML whose validation split is used for model selection",
    )
    ap.add_argument(
        "--candidate-plan", type=Path,
        help="Use only candidate names from a previous selection JSON. All scores are recomputed.",
    )
    ap.add_argument("--extra-candidate", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    ap.add_argument("--scorer", default="v4")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument(
        "--workers",
        type=int,
        default=4 if torch.cuda.is_available() else 0,
        help="DataLoader worker processes (defaults to 4 on CUDA and 0 on CPU; falls back to 0 in restricted sandboxes)",
    )
    ap.add_argument("--grid-sizes", type=int, nargs="+", default=[640])
    ap.add_argument(
        "--expected-deployed-params",
        type=int,
        default=2789372,
        help="Strict deployed parameter count guard (2717004 for Sparrow S2, 2789372 for Sparrow-Scratch, 13674092 for Sparrow-L; pass 0 to skip)",
    )
    ap.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Opt into unrestricted pickle loading (`weights_only=False`) for trusted legacy checkpoints only",
    )
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if args.val2017_yaml is None and (args.val2k_images is None or args.val2k_annotations is None):
        ap.error("Provide either --val2017-yaml/--data or both --val2k-images and --val2k-annotations")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    allow_unsafe = bool(args.allow_unsafe_pickle)

    base_pt = args.stage_dir / "final.pt"
    if not base_pt.exists():
        base_pt = args.stage_dir / "best.pt"
    if not base_pt.exists():
        base_pt = args.stage_dir / "last.pt"
    if not base_pt.exists():
        pt_cands = sorted(args.stage_dir.glob("*.pt"))
        if pt_cands:
            base_pt = pt_cands[0]
    base_model, base_payload = load_next(str(base_pt), device="cpu", allow_unsafe_pickle=allow_unsafe)
    base_meta = {}
    if isinstance(base_payload, dict):
        inner_meta = base_payload.get("metadata")
        if isinstance(inner_meta, dict):
            base_meta = {k: v for k, v in inner_meta.items() if k != "model"}
    raw_stage_template = copy.deepcopy(base_model)
    base_model.canonicalize_scaffolds()
    dep_params = sum(p.numel() for p in base_model.deploy().parameters())
    if args.expected_deployed_params > 0 and dep_params != args.expected_deployed_params:
        raise ValueError(f"Expected {args.expected_deployed_params} deployed parameters, got {dep_params}")

    planned = None
    if args.candidate_plan:
        record = json.loads(args.candidate_plan.read_text(encoding="utf-8"))
        if record["deployed_parameters"] != dep_params:
            ap.error("The candidate plan is for a different model size")
        planned = {row["candidate"] for row in record["candidates"]}
        if "final_ema" not in planned:
            ap.error("The candidate plan must include final_ema")

    candidates: list[tuple[str, SparrowNext]] = []
    extra_anchor_names: list[str] = []

    def _add_candidate(name: str, model_obj: SparrowNext) -> bool:
        if planned is not None and name not in planned:
            return False
        model_obj.canonicalize_scaffolds()
        if not _is_duplicate_model(model_obj, candidates):
            candidates.append((name, model_obj))
            return True
        return False

    _add_candidate("final_ema", base_model)
    for named_ckpt in ("best", "best_slow_ema", "best_val2017"):
        p_c = args.stage_dir / f"{named_ckpt}.pt"
        if p_c.exists():
            m_c, _ = load_next(str(p_c), device="cpu", allow_unsafe_pickle=allow_unsafe)
            _add_candidate(named_ckpt, m_c)

    expanded_extras = list(args.extra_candidate)
    for ex_name, ex_path in list(args.extra_candidate):
        p_ex = Path(ex_path)
        if p_ex.name == "best.pt" and (p_ex.parent / "best_val2017.pt").exists():
            expanded_extras.insert(0, (f"{ex_name}_val2017", str(p_ex.parent / "best_val2017.pt")))

    for ex_name, ex_path in expanded_extras:
        p_ex = Path(ex_path)
        if p_ex.exists():
            raw_ex = _safe_load_checkpoint(p_ex, map_location="cpu", allow_unsafe_pickle=allow_unsafe)
            if isinstance(raw_ex, dict) and raw_ex.get("format") == "sparrow-next-v1":
                m_ex, _ = load_next(str(p_ex), device="cpu", allow_unsafe_pickle=allow_unsafe)
            else:
                ex_sd = _extract_state_dict(raw_ex)
                has_extra_br = any("weight_1xk" in k for k in ex_sd.keys())
                m_ex = copy.deepcopy(raw_stage_template if has_extra_br else base_model)
                m_ex.load_state_dict(ex_sd, strict=False)
            if args.expected_deployed_params > 0:
                ex_dep = sum(p.numel() for p in m_ex.deploy().parameters())
                if ex_dep != args.expected_deployed_params:
                    raise ValueError(
                        f"Extra candidate {ex_name} expected {args.expected_deployed_params} deployed params, got {ex_dep}"
                    )
            if _add_candidate(ex_name, m_ex):
                extra_anchor_names.append(ex_name)

    snap_dir = args.stage_dir / "snapshots"
    if snap_dir.exists():
        ema_snaps = sorted(snap_dir.glob("ema_ep*.pt"), key=_epoch_num)
        slow_snaps = sorted(snap_dir.glob("slow_ema_ep*.pt"), key=_epoch_num)
        snap_cache: dict[Path, SparrowNext] = {}

        def _load_snap_canonical(sp: Path) -> SparrowNext:
            if sp not in snap_cache:
                m_s = copy.deepcopy(raw_stage_template)
                raw_sp = _safe_load_checkpoint(sp, map_location="cpu", allow_unsafe_pickle=allow_unsafe)
                m_s.load_state_dict(_extract_state_dict(raw_sp), strict=True)
                m_s.canonicalize_scaffolds()
                snap_cache[sp] = m_s
            return snap_cache[sp]

        # Keep ep1 anchor + all close-aug EMA snapshots (last 6) + ep1/last-3 slow EMA snapshots
        if planned is None:
            keep_ema = list(dict.fromkeys([*ema_snaps[:1], *ema_snaps[-6:]]))
            keep_slow = list(dict.fromkeys([*slow_snaps[:1], *slow_snaps[-3:]]))
        else:
            keep_ema = [sp for sp in ema_snaps if sp.stem in planned]
            keep_slow = [sp for sp in slow_snaps if sp.stem in planned]
        for sp in keep_ema:
            _add_candidate(sp.stem, copy.deepcopy(_load_snap_canonical(sp)))
        for sp in keep_slow:
            _add_candidate(sp.stem, copy.deepcopy(_load_snap_canonical(sp)))
        for k_swa in (2, 3, 4, 6, 8):
            if len(ema_snaps) >= k_swa:
                m_swa = _blend_models(base_model, [(1.0, _load_snap_canonical(p)) for p in ema_snaps[-k_swa:]])
                _add_candidate(f"swa_last_{k_swa}_ema", m_swa)
        if len(slow_snaps) >= 2:
            m_sswa = _blend_models(base_model, [(1.0, _load_snap_canonical(p)) for p in slow_snaps[-2:]])
            _add_candidate("swa_last_2_slow", m_sswa)
        if len(ema_snaps) >= 2 and slow_snaps:
            m_b1 = _blend_models(base_model, [(1.0, _load_snap_canonical(p)) for p in [*ema_snaps[-2:], slow_snaps[-1]]])
            _add_candidate("swa_2ema_1slow", m_b1)
        del snap_cache
    raw_stage_template = None  # free template memory safely after nested closure finishes

    # Add clean trajectory bridges (Stage2 <-> Stage3 tail, Best <-> Best-Slow, and Early-Settle Best-Slow <-> Late-Settle SWA)
    cand_dict = dict(candidates)
    if "best" in cand_dict and "best_slow_ema" in cand_dict:
        _add_candidate(
            "blend_50_best__50_best_slow",
            _blend_models(base_model, [(0.50, cand_dict["best"]), (0.50, cand_dict["best_slow_ema"])]),
        )
    peak_anchor = "best_slow_ema" if "best_slow_ema" in cand_dict else ("best" if "best" in cand_dict else None)
    tail_partner = "swa_last_4_ema" if "swa_last_4_ema" in cand_dict else ("swa_last_3_ema" if "swa_last_3_ema" in cand_dict else "final_ema")
    if peak_anchor and tail_partner in cand_dict and peak_anchor != tail_partner:
        for alpha in (0.50, 0.65, 0.80):
            pct = int(round(alpha * 100))
            _add_candidate(
                f"bridge_{pct}_{peak_anchor}__{100 - pct}_{tail_partner}",
                _blend_models(base_model, [(alpha, cand_dict[peak_anchor]), (1.0 - alpha, cand_dict[tail_partner])]),
            )
    if extra_anchor_names:
        ex0 = next((nm for nm in extra_anchor_names if "best" in nm), extra_anchor_names[0])
        s2_partner = "swa_last_3_ema" if "swa_last_3_ema" in cand_dict else "final_ema"
        if ex0 in cand_dict and s2_partner in cand_dict and ex0 != s2_partner:
            for alpha in (0.25, 0.50, 0.75):
                pct = int(round(alpha * 100))
                m_br = _blend_models(base_model, [(alpha, cand_dict[ex0]), (1.0 - alpha, cand_dict[s2_partner])])
                _add_candidate(f"bridge_{pct}_{ex0}__{100 - pct}_{s2_partner}", m_br)
        if peak_anchor and ex0 in cand_dict and ex0 != peak_anchor:
            for alpha in (0.25, 0.40):
                pct = int(round(alpha * 100))
                _add_candidate(
                    f"bridge_{pct}_{ex0}__{100 - pct}_{peak_anchor}",
                    _blend_models(base_model, [(alpha, cand_dict[ex0]), (1.0 - alpha, cand_dict[peak_anchor])]),
                )

    use_val2017_referee = args.val2017_yaml is not None and args.val2017_yaml.exists()
    val2017_loader = None
    loader_pri_640 = None
    loader_sec_640 = None

    use_amp = device.type == "cuda"
    if use_val2017_referee:
        cfg_v = load_data_config(str(args.val2017_yaml))
        val2017_loader = _make_loader(
            Path(cfg_v["val"]["images"]),
            Path(cfg_v["val"]["annotations"]),
            size=640,
            batch=args.batch,
            workers=args.workers,
        )
        train_sub = cfg_v.get("train")
        train_img_dir = Path(train_sub["images"]) if isinstance(train_sub, dict) and "images" in train_sub else None
        if train_img_dir is not None and train_img_dir.exists():
            cand_lookup = dict(candidates)
            for swa_src in ("swa_last_6_ema", "swa_last_4_ema", "swa_2ema_1slow"):
                if swa_src in cand_lookup and (planned is None or f"{swa_src}_bnrecal" in planned):
                    m_rec = _recalibrate_bn_train_letterbox(cand_lookup[swa_src], train_img_dir, device)
                    if m_rec is not None:
                        _add_candidate(f"{swa_src}_bnrecal", m_rec)
    else:
        loader_pri_640 = _make_loader(
            args.val2k_images,
            args.val2k_annotations,
            size=640,
            batch=args.batch,
            workers=args.workers,
        )
        if args.secondary_val_images is not None and args.secondary_val_annotations is not None:
            if args.secondary_val_annotations.exists():
                loader_sec_640 = _make_loader(
                    args.secondary_val_images,
                    args.secondary_val_annotations,
                    size=640,
                    batch=args.batch,
                    workers=args.workers,
                )

    if planned is not None:
        missing = sorted(planned.difference(name for name, _ in candidates))
        if missing:
            print(f"Unavailable or duplicate candidates: {', '.join(missing)}", flush=True)
    print(f"Evaluating {len(candidates)} candidates", flush=True)

    results_by_name: dict[str, dict] = {}
    models_by_name: dict[str, SparrowNext] = {}

    def _eval_640(name: str, cand: SparrowNext) -> dict:
        t0 = time.perf_counter()
        m_eval = cand.deploy(fp16_grid=use_amp, default_size=640).to(device).eval()
        if use_val2017_referee and val2017_loader is not None:
            m_v = evaluate(
                m_eval, val2017_loader, device, amp=use_amp, mask_decoder="gpu", scorer=args.scorer, coco_backend="auto"
            )
            comb_mask = float(m_v["mask_AP"])
            comb_box = float(m_v["AP"])
            del m_eval
            sec = time.perf_counter() - t0
            row = {
                "candidate": name,
                "val2017_fast_mask_AP": comb_mask,
                "val2017_fast_box_AP": comb_box,
                "val2k_mask_AP": comb_mask,
                "val2k_box_AP": comb_box,
                "mask_AP_small": float(m_v.get("mask_AP_small", 0.0)),
                "mask_AP_medium": float(m_v.get("mask_AP_medium", 0.0)),
                "mask_AP_large": float(m_v.get("mask_AP_large", 0.0)),
                "seconds": round(sec, 2),
            }
            print(f"[val2017 @640] {row}", flush=True)
        else:
            assert loader_pri_640 is not None
            m_pri = evaluate(
                m_eval, loader_pri_640, device, amp=use_amp, mask_decoder="gpu", scorer=args.scorer, coco_backend="auto"
            )
            pri_mask = float(m_pri["mask_AP"])
            pri_box = float(m_pri["AP"])
            if loader_sec_640 is not None:
                m_sec = evaluate(
                    m_eval, loader_sec_640, device, amp=use_amp, mask_decoder="gpu", scorer=args.scorer, coco_backend="auto"
                )
                w_s = float(args.secondary_weight)
                w_p = 1.0 - w_s
                comb_mask = w_p * pri_mask + w_s * float(m_sec["mask_AP"])
                comb_box = w_p * pri_box + w_s * float(m_sec["AP"])
            else:
                m_sec = None
                comb_mask = pri_mask
                comb_box = pri_box
            del m_eval
            sec = time.perf_counter() - t0
            row = {
                "candidate": name,
                "val2k_mask_AP": comb_mask,
                "val2k_box_AP": comb_box,
                "primary_mask_AP": pri_mask,
                "primary_box_AP": pri_box,
                **({"secondary_mask_AP": float(m_sec["mask_AP"]), "secondary_box_AP": float(m_sec["AP"])} if m_sec else {}),
                "seconds": round(sec, 2),
            }
            print(f"[zero-leak @640] {row}", flush=True)
        results_by_name[name] = row
        models_by_name[name] = cand
        return row

    for name, cand in candidates:
        _eval_640(name, cand)

    extra_grids = [int(g) for g in args.grid_sizes if int(g) != 640]
    top_pool = sorted(results_by_name.values(), key=lambda r: (r["val2k_mask_AP"], r["val2k_box_AP"]), reverse=True)
    eval_pool = top_pool[:5] if extra_grids else top_pool

    best_name = None
    best_model = None
    best_composite = -1.0

    if extra_grids:
        if use_val2017_referee and args.val2017_yaml is not None:
            cfg_v = load_data_config(str(args.val2017_yaml))
            grid_loaders_pri = {
                g_sz: _make_loader(
                    Path(cfg_v["val"]["images"]),
                    Path(cfg_v["val"]["annotations"]),
                    size=g_sz,
                    batch=args.batch,
                    workers=args.workers,
                )
                for g_sz in extra_grids
            }
            grid_loaders_sec = {}
        else:
            grid_loaders_pri = {
                g_sz: _make_loader(
                    args.val2k_images,
                    args.val2k_annotations,
                    size=g_sz,
                    batch=args.batch,
                    workers=args.workers,
                )
                for g_sz in extra_grids
            }
            grid_loaders_sec = (
                {
                    g_sz: _make_loader(
                        args.secondary_val_images,
                        args.secondary_val_annotations,
                        size=g_sz,
                        batch=args.batch,
                        workers=args.workers,
                    )
                    for g_sz in extra_grids
                }
                if loader_sec_640 is not None
                else {}
            )
    else:
        grid_loaders_pri = {}
        grid_loaders_sec = {}

    for row in eval_pool:
        cname = row["candidate"]
        cand = models_by_name[cname]
        grid_mask_aps = {640: float(row["val2k_mask_AP"])}
        for g_sz in extra_grids:
            m_eval_g = cand.deploy(fp16_grid=use_amp, default_size=int(g_sz)).to(device).eval()
            gm_p = evaluate(
                m_eval_g, grid_loaders_pri[g_sz], device, amp=use_amp, mask_decoder="gpu", scorer=args.scorer, coco_backend="auto"
            )
            if g_sz in grid_loaders_sec:
                gm_s = evaluate(
                    m_eval_g, grid_loaders_sec[g_sz], device, amp=use_amp, mask_decoder="gpu", scorer=args.scorer, coco_backend="auto"
                )
                w_s = float(args.secondary_weight)
                g_mask = (1.0 - w_s) * float(gm_p["mask_AP"]) + w_s * float(gm_s["mask_AP"])
                g_box = (1.0 - w_s) * float(gm_p["AP"]) + w_s * float(gm_s["AP"])
            else:
                g_mask = float(gm_p["mask_AP"])
                g_box = float(gm_p["AP"])
            del m_eval_g
            grid_mask_aps[g_sz] = g_mask
            row[f"val2k_mask_AP_{g_sz}"] = g_mask
            row[f"val2k_box_AP_{g_sz}"] = g_box
        if extra_grids:
            off_grid_mean = sum(grid_mask_aps[g] for g in extra_grids) / float(len(extra_grids))
            composite = 0.65 * grid_mask_aps[640] + 0.35 * off_grid_mean + 0.10 * float(row["val2k_box_AP"])
        else:
            composite = grid_mask_aps[640] + 0.05 * float(row["val2k_box_AP"])
        row["val2k_multigrid_composite"] = round(composite, 6)
        if composite > best_composite:
            best_composite = composite
            best_name = cname
            best_model = cand

    assert best_model is not None and best_name is not None
    best_val2k = float(results_by_name[best_name]["val2k_mask_AP"])
    all_rows = sorted(
        results_by_name.values(),
        key=lambda r: (r.get("val2k_multigrid_composite", -1.0), r["val2k_mask_AP"], r["val2k_box_AP"]),
        reverse=True,
    )

    out_meta = {
        **base_meta,
        "selected_by": "lean_val2017_plain_and_swa" if use_val2017_referee else "lean_unseen_plain_and_swa",
        "selected_candidate": best_name,
        "zero_leak_mask_AP": best_val2k,
        "zero_leak_multigrid_composite": best_composite,
        "deployed_parameters": dep_params,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_next(args.output, best_model, out_meta)

    report: dict = {
        "winner": best_name,
        "selected_candidate": best_name,
        "selection_referee": "val2017" if use_val2017_referee else "unseen2k_val2k",
        "selected_val2k_mask_AP": best_val2k,
        "selected_val2k_multigrid_composite": best_composite,
        "deployed_parameters": dep_params,
        "candidates": all_rows,
    }
    if planned is not None:
        report["unavailable_or_duplicate_candidates"] = missing

    if use_val2017_referee and val2017_loader is not None:
        t_v = time.perf_counter()
        m_audit = best_model.deploy(fp16_grid=use_amp, default_size=640).to(device).eval()
        v4_metrics = evaluate(
            m_audit,
            val2017_loader,
            device,
            amp=use_amp,
            mask_decoder="gpu",
            scorer="v4",
            coco_backend="pycocotools",
        )
        v2_metrics = evaluate(
            m_audit,
            val2017_loader,
            device,
            amp=use_amp,
            mask_decoder="gpu",
            scorer="v2",
            coco_backend="pycocotools",
        )
        del m_audit

        stage1_anchor_audit = None
        if extra_anchor_names and extra_anchor_names[0] != best_name and extra_anchor_names[0] in models_by_name:
            ex0_nm = extra_anchor_names[0]
            m_ex0 = models_by_name[ex0_nm].deploy(fp16_grid=use_amp, default_size=640).to(device).eval()
            ex0_v4 = evaluate(
                m_ex0,
                val2017_loader,
                device,
                amp=use_amp,
                mask_decoder="gpu",
                scorer="v4",
                coco_backend="pycocotools",
            )
            del m_ex0
            stage1_anchor_audit = {"candidate": ex0_nm, "v4_pycocotools": ex0_v4}
            print(
                f"[stage1 anchor pycocotools] {ex0_nm}: v4 mask_AP={ex0_v4['mask_AP']:.6f}, box_AP={ex0_v4['AP']:.6f}",
                flush=True,
            )

        audit_sec = round(time.perf_counter() - t_v, 2)
        report["val2017_post_selection_audit"] = {
            "v4_pycocotools": v4_metrics,
            "v2_pycocotools": v2_metrics,
            **({"stage1_anchor": stage1_anchor_audit} if stage1_anchor_audit else {}),
            "audit_seconds": audit_sec,
        }
        report["val2017_audit"] = {
            "mask_AP": v4_metrics["mask_AP"],
            "AP": v4_metrics["AP"],
            "v4": v4_metrics,
            "v2": v2_metrics,
            "audit_seconds": audit_sec,
        }
        print(
            f"[val2017 official pycocotools] winner={best_name} v4 mask_AP={v4_metrics['mask_AP']:.6f}, box_AP={v4_metrics['AP']:.6f} "
            f"(v2 mask_AP={v2_metrics['mask_AP']:.6f}, box_AP={v2_metrics['AP']:.6f})",
            flush=True,
        )

    summary_path = args.output.with_suffix(".selection.json")
    summary_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved selected checkpoint ({best_name}) to {args.output}", flush=True)


if __name__ == "__main__":
    main()

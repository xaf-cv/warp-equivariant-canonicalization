#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

from wec import WEC, WECConfig

if __package__:
    from . import visualization as viz
else:
    import visualization as viz


@dataclass
class MatchResult:
    n_matches: int
    n_inliers: int
    inlier_ratio: float
    F: list | None
    geometry_estimated: bool
    coordinate_frame: str = "resized_input_pixels"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="example_match.py")
    parser.add_argument("--matcher", default="ELoFTR")
    parser.add_argument(
        "--eloftr-weights", type=Path, default=Path("weights/eloftr_outdoor.ckpt")
    )
    parser.add_argument("--ckpt-g", type=Path, required=True)
    parser.add_argument("--ckpt-m", type=Path)
    parser.add_argument("--img-modality", type=Path, required=True)
    parser.add_argument("--img-reference", type=Path, required=True)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--ransac-thr", type=float, default=1.0)
    parser.add_argument("--ransac-max-iters", type=int, default=1_000_000)
    parser.add_argument("--confidence", type=float, default=0.999999)
    parser.add_argument("--matching-threshold", type=float, default=0.2)
    parser.add_argument("--reproj-thr", type=float, default=viz.DEFAULT_REPROJ_ERR_THR)
    parser.add_argument("--outdir", type=Path, default=Path("out"))
    for flag in (
        "save-npz",
        "save-json",
        "save-viz",
        "show",
        "stack-matches-vertical",
        "save-match-confidence-hist",
        "save-centerline-viz",
        "save-decoder-feats",
        "save-keypoint-affinity",
    ):
        parser.add_argument(f"--{flag}", action="store_true")
    parser.add_argument("--viz-format", choices=("jpg", "png", "pdf"), default="pdf")
    parser.add_argument("--match-confidence-hist-bins", type=int, default=100)
    parser.add_argument(
        "--centerline-image", choices=("reference", "modality"), default="modality"
    )
    parser.add_argument("--centerline-hist-bins", type=int, default=128)
    parser.add_argument(
        "--decoder-feat-levels", type=int, nargs="+", default=list(range(6))
    )
    parser.add_argument("--affinity-seed", type=int, default=0)
    parser.add_argument("--affinity-match-index", type=int)
    args = parser.parse_args(argv)
    if args.matcher.lower() == "eloftr":
        args.matcher = "ELoFTR"
    if not (
        0 < args.confidence < 1
        and args.ransac_thr > 0
        and args.ransac_max_iters > 0
        and args.reproj_thr > 0
    ):
        parser.error("Invalid geometric estimation settings")
    if min(args.match_confidence_hist_bins, args.centerline_hist_bins) < 1:
        parser.error("Histogram bin counts must be positive")
    if any(not 0 <= level < 6 for level in args.decoder_feat_levels):
        parser.error("Decoder levels must be in [0, 5]")
    if args.affinity_seed < 0 or (
        args.affinity_match_index is not None and args.affinity_match_index < 0
    ):
        parser.error("Affinity seed and index must be nonnegative")
    if args.matcher == "ELoFTR" and args.ckpt_m is None:
        parser.error("Native co-adapted ELoFTR requires --ckpt-m")
    if args.matcher != "ELoFTR" and args.ckpt_m is not None:
        parser.error("--ckpt-m is only applicable to native ELoFTR")
    return args


def make_model(args, device):
    model = WEC(
        WECConfig(
            MATCHER_NAME=args.matcher,
            ELOFTR_PATH_WEIGHTS=args.eloftr_weights,
            ELOFTR_THRESHOLD=args.matching_threshold,
            DEVICE=str(device),
        )
    )
    model.load_weights(args.ckpt_g, args.ckpt_m)
    model.eval()
    return model.to(device)


@torch.inference_mode()
def run_match(model, mod, ref, args):
    result = model.match(mod, ref)
    p0, p1, scores = result.kpts0, result.kpts1, result.scores
    verification = None
    p0 = p0.detach().cpu().numpy().astype(np.float64).reshape(-1, 2)
    p1 = p1.detach().cpu().numpy().astype(np.float64).reshape(-1, 2)
    scores = scores.detach().cpu().numpy().astype(np.float32).reshape(-1)
    valid = viz.valid_correspondences(p0, p1, scores, mod.shape[-2:], ref.shape[-2:])
    if verification is not None:
        if verification.shape != scores.shape:
            raise ValueError("Verification scores and correspondences are not aligned")
        valid &= np.isfinite(verification)
        verification = verification[valid]
    p0, p1, scores = p0[valid], p1[valid], scores[valid]
    matrix, mask = viz.estimate_fundamental(
        p0, p1, args.ransac_thr, args.ransac_max_iters, args.confidence
    )
    return p0, p1, scores, verification, matrix, mask


def main(argv=None):
    args = parse_args(argv)
    if not args.show:
        plt.switch_backend("Agg")
    out = args.outdir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    model = make_model(args, device)
    size = model.cfg.SIZE
    mod_bgr, mod = viz.load_image(args.img_modality, size)
    ref_bgr, ref = viz.load_image(args.img_reference, size)
    mod_rgb = cv2.cvtColor(mod_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    ref_img = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    mod, ref = mod.to(device), ref.to(device)
    p0, p1, scores, verification, matrix, mask = run_match(model, mod, ref, args)
    n_inliers = int(mask.sum()) if mask is not None else 0
    summary = MatchResult(
        len(scores),
        n_inliers,
        n_inliers / max(1, len(scores)),
        matrix.tolist() if matrix is not None else None,
        matrix is not None,
    )
    report = json.dumps(asdict(summary), indent=2)
    print(report)
    if args.save_json:
        (out / "summary.json").write_text(report)
    if args.save_npz:
        data = dict(
            kpts_mod=p0.astype(np.float32),
            kpts_ref=p1.astype(np.float32),
            scores=scores,
            inlier_mask=(
                mask.astype(np.uint8)
                if mask is not None
                else np.empty(0, dtype=np.uint8)
            ),
            F=matrix if matrix is not None else np.empty((0, 0), dtype=np.float64),
            geometry_estimated=matrix is not None,
            img_modality=str(args.img_modality),
            img_reference=str(args.img_reference),
            modality_hw=mod_bgr.shape[:2],
            reference_hw=ref_bgr.shape[:2],
            coordinate_frame="resized_input_pixels",
        )
        if verification is not None:
            data["verification_scores"] = verification
        np.savez_compressed(out / "matches.npz", **data)
    fmt = args.viz_format
    if args.save_match_confidence_hist:
        viz.save_histogram(
            out / f"match_confidence_hist.{fmt}",
            scores,
            mask,
            args.show,
            args.match_confidence_hist_bins,
        )
    if args.save_viz or args.show:
        viz.save_pair(
            out / f"originals.{fmt}",
            ref_img,
            mod_rgb,
            ("Reference", "Modality"),
            args.show,
            args.stack_matches_vertical,
        )
    features = args.save_decoder_feats or args.save_keypoint_affinity
    images = args.save_viz or args.show or args.save_centerline_viz
    if not (features or images):
        return
    if features:
        mod_raw, mod_aux = model.translate_with_features(mod)
        ref_raw, ref_aux = model.translate_with_features(ref)
        items = [("Reference", ref_img, ref_aux), ("Modality", mod_rgb, mod_aux)]
        points = [p1, p0]
        if args.save_decoder_feats:
            viz.save_decoder_features(
                out, items, args.decoder_feat_levels, size, fmt, args.show
            )
        if args.save_keypoint_affinity:
            viz.save_keypoint_affinity(
                out,
                items,
                points,
                args.decoder_feat_levels,
                size,
                fmt,
                args.show,
                args.affinity_seed,
                args.affinity_match_index,
            )
    else:
        mod_raw = model.translate(mod)
        ref_raw = model.translate(ref)
    if not images:
        return
    raw_mod = viz.display_image(mod_raw)
    raw_ref = viz.display_image(ref_raw)
    display_ref = viz.display_image(viz.oslo_rgb(ref_raw))
    display_mod = viz.display_image(viz.oslo_rgb(mod_raw))
    titles = ("WEC (Reference)", "WEC (Modality)")
    if args.save_centerline_viz:
        if args.centerline_image == "reference":
            viz.save_centerline(
                out / f"centerline_reference.{fmt}",
                ref_img,
                display_ref,
                raw_ref,
                ("Input Reference", "WEC Reference"),
                args.show,
                args.centerline_hist_bins,
                canonical=True,
            )
        else:
            viz.save_centerline(
                out / f"centerline_modality.{fmt}",
                mod_rgb,
                display_mod,
                raw_mod,
                ("Input Modality", "WEC Modality"),
                args.show,
                args.centerline_hist_bins,
                canonical=True,
            )
    if args.save_viz or args.show:
        viz.save_pair(
            out / f"wec_imgs.{fmt}",
            display_ref,
            display_mod,
            titles,
            args.show,
            args.stack_matches_vertical,
        )
        viz.save_matches(
            out / f"wec_matches.{fmt}",
            display_ref,
            display_mod,
            titles,
            p0,
            p1,
            matrix,
            args.show,
            args.stack_matches_vertical,
            args.reproj_thr,
        )
        viz.save_pair(
            out / f"wec_imgs_raw_unit.{fmt}",
            raw_ref,
            raw_mod,
            ("Raw WEC (Reference, 0–1)", "Raw WEC (Modality, 0–1)"),
            args.show,
            args.stack_matches_vertical,
        )
        viz.save_pair(
            out / f"wec_imgs_sigma6_no_oslo.{fmt}",
            viz.display_image(viz.sigma6_unit(ref_raw)),
            viz.display_image(viz.sigma6_unit(mod_raw)),
            ("6-sigma WEC (Reference)", "6-sigma WEC (Modality)"),
            args.show,
            args.stack_matches_vertical,
        )


if __name__ == "__main__":
    main()

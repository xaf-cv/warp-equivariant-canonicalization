from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

if __package__:
    from . import video
    from .example_match import make_model
else:
    import video
    from example_match import make_model


CANONICAL = True


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="example_video.py")
    parser.add_argument("--matcher", default="ELoFTR")
    parser.add_argument("--ckpt-g", type=Path, required=True)
    parser.add_argument(
        "--eloftr-weights", type=Path, default=Path("weights/eloftr_outdoor.ckpt")
    )
    parser.add_argument(
        "--matching-threshold", type=float, default=0.2 if CANONICAL else 0.0
    )
    if CANONICAL:
        parser.add_argument("--ckpt-m", type=Path)
    else:
        parser.add_argument("--ckpt-d", type=Path)
        parser.add_argument("--trim", action="store_true")
        parser.add_argument("--verification-threshold", type=float, default=-1.0)
    parser.add_argument(
        "--image-a", "--img-reference", dest="image_a", type=Path, required=True
    )
    parser.add_argument(
        "--image-b", "--img-modality", dest="image_b", type=Path, required=True
    )
    parser.add_argument("--anchor-mode", choices=("first", "paired"), default="paired")
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--fps", type=float)
    parser.add_argument("--mirror-a", action="store_true")
    parser.add_argument("--mirror-b", action="store_true")
    parser.add_argument(
        "--normalize-inputs", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "tf32", "amp"), default="fp32")
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--decoder-feat-levels", type=int, nargs="+", default=[5])
    parser.add_argument("--no-features", action="store_true")
    parser.add_argument("--pca-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--affinity", action="store_true")
    parser.add_argument("--draw-matches", type=int, default=2000)
    parser.add_argument("--geometry", action="store_true")
    parser.add_argument(
        "--color", choices=("confidence", "error", "uniform"), default="confidence"
    )
    parser.add_argument("--inliers-only", action="store_true")
    parser.add_argument("--split-histograms", action="store_true")
    parser.add_argument("--ransac-thr", type=float, default=1.0)
    parser.add_argument("--ransac-max-iters", type=int, default=1_000_000)
    parser.add_argument("--confidence", type=float, default=0.999999)
    parser.add_argument("--reproj-thr", type=float, default=6.0)
    parser.add_argument("--hist-bins", type=int, default=20)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--row-height", type=int, default=360)
    parser.add_argument("--output-video", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path("out"))
    parser.add_argument("--save-json", action="store_true")
    parser.add_argument("--save-npz", action="store_true")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--record-loop", action="store_true")
    args = parser.parse_args(argv)
    if args.matcher.lower() == "eloftr":
        args.matcher = "ELoFTR"
    if CANONICAL:
        if (args.matcher == "ELoFTR") != (args.ckpt_m is not None):
            parser.error(
                "Native co-adapted ELoFTR requires --ckpt-m; other matchers do not"
            )
    else:
        if args.ckpt_d is not None and args.matcher != "ELoFTR":
            parser.error("Verification requires native ELoFTR")
        if args.trim and args.ckpt_d is None:
            parser.error("--trim requires --ckpt-d")
    if min(args.frames, args.max_images, args.warmup, args.draw_matches, args.seed) < 0:
        parser.error("Frame limits, warmup, drawing limit and seed must be nonnegative")
    if not args.no_features and (
        not args.decoder_feat_levels
        or any(not 0 <= x <= 5 for x in args.decoder_feat_levels)
    ):
        parser.error("Decoder feature levels must be in [0, 5]")
    if len(set(args.decoder_feat_levels)) != len(args.decoder_feat_levels):
        parser.error("Decoder feature levels must be unique")
    if args.affinity and args.no_features:
        parser.error("Affinity requires decoder features")
    if args.pca_samples < 1 or args.hist_bins < 1:
        parser.error("Sample and histogram bin counts must be positive")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("FPS must be positive and finite")
    if (
        args.width < 480
        or args.row_height < 160
        or args.width % 2
        or args.row_height % 2
    ):
        parser.error("Use even dimensions, width >= 480 and row height >= 160")
    if not (
        0 < args.confidence < 1
        and 0 < args.ransac_thr < math.inf
        and 0 < args.reproj_thr < math.inf
        and args.ransac_max_iters > 0
    ):
        parser.error("Invalid geometric estimation settings")
    if args.color == "error" or args.inliers_only or args.split_histograms:
        args.geometry = True
    if args.output_video is not None and args.output_video.suffix.lower() not in {
        ".mp4",
        ".m4v",
        ".avi",
    }:
        parser.error("Video output must be MP4, M4V or AVI")
    if args.output_video is not None and args.output_video.resolve() in {
        args.image_a.resolve(),
        args.image_b.resolve(),
    }:
        parser.error("Video output must not overwrite an input stream")
    if args.no_window and args.loop:
        parser.error("Looping requires interactive display")
    if args.record_loop and not args.loop:
        parser.error("--record-loop requires --loop")
    if args.no_window and not (
        args.output_video or args.save_dir or args.save_json or args.save_npz
    ):
        parser.error("Headless mode requires an output")
    if args.cpu and args.precision != "fp32":
        parser.error("TF32 and AMP require CUDA")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    if device.type == "cpu" and args.precision != "fp32":
        raise RuntimeError("TF32 and AMP require CUDA")
    model = make_model(args, device)
    return video.run(model, args, device, CANONICAL)


if __name__ == "__main__":
    main()

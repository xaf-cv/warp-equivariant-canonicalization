from __future__ import annotations

import json
import math
import os
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import torch

if __package__:
    from . import visualization as viz
else:
    import visualization as viz


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}
VIDEO_EXTS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}


def normalize_frame(raw, normalize=True):
    if raw is None or raw.size == 0:
        raise ValueError("Empty frame")
    if raw.ndim == 2:
        raw = raw[..., None]
    if raw.ndim != 3 or raw.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported image shape {raw.shape}")
    alpha = raw[..., 3] if raw.shape[2] == 4 else None
    raw = raw[..., :3]
    if not normalize and raw.dtype != np.uint8:
        raise ValueError("Non-uint8 input requires normalization")
    valid = np.isfinite(raw).all(axis=-1)
    if alpha is not None:
        valid &= np.isfinite(alpha) & (alpha > 0)
    values = raw[valid].astype(np.float64).reshape(-1)
    unit = np.zeros(raw.shape, dtype=np.float64)
    if values.size:
        if (
            np.issubdtype(raw.dtype, np.integer)
            and raw.dtype != np.uint8
            and values.max() > 255
        ):
            nonzero = values[values != 0]
            mean, std = nonzero.mean(), nonzero.std()
            low = max(nonzero.min(), mean - 3 * std)
            high = min(nonzero.max(), mean + 3 * std)
            if high > low:
                unit[valid] = (raw[valid].astype(np.float64) - low) / (high - low)
        else:
            divisor = (
                255.0
                if np.issubdtype(raw.dtype, np.integer) or values.max() > 1.5
                else 1.0
            )
            unit[valid] = raw[valid].astype(np.float64) / divisor
    if unit.shape[2] == 1:
        unit = np.repeat(unit, 3, axis=2)
    return np.ascontiguousarray(np.rint(unit.clip(0, 1) * 255).astype(np.uint8))


@dataclass(frozen=True)
class FrameSource:
    path: Path
    normalize: bool = True
    mirror: bool = False
    limit: int = 0

    def __post_init__(self):
        if self.limit < 0:
            raise ValueError("Frame limit must be nonnegative")
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if (
            not self.path.is_dir()
            and self.path.suffix.lower() not in IMAGE_EXTS | VIDEO_EXTS
        ):
            raise ValueError(f"Unsupported input: {self.path}")

    @contextmanager
    def open(self):
        capture = None
        if self.path.is_dir():
            paths = sorted(
                p
                for p in self.path.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
            )
        elif self.path.suffix.lower() in IMAGE_EXTS:
            paths = [self.path]
        else:
            paths = None
            capture = cv2.VideoCapture(str(self.path))
        try:
            if capture is not None and not capture.isOpened():
                raise OSError(f"Could not open {self.path}")
            if paths is not None and not paths:
                raise ValueError(f"No images found in {self.path}")
            fps = float(capture.get(cv2.CAP_PROP_FPS)) if capture is not None else None
            if fps is not None and (not math.isfinite(fps) or fps <= 0):
                fps = None

            def frames():
                if paths is not None:
                    for path in paths:
                        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                        if raw is None:
                            raise OSError(f"Could not decode {path}")
                        yield raw
                else:
                    while True:
                        ok, raw = capture.read()
                        if not ok:
                            break
                        yield raw

            def prepared():
                for raw in islice(frames(), self.limit or None):
                    img = normalize_frame(raw, self.normalize)
                    yield cv2.flip(img, 1) if self.mirror else img

            yield prepared(), fps
        finally:
            if capture is not None:
                capture.release()


def rgb_to_bgr(img):
    img = np.rint(np.clip(img, 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR if img.ndim == 2 else cv2.COLOR_RGB2BGR)


@dataclass
class AdaptedFrame:
    original: np.ndarray
    adapted: torch.Tensor
    features: dict
    display: np.ndarray
    index: int
    source: str
    projections: dict = field(default_factory=dict)

    @property
    def hw(self):
        return self.original.shape[:2]


def prepare_frame(model, image, index, source, *, canonical, reference, device, levels):
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if reference and not canonical else None
    )
    image = viz.resize_max_side(image, model.cfg.SIZE)
    if gray is not None:
        gray = viz.resize_max_side(gray, model.cfg.SIZE)
        tensor = (
            torch.from_numpy(gray).to(device=device, dtype=torch.float32)[None, None]
            / 255
        )
        return AdaptedFrame(
            image, tensor, {}, cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), index, source
        )
    tensor = (
        torch.from_numpy(image)
        .to(device=device, dtype=torch.float32)
        .permute(2, 0, 1)[None]
        / 255
    )
    if levels:
        adapted, aux = model.translate_with_features(tensor)
        features = {
            level: viz.crop_feature(
                aux[f"feat_dec_{level}"], image.shape[:2], model.cfg.SIZE
            )
            for level in levels
        }
    else:
        adapted = model.translate(tensor)
        features = {}
    adapted = adapted.float()
    display = rgb_to_bgr(
        viz.display_image(viz.oslo_rgb(adapted) if canonical else adapted)
    )
    return AdaptedFrame(image, adapted, features, display, index, source)


def fit_projectors(frame, samples, seed):
    return {
        level: viz.fit_pca_many([feat], max_samples=samples, seed=seed)
        for level, feat in frame.features.items()
    }


def project(frame, level, projector):
    cached = frame.projections.get(level)
    if cached is None or cached[0] is not projector:
        image = rgb_to_bgr(viz.display_image(projector.apply(frame.features[level])))
        image = cv2.resize(
            image, (frame.hw[1], frame.hw[0]), interpolation=cv2.INTER_LINEAR
        )
        frame.projections[level] = (projector, image)
    return frame.projections[level][1]


@dataclass
class Matches:
    current: np.ndarray
    reference: np.ndarray
    scores: np.ndarray | None
    verification: np.ndarray | None
    matrix: np.ndarray | None
    inliers: np.ndarray | None

    def __len__(self):
        return len(self.current)


def match_frames(model, current, reference, args, canonical):
    if canonical:
        result = model.match_adapted(current.adapted, reference.adapted)
        p0, p1, scores = result.kpts0, result.kpts1, result.scores
        verification = None
    else:
        verify = args.ckpt_d is not None
        result = model.match_adapted(
            current.adapted,
            reference.adapted,
            verify=verify,
            trim=args.trim,
            return_verification=verify,
        )
        p0, p1, scores = result[:3]
        verification = result[3] if verify else None
    p0 = p0.detach().float().cpu().numpy().reshape(-1, 2)
    p1 = p1.detach().float().cpu().numpy().reshape(-1, 2)
    scores = scores.detach().float().cpu().numpy().reshape(-1)
    available = getattr(getattr(model, "M", None), "confidence_available", True)
    valid = viz.valid_correspondences(p0, p1, scores, current.hw, reference.hw)
    if verification is not None:
        verification = verification.detach().float().cpu().numpy().reshape(-1)
        if verification.shape != scores.shape:
            raise ValueError("Unaligned verification scores")
        valid &= np.isfinite(verification)
        verification = verification[valid]
    p0, p1, scores = p0[valid], p1[valid], scores[valid]
    matrix, mask = (
        viz.estimate_fundamental(
            p0, p1, args.ransac_thr, args.ransac_max_iters, args.confidence
        )
        if args.geometry
        else (None, None)
    )
    return Matches(p0, p1, scores if available else None, verification, matrix, mask)


def put(img, text, xy, scale=0.5):
    cv2.putText(
        img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(
        img, text, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA
    )


def fit_cell(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(
        image, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    x, y = (width - nw) // 2, (height - nh) // 2
    out = np.zeros((height, width, 3), np.uint8)
    out[y : y + nh, x : x + nw] = resized
    return out, np.array([nw / w, nh / h]), np.array([x, y])


def row_panel(images, labels, width, height):
    out = np.zeros((height, width, 3), np.uint8)
    for i, (image, label) in enumerate(zip(images, labels)):
        x0, x1 = i * width // len(images), (i + 1) * width // len(images)
        out[:, x0:x1] = fit_cell(image, x1 - x0, height)[0]
        put(out, label, (x0 + 8, 22))
    return out


def select_drawn(matches, limit):
    order = np.arange(len(matches))
    if matches.scores is not None:
        order = np.argsort(-matches.scores, kind="stable")
    return order[:limit] if limit else order


def score_colors(values):
    from cmcrameri import cm

    return np.rint(cm.roma(np.clip(values, 0, 1))[..., :3][..., ::-1] * 255).astype(
        np.uint8
    )


def draw_matches(reference, current, matches, width, height, args):
    w0 = width // 2
    a, sa, oa = fit_cell(reference, w0, height)
    b, sb, ob = fit_cell(current, width - w0, height)
    out = np.concatenate((a, b), axis=1)
    idx = select_drawn(matches, args.draw_matches)
    if args.color == "error" and matches.matrix is not None:
        errors = viz.reprojection_error_pixels(
            matches.current, matches.reference, matches.matrix
        )
        colors = np.rint(
            viz.error_colormap(errors, args.reproj_thr)[..., :3][..., ::-1] * 255
        ).astype(np.uint8)
    elif args.color == "confidence" and matches.scores is not None:
        lo, hi = score_range(matches.scores, True)
        colors = score_colors((matches.scores - lo) / (hi - lo))
    else:
        colors = np.tile((0, 255, 0), (len(matches), 1))
    pa = np.rint((matches.reference + 0.5) * sa - 0.5 + oa).astype(int)
    pb = np.rint((matches.current + 0.5) * sb - 0.5 + ob + [w0, 0]).astype(int)
    for i in idx[::-1]:
        color = tuple(int(c) for c in colors[i])
        if args.inliers_only and matches.inliers is not None and not matches.inliers[i]:
            continue
        if (
            matches.inliers is not None
            and not matches.inliers[i]
            and args.color == "error"
        ):
            cv2.circle(out, tuple(pa[i]), 2, color, -1)
            cv2.circle(out, tuple(pb[i]), 2, color, -1)
        else:
            cv2.line(out, tuple(pa[i]), tuple(pb[i]), color, 1, cv2.LINE_AA)
    put(out, "Matches (reference)", (8, 22))
    put(out, f"Current | {len(matches)} correspondences", (w0 + 8, 22))
    return out


def score_range(values, confidence=False):
    if not len(values):
        return 0.0, 1.0
    lo, hi = float(np.min(values)), float(np.max(values))
    if confidence and 0 <= lo <= hi <= 1:
        return 0.0, 1.0
    if lo == hi:
        delta = max(abs(lo) * 0.05, 1e-6)
        return lo - delta, hi + delta
    return lo, hi


def histogram(scores, mask, width, height, label, bins, confidence=False):
    out = np.zeros((height, width, 3), np.uint8)
    put(out, label, (8, 20))
    if scores is None:
        put(out, "Unavailable", (8, height // 2))
        return out
    finite = np.isfinite(scores)
    scores = scores[finite]
    if mask is not None:
        mask = mask[finite]
    low, high = score_range(scores, confidence)
    edges = np.linspace(low, high, bins + 1)
    counts = np.histogram(scores, edges)[0]
    inliers = np.histogram(scores[mask], edges)[0] if mask is not None else None
    left, right, top, bottom = 28, width - 10, 34, height - 25
    maximum = max(1, int(counts.max()))
    for i, count in enumerate(counts):
        x0 = left + i * (right - left) // bins
        x1 = max(x0, left + (i + 1) * (right - left) // bins - 1)
        bar = round((bottom - top) * count / maximum)
        if bar:
            cv2.rectangle(
                out,
                (x0, bottom - bar),
                (x1, bottom),
                (100, 150, 230) if mask is None else (60, 70, 230),
                -1,
            )
        if inliers is not None and inliers[i]:
            inbar = round((bottom - top) * inliers[i] / maximum)
            cv2.rectangle(out, (x0, bottom - inbar), (x1, bottom), (80, 210, 80), -1)
    cv2.line(out, (left, bottom), (right, bottom), (180, 180, 180), 1)
    put(out, f"{low:.3g}", (left, height - 7), 0.4)
    put(out, f"{high:.3g}", (max(left, right - 40), height - 7), 0.4)
    put(out, str(maximum), (2, top), 0.4)
    if mask is not None:
        put(out, "green: inliers", (8, 32), 0.35)
    return out


def affinity_image(frame, feat, kp):
    from cmcrameri import cm

    heat = viz.affinity_from_cropped(feat, kp, frame.hw)
    heat = cv2.resize(heat, (frame.hw[1], frame.hw[0]), interpolation=cv2.INTER_CUBIC)
    lo = max(float(np.quantile(np.abs(heat), 0.92)), 1e-12)
    hi = max(float(np.quantile(np.abs(heat), 0.995)), lo + 1e-12)
    colored = rgb_to_bgr(cm.lajolla(np.clip((heat - lo) / (hi - lo), 0, 1))[..., :3])
    out = cv2.addWeighted(frame.original, 0.35, colored, 0.65, 0)
    cv2.drawMarker(
        out, tuple(np.rint(kp).astype(int)), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 14, 2
    )
    return out


def compose(reference, current, projectors, matches, args, canonical):
    width, height = args.width, args.row_height
    rows = [
        row_panel(
            [reference.original, current.original],
            ["Reference input", "Current input"],
            width,
            height,
        ),
        row_panel(
            [reference.display, current.display],
            [
                "WEC reference" if canonical else "Visible reference",
                "WEC current" if canonical else "PYM current",
            ],
            width,
            height,
        ),
    ]
    for level, projector in projectors.items():
        ref = project(reference, level, projector) if canonical else reference.display
        cur = project(current, level, projector)
        rows.append(
            row_panel(
                [ref, cur],
                [
                    (
                        f"Reference PCA dec{level}"
                        if canonical
                        else "Visible reference (not adapted)"
                    ),
                    f"Current PCA dec{level}",
                ],
                width,
                height,
            )
        )
    if args.affinity:
        idx = viz.select_match(len(matches), args.seed) if len(matches) else None
        for level in projectors:
            if idx is None:
                rows.append(
                    row_panel(
                        [reference.original, current.original],
                        ["Affinity unavailable", "No matches"],
                        width,
                        height,
                    )
                )
                continue
            ref = (
                affinity_image(
                    reference, reference.features[level], matches.reference[idx]
                )
                if canonical
                else reference.original
            )
            cur = affinity_image(current, current.features[level], matches.current[idx])
            rows.append(
                row_panel(
                    [ref, cur],
                    [
                        (
                            f"Reference affinity dec{level}"
                            if canonical
                            else "Visible reference"
                        ),
                        f"Current affinity dec{level}",
                    ],
                    width,
                    height,
                )
            )
    hist_w = width // 4
    match_w = width - hist_w
    overlay = draw_matches(
        reference.display, current.display, matches, match_w, height, args
    )
    split = args.split_histograms and matches.inliers is not None
    mask = matches.inliers if split else None
    if matches.verification is not None:
        upper = height // 2
        hist = np.concatenate(
            [
                histogram(
                    matches.scores,
                    mask,
                    hist_w,
                    upper,
                    "Confidence",
                    args.hist_bins,
                    True,
                ),
                histogram(
                    matches.verification,
                    mask,
                    hist_w,
                    height - upper,
                    "Verification (logit)",
                    args.hist_bins,
                ),
            ],
            axis=0,
        )
    else:
        hist = histogram(
            matches.scores, mask, hist_w, height, "Confidence", args.hist_bins, True
        )
    rows.append(np.concatenate([overlay, hist], axis=1))
    header = np.zeros((36, width, 3), np.uint8)
    sep = np.full((6, width, 3), 18, np.uint8)
    return np.concatenate(
        [header] + [part for row in rows for part in (sep, row)], axis=0
    )


@contextmanager
def inference_settings(device, precision, amp_dtype=torch.float16):
    if precision != "fp32" and device.type != "cuda":
        raise ValueError("TF32 and AMP require CUDA")
    if device.type != "cuda":
        with torch.inference_mode():
            yield
        return
    matmul = torch.backends.cuda.matmul.allow_tf32
    cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = precision == "tf32"
        torch.backends.cudnn.allow_tf32 = precision == "tf32"
        with (
            torch.inference_mode(),
            (
                torch.autocast("cuda", dtype=amp_dtype)
                if precision == "amp"
                else nullcontext()
            ),
        ):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def make_writer(path, fps, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    codec = "mp4v" if path.suffix.lower() in {".mp4", ".m4v"} else "MJPG"
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (w, h))
    if not writer.isOpened():
        writer.release()
        raise OSError(f"Could not open video writer: {path}")
    return writer


def export_frame(directory, index, frame, matches, reference, current, stats, args):
    directory.mkdir(parents=True, exist_ok=True)
    stem = directory / f"frame_{index:06d}"
    if args.save_dir is not None and not cv2.imwrite(
        str(stem.with_suffix(".png")), frame
    ):
        raise OSError(f"Could not write {stem}.png")
    if args.save_json:
        stem.with_suffix(".json").write_text(json.dumps(stats, indent=2))
    if args.save_npz:
        np.savez_compressed(
            stem.with_suffix(".npz"),
            kpts_mod=matches.current,
            kpts_ref=matches.reference,
            scores=(
                matches.scores
                if matches.scores is not None
                else np.empty(0, np.float32)
            ),
            confidence_available=matches.scores is not None,
            verification_scores=(
                matches.verification
                if matches.verification is not None
                else np.empty(0, np.float32)
            ),
            inlier_mask=(
                matches.inliers if matches.inliers is not None else np.empty(0, bool)
            ),
            F=matches.matrix if matches.matrix is not None else np.empty((0, 0)),
            modality_hw=current.hw,
            reference_hw=reference.hw,
            coordinate_frame="resized_input_pixels",
            reference_source=reference.source,
            reference_index=reference.index,
            modality_source=current.source,
            modality_index=current.index,
        )


def run(model, args, device, canonical):
    levels = tuple(args.decoder_feat_levels) if not args.no_features else ()
    source_a = FrameSource(
        args.image_a, args.normalize_inputs, args.mirror_a, args.max_images
    )
    source_b = FrameSource(
        args.image_b, args.normalize_inputs, args.mirror_b, args.max_images
    )
    window = "WEC video" if canonical else "PYM video"
    writer, writer_shape = None, None
    output_index = 0
    first_cycle = True
    stop = False
    ema = None
    if not args.no_window:
        if sys.platform.startswith("linux") and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            raise RuntimeError("No graphical display; use --no-window")
        try:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise RuntimeError("OpenCV GUI unavailable; use --no-window") from exc
    try:
        with inference_settings(device, args.precision):
            while not stop:
                with (
                    source_a.open() as (stream_a, fps_a),
                    source_b.open() as (stream_b, fps_b),
                ):
                    fps = args.fps if args.fps is not None else (fps_b or fps_a or 10.0)
                    if (
                        first_cycle
                        and args.anchor_mode == "paired"
                        and fps_a
                        and fps_b
                        and abs(fps_a - fps_b) > 1e-3
                    ):
                        print(
                            "Input FPS differ; pairing by frame index, not by timestamp."
                        )
                    a = next(stream_a, None)
                    b = next(stream_b, None)
                    if a is None or b is None:
                        raise ValueError(
                            "Input streams must contain at least one decoded frame"
                        )

                    def prepare(image, index, reference, source):
                        return prepare_frame(
                            model,
                            image,
                            index,
                            str(source),
                            canonical=canonical,
                            reference=reference,
                            device=device,
                            levels=levels,
                        )

                    for _ in range(args.warmup if first_cycle else 0):
                        warm_a = prepare(a, 0, True, source_a.path)
                        warm_b = prepare(b, 0, False, source_b.path)
                        match_frames(model, warm_b, warm_a, args, canonical)
                    if first_cycle and args.warmup:
                        del warm_a, warm_b
                    sync(device)
                    t0 = time.perf_counter()
                    original_anchor = prepare(a, 0, True, source_a.path)
                    current = prepare(b, 0, False, source_b.path)
                    original_projectors = fit_projectors(
                        original_anchor if canonical else current,
                        args.pca_samples,
                        args.seed,
                    )
                    projectors = original_projectors
                    fixed = original_anchor if args.anchor_mode == "first" else None
                    last_reference = original_anchor
                    idx = 0
                    while True:
                        if idx:
                            t0 = time.perf_counter()
                            b = next(stream_b, None)
                            if b is None:
                                break
                            if args.anchor_mode == "paired":
                                a = next(stream_a, None)
                                if a is None and fixed is None:
                                    break
                                last_reference = (
                                    prepare(a, idx, True, source_a.path)
                                    if a is not None and fixed is None
                                    else None
                                )
                            current = prepare(b, idx, False, source_b.path)
                        if fixed is None and last_reference is None:
                            break
                        reference = fixed if fixed is not None else last_reference
                        matches = match_frames(
                            model, current, reference, args, canonical
                        )
                        frame = compose(
                            reference, current, projectors, matches, args, canonical
                        )
                        sync(device)
                        latency = time.perf_counter() - t0
                        processing_fps = 1 / max(latency, 1e-9)
                        ema = (
                            processing_fps
                            if ema is None
                            else 0.9 * ema + 0.1 * processing_fps
                        )
                        stats = dict(
                            frame_index=idx,
                            reference_index=reference.index,
                            reference_source=reference.source,
                            modality_index=current.index,
                            modality_source=current.source,
                            n_matches=len(matches),
                            n_inliers=(
                                int(matches.inliers.sum())
                                if matches.inliers is not None
                                else None
                            ),
                            inlier_ratio=(
                                float(matches.inliers.mean())
                                if matches.inliers is not None and len(matches)
                                else None
                            ),
                            F=(
                                matches.matrix.tolist()
                                if matches.matrix is not None
                                else None
                            ),
                            confidence_available=matches.scores is not None,
                            coordinate_frame="resized_input_pixels",
                            latency_ms=latency * 1000,
                            processing_fps=processing_fps,
                            smoothed_fps=ema,
                            playback_fps=fps,
                            pairing="fixed" if fixed is not None else "frame_index",
                        )
                        put(
                            frame,
                            f"{processing_fps:.1f} FPS ({ema:.1f} avg) | {latency * 1000:.1f} ms | {len(matches)} matches | frame {idx + 1} | {stats['pairing']} | playback {fps:.1f} FPS",
                            (8, 24),
                        )
                        if first_cycle or args.record_loop:
                            if args.output_video is not None:
                                if writer is None:
                                    writer = make_writer(args.output_video, fps, frame)
                                    writer_shape = frame.shape
                                if frame.shape != writer_shape:
                                    raise ValueError("Output frame dimensions changed")
                                writer.write(frame)
                            if (
                                args.save_dir is not None
                                or args.save_json
                                or args.save_npz
                            ):
                                export_frame(
                                    args.save_dir or args.outdir,
                                    output_index,
                                    frame,
                                    matches,
                                    reference,
                                    current,
                                    stats,
                                    args,
                                )
                            output_index += 1
                        idx += 1
                        if not args.no_window:
                            cv2.imshow(window, frame)
                            delay = max(1, round(1000 * max(0, 1 / fps - latency)))
                            paused = False
                            while True:
                                key = cv2.waitKey(50 if paused else delay) & 255
                                if key in (27, ord("q")):
                                    stop = True
                                    break
                                if key == ord(" "):
                                    paused = not paused
                                elif key == ord("m"):
                                    fixed = current if canonical else reference
                                    if canonical:
                                        projectors = fit_projectors(
                                            fixed, args.pca_samples, args.seed
                                        )
                                        fixed.projections.clear()
                                elif key == ord("r"):
                                    fixed = (
                                        original_anchor
                                        if args.anchor_mode == "first"
                                        else None
                                    )
                                    projectors = original_projectors
                                    original_anchor.projections.clear()
                                if not paused:
                                    break
                        if stop or (args.frames and idx >= args.frames):
                            break
                first_cycle = False
                if not args.loop or args.no_window:
                    break
    finally:
        if writer is not None:
            writer.release()
        if not args.no_window:
            cv2.destroyAllWindows()
    return output_index

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import numpy as np
import torch
from torch import Tensor

VIZ_DPI = 300
DEFAULT_REPROJ_ERR_THR = 6.0


def resize_max_side(img: np.ndarray, max_side: int = 640, align: int = 8):
    if max_side < align or align < 1 or min(img.shape[:2]) < 1:
        raise ValueError("Invalid image size or alignment")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    size = tuple(max(align, int(round(v * scale)) // align * align) for v in (w, h))
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def load_image(path: Path, max_side: int = 640, *, gray: bool = False):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    img = resize_max_side(img, max_side)
    tensor = torch.from_numpy(img).float() / 255.0
    tensor = tensor.unsqueeze(0) if gray else tensor.permute(2, 0, 1)
    return img, tensor.unsqueeze(0)


def display_image(image: Tensor) -> np.ndarray:
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] not in (1, 3):
        raise ValueError("Expected one BCHW grayscale or RGB image")
    x = image[0].detach().float().cpu().clamp(0, 1)
    return x[0].numpy() if x.shape[0] == 1 else x.permute(1, 2, 0).numpy()


def error_colormap(err, thr, alpha=1.0):
    if thr <= 0 or not 0 < alpha <= 1:
        raise ValueError("Threshold and alpha must be positive; alpha <= 1")
    x = 1 - np.clip(np.asarray(err, dtype=np.float64) / (2 * thr), 0, 1)
    return np.clip(
        np.stack((2 - 2 * x, 2 * x, np.zeros_like(x), np.full_like(x, alpha)), axis=-1),
        0,
        1,
    )


def reprojection_error_pixels(kpts0, kpts1, matrix, eps=1e-12):
    a = np.column_stack((np.asarray(kpts0, dtype=np.float64), np.ones(len(kpts0))))
    b = np.column_stack((np.asarray(kpts1, dtype=np.float64), np.ones(len(kpts1))))
    matrix = np.asarray(matrix, dtype=np.float64)
    fa, ftb = a @ matrix.T, b @ matrix
    residual = np.abs(np.sum(b * fa, axis=1))
    d0 = residual / np.sqrt(np.maximum(np.sum(ftb[:, :2] ** 2, axis=1), eps))
    d1 = residual / np.sqrt(np.maximum(np.sum(fa[:, :2] ** 2, axis=1), eps))
    return (d0 + d1) / 2


def estimate_fundamental(p0, p1, threshold, max_iters, confidence):
    if len(p0) < 8:
        return None, None
    try:
        matrix, mask = cv2.findFundamentalMat(
            p0,
            p1,
            method=cv2.USAC_MAGSAC,
            confidence=confidence,
            maxIters=max_iters,
            ransacReprojThreshold=threshold,
        )
    except cv2.error:
        return None, None
    if (
        matrix is None
        or matrix.shape != (3, 3)
        or not np.isfinite(matrix).all()
        or mask is None
        or mask.size != len(p0)
    ):
        return None, None
    return matrix, mask.reshape(-1).astype(bool)


def valid_correspondences(p0, p1, scores, hw0, hw1):
    if p0.shape != p1.shape or p0.shape != (len(scores), 2):
        raise ValueError("Inconsistent correspondence arrays")
    valid = np.isfinite(p0).all(1) & np.isfinite(p1).all(1) & np.isfinite(scores)
    for points, (h, w) in ((p0, hw0), (p1, hw1)):
        valid &= (
            (points[:, 0] >= 0)
            & (points[:, 0] < w)
            & (points[:, 1] >= 0)
            & (points[:, 1] < h)
        )
    return valid


def two_panels(vertical=False):
    figsize = (6, 12) if vertical else (12, 6)
    positions = (
        ((0.075, 0.520, 0.850, 0.405), (0.075, 0.075, 0.850, 0.405))
        if vertical
        else ((0.035, 0.075, 0.445, 0.825), (0.520, 0.075, 0.445, 0.825))
    )
    fig = plt.figure(figsize=figsize, dpi=VIZ_DPI)
    return fig, tuple(fig.add_axes(p) for p in positions)


def imshow(ax, img, title, *, unit=True):
    if img.ndim == 2:
        ax.imshow(img, cmap="gray", **({"vmin": 0, "vmax": 1} if unit else {}))
    else:
        ax.imshow(img)
    ax.set_title(title, pad=8)
    ax.axis("off")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_anchor("C")


def save_figure(fig, path, show=False, tight=False):
    try:
        fig.savefig(
            str(path), dpi=VIZ_DPI, bbox_inches="tight" if tight else None, pad_inches=0
        )
        if show:
            plt.show()
    finally:
        plt.close(fig)


def save_pair(path, reference, modality, titles, show=False, vertical=False):
    fig, axes = two_panels(vertical)
    for ax, img, title in zip(axes, (reference, modality), titles):
        imshow(ax, img, title)
    save_figure(fig, path, show)


def save_matches(
    path,
    reference,
    modality,
    titles,
    p0,
    p1,
    matrix,
    show=False,
    vertical=False,
    threshold=DEFAULT_REPROJ_ERR_THR,
):
    fig, axes = two_panels(vertical)
    for ax, img, title in zip(axes, (reference, modality), titles):
        imshow(ax, img, title)
    if matrix is not None and len(p0):
        errors = reprojection_error_pixels(p0, p1, matrix)
        colors = error_colormap(errors, threshold, 0.8)
        draw = errors < threshold
        colors[~draw] = (1, 0, 0, 0.8)
    else:
        colors = np.tile([1, 1, 0, 0.8], (len(p0), 1))
        draw = np.ones(len(p0), dtype=bool)
    for a, b, color in zip(p1[draw], p0[draw], colors[draw]):
        fig.add_artist(
            ConnectionPatch(
                a,
                b,
                "data",
                "data",
                axesA=axes[0],
                axesB=axes[1],
                color=color,
                linewidth=0.35,
                zorder=5,
            )
        )
    if len(p0):
        for ax, points in zip(axes, (p1, p0)):
            ax.scatter(points[:, 0], points[:, 1], s=2, c=colors, zorder=6)
    save_figure(fig, path, show)


def save_histogram(
    path, scores, mask=None, show=False, bins=100, *, label="Match confidence"
):
    scores = np.asarray(scores).reshape(-1)
    finite = np.isfinite(scores)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        if mask.shape != scores.shape:
            raise ValueError("Expected one inlier flag per score")
        mask = mask[finite]
    scores = scores[finite]
    fig, ax = plt.subplots(figsize=(12, 6), dpi=VIZ_DPI)
    ax.set(title=f"{label} histogram", xlabel=label, ylabel="Count")
    ax.grid(linestyle="--", linewidth=0.7, alpha=0.4)
    if len(scores):
        lo, hi = float(scores.min()), float(scores.max())
        if label == "Match confidence" and 0 <= lo <= hi <= 1:
            limits = (0, 1)
        elif lo == hi:
            delta = max(abs(lo) * 0.05, 1e-6)
            limits = (lo - delta, hi + delta)
        else:
            limits = (lo, hi)
        if mask is None:
            ax.hist(scores, bins=bins, range=limits)
        else:
            for subset, name in ((mask, "Inliers"), (~mask, "Outliers")):
                ax.hist(
                    scores[subset],
                    bins=bins,
                    range=limits,
                    alpha=0.65,
                    label=f"{name} ({subset.sum()})",
                )
            ax.legend()
    else:
        ax.text(0.5, 0.5, "No finite scores", ha="center", transform=ax.transAxes)
    fig.tight_layout(pad=0.2)
    save_figure(fig, path, show, tight=True)


def feature_bchw(feat):
    if feat.ndim == 5 and feat.shape[2] == 1:
        feat = feat.squeeze(2)
    if feat.ndim != 4 or feat.shape[0] != 1:
        raise ValueError("Expected [1,C,H,W] or [1,C,1,H,W] features")
    return feat.detach().float().cpu()


def crop_feature(feat, image_hw, size):
    feat = feature_bchw(feat)
    h, w = feat.shape[-2:]
    ih, iw = image_hw
    valid_h = max(1, min(h, (ih * h + size - 1) // size))
    valid_w = max(1, min(w, (iw * w + size - 1) // size))
    return feat[..., :valid_h, :valid_w].contiguous()


def oklab_to_srgb(lab):
    l, a, b = lab.unbind(dim=-1)
    lms = torch.stack(
        (
            l + 0.3963377774 * a + 0.2158037573 * b,
            l - 0.1055613458 * a - 0.0638541728 * b,
            l - 0.0894841775 * a - 1.2914855480 * b,
        ),
        dim=-1,
    ).pow(3)
    matrix = lab.new_tensor(
        [
            [4.0767416621, -3.3077115913, 0.2309699292],
            [-1.2684380046, 2.6097574011, -0.3413193965],
            [-0.0041960863, -0.7034186147, 1.7076147010],
        ]
    )
    rgb = (lms @ matrix.T).clamp(0, 1)
    return torch.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb.pow(1 / 2.4) - 0.055)


@dataclass(frozen=True)
class PCAProjector:
    mean: Tensor
    basis: Tensor
    whiten_scale: Tensor
    scale: Tensor
    eps: float = 1e-6

    def apply(self, feat: Tensor) -> Tensor:
        feat = feature_bchw(feat)
        if feat.shape[1] != self.mean.numel():
            raise ValueError("Feature channel counts must agree")
        x = feat[0].permute(1, 2, 0).reshape(-1, feat.shape[1])
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite feature values")
        y = ((x - self.mean) @ self.basis) / self.whiten_scale
        z = (y / self.scale).clamp(-1, 1)
        lab = z * z.new_tensor([0.28, 0.16, 0.16]) + z.new_tensor([0.64, 0, 0])
        rgb = oklab_to_srgb(lab)
        return rgb.reshape(1, *feat.shape[-2:], 3).permute(0, 3, 1, 2)


def fit_pca_many(
    feats: Sequence[Tensor], eps=1e-6, robust_q=0.995, max_samples=None, seed=0
):
    if not feats or eps <= 0 or not 0 < robust_q <= 1:
        raise ValueError("Invalid PCA inputs")
    if max_samples is not None and max_samples < 1:
        raise ValueError("PCA sample limit must be positive")
    features = [feature_bchw(x) for x in feats]
    if len({x.shape[1] for x in features}) != 1:
        raise ValueError("Feature channel counts must agree")
    flats = [x[0].permute(1, 2, 0).reshape(-1, x.shape[1]) for x in features]
    lengths = np.array([len(x) for x in flats])
    total = int(lengths.sum())
    if not total:
        raise ValueError("No feature samples")
    if max_samples is not None and total > max_samples:
        indices = np.sort(
            np.random.default_rng(seed).choice(total, max_samples, replace=False)
        )
        sampled = []
        offset = 0
        for flat in flats:
            selected = (
                indices[(indices >= offset) & (indices < offset + len(flat))] - offset
            )
            sampled.append(flat[torch.from_numpy(selected)])
            offset += len(flat)
        x = torch.cat(sampled)
    else:
        x = torch.cat(flats)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite feature values")
    mean = x.mean(0)
    centered = x - mean
    channels = x.shape[1]
    if channels >= 3:
        _, eigenvectors = torch.linalg.eigh(centered.T @ centered / max(1, len(x) - 1))
        basis = eigenvectors[:, -3:].flip(1)
    else:
        basis = torch.nn.functional.pad(torch.eye(channels), (0, 3 - channels))
    y = centered @ basis
    whiten_scale = y.std(0, unbiased=False).clamp_min(eps)
    scale = torch.quantile((y / whiten_scale).abs(), robust_q, dim=0).clamp_min(eps)
    return PCAProjector(mean, basis, whiten_scale, scale, eps)


def pca_to_oklab_rgb_many(feats: Sequence[Tensor], eps=1e-6, robust_q=0.995):
    if not feats:
        return []
    projector = fit_pca_many(feats, eps, robust_q)
    return [projector.apply(feat) for feat in feats]


def descriptor_affinity_map(feat, keypoint, image_hw, size):
    return affinity_from_cropped(crop_feature(feat, image_hw, size), keypoint, image_hw)


def affinity_from_cropped(feat, keypoint, image_hw):
    x = feature_bchw(feat)[0]
    h, w = x.shape[-2:]
    ih, iw = image_hw
    px, py = keypoint
    ix = int(np.clip(round(px * (w - 1) / max(1, iw - 1)), 0, w - 1))
    iy = int(np.clip(round(py * (h - 1) / max(1, ih - 1)), 0, h - 1))
    return torch.einsum("c,chw->hw", x[:, iy, ix], x).numpy()


def save_decoder_features(outdir, items, levels, size, fmt, show):
    directory = outdir / "decoder_features"
    directory.mkdir(parents=True, exist_ok=True)
    for level in levels:
        key = f"feat_dec_{level}"
        feats = [crop_feature(aux[key], img.shape[:2], size) for _, img, aux in items]
        rgbs = pca_to_oklab_rgb_many(feats)
        if len(items) == 2:
            save_pair(
                directory / f"{key}.{fmt}",
                display_image(rgbs[0]),
                display_image(rgbs[1]),
                tuple(f"{name} {key}" for name, _, _ in items),
                show,
            )
        else:
            name, img, _ = items[0]
            save_pair(
                directory / f"{key}.{fmt}",
                img,
                display_image(rgbs[0]),
                (name, f"{name} {key}"),
                show,
            )


def select_match(count, seed, index=None):
    if index is not None and not 0 <= index < count:
        raise IndexError(f"Match index {index} out of range for {count} matches")
    if not count:
        return None
    return int(np.random.default_rng(seed).integers(count)) if index is None else index


def save_keypoint_affinity(outdir, items, points, levels, size, fmt, show, seed, index):
    idx = select_match(len(points[0]), seed, index)
    if idx is None:
        print("No predicted matches; skipping keypoint affinity")
        return
    from cmcrameri import cm

    directory = outdir / "keypoint_affinity"
    directory.mkdir(parents=True, exist_ok=True)
    cols = len(levels) + 1
    fig, axes = plt.subplots(
        len(items), cols, figsize=(4 * cols, 4 * len(items)), squeeze=False
    )
    for row, ((name, img, aux), kpts) in enumerate(zip(items, points)):
        kp = kpts[idx]
        imshow(axes[row, 0], img, f"{name} — match #{idx}")
        axes[row, 0].scatter(*kp, c="lime", marker="x", s=60)
        for col, level in enumerate(levels, 1):
            key = f"feat_dec_{level}"
            heat = descriptor_affinity_map(aux[key], kp, img.shape[:2], size)
            heat = cv2.resize(
                heat, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_CUBIC
            )
            ax = axes[row, col]
            imshow(ax, img, f"{name} {key}")
            hi = max(float(np.quantile(np.abs(heat), 0.995)), 1e-12)
            lo = max(float(np.quantile(np.abs(heat), 0.92)), 1e-12)
            ax.imshow(
                heat,
                cmap=cm.lajolla,
                alpha=0.65,
                vmin=lo,
                vmax=max(hi, lo + 1e-12),
                interpolation="bilinear",
                extent=(-0.5, img.shape[1] - 0.5, img.shape[0] - 0.5, -0.5),
            )
            ax.scatter(*kp, c="lime", marker="x", s=60)
    fig.tight_layout()
    save_figure(fig, directory / f"random_match_affinity.{fmt}", show)


def mean_filter_1d(x, window=32):
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    if not len(x):
        return x.copy()
    window = max(1, min(window, len(x)))
    padding = (window // 2, window - 1 - window // 2)
    finite = np.isfinite(x)
    kernel = np.ones(window, dtype=np.float32)
    numerator = np.convolve(
        np.pad(np.where(finite, x, 0), padding, mode="edge"), kernel, mode="valid"
    )
    denominator = np.convolve(
        np.pad(finite.astype(np.float32), padding, mode="edge"), kernel, mode="valid"
    )
    return numerator / np.maximum(denominator, 1)


def intensity(img):
    x = np.asarray(img)
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    if x.ndim == 2:
        return x
    if x.ndim == 3 and x.shape[2] == 3:
        return x @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    raise ValueError("Expected grayscale or RGB image")


def save_centerline(
    path, input_img, adapted_img, adapted_raw, titles, show, bins=128, canonical=False
):
    fig, axes = plt.subplots(3, 2, figsize=(12, 12), dpi=VIZ_DPI)
    for col, (img, values, title) in enumerate(
        zip(
            (input_img, adapted_img),
            (intensity(input_img), intensity(adapted_raw)),
            titles,
        )
    ):
        y = values.shape[0] // 2
        profile = values[y]
        imshow(axes[0, col], img, f"{title} with center line")
        axes[0, col].axhline(y, color="lime", linewidth=1.5)
        axes[1, col].plot(profile)
        axes[1, col].plot(mean_filter_1d(profile), color="red", linewidth=1.2)
        finite = values[np.isfinite(values)]
        limits = (0, 1)
        if canonical and col == 1 and len(finite):
            lo, hi = float(finite.min()), float(finite.max())
            delta = max(abs(lo) * 0.05, 1e-6) if lo == hi else 0
            limits = (lo - delta, hi + delta)
        axes[1, col].set_ylim(*limits)
        axes[2, col].hist(finite, bins=bins, range=limits)
        axes[2, col].set_xlim(*limits)
        if len(finite):
            axes[2, col].set_yscale("log")
        for ax in axes[1:, col]:
            ax.grid(linestyle="--", linewidth=0.7, alpha=0.4)
    fig.tight_layout(pad=0.2)
    save_figure(fig, path, show)


def sigma6_unit(x):
    dtype = x.dtype
    x = x.detach().float()
    scale = 6 * x.std(dim=(1, 2, 3), unbiased=False, keepdim=True)
    return torch.where(
        scale < 1e-12,
        torch.zeros_like(x),
        ((x - 0.5) / scale.clamp_min(1e-12) + 0.5).clamp(0, 1),
    ).to(dtype=dtype)


def oslo_rgb(x):
    from cmcrameri import cm

    scaled = sigma6_unit(x)
    rgb = cm.oslo(scaled[:, 0].cpu().numpy())[..., :3]
    return (
        torch.from_numpy(rgb.copy())
        .permute(0, 3, 1, 2)
        .to(device=x.device, dtype=x.dtype)
    )

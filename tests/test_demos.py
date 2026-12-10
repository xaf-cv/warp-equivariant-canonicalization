import json
from pathlib import Path
from types import SimpleNamespace
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from examples import (
    example_match,
    example_translate,
    example_video,
    video,
    visualization as viz,
)
from test_public_api import model, PACKAGE


@pytest.fixture
def palette(monkeypatch):
    try:
        import cmcrameri
    except ImportError:
        cm = SimpleNamespace(
            oslo=matplotlib.colormaps["viridis"],
            roma=matplotlib.colormaps["plasma"],
            lajolla=matplotlib.colormaps["magma"],
        )
        monkeypatch.setitem(sys.modules, "cmcrameri", SimpleNamespace(cm=cm))
    monkeypatch.setattr(viz, "VIZ_DPI", 48)


@pytest.fixture
def images(tmp_path):
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (21, 31, 3), dtype=np.uint8)
    b = rng.integers(0, 256, (30, 20, 3), dtype=np.uint8)
    paths = tmp_path / "a.png", tmp_path / "b.png"
    for path, array in zip(paths, (a, b)):
        assert cv2.imwrite(str(path), array)
    return paths


def test_image_decoding_precedes_resizing(images):
    path = images[0]
    color = cv2.imread(str(path))
    _, gray = viz.load_image(path, 16, gray=True)
    expected = viz.resize_max_side(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), 16)
    torch.testing.assert_close(gray[0, 0], torch.from_numpy(expected).float() / 255)
    _, bgr = viz.load_image(path, 16)
    torch.testing.assert_close(
        bgr[0],
        torch.from_numpy(viz.resize_max_side(color, 16)).permute(2, 0, 1).float() / 255,
    )
    with pytest.raises(FileNotFoundError):
        viz.load_image(path.with_name("missing.png"))
    with pytest.raises(ValueError):
        viz.resize_max_side(color, 2)
    with pytest.raises(ValueError):
        viz.display_image(torch.zeros(2, 1, 8, 8))


def test_image_match_cli_exports(model, images, tmp_path, monkeypatch, palette):
    monkeypatch.setattr(example_match, "make_model", lambda args, device: model)
    out = tmp_path / "match"
    argv = [
        "--matcher",
        "roma",
        "--ckpt-g",
        "dummy",
        "--img-modality",
        str(images[0]),
        "--img-reference",
        str(images[1]),
        "--cpu",
        "--outdir",
        str(out),
        "--save-json",
        "--save-npz",
        "--save-viz",
        "--viz-format",
        "png",
        "--save-match-confidence-hist",
        "--save-centerline-viz",
        "--save-decoder-feats",
        "--save-keypoint-affinity",
        "--decoder-feat-levels",
        "0",
        "--affinity-match-index",
        "0",
    ]
    example_match.main(argv)
    result = json.loads((out / "summary.json").read_text())
    archive = np.load(out / "matches.npz")
    assert len(archive["kpts_mod"]) == 2
    np.testing.assert_allclose(archive["kpts_ref"] - archive["kpts_mod"], 1)
    assert len(list(out.glob("*.png"))) >= 4
    assert (out / "decoder_features/feat_dec_0.png").is_file()
    assert (out / "keypoint_affinity/random_match_affinity.png").is_file()
    assert not archive["geometry_estimated"].item()
    assert "n_matches" in result or "num_matches" in result
    with pytest.raises(SystemExit):
        example_match.parse_args(argv + ["--confidence", "1.1"])


def test_translate_cli(model, images, tmp_path, monkeypatch, palette):
    monkeypatch.setattr(
        example_translate, "PYM" if PACKAGE == "pym" else "WEC", lambda: model
    )
    weights = tmp_path / "generator.pt"
    model.save_weights(weights)
    out = tmp_path / "translated"
    example_translate.main(
        [
            "--ckpt-g",
            str(weights),
            "--image",
            str(images[0]),
            "--cpu",
            "--outdir",
            str(out),
        ]
    )
    assert (out / "adapted.png").is_file()
    assert cv2.imread(str(out / "adapted.png")).shape[:2] == (8, 16)


@pytest.mark.parametrize("anchor", ["first", "paired"])
def test_video_pipeline(model, images, tmp_path, monkeypatch, palette, anchor):
    monkeypatch.setattr(example_video, "make_model", lambda args, device: model)
    a, b = tmp_path / "source_a", tmp_path / "source_b"
    a.mkdir()
    b.mkdir()
    for i in range(2):
        for path, root in zip(images, (a, b)):
            (root / f"{i:02d}.png").write_bytes(path.read_bytes())
    output = tmp_path / "video_frames"
    argv = [
        "--matcher",
        "roma",
        "--ckpt-g",
        "dummy",
        "--image-a",
        str(a),
        "--image-b",
        str(b),
        "--anchor-mode",
        anchor,
        "--frames",
        "2",
        "--cpu",
        "--warmup",
        "1",
        "--no-window",
        "--save-dir",
        str(output),
        "--save-json",
        "--save-npz",
        "--width",
        "480",
        "--row-height",
        "160",
        "--decoder-feat-levels",
        "0",
        "--pca-samples",
        "20",
        "--color",
        "uniform",
    ]
    example_video.main(argv)
    assert len(list(output.glob("*.json"))) == 2
    row = json.loads((output / "frame_000001.json").read_text())
    assert row["reference_index"] == (0 if anchor == "first" else 1)
    assert row["modality_index"] == 1
    archive = np.load(output / "frame_000001.npz")
    assert archive["coordinate_frame"].item() == "resized_input_pixels"
    assert archive["kpts_mod"].shape == (2, 2)
    assert cv2.imread(str(output / "frame_000001.png")).shape[1] == 480
    with pytest.raises(SystemExit):
        example_video.parse_args(argv + ["--width", "479"])


def test_frame_source_and_normalization(images, tmp_path):
    raw = np.array([[0, 1000, 2000], [3000, 4000, 5000]], dtype=np.uint16)
    normalized = video.normalize_frame(raw)
    assert normalized.shape == (2, 3, 3) and normalized.dtype == np.uint8
    assert normalized.max() == 255 and normalized[0, 0].max() == 0
    with pytest.raises(ValueError):
        video.normalize_frame(raw, False)
    rgba = np.ones((3, 4, 4), np.float32)
    rgba[..., 3] = 0
    assert video.normalize_frame(rgba).sum() == 0
    with pytest.raises(ValueError):
        video.normalize_frame(np.ones((3, 4, 2)))
    with video.FrameSource(images[0], mirror=True, limit=1).open() as (frames, fps):
        assert fps is None
        np.testing.assert_array_equal(
            next(frames), cv2.flip(cv2.imread(str(images[0])), 1)
        )
        assert next(frames, None) is None
    with pytest.raises(FileNotFoundError):
        video.FrameSource(tmp_path / "not_here")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError):
        with video.FrameSource(empty).open():
            pass


def test_pca_and_affinity():
    torch.manual_seed(19)
    f = torch.rand(1, 5, 4, 6)
    proj = viz.fit_pca_many([f, f + 1], max_samples=24, seed=3)
    out = proj.apply(f)
    assert out.shape == (1, 3, 4, 6)
    assert torch.isfinite(out).all()
    assert out.min() >= 0 and out.max() <= 1
    assert viz.pca_to_oklab_rgb_many([]) == []
    assert viz.fit_pca_many([f[:, :2]]).apply(f[:, :2]).shape == (1, 3, 4, 6)
    heat = viz.affinity_from_cropped(f, (0, 0), (4, 6))
    assert heat[0, 0] == pytest.approx((f[0, :, 0, 0] ** 2).sum().item())
    assert viz.select_match(0, 0) is None
    with pytest.raises(IndexError):
        viz.select_match(2, 0, 2)
    with pytest.raises(ValueError):
        viz.fit_pca_many([f, f[:, :2]])
    with pytest.raises(ValueError):
        viz.fit_pca_many([f], max_samples=0)


def test_geometry_and_graphics(palette, tmp_path):
    rng = np.random.default_rng(12)
    xyz = rng.uniform(-1, 1, (32, 3))
    xyz[:, 2] += 4
    p = xyz[:, :2] / xyz[:, 2:] * 200 + 100
    q = (xyz[:, :2] + [0.4, 0]) / xyz[:, 2:] * 200 + 100
    F, mask = viz.estimate_fundamental(p, q, 1, 1000, 0.999)
    assert F is not None and mask.sum() >= 30
    assert np.max(viz.reprojection_error_pixels(p, q, F)) < 1e-2
    assert viz.estimate_fundamental(p[:3], q[:3], 1, 100, 0.99) == (None, None)
    score = np.linspace(0, 1, 32)
    valid = viz.valid_correspondences(p, q, score, (300, 300), (300, 300))
    assert valid.all()
    arr = np.zeros((32, 32, 3), np.uint8)
    overlay = video.draw_matches(
        arr,
        arr,
        video.Matches(p[:2], q[:2], score[:2], None, F, mask[:2]),
        480,
        160,
        SimpleNamespace(
            draw_matches=2, color="error", reproj_thr=6.0, inliers_only=False
        ),
    )
    assert overlay.shape == (160, 480, 3)
    assert video.histogram(score, mask, 200, 100, "test", 8).shape == (100, 200, 3)
    assert video.histogram(None, None, 200, 100, "missing", 8).shape == (100, 200, 3)
    assert video.score_range(np.ones(3))[0] < 1
    assert video.score_range(np.array([])) == (0, 1)
    np.testing.assert_allclose(viz.mean_filter_1d([2, 2, 2]), [2, 2, 2])
    assert viz.intensity(arr).shape == (32, 32)
    with pytest.raises(ValueError):
        viz.intensity(np.zeros((3, 3, 2)))
    with pytest.raises(ValueError):
        with video.inference_settings(torch.device("cpu"), "amp"):
            pass

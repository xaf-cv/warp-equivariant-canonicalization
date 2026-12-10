from __future__ import annotations

import argparse
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import cv2
import torch

if __package__:
    from . import video
    from .example_match import make_model
else:
    import video
    from example_match import make_model


AMP_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def parse_source(value):
    return int(value) if value.isdigit() else value


def v4l2_command(device, *args):
    try:
        result = subprocess.run(
            ["v4l2-ctl", "-d", device, *args],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


def configure_camera_controls(source, capture):
    if not isinstance(source, int) and not source.startswith("/dev/video"):
        return
    for name, value in (("AUTOFOCUS", 1), ("AUTO_WB", 1), ("PAN", 0), ("TILT", 0)):
        prop = getattr(cv2, f"CAP_PROP_{name}", None)
        if prop is not None:
            capture.set(prop, value)
    device = f"/dev/video{source}" if isinstance(source, int) else source
    controls = (
        v4l2_command(device, "--list-ctrls")
        if sys.platform.startswith("linux")
        else None
    )
    zoom_set = False
    if controls:
        zoom = re.search(r"^\s*zoom_absolute\s.*?min=(-?\d+)", controls, re.MULTILINE)
        if zoom:
            zoom_set = (
                v4l2_command(device, "-c", f"zoom_absolute={zoom[1]}") is not None
            )
        for name, value in (
            ("focus_auto", 1),
            ("focus_automatic_continuous", 1),
            ("white_balance_temperature_auto", 1),
            ("white_balance_automatic", 1),
            ("pan_absolute", 0),
            ("tilt_absolute", 0),
        ):
            if re.search(rf"^\s*{name}\s", controls, re.MULTILINE):
                v4l2_command(device, "-c", f"{name}={value}")
    if not zoom_set and not capture.set(cv2.CAP_PROP_ZOOM, 0):
        capture.set(cv2.CAP_PROP_ZOOM, 100)


class Camera:
    def __init__(self, source, args):
        self.source = source
        self.timeout = args.read_timeout
        self.capture = cv2.VideoCapture(source, cv2.CAP_ANY)
        self.frames = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.error = None
        self.thread = threading.Thread(target=self._capture, daemon=True)
        try:
            if not self.capture.isOpened():
                raise OSError(f"Could not open camera: {source}")
            for prop, value in (
                (cv2.CAP_PROP_BUFFERSIZE, 1),
                (cv2.CAP_PROP_FRAME_WIDTH, args.camera_width),
                (cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height),
                (cv2.CAP_PROP_FPS, args.camera_fps),
            ):
                self.capture.set(prop, value)
            if args.camera_controls:
                configure_camera_controls(source, self.capture)
        except BaseException:
            self.capture.release()
            raise

    def __enter__(self):
        try:
            self.thread.start()
        except BaseException:
            self.capture.release()
            raise
        return self

    def _capture(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok or frame is None:
                    self.stop.wait(0.01)
                    continue
                try:
                    self.frames.get_nowait()
                except queue.Empty:
                    pass
                self.frames.put_nowait(frame)
        except Exception as exc:
            self.error = exc
            self.stop.set()

    def read(self):
        try:
            return self.frames.get(timeout=self.timeout)
        except queue.Empty as exc:
            if self.error is not None:
                raise RuntimeError(
                    f"Camera capture failed: {self.source}"
                ) from self.error
            raise TimeoutError(
                f"No frame from {self.source} in {self.timeout:g} s"
            ) from exc

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)
        self.capture.release()
        self.thread.join(timeout=1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="example_stream.py")
    parser.add_argument("--matcher", default="ELoFTR")
    parser.add_argument("--ckpt-g", type=Path, required=True)
    parser.add_argument("--ckpt-m", type=Path)
    parser.add_argument(
        "--eloftr-weights", type=Path, default=Path("weights/eloftr_outdoor.ckpt")
    )
    parser.add_argument("--matching-threshold", type=float, default=0.2)
    parser.add_argument("--source", type=parse_source, default="0")
    parser.add_argument("--source2", type=parse_source)
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=float, default=15.0)
    parser.add_argument(
        "--camera-controls", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--read-timeout", type=float, default=5.0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--mirror-a", action="store_true")
    parser.add_argument("--mirror-b", action="store_true")
    parser.add_argument(
        "--normalize-inputs", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--cpu", action="store_true")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument(
        "--precision", choices=("fp32", "tf32", "amp"), default="fp32"
    )
    precision.add_argument("--amp", dest="precision", action="store_const", const="amp")
    parser.add_argument("--amp-dtype", choices=tuple(AMP_DTYPES), default="fp16")
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--decoder-feat-levels", type=int, nargs="+", default=[5])
    parser.add_argument("--no-features", action="store_true")
    parser.add_argument("--pca-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draw-matches", type=int, default=2000)
    parser.add_argument("--hist-bins", type=int, default=20)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--row-height", type=int, default=360)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--no-window", action="store_true")
    parser.set_defaults(
        geometry=False,
        affinity=False,
        split_histograms=False,
        inliers_only=False,
        color="confidence",
    )
    args = parser.parse_args(argv)
    if args.matcher.lower() == "eloftr":
        args.matcher = "ELoFTR"
    if (args.matcher == "ELoFTR") != (args.ckpt_m is not None):
        parser.error(
            "Native co-adapted ELoFTR requires --ckpt-m; other matchers do not"
        )
    if args.source2 is not None and args.source == args.source2:
        parser.error("Use different sources for dual-camera matching")
    if min(args.camera_width, args.camera_height, args.pca_samples, args.hist_bins) < 1:
        parser.error(
            "Camera dimensions, PCA samples and histogram bins must be positive"
        )
    if any(
        not math.isfinite(x) or x <= 0 for x in (args.camera_fps, args.read_timeout)
    ):
        parser.error("Camera FPS and read timeout must be positive and finite")
    if min(args.frames, args.warmup, args.draw_matches, args.seed) < 0:
        parser.error("Frame limits, warmup, drawing limit and seed must be nonnegative")
    if any(not 0 <= level <= 5 for level in args.decoder_feat_levels) or len(
        set(args.decoder_feat_levels)
    ) != len(args.decoder_feat_levels):
        parser.error("Decoder levels must be unique and in [0, 5]")
    if (
        args.width < 480
        or args.row_height < 160
        or args.width % 2
        or args.row_height % 2
    ):
        parser.error("Use even dimensions, width >= 480 and row height >= 160")
    if args.no_window and not args.frames:
        parser.error("Headless streaming requires a positive --frames limit")
    if args.cpu and args.precision != "fp32":
        parser.error("TF32 and AMP require CUDA")
    if not 0 <= args.matching_threshold <= 1:
        parser.error("Matching threshold must be in [0, 1]")
    return args


def read_frame(camera, args, mirror):
    frame = video.normalize_frame(camera.read(), args.normalize_inputs)
    return cv2.flip(frame, 1) if mirror else frame


def prepare_frame(model, frame, camera, index, device, levels):
    return video.prepare_frame(
        model,
        frame,
        index,
        str(camera.source),
        canonical=True,
        reference=False,
        device=device,
        levels=levels,
    )


def run(model, args, device):
    if (
        not args.no_window
        and sys.platform.startswith("linux")
        and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    ):
        raise RuntimeError("No graphical display; use --no-window --frames N")
    levels = () if args.no_features else tuple(args.decoder_feat_levels)
    window = "WEC anchor live"
    ema = None
    count = 0
    reset_pending = False
    mirror_a = args.mirror or args.mirror_a
    mirror_b = args.mirror or args.mirror_b
    with ExitStack() as stack:
        cam1 = stack.enter_context(Camera(args.source, args))
        cam2 = (
            stack.enter_context(Camera(args.source2, args))
            if args.source2 is not None
            else None
        )
        if not args.no_window:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyAllWindows)
        stack.enter_context(
            video.inference_settings(device, args.precision, AMP_DTYPES[args.amp_dtype])
        )
        initial = read_frame(cam1, args, mirror_a)
        for _ in range(args.warmup):
            prepare_frame(model, initial, cam1, 0, device, levels)
        anchor = prepare_frame(model, initial, cam1, 0, device, levels)
        projectors = video.fit_projectors(anchor, args.pca_samples, args.seed)
        video.sync(device)
        while not args.frames or count < args.frames:
            t0 = time.perf_counter()
            if cam2 is None:
                left = anchor
                right = prepare_frame(
                    model,
                    read_frame(cam1, args, mirror_a),
                    cam1,
                    count + 1,
                    device,
                    levels,
                )
            else:
                left = prepare_frame(
                    model,
                    read_frame(cam1, args, mirror_a),
                    cam1,
                    count + 1,
                    device,
                    levels,
                )
                right = prepare_frame(
                    model,
                    read_frame(cam2, args, mirror_b),
                    cam2,
                    count + 1,
                    device,
                    levels,
                )
            forward = video.match_frames(model, left, right, args, True)
            matches = video.Matches(
                forward.reference, forward.current, forward.scores, None, None, None
            )
            panel = video.compose(left, right, projectors, matches, args, True)
            video.sync(device)
            dt = time.perf_counter() - t0
            fps = 1 / max(dt, 1e-9)
            ema = fps if ema is None else 0.9 * ema + 0.1 * fps
            mode = "two-view" if cam2 is not None else "anchor"
            precision = args.amp_dtype if args.precision == "amp" else args.precision
            status = f"{mode} | {ema:.1f} FPS | {dt * 1000:.1f} ms | {len(matches)} matches | {precision} | m reset | q quit"
            if reset_pending:
                status += " | reset"
                reset_pending = False
            video.put(panel, status, (8, 24))
            count += 1
            if args.no_window:
                print(status, flush=True)
                continue
            cv2.imshow(window, panel)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q")):
                break
            if key == ord("m"):
                anchor = left if cam2 is not None else right
                projectors = video.fit_projectors(anchor, args.pca_samples, args.seed)
                reset_pending = True
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    return count


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    if device.type == "cpu" and args.precision != "fp32":
        raise RuntimeError("TF32 and AMP require CUDA")
    if (
        args.precision == "amp"
        and args.amp_dtype == "bf16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError("BF16 autocast is not supported on this CUDA device")
    model = make_model(args, device)
    return run(model, args, device)


if __name__ == "__main__":
    main()

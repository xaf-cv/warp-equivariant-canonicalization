import time

import cv2
import numpy as np
import pytest
import torch

from examples import example_stream as stream, video
from test_demos import palette
from test_public_api import model

BASE = ["--ckpt-g", "dummy", "--ckpt-m", "dummy", "--cpu", "--warmup", "0"]


class Capture:
    def __init__(self, source=0, opened=True, empty=False):
        self.source = source
        self.opened = opened
        self.empty = empty
        self.released = False
        self.props = []
        self.index = 0

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.props.append((prop, value))
        return True

    def read(self):
        time.sleep(0.005)
        self.index += 1
        image = np.zeros((16, 16, 3), np.uint8)
        image[..., 0] = 100 + self.source
        image[..., 1] = self.index % 255
        image[..., 2] = np.arange(16)
        return (False, None) if self.empty else (True, image)

    def release(self):
        self.released = True


def test_parse_args():
    args = stream.parse_args(BASE)
    assert args.source == 0 and args.source2 is None and args.precision == "fp32"
    args = stream.parse_args(BASE + ["--source", "/dev/video0", "--source2", "1"])
    assert args.source == "/dev/video0" and args.source2 == 1
    assert (
        stream.parse_args(
            ["--matcher", "roma", "--ckpt-g", "dummy", "--amp", "--amp-dtype", "bf16"]
        ).precision
        == "amp"
    )
    for options in (
        ["--source2", "0"],
        ["--read-timeout", "nan"],
        ["--frames", "-1"],
        ["--decoder-feat-levels", "6"],
        ["--no-window"],
        ["--amp"],
        ["--width", "479"],
    ):
        with pytest.raises(SystemExit):
            stream.parse_args(BASE + options)


def test_camera_latest_and_cleanup(monkeypatch):
    cap = Capture()
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: cap)
    args = stream.parse_args(BASE + ["--no-camera-controls", "--read-timeout", ".2"])
    with stream.Camera(0, args) as camera:
        first = camera.read()
        deadline = time.monotonic() + 1
        while cap.index < first[0, 0, 1] + 4 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert camera.frames.qsize() == 1
        second = camera.read()
        assert second[0, 0, 1] > first[0, 0, 1] + 1
        assert (cv2.CAP_PROP_FRAME_WIDTH, 640) in cap.props
    assert cap.released and not camera.thread.is_alive()
    missing = Capture(opened=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: missing)
    with pytest.raises(OSError):
        stream.Camera(0, args)
    assert missing.released
    empty = Capture(empty=True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a: empty)
    with stream.Camera(0, args) as camera:
        with pytest.raises(TimeoutError):
            camera.read()
    assert empty.released


def test_camera_controls(monkeypatch):
    cap = Capture()
    commands = []

    def command(device, *args):
        commands.append((device, *args))
        return (
            "zoom_absolute 0x009a090d (int) : min=100 max=400\nfocus_auto 0x0001 (bool) : default=0"
            if args == ("--list-ctrls",)
            else ""
        )

    monkeypatch.setattr(stream, "v4l2_command", command)
    monkeypatch.setattr(stream.sys, "platform", "linux")
    stream.configure_camera_controls(2, cap)
    assert ("/dev/video2", "-c", "zoom_absolute=100") in commands
    assert ("/dev/video2", "-c", "focus_auto=1") in commands
    before = len(commands)
    stream.configure_camera_controls("rtsp://example.invalid/live", cap)
    assert len(commands) == before


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("features", [False, True])
def test_live_stream(model, monkeypatch, palette, dual, features):
    caps, panels, pairs = [], [], []

    def open_capture(source, backend):
        cap = Capture(source)
        caps.append(cap)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    monkeypatch.setattr(stream, "make_model", lambda args, device: model)
    monkeypatch.setenv("DISPLAY", ":mock")
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "imshow", lambda _, panel: panels.append(panel.copy()))
    keys = iter([ord("m"), -1, ord("q")])
    monkeypatch.setattr(cv2, "waitKey", lambda _: next(keys))
    original_match = video.match_frames

    def record(model, a, b, args, canonical):
        pairs.append((a, b))
        return original_match(model, a, b, args, canonical)

    monkeypatch.setattr(video, "match_frames", record)
    argv = BASE + [
        "--no-camera-controls",
        "--width",
        "480",
        "--row-height",
        "160",
        "--decoder-feat-levels",
        "0",
        "--pca-samples",
        "16",
    ]
    if dual:
        argv += ["--source2", "1"]
    if not features:
        argv += ["--no-features"]
    assert stream.main(argv) == 3
    assert len(panels) == 3
    assert all(p.shape == (36 + (4 if features else 3) * 166, 480, 3) for p in panels)
    assert all(c.released for c in caps)
    if dual:
        assert len(caps) == 2
        assert all(a.source == "0" and b.source == "1" for a, b in pairs)
    else:
        assert len(caps) == 1
        assert pairs[1][0] is pairs[0][1] and pairs[2][0] is pairs[1][0]


def test_headless_and_second_camera_failure(model, monkeypatch, palette):
    caps = []

    def open_capture(source, backend):
        cap = Capture(source, opened=source == 0)
        caps.append(cap)
        return cap

    monkeypatch.setattr(cv2, "VideoCapture", open_capture)
    args = stream.parse_args(
        BASE
        + [
            "--no-camera-controls",
            "--no-window",
            "--frames",
            "2",
            "--no-features",
            "--width",
            "480",
            "--row-height",
            "160",
        ]
    )
    assert stream.run(model, args, torch.device("cpu")) == 2
    assert caps[-1].released
    args.source2 = 1
    with pytest.raises(OSError):
        stream.run(model, args, torch.device("cpu"))
    assert all(cap.released for cap in caps)

import importlib
import sys
from types import SimpleNamespace, ModuleType

import numpy as np
import pytest
import torch
from torch import nn

PACKAGE = "wec"
api = importlib.import_module(PACKAGE)


class Backend(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.confidence_available = True
        self.empty = False

    def match(self, x, y, mask0, mask1, return_features=False):
        self.inputs = x, y, mask0, mask1
        p = x.new_tensor([[[1.0, 1.0], [2.0, 2.0]]])
        scores = x.new_tensor([[0.2, 0.8]])
        if self.empty:
            p, scores = p[:, :0], scores[:, :0]
        return p, p + 1, x, y, scores

    def backbone(self, x, y):
        return x * 2, y * 2


class PymDecoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.2))
        self.mid_upsample = nn.Identity()
        self.ups = nn.ModuleList([nn.Sequential(nn.Identity())])

    def forward(self, x):
        x = self.mid_upsample(x)
        x = self.ups[0](x)
        return x[:, :1] * self.gain


class WecDecoder(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.init_conv = nn.Identity()
        self.downs = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Identity(),
                        nn.ModuleList([nn.Identity()]),
                        nn.ModuleList([nn.Identity()]),
                        nn.Identity(),
                    ]
                )
            ]
        )
        self.mid = self.mid_attn = self.mid_after = self.mid_upsample = nn.Identity()
        self.ups = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        nn.Conv3d(6, 3, 1),
                        nn.ModuleList([nn.Identity()]),
                        nn.ModuleList([nn.Identity()]),
                        nn.Identity(),
                    ]
                )
            ]
        )
        self.skip_scale = 1.0
        self.final_conv = nn.Conv3d(6, 1, 1)
        with torch.no_grad():
            self.final_conv.weight.zero_()
            self.final_conv.weight[0, 3, 0, 0, 0] = 0.25
            self.final_conv.bias.zero_()

    def consolidator(self, x, hiddens):
        assert len(hiddens) == 2
        return x


@pytest.fixture
def model(monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setitem(
        sys.modules,
        "x_unet",
        SimpleNamespace(XUnet=PymDecoder if PACKAGE == "pym" else WecDecoder),
    )
    if PACKAGE == "pym":
        return api.PYM(
            api.PYMConfig(SIZE=16, MATCHER_NAME="ELoFTR"),
            matcher=Backend(),
            verification=False,
        )
    return api.WEC(api.WECConfig(SIZE=16, MATCHER_NAME="ELoFTR"), matcher=Backend())


@pytest.mark.parametrize("hw", [(1, 1), (7, 9), (16, 16), (19, 20)])
@pytest.mark.parametrize("channels", [1, 3])
def test_translation_shape_and_channel_order(model, hw, channels):
    x = torch.zeros(1, channels, *hw)
    x[:, 0] = 0.75
    if channels == 3:
        x[:, 1] = 0.4
        x[:, 2] = 0.1
    y = model.translate(x)
    assert y.shape == (1, 1, min(hw[0], 16), min(hw[1], 16))
    expected = (
        (0.5 + 0.5 * torch.tanh(torch.tensor(0.1))) if PACKAGE == "pym" else 0.6875
    )
    torch.testing.assert_close(y, torch.ones_like(y) * expected)
    mask = torch.zeros(1, 1, *hw)
    assert model.translate(x, mask).count_nonzero() == 0


def test_auxiliary_and_checkpoint_round_trip(model, tmp_path):
    image = torch.rand(1, 3, 11, 13)
    out, aux = model.translate_with_features(image)
    torch.testing.assert_close(out, model.translate(image))
    assert aux["num_dec_feats"] == 2
    assert {"feat_dec_0", "feat_dec_1"} <= set(aux)
    path = tmp_path / "generator.pt"
    model.save_weights(path)
    before = {name: p.clone() for name, p in model.G.state_dict().items()}
    with torch.no_grad():
        for p in model.G.parameters():
            p.zero_()
    model.load_weights(path)
    for key, value in model.G.state_dict().items():
        torch.testing.assert_close(value, before[key])
    torch.save({}, path)
    with pytest.raises(RuntimeError):
        model.load_weights(path)


@pytest.mark.parametrize("backend", ["ELoFTR", "LG", "roma"])
@pytest.mark.parametrize("passthrough", [True, False])
@pytest.mark.parametrize("masked", [True, False])
def test_matching(model, backend, passthrough, masked):
    model.cfg.MATCHER_NAME = backend
    model.cfg.DEBUG_PASSTHROUGH = passthrough
    x = torch.rand(1, 3, 9, 12)
    y = torch.rand(1, 3, 13, 8)
    mask = torch.zeros(1, 1, 9, 12) if masked else None
    res = model.match(x, y, mask0=mask)
    if PACKAGE == "pym":
        p, q, conf = res
        p, q, conf = p[0], q[0], conf[0]
    else:
        p, q, conf = res.kpts0, res.kpts1, res.scores
    torch.testing.assert_close(q - p, torch.ones_like(p))
    torch.testing.assert_close(conf, torch.tensor([0.2, 0.8]))
    a, b, m0, _ = model.M.inputs
    assert a.shape[1] == b.shape[1] == 1
    if backend in {"ELoFTR", "LG"}:
        assert a.shape[-2:] == b.shape[-2:] == (16, 16)
        if masked:
            assert not a.any()
    else:
        assert a.shape[-2:] == (9, 12) and b.shape[-2:] == (13, 8)
    assert not conf.requires_grad


def test_forward_and_feature_data(model):
    x = torch.rand(1, 1, 16, 16)
    y = torch.rand(1, 3, 16, 16)
    for modal in (False, True):
        output = model(dict(image0=x, image1=y, img0_is_modal=modal))
        expected = 1 if PACKAGE == "wec" or modal else -1
        assert torch.all(output["mkpts1_f"] - output["mkpts0_f"] == expected)
    p = torch.zeros(1, 2, 2)
    d = model.prepare_data(x, y, None, None, p, p)
    torch.testing.assert_close(d["feat0"], 2 * x)
    torch.testing.assert_close(d["feat1"], 2 * y)
    assert d["kpts0"] is p


def test_invalid_inputs(model):
    x = torch.rand(1, 3, 8, 8)
    with pytest.raises((ValueError, AssertionError)):
        model.translate(torch.full_like(x, 2.0))
    with pytest.raises((ValueError, RuntimeError)):
        model.translate(x, torch.zeros(1, 1, 4, 4))
    model.M = None
    with pytest.raises(RuntimeError):
        model.match(x, x)


def test_native_verification_and_trimming(model, tmp_path):
    if PACKAGE == "wec":
        p, q = torch.rand(1, 3, 8, 8), torch.rand(2, 3, 8, 8)
        with pytest.raises(ValueError, match="batch size"):
            model._translate_pair_stacked(p, q, None, None)
        with pytest.raises(ValueError, match="dtype"):
            model._translate_pair_stacked(p, p.double(), None, None)
        g, m = tmp_path / "g", tmp_path / "m"
        model.save_weights(g, m)
        model.load_weights(g, m)
        model.M = None
        with pytest.raises(ValueError):
            model.load_weights(g, m)
        return
    model.D = Backend()
    model.D.verify = lambda *a: torch.tensor([[0.1, 0.9]])
    model.cfg.PYM_SCORE_THRESH = 0.5
    x = torch.rand(1, 3, 8, 8)
    p, q, scores, ver = model.match_with_verification(x, x, trim=True)
    assert len(scores[0]) == 1 and ver.item() == pytest.approx(0.9)
    model.M.empty = True
    assert model.match_with_verification(x, x)[0].shape == (1, 0, 2)
    g, d = tmp_path / "g", tmp_path / "d"
    model.save_weights(g, d)
    model.load_weights(g, d)
    model.D = None
    with pytest.raises(ValueError):
        model.load_weights(g, d)
    with pytest.raises(RuntimeError):
        model.verify(p, q, x, x)


def test_vismatch_confidence_mask_and_rgb(monkeypatch):
    recorded = []

    def get_matcher(name, **kwargs):
        def match(a, b):
            recorded.append((name, a, b, kwargs))
            return dict(
                matched_kpts0=[[1, 1], [2, 2], [9, 9], [3, 3], [float("nan"), 1]],
                matched_kpts1=[[1, 1], [2, 2], [9, 9], [3, 3], [0, 1]],
                matched_confidences=[0.2, 0.9, 1.0, 0.8, 0.7],
            )

        return match

    monkeypatch.setitem(
        sys.modules, "vismatch", SimpleNamespace(get_matcher=get_matcher)
    )
    cfg = (api.PYMConfig if PACKAGE == "pym" else api.WECConfig)(
        MATCHER_NAME="LG", DEVICE="cpu"
    )
    m = api.Matcher(cfg)
    a = torch.ones(1, 1, 8, 8)
    b = torch.zeros(1, 3, 8, 8)
    mask = a.bool()
    mask[..., 3, 3] = False
    p, q, _, _, scores = m.match(a, b, mask, None)
    assert recorded[0][0] == "superpoint-lightglue"
    assert recorded[0][1].shape == (3, 8, 8)
    assert torch.all(recorded[0][1] == 1)
    torch.testing.assert_close(scores, torch.tensor([[0.9, 0.2]]))
    torch.testing.assert_close(p, q)
    with pytest.raises(ValueError):
        m.match(a, b, None, None, return_features=True)
    with pytest.raises(ValueError):
        m.match(a.repeat(2, 1, 1, 1), b, None, None)
    with pytest.raises(NotImplementedError):
        m.backbone(a, b)
    with pytest.raises(NotImplementedError):
        m.train()
    m.vismatcher = lambda a, b: dict(matched_kpts0=[[1, 1]], matched_kpts1=[[2, 2]])
    assert m.match(a, b, None, None)[-1].item() == 1
    assert not m.confidence_available


def test_external_namespace(monkeypatch, tmp_path):
    external = importlib.import_module(f"{PACKAGE}.external")
    monkeypatch.delitem(sys.modules, "src", raising=False)
    monkeypatch.setenv("ELOFTR_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        external.activate_eloftr()
    marker = tmp_path / "src/loftr/utils/full_config.py"
    marker.parent.mkdir(parents=True)
    marker.write_text("")
    (tmp_path / "src/__init__.py").write_text("VALUE=7")
    try:
        assert external.activate_eloftr() == tmp_path
        assert sys.modules["src"].VALUE == 7
        assert external.activate_eloftr() == tmp_path
        monkeypatch.setenv("ELOFTR_ROOT", str(tmp_path / "other"))
        with pytest.raises(ImportError):
            external.activate_eloftr()
    finally:
        sys.modules.pop("src", None)


def test_utils():
    if PACKAGE == "pym":
        from pym.utils.img_io import (
            bgr_to_gray,
            img_to_shape,
            img_to_gan_range,
            gan_to_img_range,
            make_blackout_mask,
        )

        x = torch.tensor([0.1, 0.2, 0.3]).reshape(1, 3, 1, 1)
        assert bgr_to_gray(x).item() == pytest.approx(
            0.114 * 0.1 + 0.587 * 0.2 + 0.299 * 0.3
        )
        with pytest.raises(ValueError):
            bgr_to_gray(x[:, :2])
        assert img_to_shape(x, (3, 3)).shape == (1, 3, 3, 3)
        assert img_to_shape(x, (3, 3), mask=True).shape == (1, 3, 3, 3)
        torch.testing.assert_close(gan_to_img_range(img_to_gan_range(x)), x)
        assert make_blackout_mask(2, 32, 32, 16, 0.5).sum().item() == 1024
    else:
        from wec.model import replace_deconv3d_with_resize_conv

        layer = nn.Sequential(nn.ConvTranspose3d(2, 3, (1, 4, 4), (1, 2, 2), (0, 1, 1)))
        with torch.no_grad():
            layer[0].bias.fill_(0.7)
        replace_deconv3d_with_resize_conv(layer)
        assert isinstance(layer[0], nn.Sequential)
        torch.testing.assert_close(layer[0][1].bias, torch.full((3,), 0.7))
        assert layer(torch.ones(1, 2, 1, 4, 4)).shape == (1, 3, 1, 8, 8)
        x = torch.arange(36).reshape(1, 1, 6, 6).float()
        torch.testing.assert_close(
            api.WEC._pad_or_crop_to_size(x, 4, pad_mode="constant", center_crop=True),
            x[..., 1:5, 1:5],
        )

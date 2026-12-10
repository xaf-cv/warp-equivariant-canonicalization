from __future__ import annotations
from .config import WECConfig

from dataclasses import dataclass
from typing import Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


@dataclass
class MatchResult:
    kpts0: torch.Tensor
    kpts1: torch.Tensor
    scores: torch.Tensor
    feat0: Optional[torch.Tensor] = None
    feat1: Optional[torch.Tensor] = None


def replace_deconv3d_with_resize_conv(module: nn.Module) -> nn.Module:
    for name, child in list(module.named_children()):
        replace_deconv3d_with_resize_conv(child)

        if isinstance(child, nn.ConvTranspose3d):
            k = child.kernel_size
            s = child.stride
            p = child.padding
            op = child.output_padding
            d = child.dilation
            g = child.groups
            bias = child.bias is not None

            if (
                tuple(k) == (1, 4, 4)
                and tuple(s) == (1, 2, 2)
                and tuple(p) == (0, 1, 1)
                and tuple(op) == (0, 0, 0)
                and tuple(d) == (1, 1, 1)
                and g == 1
            ):
                dim = child.in_channels
                dim_out = child.out_channels

                replacement = nn.Sequential(
                    nn.Upsample(
                        scale_factor=(1, 2, 2),
                        mode="trilinear",
                        align_corners=False,
                    ),
                    nn.Conv3d(
                        dim,
                        dim_out,
                        kernel_size=(1, 3, 3),
                        padding=(0, 1, 1),
                        bias=bias,
                        padding_mode="zeros",
                    ),
                )

                if bias:
                    replacement[1].bias.data.copy_(child.bias.data)

                setattr(module, name, replacement)

    return module


class WECGenerator(torch.nn.Module):
    def __init__(self, dim, ch_in, ch_out, *args, **kwargs):
        super().__init__(*args, **kwargs)

        from x_unet import XUnet

        self.xunet = XUnet(
            dim=dim,
            channels=ch_in,
            out_dim=ch_out,
            dim_mults=(1, 2, 4, 8, 8, 8),
            num_blocks_per_stage=(1, 1, 1, 1, 1, 1),
            num_self_attn_per_stage=(0, 0, 0, 0, 0, 1),
            nested_unet_depths=(0, 0, 0, 0, 0, 0),
            consolidate_upsample_fmaps=False,
            weight_standardize=False,
            use_convnext=False,
        )

        self.xunet = replace_deconv3d_with_resize_conv(self.xunet)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        need_aux: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        aux = {}

        if x.ndim != 4:
            raise ValueError(f"x must be NCHW, got shape {tuple(x.shape)}")

        x = rearrange(x, "b c h w -> b c 1 h w")
        x = self.xunet.init_conv(x)
        r = x.clone()

        down_hiddens = []
        up_hiddens = []

        for init_block, blocks, attn_blocks, downsample in self.xunet.downs:
            x = init_block(x)
            for block in blocks:
                x = block(x)
            for attn_block in attn_blocks:
                x = attn_block(x)
            down_hiddens.append(x)
            x = downsample(x)

        x = self.xunet.mid(x)
        x = self.xunet.mid_attn(x) + x
        x = self.xunet.mid_after(x)

        up_hiddens.append(x)
        x = self.xunet.mid_upsample(x)

        if need_aux:
            aux["num_dec_feats"] = 1 + len(self.xunet.ups)

        for idx, (init_block, blocks, attn_blocks, upsample) in enumerate(
            self.xunet.ups
        ):
            if need_aux:
                aux[f"feat_dec_{idx}"] = x

            x = torch.cat((x, down_hiddens.pop() * self.xunet.skip_scale), dim=1)
            x = init_block(x)

            for block in blocks:
                x = block(x)

            for attn_block in attn_blocks:
                x = attn_block(x)

            up_hiddens.insert(0, x)
            x = upsample(x)

        if need_aux:
            aux[f"feat_dec_{len(self.xunet.ups)}"] = x

        x = self.xunet.consolidator(x, up_hiddens)
        if need_aux:
            aux["decoder_consolidated"] = x
            aux["encoder_residual"] = r
        x = torch.cat((x, r), dim=1)

        out = self.xunet.final_conv(x)
        out = rearrange(out, "b c 1 h w -> b c h w")
        out = 0.5 + out

        if need_aux:
            return out, aux

        return out


class WEC(torch.nn.Module):
    def __init__(self, config: WECConfig | None = None, *, matcher=None):
        super().__init__()
        self.cfg = config if config is not None else WECConfig()
        self.M = matcher
        if self.M is None and self.cfg.MATCHER_NAME is not None:
            from .matcher import Matcher

            self.M = Matcher(self.cfg)
        self.G = WECGenerator(
            self.cfg.GEN_DIM,
            self.cfg.GEN_IN_CHANNELS,
            self.cfg.GEN_OUT_CHANNELS,
        )

        self.eval()

    @torch.inference_mode()
    def load_weights(
        self,
        path_weights_g: str,
        path_weights_m: Optional[str] = None,
        *,
        strict: bool = True,
        map_location="cpu",
    ):
        self.G.load_state_dict(
            self._safe_load_state_dict(path_weights_g, map_location),
            strict=strict,
        )

        if path_weights_m is not None:
            if self.M is None:
                raise ValueError("Matcher is not configured")
            self.M.load_state_dict(
                self._safe_load_state_dict(path_weights_m, map_location),
                strict=strict,
            )

    @torch.inference_mode()
    def save_weights(self, path_weights_g: str, path_weights_m: Optional[str] = None):
        torch.save(self.G.state_dict(), path_weights_g)
        if path_weights_m is not None:
            if self.M is None:
                raise ValueError("Matcher is not configured")
            torch.save(self.M.state_dict(), path_weights_m)

    @staticmethod
    def _safe_load_state_dict(path: str, map_location="cpu") -> Dict[str, torch.Tensor]:
        try:
            sd = torch.load(path, map_location=map_location, weights_only=True)
        except TypeError:
            sd = torch.load(path, map_location=map_location)

        if (
            isinstance(sd, dict)
            and "state_dict" in sd
            and isinstance(sd["state_dict"], dict)
        ):
            sd = sd["state_dict"]

        return sd

    @staticmethod
    def _check_img(x: torch.Tensor, name: str):
        if x.ndim != 4:
            raise ValueError(f"{name} must be NCHW, got shape {tuple(x.shape)}")

        if not torch.is_floating_point(x):
            raise ValueError(f"{name} must be floating point, got dtype {x.dtype}")

        xmin = float(x.min())
        xmax = float(x.max())

        if xmin < -1e-3 or xmax > 1.0 + 1e-3:
            raise ValueError(
                f"{name} expected in [0,1] (tolerance 1e-3), got min={xmin:.4g}, max={xmax:.4g}"
            )

    @staticmethod
    def _check_mask(
        mask: Optional[torch.Tensor],
        N: int,
        H: int,
        W: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if mask is None:
            return None

        if mask.shape != (N, 1, H, W):
            raise ValueError(
                f"Mask must have shape {(N, 1, H, W)}, got {tuple(mask.shape)}"
            )

        if mask.device != device:
            mask = mask.to(device)

        return mask > 0

    @staticmethod
    def _reflect_pad(x, dh, dw):
        while dh or dw:
            h, w = x.shape[-2:]
            ph, pw = min(dh, max(1, h - 1)), min(dw, max(1, w - 1))
            if ph and h == 1:
                x = F.pad(x, (0, 0, 0, ph), mode="replicate")
                dh -= ph
                ph = 0
            if pw and w == 1:
                x = F.pad(x, (0, pw, 0, 0), mode="replicate")
                dw -= pw
                pw = 0
            if ph or pw:
                x = F.pad(x, (0, pw, 0, ph), mode="reflect")
                dh -= ph
                dw -= pw
        return x

    @staticmethod
    def _pad_or_crop_to_size(
        x: torch.Tensor,
        size: int,
        *,
        pad_mode: str,
        pad_value: float = 0.0,
        center_crop: bool = False,
    ) -> torch.Tensor:
        _, _, H, W = x.shape

        if H == size and W == size:
            return x

        dh = max(size - H, 0)
        dw = max(size - W, 0)

        if dh > 0 or dw > 0:
            if pad_mode == "constant":
                x = F.pad(x, (0, dw, 0, dh), mode="constant", value=pad_value)
            elif pad_mode == "reflect":
                x = WEC._reflect_pad(x, dh, dw)
            else:
                x = F.pad(x, (0, dw, 0, dh), mode=pad_mode)

        _, _, Hp, Wp = x.shape

        if Hp > size or Wp > size:
            if center_crop:
                top = max((Hp - size) // 2, 0)
                left = max((Wp - size) // 2, 0)
            else:
                top = 0
                left = 0

            x = x[:, :, top : top + size, left : left + size]

        return x

    def _ensure_gen_channels(self, x: torch.Tensor, name: str) -> torch.Tensor:
        C = x.shape[1]

        if C == self.cfg.GEN_IN_CHANNELS:
            return x

        if C == 1:
            return x.repeat_interleave(self.cfg.GEN_IN_CHANNELS, dim=1)

        raise ValueError(
            f"{name} has {C} channels, but GEN_IN_CHANNELS={self.cfg.GEN_IN_CHANNELS} (only C=1 is auto-expanded)"
        )

    def _prepare_translation_image(self, x: torch.Tensor, name: str) -> torch.Tensor:
        x = self._ensure_gen_channels(x, name)
        return self._pad_or_crop_to_size(
            x,
            self.cfg.SIZE,
            pad_mode="reflect",
            center_crop=False,
        )

    def _prepare_translation_mask(
        self,
        mask: Optional[torch.Tensor],
        N: int,
        device: torch.device,
    ) -> torch.Tensor:
        if mask is None:
            return torch.ones(
                (N, 1, self.cfg.SIZE, self.cfg.SIZE),
                device=device,
                dtype=torch.bool,
            )

        return (
            self._pad_or_crop_to_size(
                mask.float(),
                self.cfg.SIZE,
                pad_mode="constant",
                pad_value=0.0,
            )
            > 0
        )

    def _run_translation_generator(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if not self.cfg.DEBUG_EDGES:
            y = self.G(x, mask)
            if isinstance(y, tuple):
                y = y[0]
            return y

        import kornia

        if x.shape[1] == 1:
            x_gray = x
        else:
            x_gray = kornia.color.bgr_to_grayscale(x[:, :3])

        y = kornia.filters.sobel(x_gray, True, 1.0e-8)
        ymin = y.amin(dim=(1, 2, 3), keepdim=True)
        ymax = y.amax(dim=(1, 2, 3), keepdim=True)

        return (y - ymin) / (ymax - ymin + 1.0e-8)

    @torch.inference_mode()
    def translate(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._check_img(x, "image")

        N, _, H, W = x.shape
        mask = self._check_mask(mask, N, H, W, x.device)

        x_p = self._prepare_translation_image(x, "image")
        mask_p = self._prepare_translation_mask(mask, N, x.device)

        y = self._run_translation_generator(x_p, mask_p)
        y = y[:, :, :H, :W].clamp(0, 1)

        if mask is not None:
            y = torch.where(mask[..., : y.shape[-2], : y.shape[-1]], y, 0.0)

        return y

    @torch.inference_mode()
    def translate_with_features(self, x, mask=None):
        self._check_img(x, "image")
        n, _, h, w = x.shape
        mask = self._check_mask(mask, n, h, w, x.device)
        if self.cfg.DEBUG_EDGES:
            raise ValueError("Decoder features require the canonicalizer")
        padded = self._prepare_translation_image(x, "image")
        padded_mask = self._prepare_translation_mask(mask, n, x.device)
        y, features = self.G(padded, padded_mask, need_aux=True)
        y = y[:, :, :h, :w].clamp(0, 1)
        if mask is not None:
            y = torch.where(mask[..., : y.shape[-2], : y.shape[-1]], y, 0.0)
        return y, features

    def _translate_pair_stacked(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        mask0: Optional[torch.Tensor],
        mask1: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        N, _, H0, W0 = image0.shape
        N1, _, H1, W1 = image1.shape

        if N1 != N:
            raise ValueError(
                f"image0 and image1 must have the same batch size, got {N} and {N1}"
            )

        if image0.device != image1.device:
            raise ValueError(
                f"image0 and image1 must be on the same device, got {image0.device} and {image1.device}"
            )

        if image0.dtype != image1.dtype:
            raise ValueError(
                f"image0 and image1 must have the same dtype, got {image0.dtype} and {image1.dtype}"
            )

        image0_p = self._prepare_translation_image(image0, "image0")
        image1_p = self._prepare_translation_image(image1, "image1")

        mask0_p = self._prepare_translation_mask(mask0, N, image0.device)
        mask1_p = self._prepare_translation_mask(mask1, N, image1.device)

        images_p = torch.cat((image0_p, image1_p), dim=0)
        masks_p = torch.cat((mask0_p, mask1_p), dim=0)

        images_t = self._run_translation_generator(images_p, masks_p)

        image0_t = images_t[:N, :, :H0, :W0].clamp(0, 1)
        image1_t = images_t[N:, :, :H1, :W1].clamp(0, 1)

        if mask0 is not None:
            image0_t = torch.where(
                mask0[..., : image0_t.shape[-2], : image0_t.shape[-1]], image0_t, 0.0
            )

        if mask1 is not None:
            image1_t = torch.where(
                mask1[..., : image1_t.shape[-2], : image1_t.shape[-1]], image1_t, 0.0
            )

        return image0_t, image1_t

    def prepare_data(
        self,
        image0,
        image1,
        mask0,
        mask1,
        kpts0,
        kpts1,
    ) -> Dict[str, Any]:
        feat0, feat1 = self.M.backbone(image0, image1)

        return {
            "feat0": feat0,
            "feat1": feat1,
            "mask0": mask0,
            "mask1": mask1,
            "kpts0": kpts0,
            "kpts1": kpts1,
        }

    def _match(
        self,
        image0: torch.Tensor,
        image1: torch.Tensor,
        mask0: Optional[torch.Tensor] = None,
        mask1: Optional[torch.Tensor] = None,
    ) -> MatchResult:
        if self.M is None:
            raise RuntimeError("Matcher is not configured")
        self._check_img(image0, "image0")
        self._check_img(image1, "image1")

        N, _, H0, W0 = image0.shape
        _, _, H1, W1 = image1.shape

        mask0 = self._check_mask(mask0, N, H0, W0, image0.device)
        mask1 = self._check_mask(mask1, N, H1, W1, image1.device)

        if not self.cfg.DEBUG_PASSTHROUGH:
            image0_t, image1_t = self._translate_pair_stacked(
                image0,
                image1,
                mask0,
                mask1,
            )
        else:
            image0_t = image0.mean(dim=1, keepdim=True)
            image1_t = image1.mean(dim=1, keepdim=True)

        return self.match_adapted(image0_t, image1_t, mask0, mask1)

    @torch.inference_mode()
    def match_adapted(
        self,
        image0_t: torch.Tensor,
        image1_t: torch.Tensor,
        mask0: Optional[torch.Tensor] = None,
        mask1: Optional[torch.Tensor] = None,
    ) -> MatchResult:
        if self.M is None:
            raise RuntimeError("Matcher is not configured")
        self._check_img(image0_t, "image0")
        self._check_img(image1_t, "image1")
        N, _, H0, W0 = image0_t.shape
        N1, _, H1, W1 = image1_t.shape
        if (
            N != N1
            or image0_t.device != image1_t.device
            or image0_t.dtype != image1_t.dtype
        ):
            raise ValueError("Adapted images must share batch size, device and dtype")
        mask0 = self._check_mask(mask0, N, H0, W0, image0_t.device)
        mask1 = self._check_mask(mask1, N, H1, W1, image1_t.device)

        if self.cfg.MATCHER_NAME in {"ELoFTR", "LG"}:
            if mask0 is None:
                mask0 = torch.ones(
                    (N, 1, H0, W0),
                    device=image0_t.device,
                    dtype=torch.bool,
                )

            if mask1 is None:
                mask1 = torch.ones(
                    (N, 1, H1, W1),
                    device=image1_t.device,
                    dtype=torch.bool,
                )

            image0_p = self._pad_or_crop_to_size(
                image0_t,
                self.cfg.SIZE,
                pad_mode="constant",
                pad_value=0.0,
            )

            mask0_p = (
                self._pad_or_crop_to_size(
                    mask0.float(),
                    self.cfg.SIZE,
                    pad_mode="constant",
                    pad_value=0.0,
                )
                > 0
            )

            image1_p = self._pad_or_crop_to_size(
                image1_t,
                self.cfg.SIZE,
                pad_mode="constant",
                pad_value=0.0,
            )

            mask1_p = (
                self._pad_or_crop_to_size(
                    mask1.float(),
                    self.cfg.SIZE,
                    pad_mode="constant",
                    pad_value=0.0,
                )
                > 0
            )

            image0_p = torch.where(mask0_p, image0_p, 0.0)
            image1_p = torch.where(mask1_p, image1_p, 0.0)

            kpts0, kpts1, feat0, feat1, scores = self.M.match(
                image0_p,
                image1_p,
                mask0_p,
                mask1_p,
                return_features=False,
            )
        else:
            kpts0, kpts1, feat0, feat1, scores = self.M.match(
                image0_t,
                image1_t,
                mask0,
                mask1,
                return_features=False,
            )

        return MatchResult(
            kpts0=kpts0[0],
            kpts1=kpts1[0],
            scores=scores[0],
            feat0=None,
            feat1=None,
        )

    @torch.inference_mode()
    def match(self, *args, **kwargs) -> MatchResult:
        return self._match(*args, **kwargs)

    def forward(self, data: Dict[str, Any]) -> Dict[str, Any]:
        res = self.match(
            data["image0"],
            data["image1"],
            data.get("mask0", None),
            data.get("mask1", None),
        )

        data["mkpts0_f"] = res.kpts0
        data["mkpts1_f"] = res.kpts1
        data["mconf"] = res.scores

        return data

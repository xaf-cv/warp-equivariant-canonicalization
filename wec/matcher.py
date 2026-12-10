from copy import deepcopy

import torch

from wec.external import activate_eloftr


def load_loftr_matcher(path_weights):
    activate_eloftr()
    from src.loftr import LoFTR, full_default_cfg, reparameter
    from src.config.default import get_cfg_defaults
    from src.loftr.utils.full_config import _CN

    matcher = LoFTR(config=deepcopy(full_default_cfg))
    matcher.load_state_dict(
        torch.load(path_weights, map_location="cpu", weights_only=False)["state_dict"]
    )
    matcher = reparameter(matcher)
    defaults = get_cfg_defaults()
    defaults.LOFTR.merge_from_other_cfg(_CN)
    return matcher, defaults


class Matcher(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.confidence_available = True
        if cfg.MATCHER_NAME == "ELoFTR":
            activate_eloftr()

            from src.utils.misc import lower_config

            from src.losses.loftr_loss import LoFTRLoss

            self.eloftr = dict()

            self.eloftr["loftr"], self.eloftr["loftr_config"] = load_loftr_matcher(
                self.cfg.ELOFTR_PATH_WEIGHTS
            )

            self.eloftr["loftr"].train()

            self.eloftr["loftr"].coarse_matching.thr = self.cfg.ELOFTR_THRESHOLD

            self.eloftr["loftr"].coarse_matching.train_coarse_percent = (
                self.cfg.ELOFTR_TRAIN_COARSE_PERCENT
            )

            self.eloftr["loftr"].coarse_matching.train_pad_num_gt_min = (
                self.cfg.ELOFTR_TRAIN_PAD_NUM_GT_MIN
            )

            self.eloftr["loftr_loss"] = LoFTRLoss(
                lower_config(self.eloftr["loftr_config"])
            )

            self.add_module("eloftr_loftr_", self.eloftr["loftr"])

            self.add_module("eloftr_loftr_loss", self.eloftr["loftr_loss"])

        else:
            aliases = {
                "LG": "superpoint-lightglue",
                "RoMA": "roma",
                "EDM": "edm",
                "LoMA": "loma",
                "RDD": "rdd-lightglue",
                "RIPE": "ripe",
                "LiftFeat": "liftfeat",
            }
            name = aliases.get(cfg.MATCHER_NAME, cfg.MATCHER_NAME)
            if name is None or "eloftr" in name.lower():
                raise ValueError("ELoFTR must use the native local checkpoint backend")
            from vismatch import get_matcher

            self.vismatcher = get_matcher(
                name, device=cfg.DEVICE, max_num_keypoints=2048
            )
            self.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.cfg.MATCHER_NAME == "ELoFTR":
            if not mode:
                self.eloftr["loftr"].fine_matching.validate = True
            else:
                self.eloftr["loftr"].fine_matching.validate = False
        else:
            if mode:
                raise NotImplementedError()
        return self

    def backbone(self, image0, image1):
        if self.cfg.MATCHER_NAME != "ELoFTR":
            raise NotImplementedError()
        ret_dict = self.eloftr["loftr"].backbone(torch.cat([image0, image1], dim=0))

        feats_c = ret_dict["feats_c"]

        feat_c0, feat_c1 = feats_c.split(image0.size(0))

        return feat_c0, feat_c1

    def match(self, image0, image1, mask0, mask1, return_features=False):
        if image0.shape[0] != 1 or image1.shape[0] != 1:
            raise ValueError(
                "match expects one image pair; use loss for batched training"
            )
        if self.cfg.MATCHER_NAME == "ELoFTR":
            ts_mask_0 = None

            if mask0 is not None:
                ts_mask_0 = torch.nn.functional.interpolate(
                    mask0.float(),
                    scale_factor=0.125,
                    mode="nearest",
                    recompute_scale_factor=False,
                ).bool()[0]

            ts_mask_1 = None

            if mask1 is not None:
                ts_mask_1 = torch.nn.functional.interpolate(
                    mask1.float(),
                    scale_factor=0.125,
                    mode="nearest",
                    recompute_scale_factor=False,
                ).bool()[0]

            data = dict()

            data["image0"] = image0

            data["image1"] = image1

            data["mask0"] = ts_mask_0

            data["mask1"] = ts_mask_1

            self.eloftr["loftr"](data)

            kpts0, kpts1 = data["mkpts0_f"], data["mkpts1_f"]

            scores = data["mconf"]

            trim_mask = torch.argsort(-scores[:], dim=0)

            kpts0 = kpts0[trim_mask]

            kpts1 = kpts1[trim_mask]

            scores = scores[trim_mask]

            feat0, feat1 = None, None

            if return_features:
                feat0, feat1 = self.backbone(image0, image1)

            return (
                kpts0.unsqueeze(0),
                kpts1.unsqueeze(0),
                feat0,
                feat1,
                scores.unsqueeze(0),
            )

        return self._match_vismatch(image0, image1, mask0, mask1, return_features)

    def _match_vismatch(self, image0, image1, mask0, mask1, return_features):
        if (
            image0.ndim != 4
            or image1.ndim != 4
            or image0.shape[0] != 1
            or image1.shape[0] != 1
        ):
            raise ValueError("VisMatch requires one image pair")
        if return_features:
            raise ValueError("Verification features require native ELoFTR")

        def rgb(image):
            if image.shape[1] == 1:
                return image[0].expand(3, -1, -1).contiguous()
            if image.shape[1] != 3:
                raise ValueError("Expected grayscale or RGB images")
            return image[0]

        result = self.vismatcher(rgb(image0), rgb(image1))
        points0 = torch.as_tensor(
            result["matched_kpts0"], device=image0.device, dtype=image0.dtype
        ).reshape(-1, 2)
        points1 = torch.as_tensor(
            result["matched_kpts1"], device=image0.device, dtype=image0.dtype
        ).reshape(-1, 2)
        confidence = result.get("matched_confidences")
        self.confidence_available = confidence is not None
        scores = (
            image0.new_ones(len(points0))
            if confidence is None
            else torch.as_tensor(
                confidence, device=image0.device, dtype=image0.dtype
            ).reshape(-1)
        )
        if points0.shape != points1.shape or len(scores) != len(points0):
            raise ValueError("Inconsistent correspondence arrays")
        valid = (
            torch.isfinite(points0).all(dim=1)
            & torch.isfinite(points1).all(dim=1)
            & torch.isfinite(scores)
        )
        for points, image, mask in ((points0, image0, mask0), (points1, image1, mask1)):
            h, width = image.shape[-2:]
            inside = (
                (points[:, 0] >= 0)
                & (points[:, 0] < width)
                & (points[:, 1] >= 0)
                & (points[:, 1] < h)
            )
            valid &= inside
            if mask is not None:
                pixels = points.round().long()
                mask = mask.reshape(h, width).to(device=points.device, dtype=torch.bool)
                x = pixels[:, 0].clamp(0, width - 1)
                y = pixels[:, 1].clamp(0, h - 1)
                valid &= (
                    (pixels[:, 0] >= 0)
                    & (pixels[:, 0] < width)
                    & (pixels[:, 1] >= 0)
                    & (pixels[:, 1] < h)
                    & mask[y, x]
                )
        points0, points1, scores = points0[valid], points1[valid], scores[valid]
        order = torch.argsort(scores, descending=True)
        points0, points1, scores = points0[order], points1[order], scores[order]
        return (
            points0.unsqueeze(0),
            points1.unsqueeze(0),
            None,
            None,
            scores.unsqueeze(0),
        )

    def loss(self, image0, image1, batch, need_aux=False):
        if self.cfg.MATCHER_NAME == "ELoFTR":
            activate_eloftr()
            from src.loftr.utils.supervision import spvs_coarse, spvs_fine

            data = {
                "image0": image0,
                "depth0": batch["depth0"],
                "image1": image1,
                "depth1": batch["depth1"],
                "mask0": batch["mask0"],
                "mask1": batch["mask1"],
                "T_0to1": batch["T_0to1"],
                "T_1to0": batch["T_1to0"],
                "K0": batch["K0"],
                "K1": batch["K1"],
                "dataset_name": batch["dataset_name"],
                "scene_id": batch["scene_id"],
                "pair_id": batch["pair_id"],
                "pair_names": batch["pair_names"],
                "scale0": batch["scale0"],
                "scale1": batch["scale1"],
            }

            with torch.no_grad():
                spvs_coarse(data, self.eloftr["loftr_config"])
            self.eloftr["loftr"](data)
            with torch.no_grad():
                spvs_fine(data, self.eloftr["loftr_config"])
            self.eloftr["loftr_loss"](data)

            if need_aux:
                return data["loss"], data

            return data["loss"]
        else:
            raise NotImplementedError()

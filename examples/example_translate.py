#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from wec import WEC

if __package__:
    from . import visualization as viz
else:
    import visualization as viz


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt-g", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("out"))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--gray", action="store_true")
    parser.add_argument("--save-oslo", action="store_true")
    args = parser.parse_args(argv)
    if not args.show:
        plt.switch_backend("Agg")
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    model = WEC()
    model.load_weights(args.ckpt_g)
    model.eval().to(device)
    _, image = viz.load_image(args.image, model.cfg.SIZE, gray=args.gray)
    with torch.inference_mode():
        result = model.translate(image.to(device))
    args.outdir.mkdir(parents=True, exist_ok=True)
    plt.imsave(
        args.outdir / "adapted.png",
        viz.display_image(result),
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    if args.save_oslo:
        plt.imsave(
            args.outdir / "adapted_sigma6.png",
            viz.display_image(viz.sigma6_unit(result)),
            cmap="gray",
            vmin=0,
            vmax=1,
        )
        plt.imsave(
            args.outdir / "adapted_oslo.png", viz.display_image(viz.oslo_rgb(result))
        )
    if args.show:
        plt.imshow(viz.display_image(result), cmap="gray", vmin=0, vmax=1)
        plt.axis("off")
        plt.show()
        plt.close()


if __name__ == "__main__":
    main()

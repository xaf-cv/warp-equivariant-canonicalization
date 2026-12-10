# Learned Warp-Equivariant Canonicalization for Multi-Modal Image Matching and Registration

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI - Python Version](https://img.shields.io/badge/python-3.10-blue)]()
[![Static Badge](coverage.svg)]()
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)


### [Project page](https://xaf-cv.github.io/wec/) | [Paper](#)

> Learned Warp-Equivariant Canonicalization for Multi-Modal Image Matching and Registration
> [Anton Frolov](https://scholar.google.com/citations?user=pRXScjgAAAAJ&hl=en), [Volker Rodehorst](https://scholar.google.com/citations?user=gHbZrk8AAAAJ&hl=de&oi=ao)
> ACCV 2026

[![demo](assets/teaser.jpg)](assets/teaser.jpg)

## Installation

### From source

```bash
python -m venv .venv
source .venv/bin/activate

git clone --recurse-submodules <WEC-repository-URL> wec
cd wec

poetry install
```

## Usage

For canonicalization alone, [example_translate.py](examples/example_translate.py):

```bash
poetry run python -m examples.example_translate \
  --ckpt-g weights/wec-G.ckpt --image examples/sample_D.jpg --save-oslo
```

For matching in the learned canonical modality, [example_match.py](examples/example_match.py):

```bash
poetry run python -m examples.example_match \
  --matcher ELoFTR --ckpt-g weights/wec-G.ckpt \
  --ckpt-m weights/wec-M.ckpt \
  --img-modality examples/sample_D.jpg --img-reference examples/sample_ref.jpg \
  --outdir out_eloftr --save-viz --save-npz --save-json --save-decoder-feats
```

For zero-shot matching with LightGlue or RoMa, use `--matcher superpoint-lightglue` or `--matcher roma` and omit `--ckpt-m`. Other [VisMatch](https://github.com/gmberton/vismatch) matchers are supported. Use `--save-decoder-feats` to visualize decoder features with shared PCA and `--save-oslo` in the translation example for contrast-enhanced canonical images.

For video / image sequence matching, [example_video.py](examples/example_video.py):

```bash
poetry run python -m examples.example_video \
  --ckpt-g weights/wec-G.ckpt --ckpt-m weights/wec-M.ckpt \
  --image-a visible.mp4 --image-b depth.mp4 --output-video out.mp4
```

For live canonicalization and matching, [example_stream.py](examples/example_stream.py):

```bash
poetry run python -m examples.example_stream \
  --ckpt-g weights/wec-G.ckpt --ckpt-m weights/wec-M.ckpt --source 0
```

Add `--source2 1` for dual-camera matching.

## Training and evaluation

See the companion repository [i2i4x](https://github.com/xaf-cv/i2i4x).

## Citation

```bibtex
@InProceedings{wec_2026,
    author    = {Frolov, Anton and Rodehorst, Volker},
    title     = {Learned Warp-Equivariant Canonicalization for Multi-Modal Image Matching and Registration},
    booktitle = {Proceedings of the Asian Conference on Computer Vision (ACCV)},
    month     = {December},
    year      = {2026},
    pages     = {623-641}
}
```

## Acknowledgements

This project builds on excellent open-source work from the community:

- **[x-unet](https://github.com/lucidrains/x-unet)**: provides the canonicalizer U-Net architecture

- **Efficient LoFTR (ELoFTR)**: **[paper](https://openaccess.thecvf.com/content/CVPR2024/html/Wang_Efficient_LoFTR_Semi-Dense_Local_Feature_Matching_with_Sparse-Like_Speed_CVPR_2024_paper.html)** · **[code](https://github.com/zju3dv/EfficientLoFTR)**: the publicly available ELoFTR model ("eloftr_outdoor") is jointly fine-tuned with the WEC canonicalizer

- **[vismatch](https://github.com/gmberton/vismatch)**: enables demonstrations of zero-shot transfer of WEC to alternative matchers

- **[cmcrameri](https://github.com/callumrollo/cmcrameri)**: provides the Oslo colormap for visualization of the learned canonical modality

If you use any of these components in your own work, please cite the corresponding papers and follow each project's license terms.

OpenAI's GPT 6.2 was used to assist with code refactoring, test development, documentation, and preparation of the public software release. The authors reviewed the resulting changes and take responsibility for the released implementation.
## Copyright

```
Copyright 2026 [Anton Frolov, Volker Rodehorst, Bauhaus-Universität Weimar]

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
```
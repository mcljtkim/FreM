# FreM: Frequency-domain Manipulation for Face Obfuscation

Official demo release for the CVPR 2026 paper
**"Frequency-domain Manipulation for Face Obfuscation."**

FreM obfuscates a face by optimizing a small set of **DCT-domain parameters**
rather than pixels. For each 8×8 block over a 14×14 grid on a 112×112 aligned
face, FreM scales the mid-frequency band with a learnable gate, replaces the
low-frequency band with a fixed template plus a learnable offset, and replaces
the high-frequency band with a learnable component. The result is
**visually unrecognizable to a
human observer** (it looks like structured noise), while the parameters are
optimized so that a **target face recognizer still verifies the original
identity** — i.e. visual anonymization with machine-recoverable identity.

This is a **demo release**: it contains the core method and a single-image
obfuscation entrypoint, not the full training / evaluation pipeline.

## Setup

```bash
pip install -r requirements.txt
```

Download the AdaFace IR-50 recognizer used as the obfuscation target from the
official AdaFace repo (https://github.com/mk-minchul/AdaFace) and place it at:

```
ckpt/adaface_ir50_ms1mv2.ckpt
```

## Usage

```bash
python demo.py --input samples/face_01.png --output results/face_01_frem.png
```

Outputs:
- `results/face_01_frem.png` — the obfuscated face
- `results/face_01_frem_compare.png` — `[ original | obfuscated ]` side by side
- console: number of optimization iterations and the identity cosine similarity
  to the original under AdaFace (higher = identity better preserved for the
  recognizer, while the image stays visually anonymized)

The input must be a **112×112 aligned face** (RGB). Non-aligned images are
resized but alignment (e.g. with an off-the-shelf face detector + similarity
transform to the ArcFace template) is recommended for best results.

## Layout

```
FreM/
├── demo.py            # single-image obfuscation entrypoint
├── model/
│   ├── adaface.py     # minimal AdaFace IR-50 target recognizer
│   └── frem.py        # FreM DCT-domain optimizer (core method)
├── assets/
│   └── template.png   # fixed low-frequency template
├── samples/           # example aligned faces
├── ckpt/              # place adaface_ir50_ms1mv2.ckpt here
└── results/           # outputs
```

## Notes

- FreM performs a per-image optimization; run time depends on how quickly the
  identity-similarity threshold is reached (typically tens of iterations on GPU).
- The method is recognizer-agnostic: any model exposing
  `forward(x) -> (embedding, norm)` on `[-1, 1]` RGB inputs can be plugged in as
  the target.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{frem2026,
  title     = {Frequency-domain Manipulation for Face Obfuscation},
  author    = {Kim, Jintae and Ko, Keunsoo and Kim, Chang-Su},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and
               Pattern Recognition (CVPR)},
  year      = {2026}
}
```

## License

Released under the [MIT License](LICENSE).

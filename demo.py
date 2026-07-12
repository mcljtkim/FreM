"""FreM demo: obfuscate a single aligned face image.

Example:
    python demo.py --input samples/face_01.png --output results/face_01_frem.png

The input is expected to be a 112x112 aligned face (RGB). The script produces
the obfuscated face (visually anonymized) and a side-by-side
[original | obfuscated] comparison, and prints the identity cosine similarity to
the original under AdaFace (higher means the identity is better preserved for the
recognizer while the image itself is visually unrecognizable).
"""
import argparse
import os

import cv2
import numpy as np
import torch
from torchvision.utils import save_image

from model import AdaFace, FreM


def load_face(path, device):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f'cannot read image: {path}')
    if img.shape[:2] != (112, 112):
        img = cv2.resize(img, (112, 112))
    # Keep native BGR order (the recognizer and the DCT template both operate in
    # BGR); [0,255] -> [-1,1], (1,3,112,112). Channels are flipped back to RGB
    # only at save time.
    img = torch.from_numpy(img).permute(2, 0, 1).float()
    img = (img / 127.5 - 1).unsqueeze(0).to(device)
    return img


def main():
    parser = argparse.ArgumentParser(description='FreM face obfuscation demo')
    parser.add_argument('--input', required=True, help='aligned 112x112 face image')
    parser.add_argument('--output', default=None, help='path to save obfuscated face')
    parser.add_argument('--ckpt', default='ckpt/adaface_ir50_ms1mv2.ckpt',
                        help='AdaFace IR-50 checkpoint')
    parser.add_argument('--template', default='assets/template.png',
                        help='fixed low-frequency template image')
    parser.add_argument('--lr', type=float, default=0.005)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=4321)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device if torch.cuda.is_available() else 'cpu'

    model = AdaFace(args.ckpt).to(device)
    frem = FreM(model, device=device, template_path=args.template)

    img = load_face(args.input, device)
    ob_img, sim, iters = frem.optimize(img, lr=args.lr)

    print(f'[FreM] iterations: {iters}, identity similarity to original: {sim.item():.4f}')

    out = args.output
    if out is None:
        base = os.path.splitext(os.path.basename(args.input))[0]
        out = os.path.join('results', f'{base}_frem.png')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    # flip BGR -> RGB for correct on-disk colors
    save_image(torch.flip(ob_img / 2 + 0.5, dims=(1,)), out)
    compare = torch.flip(torch.cat((img, ob_img), dim=0) / 2 + 0.5, dims=(1,))
    cmp_path = os.path.splitext(out)[0] + '_compare.png'
    save_image(compare, cmp_path, nrow=2)
    print(f'[FreM] saved obfuscated face -> {out}')
    print(f'[FreM] saved comparison      -> {cmp_path}')


if __name__ == '__main__':
    main()

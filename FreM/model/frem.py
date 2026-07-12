"""FreM: Frequency-domain Manipulation for Face Obfuscation.

Given an aligned face image and a target face recognizer, FreM optimizes a set
of per-block DCT-domain parameters so that the reconstructed image is visually
unrecognizable to a human (structured noise), while the target recognizer still
verifies the original identity (high embedding cosine similarity).

Pipeline (per 16x16 DCT block over a 7x7 block grid on a 112x112 image):
  1. 2D DCT of each block.
  2. Split the spectrum into low / mid / high bands via fixed masks.
  3. Manipulate coefficients:
       - mid band : scaled by a learnable per-coefficient `Basis` gate
       - low band : replaced by a fixed template + learnable `Low` offset
       - high band: filled with random noise
  4. Inverse DCT -> obfuscated image.
The parameters are optimized until the recognizer's cosine similarity between
the obfuscated and original image is high enough (identity preserved for the
machine), regularized by a coefficient-energy term that keeps the texture
statistics close to the input.

This is a cleaned, single-class extraction of
`BRS_pytorch_coefficient_low_with_noise_v5` from the research codebase.
"""
import math

import cv2
import torch


class FreM:
    def __init__(self, model, device='cuda', template_path='assets/template.png',
                 num_blocks=7, block_size=16, sim_threshold=4.0, max_iters=None):
        """
        Args:
            model: face recognizer, forward(x)->(embedding, norm), x in [-1,1] RGB.
            device: torch device.
            template_path: path to the fixed low-frequency template image.
            num_blocks: block grid size (7 -> 7x7 blocks of 16x16 on 112x112).
            block_size: pixels per block side (must satisfy num_blocks*block_size=112).
            sim_threshold: stop when total identity-similarity loss < sim_threshold * B.
            max_iters: optional hard cap on optimization iterations.
        """
        self.model = model
        self.device = device
        self.n = num_blocks
        self.bs = block_size
        self.sim_threshold = sim_threshold
        self.max_iters = max_iters

        half = block_size // 2
        # low_mask==0 on the low-frequency quadrant, high_mask==0 on the high one.
        self.low_mask = torch.ones(1, 1, 1, 1, block_size, block_size, device=device)
        self.high_mask = torch.ones(1, 1, 1, 1, block_size, block_size, device=device)
        self.low_mask[:, :, :, :, :half, :half] = 0
        self.high_mask[:, :, :, :, -half:, -half:] = 0

        img = torch.from_numpy(
            cv2.imread(template_path)).permute(2, 0, 1).unsqueeze(0).float()
        img = (img / 127.5 - 1).to(device)
        self.low_template = self.dct2(self._to_blocks(img))

    # ----- DCT helpers -------------------------------------------------------
    def _dct_matrix(self, n, device, dtype):
        u = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)
        x = torch.arange(n, device=device, dtype=dtype).unsqueeze(0)
        mat = torch.cos(math.pi / n * (x + 0.5) * u)
        mat[0, :] *= math.sqrt(1.0 / n)
        mat[1:, :] *= math.sqrt(2.0 / n)
        return mat

    def dct2(self, x):
        H, W = x.shape[-2], x.shape[-1]
        C_h = self._dct_matrix(H, x.device, x.dtype)
        C_w = self._dct_matrix(W, x.device, x.dtype)
        y = torch.matmul(C_h, x.reshape(-1, H, W))
        y = torch.matmul(y, C_w.transpose(0, 1))
        return y.reshape(*x.shape)

    def idct2(self, X):
        H, W = X.shape[-2], X.shape[-1]
        C_h = self._dct_matrix(H, X.device, X.dtype)
        C_w = self._dct_matrix(W, X.device, X.dtype)
        y = torch.matmul(C_h.transpose(0, 1), X.reshape(-1, H, W))
        y = torch.matmul(y, C_w)
        return y.reshape(*X.shape)

    def _to_blocks(self, img):
        # (B,3,112,112) -> (n,n,B,3,bs,bs)
        return torch.stack(torch.stack(img.chunk(self.n, dim=2)).chunk(self.n, dim=4))

    def _from_blocks(self, blocks, b):
        # (n,n,B,3,bs,bs) -> (B,3,112,112)
        return blocks.permute(2, 3, 1, 4, 0, 5).reshape(b, 3, 112, 112)

    # ----- losses ------------------------------------------------------------
    def cos_loss(self, x, target):
        num = torch.bmm(x.unsqueeze(1), target.unsqueeze(2)).squeeze(1).squeeze(1)
        den = torch.linalg.norm(x, dim=1) * torch.linalg.norm(target, dim=1)
        return 10 * torch.sum(1 - num / den)

    def coef_loss(self, ob_img, in_img):
        ob = self._to_blocks(ob_img)
        inp = self._to_blocks(in_img)
        diff = torch.abs(torch.sum(ob.abs(), dim=(-1, -2))
                         - torch.sum(inp.abs(), dim=(-1, -2)))
        return torch.sum(torch.mean(diff, dim=(0, 1, 3)))

    # ----- core --------------------------------------------------------------
    def _process(self, params):
        b = self.in_img.shape[0]
        coef = self.dct2(self._to_blocks(self.in_img)) * self.low_mask * self.high_mask

        brs = params['Basis']
        low = params['Low']
        # sparsify the mid-band gate: normalize, then zero-out weak gates.
        brs = brs * (-torch.log(brs).mean(dim=(-1, -2), keepdim=True)).exp()
        brs = torch.where(brs < 1, torch.zeros_like(brs), brs)

        blocks = (brs * coef
                  + (self.low_template + low) * (1 - self.low_mask)
                  + self.noise * (1 - self.high_mask))
        return self._from_blocks(self.idct2(blocks), b)

    def optimize(self, in_img, lr=0.005):
        """Obfuscate a batch of aligned faces.

        Args:
            in_img: (B,3,112,112) tensor in [-1,1], RGB.
            lr: base learning rate.
        Returns:
            ob_img: obfuscated image, (B,3,112,112) in [-1,1].
            sim:    mean cosine similarity to the original under the recognizer
                    (higher = identity better preserved for the machine).
            iters:  number of optimization steps taken.
        """
        self.in_img = in_img
        b = in_img.shape[0]
        self.noise = torch.randn((self.n, self.n, b, 3, self.bs, self.bs),
                                 device=self.device)

        params = {
            'Basis': torch.ones(self.n, self.n, b, 3, self.bs, self.bs,
                                device=self.device).requires_grad_(True),
            'Low': (torch.randn(self.n, self.n, b, 3, self.bs, self.bs,
                                device=self.device) * 0.5).requires_grad_(True),
        }
        optimizer = torch.optim.Adam(list(params.values()), lr=lr * 2)

        iters = 0
        while True:
            optimizer.zero_grad()
            ob_img = self._process(params)
            feat_ob = self.model(ob_img)[0]
            feat_in = self.model(in_img)[0]

            loss_s = self.cos_loss(feat_ob, feat_in)
            loss = loss_s + self.coef_loss(ob_img, in_img) * 0.01
            loss.backward()
            optimizer.step()
            iters += 1

            if loss_s.item() < self.sim_threshold * b or \
               (self.max_iters is not None and iters >= self.max_iters):
                with torch.no_grad():
                    ob_img = self._process(params).clamp(-1, 1)
                    feat = self.model(torch.cat((in_img, ob_img), dim=0))[0]
                    feat = feat.view(2, b, 512)
                    sim = (feat[0] * feat[1]).sum(dim=-1).mean()
                return ob_img, sim, iters

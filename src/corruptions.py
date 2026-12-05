"""Natural (non-adversarial) distribution shifts.

1) Common corruptions, re-implemented after ImageNet-C (Hendrycks & Dietterich, ICLR 2019,
   https://arxiv.org/abs/1903.12261, code https://github.com/hendrycks/robustness). Severity
   parameters are copied from their make_imagenet_c.py. Five of the 15 types are used here:
   one noise, one blur and three "digital" corruptions.
2) Occlusion and structure tests after "Intriguing Properties of Vision Transformers"
   (Naseer et al., NeurIPS 2021, https://arxiv.org/abs/2105.10497):
   random PatchDrop (blank out a fraction of 16x16 patches) and patch shuffling.

All functions map float pixels [N,3,224,224] in [0, 1] to the same shape, deterministically for
a given seed, so every model sees the same corrupted images.
"""
import io
import math

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

SEVERITIES = [1, 2, 3, 4, 5]


def gaussian_noise(x, s, seed=0):
    c = [0.08, 0.12, 0.18, 0.26, 0.38][s - 1]
    g = torch.Generator().manual_seed(seed)
    return (x + torch.randn(x.shape, generator=g) * c).clamp(0, 1)


def gaussian_blur(x, s, seed=0):
    sigma = [1, 2, 3, 4, 6][s - 1]
    k = 2 * math.ceil(4 * sigma) + 1  # skimage default truncate=4
    return TF.gaussian_blur(x, kernel_size=[k, k], sigma=[sigma, sigma]).clamp(0, 1)


def contrast(x, s, seed=0):
    c = [0.4, 0.3, 0.2, 0.1, 0.05][s - 1]
    m = x.mean(dim=(2, 3), keepdim=True)
    return ((x - m) * c + m).clamp(0, 1)


def _pil_roundtrip(x, fn):
    out = []
    for img in x:
        pil = TF.to_pil_image(img)
        out.append(TF.to_tensor(fn(pil)))
    return torch.stack(out)


def jpeg(x, s, seed=0):
    q = [25, 18, 15, 10, 7][s - 1]

    def fn(pil):
        buf = io.BytesIO()
        pil.save(buf, "JPEG", quality=q)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    return _pil_roundtrip(x, fn)


def pixelate(x, s, seed=0):
    c = [0.6, 0.5, 0.4, 0.3, 0.25][s - 1]
    n = x.shape[-1]
    return _pil_roundtrip(x, lambda p: p.resize((int(n * c),) * 2, Image.BOX).resize((n, n), Image.BOX))


CORRUPTIONS = {"gaussian_noise": gaussian_noise, "gaussian_blur": gaussian_blur,
               "contrast": contrast, "jpeg": jpeg, "pixelate": pixelate}


# ---------------------------------------------------------------- occlusion / structure
def patch_drop(x, frac, patch=16, seed=0):
    """Set a random `frac` of the (224/patch)^2 patches of every image to black."""
    n, _, h, w = x.shape
    gh, gw = h // patch, w // patch
    k = int(round(frac * gh * gw))
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(n, gh * gw)
    for i in range(n):
        mask[i, torch.randperm(gh * gw, generator=g)[:k]] = 0
    mask = mask.view(n, 1, gh, gw)
    mask = F.interpolate(mask, scale_factor=patch, mode="nearest")
    return x * mask


def patch_shuffle(x, grid, seed=0):
    """Cut each image into grid x grid tiles and randomly permute them (destroys global shape,
    keeps local texture)."""
    if grid == 1:
        return x.clone()
    n, c, h, w = x.shape
    th, tw = h // grid, w // grid
    tiles = x.unfold(2, th, th).unfold(3, tw, tw)                # n,c,grid,grid,th,tw
    tiles = tiles.reshape(n, c, grid * grid, th, tw)
    g = torch.Generator().manual_seed(seed)
    out = torch.empty_like(tiles)
    for i in range(n):
        out[i] = tiles[i][:, torch.randperm(grid * grid, generator=g)]
    out = out.view(n, c, grid, grid, th, tw).permute(0, 1, 2, 4, 3, 5).reshape(n, c, h, w)
    return out

"""Evaluation data: a fixed, class-balanced subset of the Imagenette *validation* split.

Imagenette (https://github.com/fastai/imagenette) is a 10-class subset of ImageNet-1k, so every
image keeps its original ImageNet label. The models below are the stock ImageNet-1k classifiers,
and a prediction counts as correct only if the 1000-way argmax equals the true ImageNet class.
None of these images were used to train the models (they come from the ImageNet val split).

All models see exactly the same pixels: resize shorter side to 256, center-crop 224, values in
[0, 1]. Normalization happens inside the model (see models.py), so attack budgets are in pixel
units (eps = 4/255 means each pixel moves by at most 4 grey levels).
"""
import os

import torch
from PIL import Image
from torchvision import transforms

# Imagenette WordNet id -> (ImageNet-1k class index, readable name)
CLASSES = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}

PREPROCESS = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.CenterCrop(224),
    transforms.PILToTensor(),
])


def build_subset(root, per_class, seed=0):
    """Pick `per_class` images per class (seeded, sorted file order) from <root>/val."""
    g = torch.Generator().manual_seed(seed)
    xs, ys, files = [], [], []
    for wnid, (idx, _) in CLASSES.items():
        d = os.path.join(root, "val", wnid)
        names = sorted(os.listdir(d))
        pick = torch.randperm(len(names), generator=g)[:per_class].sort().values
        for i in pick.tolist():
            img = Image.open(os.path.join(d, names[i])).convert("RGB")
            xs.append(PREPROCESS(img))
            ys.append(idx)
            files.append(f"{wnid}/{names[i]}")
    return torch.stack(xs), torch.tensor(ys), files


def load_eval_set(root="data/imagenette2-320", per_class=50, cache_dir="data"):
    """Return (x uint8 [N,3,224,224], y int64 [N], file names). Cached after the first call."""
    cache = os.path.join(cache_dir, f"imagenette_val_{per_class}pc_224.pt")
    if not os.path.exists(cache):
        x, y, files = build_subset(root, per_class)
        torch.save({"x": x, "y": y, "files": files}, cache)
    d = torch.load(cache)
    return d["x"], d["y"], d["files"]


def to_float(x_uint8):
    return x_uint8.float().div(255.0)

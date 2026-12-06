"""Second evaluation set: object crops from COCO val2017, scored with the ImageNet classifiers.

COCO (https://cocodataset.org) photos are everyday scenes with clutter, small objects and
partial views, much closer to what a robot camera sees than ImageNet's centred photos. The
models are not retrained: we cut each object out of its photo with its ground-truth box and
ask the stock ImageNet-1k classifier what it is.

Label mapping. 23 COCO categories have a clean ImageNet counterpart. Each maps to the set of
ImageNet classes that are WordNet hyponyms of the category (e.g. COCO "dog" -> all 118 dog
breeds), with a few hand fixes (domestic cats only, no minivan under truck, the six train-like
classes, "tusker" under elephant, "notebook" under laptop). The sets do not overlap.

Scoring. Same rule as for Imagenette: a crop counts as correct if the model's top-1 ImageNet
class (1000-way argmax) is in the crop's category set. `PooledHead` implements this as a
(23 + 1)-way classifier: each category's score is the maximum logit over its ImageNet classes, and
one extra "other" score is the maximum over every class outside all sets. Its argmax is exactly
the category of the 1000-way top-1, and cross-entropy on these scores is the loss the attacks
maximise, so attacks, predict() and the significance code apply unchanged.
(Summing probabilities per category instead was tried and rejected: the 760-class "other" bucket
then wins for any model with a flat softmax, e.g. ResNet-50 at 27% clean, so it measured
confidence rather than accuracy.)

Crops. Ground-truth boxes, not crowd, both sides >= 64 px. A square of side 1.2 x the longer box
side around the box centre (shifted to stay inside the photo, and capped at the photo's shorter
side) is resized to 224 x 224. Seeded, class-balanced: `per_class` crops per category.

    curl -L http://images.cocodataset.org/zips/val2017.zip -o val2017.zip
    curl -L http://images.cocodataset.org/annotations/annotations_trainval2017.zip -o ann.zip
    # unzip both into data/coco/  (needs data/coco/val2017/ and
    #                              data/coco/annotations/instances_val2017.json)
"""
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

# COCO category -> ImageNet-1k class indices (frozen; derived from WordNet, then hand-checked)
CATEGORIES = {
    "bird": list(range(7, 25)) + list(range(80, 101)) + list(range(127, 147)),  # 59 bird species
    "cat": [281, 282, 283, 284, 285],              # tabby, tiger cat, Persian, Siamese, Egyptian
    "dog": list(range(151, 269)),                  # 118 dog breeds
    "bear": [294, 295, 296, 297],                  # brown, black, ice, sloth bear
    "elephant": [101, 385, 386],                   # tusker, Indian, African elephant
    "zebra": [340],
    "car": [407, 436, 468, 511, 609, 627, 656, 661, 751, 817],  # ambulance, wagon, cab, convertible,
                                                   # jeep, limousine, minivan, Model T, racer, sports car
    "bus": [654, 779, 874],                        # minibus, school bus, trolleybus
    "truck": [555, 569, 675, 717, 734, 864, 867],  # fire engine, garbage truck, moving van, pickup,
                                                   # police van, tow truck, trailer truck
    "train": [466, 547, 565, 705, 820, 829],       # bullet train, electric/steam locomotive,
                                                   # freight car, passenger car, streetcar
    "bicycle": [444, 671],                         # tandem, mountain bike
    "umbrella": [879],
    "bottle": [440, 720, 737, 898, 899, 901, 907],  # beer, pill, pop, water bottle, jugs, wine
    "banana": [954],
    "orange": [950],
    "broccoli": [937],
    "pizza": [963],
    "laptop": [620, 681],                          # laptop, notebook computer
    "keyboard": [508, 810, 878],                   # computer keyboard, space bar, typewriter keyboard
    "clock": [409, 530, 892],                      # analog, digital, wall clock
    "vase": [883],
    "teddy bear": [850],
    "refrigerator": [760],
}
NAMES = list(CATEGORIES)
MIN_SIDE = 64
CONTEXT = 1.2


class PooledHead(nn.Module):
    """ImageNet model -> one score per COCO category plus "other": the max logit in each group."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        k = len(NAMES)
        group = torch.full((1000,), k, dtype=torch.long)  # default: "other"
        for j, name in enumerate(NAMES):
            group[CATEGORIES[name]] = j
        mask = torch.full((1000, k + 1), float("-inf"))
        mask[torch.arange(1000), group] = 0.0
        self.register_buffer("mask", mask)  # 0 inside the group, -inf outside

    def forward(self, x):
        logits = self.model(x)                                         # [B, 1000]
        return (logits.unsqueeze(2) + self.mask).amax(dim=1)           # [B, K+1]


def _square_crop(img, box):
    W, H = img.size
    x, y, w, h = box
    s = min(CONTEXT * max(w, h), W, H)
    cx, cy = x + w / 2, y + h / 2
    left = min(max(cx - s / 2, 0), W - s)
    top = min(max(cy - s / 2, 0), H - s)
    return img.crop((round(left), round(top), round(left + s), round(top + s))).resize(
        (224, 224), Image.BILINEAR)


def build_subset(root, per_class, seed=0):
    with open(os.path.join(root, "annotations", "instances_val2017.json")) as f:
        coco = json.load(f)
    cid = {c["name"]: c["id"] for c in coco["categories"]}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    g = torch.Generator().manual_seed(seed)
    xs, ys, ids = [], [], []
    for j, name in enumerate(NAMES):
        anns = sorted((a for a in coco["annotations"] if a["category_id"] == cid[name]
                       and not a["iscrowd"] and min(a["bbox"][2:]) >= MIN_SIDE), key=lambda a: a["id"])
        pick = torch.randperm(len(anns), generator=g)[:per_class].sort().values
        for i in pick.tolist():
            a = anns[i]
            img = Image.open(os.path.join(root, "val2017", files[a["image_id"]])).convert("RGB")
            crop = _square_crop(img, a["bbox"])
            xs.append(torch.from_numpy(np.asarray(crop).copy()).permute(2, 0, 1))
            ys.append(j)
            ids.append(a["id"])
    return torch.stack(xs), torch.tensor(ys), ids


def load_coco_set(root="data/coco", per_class=50, cache_dir="data"):
    """Return (x uint8 [N,3,224,224], y int64 [N] in 0..22, COCO annotation ids). Cached."""
    cache = os.path.join(cache_dir, f"coco_val_{per_class}pc_224.pt")
    if not os.path.exists(cache):
        x, y, ids = build_subset(root, per_class)
        torch.save({"x": x, "y": y, "ids": ids}, cache)
    d = torch.load(cache)
    return d["x"], d["y"], d["ids"]

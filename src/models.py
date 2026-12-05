"""The four ImageNet-1k classifiers under test, all with official torchvision weights.

The key comparison is ConvNeXt-T vs Swin-T: ConvNeXt (Liu et al., 2022) was designed by
"modernizing" a ResNet step by step towards Swin, so the two share parameter count, FLOPs,
stage layout and the same training recipe. Only the core operator differs: 7x7 depthwise
convolution vs shifted-window self-attention. ResNet-50 and ViT-B/16 are the classic
reference points for each family.

Every model starts with a Normalize layer, so it consumes raw [0, 1] pixels.
"""
import torch
import torch.nn as nn
from torchvision import models as tvm

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

# name -> (torchvision builder, weights enum, family, display name, GFLOPs from torchvision docs)
ZOO = {
    "resnet50": ("resnet50", "ResNet50_Weights.IMAGENET1K_V2", "CNN", "ResNet-50", 4.09),
    "convnext_t": ("convnext_tiny", "ConvNeXt_Tiny_Weights.IMAGENET1K_V1", "CNN", "ConvNeXt-T", 4.46),
    "swin_t": ("swin_t", "Swin_T_Weights.IMAGENET1K_V1", "Transformer", "Swin-T", 4.49),
    "vit_b16": ("vit_b_16", "ViT_B_16_Weights.IMAGENET1K_V1", "Transformer", "ViT-B/16", 17.56),
}
ORDER = ["resnet50", "convnext_t", "swin_t", "vit_b16"]


class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class PatchEmbedLinear(nn.Module):
    """Exact re-implementation of ViT's patch embedding Conv2d(kernel=stride=16) as
    "cut into patches, then one matmul". Same weights, same output (max logit difference ~5e-6
    in float32). Only reason: on Apple MPS the backward pass of the strided 16x16 conv is ~17x
    slower than the whole rest of ViT-B, which made gradient attacks impractical."""

    def __init__(self, conv):
        super().__init__()
        self.p = conv.kernel_size[0]
        self.weight, self.bias = conv.weight, conv.bias

    def forward(self, x):
        b, c, h, w = x.shape
        p = self.p
        x = x.reshape(b, c, h // p, p, w // p, p).permute(0, 2, 4, 1, 3, 5)
        x = x.reshape(b, (h // p) * (w // p), c * p * p)
        out = x @ self.weight.reshape(self.weight.shape[0], -1).t() + self.bias
        return out.transpose(1, 2).reshape(b, -1, h // p, w // p)


def build(name, device):
    builder, weights, _, _, _ = ZOO[name]
    net = tvm.get_model(builder, weights=weights)
    if name == "vit_b16":
        net.conv_proj = PatchEmbedLinear(net.conv_proj)
    model = nn.Sequential(Normalize(), net).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)  # we only ever need gradients w.r.t. the input
    return model


def info(name):
    builder, weights, family, display, gflops = ZOO[name]
    w = tvm.get_weight(weights)
    return {"name": name, "display": display, "family": family, "torchvision": builder,
            "weights": weights, "params_M": round(w.meta["num_params"] / 1e6, 1),
            "gflops": gflops, "imagenet_top1": w.meta["_metrics"]["ImageNet-1K"]["acc@1"]}


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x, bs=50):
    """x: float [N,3,H,W] in [0,1] on any device -> int64 predictions on CPU."""
    dev = next(model.parameters()).device
    return torch.cat([model(x[i:i + bs].to(dev)).argmax(1).cpu() for i in range(0, len(x), bs)])

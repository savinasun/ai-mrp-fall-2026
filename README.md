# Are Vision Transformers really more robust than CNNs?

Mini Research Problem (MRP) for *Artificial Intelligence: Advanced Topics in AI & ML*
(MSCS 2202, Sofia University, Fall 2026). Author: Shangwen Sun.

**Slides (PDF):** [MRP_CNN_vs_ViT_robustness.pdf](MRP_CNN_vs_ViT_robustness.pdf)

## Question

With model size and training recipe held fixed, does replacing convolution with self-attention
change how robust an ImageNet classifier is? The matched pair is **ConvNeXt-T** (CNN) vs
**Swin-T** (Transformer): same parameter count (28M), FLOPs (4.5G), stage layout and training
recipe. **ResNet-50** and **ViT-B/16** are reference points for each family. All four are the stock
torchvision ImageNet-1k checkpoints, used without fine-tuning.

## Tests

| # | Test | What it measures | Images |
|---|---|---|---|
| 1 | White-box FGSM and PGD-10, L∞ ε ∈ {0.1, 0.25, 0.5, 1, 2}/255 | worst-case robustness | 200 |
| 2 | Black-box transfer: PGD-10 and MI-FGSM-10 at ε=8/255, every source × target | how well attacks carry across families | 200 |
| 3 | ImageNet-C style corruptions: Gaussian noise, Gaussian blur, contrast, JPEG, pixelate; severity 1–5 | average-case robustness | 500 |
| 4 | PatchDrop (10–75% of 16×16 patches blacked out) and patch shuffle (2×2 … 14×14) | occlusion and reliance on global shape | 500 |

Images: a seeded, class-balanced subset of the [Imagenette](https://github.com/fastai/imagenette)
validation split (10 ImageNet classes, images from the ImageNet val set). A prediction is correct
only if the 1000-way argmax is the true ImageNet class.

<!--RESULTS-->

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar -xz -C data
.venv/bin/python src/run_experiments.py      # all stages; or e.g. --stage whitebox
.venv/bin/python src/make_figures.py         # figures/*.png and results/summary.md
deck/build_pdf.sh                            # slides -> MRP_CNN_vs_ViT_robustness.pdf (needs Google Chrome)
```

Runs on CUDA, Apple MPS or CPU (picked automatically). Notes:

* On Apple Silicon use a **native arm64** Python. An x86 build under Rosetta reports MPS as
  available but hangs on it, and is ~10× slower on CPU.
* ViT-B/16's 16×16 patch-embedding convolution is replaced at load time by an exactly equivalent
  "patchify + matmul" (`models.PatchEmbedLinear`, max logit difference ~5e-6). The only reason
  is speed: its backward pass on MPS is ~17× slower than the rest of the network.
* White-box PGD stops early per image (an image counts as broken as soon as any iterate fools
  the model). Transfer attacks always run all 10 steps.

## Layout

```
src/data.py             Imagenette val subset -> ImageNet labels, shared 224x224 crop
src/models.py           the 4 torchvision checkpoints, normalisation inside the model
src/attacks.py          FGSM / PGD / MI-FGSM (adapted from my MNIST adversarial-attack homework)
src/corruptions.py      ImageNet-C style corruptions, PatchDrop, patch shuffle
src/run_experiments.py  all stages -> results/*.json (logs in results/logs/)
src/make_figures.py     figures/*.png and results/summary.md
deck/                   slides (HTML + CSS) and the PDF build script
```

## References

See the last slide of the deck for the full list with links. Key ones: Madry et al. 2018 (PGD),
Dong et al. 2018 (MI-FGSM), Hendrycks & Dietterich 2019 (ImageNet-C), Liu et al. 2021 (Swin),
Liu et al. 2022 (ConvNeXt), Naseer et al. 2021, Bai et al. 2021, Pinto et al. 2022.

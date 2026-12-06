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

## Results

**Short answer: no blanket winner.** With size and training recipe matched, the Transformer (Swin-T)
is *less* robust than the CNN (ConvNeXt-T) to adversarial attacks and to most common corruptions,
and *more* robust to heavy occlusion. ViT-B/16 is the most robust model in most tests, but it has 4× the
FLOPs and a different recipe, so that is not a clean architecture effect.

Matched pair, with paired significance tests (`src/significance.py`: exact McNemar + paired bootstrap, 10k resamples):

| Test | n | ConvNeXt-T | Swin-T | Δ (pp) | 95% CI | McNemar p | More robust |
|---|---|---|---|---|---|---|---|
| Clean | 500 | 85.0% | 82.6% | +2.4 | [+0.4, +4.6] | 0.05 | (borderline) |
| FGSM, ε = 0.5/255 | 200 | 49.0% | 40.0% | +9.0 | [+4.0, +14.5] | 0.001 | CNN |
| PGD-10, ε = 0.25/255 | 200 | 48.0% | 31.5% | +16.5 | [+10.0, +23.0] | 1e-6 | CNN |
| PGD-10, ε = 0.5/255 | 200 | 23.0% | 13.0% | +10.0 | [+4.5, +15.5] | 8e-4 | CNN |
| 5 corruptions × 5 severities (mean) | 500 | 60.2% | 55.8% | +4.4 | [+3.3, +5.6] | – | CNN |
| contrast only (mean s1–5) | 500 | 74.1% | 77.9% | −3.8 | [−6.0, −1.4] | – | Transformer |
| PatchDrop 75% | 500 | 53.6% | 61.4% | −7.8 | [−11.6, −4.2] | 7e-5 | Transformer |
| Patch shuffle 14×14 | 500 | 31.4% | 35.4% | −4.0 | [−7.8, −0.4] | 0.045 | Transformer (weak) |

Black-box transfer (PGD-10, ε = 8/255) follows the training recipe rather than the CNN/Transformer line:
ConvNeXt-T → Swin-T succeeds on 55% of images, ConvNeXt-T → ResNet-50 on 28%, Swin-T → ConvNeXt-T on 24%,
and ViT-B/16 is almost immune to transfers from any source (4–6%).

All numbers: [results/summary.md](results/summary.md). Figures:

![white-box](figures/whitebox.png)
![transfer](figures/transfer.png)
![corruptions](figures/corruptions.png)
![occlusion](figures/occlusion.png)

The full pipeline (all 5 stages) runs in under 4 minutes on one NVIDIA RTX 5080; logs are in `results/logs/`.

### Second dataset: COCO object crops

The same tests re-run on 1,150 object crops (23 categories × 50; the first 20 per category, 460,
for attacks) cut from COCO val2017 with their ground-truth boxes: cluttered everyday scenes rather
than centred photos. The classifiers are not retrained. Each COCO category maps to the ImageNet
classes under it in WordNet (e.g. dog → 118 breeds), and a crop is correct if the 1000-way top-1
class is in its category's set, the same rule as for Imagenette. See [src/coco.py](src/coco.py).

| ConvNeXt-T − Swin-T (pp) | Imagenette | COCO | 95% CI (COCO) | Holds? |
|---|---|---|---|---|
| Clean | +2.4 | −1.0 | [−3.0, +1.0] | tie on COCO |
| PGD-10, ε = 0.25/255 | +16.5 | +5.9 | [+3.3, +8.7] | yes, CNN |
| PGD-10, ε = 0.5/255 | +10.0 | +4.6 | [+2.4, +7.0] | yes, CNN |
| FGSM, ε = 0.5/255 | +9.0 | −0.9 | [−3.5, +1.7] | no, tie |
| 5 corruptions × 5 severities (mean) | +4.4 | +2.4 | [+1.6, +3.2] | yes, CNN |
| contrast only | −3.8 | −6.5 | [−8.2, −4.9] | yes, Transformer |
| PatchDrop 75% | −7.8 | −6.6 | [−9.1, −4.1] | yes, Transformer |
| Patch shuffle 14×14 | −4.0 | −7.8 | [−10.3, −5.5] | yes, Transformer |

Transfer (PGD-10, ε = 8/255) is one-way again: ConvNeXt-T → Swin-T 64%, Swin-T → ConvNeXt-T 39%.
All numbers: [results/coco/summary.md](results/coco/summary.md), figures in `figures/coco/`;
the run takes about 8 minutes on the same GPU.

## Reproduce

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
mkdir -p data
curl -L https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz | tar -xz -C data
.venv/bin/python src/run_experiments.py      # all stages; or e.g. --stage whitebox
.venv/bin/python src/significance.py         # paired tests, ConvNeXt-T vs Swin-T -> results/significance.json
.venv/bin/python src/make_figures.py         # figures/*.png and results/summary.md
# COCO replication (needs data/coco/val2017/ and data/coco/annotations/instances_val2017.json):
#   curl -L http://images.cocodataset.org/zips/val2017.zip and .../annotations/annotations_trainval2017.zip
.venv/bin/python src/run_experiments.py --dataset coco   # -> results/coco/
.venv/bin/python src/significance.py --dataset coco
.venv/bin/python src/make_figures.py --dataset coco      # -> figures/coco/, results/coco/summary.md
deck/build_pdf.sh                            # slides -> MRP_CNN_vs_ViT_robustness.pdf (needs Chrome/Chromium; or set CHROME=...)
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
src/coco.py             COCO val2017 object crops, COCO -> ImageNet label mapping
src/models.py           the 4 torchvision checkpoints, normalisation inside the model
src/attacks.py          FGSM / PGD / MI-FGSM (adapted from my MNIST adversarial-attack homework)
src/corruptions.py      ImageNet-C style corruptions, PatchDrop, patch shuffle
src/run_experiments.py  all stages -> results/*.json (logs in results/logs/)
src/significance.py     paired McNemar + bootstrap tests for the matched pair
src/make_figures.py     figures/*.png and results/summary.md
deck/                   slides (HTML + CSS) and the PDF build script
```

## References

See the last slide of the deck for the full list with links. Key ones: Madry et al. 2018 (PGD),
Dong et al. 2018 (MI-FGSM), Hendrycks & Dietterich 2019 (ImageNet-C), Liu et al. 2021 (Swin),
Liu et al. 2022 (ConvNeXt), Naseer et al. 2021, Bai et al. 2021, Pinto et al. 2022.

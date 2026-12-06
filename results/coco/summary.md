# Results summary

## Clean top-1 (top-1 class in the COCO category), n = 1150 images

| model | family | params (M) | GFLOPs | ImageNet top-1 (torchvision) | top-1 on our subset |
|---|---|---|---|---|---|
| ResNet-50 | CNN | 25.6 | 4.09 | 80.9% | 65.6% |
| ConvNeXt-T | CNN | 28.6 | 4.46 | 82.5% | 63.6% |
| Swin-T | Transformer | 28.3 | 4.49 | 81.5% | 64.5% |
| ViT-B/16 | Transformer | 86.6 | 17.56 | 81.1% | 62.8% |

## White-box accuracy under attack, n = 460 (PGD: 10 steps)

| model | attack | clean | ε=0.1/255 | ε=0.25/255 | ε=0.5/255 | ε=1/255 | ε=2/255 |
|---|---|---|---|---|---|---|---|
| ResNet-50 | FGSM | 70.9% | 47.6% | 35.7% | 30.0% | 26.3% | 25.7% |
| ResNet-50 | PGD | 70.9% | 41.5% | 19.6% | 12.4% | 5.9% | 2.8% |
| ConvNeXt-T | FGSM | 67.8% | 46.1% | 33.0% | 25.2% | 21.7% | 20.0% |
| ConvNeXt-T | PGD | 67.8% | 43.9% | 19.6% | 8.5% | 1.3% | 0.2% |
| Swin-T | FGSM | 68.5% | 43.9% | 30.2% | 26.1% | 20.4% | 19.8% |
| Swin-T | PGD | 68.5% | 36.7% | 13.7% | 3.9% | 0.2% | 0.0% |
| ViT-B/16 | FGSM | 69.6% | 55.0% | 41.1% | 32.4% | 25.4% | 22.0% |
| ViT-B/16 | PGD | 69.6% | 52.8% | 35.7% | 19.1% | 5.9% | 0.7% |

## Transfer ASR, PGD@8/255 (rows = source, cols = target), n = 460

| source \ target | ResNet-50 | ConvNeXt-T | Swin-T | ViT-B/16 |
|---|---|---|---|---|
| ResNet-50 | 99.1% | 24.7% | 18.4% | 9.1% |
| ConvNeXt-T | 36.8% | 100.0% | 64.4% | 15.6% |
| Swin-T | 18.1% | 39.4% | 100.0% | 14.7% |
| ViT-B/16 | 18.7% | 24.7% | 34.6% | 100.0% |

## Transfer ASR, MI-FGSM@8/255 (rows = source, cols = target), n = 460

| source \ target | ResNet-50 | ConvNeXt-T | Swin-T | ViT-B/16 |
|---|---|---|---|---|
| ResNet-50 | 99.7% | 30.8% | 27.9% | 14.7% |
| ConvNeXt-T | 54.6% | 100.0% | 74.6% | 27.5% |
| Swin-T | 28.2% | 58.7% | 100.0% | 26.9% |
| ViT-B/16 | 36.2% | 37.2% | 51.7% | 99.7% |

## Corruptions: top-1 at severity 1..5, n = 1150

| corruption | model | clean | s1 | s2 | s3 | s4 | s5 | mean s1-5 |
|---|---|---|---|---|---|---|---|---|
| gaussian_noise | ResNet-50 | 65.6% | 61.1% | 54.8% | 41.8% | 26.4% | 11.4% | 39.1% |
| gaussian_noise | ConvNeXt-T | 63.6% | 61.3% | 56.4% | 48.8% | 35.7% | 18.5% | 44.1% |
| gaussian_noise | Swin-T | 64.5% | 61.2% | 57.4% | 50.3% | 38.3% | 20.2% | 45.5% |
| gaussian_noise | ViT-B/16 | 62.8% | 61.8% | 59.1% | 54.6% | 45.5% | 32.7% | 50.7% |
| gaussian_blur | ResNet-50 | 65.6% | 63.6% | 55.1% | 43.0% | 31.1% | 14.3% | 41.4% |
| gaussian_blur | ConvNeXt-T | 63.6% | 60.1% | 53.2% | 41.1% | 28.8% | 13.9% | 39.4% |
| gaussian_blur | Swin-T | 64.5% | 56.3% | 44.7% | 32.7% | 20.7% | 11.3% | 33.1% |
| gaussian_blur | ViT-B/16 | 62.8% | 58.3% | 54.1% | 47.8% | 39.7% | 25.6% | 45.1% |
| contrast | ResNet-50 | 65.6% | 64.3% | 63.8% | 63.0% | 60.1% | 56.0% | 61.4% |
| contrast | ConvNeXt-T | 63.6% | 63.8% | 62.7% | 59.6% | 47.8% | 29.8% | 52.7% |
| contrast | Swin-T | 64.5% | 63.3% | 62.9% | 61.8% | 58.5% | 49.9% | 59.3% |
| contrast | ViT-B/16 | 62.8% | 62.1% | 61.4% | 59.6% | 48.8% | 24.8% | 51.3% |
| jpeg | ResNet-50 | 65.6% | 52.5% | 51.4% | 48.5% | 42.3% | 37.0% | 46.3% |
| jpeg | ConvNeXt-T | 63.6% | 54.1% | 53.0% | 50.2% | 45.7% | 40.5% | 48.7% |
| jpeg | Swin-T | 64.5% | 51.5% | 48.1% | 45.8% | 39.0% | 31.7% | 43.2% |
| jpeg | ViT-B/16 | 62.8% | 54.2% | 52.5% | 51.8% | 46.9% | 40.0% | 49.1% |
| pixelate | ResNet-50 | 65.6% | 54.5% | 30.4% | 30.1% | 9.7% | 3.3% | 25.6% |
| pixelate | ConvNeXt-T | 63.6% | 52.2% | 43.1% | 32.6% | 16.6% | 5.7% | 30.1% |
| pixelate | Swin-T | 64.5% | 49.7% | 22.3% | 25.4% | 10.0% | 1.1% | 21.7% |
| pixelate | ViT-B/16 | 62.8% | 63.2% | 61.7% | 60.2% | 47.6% | 30.9% | 52.7% |

| model | mean corruption acc | relative to clean |
|---|---|---|
| ResNet-50 | 42.8% | 65.3% |
| ConvNeXt-T | 43.0% | 67.7% |
| Swin-T | 40.6% | 62.9% |
| ViT-B/16 | 49.8% | 79.3% |

## PatchDrop (share of 16x16 patches blacked out), n = 1150

| model | 0% | 10% | 25% | 50% | 75% |
|---|---|---|---|---|---|
| ResNet-50 | 65.6% | 63.6% | 60.5% | 55.0% | 41.2% |
| ConvNeXt-T | 63.6% | 62.5% | 62.1% | 57.7% | 46.9% |
| Swin-T | 64.5% | 64.8% | 63.7% | 61.2% | 53.5% |
| ViT-B/16 | 62.8% | 62.8% | 61.7% | 59.4% | 45.3% |

## Patch shuffle (grid of tiles randomly permuted)

| model | 1x1 | 2x2 | 4x4 | 8x8 | 14x14 |
|---|---|---|---|---|---|
| ResNet-50 | 65.6% | 63.4% | 57.2% | 40.1% | 16.3% |
| ConvNeXt-T | 63.6% | 64.1% | 57.8% | 45.2% | 28.3% |
| Swin-T | 64.5% | 64.3% | 59.0% | 48.7% | 36.1% |
| ViT-B/16 | 62.8% | 60.7% | 56.1% | 39.7% | 27.3% |

# DORNet for LoViF 2026 Real-World All-in-One Image Restoration

This repository contains the inference code, model checkpoint, and factsheet for our LoViF 2026 Real-World All-in-One Image Restoration submission.

## Method

We propose **DORNet**, a **Degradation-Oriented Residual Network with Semantic Verification** built upon the MIRAGE restoration framework. DORNet formulates all-in-one restoration as degradation-oriented residual correction with semantic verification.

The main components are:

- **MIRAGE Core**: the base restoration backbone.
- **DSE-Dyn**: estimates degradation category, severity, and restoration-oriented priors.
- **Spatial Degradation Prior Adapter**: converts image-level degradation priors into spatial feature priors.
- **Adaptive Degradation Expert Correction (ADEC)**: performs degradation-aware residual correction with shared and specialized experts.
- **WaveSkip**: modulates skip connections in the wavelet domain.
- **CSA-ConvDINO** and **Semantic Feature Verifier**: extract content priors and verify residual updates before writing them back.

## Included Checkpoints

Large files are stored with Git LFS.

- Final restoration checkpoint:
  `train_ckpt/dorcnet_lovif2026_best32p34.ckpt`
- Frozen DINOv3 ConvNeXt checkpoint required by the model constructor:
  `pretrained/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth`
- Best submitted result archive:
  `best_submission/testlq_20260706_final256_step3000_correcttask.zip`

The final public CodaBench testing score of this checkpoint was **32.34**.

## Environment

The original environment used Python 3.10 with PyTorch, torchvision, transformers, timm, lpips, OpenCV, PIL, numpy, tqdm, and PyYAML.

Install dependencies:

```bash
pip install -r requirements.txt
pip install -r requirements_long_train.txt
```

## Inference

Expected input format:

- 500 test images named `0001.jpg` to `0500.jpg`.
- The filename task blocks follow the LoViF test format:
  `0001-0100 Blur`, `0101-0200 Lowlight`, `0201-0300 Haze`, `0301-0400 Rain`, `0401-0500 Snow`.

Run inference and build a CodaBench submission zip:

```bash
python scripts/export_codabench_submission.py \
  --config configs/handoff_final256.yaml \
  --checkpoint train_ckpt/dorcnet_lovif2026_best32p34.ckpt \
  --input-dir /path/to/TestLQ \
  --output-dir submission/testlq_final256_best32p34_correcttask \
  --zip-name testlq_final256_best32p34_correcttask.zip \
  --device 0 \
  --dse-eval-size 256 \
  --correct-task-from-filename \
  --description "DORNet final256 best checkpoint"
```

## Training Summary

We used the official LoViF training dataset as the main training data and additionally used external paired restoration datasets, including FoundIR and WeatherBench-related data. Images were organized into LQ/GT paired format under the five degradation categories: blur, haze, rain, snow, and low-light.

The restoration backbone was initialized from a MIRAGE pretrained checkpoint. Training used AdamW, random `256 x 256` crops, batch size 8, random flip/rotation augmentation, and a warmup cosine learning-rate schedule. The complete training process used roughly 300K optimization iterations. The main objective was L1 reconstruction loss with small FFT and SSIM auxiliary losses.

## Factsheet

The LoViF factsheet draft is available at:

```text
docs/factsheet/lovif2026_dorcnet_factsheet.tex
```

## Integrity

File checksums are provided in:

```text
SHA256SUMS.txt
```

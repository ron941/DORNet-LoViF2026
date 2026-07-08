# DORCNet LoViF 2026 Handoff

Date: 2026-07-07

This is a clean handoff package for the current best LoViF 2026 Real-World All-in-One Image Restoration submission.

## Best Checkpoint

- Public CodaBench score: `32.34`
- Checkpoint:
  `train_ckpt/dorcnet_lovif2026_best32p34.ckpt`
- Original source checkpoint:
  `/ssd1/ron/AIOR/DORCNet_V4_clean/train_ckpt/final_testlq_polish_v1/stage_j_from_domainreplay_20260706/last.ckpt`
- Original submission zip:
  `best_submission/testlq_20260706_final256_step3000_correcttask.zip`

## Included Files

- `dorcnet/`, `net/`, `longtrain/`, `utils/`: model and runtime code.
- `scripts/export_codabench_submission.py`: CodaBench export script.
- `configs/handoff_final256.yaml`: minimal inference config.
- `configs/original_final_testlq_polish_v1.yaml`: original final training config for reference.
- `pretrained/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth`: required frozen DINOv3 ConvNeXt weight.
- `train_ckpt/dorcnet_lovif2026_best32p34.ckpt`: only retained model checkpoint.
- `docs/factsheet/lovif2026_dorcnet_factsheet.tex`: draft factsheet.

## Environment

The original environment used Python with PyTorch, torchvision, transformers, timm, lpips, OpenCV, PIL, numpy, tqdm, and PyYAML.

Install from:

```bash
pip install -r requirements.txt
pip install -r requirements_long_train.txt
```

The known working conda environment on the original machine was:

```bash
/home/ron0410530/miniconda3/envs/dorcnet_v4/bin/python
```

## Run Inference / Build Submission

Run from this package root:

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
  --description "DORCNet final256 best checkpoint"
```

Expected input format:

- 500 images named `0001.jpg` to `0500.jpg`.
- CodaBench task blocks are assumed by filename:
  `0001-0100 Blur`, `0101-0200 Lowlight`, `0201-0300 Haze`, `0301-0400 Rain`, `0401-0500 Snow`.

## Method Summary

The model is DORCNet: Degradation-Oriented Routing and Content-Verified Restoration Network.
It is based on MIRAGE and adds:

- Degradation Semantic Estimator (DSE)
- Spatial Degradation Prior Adapter (SDPA)
- Adaptive Degradation Expert Correction (ADEC)
- Wavelet Reliability Skip (WRS)
- DINO Content Prior Encoder (DCPE)
- Semantic-Gated Prior Pyramid (SGPP)
- Content-Verified Residual Gate (CVRG)

Training used official LoViF data plus FoundIR and WeatherBench-related paired restoration data. The main training setup used AdamW, random `256 x 256` crops, batch size 8, warmup cosine learning rate, and roughly 300K total iterations. Main loss was L1 with small FFT and SSIM auxiliary losses.

## Notes

- This package intentionally excludes old experiment checkpoints, logs, large analysis outputs, and intermediate submission folders.
- Only the current best checkpoint is included.
- The DINO weight is included because the model constructor loads the frozen DINO backbone before loading the restoration checkpoint.

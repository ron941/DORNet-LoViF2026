from __future__ import annotations

import importlib
from collections import defaultdict

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def rgb_to_y(image):
    return (
        16.0 / 255.0
        + (65.481 * image[..., 0] + 128.553 * image[..., 1] + 24.966 * image[..., 2])
        / 255.0
    )


class CompetitionEvaluator:
    def __init__(self, config: dict, device: torch.device):
        self.external = None
        module = config.get("official_evaluator_module")
        if module:
            self.external = importlib.import_module(module)
        elif config.get("require_official_evaluator"):
            raise RuntimeError(
                "validation.require_official_evaluator=true but no "
                "official_evaluator_module was configured"
            )
        self.lpips = None
        if config.get("lpips", True):
            import lpips

            self.lpips = lpips.LPIPS(net="alex").to(device).eval()
            self.lpips.requires_grad_(False)

    @torch.no_grad()
    def evaluate(self, restored: torch.Tensor, target: torch.Tensor) -> dict:
        if self.external is not None:
            return self.external.evaluate_pair(restored, target)
        restored = restored.float().clamp(0, 1)
        target = target.float().clamp(0, 1)
        restored_np = restored[0].permute(1, 2, 0).cpu().numpy()
        target_np = target[0].permute(1, 2, 0).cpu().numpy()
        rgb_psnr = peak_signal_noise_ratio(target_np, restored_np, data_range=1.0)
        rgb_ssim = structural_similarity(
            target_np, restored_np, data_range=1.0, channel_axis=2
        )
        restored_y = rgb_to_y(restored_np)
        target_y = rgb_to_y(target_np)
        y_psnr = peak_signal_noise_ratio(target_y, restored_y, data_range=1.0)
        y_ssim = structural_similarity(target_y, restored_y, data_range=1.0)
        lpips_value = 0.0
        if self.lpips is not None:
            lpips_value = float(
                self.lpips(restored * 2 - 1, target * 2 - 1).mean()
            )
        return {
            "psnr_rgb": float(rgb_psnr),
            "ssim_rgb": float(rgb_ssim),
            "psnr_y": float(y_psnr),
            "ssim_y": float(y_ssim),
            "lpips": lpips_value,
            "official_score": float(y_psnr + 10 * y_ssim - 5 * lpips_value),
            "metric_backend": "external" if self.external else "internal_reference",
        }


def aggregate_metrics(values: list[tuple[str, dict]]) -> dict:
    by_task = defaultdict(list)
    for task, metrics in values:
        by_task[task].append(metrics)

    def mean(records, key):
        return float(np.mean([record[key] for record in records]))

    all_records = [metrics for _, metrics in values]
    keys = ("psnr_rgb", "ssim_rgb", "psnr_y", "ssim_y", "lpips", "official_score")
    result = {"overall": {key: mean(all_records, key) for key in keys}}
    result["per_task"] = {
        task: {key: mean(records, key) for key in keys}
        for task, records in sorted(by_task.items())
    }
    result["count"] = len(values)
    result["metric_backend"] = (
        all_records[0]["metric_backend"] if all_records else "none"
    )
    return result

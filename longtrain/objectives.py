from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class ContentPredictor(nn.Module):
    def __init__(self, dimensions=(60, 60, 120, 240)):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, dim, 1),
                    nn.GELU(),
                    nn.Conv2d(dim, dim, 1),
                )
                for dim in dimensions
            ]
        )

    def forward(self, features):
        return tuple(layer(feature) for layer, feature in zip(self.layers, features))


class CSATeacher(nn.Module):
    def __init__(self, content_prior):
        super().__init__()
        self.adapter3 = copy.deepcopy(content_prior.adapter3)
        self.adapter4 = copy.deepcopy(content_prior.adapter4)
        self.fpn = copy.deepcopy(content_prior.fpn)
        self.requires_grad_(False)
        self.eval()

    def forward(self, raw_features):
        c1, c2, c3, c4 = raw_features
        calibrated = c1, c2, self.adapter3(c3), self.adapter4(c4)
        return self.fpn(calibrated)

    @torch.no_grad()
    def update(self, content_prior, decay):
        student = {
            f"adapter3.{key}": value
            for key, value in content_prior.adapter3.state_dict().items()
        }
        student.update(
            {
                f"adapter4.{key}": value
                for key, value in content_prior.adapter4.state_dict().items()
            }
        )
        student.update(
            {f"fpn.{key}": value for key, value in content_prior.fpn.state_dict().items()}
        )
        teacher = self.state_dict()
        for key, value in teacher.items():
            source = student[key].to(value.device, dtype=value.dtype)
            if value.is_floating_point():
                value.lerp_(source, 1.0 - decay)
            else:
                value.copy_(source)


def cosine_feature_loss(student, teacher):
    student = F.normalize(student.float().flatten(2), dim=1, eps=1e-6)
    teacher = F.normalize(teacher.float().flatten(2), dim=1, eps=1e-6)
    return 1.0 - (student * teacher).sum(dim=1).mean()


def variance_regularization(features, target_std=0.1):
    losses = []
    for feature in features:
        std = feature.float().flatten(2).std(dim=(0, 2), unbiased=False)
        losses.append(F.relu(target_std - std).mean())
    return torch.stack(losses).mean()


def csa_content_loss(content_prior, predictor, teacher, lq, gt):
    lq_raw = content_prior.extract_raw(lq)
    with torch.no_grad():
        gt_raw = content_prior.extract_raw(gt)
        teacher_features = teacher(gt_raw)
    lq_calibrated = content_prior.calibrate(lq_raw)
    student_features = content_prior.fpn(lq_calibrated)
    predicted = predictor(student_features)

    content = lq.new_tensor(0.0, dtype=torch.float32)
    for student, prediction, target in zip(
        student_features, predicted, teacher_features
    ):
        content = content + cosine_feature_loss(prediction, target)
        content = content + 0.1 * F.smooth_l1_loss(
            student.float(), target.float()
        )
    adapter = (
        cosine_feature_loss(lq_calibrated[2], gt_raw[2])
        + F.smooth_l1_loss(lq_calibrated[2].float(), gt_raw[2].float())
        + cosine_feature_loss(lq_calibrated[3], gt_raw[3])
        + F.smooth_l1_loss(lq_calibrated[3].float(), gt_raw[3].float())
    )
    variance = variance_regularization(student_features)
    total = content + 0.25 * adapter + 0.05 * variance
    return total, {
        "content": content.detach(),
        "adapter": adapter.detach(),
        "variance": variance.detach(),
    }


class LPIPSLoss(nn.Module):
    def __init__(self):
        super().__init__()
        import lpips

        self.metric = lpips.LPIPS(net="alex")
        self.metric.requires_grad_(False)
        self.metric.eval()

    def train(self, mode=True):
        super().train(False)
        self.metric.eval()
        return self

    def forward(self, restored, target):
        return self.metric(
            restored.float().clamp(0, 1) * 2 - 1,
            target.float().clamp(0, 1) * 2 - 1,
        ).mean()


class SSIMLoss(nn.Module):
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        coords = torch.arange(window_size, dtype=torch.float32)
        coords = coords - (window_size - 1) / 2
        kernel_1d = torch.exp(-(coords**2) / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        self.register_buffer("window", kernel_2d[None, None], persistent=False)
        self.window_size = int(window_size)

    def _filter(self, value):
        channels = value.shape[1]
        window = self.window.to(device=value.device, dtype=value.dtype)
        window = window.expand(channels, 1, self.window_size, self.window_size)
        pad = self.window_size // 2
        value = F.pad(value, (pad, pad, pad, pad), mode="reflect")
        return F.conv2d(
            value,
            window,
            groups=channels,
        )

    def forward(self, restored, target):
        restored = restored.float().clamp(0, 1)
        target = target.float().clamp(0, 1)
        mu_x = self._filter(restored)
        mu_y = self._filter(target)
        mu_x2 = mu_x.pow(2)
        mu_y2 = mu_y.pow(2)
        mu_xy = mu_x * mu_y
        sigma_x = (self._filter(restored * restored) - mu_x2).clamp_min(0.0)
        sigma_y = (self._filter(target * target) - mu_y2).clamp_min(0.0)
        sigma_xy = self._filter(restored * target) - mu_xy
        c1 = 0.01**2
        c2 = 0.03**2
        numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
        denominator = (mu_x2 + mu_y2 + c1) * (sigma_x + sigma_y + c2)
        ssim = numerator / denominator.clamp_min(1e-6)
        ssim = torch.nan_to_num(ssim, nan=0.0, posinf=1.0, neginf=-1.0)
        ssim = ssim.clamp(-1.0, 1.0)
        return (1.0 - ssim.mean()).clamp_min(0.0)

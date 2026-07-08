"""MA-DORC V4 with a calibrated ConvDINO semantic verifier.

The degradation prior and content prior have deliberately separate roles:

* DSE-Dyn controls ADEC routing strength and WaveSkip reliability.
* frozen CSA-ConvDINO features describe content that should be preserved.
* a semantic-gated FPN exposes one content prior per ADEC stage.
* feature-level differential verification decides whether to keep the raw
  ADEC residual or its context-aggregated counterpart.

DINO features never become the restoration residual themselves.
"""

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from net.mirage_small import WITH_BIAS, LayerNorm
from net.rcfnet_ma_dorc_small import ADECExpert, PriorTokenSpatializer
from net.rcfnet_ma_dorc_v2_small import (
    DEGRADATION_NAMES,
    MIRAGECoreBlockV2,
    RCFNetMADORCV2,
    _crop_like,
    _pad_to_even,
)


DINOV3_DEFAULT_MODEL = "facebook/dinov3-convnext-small-pretrain-lvd1689m"
DINOV3_MEAN = (0.485, 0.456, 0.406)
DINOV3_STD = (0.229, 0.224, 0.225)


def _group_count(channels):
    for groups in (32, 16, 8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


def _official_convnext_spec(path):
    filename = os.path.basename(path).lower()
    specs = {
        "tiny": ([3, 3, 9, 3], [96, 192, 384, 768]),
        "small": ([3, 3, 27, 3], [96, 192, 384, 768]),
        "base": ([3, 3, 27, 3], [128, 256, 512, 1024]),
        "large": ([3, 3, 27, 3], [192, 384, 768, 1536]),
    }
    for variant, spec in specs.items():
        if f"convnext_{variant}" in filename:
            return spec
    raise ValueError(f"Cannot infer DINOv3 ConvNeXt size from checkpoint name: {path}")


def _convert_official_convnext_state(state):
    """Map official DINOv3 ConvNeXt keys to Transformers backbone keys."""
    converted = {}
    block_names = {
        "dwconv": "depthwise_conv",
        "norm": "layer_norm",
        "pwconv1": "pointwise_conv1",
        "pwconv2": "pointwise_conv2",
        "gamma": "gamma",
    }
    for key, value in state.items():
        parts = key.split(".")
        if parts[0] == "downsample_layers":
            stage, layer = parts[1], parts[2]
            suffix = ".".join(parts[3:])
            converted[f"model.stages.{stage}.downsample_layers.{layer}.{suffix}"] = value
        elif parts[0] == "stages":
            stage, block, name = parts[1], parts[2], parts[3]
            if name not in block_names:
                continue
            suffix = ".".join(parts[4:])
            target = f"model.stages.{stage}.layers.{block}.{block_names[name]}"
            if suffix:
                target += f".{suffix}"
            converted[target] = value
        # Official checkpoints contain classification/final normalization
        # aliases that are not part of the multi-scale HF backbone.
    return converted


class ConvNeXtResidualAdapter(nn.Module):
    """Spatial residual adapter used to calibrate C3/C4 content features."""

    def __init__(self, dim, expansion=2):
        super().__init__()
        hidden = dim * expansion
        self.dwconv = nn.Conv2d(dim, dim, 7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.expand = nn.Conv2d(dim, hidden, 1)
        self.reduce = nn.Conv2d(hidden, dim, 1)
        nn.init.zeros_(self.reduce.weight)
        nn.init.zeros_(self.reduce.bias)

    def forward(self, x):
        return x + self.reduce(F.gelu(self.expand(self.norm(self.dwconv(x)))))


class SemanticGatedFPN(nn.Module):
    """Top-down semantic pyramid with agreement-gated lateral features."""

    def __init__(
        self,
        in_dims=(96, 192, 384, 768),
        fpn_dim=128,
        out_dims=(60, 60, 120, 240),
    ):
        super().__init__()
        self.lateral = nn.ModuleList(
            [nn.Conv2d(in_dim, fpn_dim, 1) for in_dim in in_dims]
        )
        self.gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_dim * 3, fpn_dim, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(fpn_dim, 1, 1),
                )
                for _ in range(3)
            ]
        )
        self.refine = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, groups=fpn_dim),
                    nn.GELU(),
                    nn.Conv2d(fpn_dim, fpn_dim, 1),
                )
                for _ in range(4)
            ]
        )
        self.outputs = nn.ModuleList(
            [nn.Conv2d(fpn_dim, out_dim, 1) for out_dim in out_dims]
        )

        # Start from an equal local/top-down blend. The gate remains fully
        # trainable and can reject corrupted shallow features after training.
        for gate in self.gates:
            nn.init.zeros_(gate[-1].weight)
            nn.init.zeros_(gate[-1].bias)

        self.last_lateral_gates = None

    def forward(self, features):
        laterals = [proj(feature) for proj, feature in zip(self.lateral, features)]
        pyramid = [None] * 4
        pyramid[3] = self.refine[3](laterals[3])
        gate_stats = []
        for level in (2, 1, 0):
            top_down = F.interpolate(
                pyramid[level + 1],
                size=laterals[level].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            gate = torch.sigmoid(
                self.gates[level](
                    torch.cat(
                        [laterals[level], top_down, (laterals[level] - top_down).abs()],
                        dim=1,
                    )
                )
            )
            pyramid[level] = self.refine[level](top_down + gate * laterals[level])
            gate_stats.append(gate.detach().mean(dim=(2, 3)))

        self.last_lateral_gates = tuple(reversed(gate_stats))
        return tuple(output(feature) for output, feature in zip(self.outputs, pyramid))


class ConvDINOContentPrior(nn.Module):
    """Frozen DINOv3 ConvNeXt backbone, C3/C4 CSA, and trainable semantic FPN."""

    def __init__(
        self,
        model_name=DINOV3_DEFAULT_MODEL,
        out_dims=(60, 60, 120, 240),
        pretrained=True,
        local_files_only=False,
        fpn_dim=128,
    ):
        super().__init__()
        try:
            from transformers.models.dinov3_convnext.configuration_dinov3_convnext import (
                DINOv3ConvNextConfig,
            )
            from transformers.models.dinov3_convnext.modeling_dinov3_convnext import (
                DINOv3ConvNextBackbone,
            )
        except ImportError as exc:
            raise ImportError(
                "MA-DORC V4 requires a Transformers release with DINOv3 ConvNeXt support."
            ) from exc

        model_name = os.environ.get("DINOV3_MODEL", model_name)
        out_features = ["stage1", "stage2", "stage3", "stage4"]
        if pretrained and os.path.isfile(model_name):
            depths, hidden_sizes = _official_convnext_spec(model_name)
            config = DINOv3ConvNextConfig(
                depths=depths,
                hidden_sizes=hidden_sizes,
                out_features=out_features,
            )
            self.backbone = DINOv3ConvNextBackbone(config)
            try:
                state = torch.load(model_name, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(model_name, map_location="cpu")
            state = state.get("state_dict", state)
            converted = _convert_official_convnext_state(state)
            missing, unexpected = self.backbone.load_state_dict(converted, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"Official DINOv3 checkpoint conversion failed: missing={missing[:8]}, "
                    f"unexpected={unexpected[:8]}"
                )
        elif pretrained:
            try:
                config = DINOv3ConvNextConfig.from_pretrained(
                    model_name,
                    local_files_only=local_files_only,
                )
                config.out_features = out_features
                config.out_indices = [1, 2, 3, 4]
                self.backbone = DINOv3ConvNextBackbone.from_pretrained(
                    model_name,
                    config=config,
                    local_files_only=local_files_only,
                )
            except OSError as exc:
                raise RuntimeError(
                    "Unable to load gated DINOv3 weights. Request access to "
                    f"'{model_name}', authenticate with Hugging Face, or pass a local "
                    "save_pretrained directory. Use pretrained=False only for tests."
                ) from exc
        else:
            config = DINOv3ConvNextConfig(
                depths=[3, 3, 27, 3],
                hidden_sizes=[96, 192, 384, 768],
                out_features=out_features,
            )
            self.backbone = DINOv3ConvNextBackbone(config)

        in_dims = tuple(self.backbone.config.hidden_sizes)
        self.adapter3 = ConvNeXtResidualAdapter(in_dims[2])
        self.adapter4 = ConvNeXtResidualAdapter(in_dims[3])
        self.fpn = SemanticGatedFPN(in_dims, fpn_dim=fpn_dim, out_dims=out_dims)
        self.register_buffer(
            "image_mean", torch.tensor(DINOV3_MEAN).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "image_std", torch.tensor(DINOV3_STD).view(1, 3, 1, 1), persistent=False
        )
        self.freeze_backbone()
        self.csa_frozen = False

    def freeze_backbone(self):
        self.backbone.requires_grad_(False)
        self.backbone.eval()

    def freeze_csa(self):
        self.adapter3.requires_grad_(False)
        self.adapter4.requires_grad_(False)
        self.adapter3.eval()
        self.adapter4.eval()
        self.csa_frozen = True

    def csa_parameters(self):
        return list(self.adapter3.parameters()) + list(self.adapter4.parameters())

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        if self.csa_frozen:
            self.adapter3.eval()
            self.adapter4.eval()
        return self

    def _normalize(self, image):
        return (image - self.image_mean) / self.image_std

    def extract_raw(self, image):
        # The foundation backbone never receives restoration gradients.
        with torch.no_grad():
            output = self.backbone(self._normalize(image))
        return tuple(output.feature_maps)

    def calibrate(self, features):
        c1, c2, c3, c4 = features
        return c1, c2, self.adapter3(c3), self.adapter4(c4)

    def forward(self, image, return_calibrated=False):
        calibrated = self.calibrate(self.extract_raw(image))
        pyramid = self.fpn(calibrated)
        if return_calibrated:
            return pyramid, calibrated
        return pyramid

    def load_csa(self, path):
        checkpoint = torch.load(path, map_location="cpu")
        state = checkpoint.get("csa_state_dict", checkpoint.get("state_dict", checkpoint))
        cleaned = {}
        for key, value in state.items():
            for prefix in ("content_prior.", "net.content_prior.", "model.content_prior."):
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    break
            if key.startswith("adapter3.") or key.startswith("adapter4."):
                cleaned[key] = value
        missing, unexpected = self.load_state_dict(cleaned, strict=False)
        relevant_missing = [
            key for key in missing if key.startswith("adapter3.") or key.startswith("adapter4.")
        ]
        if relevant_missing or unexpected:
            raise RuntimeError(
                f"CSA checkpoint mismatch: missing={relevant_missing}, unexpected={unexpected}"
            )


class WindowSemanticFeatureVerifier(nn.Module):
    """Dual cross-attention followed by a spatial feature-difference gate."""

    def __init__(self, dim, window_size=8, verifier_dim=None, gate_init=-4.0):
        super().__init__()
        verifier_dim = verifier_dim or max(dim // 4, 16)
        gate_dim = max(dim // 8, 16)
        self.window_size = window_size
        self.verifier_dim = verifier_dim
        self.q = nn.Conv2d(dim, verifier_dim, 1, bias=False)
        self.k_repair = nn.Conv2d(dim, verifier_dim, 1, bias=False)
        self.v_repair = nn.Conv2d(dim, dim, 1, bias=False)
        self.k_content = nn.Conv2d(dim, verifier_dim, 1, bias=False)
        self.v_content = nn.Conv2d(dim, dim, 1, bias=False)
        self.phi_repair = nn.Conv2d(dim, gate_dim, 1, bias=False)
        self.phi_content = nn.Conv2d(dim, gate_dim, 1, bias=False)
        self.gate_x = nn.Conv2d(dim, gate_dim, 1, bias=False)
        self.gate_residual = nn.Conv2d(dim, gate_dim, 1, bias=False)
        gate_channels = gate_dim * 5 + 2
        self.gate = nn.Sequential(
            nn.Conv2d(gate_channels, gate_dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(gate_dim, 1, 1),
        )
        # Q/K are cosine-normalized, so use a learnable logit scale instead
        # of dividing the already bounded logits by sqrt(d).
        self.logit_scale_repair = nn.Parameter(torch.tensor(math.log(10.0)))
        self.logit_scale_content = nn.Parameter(torch.tensor(math.log(10.0)))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, gate_init)

        self.last_gate = None
        self.last_entropy = None
        self.last_conflict = None

    def _pad(self, tensor):
        height, width = tensor.shape[-2:]
        pad_h = (self.window_size - height % self.window_size) % self.window_size
        pad_w = (self.window_size - width % self.window_size) % self.window_size
        return F.pad(tensor, (0, pad_w, 0, pad_h), mode="replicate"), (height, width)

    def _to_windows(self, tensor):
        batch, channels, height, width = tensor.shape
        size = self.window_size
        tensor = tensor.view(batch, channels, height // size, size, width // size, size)
        return tensor.permute(0, 2, 4, 3, 5, 1).reshape(-1, size * size, channels)

    def _from_windows(self, windows, batch, height, width):
        size = self.window_size
        channels = windows.shape[-1]
        tensor = windows.view(batch, height // size, width // size, size, size, channels)
        return tensor.permute(0, 5, 1, 3, 2, 4).reshape(batch, channels, height, width)

    def _attention(self, query, key, value, logit_scale):
        query = F.normalize(query.float(), dim=-1, eps=1e-6)
        key = F.normalize(key.float(), dim=-1, eps=1e-6)
        scale = logit_scale.float().clamp(
            min=math.log(0.01),
            max=math.log(100.0),
        ).exp()
        attention = torch.softmax(
            torch.matmul(query, key.transpose(-2, -1)) * scale,
            dim=-1,
        )
        output = torch.matmul(attention, value.float()).to(value.dtype)
        return output, attention

    @staticmethod
    def _channel_norm(tensor):
        dtype = tensor.dtype
        tensor = tensor.float()
        mean = tensor.mean(dim=1, keepdim=True)
        centered = tensor - mean
        variance = centered.square().mean(dim=1, keepdim=True)
        return (centered * torch.rsqrt(variance + 1e-6)).to(dtype)

    @staticmethod
    def _residual_bound(candidate, reference):
        dtype = candidate.dtype
        candidate = candidate.float()
        reference = reference.float()
        scale = torch.sqrt(
            reference.square().mean(dim=(1, 2, 3), keepdim=True) + 1e-6
        )
        bounded = scale * torch.tanh(candidate / scale.clamp_min(1e-3))
        return bounded.to(dtype)

    def forward(self, x, residual, content, p_map):
        content = F.interpolate(content, size=x.shape[-2:], mode="bilinear", align_corners=False)
        x_pad, original_size = self._pad(x)
        residual_pad, _ = self._pad(residual)
        content_pad, _ = self._pad(content)
        p_map_pad, _ = self._pad(p_map.mean(dim=1, keepdim=True))
        batch, _, height, width = x_pad.shape

        query = self._to_windows(self.q(x_pad))
        repair, attention_repair = self._attention(
            query,
            self._to_windows(self.k_repair(residual_pad)),
            self._to_windows(self.v_repair(residual_pad)),
            self.logit_scale_repair,
        )
        semantic, attention_content = self._attention(
            query,
            self._to_windows(self.k_content(content_pad)),
            self._to_windows(self.v_content(content_pad)),
            self.logit_scale_content,
        )
        repair = self._from_windows(repair, batch, height, width)
        semantic = self._from_windows(semantic, batch, height, width)

        projected_repair = self._channel_norm(self.phi_repair(repair))
        projected_content = self._channel_norm(self.phi_content(semantic))
        difference = projected_repair - projected_content
        conflict = difference.float().square().mean(dim=1, keepdim=True).sqrt()
        conflict = conflict.to(difference.dtype)

        eps = torch.finfo(attention_content.dtype).eps
        probabilities = attention_content.clamp_min(eps)
        entropy = -(probabilities * probabilities.log()).sum(-1)
        entropy = entropy / math.log(attention_content.shape[-1])
        entropy = self._from_windows(
            entropy.unsqueeze(-1), batch, height, width
        ).to(x_pad.dtype)

        gate_input = torch.cat(
            [
                self.gate_x(x_pad),
                self.gate_residual(residual_pad),
                projected_repair,
                projected_content,
                difference,
                entropy,
                p_map_pad,
            ],
            dim=1,
        )
        gate = torch.sigmoid(self.gate(gate_input))
        bounded_residual = self._residual_bound(residual_pad, x_pad)
        bounded_repair = self._residual_bound(repair, x_pad)
        safe_residual = bounded_residual + gate * (
            bounded_repair - bounded_residual
        )

        out_h, out_w = original_size
        self.last_gate = gate[:, :, :out_h, :out_w].detach()
        self.last_entropy = entropy[:, :, :out_h, :out_w].detach()
        self.last_conflict = conflict[:, :, :out_h, :out_w].detach()
        return safe_residual[:, :, :out_h, :out_w]


class ADECResidualV4(nn.Module):
    """Feature-routed same-RF ADEC with CSA-ConvDINO verification."""

    def __init__(
        self,
        dim,
        dse_dim=128,
        num_degradations=5,
        num_experts=4,
        top_k=2,
        bias=False,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.prior = PriorTokenSpatializer(dim, dse_dim, num_degradations)
        p_dim = self.prior.token_dim
        self.feature_norm = LayerNorm(dim, WITH_BIAS)
        self.summary = nn.Sequential(
            nn.Linear(dim, max(dim, 64)), nn.GELU(), nn.Linear(max(dim, 64), dim)
        )
        router_in = dim + p_dim + 1 + dim
        self.router = nn.Sequential(
            nn.Conv2d(router_in, max(dim, 32), 1),
            nn.GELU(),
            nn.Conv2d(max(dim, 32), self.num_experts, 1),
        )
        self.shared = ADECExpert(dim, bias=bias)
        self.experts = nn.ModuleList(
            [ADECExpert(dim, bias=bias) for _ in range(self.num_experts)]
        )
        self.eta_head = nn.Sequential(
            nn.LayerNorm(dse_dim + 1),
            nn.Linear(dse_dim + 1, max(dse_dim // 2, 32)),
            nn.GELU(),
            nn.Linear(max(dse_dim // 2, 32), 1),
        )
        self.tau_head = nn.Sequential(
            nn.LayerNorm(dse_dim + 1),
            nn.Linear(dse_dim + 1, max(dse_dim // 2, 32)),
            nn.GELU(),
            nn.Linear(max(dse_dim // 2, 32), 1),
        )
        budget_in = dim + p_dim + 1
        self.spatial_budget = nn.Sequential(
            nn.Conv2d(budget_in, max(dim // 2, 16), 1),
            nn.GELU(),
            nn.Conv2d(max(dim // 2, 16), 1, 1),
        )
        self.verifier = WindowSemanticFeatureVerifier(dim)
        self.channel_feedback = nn.Sequential(
            nn.Linear(dim, max(dim, 64)), nn.GELU(), nn.Linear(max(dim, 64), dim)
        )
        self.max_eta = 0.1
        self.max_feedback = 0.05
        initial_feedback = 1e-3
        self.feedback_logit = nn.Parameter(
            torch.log(torch.tensor(initial_feedback / (self.max_feedback - initial_feedback)))
        )

        nn.init.normal_(self.router[-1].weight, std=1e-3)
        nn.init.zeros_(self.router[-1].bias)
        nn.init.zeros_(self.eta_head[-1].weight)
        nn.init.constant_(self.eta_head[-1].bias, -3.0)
        nn.init.zeros_(self.tau_head[-1].weight)
        nn.init.zeros_(self.tau_head[-1].bias)
        nn.init.zeros_(self.spatial_budget[-1].weight)
        nn.init.zeros_(self.spatial_budget[-1].bias)
        nn.init.zeros_(self.channel_feedback[-1].weight)
        nn.init.zeros_(self.channel_feedback[-1].bias)

    @staticmethod
    def _high_pass(x):
        return x - F.avg_pool2d(x, 3, stride=1, padding=1)

    def _control(self, priors):
        control = torch.cat([priors["r_dyn"], priors["severity"]], dim=1)
        eta_logits = self.eta_head(control).float().clamp(-20.0, 20.0)
        tau_logits = self.tau_head(control).float().clamp(-20.0, 20.0)
        eta = self.max_eta * torch.sigmoid(eta_logits)
        tau = 1.0 + 0.5 * torch.tanh(tau_logits)
        return eta, tau.clamp(0.25, 2.0)

    def forward(self, x, priors, content):
        _, _, height, width = x.shape
        p_map = self.prior(x, priors)
        x_ln = self.feature_norm(x)
        summary_input = F.adaptive_avg_pool2d(x_ln, 1).flatten(1)
        summary = self.summary(summary_input)
        summary = summary[:, :, None, None].expand(-1, -1, height, width)
        hf = self._high_pass(x_ln).abs().mean(dim=1, keepdim=True)

        logits = self.router(torch.cat([x_ln, p_map, hf, summary], dim=1))
        eta_global, tau = self._control(priors)
        scores = torch.softmax(
            logits.float() / tau[:, :, None, None],
            dim=1,
        ).to(logits.dtype)
        _, indices = scores.topk(min(self.top_k, self.num_experts), dim=1)
        mask = torch.zeros_like(scores).scatter_(1, indices, 1.0)
        weights = scores * mask
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)

        residual = self.shared(x)
        for expert_idx, expert in enumerate(self.experts):
            residual = residual + weights[:, expert_idx:expert_idx + 1] * expert(x)

        budget_logits = self.spatial_budget(
            torch.cat([x_ln, p_map, hf], dim=1)
        ).float()
        budget_logits = budget_logits - budget_logits.mean(dim=(2, 3), keepdim=True)
        budget_delta = torch.tanh(budget_logits)
        budget_delta = budget_delta - budget_delta.mean(dim=(2, 3), keepdim=True)
        budget_delta = budget_delta / budget_delta.abs().amax(
            dim=(2, 3), keepdim=True
        ).clamp_min(1.0)
        budget = (1.0 + 0.5 * budget_delta).to(x.dtype)
        eta_map = (
            eta_global[:, :, None, None] * budget.float()
        ).to(x.dtype)

        safe_residual = self.verifier(x, residual, content, p_map)
        feedback = self.channel_feedback(F.adaptive_avg_pool2d(safe_residual, 1).flatten(1))
        feedback = torch.tanh(feedback.float()).to(x.dtype)[:, :, None, None]
        eps = (
            self.max_feedback * torch.sigmoid(self.feedback_logit.float())
        ).to(x.dtype)

        self.last_expert_weights = weights.detach().mean(dim=(2, 3))
        self.last_adec_eta = eta_global.detach()
        self.last_spatial_budget = budget.detach()
        self.last_eta_map = eta_map.detach()
        self.last_semantic_gate = self.verifier.last_gate
        self.last_semantic_entropy = self.verifier.last_entropy
        self.last_semantic_conflict = self.verifier.last_conflict
        return x + eta_map * safe_residual + eps * feedback * x


class MIRAGEADECBlockV4(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_expansion_factor,
        bias,
        layer_norm_type,
        dse_dim=128,
        num_degradations=5,
    ):
        super().__init__()
        self.core = MIRAGECoreBlockV2(
            dim, num_heads, ffn_expansion_factor, bias, layer_norm_type
        )
        self.adec = ADECResidualV4(
            dim, dse_dim=dse_dim, num_degradations=num_degradations, bias=bias
        )

    def forward(self, x, priors, content):
        return self.adec(self.core(x), priors, content)


class RCFNetMADORCV4(RCFNetMADORCV2):
    def __init__(
        self,
        *args,
        dino_model=DINOV3_DEFAULT_MODEL,
        dino_pretrained=True,
        dino_local_files_only=False,
        csa_pretrained=None,
        freeze_csa=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        dim = kwargs.get("dim", 30)
        self.content_prior = ConvDINOContentPrior(
            model_name=dino_model,
            out_dims=(dim * 2, dim * 2, dim * 4, dim * 8),
            pretrained=dino_pretrained,
            local_files_only=dino_local_files_only,
        )
        if csa_pretrained:
            self.content_prior.load_csa(csa_pretrained)
        if freeze_csa:
            if not csa_pretrained and dino_pretrained:
                raise ValueError("freeze_csa=True requires a calibrated CSA checkpoint")
            self.content_prior.freeze_csa()

    @staticmethod
    def _make_adec_blocks(
        dim, heads, num_blocks, expansion, bias, norm_type, dse_dim, num_degradations
    ):
        return nn.ModuleList(
            [
                MIRAGEADECBlockV4(
                    dim,
                    heads,
                    expansion,
                    bias,
                    norm_type,
                    dse_dim=dse_dim,
                    num_degradations=num_degradations,
                )
                for _ in range(num_blocks)
            ]
        )

    @staticmethod
    def _run_adec_blocks(blocks, x, priors, content):
        content = F.interpolate(content, size=x.shape[-2:], mode="bilinear", align_corners=False)
        for block in blocks:
            x = block(x, priors, content)
        return x

    def _dse_input(self, inp_img):
        size = int(getattr(self, "dse_eval_size", 0) or 0)
        if size > 0 and inp_img.shape[-2:] != (size, size):
            return F.interpolate(
                inp_img,
                size=(size, size),
                mode="bicubic",
                align_corners=False,
            )
        return inp_img

    def forward(self, inp_img, return_priors=False):
        priors = self.dse(self._dse_input(inp_img))
        p1, p2, p3, p4 = self.content_prior(inp_img)
        enc1 = self._run_core_blocks(self.encoder_level1, self.patch_embed(inp_img))
        enc2 = self._run_core_blocks(self.encoder_level2, self.down1_2(_pad_to_even(enc1)[0]))
        enc3 = self._run_core_blocks(self.encoder_level3, self.down2_3(_pad_to_even(enc2)[0]))
        latent = self._run_adec_blocks(
            self.latent, self.down3_4(_pad_to_even(enc3)[0]), priors, p4
        )
        latent = self.reduce_dim_level3(latent)

        dec3 = self.up4_3(latent)
        skip3 = self.waveskip_level3(enc3, priors)
        dec3 = self.reduce_chan_level3(torch.cat([_crop_like(dec3, skip3), skip3], dim=1))
        dec3 = self._run_adec_blocks(self.decoder_level3, dec3, priors, p3)

        dec2 = self.up3_2(dec3)
        skip2 = self.waveskip_level2(enc2, priors)
        dec2 = self.reduce_chan_level2(torch.cat([_crop_like(dec2, skip2), skip2], dim=1))
        dec2 = self._run_adec_blocks(self.decoder_level2, dec2, priors, p2)

        dec1 = self.up2_1(dec2)
        skip1 = self.waveskip_level1(enc1, priors)
        dec1 = torch.cat([_crop_like(dec1, skip1), skip1], dim=1)
        dec1 = self._run_adec_blocks(self.decoder_level1, dec1, priors, p1)
        dec1 = self._run_core_blocks(self.refinement, dec1)
        restored = _crop_like(self.output(dec1), inp_img) + inp_img
        if return_priors:
            priors = dict(priors)
            priors["content_pyramid"] = (p1, p2, p3, p4)
            return restored, priors
        return restored


RCFNet = RCFNetMADORCV4
MIRAGE = RCFNetMADORCV4

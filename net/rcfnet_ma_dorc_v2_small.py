"""MA-DORC V2: stable MIRAGE core with degradation-policy ADEC.

V2 removes the zero-sum branch router introduced by MA-DORC V1. The MIRAGE
core returns to the original non-competitive mutual fusion, while Stage1 DSE
conditioning is concentrated inside ADEC:

    feature evidence + spatialized prior + explicit task policy -> experts
    global residual budget * pixel-wise budget                  -> write-back

WaveSkip remains feature-driven except for DSE-predicted HF reliability.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from net.mirage_small import (
    WITH_BIAS,
    Downsample,
    FeedForward,
    GatedCNNBlock,
    LayerNorm,
    OverlapPatchEmbed,
    Upsample,
)
from net.rcfnet_dorc_small import (
    DegradationSemanticExtractor,
    _crop_like,
    _pad_to_even,
)
from net.rcfnet_ma_dorc_small import (
    ADECExpert,
    PriorTokenSpatializer,
    WeightOnlyWaveSkipBlock,
    WindowDifferentialCrossAttentionVerification,
)


DEGRADATION_NAMES = ("Blur", "Haze", "Lowlight", "Rain", "Snow")


class MIRAGECoreAttentionV2(nn.Module):
    """Original MIRAGE three-way decomposition and mutual fusion.

    Every branch remains active. There is no softmax competition and no DSE
    condition in the core restoration basis.
    """

    def __init__(self, dim, num_heads, bias):
        super().__init__()
        if dim % 3 != 0:
            raise ValueError(f"MA-DORC V2 requires dim divisible by 3, got {dim}")

        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.dim_global = dim // 3
        self.dim_local = dim // 3
        self.dim_stat = dim // 3

        self.qkv = nn.Conv2d(self.dim_global, self.dim_global * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            self.dim_global * 3,
            self.dim_global * 3,
            3,
            padding=1,
            groups=self.dim_global * 3,
            bias=bias,
        )
        self.local = GatedCNNBlock(self.dim_local, kernel_size=3, drop_path=0.1)
        self.stat_mlp = nn.Sequential(
            nn.Conv1d(self.dim_stat, self.dim_stat * 2, 1, bias=bias),
            nn.GELU(),
            nn.Conv1d(self.dim_stat * 2, self.dim_stat, 1, bias=bias),
        )
        self.alpha_global = nn.Parameter(torch.ones(1))
        self.alpha_local = nn.Parameter(torch.ones(1))
        self.alpha_stat = nn.Parameter(torch.ones(1))
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

    def _global_branch(self, x, h, w):
        q, k, v = self.qkv_dwconv(self.qkv(x)).chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q.float(), dim=-1, eps=1e-6)
        k = F.normalize(k.float(), dim=-1, eps=1e-6)
        temperature = self.temperature.float().clamp(0.01, 100.0)
        attn = torch.softmax(
            (q @ k.transpose(-2, -1)) * temperature,
            dim=-1,
        )
        out = (attn @ v.float()).to(v.dtype)
        return rearrange(
            out,
            "b head c (h w) -> b (head c) h w",
            head=self.num_heads,
            h=h,
            w=w,
        )

    def forward(self, x):
        b, _, h, w = x.shape
        x_global, x_local, x_stat = torch.split(
            x, [self.dim_global, self.dim_local, self.dim_stat], dim=1
        )
        out_global = self._global_branch(x_global, h, w)
        out_local = self.local(x_local)
        out_stat = self.stat_mlp(x_stat.reshape(b, self.dim_stat, h * w)).reshape(
            b, self.dim_stat, h, w
        )

        fused_global = out_global + self.alpha_global * torch.sigmoid(out_local + out_stat)
        fused_local = out_local + self.alpha_local * torch.sigmoid(out_global + out_stat)
        fused_stat = out_stat + self.alpha_stat * torch.sigmoid(out_global + out_local)
        self.last_branch_scales = torch.stack(
            [self.alpha_global.detach(), self.alpha_local.detach(), self.alpha_stat.detach()]
        ).flatten()
        return self.project_out(torch.cat([fused_global, fused_local, fused_stat], dim=1))


class ADECResidualV2(nn.Module):
    """ADEC with explicit DSE expert policy and spatial residual budget."""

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
            nn.Linear(dim, max(dim, 64)),
            nn.GELU(),
            nn.Linear(max(dim, 64), dim),
        )

        router_in = dim + p_dim + 1 + dim
        self.router = nn.Sequential(
            nn.Conv2d(router_in, max(dim, 32), 1, bias=True),
            nn.GELU(),
            nn.Conv2d(max(dim, 32), num_experts, 1, bias=True),
        )
        self.policy_head = nn.Linear(num_degradations, num_experts, bias=False)
        max_policy_scale = 0.5
        initial_policy_scale = 0.1
        self.max_policy_scale = max_policy_scale
        self.policy_scale_logit = nn.Parameter(
            torch.tensor(
                math.log(initial_policy_scale / (max_policy_scale - initial_policy_scale)),
                dtype=torch.float32,
            )
        )

        self.shared = ADECExpert(dim, bias=bias)
        self.experts = nn.ModuleList([ADECExpert(dim, bias=bias) for _ in range(num_experts)])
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
            nn.Conv2d(budget_in, max(dim // 2, 16), 1, bias=True),
            nn.GELU(),
            nn.Conv2d(max(dim // 2, 16), 1, 1, bias=True),
        )

        self.verify_gate = WindowDifferentialCrossAttentionVerification(dim)
        self.channel_feedback = nn.Sequential(
            nn.Linear(dim, max(dim, 64)),
            nn.GELU(),
            nn.Linear(max(dim, 64), dim),
        )
        self.max_eta = 0.1
        self.max_feedback = 0.05
        initial_feedback = 1e-3
        self.feedback_logit = nn.Parameter(
            torch.tensor(
                math.log(initial_feedback / (self.max_feedback - initial_feedback)),
                dtype=torch.float32,
            )
        )

        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        nn.init.zeros_(self.policy_head.weight)
        nn.init.zeros_(self.eta_head[-1].weight)
        nn.init.constant_(self.eta_head[-1].bias, -3.0)
        nn.init.zeros_(self.tau_head[-1].weight)
        nn.init.zeros_(self.tau_head[-1].bias)
        nn.init.zeros_(self.spatial_budget[-1].weight)
        nn.init.zeros_(self.spatial_budget[-1].bias)
        nn.init.zeros_(self.channel_feedback[-1].weight)
        nn.init.zeros_(self.channel_feedback[-1].bias)

    @staticmethod
    def _spatial_mean(x):
        return x.mean(dim=1, keepdim=True)

    @staticmethod
    def _high_pass(x):
        return x - F.avg_pool2d(x, 3, stride=1, padding=1)

    @staticmethod
    def _bounded_residual(delta, reference):
        scale = torch.sqrt(reference.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-6)
        return scale * torch.tanh(delta / scale)

    def _control(self, priors):
        control = torch.cat([priors["r_dyn"], priors["severity"]], dim=1)
        eta = self.max_eta * torch.sigmoid(self.eta_head(control))
        tau = 1.0 + 0.5 * torch.tanh(self.tau_head(control))
        return eta, tau.clamp(0.25, 2.0)

    def forward(self, x, priors):
        _, _, h, w = x.shape
        p_map = self.prior(x, priors)
        x_ln = self.feature_norm(x)
        q = self.summary(F.adaptive_avg_pool2d(x, 1).flatten(1))
        q_map = q[:, :, None, None].expand(-1, -1, h, w)
        hf = self._spatial_mean(torch.abs(self._high_pass(x)))

        feature_logits = self.router(torch.cat([x_ln, p_map, hf, q_map], dim=1))
        policy_scale = self.max_policy_scale * torch.sigmoid(self.policy_scale_logit)
        policy_bias = policy_scale * self.policy_head(priors["probs"].detach())
        logits = feature_logits + policy_bias[:, :, None, None]

        eta_global, tau = self._control(priors)
        scores = torch.softmax(logits / tau[:, :, None, None], dim=1)
        topk = min(self.top_k, self.num_experts)
        _, idx = scores.topk(topk, dim=1)
        mask = torch.zeros_like(scores).scatter_(1, idx, 1.0)
        weights = scores * mask
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)

        shared = self.shared(x)
        specialized = 0.0
        for expert_idx, expert in enumerate(self.experts):
            specialized = specialized + weights[:, expert_idx:expert_idx + 1] * expert(x)
        residual = shared + specialized

        rectified_residual, diff_stats = self.verify_gate(x, residual)
        verified = self._bounded_residual(rectified_residual, x)
        budget = 0.5 + torch.sigmoid(self.spatial_budget(torch.cat([x_ln, p_map, hf], dim=1)))
        eta_map = eta_global[:, :, None, None] * budget

        feedback = self.channel_feedback(F.adaptive_avg_pool2d(verified, 1).flatten(1))
        feedback = feedback[:, :, None, None]
        eps = self.max_feedback * torch.sigmoid(self.feedback_logit)

        self.last_expert_weights = weights.detach().mean(dim=(2, 3))
        self.last_policy_bias = policy_bias.detach()
        self.last_policy_scale = policy_scale.detach().view(1)
        self.last_adec_eta = eta_global.detach()
        self.last_spatial_budget = budget.detach()
        self.last_eta_map = eta_map.detach()
        self.last_adec_gate = diff_stats["rect_abs"]
        self.last_adec_diff_lambda = diff_stats["lambda"]
        self.last_adec_restore_max = diff_stats["restore_max"]
        self.last_adec_detail_max = diff_stats["detail_max"]
        return x + eta_map * verified + eps * feedback * x


class MIRAGECoreBlockV2(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, layer_norm_type):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = MIRAGECoreAttentionV2(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class MIRAGEADECBlockV2(nn.Module):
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
        self.adec = ADECResidualV2(
            dim,
            dse_dim=dse_dim,
            num_degradations=num_degradations,
            bias=bias,
        )

    def forward(self, x, priors):
        return self.adec(self.core(x), priors)


class RCFNetMADORCV2(nn.Module):
    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=30,
        num_blocks=(3, 5, 5, 7),
        num_refinement_blocks=3,
        heads=(1, 2, 4, 8),
        ffn_expansion_factor=2,
        bias=False,
        LayerNorm_type=WITH_BIAS,
        num_degradations=5,
        dse_embed_dim=128,
    ):
        super().__init__()
        self.dse = DegradationSemanticExtractor(
            inp_channels=inp_channels,
            embed_dim=dse_embed_dim,
            num_degradations=num_degradations,
            bias=bias,
        )
        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = self._make_core_blocks(
            dim, heads[0], num_blocks[0], ffn_expansion_factor, bias, LayerNorm_type
        )
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = self._make_core_blocks(
            dim * 2, heads[1], num_blocks[1], ffn_expansion_factor, bias, LayerNorm_type
        )
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = self._make_core_blocks(
            dim * 4, heads[2], num_blocks[2], ffn_expansion_factor, bias, LayerNorm_type
        )
        self.down3_4 = Downsample(dim * 4)
        self.latent = self._make_adec_blocks(
            dim * 8, heads[3], num_blocks[3], ffn_expansion_factor, bias,
            LayerNorm_type, dse_embed_dim, num_degradations,
        )

        self.reduce_dim_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.up4_3 = Upsample(dim * 4)
        self.waveskip_level3 = WeightOnlyWaveSkipBlock(dim * 4, dse_embed_dim)
        self.reduce_chan_level3 = nn.Conv2d(dim * 6, dim * 4, 1, bias=bias)
        self.decoder_level3 = self._make_adec_blocks(
            dim * 4, heads[2], num_blocks[2], ffn_expansion_factor, bias,
            LayerNorm_type, dse_embed_dim, num_degradations,
        )

        self.up3_2 = Upsample(dim * 4)
        self.waveskip_level2 = WeightOnlyWaveSkipBlock(dim * 2, dse_embed_dim)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = self._make_adec_blocks(
            dim * 2, heads[1], num_blocks[1], ffn_expansion_factor, bias,
            LayerNorm_type, dse_embed_dim, num_degradations,
        )

        self.up2_1 = Upsample(dim * 2)
        self.waveskip_level1 = WeightOnlyWaveSkipBlock(dim, dse_embed_dim)
        self.decoder_level1 = self._make_adec_blocks(
            dim * 2, heads[0], num_blocks[0], ffn_expansion_factor, bias,
            LayerNorm_type, dse_embed_dim, num_degradations,
        )
        self.refinement = self._make_core_blocks(
            dim * 2, heads[0], num_refinement_blocks, ffn_expansion_factor, bias, LayerNorm_type
        )
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=bias)

    @staticmethod
    def _make_core_blocks(dim, heads, num_blocks, expansion, bias, norm_type):
        return nn.ModuleList(
            [MIRAGECoreBlockV2(dim, heads, expansion, bias, norm_type) for _ in range(num_blocks)]
        )

    @staticmethod
    def _make_adec_blocks(
        dim, heads, num_blocks, expansion, bias, norm_type, dse_dim, num_degradations
    ):
        return nn.ModuleList(
            [
                MIRAGEADECBlockV2(
                    dim, heads, expansion, bias, norm_type,
                    dse_dim=dse_dim, num_degradations=num_degradations,
                )
                for _ in range(num_blocks)
            ]
        )

    @staticmethod
    def _run_core_blocks(blocks, x):
        for block in blocks:
            x = block(x)
        return x

    @staticmethod
    def _run_adec_blocks(blocks, x, priors):
        for block in blocks:
            x = block(x, priors)
        return x

    def forward(self, inp_img, return_priors=False):
        priors = self.dse(inp_img)
        enc1 = self._run_core_blocks(self.encoder_level1, self.patch_embed(inp_img))
        enc2 = self._run_core_blocks(self.encoder_level2, self.down1_2(_pad_to_even(enc1)[0]))
        enc3 = self._run_core_blocks(self.encoder_level3, self.down2_3(_pad_to_even(enc2)[0]))
        latent = self._run_adec_blocks(
            self.latent, self.down3_4(_pad_to_even(enc3)[0]), priors
        )
        latent = self.reduce_dim_level3(latent)

        dec3 = self.up4_3(latent)
        skip3 = self.waveskip_level3(enc3, priors)
        dec3 = self.reduce_chan_level3(torch.cat([_crop_like(dec3, skip3), skip3], dim=1))
        dec3 = self._run_adec_blocks(self.decoder_level3, dec3, priors)

        dec2 = self.up3_2(dec3)
        skip2 = self.waveskip_level2(enc2, priors)
        dec2 = self.reduce_chan_level2(torch.cat([_crop_like(dec2, skip2), skip2], dim=1))
        dec2 = self._run_adec_blocks(self.decoder_level2, dec2, priors)

        dec1 = self.up2_1(dec2)
        skip1 = self.waveskip_level1(enc1, priors)
        dec1 = torch.cat([_crop_like(dec1, skip1), skip1], dim=1)
        dec1 = self._run_adec_blocks(self.decoder_level1, dec1, priors)
        dec1 = self._run_core_blocks(self.refinement, dec1)
        restored = _crop_like(self.output(dec1), inp_img) + inp_img
        if return_priors:
            return restored, priors
        return restored


RCFNet = RCFNetMADORCV2
MIRAGE = RCFNetMADORCV2

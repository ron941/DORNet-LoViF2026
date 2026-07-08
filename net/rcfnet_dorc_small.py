"""
RCFNet-DORC small built on the winning RCFNet-DSE branch.

DORC upgrades the MIRAGE three-way functional decomposition into
degradation-conditioned restoration operators: global context, local
multi-receptive-field artifact handling, and channel-stat/color correction.
"""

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


def _pad_to_even(x):
    h, w = x.shape[-2:]
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
    return x, h, w


def _crop_like(x, ref):
    return x[:, :, : ref.shape[-2], : ref.shape[-1]]


def haar_dwt(x):
    x, orig_h, orig_w = _pad_to_even(x)
    a = x[:, :, 0::2, 0::2]
    b = x[:, :, 0::2, 1::2]
    c = x[:, :, 1::2, 0::2]
    d = x[:, :, 1::2, 1::2]
    ll = (a + b + c + d) * 0.5
    lh = (a - b + c - d) * 0.5
    hl = (a + b - c - d) * 0.5
    hh = (a - b - c + d) * 0.5
    return (ll, lh, hl, hh), (orig_h, orig_w)


def haar_idwt(ll, lh, hl, hh, output_size=None):
    a = (ll + lh + hl + hh) * 0.5
    b = (ll - lh + hl - hh) * 0.5
    c = (ll + lh - hl - hh) * 0.5
    d = (ll - lh - hl + hh) * 0.5
    bsz, ch, h, w = ll.shape
    out = torch.empty(bsz, ch, h * 2, w * 2, device=ll.device, dtype=ll.dtype)
    out[:, :, 0::2, 0::2] = a
    out[:, :, 0::2, 1::2] = b
    out[:, :, 1::2, 0::2] = c
    out[:, :, 1::2, 1::2] = d
    if output_size is not None:
        out = out[:, :, : output_size[0], : output_size[1]]
    return out


class ChannelAttention(nn.Module):
    def __init__(self, dim, reduction=8):
        super().__init__()
        hidden = max(dim // reduction, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, hidden, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)

    def forward(self, x, return_map=False):
        avg = torch.mean(x, dim=1, keepdim=True)
        max_val, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.sigmoid(self.conv(torch.cat([avg, max_val], dim=1)))
        out = x * attn
        if return_map:
            return out, attn
        return out


class LLOnlyDownsample(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.channel = ChannelAttention(in_dim)
        self.spatial = SpatialAttention()
        self.proj = nn.Conv2d(in_dim, out_dim, 1, bias=False)

    def forward(self, x, return_map=False):
        (ll, _, _, _), _ = haar_dwt(x)
        ll = self.channel(ll)
        ll, ll_map = self.spatial(ll, return_map=True)
        out = self.proj(ll)
        if return_map:
            return out, ll_map
        return out


class ConvBlock(nn.Module):
    def __init__(self, in_dim, out_dim, stride=1, bias=False):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_dim, out_dim, 3, stride=stride, padding=1, bias=bias),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(out_dim, out_dim, 3, padding=1, bias=bias),
            nn.LeakyReLU(0.1, inplace=True),
        )

    def forward(self, x):
        return self.body(x)


class DegradationSemanticExtractor(nn.Module):
    def __init__(self, inp_channels=3, base_dim=32, embed_dim=128, num_degradations=5, bias=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_degradations = num_degradations

        self.stem = ConvBlock(inp_channels, base_dim, bias=bias)
        self.down1 = ConvBlock(base_dim, base_dim * 2, stride=2, bias=bias)
        self.down2 = ConvBlock(base_dim * 2, base_dim * 4, stride=2, bias=bias)
        self.down3 = ConvBlock(base_dim * 4, embed_dim, stride=2, bias=bias)

        self.proj1 = nn.Conv2d(base_dim, embed_dim, 1, bias=bias)
        self.proj2 = nn.Conv2d(base_dim * 2, embed_dim, 1, bias=bias)
        self.proj3 = nn.Conv2d(base_dim * 4, embed_dim, 1, bias=bias)
        self.proj4 = nn.Conv2d(embed_dim, embed_dim, 1, bias=bias)
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * 4, embed_dim, 1, bias=bias),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.deep = nn.Sequential(
            ConvBlock(embed_dim, embed_dim, bias=bias),
            ConvBlock(embed_dim, embed_dim, bias=bias),
            nn.Conv2d(embed_dim, embed_dim, 3, padding=1, bias=bias),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.type_mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.type_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_degradations)
        self.severity_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 1),
            nn.Sigmoid(),
        )
        self.restoration_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.restoration_norm = nn.LayerNorm(embed_dim)
        self.restoration_to_z = nn.Linear(embed_dim, embed_dim)
        nn.init.zeros_(self.restoration_to_z.weight)
        nn.init.zeros_(self.restoration_to_z.bias)

    def forward(self, x):
        f1 = self.stem(x)
        f2 = self.down1(f1)
        f3 = self.down2(f2)
        f4 = self.down3(f3)

        size = f4.shape[-2:]
        feats = [
            F.interpolate(self.proj1(f1), size=size, mode="bilinear", align_corners=False),
            F.interpolate(self.proj2(f2), size=size, mode="bilinear", align_corners=False),
            F.interpolate(self.proj3(f3), size=size, mode="bilinear", align_corners=False),
            self.proj4(f4),
        ]
        f_sh = self.fuse(torch.cat(feats, dim=1))
        f_dp = self.deep(f_sh)

        gap_sh = F.adaptive_avg_pool2d(f_sh, 1).flatten(1)
        gap_dp = F.adaptive_avg_pool2d(f_dp, 1).flatten(1)

        z_base = self.type_norm(self.type_mlp(gap_dp))
        z_base = F.normalize(z_base.float(), dim=1, eps=1e-6).to(gap_dp.dtype)
        r_dyn = self.restoration_norm(self.restoration_mlp(torch.cat([gap_sh, gap_dp], dim=1)))
        r_dyn = F.normalize(r_dyn.float(), dim=1, eps=1e-6).to(gap_dp.dtype)
        z = F.normalize(
            (z_base + self.restoration_to_z(r_dyn)).float(),
            dim=1,
            eps=1e-6,
        ).to(gap_dp.dtype)
        logits = self.classifier(z)
        probs = torch.softmax(logits.float(), dim=1).to(logits.dtype)
        severity = self.severity_mlp(torch.cat([gap_sh, gap_dp], dim=1))
        condition = torch.cat([z, probs, severity], dim=1)

        return {
            "z_deg": z,
            "z_base": z_base,
            "r_dyn": r_dyn,
            "logits": logits,
            "probs": probs,
            "severity": severity,
            "condition": condition,
        }


class ConditionAffine(nn.Module):
    def __init__(self, cond_dim, feat_dim, hidden=None):
        super().__init__()
        hidden = hidden or max(feat_dim, 64)
        self.mlp = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, feat_dim * 2),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, x, condition):
        gamma, beta = self.mlp(condition).chunk(2, dim=1)
        gamma = gamma[:, :, None, None]
        beta = beta[:, :, None, None]
        return x * (1.0 + gamma) + beta


class DSESemanticModulation(nn.Module):
    def __init__(self, feat_dim, cond_dim):
        super().__init__()
        self.affine = ConditionAffine(cond_dim, feat_dim)

    def forward(self, x, condition):
        return self.affine(x, condition)


class DSEPromptGuidedSFT(nn.Module):
    def __init__(self, dim, cond_dim, num_prompts=4):
        super().__init__()
        self.prompt = nn.Parameter(torch.randn(num_prompts, dim, 1, 1) * 0.02)
        self.weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, num_prompts, 1, bias=True),
        )
        self.cond_weight = nn.Linear(cond_dim, num_prompts)
        self.prompt_conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.to_beta = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        self.to_gamma = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        self.cond_affine = ConditionAffine(cond_dim, dim)
        nn.init.zeros_(self.cond_weight.weight)
        nn.init.zeros_(self.cond_weight.bias)

    def forward(self, z, condition):
        _, _, h, w = z.shape
        prompt_logits = self.weight(z).flatten(1) + self.cond_weight(condition)
        alpha = torch.softmax(prompt_logits, dim=1)
        prompt = torch.einsum("bm,mchw->bchw", alpha, self.prompt)
        prompt = self.prompt_conv(prompt.expand(-1, -1, h, w))
        beta = self.to_beta(prompt)
        gamma = self.to_gamma(prompt)
        out = gamma * z + beta + z
        return self.cond_affine(out, condition)


class DSEWaveletPromptBlock(nn.Module):
    def __init__(self, dim, cond_dim, num_prompts=4):
        super().__init__()
        layers = []
        for _ in range(4):
            layers.extend([nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.GELU()])
        self.ll_refine = nn.Sequential(*layers)
        self.pwsft_lh = DSEPromptGuidedSFT(dim, cond_dim, num_prompts)
        self.pwsft_hl = DSEPromptGuidedSFT(dim, cond_dim, num_prompts)
        self.pwsft_hh = DSEPromptGuidedSFT(dim, cond_dim, num_prompts)
        self.omega_base = nn.Parameter(torch.ones(3))
        self.omega_mlp = nn.Sequential(
            nn.Linear(cond_dim, max(dim // 2, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 2, 32), 3),
        )
        nn.init.zeros_(self.omega_mlp[-1].weight)
        nn.init.zeros_(self.omega_mlp[-1].bias)

    def forward(self, z, condition):
        (ll, lh, hl, hh), size = haar_dwt(z)
        ll = self.ll_refine(ll) + ll
        omega = torch.sigmoid(self.omega_base[None, :] + self.omega_mlp(condition))
        omega = omega[:, :, None, None]
        lh = self.pwsft_lh(lh, condition) * omega[:, 0:1]
        hl = self.pwsft_hl(hl, condition) * omega[:, 1:2]
        hh = self.pwsft_hh(hh, condition) * omega[:, 2:3]
        return haar_idwt(ll, lh, hl, hh, output_size=size)


class DepthwiseSeparableExpert(nn.Module):
    def __init__(self, dim, kernel_size=3, bias=False):
        super().__init__()
        pad = kernel_size // 2
        self.body = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, padding=pad, groups=dim, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim, 1, bias=bias),
        )

    def forward(self, x):
        return self.body(x)


class LatentWaveletSFT(nn.Module):
    def __init__(self, dim, cond_dim, bias=False):
        super().__init__()
        self.ll_experts = nn.ModuleList(
            [
                DepthwiseSeparableExpert(dim, 3, bias=bias),
                DepthwiseSeparableExpert(dim, 5, bias=bias),
                DepthwiseSeparableExpert(dim, 7, bias=bias),
            ]
        )
        self.hf_reduce = nn.Conv2d(dim * 3, dim, 1, bias=bias)
        self.hf_experts = nn.ModuleList(
            [
                DepthwiseSeparableExpert(dim, 3, bias=bias),
                DepthwiseSeparableExpert(dim, 5, bias=bias),
                DepthwiseSeparableExpert(dim, 7, bias=bias),
            ]
        )
        self.hf_expand = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.router_ll = nn.Linear(cond_dim, len(self.ll_experts))
        self.router_hf = nn.Linear(cond_dim, len(self.hf_experts))
        self.to_sft = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=bias),
            nn.GELU(),
            nn.Conv2d(dim, dim * 2, 1, bias=bias),
        )
        nn.init.zeros_(self.to_sft[-1].weight)
        if self.to_sft[-1].bias is not None:
            nn.init.zeros_(self.to_sft[-1].bias)

    def _mix(self, experts, x, weights):
        out = 0.0
        for idx, expert in enumerate(experts):
            out = out + weights[:, idx, None, None, None] * expert(x)
        return out

    def forward(self, x, condition):
        (ll, lh, hl, hh), size = haar_dwt(x)
        hf = self.hf_reduce(torch.cat([lh, hl, hh], dim=1))
        w_ll = torch.softmax(self.router_ll(condition), dim=1)
        w_hf = torch.softmax(self.router_hf(condition), dim=1)
        ll = self._mix(self.ll_experts, ll, w_ll)
        hf = self._mix(self.hf_experts, hf, w_hf)
        lh, hl, hh = self.hf_expand(hf).chunk(3, dim=1)
        refined = haar_idwt(ll, lh, hl, hh, output_size=size)
        gamma, beta = self.to_sft(refined).chunk(2, dim=1)
        return x + x * gamma + beta


class DORCAttention(nn.Module):
    def __init__(self, dim, num_heads, cond_dim, bias):
        super().__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.dim_global = dim // 3
        self.dim_local = dim // 3
        self.dim_stat = dim - self.dim_global - self.dim_local

        self.qkv = nn.Conv2d(self.dim_global, self.dim_global * 3, 1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(
            self.dim_global * 3,
            self.dim_global * 3,
            3,
            padding=1,
            groups=self.dim_global * 3,
            bias=bias,
        )

        self.local_hidden = max(self.dim_local // 2, 8)
        self.local_reduce = nn.Conv2d(self.dim_local, self.local_hidden, 1, bias=bias)
        self.local_experts = nn.ModuleList(
            [
                GatedCNNBlock(self.local_hidden, kernel_size=3, drop_path=0.1),
                GatedCNNBlock(self.local_hidden, kernel_size=5, drop_path=0.1),
                GatedCNNBlock(self.local_hidden, kernel_size=7, drop_path=0.1),
            ]
        )
        self.local_expand = nn.Conv2d(self.local_hidden, self.dim_local, 1, bias=bias)
        self.local_router = nn.Sequential(
            nn.Linear(cond_dim + self.dim_local * 2, max(self.dim_local, 32)),
            nn.GELU(),
            nn.Linear(max(self.dim_local, 32), len(self.local_experts)),
        )

        self.stat_mlp = nn.Sequential(
            nn.Conv1d(self.dim_stat, self.dim_stat * 2, 1, bias=bias),
            nn.GELU(),
            nn.Conv1d(self.dim_stat * 2, self.dim_stat, 1, bias=bias),
        )
        self.stat_affine = nn.Sequential(
            nn.Linear(cond_dim + self.dim_stat * 2, max(self.dim_stat, 32)),
            nn.GELU(),
            nn.Linear(max(self.dim_stat, 32), self.dim_stat * 2),
        )

        self.branch_router = nn.Sequential(
            nn.Linear(cond_dim + dim * 2, max(dim, 64)),
            nn.GELU(),
            nn.Linear(max(dim, 64), 3),
        )
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)

        bias_values = torch.tensor([0.0, -0.15, -0.30], dtype=torch.float32)
        self.register_buffer("local_complexity_bias", bias_values.clone(), persistent=False)
        self.route_noise_std = 0.05

        nn.init.zeros_(self.local_router[-1].weight)
        nn.init.zeros_(self.local_router[-1].bias)
        nn.init.zeros_(self.stat_affine[-1].weight)
        nn.init.zeros_(self.stat_affine[-1].bias)
        nn.init.zeros_(self.branch_router[-1].weight)
        nn.init.zeros_(self.branch_router[-1].bias)

    @staticmethod
    def _mean_std(x):
        mean = F.adaptive_avg_pool2d(x, 1).flatten(1)
        var = torch.mean((x - mean[:, :, None, None]).pow(2), dim=(2, 3))
        return mean, torch.sqrt(var + 1e-6)

    def _global_branch(self, x, h, w, condition):
        self.last_global_weights = x.new_zeros(x.shape[0], 3)
        self.last_global_weights[:, 0] = 1.0
        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = rearrange(q, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        k = rearrange(k, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        v = rearrange(v, "b (head c) h w -> b head c (h w)", head=self.num_heads)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = attn @ v
        return rearrange(out, "b head c (h w) -> b (head c) h w", head=self.num_heads, h=h, w=w)

    def _local_branch(self, x, condition):
        mean, std = self._mean_std(x)
        logits = self.local_router(torch.cat([condition, mean, std], dim=1))
        logits = logits + self.local_complexity_bias.to(dtype=logits.dtype, device=logits.device)
        if self.training and self.route_noise_std > 0:
            logits = logits + torch.randn_like(logits) * self.route_noise_std
        weights = torch.softmax(logits, dim=1)
        self.last_local_weights = weights.detach()
        x = self.local_reduce(x)
        top_idx = weights.argmax(dim=1)
        out = torch.zeros_like(x)
        for idx, expert in enumerate(self.local_experts):
            mask = top_idx == idx
            if mask.any():
                expert_out = expert(x[mask]) * weights[mask, idx, None, None, None]
                expert_out = expert_out.to(dtype=out.dtype)
                out[mask] = expert_out
            elif self.training:
                zero_link = x.new_zeros(())
                for param in expert.parameters():
                    zero_link = zero_link + param.sum() * 0.0
                out = out + zero_link
        return self.local_expand(out)

    def _stat_branch(self, x, condition):
        b, _, h, w = x.shape
        mean, std = self._mean_std(x)
        gamma, beta = self.stat_affine(torch.cat([condition, mean, std], dim=1)).chunk(2, dim=1)
        affine = x * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        mlp = self.stat_mlp(x.view(b, self.dim_stat, h * w)).view(b, self.dim_stat, h, w)
        return affine + mlp

    def forward(self, x, condition):
        b, c, h, w = x.shape
        x_global, x_local, x_stat = torch.split(
            x, [self.dim_global, self.dim_local, self.dim_stat], dim=1
        )

        out_global = self._global_branch(x_global, h, w, condition)
        out_local = self._local_branch(x_local, condition)
        out_stat = self._stat_branch(x_stat, condition)

        mean, std = self._mean_std(x)
        weights = torch.softmax(self.branch_router(torch.cat([condition, mean, std], dim=1)), dim=1)
        self.last_branch_weights = weights.detach()
        out_global = out_global * weights[:, 0:1, None, None]
        out_local = out_local * weights[:, 1:2, None, None]
        out_stat = out_stat * weights[:, 2:3, None, None]

        return self.project_out(torch.cat([out_global, out_local, out_stat], dim=1))


class DORCTransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_expansion_factor,
        bias,
        layer_norm_type,
        cond_dim,
        attention_cls=DORCAttention,
    ):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = attention_cls(dim, num_heads, cond_dim, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x, condition):
        x = x + self.attn(self.norm1(x), condition)
        x = x + self.ffn(self.norm2(x))
        return x


class RCFNetDORC(nn.Module):
    def __init__(
        self,
        inp_channels=3,
        out_channels=3,
        dim=30,
        num_blocks=[3, 5, 5, 7],
        num_refinement_blocks=3,
        heads=[1, 2, 4, 8],
        ffn_expansion_factor=2,
        bias=False,
        LayerNorm_type=WITH_BIAS,
        num_degradations=5,
        dse_embed_dim=128,
        use_latent_wavelet_sft=True,
        attention_cls=DORCAttention,
    ):
        super().__init__()
        self.dse = DegradationSemanticExtractor(
            inp_channels=inp_channels,
            embed_dim=dse_embed_dim,
            num_degradations=num_degradations,
            bias=bias,
        )
        cond_dim = dse_embed_dim + num_degradations + 1

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        self.encoder_level1 = nn.ModuleList(
            [
                DORCTransformerBlock(dim, heads[0], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[0])
            ]
        )

        self.down1_2 = LLOnlyDownsample(dim, dim * 2)
        self.encoder_level2 = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[1])
            ]
        )

        self.down2_3 = LLOnlyDownsample(dim * 2, dim * 4)
        self.encoder_level3 = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[2])
            ]
        )

        self.down3_4 = Downsample(dim * 4)
        self.latent = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 8, heads[3], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[3])
            ]
        )
        self.sgfm_latent = DSESemanticModulation(dim * 8, cond_dim)
        self.latent_wavelet_sft = LatentWaveletSFT(dim * 8, cond_dim, bias=bias) if use_latent_wavelet_sft else nn.Identity()

        self.reduce_dim_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.up4_3 = Upsample(dim * 4)
        self.wpb_level3 = DSEWaveletPromptBlock(dim * 4, cond_dim)
        self.reduce_chan_level3 = nn.Conv2d(dim * 6, dim * 4, 1, bias=bias)
        self.sgfm_dec3 = DSESemanticModulation(dim * 4, cond_dim)
        self.decoder_level3 = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 4, heads[2], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[2])
            ]
        )

        self.up3_2 = Upsample(dim * 4)
        self.wpb_level2 = DSEWaveletPromptBlock(dim * 2, cond_dim)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.sgfm_dec2 = DSESemanticModulation(dim * 2, cond_dim)
        self.decoder_level2 = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 2, heads[1], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[1])
            ]
        )

        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 2, heads[0], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_blocks[0])
            ]
        )

        self.refinement = nn.ModuleList(
            [
                DORCTransformerBlock(dim * 2, heads[0], ffn_expansion_factor, bias, LayerNorm_type, cond_dim, attention_cls)
                for _ in range(num_refinement_blocks)
            ]
        )
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=bias)

    @staticmethod
    def _run_blocks(blocks, x, condition):
        for block in blocks:
            x = block(x, condition)
        return x

    def forward(self, inp_img, return_priors=False):
        priors = self.dse(inp_img)
        condition = priors["condition"]

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self._run_blocks(self.encoder_level1, inp_enc_level1, condition)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self._run_blocks(self.encoder_level2, inp_enc_level2, condition)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self._run_blocks(self.encoder_level3, inp_enc_level3, condition)

        out_enc_level3_padded, _, _ = _pad_to_even(out_enc_level3)
        inp_enc_level4 = self.down3_4(out_enc_level3_padded)
        latent = self._run_blocks(self.latent, inp_enc_level4, condition)
        latent = self.sgfm_latent(latent, condition)
        latent = self.latent_wavelet_sft(latent, condition)
        latent = self.reduce_dim_level3(latent)

        inp_dec_level3 = self.up4_3(latent)
        skip3 = self.wpb_level3(out_enc_level3, condition)
        inp_dec_level3 = _crop_like(inp_dec_level3, skip3)
        inp_dec_level3 = torch.cat([inp_dec_level3, skip3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        inp_dec_level3 = self.sgfm_dec3(inp_dec_level3, condition)
        out_dec_level3 = self._run_blocks(self.decoder_level3, inp_dec_level3, condition)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        skip2 = self.wpb_level2(out_enc_level2, condition)
        inp_dec_level2 = _crop_like(inp_dec_level2, skip2)
        inp_dec_level2 = torch.cat([inp_dec_level2, skip2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        inp_dec_level2 = self.sgfm_dec2(inp_dec_level2, condition)
        out_dec_level2 = self._run_blocks(self.decoder_level2, inp_dec_level2, condition)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = _crop_like(inp_dec_level1, out_enc_level1)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self._run_blocks(self.decoder_level1, inp_dec_level1, condition)
        out_dec_level1 = self._run_blocks(self.refinement, out_dec_level1, condition)
        restored = self.output(out_dec_level1) + inp_img
        if return_priors:
            return restored, priors
        return restored


RCFNet = RCFNetDORC
MIRAGE = RCFNetDORC


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RCFNetDORC().to(device)
    for shape in [(1, 3, 224, 224), (1, 3, 512, 512), (1, 3, 127, 129)]:
        x = torch.randn(*shape, device=device)
        y, priors = model(x, return_priors=True)
        print(shape, tuple(y.shape), tuple(priors["logits"].shape), tuple(priors["severity"].shape))

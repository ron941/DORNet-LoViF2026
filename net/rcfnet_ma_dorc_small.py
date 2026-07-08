"""
MA-DORC Small: MIRAGE-ADEC DORCNet.

This variant keeps the MIRAGE/DORC core as a stable channel-wise functional
decomposition module and moves pixel-level residual degradation correction into
an M2IR-inspired ADEC module.

Design split:
    MIRAGE core  : global/channel, local stabilization, channel-stat mixing.
    Stage1 DSE   : r_dyn / z_base / probs / severity -> prior tokens.
    ADEC         : spatialized prior + feature evidence -> top-2 pixel experts
                   with a shared expert, applied as a bounded residual.
    WaveSkip     : feature-only refinement; DSE only weights HF subbands.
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
    haar_dwt,
    haar_idwt,
)


DEGRADATION_NAMES = ("Blur", "Haze", "Lowlight", "Rain", "Snow")


class MIRAGECoreAttention(nn.Module):
    """DSE-free MIRAGE core.

    The router is image-level only. Pixel-level decision making is delegated to
    ADEC, so this block does not use spatial branch routing or condition-driven
    branch routing.
    """

    def __init__(self, dim, num_heads, bias):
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
        self.local = GatedCNNBlock(self.dim_local, kernel_size=3, drop_path=0.1)
        self.stat_mlp = nn.Sequential(
            nn.Conv1d(self.dim_stat, self.dim_stat * 2, 1, bias=bias),
            nn.GELU(),
            nn.Conv1d(self.dim_stat * 2, self.dim_stat, 1, bias=bias),
        )
        self.branch_router = nn.Sequential(
            nn.Linear(dim * 2, max(dim, 64)),
            nn.GELU(),
            nn.Linear(max(dim, 64), 3),
        )
        self.project_out = nn.Conv2d(dim, dim, 1, bias=bias)
        nn.init.zeros_(self.branch_router[-1].weight)
        nn.init.zeros_(self.branch_router[-1].bias)

    @staticmethod
    def _mean_std(x):
        mean = F.adaptive_avg_pool2d(x, 1).flatten(1)
        var = torch.mean((x - mean[:, :, None, None]).pow(2), dim=(2, 3))
        return mean, torch.sqrt(var + 1e-6)

    def _global_branch(self, x, h, w):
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

    def forward(self, x):
        b, _, h, w = x.shape
        x_global, x_local, x_stat = torch.split(
            x, [self.dim_global, self.dim_local, self.dim_stat], dim=1
        )
        out_global = self._global_branch(x_global, h, w)
        out_local = self.local(x_local)
        out_stat = self.stat_mlp(x_stat.view(b, self.dim_stat, h * w)).view(
            b, self.dim_stat, h, w
        )

        mean, std = self._mean_std(x)
        weights = torch.softmax(self.branch_router(torch.cat([mean, std], dim=1)), dim=1)
        self.last_branch_weights = weights.detach()
        out_global = out_global * weights[:, 0:1, None, None]
        out_local = out_local * weights[:, 1:2, None, None]
        out_stat = out_stat * weights[:, 2:3, None, None]
        return self.project_out(torch.cat([out_global, out_local, out_stat], dim=1))


class PriorTokenSpatializer(nn.Module):
    """Spatialize Stage1 priors with feature-to-token cross attention.

    DSE priors are global. This module lets each pixel query the four DSE tokens
    and obtain a position-aware degradation prior, following the DACP spirit in
    M2IR without requiring DA-CLIP text/image encoders.
    """

    def __init__(self, feat_dim, dse_dim=128, num_degradations=5, token_dim=None):
        super().__init__()
        token_dim = token_dim or min(max(feat_dim // 2, 16), 64)
        self.token_dim = token_dim
        self.q = nn.Conv2d(feat_dim, token_dim, 1, bias=False)
        self.k = nn.Linear(token_dim, token_dim, bias=False)
        self.v = nn.Linear(token_dim, token_dim, bias=False)
        self.out = nn.Conv2d(token_dim, token_dim, 1, bias=False)

        self.r_token = nn.Linear(dse_dim, token_dim)
        self.z_token = nn.Linear(dse_dim, token_dim)
        self.s_token = nn.Linear(1, token_dim)
        self.p_embed = nn.Parameter(torch.randn(num_degradations, token_dim) * 0.02)

    def _tokens(self, priors):
        r = self.r_token(priors["r_dyn"])
        z = self.z_token(priors["z_base"])
        s = self.s_token(priors["severity"])
        # Class probabilities are weak semantic anchors, not direct control.
        p = priors["probs"].detach() @ self.p_embed
        return torch.stack([r, z, s, p], dim=1)

    def forward(self, x, priors):
        b, _, h, w = x.shape
        tokens = self._tokens(priors)
        q = self.q(x).flatten(2).transpose(1, 2)
        k = self.k(tokens)
        v = self.v(tokens)
        attn = torch.softmax(
            (q.float() @ k.float().transpose(1, 2)) / math.sqrt(self.token_dim),
            dim=-1,
        )
        prior = (attn @ v.float()).to(v.dtype)
        prior = prior.transpose(1, 2).view(b, self.token_dim, h, w)
        prior = self.out(prior)
        self.last_token_attention = attn.detach().mean(dim=1)
        return prior


class ADECExpert(nn.Module):
    """Lightweight same-RF expert for residual degradation behavior."""

    def __init__(self, dim, hidden=None, bias=False):
        super().__init__()
        hidden = hidden or max(dim // 2, 16)
        self.in_proj = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=bias)
        self.out_proj = nn.Conv2d(hidden, dim, 1, bias=bias)
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def forward(self, x):
        a, g = self.in_proj(x).chunk(2, dim=1)
        a = self.dwconv(a)
        return self.out_proj(F.gelu(a) * torch.sigmoid(g))


class WindowDifferentialCrossAttentionVerification(nn.Module):
    """Windowed spatial differential cross-attention for ADEC write-back.

    Inspired by differential attention, this module computes two windowed
    cross-attention maps with the same query from the MIRAGE feature:

        A_restore = Attn(Q=X, K=R_A)
        A_detail  = Attn(Q=X, K=HP(X))
        A_rect    = A_restore - lambda * A_detail

    The rectified attention extracts only the residual components that survive
    detail-conflict subtraction. This is intentionally spatial/token-level
    inside local windows, not channel-only verification.
    """

    def __init__(self, dim, hidden=None, window_size=8, bias=False):
        super().__init__()
        hidden = hidden or max(dim // 2, 16)
        heads = min(4, max(1, hidden // 16))
        while hidden % heads != 0 and heads > 1:
            heads -= 1
        self.hidden = hidden
        self.num_heads = heads
        self.head_dim = hidden // heads
        self.window_size = window_size
        self.scale = self.head_dim ** -0.5

        self.q = nn.Conv2d(dim, hidden, 1, bias=bias)
        self.k_restore = nn.Conv2d(dim, hidden, 1, bias=bias)
        self.v_restore = nn.Conv2d(dim, hidden, 1, bias=bias)
        self.k_detail = nn.Conv2d(dim, hidden, 1, bias=bias)
        self.project = nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=bias),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=bias),
        )
        init_lambda = 0.3
        self.lambda_logit = nn.Parameter(
            torch.tensor(math.log(init_lambda / (1.0 - init_lambda)), dtype=torch.float32)
        )

    @staticmethod
    def _high_pass(x):
        return x - F.avg_pool2d(x, 3, stride=1, padding=1)

    def _window_partition(self, x):
        b, c, h, w = x.shape
        ws = self.window_size
        pad_h = (ws - h % ws) % ws
        pad_w = (ws - w % ws) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        hp, wp = x.shape[-2:]
        x = x.view(b, c, hp // ws, ws, wp // ws, ws)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()
        x = x.view(b * (hp // ws) * (wp // ws), c, ws * ws)
        return x, (h, w, hp, wp)

    def _window_reverse(self, x, meta, batch_size):
        h, w, hp, wp = meta
        ws = self.window_size
        c = x.shape[1]
        x = x.view(batch_size, hp // ws, wp // ws, c, ws, ws)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        x = x.view(batch_size, c, hp, wp)
        return x[:, :, :h, :w]

    def _to_heads(self, x):
        # [B*nW, C, N] -> [B*nW, heads, N, head_dim]
        b, c, n = x.shape
        return x.view(b, self.num_heads, self.head_dim, n).transpose(2, 3)

    def forward(self, x, residual):
        b = x.shape[0]
        detail = self._high_pass(x)
        q, meta = self._window_partition(self.q(x))
        k_restore, _ = self._window_partition(self.k_restore(residual))
        v_restore, _ = self._window_partition(self.v_restore(residual))
        k_detail, _ = self._window_partition(self.k_detail(detail))

        q = self._to_heads(q)
        k_restore = self._to_heads(k_restore)
        v_restore = self._to_heads(v_restore)
        k_detail = self._to_heads(k_detail)

        attn_restore = (q @ k_restore.transpose(-2, -1)) * self.scale
        attn_detail = (q @ k_detail.transpose(-2, -1)) * self.scale
        attn_restore = attn_restore.softmax(dim=-1)
        attn_detail = attn_detail.softmax(dim=-1)
        lam = torch.sigmoid(self.lambda_logit).to(dtype=attn_restore.dtype)
        attn_rect = attn_restore - lam * attn_detail
        out = attn_rect @ v_restore
        out = out.transpose(2, 3).contiguous()
        out = out.view(out.shape[0], self.hidden, self.window_size * self.window_size)
        out = self._window_reverse(out, meta, b)
        out = self.project(out)
        stats = {
            "lambda": lam.detach().view(1, 1).expand(b, 1),
            "restore_max": attn_restore.detach().amax(dim=(-1, -2)).mean(dim=1, keepdim=True),
            "detail_max": attn_detail.detach().amax(dim=(-1, -2)).mean(dim=1, keepdim=True),
            "rect_abs": attn_rect.detach().abs().mean(dim=(-1, -2)).mean(dim=1, keepdim=True),
        }
        return out, stats


class ADECResidual(nn.Module):
    """M2IR-inspired ADEC residual module.

    It uses a shared expert plus top-2 specialized experts at each pixel. The
    router is driven by feature evidence and spatialized Stage1 priors.
    """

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
        nn.init.zeros_(self.eta_head[-1].weight)
        nn.init.constant_(self.eta_head[-1].bias, -3.0)
        nn.init.zeros_(self.tau_head[-1].weight)
        nn.init.zeros_(self.tau_head[-1].bias)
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
        b, c, h, w = x.shape
        p_map = self.prior(x, priors)
        x_ln = self.feature_norm(x)
        q = self.summary(F.adaptive_avg_pool2d(x, 1).flatten(1))
        q_map = q[:, :, None, None].expand(-1, -1, h, w)
        hf = self._spatial_mean(torch.abs(self._high_pass(x)))
        router_in = torch.cat([x_ln, p_map, hf, q_map], dim=1)
        logits = self.router(router_in)
        eta, tau = self._control(priors)
        scores = torch.softmax(logits / tau[:, :, None, None], dim=1)
        topk = min(self.top_k, self.num_experts)
        _, idx = scores.topk(topk, dim=1)
        mask = torch.zeros_like(scores).scatter_(1, idx, 1.0)
        weights = scores * mask
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-6)
        self.last_expert_weights = weights.detach().mean(dim=(2, 3))

        shared = self.shared(x)
        specialized = 0.0
        for expert_idx, expert in enumerate(self.experts):
            specialized = specialized + weights[:, expert_idx:expert_idx + 1] * expert(x)
        residual = shared + specialized

        rectified_residual, diff_stats = self.verify_gate(x, residual)
        verified = self._bounded_residual(rectified_residual, x)
        feedback = self.channel_feedback(F.adaptive_avg_pool2d(verified, 1).flatten(1))
        feedback = feedback[:, :, None, None]
        eps = self.max_feedback * torch.sigmoid(self.feedback_logit)
        self.last_adec_eta = eta.detach()
        self.last_adec_gate = diff_stats["rect_abs"]
        self.last_adec_diff_lambda = diff_stats["lambda"]
        self.last_adec_restore_max = diff_stats["restore_max"]
        self.last_adec_detail_max = diff_stats["detail_max"]
        return x + eta[:, :, None, None] * verified + eps * feedback * x


class MIRAGECoreBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        ffn_expansion_factor,
        bias,
        layer_norm_type,
        use_stage1_step=False,
        dse_dim=128,
    ):
        super().__init__()
        self.norm1 = LayerNorm(dim, layer_norm_type)
        self.attn = MIRAGECoreAttention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, layer_norm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)
        self.use_stage1_step = use_stage1_step
        if use_stage1_step:
            self.eta_m = nn.Sequential(
                nn.LayerNorm(dse_dim),
                nn.Linear(dse_dim, max(dse_dim // 2, 32)),
                nn.GELU(),
                nn.Linear(max(dse_dim // 2, 32), 1),
            )
            nn.init.zeros_(self.eta_m[-1].weight)
            nn.init.zeros_(self.eta_m[-1].bias)

    def forward(self, x, priors=None):
        residual = self.attn(self.norm1(x))
        if self.use_stage1_step and priors is not None:
            eta = 1.0 + 0.1 * torch.tanh(self.eta_m(priors["r_dyn"]))
            residual = residual * eta[:, :, None, None]
        x = x + residual
        x = x + self.ffn(self.norm2(x))
        return x


class MIRAGEADECBlock(nn.Module):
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
        self.core = MIRAGECoreBlock(
            dim,
            num_heads,
            ffn_expansion_factor,
            bias,
            layer_norm_type,
            use_stage1_step=True,
            dse_dim=dse_dim,
        )
        self.adec = ADECResidual(dim, dse_dim=dse_dim, num_degradations=num_degradations, bias=bias)

    def forward(self, x, priors):
        x = self.core(x, priors)
        return self.adec(x, priors)


class FeaturePromptSFT(nn.Module):
    """PWSFT-style HF modulation without condition-driven feature rewriting."""

    def __init__(self, dim, num_prompts=4):
        super().__init__()
        self.prompt = nn.Parameter(torch.randn(num_prompts, dim, 1, 1) * 0.02)
        self.weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, num_prompts, 1, bias=True),
        )
        self.prompt_conv = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.to_beta = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )
        self.to_gamma = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
        )

    def forward(self, z):
        _, _, h, w = z.shape
        alpha = torch.softmax(self.weight(z).flatten(1).float(), dim=1)
        alpha = alpha.to(z.dtype)
        prompt = torch.einsum("bm,mchw->bchw", alpha, self.prompt)
        prompt = self.prompt_conv(prompt.expand(-1, -1, h, w))
        beta = self.to_beta(prompt)
        gamma = torch.tanh(self.to_gamma(prompt).float()).to(z.dtype)
        dtype = beta.dtype
        beta_float = beta.float()
        scale = torch.sqrt(
            z.float().square().mean(dim=(1, 2, 3), keepdim=True) + 1e-6
        )
        beta = (
            scale * torch.tanh(beta_float / scale.clamp_min(1e-3))
        ).to(dtype)
        return gamma * z + beta + z


class WeightOnlyWaveSkipBlock(nn.Module):
    """WPB skip: PWSFT-style HF modulation + DSE-only HF weighting.

    LL refinement and PWSFT are feature-driven. DSE-Dyn only predicts reliability
    weights for LH/HL/HH, matching the CWP/WPB idea without letting prompts
    directly rewrite features from the global condition.
    """

    def __init__(self, dim, dse_dim=128):
        super().__init__()
        ll_layers = []
        for _ in range(4):
            ll_layers.extend([nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.GELU()])
        self.ll_refine = nn.Sequential(*ll_layers)

        self.pwsft_lh = FeaturePromptSFT(dim)
        self.pwsft_hl = FeaturePromptSFT(dim)
        self.pwsft_hh = FeaturePromptSFT(dim)
        self.omega_base = nn.Parameter(torch.ones(3))
        self.omega_mlp = nn.Sequential(
            nn.LayerNorm(dse_dim + 1),
            nn.Linear(dse_dim + 1, max(dim // 2, 32)),
            nn.GELU(),
            nn.Linear(max(dim // 2, 32), 3),
        )
        nn.init.zeros_(self.omega_mlp[-1].weight)
        nn.init.zeros_(self.omega_mlp[-1].bias)

    def forward(self, skip, priors):
        (ll, lh, hl, hh), size = haar_dwt(skip)
        ll = ll + self.ll_refine(ll)
        cond = torch.cat([priors["r_dyn"], priors["severity"]], dim=1)
        omega = torch.sigmoid(self.omega_base[None, :] + self.omega_mlp(cond))
        omega = omega[:, :, None, None]
        lh = self.pwsft_lh(lh) * omega[:, 0:1]
        hl = self.pwsft_hl(hl) * omega[:, 1:2]
        hh = self.pwsft_hh(hh) * omega[:, 2:3]
        return haar_idwt(ll, lh, hl, hh, output_size=size)


class RCFNetMADORC(nn.Module):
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
            dim * 8,
            heads[3],
            num_blocks[3],
            ffn_expansion_factor,
            bias,
            LayerNorm_type,
            dse_embed_dim,
            num_degradations,
        )

        self.reduce_dim_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.up4_3 = Upsample(dim * 4)
        self.waveskip_level3 = WeightOnlyWaveSkipBlock(dim * 4, dse_embed_dim)
        self.reduce_chan_level3 = nn.Conv2d(dim * 6, dim * 4, 1, bias=bias)
        self.decoder_level3 = self._make_adec_blocks(
            dim * 4,
            heads[2],
            num_blocks[2],
            ffn_expansion_factor,
            bias,
            LayerNorm_type,
            dse_embed_dim,
            num_degradations,
        )

        self.up3_2 = Upsample(dim * 4)
        self.waveskip_level2 = WeightOnlyWaveSkipBlock(dim * 2, dse_embed_dim)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.decoder_level2 = self._make_adec_blocks(
            dim * 2,
            heads[1],
            num_blocks[1],
            ffn_expansion_factor,
            bias,
            LayerNorm_type,
            dse_embed_dim,
            num_degradations,
        )

        self.up2_1 = Upsample(dim * 2)
        self.waveskip_level1 = WeightOnlyWaveSkipBlock(dim, dse_embed_dim)
        self.decoder_level1 = self._make_adec_blocks(
            dim * 2,
            heads[0],
            num_blocks[0],
            ffn_expansion_factor,
            bias,
            LayerNorm_type,
            dse_embed_dim,
            num_degradations,
        )
        self.refinement = self._make_core_blocks(
            dim * 2, heads[0], num_refinement_blocks, ffn_expansion_factor, bias, LayerNorm_type
        )
        self.output = nn.Conv2d(dim * 2, out_channels, 3, padding=1, bias=bias)

    @staticmethod
    def _make_core_blocks(dim, heads, num_blocks, ffn_expansion_factor, bias, layer_norm_type):
        return nn.ModuleList(
            [
                MIRAGECoreBlock(dim, heads, ffn_expansion_factor, bias, layer_norm_type)
                for _ in range(num_blocks)
            ]
        )

    @staticmethod
    def _make_adec_blocks(
        dim,
        heads,
        num_blocks,
        ffn_expansion_factor,
        bias,
        layer_norm_type,
        dse_dim,
        num_degradations,
    ):
        return nn.ModuleList(
            [
                MIRAGEADECBlock(
                    dim,
                    heads,
                    ffn_expansion_factor,
                    bias,
                    layer_norm_type,
                    dse_dim=dse_dim,
                    num_degradations=num_degradations,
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

        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self._run_core_blocks(self.encoder_level1, inp_enc_level1)

        enc1_padded, _, _ = _pad_to_even(out_enc_level1)
        inp_enc_level2 = self.down1_2(enc1_padded)
        out_enc_level2 = self._run_core_blocks(self.encoder_level2, inp_enc_level2)

        enc2_padded, _, _ = _pad_to_even(out_enc_level2)
        inp_enc_level3 = self.down2_3(enc2_padded)
        out_enc_level3 = self._run_core_blocks(self.encoder_level3, inp_enc_level3)

        enc3_padded, _, _ = _pad_to_even(out_enc_level3)
        inp_enc_level4 = self.down3_4(enc3_padded)
        latent = self._run_adec_blocks(self.latent, inp_enc_level4, priors)
        latent = self.reduce_dim_level3(latent)

        inp_dec_level3 = self.up4_3(latent)
        skip3 = self.waveskip_level3(out_enc_level3, priors)
        inp_dec_level3 = _crop_like(inp_dec_level3, skip3)
        inp_dec_level3 = torch.cat([inp_dec_level3, skip3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self._run_adec_blocks(self.decoder_level3, inp_dec_level3, priors)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        skip2 = self.waveskip_level2(out_enc_level2, priors)
        inp_dec_level2 = _crop_like(inp_dec_level2, skip2)
        inp_dec_level2 = torch.cat([inp_dec_level2, skip2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self._run_adec_blocks(self.decoder_level2, inp_dec_level2, priors)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        skip1 = self.waveskip_level1(out_enc_level1, priors)
        inp_dec_level1 = _crop_like(inp_dec_level1, skip1)
        inp_dec_level1 = torch.cat([inp_dec_level1, skip1], 1)
        out_dec_level1 = self._run_adec_blocks(self.decoder_level1, inp_dec_level1, priors)
        out_dec_level1 = self._run_core_blocks(self.refinement, out_dec_level1)
        restored = self.output(out_dec_level1)
        restored = _crop_like(restored, inp_img) + inp_img
        if return_priors:
            return restored, priors
        return restored


RCFNet = RCFNetMADORC
MIRAGE = RCFNetMADORC

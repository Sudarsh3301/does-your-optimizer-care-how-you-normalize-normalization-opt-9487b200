"""Minimal Llama-style decoder-only transformer with swappable normalization.

Normalization layers:
  - RMSNorm  : lossless rescaling   (reference)
  - Derf     : gamma * erf(alpha*x + s) + beta   (Chen et al. 2026)
  - DyT      : gamma * tanh(alpha*x) + beta       (Zhu et al. 2025)

All normalization scalar params (alpha, s, gamma, beta) and the bounded
forward pass are kept in float32 for stability, as in the paper.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Normalization layers
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6, sublayer="attn"):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(dim))
        # placeholder alpha so all norms expose .alpha for logging (constant 1)
        self.register_buffer("alpha", torch.ones(1), persistent=False)

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        out = out * self.gamma.float()
        return out.to(dt)


class Derf(nn.Module):
    """Dynamic Erf: gamma * erf(alpha*x + s) + beta. alpha per-sublayer scalar."""
    def __init__(self, dim, sublayer="attn", alpha_init=0.5):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.shift = nn.Parameter(torch.zeros(1))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        # diagnostics (updated each forward, read out by the trainer)
        self.last_input_std = 0.0
        self.last_sat_frac = 0.0

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        arg = self.alpha.float() * x + self.shift.float()
        with torch.no_grad():
            self.last_input_std = float(arg.std().detach().cpu())
            # "saturated": |erf(arg)| > 0.99  <=>  |arg| > 1.82
            self.last_sat_frac = float((arg.abs() > 1.82).float().mean().detach().cpu())
        out = self.gamma.float() * torch.erf(arg) + self.beta.float()
        return out.to(dt)


class DyT(nn.Module):
    """Dynamic Tanh: gamma * tanh(alpha*x) + beta. alpha per-sublayer scalar.
    Paper uses alpha_attn=0.5, alpha_ffn=0.3."""
    def __init__(self, dim, sublayer="attn", alpha_init=None):
        super().__init__()
        if alpha_init is None:
            alpha_init = 0.5 if sublayer == "attn" else 0.3
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.last_input_std = 0.0
        self.last_sat_frac = 0.0

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        arg = self.alpha.float() * x
        with torch.no_grad():
            self.last_input_std = float(arg.std().detach().cpu())
            # tanh 99% at |arg| > 2.65
            self.last_sat_frac = float((arg.abs() > 2.65).float().mean().detach().cpu())
        out = self.gamma.float() * torch.tanh(arg) + self.beta.float()
        return out.to(dt)


NORM_REGISTRY = {"rmsnorm": RMSNorm, "derf": Derf, "dyt": DyT}


def make_norm(kind, dim, sublayer):
    return NORM_REGISTRY[kind](dim, sublayer=sublayer)


# ---------------------------------------------------------------------------
# Rotary embeddings
# ---------------------------------------------------------------------------
def precompute_rope(head_dim, max_seq, base=10000.0, device="cpu"):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_seq, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D)
    T = x.shape[-2]
    cos = cos[:T].unsqueeze(0).unsqueeze(0)  # (1,1,T,D/2)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    out = torch.stack((out1, out2), dim=-1).flatten(-2)
    return out


# ---------------------------------------------------------------------------
# Attention (GQA) + SwiGLU MLP
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.rep = n_heads // n_kv_heads
        self.wq = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, dim, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
            v = v.repeat_interleave(self.rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, hidden, norm_kind, residual_scale=1.0):
        super().__init__()
        self.attn_norm = make_norm(norm_kind, dim, "attn")
        self.attn = Attention(dim, n_heads, n_kv_heads)
        self.ffn_norm = make_norm(norm_kind, dim, "ffn")
        self.mlp = SwiGLU(dim, hidden)
        self.rs = residual_scale

    def forward(self, x, cos, sin):
        x = x + self.rs * self.attn(self.attn_norm(x), cos, sin)
        x = x + self.rs * self.mlp(self.ffn_norm(x))
        return x


class Transformer(nn.Module):
    def __init__(self, vocab, dim=384, n_layers=6, n_heads=6, n_kv_heads=2,
                 hidden=1024, max_seq=512, norm_kind="rmsnorm", residual_scale=None,
                 emb_scale=None):
        super().__init__()
        self.norm_kind = norm_kind
        # Keep the pre-norm residual stream from growing out of erf/tanh's useful
        # regime: scale each residual branch by 1/sqrt(2*n_layers). RMSNorm is
        # scale-invariant so this is harmless for it; for Derf/DyT it keeps the
        # input to the bounded function from exploding at init (paper's regime).
        if residual_scale is None:
            residual_scale = (2.0 * n_layers) ** -0.5
        self.residual_scale = residual_scale
        # The residual stream starts as the *embedding* (init std 0.02), so without
        # rescaling erf input starts at ~0.01 (near-dead). Scale the embedding on
        # the input path only (lm_head stays unscaled) so the residual stream — and
        # thus erf's input — starts near unit scale (~1.5), i.e. in erf's USEFUL
        # regime. From there, AdamW keeps Derf near-useful while Muon's faster
        # weight growth over-saturates it (the paper's coupling). RMSNorm is
        # scale-invariant so emb_scale is harmless for it.
        if emb_scale is None:
            emb_scale = 1.5 / 0.02  # -> residual-stream std ~1.5 at init
        self.emb_scale = float(emb_scale)
        self.tok_emb = nn.Embedding(vocab, dim)
        self.blocks = nn.ModuleList([
            Block(dim, n_heads, n_kv_heads, hidden, norm_kind, residual_scale)
            for _ in range(n_layers)
        ])
        self.final_norm = make_norm(norm_kind, dim, "attn")
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # tie
        cos, sin = precompute_rope(dim // n_heads, max_seq)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok_emb(idx) * self.emb_scale
        for blk in self.blocks:
            x = blk(x, self.rope_cos, self.rope_sin)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def alpha_trajectory(self):
        """Return per-block alpha scalars (attn_norm.alpha) as a list of floats."""
        out = []
        for i, blk in enumerate(self.blocks):
            a = blk.attn_norm.alpha
            out.append(float(a.detach().float().mean().cpu()))
        return out

    def diagnostics(self):
        """Per-block erf/tanh input std and saturation fraction (ffn_norm),
        captured on the most recent forward. Empty for RMSNorm."""
        std, sat = [], []
        for blk in self.blocks:
            n = blk.ffn_norm
            if hasattr(n, "last_input_std"):
                std.append(n.last_input_std)
                sat.append(n.last_sat_frac)
        return std, sat

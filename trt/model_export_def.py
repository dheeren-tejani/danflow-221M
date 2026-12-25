"""
model_export_def.py
Exact architecture definitions for:
  - TagEncoder (runs once on CPU in FP32)
  - UNetReference (exact copy of train.py for ground-truth verification)
  - UNetTRTExport (strongly-typed mixed-precision FP16/BF16 + FP32 module for TensorRT 11.5)
"""
from __future__ import annotations

import gc
import json
import math
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Constants matching train.py / train_finetune.py
FLUX_SHIFT_FACTOR   = 0.1159
FLUX_SCALING_FACTOR = 0.3611
LATENT_CHANNELS     = 16
BUCKET_DIMS = {
    0: (384, 704),   # 9:16  -> latent (88, 48)
    1: (448, 576),   # 3:4   -> latent (72, 56)
    2: (512, 512),   # 1:1   -> latent (64, 64)
    3: (576, 448),   # 4:3   -> latent (56, 72)
    4: (704, 384),   # 16:9  -> latent (48, 88)
}
BUCKET_LATENT_HW = {
    b: (h // 8, w // 8) for b, (w, h) in BUCKET_DIMS.items()
}
AR_TO_BUCKET = {"9:16": 0, "3:4": 1, "1:1": 2, "4:3": 3, "16:9": 4}
BUCKET_TO_AR = {v: k for k, v in AR_TO_BUCKET.items()}

LATENT_H            = 72   # Bucket 1 (448x576) // 8 (default fallback)
LATENT_W            = 56
NUM_TRAIN_TIMESTEPS = 1000
TIME_SHIFT          = 1.5  # Aesthetic 5-bucket fine-tune default (use 2.0 for 0-800k pretrain)
TAG_MAX_LEN         = 96


class ModelConfig:
    in_channels      = LATENT_CHANNELS
    out_channels     = LATENT_CHANNELS
    model_channels   = 192
    channel_mult     = (1, 2, 2, 4)
    num_res_blocks   = 2
    attention_levels = (1, 2, 3)
    num_heads        = 8
    context_dim      = 768
    dropout          = 0.0
    tag_dim          = 768
    tag_tf_layers    = 2
    tag_tf_heads     = 8
    tag_max_len      = TAG_MAX_LEN


# =============================================================================
# TAG ENCODER & PROMPT UTILS (Exact match to train.py)
# =============================================================================
class TagEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 768, layers: int = 2, heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 4,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu",
        )
        self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = ids.eq(0)                       # (B, N) bool
        x = self.emb(ids)
        x = self.tf(x, src_key_padding_mask=pad)
        x = self.norm(x)
        mask = (~pad)[:, None, None, :]       # (B, 1, 1, N) bool: True = keep
        return x, mask


def parse_prompt_to_ids(prompt: str, vocab: Dict[str, int], max_len: int = TAG_MAX_LEN) -> torch.Tensor:
    raw = [t.strip().lower().replace(" ", "_") for t in prompt.split(",") if t.strip()]
    seen = set()
    ids = []
    for t in raw:
        if t in seen:
            continue
        seen.add(t)
        if t in vocab:
            ids.append(vocab[t])
    if not ids:
        return torch.tensor([1], dtype=torch.long)
    return torch.tensor(ids[:max_len], dtype=torch.long)


def collate_tag_ids(ids_list: List[torch.Tensor], pad_id: int = 0) -> torch.Tensor:
    maxn = max(int(t.numel()) for t in ids_list)
    maxn = max(8, ((maxn + 7) // 8) * 8)      # multiple of 8, min 8, max 96
    maxn = min(maxn, TAG_MAX_LEN)
    B = len(ids_list)
    out = torch.full((B, maxn), pad_id, dtype=torch.long)
    for i, t in enumerate(ids_list):
        L = min(t.numel(), maxn)
        out[i, :L] = t[:L]
    return out


@torch.no_grad()
def encode_prompts_cpu(
    tag_encoder: TagEncoder,
    vocab: Dict[str, int],
    prompts: List[str],
    guidance_scale: float = 5.0,
    negative_prompts: Optional[List[str]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Encodes positive (and optional negative) prompts on CPU in FP32 (<3 ms, 0 MB VRAM).
    - If negative_prompts is None or an entry is empty "", uses the learned [null] token (id=1).
    - If negative_prompts has 1 item and prompts has N items, broadcasts it to all N images.
    """
    tag_encoder.eval()
    pos_id_list = [parse_prompt_to_ids(p, vocab) for p in prompts]

    if guidance_scale > 1.0:
        if negative_prompts is None:
            neg_id_list = [torch.tensor([1], dtype=torch.long) for _ in prompts]
        else:
            if len(negative_prompts) == 1 and len(prompts) > 1:
                negative_prompts = negative_prompts * len(prompts)
            assert len(negative_prompts) == len(prompts), (
                f"Got {len(negative_prompts)} negative prompts for {len(prompts)} positive prompts!"
            )
            neg_id_list = [
                parse_prompt_to_ids(np_str, vocab) if (np_str and np_str.strip()) else torch.tensor([1], dtype=torch.long)
                for np_str in negative_prompts
            ]

        # Collate [neg..., pos...] together so both halves share one padded seq_len N (<= 96)
        all_ids = collate_tag_ids(neg_id_list + pos_id_list)
        ctx, bmask = tag_encoder(all_ids)
        ctx = ctx.contiguous()
        bmask = bmask.contiguous()
    else:
        pos_ids = collate_tag_ids(pos_id_list)
        ctx, bmask = tag_encoder(pos_ids)
        ctx = ctx.contiguous()
        bmask = bmask.contiguous()

    attn_bias = torch.where(bmask, 0.0, -1e9).to(torch.float32).contiguous()
    return ctx, bmask, attn_bias


# =============================================================================
# REFERENCE UNET (Exact copy of train.py for ground-truth parity verification)
# =============================================================================
class TimestepEmbeddingRef(nn.Module):
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim, self.max_period = dim, max_period

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(self.max_period)
            * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float()[:, None] * freqs[None]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class SelfAttentionRef(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h).view(B, 3, self.n_heads, self.hd, H * W).permute(1, 0, 2, 4, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = F.rms_norm(q, (self.hd,), self.q_norm.weight.to(q.dtype), 1e-6)
        k = F.rms_norm(k, (self.hd,), self.k_norm.weight.to(k.dtype), 1e-6)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.proj(out)


class CrossAttentionRef(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.norm = nn.GroupNorm(32, channels)
        self.to_q = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_k = nn.Linear(context_dim, channels, bias=False)
        self.to_v = nn.Linear(context_dim, channels, bias=False)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_mask=None) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        q = self.to_q(h).view(B, self.n_heads, self.hd, H * W).permute(0, 1, 3, 2)
        k = self.to_k(context).view(B, -1, self.n_heads, self.hd).permute(0, 2, 1, 3)
        v = self.to_v(context).view(B, -1, self.n_heads, self.hd).permute(0, 2, 1, 3)
        q = F.rms_norm(q, (self.hd,), self.q_norm.weight.to(q.dtype), 1e-6)
        k = F.rms_norm(k, (self.hd,), self.k_norm.weight.to(k.dtype), 1e-6)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        return x + self.to_out(out)


class SpatialTransformerRef(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.self_attn = SelfAttentionRef(channels, num_heads)
        self.cross_attn = CrossAttentionRef(channels, context_dim, num_heads)

    def forward(self, x, context=None, attn_mask=None):
        x = self.self_attn(x)
        if context is not None:
            x = self.cross_attn(x, context, attn_mask)
        return x


class ResBlockRef(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, t_emb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.t_mlp(t_emb)[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return h + self.skip(x)


class UNetReference(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        t_dim = cfg.model_channels * 4
        self.time_embed = nn.Sequential(
            TimestepEmbeddingRef(cfg.model_channels),
            nn.Linear(cfg.model_channels, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.conv_in = nn.Conv2d(cfg.in_channels, cfg.model_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        chs, now_ch = [cfg.model_channels], cfg.model_channels
        for level, mult in enumerate(cfg.channel_mult):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks):
                blk = nn.ModuleList([ResBlockRef(now_ch, out_ch, t_dim, cfg.dropout)])
                blk.append(
                    SpatialTransformerRef(out_ch, cfg.context_dim, cfg.num_heads)
                    if level in cfg.attention_levels else None
                )
                self.down_blocks.append(blk)
                now_ch = out_ch
                chs.append(now_ch)
            if level != len(cfg.channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([nn.Conv2d(now_ch, now_ch, 3, stride=2, padding=1), None]))
                chs.append(now_ch)

        self.mid1 = ResBlockRef(now_ch, now_ch, t_dim, cfg.dropout)
        self.mid_attn = SpatialTransformerRef(now_ch, cfg.context_dim, cfg.num_heads)
        self.mid2 = ResBlockRef(now_ch, now_ch, t_dim, cfg.dropout)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mult))):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks + 1):
                blk = nn.ModuleList([ResBlockRef(now_ch + chs.pop(), out_ch, t_dim, cfg.dropout)])
                blk.append(
                    SpatialTransformerRef(out_ch, cfg.context_dim, cfg.num_heads)
                    if level in cfg.attention_levels else None
                )
                self.up_blocks.append(blk)
                now_ch = out_ch
            if level != 0:
                self.up_blocks.append(nn.ModuleList([nn.ConvTranspose2d(now_ch, now_ch, 4, stride=2, padding=1), None]))

        self.out = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            nn.SiLU(),
            nn.Conv2d(now_ch, cfg.out_channels, 3, padding=1),
        )

    def forward(self, x, t, context, attn_mask):
        t_emb = self.time_embed(t)
        h = self.conv_in(x)
        skips = [h]
        for blk, attn in self.down_blocks:
            if isinstance(blk, nn.Conv2d):
                h = blk(h)
            else:
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, context, attn_mask)
            skips.append(h)
        h = self.mid1(h, t_emb)
        h = self.mid_attn(h, context, attn_mask)
        h = self.mid2(h, t_emb)
        for blk, attn in self.up_blocks:
            if isinstance(blk, nn.ConvTranspose2d):
                h = blk(h)
            else:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, context, attn_mask)
        return self.out(h)


# =============================================================================
# STRONGLY-TYPED MIXED-PRECISION EXPORT UNET (For TensorRT 11.5)
# =============================================================================
class TimestepEmbeddingExport(nn.Module):
    """Exact same math as TimestepEmbeddingRef, with constant freqs buffer."""
    def __init__(self, dim: int, max_period: int = 10000):
        super().__init__()
        self.dim, self.max_period = dim, max_period
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
        )
        # persistent=False keeps state_dict() 100% identical to train.py
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        args = t.float()[:, None] * self.freqs[None, :]
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class SelfAttentionExport(nn.Module):
    """
    FP16/BF16 projections & matmuls; FP32 GroupNorm, FP32 RMSNorm (with 1/sqrt(d)
    pre-scaling to prevent FP16 QK^T overflow), and FP32 Softmax.
    """
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.norm = nn.GroupNorm(32, channels)
        self.qkv = nn.Conv2d(channels, channels * 3, 1)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.proj = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        low_dtype = x.dtype

        # GroupNorm in FP32 -> cast to low_dtype
        h = self.norm(x.float()).to(low_dtype)
        q, k, v = self.qkv(h).chunk(3, dim=1)
        q = q.reshape(B, self.n_heads, self.hd, H * W).transpose(2, 3)
        k = k.reshape(B, self.n_heads, self.hd, H * W).transpose(2, 3)
        v = v.reshape(B, self.n_heads, self.hd, H * W).transpose(2, 3)

        # Explicit FP32 RMSNorm (universal ONNX ops + zero x^2 overflow)
        qf = q.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.q_norm.weight
        q = (qf * self.scale).to(low_dtype)

        kf = k.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.k_norm.weight
        k = kf.to(low_dtype)

        # FP16 Tensor Core GEMM -> FP32 Softmax -> FP16 Tensor Core GEMM
        scores = torch.matmul(q, k.transpose(-2, -1)).float()
        probs = torch.softmax(scores, dim=-1).to(low_dtype)
        out = torch.matmul(probs, v)

        out = out.transpose(2, 3).reshape(B, C, H, W)
        return x + self.proj(out)


class CrossAttentionExport(nn.Module):
    """
    Same mixed-precision guarantees as SelfAttentionExport, using an additive
    FP32 attn_bias (0.0 for valid tokens, -1e9 for pad) instead of bool mask.
    """
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.n_heads = num_heads
        self.hd = channels // num_heads
        self.scale = 1.0 / math.sqrt(self.hd)
        self.norm = nn.GroupNorm(32, channels)
        self.to_q = nn.Conv2d(channels, channels, 1, bias=False)
        self.to_k = nn.Linear(context_dim, channels, bias=False)
        self.to_v = nn.Linear(context_dim, channels, bias=False)
        self.q_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.hd, eps=1e-6)
        self.to_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = context.shape[1]
        low_dtype = x.dtype

        h = self.norm(x.float()).to(low_dtype)
        q = self.to_q(h).reshape(B, self.n_heads, self.hd, H * W).transpose(2, 3)
        k = self.to_k(context).reshape(B, N, self.n_heads, self.hd).transpose(1, 2)
        v = self.to_v(context).reshape(B, N, self.n_heads, self.hd).transpose(1, 2)

        qf = q.float()
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.q_norm.weight
        q = (qf * self.scale).to(low_dtype)

        kf = k.float()
        kf = kf * torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.k_norm.weight
        k = kf.to(low_dtype)

        scores = torch.matmul(q, k.transpose(-2, -1)).float()
        scores = scores + attn_bias
        probs = torch.softmax(scores, dim=-1).to(low_dtype)
        out = torch.matmul(probs, v)

        out = out.transpose(2, 3).reshape(B, C, H, W)
        return x + self.to_out(out)


class SpatialTransformerExport(nn.Module):
    def __init__(self, channels: int, context_dim: int, num_heads: int = 8):
        super().__init__()
        self.self_attn = SelfAttentionExport(channels, num_heads)
        self.cross_attn = CrossAttentionExport(channels, context_dim, num_heads)

    def forward(self, x: torch.Tensor, context: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
        x = self.self_attn(x)
        x = self.cross_attn(x, context, attn_bias)
        return x


class ResBlockExport(nn.Module):
    """FP32 GroupNorm + SiLU, FP16/BF16 Convs & time projection."""
    def __init__(self, in_ch: int, out_ch: int, t_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.SiLU(), nn.Linear(t_dim, out_ch))
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        low_dtype = x.dtype
        h = F.silu(self.norm1(x.float())).to(low_dtype)
        h = self.conv1(h)
        h = h + self.t_mlp(t_emb)[:, :, None, None]
        h = F.silu(self.norm2(h.float())).to(low_dtype)
        h = self.conv2(h)
        return h + self.skip(x)


class UNetTRTExport(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig(), low_dtype: torch.dtype = torch.float16):
        super().__init__()
        self.low_dtype = low_dtype
        t_dim = cfg.model_channels * 4

        self.time_embed = nn.Sequential(
            TimestepEmbeddingExport(cfg.model_channels),
            nn.Linear(cfg.model_channels, t_dim),
            nn.SiLU(),
            nn.Linear(t_dim, t_dim),
        )
        self.conv_in = nn.Conv2d(cfg.in_channels, cfg.model_channels, 3, padding=1)

        self.down_blocks = nn.ModuleList()
        chs, now_ch = [cfg.model_channels], cfg.model_channels
        for level, mult in enumerate(cfg.channel_mult):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks):
                blk = nn.ModuleList([ResBlockExport(now_ch, out_ch, t_dim, cfg.dropout)])
                blk.append(
                    SpatialTransformerExport(out_ch, cfg.context_dim, cfg.num_heads)
                    if level in cfg.attention_levels else None
                )
                self.down_blocks.append(blk)
                now_ch = out_ch
                chs.append(now_ch)
            if level != len(cfg.channel_mult) - 1:
                self.down_blocks.append(nn.ModuleList([nn.Conv2d(now_ch, now_ch, 3, stride=2, padding=1), None]))
                chs.append(now_ch)

        self.mid1 = ResBlockExport(now_ch, now_ch, t_dim, cfg.dropout)
        self.mid_attn = SpatialTransformerExport(now_ch, cfg.context_dim, cfg.num_heads)
        self.mid2 = ResBlockExport(now_ch, now_ch, t_dim, cfg.dropout)

        self.up_blocks = nn.ModuleList()
        for level, mult in reversed(list(enumerate(cfg.channel_mult))):
            out_ch = cfg.model_channels * mult
            for _ in range(cfg.num_res_blocks + 1):
                blk = nn.ModuleList([ResBlockExport(now_ch + chs.pop(), out_ch, t_dim, cfg.dropout)])
                blk.append(
                    SpatialTransformerExport(out_ch, cfg.context_dim, cfg.num_heads)
                    if level in cfg.attention_levels else None
                )
                self.up_blocks.append(blk)
                now_ch = out_ch
            if level != 0:
                self.up_blocks.append(nn.ModuleList([nn.ConvTranspose2d(now_ch, now_ch, 4, stride=2, padding=1), None]))

        self.out = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            nn.SiLU(),
            nn.Conv2d(now_ch, cfg.out_channels, 3, padding=1),
        )

    def cast_mixed_precision(self) -> "UNetTRTExport":
        """
        Applies strongly-typed mixed precision directly to PyTorch modules:
          - FP16/BF16: Conv2d, ConvTranspose2d, Linear inside trunk
          - FP32     : time_embed, GroupNorm, RMSNorm, final out head
        """
        self.float()
        if self.low_dtype != torch.float32:
            fp16_parents = [
                self.conv_in, self.down_blocks,
                self.mid1, self.mid_attn, self.mid2,
                self.up_blocks,
            ]
            for parent in fp16_parents:
                for m in parent.modules():
                    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                        m.to(self.low_dtype)
        # Double-lock sensitive layers to FP32
        self.time_embed.float()
        self.out.float()
        for m in self.modules():
            if isinstance(m, (nn.GroupNorm, nn.RMSNorm)):
                m.float()
        return self

    def forward(
        self,
        x: torch.Tensor,         # (B, 16, 72, 56) float32
        t: torch.Tensor,         # (B,)            float32
        context: torch.Tensor,   # (B, N, 768)     float32
        attn_bias: torch.Tensor, # (B, 1, 1, N)    float32
    ) -> torch.Tensor:
        t_emb = self.time_embed(t).to(self.low_dtype)
        ctx = context.to(self.low_dtype)
        h = self.conv_in(x.to(self.low_dtype))
        skips = [h]

        for blk, attn in self.down_blocks:
            if isinstance(blk, nn.Conv2d):
                h = blk(h)
            else:
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, ctx, attn_bias)
            skips.append(h)

        h = self.mid1(h, t_emb)
        h = self.mid_attn(h, ctx, attn_bias)
        h = self.mid2(h, t_emb)

        for blk, attn in self.up_blocks:
            if isinstance(blk, nn.ConvTranspose2d):
                h = blk(h)
            else:
                h = torch.cat([h, skips.pop()], dim=1)
                h = blk(h, t_emb)
                if attn is not None:
                    h = attn(h, ctx, attn_bias)

        # Final velocity head runs in full FP32
        return self.out(h.float())


# =============================================================================
# CHECKPOINT LOADING (Extracts EMA weights safely & validates zero NaNs)
# =============================================================================
def load_split_ema_state_dicts(
    ckpt_path: str,
    use_ema: bool = True,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], int]:
    """
    Loads checkpoint on CPU, extracts ema_state_dict (or model_state_dict),
    immediately frees optimizer state to save RAM, and splits into
    (unet_sd, tag_encoder_sd, global_step).
    """
    print(f"[ckpt] Loading {ckpt_path} on CPU...")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    step = int(ckpt.get("step", -1))

    if use_ema and ckpt.get("ema_state_dict") is not None:
        raw_sd = ckpt["ema_state_dict"]
        print(f"[ckpt] Using EMA weights (step={step:,})")
    else:
        raw_sd = ckpt["model_state_dict"]
        print(f"[ckpt] WARNING: Using RAW model_state_dict (step={step:,})")

    # Strip _orig_mod. if saved from torch.compile, detach & move to FP32 CPU
    unet_sd: Dict[str, torch.Tensor] = {}
    tag_sd: Dict[str, torch.Tensor] = {}

    max_abs = 0.0
    max_key = ""
    for k, v in raw_sd.items():
        clean_k = k.replace("_orig_mod.", "", 1)
        t = v.detach().float().cpu()
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite weight detected in checkpoint tensor '{clean_k}'!")
        m = float(t.abs().max().item())
        if m > max_abs:
            max_abs = m
            max_key = clean_k
        if clean_k.startswith("tag_encoder."):
            tag_sd[clean_k[len("tag_encoder."):]] = t
        else:
            unet_sd[clean_k] = t

    del ckpt, raw_sd
    gc.collect()

    print(f"[ckpt] Split complete: {len(unet_sd)} UNet tensors, {len(tag_sd)} TagEncoder tensors.")
    print(f"[ckpt] Max |weight| = {max_abs:.4f} (in '{max_key}')")
    if max_abs > 60000.0:
        print("  WARNING: A weight exceeds FP16 range (65504)! Consider exporting with --precision bf16.")
    return unet_sd, tag_sd, step


def load_tag_encoder_and_vocab(ckpt_path: str, vocab_path: str, use_ema: bool = True):
    with open(vocab_path, "r", encoding="utf-8") as f:
        vocab = json.load(f)
    unet_sd, tag_sd, step = load_split_ema_state_dicts(ckpt_path, use_ema=use_ema)
    cfg = ModelConfig()
    tag_encoder = TagEncoder(
        vocab_size=len(vocab),
        dim=cfg.tag_dim,
        layers=cfg.tag_tf_layers,
        heads=cfg.tag_tf_heads,
        dropout=0.0,
    )
    tag_encoder.load_state_dict(tag_sd, strict=True)
    tag_encoder.eval()
    return unet_sd, tag_encoder, vocab, step
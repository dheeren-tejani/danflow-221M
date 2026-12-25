"""
schemas.py — Strict request/response schemas matching the DanFlow 221M React frontend.
Supports all 5 aspect-ratio buckets (9:16, 3:4, 1:1, 4:3, 16:9).
"""
from __future__ import annotations

from typing import List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

try:
    from trt.model_export_def import (
        AR_TO_BUCKET,
        BUCKET_DIMS,
        BUCKET_TO_AR,
        TIME_SHIFT,
    )
except ImportError:
    BUCKET_DIMS = {
        0: (384, 704),
        1: (448, 576),
        2: (512, 512),
        3: (576, 448),
        4: (704, 384),
    }
    AR_TO_BUCKET = {"9:16": 0, "3:4": 1, "1:1": 2, "4:3": 3, "16:9": 4}
    BUCKET_TO_AR = {v: k for k, v in AR_TO_BUCKET.items()}
    TIME_SHIFT = 1.5

DIMS_TO_BUCKET = {dims: b_id for b_id, dims in BUCKET_DIMS.items()}
DEFAULT_BUCKET_ID = 1  # 3:4 (448x576)

AspectRatioLiteral = Literal["9:16", "3:4", "1:1", "4:3", "16:9"]


class GenerateStreamRequest(BaseModel):
    prompt: str = Field(..., min_length=1, description="Comma-separated Danbooru tags")
    negative_prompt: str = Field(
        default="",
        description="Optional negative tags; empty uses learned [null] token",
    )
    aspect_ratio: Optional[AspectRatioLiteral] = Field(
        default=None,
        description="Target aspect ratio ('9:16', '3:4', '1:1', '4:3', '16:9')",
    )
    bucket_id: Optional[int] = Field(
        default=None,
        ge=0,
        le=4,
        description="Bucket index matching BUCKET_DIMS (0..4)",
    )
    width: Optional[int] = Field(default=None, ge=64, le=2048)
    height: Optional[int] = Field(default=None, ge=64, le=2048)
    num_images: int = Field(default=4, ge=1, le=4)
    steps: int = Field(default=50, ge=1, le=100)
    cfg_scale: float = Field(default=5.0, ge=1.0, le=15.0)
    time_shift: float = Field(default=TIME_SHIFT, ge=1.0, le=4.0)
    seed: int = Field(default=42, ge=0, le=4294967295)
    live_preview: bool = Field(default=True)
    preview_every: int = Field(default=2, ge=0, le=50)

    @model_validator(mode="after")
    def resolve_and_validate_bucket(self) -> "GenerateStreamRequest":
        if (self.width is None) != (self.height is None):
            raise ValueError("Both 'width' and 'height' must be provided together.")

        resolved_bucket: Optional[int] = None

        if self.bucket_id is not None:
            if self.bucket_id not in BUCKET_DIMS:
                raise ValueError(f"Invalid bucket_id={self.bucket_id}. Expected one of {sorted(BUCKET_DIMS)}.")
            resolved_bucket = self.bucket_id

        if self.aspect_ratio is not None:
            ar_bucket = AR_TO_BUCKET[self.aspect_ratio]
            if resolved_bucket is not None and resolved_bucket != ar_bucket:
                raise ValueError(
                    f"Conflicting bucket_id={resolved_bucket} ({BUCKET_TO_AR[resolved_bucket]}) "
                    f"and aspect_ratio='{self.aspect_ratio}' (bucket {ar_bucket})."
                )
            resolved_bucket = ar_bucket

        if self.width is not None and self.height is not None:
            dims = (self.width, self.height)
            dim_bucket = DIMS_TO_BUCKET.get(dims)
            if dim_bucket is None:
                valid_str = ", ".join(f"{BUCKET_TO_AR[b]}={w}x{h}" for b, (w, h) in sorted(BUCKET_DIMS.items()))
                raise ValueError(f"Unsupported dimensions {self.width}x{self.height}. Valid buckets: {valid_str}.")
            if resolved_bucket is not None and resolved_bucket != dim_bucket:
                exp_w, exp_h = BUCKET_DIMS[resolved_bucket]
                raise ValueError(
                    f"Dimensions {self.width}x{self.height} do not match bucket {resolved_bucket} "
                    f"({BUCKET_TO_AR[resolved_bucket]}, expected {exp_w}x{exp_h})."
                )
            resolved_bucket = dim_bucket

        if resolved_bucket is None:
            resolved_bucket = DEFAULT_BUCKET_ID

        exp_w, exp_h = BUCKET_DIMS[resolved_bucket]
        self.bucket_id = resolved_bucket
        self.aspect_ratio = BUCKET_TO_AR[resolved_bucket]  # type: ignore[assignment]
        self.width = exp_w
        self.height = exp_h
        return self


class CompleteResponse(BaseModel):
    elapsed_ms: int
    seeds: List[int]
    format: Literal["png", "jpeg", "webp"] = "png"
    images: List[str]
    width: Optional[int] = None
    height: Optional[int] = None
    aspect_ratio: Optional[str] = None
    bucket_id: Optional[int] = None


class TagValidationResponse(BaseModel):
    kept: List[str]
    dropped: List[str]
    total_valid: int
    truncated_count: int


class BucketInfo(BaseModel):
    bucket_id: int
    aspect_ratio: str
    width: int
    height: int
    latent_h: int
    latent_w: int
    max_batch: int


class HealthResponse(BaseModel):
    status: Literal["ready", "busy"]
    gpu_name: Optional[str] = None
    vram_allocated_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    max_unet_batch: int
    split_cfg_default: bool
    vocab_size: int
    native_width: int
    native_height: int
    default_time_shift: float = TIME_SHIFT
    supported_buckets: List[BucketInfo] = Field(default_factory=list)

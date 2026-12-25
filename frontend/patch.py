#!/usr/bin/env python3
"""
Robust patch script for FLOW-221 frontend:
- Adds 5-bucket aspect ratio support (9:16, 3:4, 1:1, 4:3, 16:9)
- Fixes UI contrast, tooltip clipping, redundant preview toggle, and motion polish
- Fixes LightBox.tsx casing, cancel/error grid wipe, seed backspace/overflow, and Ctrl+Enter guard

Place this file beside `src/` and run:
    python apply_patch.py --dry-run
    python apply_patch.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

FILES: dict[str, str] = {}

FILES["src/api/types.ts"] = r"""export type AspectRatioId = '9:16' | '3:4' | '1:1' | '4:3' | '16:9';
export type BucketId = 0 | 1 | 2 | 3 | 4;

export interface AspectRatioConfig {
  id: AspectRatioId;
  bucketId: BucketId;
  label: string;
  width: number;
  height: number;
}

export const ASPECT_RATIOS: Record<AspectRatioId, AspectRatioConfig> = {
  '9:16': { id: '9:16', bucketId: 0, label: '9:16', width: 384, height: 704 },
  '3:4': { id: '3:4', bucketId: 1, label: '3:4', width: 448, height: 576 },
  '1:1': { id: '1:1', bucketId: 2, label: '1:1', width: 512, height: 512 },
  '4:3': { id: '4:3', bucketId: 3, label: '4:3', width: 576, height: 448 },
  '16:9': { id: '16:9', bucketId: 4, label: '16:9', width: 704, height: 384 },
};

export const ASPECT_RATIO_LIST: AspectRatioConfig[] = [
  ASPECT_RATIOS['9:16'],
  ASPECT_RATIOS['3:4'],
  ASPECT_RATIOS['1:1'],
  ASPECT_RATIOS['4:3'],
  ASPECT_RATIOS['16:9'],
];

export const DEFAULT_ASPECT_RATIO: AspectRatioId = '3:4';
export const NATIVE_WIDTH = ASPECT_RATIOS[DEFAULT_ASPECT_RATIO].width;
export const NATIVE_HEIGHT = ASPECT_RATIOS[DEFAULT_ASPECT_RATIO].height;
export const BATCH_SIZE = 4;
export const MAX_DANBOORU_TAGS = 96;
export const MAX_SEED = 4294967295; // 2^32 - 1
export const MAX_BASE_SEED = MAX_SEED - (BATCH_SIZE - 1);

export type PreviewCadence = 2 | 5;

export interface GenerationParams {
  prompt: string;
  negativePrompt: string;
  aspectRatio: AspectRatioId;
  steps: number;
  cfgScale: number;
  timeShift: number;
  seed: number;
  seedLocked: boolean;
  livePreview: boolean;
  previewEvery: PreviewCadence;
}

export interface GenerateStreamRequest {
  prompt: string;
  negative_prompt: string;
  aspect_ratio: AspectRatioId;
  bucket_id: BucketId;
  width: number;
  height: number;
  num_images: 4;
  steps: number;
  cfg_scale: number;
  time_shift: number;
  seed: number;
  live_preview: boolean;
  preview_every: number;
}

export type StreamPhase = 'encoding' | 'denoising' | 'decoding';
export type GenerationPhase = 'idle' | StreamPhase | 'complete' | 'error';
export type ConnectionStatus = 'ready' | 'generating' | 'offline' | 'mock';

export interface StartEventPayload {
  job_id: string;
  seeds: number[];
  total_steps: number;
  width: number;
  height: number;
}

export interface StatusEventPayload {
  phase: StreamPhase;
  message: string;
}

export interface ProgressEventPayload {
  step: number;
  total_steps: number;
  t: number;
  elapsed_ms: number;
  eta_ms: number;
}

export interface PreviewEventPayload {
  step: number;
  total_steps: number;
  t: number;
  format: 'jpeg' | 'webp' | 'png';
  images: string[];
}

export interface CompleteEventPayload {
  elapsed_ms: number;
  seeds: number[];
  format: 'png' | 'jpeg' | 'webp';
  images: string[];
}

export interface ErrorEventPayload {
  message: string;
}

export interface StreamCallbacks {
  onStart: (data: StartEventPayload) => void;
  onStatus: (data: StatusEventPayload) => void;
  onProgress: (data: ProgressEventPayload) => void;
  onPreview: (data: PreviewEventPayload) => void;
  onComplete: (data: CompleteEventPayload) => void;
  onError: (data: ErrorEventPayload) => void;
}

export interface RunMetadata {
  jobId: string | null;
  prompt: string;
  negativePrompt: string;
  aspectRatio: AspectRatioId;
  bucketId: BucketId;
  steps: number;
  cfgScale: number;
  timeShift: number;
  seeds: number[];
  width: number;
  height: number;
}

export interface GenerationState {
  phase: GenerationPhase;
  statusMessage: string;
  step: number;
  totalSteps: number;
  t: number;
  elapsedMs: number;
  etaMs: number;
  images: (string | null)[];
  isComplete: boolean;
  errorMessage: string | null;
  activeRunMeta: RunMetadata | null;
}

export interface ToastNotice {
  id: number;
  message: string;
  tone: 'accent' | 'danger';
}
"""

FILES["src/api/mockStream.ts"] = r"""import {
  NATIVE_HEIGHT,
  NATIVE_WIDTH,
  type GenerateStreamRequest,
  type StreamCallbacks,
} from './types';

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Exact Flow-Matching time-shift warp: t = u / (shift - (shift - 1) * u)
 * Example: at step 14/50 (u = 0.28) with time_shift = 2.0 -> t = 0.163.
 */
export function shiftedFlowTime(u: number, timeShift: number): number {
  const clamped = Math.max(0, Math.min(1, u));
  return clamped / (timeShift - (timeShift - 1) * clamped);
}

interface MockPalette {
  bgTop: string;
  bgBot: string;
  glow: string;
  hair: string;
  accent: string;
  outfit: string;
  skin: string;
  isMono?: boolean;
  isRain?: boolean;
  isSunlit?: boolean;
}

function extractPalette(prompt: string, rng: () => number): MockPalette {
  const p = prompt.toLowerCase();
  if (p.includes('monochrome') || p.includes('greyscale') || p.includes('ink')) {
    return {
      bgTop: '#1E2025',
      bgBot: '#0F1013',
      glow: '#D6D9E0',
      hair: '#14161A',
      accent: '#B9BEC9',
      outfit: '#262932',
      skin: '#DCDCE0',
      isMono: true,
    };
  }
  if (p.includes('rain') || p.includes('dusk') || p.includes('night')) {
    return {
      bgTop: '#162033',
      bgBot: '#0D111C',
      glow: '#E4A865',
      hair: '#1B2030',
      accent: '#6E91C4',
      outfit: '#1E2A40',
      skin: '#F0D5C5',
      isRain: true,
    };
  }
  if (p.includes('golden') || p.includes('sunlit') || p.includes('blonde')) {
    return {
      bgTop: '#2E2722',
      bgBot: '#181513',
      glow: '#F2C98A',
      hair: '#D6B172',
      accent: '#D4AF6A',
      outfit: '#EAE5DC',
      skin: '#F6DDD0',
      isSunlit: true,
    };
  }
  const warmShift = rng() > 0.5;
  return {
    bgTop: warmShift ? '#222126' : '#1B2029',
    bgBot: '#111318',
    glow: warmShift ? '#E6BC86' : '#8BA4CC',
    hair: '#171922',
    accent: p.includes('blue eyes') ? '#6E98D4' : '#D9A773',
    outfit: '#E6E7EB',
    skin: '#F4DBD0',
  };
}

function renderTargetArtwork(
  seed: number,
  prompt: string,
  width: number,
  height: number
): HTMLCanvasElement {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d')!;
  const rng = mulberry32(seed + 1337);
  const pal = extractPalette(prompt, rng);
  const scale = Math.min(width, height) / 448;

  // 1. Studio gradient backdrop
  const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
  bgGrad.addColorStop(0, pal.bgTop);
  bgGrad.addColorStop(1, pal.bgBot);
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  // 2. Soft key light halo
  const lx = width * (0.28 + rng() * 0.44);
  const ly = height * (0.22 + rng() * 0.22);
  const lightGrad = ctx.createRadialGradient(lx, ly, 16 * scale, lx, ly, Math.max(width, height) * 0.58);
  lightGrad.addColorStop(0, `${pal.glow}55`);
  lightGrad.addColorStop(0.5, `${pal.glow}18`);
  lightGrad.addColorStop(1, 'rgba(0,0,0,0)');
  ctx.fillStyle = lightGrad;
  ctx.fillRect(0, 0, width, height);

  // 3. Atmospheric backdrop motif
  ctx.save();
  ctx.globalAlpha = 0.14;
  ctx.fillStyle = pal.glow;
  if (pal.isMono) {
    ctx.beginPath();
    ctx.arc(width * 0.75, height * 0.22, 42 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.fillStyle = pal.bgTop;
    ctx.beginPath();
    ctx.arc(width * 0.79, height * 0.2, 38 * scale, 0, Math.PI * 2);
    ctx.fill();
  } else {
    ctx.beginPath();
    ctx.arc(
      width * (0.15 + rng() * 0.7),
      height * 0.3,
      (130 + rng() * 45) * scale,
      0,
      Math.PI * 2
    );
    ctx.fill();
  }
  ctx.restore();

  // 4. Stylized editorial portrait composition scaled cleanly across all 5 buckets
  const cx = width * (0.48 + (rng() - 0.5) * 0.08);
  const headY = height * (0.37 + (rng() - 0.5) * 0.03);
  const headR = (52 + rng() * 6) * scale;
  const hairSpread = (102 + rng() * 24) * scale;

  // Back hair silhouette
  ctx.fillStyle = pal.hair;
  ctx.beginPath();
  ctx.moveTo(cx - headR * 1.15, headY - headR * 0.2);
  ctx.bezierCurveTo(
    cx - hairSpread,
    headY + 95 * scale,
    cx - hairSpread * 0.9,
    height,
    cx - hairSpread * 0.4,
    height
  );
  ctx.lineTo(cx + hairSpread * 0.55, height);
  ctx.bezierCurveTo(
    cx + hairSpread * 0.95,
    height,
    cx + hairSpread,
    headY + 95 * scale,
    cx + headR * 1.15,
    headY - headR * 0.2
  );
  ctx.quadraticCurveTo(cx, headY - headR * 1.55, cx - headR * 1.15, headY - headR * 0.2);
  ctx.fill();

  // Shoulders & garment
  ctx.fillStyle = pal.outfit;
  ctx.beginPath();
  ctx.moveTo(cx - 120 * scale, height);
  ctx.quadraticCurveTo(cx - 102 * scale, headY + 122 * scale, cx - 22 * scale, headY + 102 * scale);
  ctx.lineTo(cx + 22 * scale, headY + 102 * scale);
  ctx.quadraticCurveTo(cx + 105 * scale, headY + 122 * scale, cx + 124 * scale, height);
  ctx.closePath();
  ctx.fill();

  ctx.fillStyle = pal.bgBot;
  ctx.globalAlpha = 0.22;
  ctx.beginPath();
  ctx.moveTo(cx - 28 * scale, headY + 104 * scale);
  ctx.lineTo(cx, headY + 152 * scale);
  ctx.lineTo(cx + 28 * scale, headY + 104 * scale);
  ctx.closePath();
  ctx.fill();
  ctx.globalAlpha = 1;

  // Neck
  ctx.fillStyle = pal.skin;
  ctx.fillRect(cx - 14 * scale, headY + 50 * scale, 28 * scale, 58 * scale);
  ctx.fillStyle = 'rgba(20, 14, 18, 0.16)';
  ctx.beginPath();
  ctx.ellipse(cx, headY + 60 * scale, 16 * scale, 12 * scale, 0, 0, Math.PI * 2);
  ctx.fill();

  // Face
  ctx.fillStyle = pal.skin;
  ctx.beginPath();
  ctx.ellipse(cx, headY + 8 * scale, headR * 0.82, headR * 0.96, 0, 0, Math.PI * 2);
  ctx.fill();

  const faceRim = ctx.createLinearGradient(cx - headR, headY, cx + headR, headY);
  faceRim.addColorStop(0, `${pal.glow}30`);
  faceRim.addColorStop(0.5, 'rgba(0,0,0,0)');
  faceRim.addColorStop(1, 'rgba(0,0,0,0.22)');
  ctx.fillStyle = faceRim;
  ctx.beginPath();
  ctx.ellipse(cx, headY + 8 * scale, headR * 0.82, headR * 0.96, 0, 0, Math.PI * 2);
  ctx.fill();

  // Eyes
  const eyeY = headY + 10 * scale;
  const eyeDx = 19 * scale;
  for (const dir of [-1, 1]) {
    const ex = cx + dir * eyeDx;
    ctx.strokeStyle = '#1B1D24';
    ctx.lineWidth = 2.4 * scale;
    ctx.beginPath();
    ctx.arc(ex, eyeY + 3 * scale, 9 * scale, Math.PI * 1.15, Math.PI * 1.85);
    ctx.stroke();

    ctx.fillStyle = pal.accent;
    ctx.beginPath();
    ctx.ellipse(ex, eyeY + 4 * scale, 5.2 * scale, 6.2 * scale, 0, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = '#111319';
    ctx.beginPath();
    ctx.arc(ex, eyeY + 4.5 * scale, 2.5 * scale, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#F7F8FA';
    ctx.beginPath();
    ctx.arc(ex - 2 * scale, eyeY + 2 * scale, 1.4 * scale, 0, Math.PI * 2);
    ctx.fill();
  }

  // Smile
  ctx.strokeStyle = 'rgba(70, 42, 42, 0.55)';
  ctx.lineWidth = 1.6 * scale;
  ctx.beginPath();
  ctx.arc(cx, headY + 32 * scale, 8 * scale, Math.PI * 0.18, Math.PI * 0.82);
  ctx.stroke();

  // Bangs & side locks
  ctx.fillStyle = pal.hair;
  ctx.beginPath();
  ctx.arc(cx, headY - 6 * scale, headR * 0.96, Math.PI * 1.02, Math.PI * 1.98);
  ctx.lineTo(cx + headR * 0.9, headY + 14 * scale);
  ctx.quadraticCurveTo(cx + headR * 0.45, headY - 10 * scale, cx + 10 * scale, headY + 6 * scale);
  ctx.quadraticCurveTo(cx - 10 * scale, headY - 12 * scale, cx - headR * 0.45, headY + 8 * scale);
  ctx.quadraticCurveTo(cx - headR * 0.72, headY - 6 * scale, cx - headR * 0.92, headY + 16 * scale);
  ctx.closePath();
  ctx.fill();

  for (const dir of [-1, 1]) {
    ctx.beginPath();
    ctx.moveTo(cx + dir * headR * 0.78, headY - 10 * scale);
    ctx.quadraticCurveTo(
      cx + dir * (headR * 1.08),
      headY + 85 * scale,
      cx + dir * (headR * 0.7),
      headY + 185 * scale
    );
    ctx.quadraticCurveTo(
      cx + dir * (headR * 0.5),
      headY + 90 * scale,
      cx + dir * (headR * 0.62),
      headY + 10 * scale
    );
    ctx.closePath();
    ctx.fill();
  }

  ctx.strokeStyle = `${pal.glow}55`;
  ctx.lineWidth = 3 * scale;
  ctx.beginPath();
  ctx.arc(cx, headY - 12 * scale, headR * 0.68, Math.PI * 1.18, Math.PI * 1.82);
  ctx.stroke();

  // 5. Atmospheric particles
  if (pal.isRain) {
    ctx.strokeStyle = 'rgba(220, 232, 250, 0.22)';
    ctx.lineWidth = 1;
    for (let k = 0; k < 48; k++) {
      const rx = rng() * width;
      const ry = rng() * height;
      const len = 18 + rng() * 34;
      ctx.beginPath();
      ctx.moveTo(rx, ry);
      ctx.lineTo(rx - 4, ry + len);
      ctx.stroke();
    }
  } else if (pal.isSunlit) {
    for (let k = 0; k < 22; k++) {
      ctx.fillStyle = `rgba(245, 215, 160, ${(0.08 + rng() * 0.16).toFixed(2)})`;
      ctx.beginPath();
      ctx.arc(rng() * width, rng() * height, (4 + rng() * 14) * scale, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // Subtle film grain finish
  const imgData = ctx.getImageData(0, 0, width, height);
  const data = imgData.data;
  for (let p = 0; p < data.length; p += 4) {
    const g = (rng() - 0.5) * 8;
    data[p] = Math.max(0, Math.min(255, (data[p] ?? 0) + g));
    data[p + 1] = Math.max(0, Math.min(255, (data[p + 1] ?? 0) + g));
    data[p + 2] = Math.max(0, Math.min(255, (data[p + 2] ?? 0) + g));
  }
  ctx.putImageData(imgData, 0, 0);

  return canvas;
}

function synthesizePreviewFrame(
  targetCanvas: HTMLCanvasElement,
  workCanvas: HTMLCanvasElement,
  noiseCanvas: HTMLCanvasElement,
  t: number,
  seed: number,
  width: number,
  height: number
): string {
  const workCtx = workCanvas.getContext('2d')!;
  const noiseCtx = noiseCanvas.getContext('2d')!;

  const clarity = Math.pow(t, 0.72);
  const blurPx = Math.max(0, (1 - clarity) * 18);

  workCtx.save();
  workCtx.clearRect(0, 0, width, height);
  workCtx.filter = blurPx > 0.25 ? `blur(${blurPx.toFixed(1)}px)` : 'none';
  workCtx.drawImage(targetCanvas, 0, 0, width, height);
  workCtx.restore();

  const noiseAlpha = Math.max(0, Math.pow(1 - t, 1.35) * 0.92);
  if (noiseAlpha > 0.015) {
    const rng = mulberry32(seed + Math.floor(t * 1000));
    const nImg = noiseCtx.createImageData(noiseCanvas.width, noiseCanvas.height);
    const nd = nImg.data;
    for (let i = 0; i < nd.length; i += 4) {
      nd[i] = Math.floor(rng() * 255);
      nd[i + 1] = Math.floor(rng() * 255);
      nd[i + 2] = Math.floor(rng() * 255);
      nd[i + 3] = 255;
    }
    noiseCtx.putImageData(nImg, 0, 0);

    workCtx.save();
    workCtx.globalAlpha = noiseAlpha;
    workCtx.imageSmoothingEnabled = true;
    workCtx.drawImage(noiseCanvas, 0, 0, width, height);
    workCtx.restore();
  }

  return workCanvas.toDataURL('image/jpeg', 0.84);
}

function abortableSleep(ms: number, signal: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException('Aborted', 'AbortError'));
      return;
    }
    const timer = window.setTimeout(resolve, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    signal.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Offline SSE simulator reproducing exact backend events across all 5 aspect ratio buckets.
 */
export async function runMockStream(
  request: GenerateStreamRequest,
  callbacks: StreamCallbacks,
  signal: AbortSignal
): Promise<void> {
  const width = request.width || NATIVE_WIDTH;
  const height = request.height || NATIVE_HEIGHT;
  const seeds = [request.seed, request.seed + 1, request.seed + 2, request.seed + 3];
  const jobId = `mock_${Date.now().toString(36)}`;
  const t0 = performance.now();

  callbacks.onStart({
    job_id: jobId,
    seeds,
    total_steps: request.steps,
    width,
    height,
  });

  // Phase 1: Encoding tags
  callbacks.onStatus({
    phase: 'encoding',
    message: 'Encoding tags...',
  });

  const targets = seeds.map((s) => renderTargetArtwork(s, request.prompt, width, height));
  const workCanvas = document.createElement('canvas');
  workCanvas.width = width;
  workCanvas.height = height;

  const noiseCanvas = document.createElement('canvas');
  noiseCanvas.width = Math.max(64, Math.round(width / 4));
  noiseCanvas.height = Math.max(64, Math.round(height / 4));

  await abortableSleep(280, signal);

  // Phase 2: Step-by-step Flow-Matching denoising
  callbacks.onStatus({
    phase: 'denoising',
    message: 'Denoising latents...',
  });

  const stepDelayMs = Math.max(40, Math.min(92, Math.round(3500 / request.steps)));

  for (let step = 1; step <= request.steps; step++) {
    await abortableSleep(stepDelayMs, signal);

    const u = step / request.steps;
    const tVal = shiftedFlowTime(u, request.time_shift);
    const elapsedMs = Math.round(performance.now() - t0);
    const avgPerStep = Math.max(1, (elapsedMs - 280) / step);
    const etaMs = Math.max(0, Math.round((request.steps - step) * avgPerStep + 320));

    callbacks.onProgress({
      step,
      total_steps: request.steps,
      t: Number(tVal.toFixed(3)),
      elapsed_ms: elapsedMs,
      eta_ms: etaMs,
    });

    const shouldPreview =
      request.live_preview &&
      (step === 1 || step % Math.max(1, request.preview_every) === 0 || step === request.steps);

    if (shouldPreview) {
      const frames = targets.map((cvs, idx) =>
        synthesizePreviewFrame(
          cvs,
          workCanvas,
          noiseCanvas,
          tVal,
          seeds[idx] ?? request.seed + idx,
          width,
          height
        )
      );
      callbacks.onPreview({
        step,
        total_steps: request.steps,
        t: Number(tVal.toFixed(3)),
        format: 'jpeg',
        images: frames,
      });
    }
  }

  // Phase 3: Final VAE decode
  callbacks.onStatus({
    phase: 'decoding',
    message: 'Final VAE decode...',
  });

  await abortableSleep(320, signal);

  // Phase 4: Final full-quality PNGs
  const finalImages = targets.map((cvs) => cvs.toDataURL('image/png'));
  callbacks.onComplete({
    elapsed_ms: Math.round(performance.now() - t0),
    seeds,
    format: 'png',
    images: finalImages,
  });
}
"""

FILES["src/index.css"] = r"""@import "tailwindcss";

@theme {
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, sans-serif;
  --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, monospace;

  --color-canvas: #08080A;
  --color-surface: #101013;
  --color-elevated: #16161B;
  --color-surface-hover: #1D1D24;
  --color-hairline: #222228;
  --color-border-hover: #32323B;

  --color-ink-primary: #F4F1EA;
  --color-ink-secondary: #A8A49B;
  --color-ink-muted: #827F78;

  --color-accent: #D4AF6A;
  --color-accent-hover: #E3C282;
  --color-ready: #6AB88A;
  --color-danger: #D97777;
  --color-danger-bg: #241618;
  --color-danger-bg-hover: #2F1C1F;
  --color-danger-ink: #F0B4B4;
}

:root {
  --bg-vignette: #15151A;
  --border-panel: rgba(244, 241, 234, 0.085);
}

* {
  box-sizing: border-box;
  -webkit-tap-highlight-color: transparent;
}

html,
body {
  margin: 0;
  padding: 0;
  background-color: var(--color-canvas);
  color: var(--color-ink-primary);
  font-family: var(--font-sans);
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}

.studio-canvas {
  background: radial-gradient(circle at 50% 42%, var(--bg-vignette) 0%, var(--color-surface) 74%);
}

.bento-panel {
  border: 1px solid var(--border-panel);
  box-shadow: inset 0 1px 0 0 rgba(244, 241, 234, 0.03);
}

.tabular-nums {
  font-variant-numeric: tabular-nums;
}

/* Precision darkroom scrollbars */
::-webkit-scrollbar {
  width: 6px;
  height: 6px;
}
::-webkit-scrollbar-track {
  background: transparent;
}
::-webkit-scrollbar-thumb {
  background: rgba(244, 241, 234, 0.12);
  border-radius: 9999px;
}
::-webkit-scrollbar-thumb:hover {
  background: rgba(244, 241, 234, 0.22);
}

/* Custom precision range slider */
input[type="range"].studio-slider {
  -webkit-appearance: none;
  appearance: none;
  width: 100%;
  height: 20px;
  background: transparent;
  cursor: pointer;
  outline: none;
}

input[type="range"].studio-slider::-webkit-slider-runnable-track {
  height: 3px;
  border-radius: 9999px;
  background: linear-gradient(
    to right,
    var(--color-accent) 0%,
    var(--color-accent) var(--fill, 50%),
    var(--color-hairline) var(--fill, 50%),
    var(--color-hairline) 100%
  );
}

input[type="range"].studio-slider::-webkit-slider-thumb {
  -webkit-appearance: none;
  appearance: none;
  width: 13px;
  height: 13px;
  margin-top: -5px;
  border-radius: 9999px;
  background: var(--color-ink-primary);
  border: 1.5px solid var(--color-canvas);
  box-shadow: 0 0 0 1px rgba(244, 241, 234, 0.18);
  transition: transform 120ms ease, background-color 120ms ease;
}

input[type="range"].studio-slider:hover::-webkit-slider-thumb,
input[type="range"].studio-slider:focus-visible::-webkit-slider-thumb {
  background: var(--color-accent);
  transform: scale(1.12);
}

input[type="range"].studio-slider::-moz-range-track {
  height: 3px;
  border-radius: 9999px;
  background: var(--color-hairline);
}

input[type="range"].studio-slider::-moz-range-progress {
  height: 3px;
  border-radius: 9999px;
  background: var(--color-accent);
}

input[type="range"].studio-slider::-moz-range-thumb {
  width: 13px;
  height: 13px;
  border-radius: 9999px;
  background: var(--color-ink-primary);
  border: 1.5px solid var(--color-canvas);
  transition: transform 120ms ease, background-color 120ms ease;
}

/* Remove native numeric spinners */
input[type="number"]::-webkit-inner-spin-button,
input[type="number"]::-webkit-outer-spin-button {
  -webkit-appearance: none;
  margin: 0;
}
input[type="number"] {
  -moz-appearance: textfield;
}

/* Viewport-fit 2x2 grid sizing across all 5 aspect ratio buckets */
.stage-grid-shell {
  width: 100%;
  max-width: 720px;
  transition: width 180ms cubic-bezier(0.22, 1, 0.36, 1);
}
@media (min-width: 1024px) {
  .stage-grid-shell {
    width: min(100%, calc((100dvh - 148px) * var(--stage-ratio, 0.7778)));
    max-width: 1120px;
  }
}

/* Accurate step progress bar interpolation */
.progress-fill {
  transform-origin: left center;
  transition: transform 140ms linear;
}

@keyframes indeterminate-slide {
  0% {
    transform: translateX(-100%) scaleX(0.35);
  }
  50% {
    transform: translateX(65%) scaleX(0.5);
  }
  100% {
    transform: translateX(220%) scaleX(0.35);
  }
}

.progress-indeterminate {
  animation: indeterminate-slide 1.3s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}

/* Subtle active perimeter highlight while denoising */
@keyframes active-perimeter {
  0%,
  100% {
    border-color: rgba(212, 175, 106, 0.24);
  }
  50% {
    border-color: rgba(212, 175, 106, 0.56);
  }
}

.card-denoising {
  animation: active-perimeter 1.8s ease-in-out infinite;
}

/* Minimal dark skeleton shimmer when live preview is OFF */
@keyframes dark-shimmer {
  0% {
    background-position: -200% 0;
  }
  100% {
    background-position: 200% 0;
  }
}

.preview-off-skeleton {
  background: linear-gradient(110deg, #101013 32%, #1B1B21 48%, #101013 64%);
  background-size: 220% 100%;
  animation: dark-shimmer 2.1s linear infinite;
}

/* Touch device affordance */
.touch-action-btn {
  display: none;
}
@media (hover: none) {
  .touch-action-btn {
    display: inline-flex;
  }
  .desktop-hover-overlay {
    display: none !important;
  }
}

@media (prefers-reduced-motion: reduce) {
  .stage-grid-shell,
  .progress-fill,
  .progress-indeterminate,
  .card-denoising,
  .preview-off-skeleton {
    animation: none !important;
    transition: none !important;
  }
}
"""

FILES["src/components/AspectRatioSelector.tsx"] = r"""import { ASPECT_RATIO_LIST, ASPECT_RATIOS, type AspectRatioId } from '../api/types';

interface AspectRatioSelectorProps {
  value: AspectRatioId;
  onChange: (ratio: AspectRatioId) => void;
}

const FRAME_CLASSES: Record<AspectRatioId, string> = {
  '9:16': 'h-4 w-[9px]',
  '3:4': 'h-3.5 w-[11px]',
  '1:1': 'h-[13px] w-[13px]',
  '4:3': 'h-[11px] w-3.5',
  '16:9': 'h-[9px] w-4',
};

export function AspectRatioSelector({ value, onChange }: AspectRatioSelectorProps) {
  const active = ASPECT_RATIOS[value];

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[12px] text-ink-secondary">Aspect Ratio</span>
        <span className="font-mono text-[11px] text-ink-muted tabular-nums">
          {active.width}×{active.height}
        </span>
      </div>

      <div
        role="radiogroup"
        aria-label="Aspect Ratio"
        className="grid grid-cols-5 gap-1 rounded-[10px] border border-hairline bg-canvas p-1"
      >
        {ASPECT_RATIO_LIST.map((opt) => {
          const isSelected = opt.id === value;

          return (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={isSelected}
              title={`${opt.label} (${opt.width}×${opt.height})`}
              onClick={() => onChange(opt.id)}
              className={`flex flex-col items-center justify-center gap-1 rounded-md border py-1.5 transition-colors duration-150 ${
                isSelected
                  ? 'border-accent/45 bg-elevated text-ink-primary'
                  : 'border-transparent text-ink-muted hover:text-ink-secondary'
              }`}
            >
              <span className="flex h-4 w-4 items-center justify-center">
                <span
                  className={`block rounded-[2px] border transition-colors ${FRAME_CLASSES[opt.id]} ${
                    isSelected ? 'border-accent bg-accent/15' : 'border-current opacity-70'
                  }`}
                />
              </span>
              <span className="font-mono text-[11px] leading-none tabular-nums">{opt.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}
"""

FILES["src/components/ParamSlider.tsx"] = r"""import { useId, useState, type CSSProperties } from 'react';
import { Info } from 'lucide-react';

interface ParamSliderProps {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals?: number;
  tooltip?: string;
  onChange: (value: number) => void;
}

export function ParamSlider({
  label,
  value,
  min,
  max,
  step,
  decimals = 0,
  tooltip,
  onChange,
}: ParamSliderProps) {
  const sliderId = useId();
  const numId = useId();
  const [draft, setDraft] = useState<string | null>(null);

  const percentage = Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100));
  const formattedValue = decimals > 0 ? value.toFixed(decimals) : String(value);

  const commitDraft = (raw: string) => {
    const parsed = parseFloat(raw);
    if (!Number.isNaN(parsed)) {
      const clamped = Math.max(min, Math.min(max, parsed));
      const rounded = decimals === 0 ? Math.round(clamped) : Number(clamped.toFixed(decimals));
      onChange(rounded);
    }
    setDraft(null);
  };

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5">
          <label htmlFor={sliderId} className="text-[12px] text-ink-secondary">
            {label}
          </label>
          {tooltip && (
            <div className="group/tip relative inline-flex">
              <button
                type="button"
                aria-label={`About ${label}`}
                className="inline-flex h-4 w-4 items-center justify-center rounded-full text-ink-muted transition-colors hover:text-ink-primary focus:outline-none focus-visible:text-accent"
              >
                <Info className="h-3 w-3" strokeWidth={1.5} />
              </button>
              <div
                role="tooltip"
                className="pointer-events-none absolute bottom-full -left-4 z-30 mb-2 w-56 translate-y-1 rounded-lg border border-border-hover bg-surface-hover p-2.5 text-[11px] leading-relaxed text-ink-secondary opacity-0 shadow-xl transition-all duration-150 group-hover/tip:translate-y-0 group-hover/tip:opacity-100 group-focus-within/tip:translate-y-0 group-focus-within/tip:opacity-100"
              >
                {tooltip}
              </div>
            </div>
          )}
        </div>

        <input
          id={numId}
          type="number"
          min={min}
          max={max}
          step={step}
          aria-label={`${label} numeric value`}
          value={draft ?? formattedValue}
          onFocus={() => setDraft(formattedValue)}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={(e) => commitDraft(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') {
              commitDraft(e.currentTarget.value);
              e.currentTarget.blur();
            }
          }}
          className="w-14 rounded-md border border-hairline bg-elevated px-2 py-0.5 text-right font-mono text-[12px] text-ink-primary tabular-nums focus:border-accent/55 focus:outline-none"
        />
      </div>

      <input
        id={sliderId}
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        className="studio-slider"
        style={{ '--fill': `${percentage}%` } as CSSProperties}
      />
    </div>
  );
}
"""

FILES["src/components/TagPromptInput.tsx"] = r"""import { useEffect, useId, useRef } from 'react';
import { MAX_DANBOORU_TAGS } from '../api/types';
import { countDanbooruTags, DANBOORU_PRESETS, deduplicateTags } from '../utils/tagUtils';

interface TagPromptInputProps {
  value: string;
  onChange: (value: string) => void;
}

export function TagPromptInput({ value, onChange }: TagPromptInputProps) {
  const inputId = useId();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const tagCount = countDanbooruTags(value);
  const deduped = deduplicateTags(value);
  const hasDuplicates = countDanbooruTags(deduped) < tagCount;
  const overLimit = tagCount > MAX_DANBOORU_TAGS;

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(144, Math.max(82, el.scrollHeight))}px`;
  }, [value]);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <label htmlFor={inputId} className="text-[12px] font-medium text-ink-primary">
          Positive Tags
        </label>

        <div className="flex items-center gap-2">
          <span
            title={
              overLimit
                ? `TagEncoder supports up to ${MAX_DANBOORU_TAGS} tags; excess tags will be truncated.`
                : `${tagCount} of ${MAX_DANBOORU_TAGS} Danbooru tags`
            }
            className={`rounded-md border px-1.5 py-0.5 font-mono text-[11px] tabular-nums transition-colors ${
              overLimit
                ? 'border-accent/50 bg-accent/15 text-accent'
                : 'border-hairline bg-elevated text-ink-secondary'
            }`}
          >
            {tagCount} / {MAX_DANBOORU_TAGS}
          </span>

          {hasDuplicates && (
            <button
              type="button"
              onClick={() => onChange(deduped)}
              className="text-[11px] text-accent transition-colors hover:text-accent-hover"
            >
              Dedupe
            </button>
          )}

          <button
            type="button"
            onClick={() => onChange('')}
            disabled={value.length === 0}
            className="text-[11px] text-ink-muted transition-colors hover:text-ink-primary disabled:pointer-events-none disabled:opacity-40"
          >
            Clear
          </button>
        </div>
      </div>

      <textarea
        ref={textareaRef}
        id={inputId}
        rows={4}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="1girl, solo, looking at viewer, smile, long hair, blue eyes..."
        className="w-full resize-none rounded-lg border border-hairline bg-elevated px-3 py-2 text-[12px] leading-relaxed text-ink-primary placeholder:text-ink-muted transition-colors focus:border-accent/55 focus:outline-none"
      />

      {overLimit && (
        <p className="font-mono text-[11px] text-accent">
          Exceeds TagEncoder limit ({MAX_DANBOORU_TAGS} tags max). Trailing tags may be truncated.
        </p>
      )}

      {/* Curated Danbooru Presets */}
      <div className="flex flex-wrap gap-1.5 pt-0.5">
        {DANBOORU_PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            onClick={() => onChange(preset.tags)}
            className="rounded-md border border-hairline bg-elevated px-2 py-1 text-[11px] text-ink-secondary transition-colors hover:border-border-hover hover:text-ink-primary"
          >
            {preset.label}
          </button>
        ))}
      </div>
    </div>
  );
}
"""

FILES["src/components/ControlRail.tsx"] = r"""import { useId, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { ChevronDown, Dices, Lock, Play, Square } from 'lucide-react';
import {
  ASPECT_RATIOS,
  MAX_BASE_SEED,
  type ConnectionStatus,
  type GenerationParams,
  type PreviewCadence,
} from '../api/types';
import { AspectRatioSelector } from './AspectRatioSelector';
import { ParamSlider } from './ParamSlider';
import { TagPromptInput } from './TagPromptInput';

interface SharedControlsProps {
  params: GenerationParams;
  activeSeeds: number[] | null;
  onUpdate: <K extends keyof GenerationParams>(key: K, value: GenerationParams[K]) => void;
}

export function ParameterControls({ params, activeSeeds, onUpdate }: SharedControlsProps) {
  const negId = useId();
  const seedId = useId();
  const [negExpanded, setNegExpanded] = useState(params.negativePrompt.length > 0);
  const [seedDraft, setSeedDraft] = useState<string | null>(null);

  const commitSeedDraft = (raw: string) => {
    const trimmed = raw.trim();
    if (trimmed !== '') {
      const parsed = parseInt(trimmed, 10);
      if (!Number.isNaN(parsed)) {
        const clamped = Math.max(0, Math.min(MAX_BASE_SEED, parsed));
        onUpdate('seed', clamped);
        onUpdate('seedLocked', true);
      }
    }
    setSeedDraft(null);
  };

  const toggleSeedLock = () => {
    if (params.seedLocked) {
      onUpdate('seedLocked', false);
      onUpdate('seed', Math.floor(Math.random() * MAX_BASE_SEED));
    } else {
      onUpdate('seedLocked', true);
    }
  };

  const seedRangeLabel = params.seedLocked
    ? `Locked · ${params.seed}..${params.seed + 3}`
    : activeSeeds && activeSeeds.length === 4
      ? `Active · ${activeSeeds[0]}..${activeSeeds[3]}`
      : 'Random each run';

  const cadenceOptions: { label: string; value: PreviewCadence | 0 }[] = [
    { label: 'Every 2', value: 2 },
    { label: 'Every 5', value: 5 },
    { label: 'Off', value: 0 },
  ];

  return (
    <div className="space-y-4">
      <TagPromptInput value={params.prompt} onChange={(val) => onUpdate('prompt', val)} />

      {/* Collapsible Negative Tags */}
      <div className="border-t border-hairline pt-3.5">
        <button
          type="button"
          onClick={() => setNegExpanded((prev) => !prev)}
          aria-expanded={negExpanded}
          className="flex w-full items-center justify-between text-left"
        >
          <span className="text-[12px] font-medium text-ink-secondary transition-colors hover:text-ink-primary">
            Negative Tags
            <span className="ml-1 font-mono text-[11px] text-ink-muted">(CFG)</span>
          </span>
          <ChevronDown
            className={`h-3.5 w-3.5 text-ink-muted transition-transform duration-150 ${
              negExpanded ? 'rotate-180' : ''
            }`}
            strokeWidth={1.5}
          />
        </button>

        <AnimatePresence initial={false}>
          {negExpanded && (
            <motion.div
              initial={{ height: 0, opacity: 0 }}
              animate={{
                height: 'auto',
                opacity: 1,
                transition: { duration: 0.16, ease: [0.22, 1, 0.36, 1] },
              }}
              exit={{
                height: 0,
                opacity: 0,
                transition: { duration: 0.12, ease: [0.4, 0, 1, 1] },
              }}
              className="overflow-hidden"
            >
              <textarea
                id={negId}
                rows={2}
                value={params.negativePrompt}
                onChange={(e) => onUpdate('negativePrompt', e.target.value)}
                placeholder="Optional (defaults to unconditional null token)"
                className="mt-2 w-full resize-none rounded-lg border border-hairline bg-elevated px-3 py-2 text-[12px] leading-relaxed text-ink-primary placeholder:text-ink-muted transition-colors focus:border-accent/55 focus:outline-none"
              />
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Sampling Parameters */}
      <div className="space-y-3.5 border-t border-hairline pt-3.5">
        <div className="font-mono text-[11px] uppercase tracking-wider text-ink-muted">
          Sampling
        </div>

        <AspectRatioSelector
          value={params.aspectRatio}
          onChange={(ratio) => onUpdate('aspectRatio', ratio)}
        />

        <ParamSlider
          label="CFG Scale"
          value={params.cfgScale}
          min={1.0}
          max={15.0}
          step={0.5}
          decimals={1}
          onChange={(v) => onUpdate('cfgScale', v)}
        />

        <ParamSlider
          label="Inference Steps"
          value={params.steps}
          min={10}
          max={100}
          step={1}
          decimals={0}
          onChange={(v) => onUpdate('steps', v)}
        />

        <ParamSlider
          label="Time Shift"
          value={params.timeShift}
          min={1.0}
          max={4.0}
          step={0.1}
          decimals={1}
          tooltip="Warps the Flow-Matching timestep schedule. Higher values spend more steps at high noise to improve global composition."
          onChange={(v) => onUpdate('timeShift', v)}
        />

        {/* Base Seed */}
        <div className="space-y-1.5 pt-0.5">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor={seedId} className="text-[12px] text-ink-secondary">
              Base Seed
            </label>
            <span className="truncate font-mono text-[11px] text-ink-muted tabular-nums">
              {seedRangeLabel}
            </span>
          </div>

          <div className="flex items-center gap-1.5">
            <input
              id={seedId}
              type="number"
              min={0}
              max={MAX_BASE_SEED}
              value={seedDraft ?? String(params.seed)}
              onFocus={() => setSeedDraft(String(params.seed))}
              onChange={(e) => setSeedDraft(e.target.value)}
              onBlur={(e) => commitSeedDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  commitSeedDraft(e.currentTarget.value);
                  e.currentTarget.blur();
                }
              }}
              className="h-8 min-w-0 flex-1 rounded-md border border-hairline bg-elevated px-2.5 font-mono text-[12px] text-ink-primary tabular-nums focus:border-accent/55 focus:outline-none"
            />

            <button
              type="button"
              onClick={toggleSeedLock}
              title={
                params.seedLocked
                  ? 'Seed locked (click to randomize each run)'
                  : 'Randomizing each run (click to lock seed)'
              }
              aria-label={params.seedLocked ? 'Unlock seed' : 'Lock seed'}
              className={`inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-md border transition-colors ${
                params.seedLocked
                  ? 'border-accent/45 bg-accent/15 text-accent'
                  : 'border-hairline bg-elevated text-ink-secondary hover:border-border-hover hover:text-ink-primary'
              }`}
            >
              {params.seedLocked ? (
                <Lock className="h-3.5 w-3.5" strokeWidth={1.5} />
              ) : (
                <Dices className="h-3.5 w-3.5" strokeWidth={1.5} />
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Live Denoising Preview (single unified 3-way control) */}
      <div className="space-y-2 border-t border-hairline pt-3.5">
        <div className="flex items-baseline justify-between gap-2">
          <span className="text-[12px] font-medium text-ink-primary">Live Denoising Preview</span>
          <span className="font-mono text-[11px] text-ink-muted">1-step TAEF1</span>
        </div>

        <div
          role="radiogroup"
          aria-label="Live Denoising Preview Cadence"
          className="grid grid-cols-3 gap-1 rounded-[10px] border border-hairline bg-canvas p-1"
        >
          {cadenceOptions.map((opt) => {
            const active =
              (opt.value === 0 && !params.livePreview) ||
              (params.livePreview && params.previewEvery === opt.value);

            return (
              <button
                key={opt.label}
                type="button"
                role="radio"
                aria-checked={active}
                onClick={() => {
                  if (opt.value === 0) {
                    onUpdate('livePreview', false);
                  } else {
                    onUpdate('livePreview', true);
                    onUpdate('previewEvery', opt.value);
                  }
                }}
                className={`rounded-md border py-1 font-mono text-[11px] transition-colors ${
                  active
                    ? 'border-hairline bg-elevated text-ink-primary'
                    : 'border-transparent text-ink-muted hover:text-ink-secondary'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>
    </div>
  );
}

interface ControlRailProps extends SharedControlsProps {
  connectionStatus: ConnectionStatus;
  mockMode: boolean;
  isRunning: boolean;
  onToggleMockMode: () => void;
  onGenerate: () => void;
  onCancel: () => void;
}

const STATUS_META: Record<ConnectionStatus, { label: string; dotClass: string }> = {
  ready: { label: 'Ready', dotClass: 'bg-ready' },
  generating: { label: 'Generating', dotClass: 'bg-accent animate-pulse' },
  offline: { label: 'Offline', dotClass: 'bg-danger' },
  mock: { label: 'Mock', dotClass: 'bg-accent' },
};

export function ControlRail({
  params,
  activeSeeds,
  connectionStatus,
  mockMode,
  isRunning,
  onUpdate,
  onToggleMockMode,
  onGenerate,
  onCancel,
}: ControlRailProps) {
  const isMac =
    typeof navigator !== 'undefined' && navigator.platform.toLowerCase().includes('mac');
  const status = STATUS_META[connectionStatus];
  const selectedDim = ASPECT_RATIOS[params.aspectRatio];

  return (
    <aside className="bento-panel hidden h-full overflow-hidden rounded-2xl bg-surface lg:flex lg:w-[372px] lg:shrink-0 lg:flex-col">
      {/* Minimal Header */}
      <header className="flex shrink-0 items-center justify-between border-b border-hairline px-5 py-3.5">
        <div className="flex items-center gap-2.5">
          <span className="inline-flex h-5 w-5 items-center justify-center rounded-[5px] border border-hairline bg-elevated font-mono text-[11px] text-accent">
            F
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-[13px] font-semibold tracking-tight text-ink-primary">
              FLOW·221
            </span>
            <span className="font-mono text-[11px] text-ink-muted tabular-nums">
              {selectedDim.width}×{selectedDim.height}
            </span>
          </div>
        </div>

        <button
          type="button"
          onClick={onToggleMockMode}
          disabled={isRunning}
          title={mockMode ? 'Switch to Live Inference API' : 'Switch to Mock Simulation Mode'}
          className="inline-flex items-center gap-1.5 rounded-full border border-hairline bg-elevated px-2.5 py-1 font-mono text-[11px] text-ink-secondary transition-colors hover:border-border-hover disabled:cursor-not-allowed disabled:opacity-75"
        >
          <span className={`h-1.5 w-1.5 rounded-full ${status.dotClass}`} />
          <span>{status.label}</span>
        </button>
      </header>

      {/* Scrollable Controls */}
      <div className="flex-1 overflow-y-auto px-5 py-4">
        <ParameterControls params={params} activeSeeds={activeSeeds} onUpdate={onUpdate} />
      </div>

      {/* Sticky Primary Action Footer */}
      <div className="shrink-0 border-t border-hairline bg-surface p-4">
        {isRunning ? (
          <button
            type="button"
            onClick={onCancel}
            className="flex w-full items-center justify-center gap-2 rounded-lg border border-danger/40 bg-danger-bg px-4 py-2.5 text-[13px] font-semibold text-danger-ink transition-colors hover:bg-danger-bg-hover focus:outline-none focus-visible:ring-2 focus-visible:ring-danger/50"
          >
            <Square className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>Cancel Generation</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={onGenerate}
            className="flex w-full items-center justify-center gap-2.5 rounded-lg bg-accent px-4 py-2.5 text-[13px] font-semibold text-canvas transition-colors hover:bg-accent-hover active:translate-y-[0.5px] focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
          >
            <Play className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span>Generate (4 Images)</span>
            <kbd className="ml-auto rounded bg-black/15 px-1.5 py-0.5 font-mono text-[11px] font-medium text-canvas/80">
              {isMac ? '⌘↵' : 'Ctrl↵'}
            </kbd>
          </button>
        )}
      </div>
    </aside>
  );
}
"""

FILES["src/components/ImageCard.tsx"] = r"""import { useEffect, useState } from 'react';
import { motion } from 'motion/react';
import { Download, Maximize2 } from 'lucide-react';
import type { GenerationPhase } from '../api/types';

interface ImageCardProps {
  index: number;
  width: number;
  height: number;
  src: string | null;
  seed: number | null;
  phase: GenerationPhase;
  step: number;
  totalSteps: number;
  livePreview: boolean;
  isComplete: boolean;
  onReuseSeed: (seed: number) => void;
  onDownload: (index: number) => void;
  onInspect: (index: number) => void;
}

export function ImageCard({
  index,
  width,
  height,
  src,
  seed,
  phase,
  step,
  totalSteps,
  livePreview,
  isComplete,
  onReuseSeed,
  onDownload,
  onInspect,
}: ImageCardProps) {
  // Zero-flicker frame buffer: pre-decode incoming image before swapping DOM src
  const [displayedSrc, setDisplayedSrc] = useState<string | null>(src);

  useEffect(() => {
    if (!src) {
      setDisplayedSrc(null);
      return;
    }

    let cancelled = false;
    const preloader = new Image();
    preloader.src = src;

    const commit = () => {
      if (!cancelled) setDisplayedSrc(src);
    };

    if (typeof preloader.decode === 'function') {
      preloader.decode().then(commit).catch(commit);
    } else {
      preloader.onload = commit;
      preloader.onerror = commit;
    }

    return () => {
      cancelled = true;
    };
  }, [src]);

  const isRunning = phase === 'encoding' || phase === 'denoising' || phase === 'decoding';
  const showImage = Boolean(displayedSrc) && (livePreview || isComplete);
  const showSkeleton = isRunning && !livePreview;
  const pct = totalSteps > 0 ? Math.round((step / totalSteps) * 100) : 0;

  return (
    <motion.div
      animate={isComplete ? { scale: [0.988, 1.003, 1] } : { scale: 1 }}
      transition={{ duration: 0.34, ease: [0.22, 1, 0.36, 1] }}
      style={{ aspectRatio: `${width} / ${height}` }}
      className={`group relative w-full select-none overflow-hidden rounded-xl border border-hairline bg-[#0B0B0E] transition-colors ${
        isRunning ? 'card-denoising' : ''
      }`}
    >
      {/* Idle Placeholder */}
      {!showImage && !showSkeleton && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-3">
          <span className="absolute left-2.5 top-2 font-mono text-[11px] tracking-wider text-ink-muted/80 tabular-nums">
            0{index + 1}
          </span>
          <div className="flex flex-col items-center gap-1.5 opacity-45">
            <div className="h-4 w-[1px] bg-ink-muted" />
            <span className="font-mono text-[11px] tracking-widest text-ink-muted tabular-nums">
              {width}×{height}
            </span>
            <div className="h-4 w-[1px] bg-ink-muted" />
          </div>
        </div>
      )}

      {/* Minimal Dark Skeleton when Live Preview is OFF */}
      {showSkeleton && (
        <div className="preview-off-skeleton absolute inset-0 flex flex-col items-center justify-center gap-2">
          <span className="absolute left-2.5 top-2 font-mono text-[11px] text-ink-muted tabular-nums">
            0{index + 1}
          </span>
          <span className="font-mono text-[11px] text-ink-secondary tabular-nums">
            {phase === 'encoding'
              ? 'Encoding...'
              : phase === 'decoding'
                ? 'VAE Decode...'
                : `${step} / ${totalSteps}`}
          </span>
          <div className="h-[2px] w-20 overflow-hidden rounded-full bg-white/[0.08]">
            <div
              className="h-full bg-accent/80 transition-all duration-150"
              style={{ width: `${pct}%` }}
            />
          </div>
        </div>
      )}

      {/* Zero-Flicker Rendered Frame */}
      {showImage && displayedSrc && (
        <img
          src={displayedSrc}
          alt={`Generated artwork slot ${index + 1}`}
          draggable={false}
          onClick={() => {
            if (isComplete) onInspect(index);
          }}
          className={`absolute inset-0 h-full w-full object-cover ${
            isComplete ? 'cursor-pointer' : 'cursor-default'
          }`}
        />
      )}

      {/* Desktop Hover Scrim (Completed Images Only) */}
      {isComplete && displayedSrc && seed !== null && (
        <div className="desktop-hover-overlay pointer-events-none absolute inset-x-0 bottom-0 flex flex-col justify-end bg-gradient-to-t from-[#08080A]/94 via-[#08080A]/55 to-transparent p-2.5 pt-10 opacity-0 transition-opacity duration-150 group-hover:opacity-100">
          <div className="pointer-events-auto flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onReuseSeed(seed);
              }}
              title="Click to copy & lock this seed"
              className="rounded-md border border-hairline bg-surface/90 px-2 py-1 font-mono text-[11px] text-ink-primary tabular-nums transition-colors hover:border-accent/55 hover:text-accent"
            >
              #{seed}
            </button>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onDownload(index);
                }}
                title="Download PNG"
                aria-label="Download PNG"
                className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-hairline bg-surface/90 text-ink-primary transition-colors hover:border-border-hover hover:bg-elevated"
              >
                <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>

              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onInspect(index);
                }}
                title="Inspect full resolution"
                aria-label="Inspect full resolution"
                className="inline-flex h-7 w-7 items-center justify-center rounded-md border border-hairline bg-surface/90 text-ink-primary transition-colors hover:border-border-hover hover:bg-elevated"
              >
                <Maximize2 className="h-3.5 w-3.5" strokeWidth={1.5} />
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Always-visible compact download action on touch devices */}
      {isComplete && displayedSrc && (
        <button
          type="button"
          onClick={(e) => {
            e.stopPropagation();
            onDownload(index);
          }}
          aria-label="Download PNG"
          className="touch-action-btn absolute bottom-2 right-2 z-10 h-8 w-8 items-center justify-center rounded-md border border-hairline bg-surface/90 text-ink-primary"
        >
          <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
        </button>
      )}
    </motion.div>
  );
}
"""

FILES["src/components/ImageGrid.tsx"] = r"""import type { CSSProperties } from 'react';
import { ASPECT_RATIOS, type AspectRatioId, type GenerationState } from '../api/types';
import { ImageCard } from './ImageCard';

interface ImageGridProps {
  generation: GenerationState;
  aspectRatio: AspectRatioId;
  livePreview: boolean;
  onReuseSeed: (seed: number) => void;
  onDownloadSingle: (index: number) => void;
  onInspect: (index: number) => void;
}

export function ImageGrid({
  generation,
  aspectRatio,
  livePreview,
  onReuseSeed,
  onDownloadSingle,
  onInspect,
}: ImageGridProps) {
  const { phase, step, totalSteps, t, images, isComplete, activeRunMeta } = generation;
  const showLivePill = phase === 'denoising' && livePreview;

  const isRunning = phase === 'encoding' || phase === 'denoising' || phase === 'decoding';
  const hasVisibleBatch = isRunning || (isComplete && images.some(Boolean));
  const selected = ASPECT_RATIOS[aspectRatio];

  // Lock grid aspect ratio to the active/completed batch so existing artwork never distorts
  const displayWidth = hasVisibleBatch && activeRunMeta ? activeRunMeta.width : selected.width;
  const displayHeight = hasVisibleBatch && activeRunMeta ? activeRunMeta.height : selected.height;
  const stageRatio = displayWidth / displayHeight;

  return (
    <section className="relative flex flex-1 items-center justify-center px-3 pb-28 pt-3 sm:px-5 sm:pt-5 lg:overflow-hidden lg:p-6">
      <div
        className="stage-grid-shell relative mx-auto"
        style={{ '--stage-ratio': stageRatio } as CSSProperties}
      >
        {/* Crisp Corner Live Pill (does not obscure artwork) */}
        {showLivePill && (
          <div className="pointer-events-none absolute -top-2.5 right-2 z-20 inline-flex items-center gap-1.5 rounded-full border border-accent/35 bg-surface/95 px-2.5 py-0.5 font-mono text-[11px] tracking-tight text-ink-primary shadow-sm tabular-nums">
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-accent" />
            <span>
              LIVE · STEP {step}/{totalSteps} · t={t.toFixed(2)}
            </span>
          </div>
        )}

        {/* Dynamic 2x2 Studio Grid */}
        <div className="grid grid-cols-2 gap-2.5 lg:gap-3">
          {[0, 1, 2, 3].map((slotIndex) => (
            <ImageCard
              key={slotIndex}
              index={slotIndex}
              width={displayWidth}
              height={displayHeight}
              src={images[slotIndex] ?? null}
              seed={activeRunMeta?.seeds[slotIndex] ?? null}
              phase={phase}
              step={step}
              totalSteps={totalSteps}
              livePreview={livePreview}
              isComplete={isComplete}
              onReuseSeed={onReuseSeed}
              onDownload={onDownloadSingle}
              onInspect={onInspect}
            />
          ))}
        </div>
      </div>
    </section>
  );
}
"""

FILES["src/components/StageHeader.tsx"] = r"""import { AlertCircle, Download, LayoutGrid, X } from 'lucide-react';
import {
  ASPECT_RATIOS,
  MAX_DANBOORU_TAGS,
  type AspectRatioId,
  type ConnectionStatus,
  type GenerationState,
} from '../api/types';
import { countDanbooruTags } from '../utils/tagUtils';

interface StageHeaderProps {
  generation: GenerationState;
  connectionStatus: ConnectionStatus;
  aspectRatio: AspectRatioId;
  prompt: string;
  onDownloadGrid: () => void;
  onDownloadAll: () => void;
  onDismissError: () => void;
}

function formatSeconds(ms: number): string {
  return `${(ms / 1000).toFixed(1)}s`;
}

export function StageHeader({
  generation,
  connectionStatus,
  aspectRatio,
  prompt,
  onDownloadGrid,
  onDownloadAll,
  onDismissError,
}: StageHeaderProps) {
  const {
    phase,
    step,
    totalSteps,
    t,
    elapsedMs,
    etaMs,
    isComplete,
    images,
    activeRunMeta,
    errorMessage,
  } = generation;

  const hasFinishedImages = isComplete && images.every(Boolean);
  const selected = ASPECT_RATIOS[aspectRatio];

  let telemetryText = `Ready · ${selected.width}×${selected.height} (${selected.label}) · Batch of 4`;
  let phaseDotClass = 'bg-ink-muted';
  let progressScale = 0;
  let isIndeterminate = false;

  if (phase === 'encoding') {
    const tagCount = Math.min(countDanbooruTags(prompt), MAX_DANBOORU_TAGS);
    telemetryText = generation.statusMessage || `Encoding ${tagCount} tags...`;
    phaseDotClass = 'bg-accent animate-pulse';
    isIndeterminate = true;
  } else if (phase === 'denoising') {
    const pct = totalSteps > 0 ? Math.round((step / totalSteps) * 100) : 0;
    const etaPart = etaMs > 0 ? ` · ~${formatSeconds(etaMs)} left` : '';
    telemetryText = `Denoising · Step ${step} / ${totalSteps} (${pct}%) · t = ${t.toFixed(2)}${etaPart}`;
    phaseDotClass = 'bg-accent animate-pulse';
    progressScale = totalSteps > 0 ? Math.min(1, step / totalSteps) : 0;
  } else if (phase === 'decoding') {
    telemetryText = generation.statusMessage || 'Final VAE decode...';
    phaseDotClass = 'bg-accent animate-pulse';
    progressScale = 1;
  } else if (phase === 'complete' && activeRunMeta) {
    telemetryText = `Done in ${formatSeconds(elapsedMs)} · ${activeRunMeta.width}×${activeRunMeta.height} · ${activeRunMeta.steps} steps · CFG ${activeRunMeta.cfgScale.toFixed(1)} · Seed #${activeRunMeta.seeds[0] ?? 0}`;
    phaseDotClass = 'bg-ready';
    progressScale = 0;
  } else if (phase === 'error') {
    telemetryText = 'Inference interrupted';
    phaseDotClass = 'bg-danger';
    progressScale = 0;
  }

  const mobileDotClass =
    connectionStatus === 'generating'
      ? 'bg-accent animate-pulse'
      : connectionStatus === 'offline'
        ? 'bg-danger'
        : connectionStatus === 'mock'
          ? 'bg-accent'
          : 'bg-ready';

  return (
    <header className="relative shrink-0 border-b border-hairline bg-surface/75 backdrop-blur-sm lg:bg-transparent lg:backdrop-blur-none">
      <div className="flex items-center justify-between gap-3 px-3.5 py-2.5 sm:px-5 lg:px-7 lg:py-3">
        {/* Left: Mobile Brand Dot + Live Telemetry */}
        <div className="flex min-w-0 items-center gap-2.5">
          <div className="flex shrink-0 items-center gap-1.5 border-r border-hairline pr-2 lg:hidden">
            <span className="inline-flex h-5 w-5 items-center justify-center rounded-[5px] border border-hairline bg-elevated font-mono text-[11px] text-accent">
              F
            </span>
            <span className={`h-1.5 w-1.5 rounded-full ${mobileDotClass}`} />
          </div>

          <div className="flex min-w-0 items-center gap-2">
            <span
              className={`hidden h-1.5 w-1.5 shrink-0 rounded-full transition-colors sm:inline-block ${phaseDotClass}`}
            />
            <p className="truncate font-mono text-[11px] text-ink-secondary tabular-nums sm:text-[12px]">
              {telemetryText}
            </p>
          </div>
        </div>

        {/* Right: Grid Download CTA + Download All (4) */}
        <div className="flex shrink-0 items-center gap-1.5">
          <button
            type="button"
            onClick={onDownloadGrid}
            disabled={!hasFinishedImages}
            className="inline-flex items-center gap-1.5 rounded-md border border-hairline bg-elevated px-2.5 py-1.5 text-[12px] font-medium text-ink-primary transition-colors hover:border-border-hover hover:bg-surface-hover disabled:pointer-events-none disabled:opacity-35"
          >
            <LayoutGrid className="h-3.5 w-3.5" strokeWidth={1.5} />
            <span className="hidden sm:inline">Download 2×2 Grid</span>
            <span className="sm:hidden">Grid</span>
          </button>

          <button
            type="button"
            onClick={onDownloadAll}
            disabled={!hasFinishedImages}
            title="Download All (4 PNGs)"
            aria-label="Download All 4 PNGs"
            className="inline-flex items-center justify-center rounded-md border border-hairline bg-elevated p-1.5 text-ink-secondary transition-colors hover:border-border-hover hover:bg-surface-hover hover:text-ink-primary disabled:pointer-events-none disabled:opacity-35"
          >
            <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {/* Inline Error Banner (Non-intrusive recovery) */}
      {errorMessage && (
        <div className="flex items-center justify-between gap-2 border-t border-danger/25 bg-[#1B1214] px-4 py-2 text-[12px] text-danger-ink lg:px-7">
          <div className="flex min-w-0 items-center gap-2">
            <AlertCircle className="h-3.5 w-3.5 shrink-0 text-danger" strokeWidth={1.5} />
            <span className="truncate font-mono text-[11px]">{errorMessage}</span>
          </div>
          <button
            type="button"
            onClick={onDismissError}
            aria-label="Dismiss error"
            className="rounded p-0.5 text-danger-ink/75 hover:bg-white/5 hover:text-danger-ink"
          >
            <X className="h-3.5 w-3.5" strokeWidth={1.5} />
          </button>
        </div>
      )}

      {/* Accurate Progress Track bound strictly to step / total_steps via scaleX() */}
      <div className="relative h-[2px] w-full overflow-hidden bg-white/[0.04]">
        <div
          className={`progress-fill h-full w-full bg-accent ${
            isIndeterminate ? 'progress-indeterminate' : ''
          }`}
          style={isIndeterminate ? undefined : { transform: `scaleX(${progressScale})` }}
        />
      </div>
    </header>
  );
}
"""

FILES["src/components/Lightbox.tsx"] = r"""import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { Check, ChevronLeft, ChevronRight, Copy, Download, Lock, X } from 'lucide-react';
import type { RunMetadata } from '../api/types';

interface LightboxProps {
  activeIndex: number | null;
  images: (string | null)[];
  meta: RunMetadata | null;
  elapsedMs: number;
  onClose: () => void;
  onNavigate: (nextIndex: number) => void;
  onDownload: (index: number) => void;
  onUseSeed: (seed: number) => void;
}

export function Lightbox({
  activeIndex,
  images,
  meta,
  elapsedMs,
  onClose,
  onNavigate,
  onDownload,
  onUseSeed,
}: LightboxProps) {
  const [copiedPrompt, setCopiedPrompt] = useState(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    setCopiedPrompt(false);
    if (copyTimerRef.current !== null) {
      window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = null;
    }
  }, [activeIndex]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (activeIndex === null) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        onClose();
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onNavigate((activeIndex + 3) % 4);
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        onNavigate((activeIndex + 1) % 4);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [activeIndex, onClose, onNavigate]);

  const handleCopyPrompt = () => {
    if (!meta?.prompt || !navigator.clipboard?.writeText) return;
    navigator.clipboard
      .writeText(meta.prompt)
      .then(() => {
        setCopiedPrompt(true);
        if (copyTimerRef.current !== null) {
          window.clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = window.setTimeout(() => {
          setCopiedPrompt(false);
          copyTimerRef.current = null;
        }, 1600);
      })
      .catch(() => {});
  };

  const currentSrc = activeIndex !== null ? images[activeIndex] ?? null : null;
  const currentSeed = activeIndex !== null && meta ? meta.seeds[activeIndex] ?? 0 : 0;

  return (
    <AnimatePresence>
      {activeIndex !== null && currentSrc && meta && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1, transition: { duration: 0.16, ease: [0.22, 1, 0.36, 1] } }}
          exit={{ opacity: 0, transition: { duration: 0.12, ease: [0.4, 0, 1, 1] } }}
          onClick={onClose}
          role="dialog"
          aria-modal="true"
          aria-label="Full-resolution image inspector"
          className="fixed inset-0 z-50 flex items-center justify-center bg-[#060608]/92 p-3 backdrop-blur-sm sm:p-6"
        >
          <motion.div
            initial={{ opacity: 0, scale: 0.97 }}
            animate={{
              opacity: 1,
              scale: 1,
              transition: { duration: 0.18, ease: [0.22, 1, 0.36, 1] },
            }}
            exit={{
              opacity: 0,
              scale: 0.98,
              transition: { duration: 0.12, ease: [0.4, 0, 1, 1] },
            }}
            onClick={(e) => e.stopPropagation()}
            className="bento-panel relative flex max-h-[94dvh] w-full max-w-5xl flex-col overflow-hidden rounded-2xl bg-surface lg:flex-row"
          >
            {/* Close */}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close lightbox"
              className="absolute right-3 top-3 z-20 inline-flex h-8 w-8 items-center justify-center rounded-md border border-hairline bg-surface/90 text-ink-secondary transition-colors hover:border-border-hover hover:text-ink-primary"
            >
              <X className="h-4 w-4" strokeWidth={1.5} />
            </button>

            {/* Full-res Viewport */}
            <div className="relative flex min-h-[320px] flex-1 items-center justify-center bg-canvas p-4 sm:p-6">
              <button
                type="button"
                onClick={() => onNavigate((activeIndex + 3) % 4)}
                aria-label="Previous image"
                className="absolute left-3 top-1/2 z-10 inline-flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-hairline bg-surface/85 text-ink-secondary transition-colors hover:border-border-hover hover:text-ink-primary"
              >
                <ChevronLeft className="h-4 w-4" strokeWidth={1.5} />
              </button>

              <img
                src={currentSrc}
                alt={`Generated artwork seed ${currentSeed}`}
                className="max-h-[60dvh] max-w-full w-auto select-none rounded-lg border border-hairline object-contain lg:max-h-[82dvh]"
              />

              <button
                type="button"
                onClick={() => onNavigate((activeIndex + 1) % 4)}
                aria-label="Next image"
                className="absolute right-3 top-1/2 z-10 inline-flex h-9 w-9 -translate-y-1/2 items-center justify-center rounded-full border border-hairline bg-surface/85 text-ink-secondary transition-colors hover:border-border-hover hover:text-ink-primary"
              >
                <ChevronRight className="h-4 w-4" strokeWidth={1.5} />
              </button>

              <div className="absolute bottom-3 left-3 rounded-md border border-hairline bg-surface/90 px-2 py-0.5 font-mono text-[11px] text-ink-secondary tabular-nums">
                0{activeIndex + 1} / 04 · {meta.width}×{meta.height}
              </div>
            </div>

            {/* Metadata & Actions */}
            <div className="flex w-full shrink-0 flex-col justify-between border-t border-hairline bg-surface p-4 sm:p-5 lg:w-[304px] lg:border-l lg:border-t-0">
              <div className="space-y-4 overflow-y-auto pr-1">
                <div className="flex items-center justify-between pr-8 lg:pr-7">
                  <span className="font-mono text-[11px] uppercase tracking-wider text-ink-muted">
                    Inspection
                  </span>
                  <span className="font-mono text-[12px] text-accent tabular-nums">
                    #{currentSeed}
                  </span>
                </div>

                <div className="space-y-1.5">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-medium text-ink-muted">Positive Tags</span>
                    <button
                      type="button"
                      onClick={handleCopyPrompt}
                      className="inline-flex items-center gap-1 font-mono text-[11px] text-ink-muted transition-colors hover:text-ink-primary"
                    >
                      {copiedPrompt ? (
                        <>
                          <Check className="h-3 w-3 text-ready" strokeWidth={1.5} />
                          <span className="text-ready">Copied</span>
                        </>
                      ) : (
                        <>
                          <Copy className="h-3 w-3" strokeWidth={1.5} />
                          <span>Copy</span>
                        </>
                      )}
                    </button>
                  </div>
                  <p className="max-h-32 overflow-y-auto rounded-md border border-hairline bg-elevated p-2.5 font-mono text-[11px] leading-relaxed text-ink-primary/90">
                    {meta.prompt}
                  </p>
                </div>

                {meta.negativePrompt && (
                  <div className="space-y-1.5">
                    <div className="text-[11px] font-medium text-ink-muted">Negative Tags</div>
                    <p className="max-h-24 overflow-y-auto rounded-md border border-hairline bg-elevated p-2.5 font-mono text-[11px] leading-relaxed text-ink-secondary">
                      {meta.negativePrompt}
                    </p>
                  </div>
                )}

                <div className="grid grid-cols-2 gap-2 pt-1">
                  <div className="rounded-md border border-hairline bg-elevated px-2.5 py-2">
                    <div className="text-[11px] text-ink-muted">CFG Scale</div>
                    <div className="mt-0.5 font-mono text-[12px] text-ink-primary tabular-nums">
                      {meta.cfgScale.toFixed(1)}
                    </div>
                  </div>
                  <div className="rounded-md border border-hairline bg-elevated px-2.5 py-2">
                    <div className="text-[11px] text-ink-muted">Steps</div>
                    <div className="mt-0.5 font-mono text-[12px] text-ink-primary tabular-nums">
                      {meta.steps}
                    </div>
                  </div>
                  <div className="rounded-md border border-hairline bg-elevated px-2.5 py-2">
                    <div className="text-[11px] text-ink-muted">Time Shift</div>
                    <div className="mt-0.5 font-mono text-[12px] text-ink-primary tabular-nums">
                      {meta.timeShift.toFixed(1)}
                    </div>
                  </div>
                  <div className="rounded-md border border-hairline bg-elevated px-2.5 py-2">
                    <div className="text-[11px] text-ink-muted">Elapsed</div>
                    <div className="mt-0.5 font-mono text-[12px] text-ink-primary tabular-nums">
                      {(elapsedMs / 1000).toFixed(1)}s
                    </div>
                  </div>
                </div>
              </div>

              <div className="mt-5 flex flex-col gap-2 border-t border-hairline pt-3">
                <button
                  type="button"
                  onClick={() => onDownload(activeIndex)}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg bg-accent px-3.5 py-2 text-[13px] font-semibold text-canvas transition-colors hover:bg-accent-hover"
                >
                  <Download className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>Download PNG</span>
                </button>

                <button
                  type="button"
                  onClick={() => {
                    onUseSeed(currentSeed);
                    onClose();
                  }}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-lg border border-hairline bg-elevated px-3.5 py-2 text-[13px] font-medium text-ink-primary transition-colors hover:border-border-hover"
                >
                  <Lock className="h-3.5 w-3.5" strokeWidth={1.5} />
                  <span>Use This Seed</span>
                </button>

                <p className="pt-0.5 text-center font-mono text-[11px] text-ink-muted">
                  ← / → cycle · Esc close
                </p>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
"""

FILES["src/components/MobileControlsSheet.tsx"] = r"""import { AnimatePresence, motion } from 'motion/react';
import { SlidersHorizontal, X } from 'lucide-react';
import type { GenerationParams } from '../api/types';
import { ParameterControls } from './ControlRail';

interface MobileControlsSheetProps {
  open: boolean;
  params: GenerationParams;
  activeSeeds: number[] | null;
  isRunning: boolean;
  mockMode: boolean;
  onOpenChange: (open: boolean) => void;
  onUpdate: <K extends keyof GenerationParams>(key: K, value: GenerationParams[K]) => void;
  onToggleMockMode: () => void;
  onGenerate: () => void;
  onCancel: () => void;
}

export function MobileControlsSheet({
  open,
  params,
  activeSeeds,
  isRunning,
  mockMode,
  onOpenChange,
  onUpdate,
  onToggleMockMode,
  onGenerate,
  onCancel,
}: MobileControlsSheetProps) {
  return (
    <>
      {/* Sticky Bottom Prompt Bar (< 1024px) */}
      <div
        className="bento-panel fixed inset-x-2 bottom-2 z-30 rounded-2xl bg-surface/95 px-3 py-2.5 backdrop-blur-md lg:hidden"
        style={{ paddingBottom: 'max(0.625rem, env(safe-area-inset-bottom))' }}
      >
        <div className="mx-auto flex max-w-2xl items-center gap-2">
          <button
            type="button"
            onClick={() => onOpenChange(true)}
            aria-label="Open generation settings"
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border border-hairline bg-elevated text-ink-secondary transition-colors active:bg-white/10"
          >
            <SlidersHorizontal className="h-4 w-4" strokeWidth={1.5} />
          </button>

          <input
            type="text"
            value={params.prompt}
            onChange={(e) => onUpdate('prompt', e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !isRunning) {
                e.preventDefault();
                onGenerate();
              }
            }}
            placeholder="1girl, solo, looking at viewer, smile..."
            className="h-10 min-w-0 flex-1 rounded-lg border border-hairline bg-elevated px-3 text-[13px] text-ink-primary placeholder:text-ink-muted focus:border-accent/55 focus:outline-none"
          />

          {isRunning ? (
            <button
              type="button"
              onClick={onCancel}
              className="inline-flex h-10 shrink-0 items-center justify-center rounded-lg border border-danger/40 bg-danger-bg px-4 text-[13px] font-semibold text-danger-ink transition-colors"
            >
              Cancel
            </button>
          ) : (
            <button
              type="button"
              onClick={onGenerate}
              className="inline-flex h-10 shrink-0 items-center justify-center rounded-lg bg-accent px-4 text-[13px] font-semibold text-canvas transition-colors active:scale-[0.98]"
            >
              Generate
            </button>
          )}
        </div>
      </div>

      {/* Bottom Sheet Drawer (snappy open, faster dismiss) */}
      <AnimatePresence>
        {open && (
          <div
            className="fixed inset-0 z-40 lg:hidden"
            role="dialog"
            aria-modal="true"
            aria-label="Generation Parameters"
          >
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1, transition: { duration: 0.18 } }}
              exit={{ opacity: 0, transition: { duration: 0.12 } }}
              onClick={() => onOpenChange(false)}
              className="fixed inset-0 bg-black/75"
            />

            <motion.div
              initial={{ y: '100%' }}
              animate={{
                y: 0,
                transition: { type: 'spring', stiffness: 360, damping: 34, mass: 0.9 },
              }}
              exit={{
                y: '100%',
                transition: { duration: 0.15, ease: [0.4, 0, 1, 1] },
              }}
              className="bento-panel fixed inset-x-2 bottom-2 flex max-h-[84dvh] flex-col overflow-hidden rounded-2xl bg-surface"
            >
              <div className="flex shrink-0 items-center justify-between border-b border-hairline px-4 py-3">
                <div className="flex items-center gap-2">
                  <span className="text-[13px] font-semibold text-ink-primary">
                    Parameters & Tags
                  </span>
                  <button
                    type="button"
                    onClick={onToggleMockMode}
                    disabled={isRunning}
                    className="rounded-md border border-hairline bg-elevated px-1.5 py-0.5 font-mono text-[11px] text-ink-secondary"
                  >
                    {mockMode ? 'MOCK' : 'LIVE'}
                  </button>
                </div>

                <button
                  type="button"
                  onClick={() => onOpenChange(false)}
                  aria-label="Close settings"
                  className="inline-flex h-7 w-7 items-center justify-center rounded-md text-ink-secondary hover:bg-elevated hover:text-ink-primary"
                >
                  <X className="h-4 w-4" strokeWidth={1.5} />
                </button>
              </div>

              <div className="flex-1 overflow-y-auto px-4 py-4">
                <ParameterControls params={params} activeSeeds={activeSeeds} onUpdate={onUpdate} />
              </div>

              <div
                className="shrink-0 border-t border-hairline bg-surface p-3.5"
                style={{ paddingBottom: 'max(0.875rem, env(safe-area-inset-bottom))' }}
              >
                <button
                  type="button"
                  onClick={() => onOpenChange(false)}
                  className="w-full rounded-lg border border-hairline bg-elevated py-2.5 text-[13px] font-medium text-ink-primary"
                >
                  Done
                </button>
              </div>
            </motion.div>
          </div>
        )}
      </AnimatePresence>
    </>
  );
}
"""

FILES["src/hooks/useGeneration.ts"] = r"""import { useCallback, useEffect, useRef, useState } from 'react';
import { streamGeneration } from '../api/inferenceClient';
import { runMockStream } from '../api/mockStream';
import {
  ASPECT_RATIOS,
  MAX_BASE_SEED,
  type ConnectionStatus,
  type GenerationParams,
  type GenerationState,
  type RunMetadata,
  type StreamCallbacks,
} from '../api/types';

function createRandomSeed(): number {
  return Math.floor(Math.random() * MAX_BASE_SEED);
}

const INITIAL_GENERATION_STATE: GenerationState = {
  phase: 'idle',
  statusMessage: '',
  step: 0,
  totalSteps: 50,
  t: 0,
  elapsedMs: 0,
  etaMs: 0,
  images: [null, null, null, null],
  isComplete: false,
  errorMessage: null,
  activeRunMeta: null,
};

interface CompletedSnapshot {
  images: (string | null)[];
  activeRunMeta: RunMetadata | null;
  elapsedMs: number;
  step: number;
  totalSteps: number;
  t: number;
}

function getInitialMockMode(): boolean {
  const flag = import.meta.env.VITE_MOCK_MODE;
  if (flag !== undefined) {
    return flag === 'true';
  }
  return !import.meta.env.VITE_API_BASE_URL;
}

export interface UseGenerationReturn {
  state: GenerationState;
  mockMode: boolean;
  connectionStatus: ConnectionStatus;
  isRunning: boolean;
  setMockMode: (enabled: boolean) => void;
  generate: (params: GenerationParams, onResolvedSeed: (seed: number) => void) => Promise<void>;
  cancel: () => void;
  clearError: () => void;
}

export function useGeneration(
  onNotify: (message: string, tone?: 'accent' | 'danger') => void
): UseGenerationReturn {
  const [state, setState] = useState<GenerationState>(INITIAL_GENERATION_STATE);
  const [mockMode, setMockModeState] = useState<boolean>(getInitialMockMode);
  const [backendOffline, setBackendOffline] = useState<boolean>(false);

  const abortRef = useRef<AbortController | null>(null);
  const stateRef = useRef<GenerationState>(state);
  const prevSnapshotRef = useRef<CompletedSnapshot | null>(null);

  stateRef.current = state;

  const isRunning =
    state.phase === 'encoding' || state.phase === 'denoising' || state.phase === 'decoding';

  const connectionStatus: ConnectionStatus = isRunning
    ? 'generating'
    : mockMode
      ? 'mock'
      : backendOffline
        ? 'offline'
        : 'ready';

  const setMockMode = useCallback((enabled: boolean) => {
    if (abortRef.current) return;
    setMockModeState(enabled);
    if (enabled) setBackendOffline(false);
  }, []);

  const clearError = useCallback(() => {
    setState((prev) => ({
      ...prev,
      errorMessage: null,
      phase: prev.phase === 'error' ? (prev.isComplete ? 'complete' : 'idle') : prev.phase,
    }));
  }, []);

  const cancel = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  }, []);

  const generate = useCallback(
    async (params: GenerationParams, onResolvedSeed: (seed: number) => void) => {
      if (abortRef.current) {
        abortRef.current.abort();
        return;
      }

      const trimmedPrompt = params.prompt.trim();
      if (!trimmedPrompt) {
        onNotify('Enter at least one Danbooru tag to generate', 'danger');
        return;
      }

      const controller = new AbortController();
      abortRef.current = controller;

      const bucket = ASPECT_RATIOS[params.aspectRatio];
      const clampedSeed = Math.max(0, Math.min(MAX_BASE_SEED, params.seed));
      const resolvedBaseSeed = params.seedLocked ? clampedSeed : createRandomSeed();
      const batchSeeds = [
        resolvedBaseSeed,
        resolvedBaseSeed + 1,
        resolvedBaseSeed + 2,
        resolvedBaseSeed + 3,
      ];

      onResolvedSeed(resolvedBaseSeed);

      // Snapshot previous completed batch so Cancel or transient Error never destroys it
      const current = stateRef.current;
      prevSnapshotRef.current = current.isComplete
        ? {
            images: [...current.images],
            activeRunMeta: current.activeRunMeta,
            elapsedMs: current.elapsedMs,
            step: current.step,
            totalSteps: current.totalSteps,
            t: current.t,
          }
        : null;

      const keepPrevImagesDuringLive =
        params.livePreview &&
        current.isComplete &&
        current.activeRunMeta?.width === bucket.width &&
        current.activeRunMeta?.height === bucket.height;

      setState((prev) => ({
        ...prev,
        phase: 'encoding',
        statusMessage: 'Encoding tags...',
        step: 0,
        totalSteps: params.steps,
        t: 0,
        elapsedMs: 0,
        etaMs: 0,
        images: keepPrevImagesDuringLive ? prev.images : [null, null, null, null],
        isComplete: false,
        errorMessage: null,
        activeRunMeta: {
          jobId: null,
          prompt: trimmedPrompt,
          negativePrompt: params.negativePrompt.trim(),
          aspectRatio: bucket.id,
          bucketId: bucket.bucketId,
          steps: params.steps,
          cfgScale: params.cfgScale,
          timeShift: params.timeShift,
          seeds: batchSeeds,
          width: bucket.width,
          height: bucket.height,
        },
      }));

      const callbacks: StreamCallbacks = {
        onStart: (data) => {
          setBackendOffline(false);
          setState((prev) => ({
            ...prev,
            totalSteps: data.total_steps,
            activeRunMeta: prev.activeRunMeta
              ? {
                  ...prev.activeRunMeta,
                  jobId: data.job_id,
                  seeds: data.seeds.length === 4 ? data.seeds : prev.activeRunMeta.seeds,
                  width: data.width || bucket.width,
                  height: data.height || bucket.height,
                }
              : prev.activeRunMeta,
          }));
        },
        onStatus: (data) => {
          setState((prev) => ({
            ...prev,
            phase: data.phase,
            statusMessage: data.message,
          }));
        },
        onProgress: (data) => {
          setState((prev) => ({
            ...prev,
            phase: 'denoising',
            step: data.step,
            totalSteps: data.total_steps,
            t: data.t,
            elapsedMs: data.elapsed_ms,
            etaMs: data.eta_ms,
          }));
        },
        onPreview: (data) => {
          setState((prev) => ({
            ...prev,
            step: data.step,
            totalSteps: data.total_steps,
            t: data.t,
            images: [
              data.images[0] ?? prev.images[0] ?? null,
              data.images[1] ?? prev.images[1] ?? null,
              data.images[2] ?? prev.images[2] ?? null,
              data.images[3] ?? prev.images[3] ?? null,
            ],
          }));
        },
        onComplete: (data) => {
          setBackendOffline(false);
          prevSnapshotRef.current = null;
          setState((prev) => ({
            ...prev,
            phase: 'complete',
            statusMessage: '',
            elapsedMs: data.elapsed_ms,
            isComplete: true,
            errorMessage: null,
            images: [
              data.images[0] ?? null,
              data.images[1] ?? null,
              data.images[2] ?? null,
              data.images[3] ?? null,
            ],
            activeRunMeta: prev.activeRunMeta
              ? {
                  ...prev.activeRunMeta,
                  seeds: data.seeds.length === 4 ? data.seeds : prev.activeRunMeta.seeds,
                }
              : prev.activeRunMeta,
          }));
        },
        onError: (data) => {
          const snap = prevSnapshotRef.current;
          setState((prev) => ({
            ...prev,
            phase: 'error',
            statusMessage: '',
            errorMessage: data.message || 'Inference failed on backend.',
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            activeRunMeta: snap ? snap.activeRunMeta : prev.activeRunMeta,
            elapsedMs: snap ? snap.elapsedMs : prev.elapsedMs,
          }));
          onNotify(data.message || 'Inference error', 'danger');
        },
      };

      const requestPayload = {
        prompt: trimmedPrompt,
        negative_prompt: params.negativePrompt.trim(),
        aspect_ratio: bucket.id,
        bucket_id: bucket.bucketId,
        width: bucket.width,
        height: bucket.height,
        num_images: 4 as const,
        steps: params.steps,
        cfg_scale: params.cfgScale,
        time_shift: params.timeShift,
        seed: resolvedBaseSeed,
        live_preview: params.livePreview,
        preview_every: params.livePreview ? params.previewEvery : 0,
      };

      try {
        if (mockMode) {
          await runMockStream(requestPayload, callbacks, controller.signal);
        } else {
          await streamGeneration(requestPayload, callbacks, controller.signal);
        }
      } catch (err) {
        const snap = prevSnapshotRef.current;
        if (err instanceof DOMException && err.name === 'AbortError') {
          setState({
            phase: snap ? 'complete' : 'idle',
            statusMessage: '',
            step: snap ? snap.step : 0,
            totalSteps: snap ? snap.totalSteps : params.steps,
            t: snap ? snap.t : 0,
            elapsedMs: snap ? snap.elapsedMs : 0,
            etaMs: 0,
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            errorMessage: null,
            activeRunMeta: snap ? snap.activeRunMeta : null,
          });
          onNotify('Generation cancelled');
        } else {
          const message = err instanceof Error ? err.message : 'Unexpected inference error.';
          if (!mockMode && message.toLowerCase().includes('reach inference backend')) {
            setBackendOffline(true);
          }
          setState((prev) => ({
            ...prev,
            phase: 'error',
            statusMessage: '',
            errorMessage: message,
            images: snap ? snap.images : [null, null, null, null],
            isComplete: Boolean(snap),
            activeRunMeta: snap ? snap.activeRunMeta : prev.activeRunMeta,
            elapsedMs: snap ? snap.elapsedMs : prev.elapsedMs,
          }));
          onNotify(message, 'danger');
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null;
        }
      }
    },
    [mockMode, onNotify]
  );

  // Abort active request cleanly on unmount
  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  return {
    state,
    mockMode,
    connectionStatus,
    isRunning,
    setMockMode,
    generate,
    cancel,
    clearError,
  };
}
"""

FILES["src/App.tsx"] = r"""import { useCallback, useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { DEFAULT_ASPECT_RATIO, type GenerationParams, type ToastNotice } from './api/types';
import { ControlRail } from './components/ControlRail';
import { ImageGrid } from './components/ImageGrid';
import { Lightbox } from './components/Lightbox';
import { MobileControlsSheet } from './components/MobileControlsSheet';
import { StageHeader } from './components/StageHeader';
import { useGeneration } from './hooks/useGeneration';
import {
  downloadAllPngs,
  downloadSinglePng,
  exportStitchedGridPng,
} from './utils/gridExport';
import { DANBOORU_PRESETS } from './utils/tagUtils';

const INITIAL_PARAMS: GenerationParams = {
  prompt: DANBOORU_PRESETS[0]?.tags ?? '',
  negativePrompt: '',
  aspectRatio: DEFAULT_ASPECT_RATIO,
  cfgScale: 5.0,
  steps: 50,
  timeShift: 2.0,
  seed: 42,
  seedLocked: false,
  livePreview: true,
  previewEvery: 2,
};

export default function App() {
  const [params, setParams] = useState<GenerationParams>(INITIAL_PARAMS);
  const [mobileSheetOpen, setMobileSheetOpen] = useState(false);
  const [lightboxIndex, setLightboxIndex] = useState<number | null>(null);
  const [toast, setToast] = useState<ToastNotice | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const notify = useCallback((message: string, tone: 'accent' | 'danger' = 'accent') => {
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    setToast({ id: Date.now(), message, tone });
    toastTimerRef.current = window.setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 2400);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  const {
    state: generation,
    mockMode,
    connectionStatus,
    isRunning,
    setMockMode,
    generate,
    cancel,
    clearError,
  } = useGeneration(notify);

  const updateParam = useCallback(
    <K extends keyof GenerationParams>(key: K, value: GenerationParams[K]) => {
      setParams((prev) => ({ ...prev, [key]: value }));
    },
    []
  );

  const handleGenerate = useCallback(() => {
    void generate(params, (resolvedSeed) => {
      setParams((prev) => ({ ...prev, seed: resolvedSeed }));
    });
  }, [generate, params]);

  const handleToggleMockMode = useCallback(() => {
    const next = !mockMode;
    setMockMode(next);
    notify(next ? 'Mock simulation mode enabled' : 'Live inference backend enabled');
  }, [mockMode, notify, setMockMode]);

  const handleReuseSeed = useCallback(
    (seedValue: number) => {
      setParams((prev) => ({ ...prev, seed: seedValue, seedLocked: true }));
      if (navigator.clipboard?.writeText) {
        navigator.clipboard.writeText(String(seedValue)).catch(() => {});
      }
      notify(`Seed #${seedValue} locked & copied`);
    },
    [notify]
  );

  const handleDownloadSingle = useCallback(
    (index: number) => {
      const src = generation.images[index];
      const meta = generation.activeRunMeta;
      if (!generation.isComplete || !src || !meta) return;
      const seed = meta.seeds[index] ?? index;
      const filename = downloadSinglePng(src, seed, meta.cfgScale, meta.steps);
      notify(`Saved ${filename}`);
    },
    [generation.activeRunMeta, generation.images, generation.isComplete, notify]
  );

  const handleDownloadAll = useCallback(() => {
    const meta = generation.activeRunMeta;
    const validImages = generation.images.filter((img): img is string => Boolean(img));
    if (!generation.isComplete || validImages.length < 4 || !meta) return;
    downloadAllPngs(validImages, meta.seeds, meta.cfgScale, meta.steps);
    notify('Downloading 4 PNGs');
  }, [generation.activeRunMeta, generation.images, generation.isComplete, notify]);

  const handleDownloadGrid = useCallback(async () => {
    const meta = generation.activeRunMeta;
    const validImages = generation.images.filter((img): img is string => Boolean(img));
    if (!generation.isComplete || validImages.length < 4 || !meta) return;
    try {
      const result = await exportStitchedGridPng(
        validImages,
        meta.seeds[0] ?? 0,
        meta.cfgScale,
        4
      );
      notify(`Exported 2×2 grid (${result.width}×${result.height})`);
    } catch {
      notify('Failed to stitch 2×2 grid PNG', 'danger');
    }
  }, [generation.activeRunMeta, generation.images, generation.isComplete, notify]);

  // Global keyboard shortcuts (Ctrl/Cmd + Enter to generate when Lightbox is closed)
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
        if (!isRunning && lightboxIndex === null) {
          e.preventDefault();
          handleGenerate();
        }
        return;
      }
      if (e.key === 'Escape' && mobileSheetOpen && lightboxIndex === null) {
        setMobileSheetOpen(false);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [handleGenerate, isRunning, lightboxIndex, mobileSheetOpen]);

  return (
    <div className="flex min-h-[100dvh] flex-col gap-2 bg-canvas p-2 lg:h-[100dvh] lg:flex-row lg:gap-2.5 lg:p-2.5">
      {/* Left Floating Bento Control Rail (Desktop >= 1024px) */}
      <ControlRail
        params={params}
        activeSeeds={generation.activeRunMeta?.seeds ?? null}
        connectionStatus={connectionStatus}
        mockMode={mockMode}
        isRunning={isRunning}
        onUpdate={updateParam}
        onToggleMockMode={handleToggleMockMode}
        onGenerate={handleGenerate}
        onCancel={cancel}
      />

      {/* Right Floating Bento Main Stage */}
      <main className="bento-panel studio-canvas relative flex min-w-0 flex-1 flex-col overflow-hidden rounded-2xl lg:h-full">
        <StageHeader
          generation={generation}
          connectionStatus={connectionStatus}
          aspectRatio={params.aspectRatio}
          prompt={params.prompt}
          onDownloadGrid={() => void handleDownloadGrid()}
          onDownloadAll={handleDownloadAll}
          onDismissError={clearError}
        />

        <ImageGrid
          generation={generation}
          aspectRatio={params.aspectRatio}
          livePreview={params.livePreview}
          onReuseSeed={handleReuseSeed}
          onDownloadSingle={handleDownloadSingle}
          onInspect={(idx) => {
            if (generation.isComplete && generation.images[idx]) {
              setLightboxIndex(idx);
            }
          }}
        />

        <MobileControlsSheet
          open={mobileSheetOpen}
          params={params}
          activeSeeds={generation.activeRunMeta?.seeds ?? null}
          isRunning={isRunning}
          mockMode={mockMode}
          onOpenChange={setMobileSheetOpen}
          onUpdate={updateParam}
          onToggleMockMode={handleToggleMockMode}
          onGenerate={handleGenerate}
          onCancel={cancel}
        />
      </main>

      {/* Darkroom Lightbox Inspector */}
      <Lightbox
        activeIndex={lightboxIndex}
        images={generation.images}
        meta={generation.activeRunMeta}
        elapsedMs={generation.elapsedMs}
        onClose={() => setLightboxIndex(null)}
        onNavigate={setLightboxIndex}
        onDownload={handleDownloadSingle}
        onUseSeed={handleReuseSeed}
      />

      {/* Non-intrusive Inline Toast */}
      <AnimatePresence>
        {toast && (
          <motion.div
            key={toast.id}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0, transition: { duration: 0.16, ease: [0.22, 1, 0.36, 1] } }}
            exit={{ opacity: 0, y: 6, transition: { duration: 0.12, ease: [0.4, 0, 1, 1] } }}
            className="pointer-events-none fixed bottom-20 right-4 z-50 lg:bottom-6 lg:right-6"
          >
            <div className="flex items-center gap-2 rounded-lg border border-border-hover bg-elevated px-3.5 py-2 text-[12px] font-medium text-ink-primary shadow-lg">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  toast.tone === 'danger' ? 'bg-danger' : 'bg-accent'
                }`}
              />
              <span>{toast.message}</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
"""


def fix_lightbox_casing(components_dir: Path, dry_run: bool) -> bool:
    """Safely rename LightBox.tsx -> Lightbox.tsx even on case-insensitive Windows NTFS."""
    if not components_dir.is_dir():
        return False

    entries = os.listdir(components_dir)
    if "LightBox.tsx" not in entries:
        return False

    old_path = components_dir / "LightBox.tsx"
    tmp_path = components_dir / "_Lightbox_casefix.tmp"
    new_path = components_dir / "Lightbox.tsx"

    if dry_run:
        print("  [RENAME] src/components/LightBox.tsx -> src/components/Lightbox.tsx")
        return True

    old_path.rename(tmp_path)
    tmp_path.rename(new_path)
    print("  [RENAMED] src/components/LightBox.tsx -> src/components/Lightbox.tsx")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Apply FLOW-221 5-ratio + UI polish patch.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview all changes without modifying any files.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Skip creating a timestamped backup of src/.",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    src_dir = root / "src"

    if not src_dir.is_dir():
        print(f"ERROR: Could not find `src/` beside this script in: {root}", file=sys.stderr)
        print("Place `apply_patch.py` directly inside your frontend/ folder next to `src/`.", file=sys.stderr)
        return 1

    print(f"Target project root: {root}")
    if args.dry_run:
        print("Mode: DRY RUN (no files will be modified)\n")

    # 1. Create backup
    if not args.dry_run and not args.no_backup:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = root / f".src_backup_{stamp}"
        shutil.copytree(src_dir, backup_dir)
        print(f"[BACKUP] Created full backup at: {backup_dir.name}\n")

    # 2. Fix Windows filename casing for LightBox.tsx -> Lightbox.tsx
    renamed_lightbox = fix_lightbox_casing(src_dir / "components", args.dry_run)

    # 3. Write all patched & new files
    created = 0
    updated = 0
    for rel_path, content in FILES.items():
        target = root / rel_path
        existed = target.exists()
        action = "UPDATE" if existed else "CREATE"

        if args.dry_run:
            print(f"  [{action}] {rel_path}")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8", newline="\n")
            print(f"  [{'UPDATED' if existed else 'CREATED'}] {rel_path}")

        if existed:
            updated += 1
        else:
            created += 1

    print(f"\nDone: {updated} updated, {created} created.")

    if not args.dry_run:
        print("\nNext steps:")
        if renamed_lightbox:
            print("  If using Git on Windows, make sure Git records the casing fix:")
            print("    git mv -f src/components/LightBox.tsx src/components/Lightbox.tsx")
        print("  1. Verify TypeScript & production build:")
        print("       npm run typecheck && npm run build")
        print("  2. Test all 5 ratios locally:")
        print("       npm run dev")
        print("  3. Remove the `.src_backup_*` folder once you're happy with the result.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
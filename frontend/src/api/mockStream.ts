import {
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

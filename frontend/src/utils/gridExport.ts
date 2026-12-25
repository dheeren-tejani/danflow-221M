import { NATIVE_HEIGHT, NATIVE_WIDTH } from '../api/types';

function triggerDownload(href: string, filename: string): void {
  const anchor = document.createElement('a');
  anchor.href = href;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Failed to load image for export'));
    img.src = src;
  });
}

export function buildSingleFilename(seed: number, cfgScale: number, steps: number): string {
  return `unet_s${seed}_cfg${cfgScale.toFixed(1)}_${steps}steps.png`;
}

export function buildGridFilename(baseSeed: number, cfgScale: number): string {
  return `unet_grid_s${baseSeed}_cfg${cfgScale.toFixed(1)}.png`;
}

export function downloadSinglePng(
  dataUrl: string,
  seed: number,
  cfgScale: number,
  steps: number
): string {
  const filename = buildSingleFilename(seed, cfgScale, steps);
  triggerDownload(dataUrl, filename);
  return filename;
}

export function downloadAllPngs(
  images: string[],
  seeds: number[],
  cfgScale: number,
  steps: number
): void {
  images.forEach((src, index) => {
    const seed = seeds[index] ?? index;
    window.setTimeout(() => {
      downloadSinglePng(src, seed, cfgScale, steps);
    }, index * 140);
  });
}

/**
 * Pure client-side offscreen <canvas> 2x2 PNG composite stitcher.
 * Zero extra backend requests.
 */
export async function exportStitchedGridPng(
  images: string[],
  baseSeed: number,
  cfgScale: number,
  dividerPx = 4
): Promise<{ filename: string; width: number; height: number }> {
  if (images.length < 4) {
    throw new Error('All 4 completed images are required to export the 2×2 grid.');
  }

  const loaded = await Promise.all(images.slice(0, 4).map((src) => loadImage(src)));

  const cellW = loaded[0]?.naturalWidth || NATIVE_WIDTH;
  const cellH = loaded[0]?.naturalHeight || NATIVE_HEIGHT;

  const canvas = document.createElement('canvas');
  canvas.width = cellW * 2 + dividerPx;
  canvas.height = cellH * 2 + dividerPx;

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Canvas 2D context unavailable.');
  }

  // Match Obsidian darkroom background
  ctx.fillStyle = '#08080A';
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  const coords: [number, number][] = [
    [0, 0],
    [cellW + dividerPx, 0],
    [0, cellH + dividerPx],
    [cellW + dividerPx, cellH + dividerPx],
  ];

  loaded.forEach((img, idx) => {
    const pos = coords[idx];
    if (pos) {
      ctx.drawImage(img, pos[0], pos[1], cellW, cellH);
    }
  });

  const filename = buildGridFilename(baseSeed, cfgScale);
  const dataUrl = canvas.toDataURL('image/png');
  triggerDownload(dataUrl, filename);

  return { filename, width: canvas.width, height: canvas.height };
}
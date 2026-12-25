import type { CSSProperties } from 'react';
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

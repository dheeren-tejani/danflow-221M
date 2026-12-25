import { useEffect, useState } from 'react';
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

import { useEffect, useRef, useState } from 'react';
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

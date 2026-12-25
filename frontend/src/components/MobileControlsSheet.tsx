import { AnimatePresence, motion } from 'motion/react';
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

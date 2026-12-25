import { useCallback, useEffect, useRef, useState } from 'react';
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

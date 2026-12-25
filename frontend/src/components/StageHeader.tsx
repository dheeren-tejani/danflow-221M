import { AlertCircle, Download, LayoutGrid, X } from 'lucide-react';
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
              D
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

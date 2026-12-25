import { useId, useState } from 'react';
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
            D
          </span>
          <div className="flex items-baseline gap-2">
            <span className="text-[13px] font-semibold tracking-tight text-ink-primary">
              DanFlow 221M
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

import { useId, useState, type CSSProperties } from 'react';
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

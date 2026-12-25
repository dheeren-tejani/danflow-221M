import { ASPECT_RATIO_LIST, ASPECT_RATIOS, type AspectRatioId } from '../api/types';

interface AspectRatioSelectorProps {
  value: AspectRatioId;
  onChange: (ratio: AspectRatioId) => void;
}

const FRAME_CLASSES: Record<AspectRatioId, string> = {
  '9:16': 'h-4 w-[9px]',
  '3:4': 'h-3.5 w-[11px]',
  '1:1': 'h-[13px] w-[13px]',
  '4:3': 'h-[11px] w-3.5',
  '16:9': 'h-[9px] w-4',
};

export function AspectRatioSelector({ value, onChange }: AspectRatioSelectorProps) {
  const active = ASPECT_RATIOS[value];

  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-[12px] text-ink-secondary">Aspect Ratio</span>
        <span className="font-mono text-[11px] text-ink-muted tabular-nums">
          {active.width}×{active.height}
        </span>
      </div>

      <div
        role="radiogroup"
        aria-label="Aspect Ratio"
        className="grid grid-cols-5 gap-1 rounded-[10px] border border-hairline bg-canvas p-1"
      >
        {ASPECT_RATIO_LIST.map((opt) => {
          const isSelected = opt.id === value;

          return (
            <button
              key={opt.id}
              type="button"
              role="radio"
              aria-checked={isSelected}
              title={`${opt.label} (${opt.width}×${opt.height})`}
              onClick={() => onChange(opt.id)}
              className={`flex flex-col items-center justify-center gap-1 rounded-md border py-1.5 transition-colors duration-150 ${
                isSelected
                  ? 'border-accent/45 bg-elevated text-ink-primary'
                  : 'border-transparent text-ink-muted hover:text-ink-secondary'
              }`}
            >
              <span className="flex h-4 w-4 items-center justify-center">
                <span
                  className={`block rounded-[2px] border transition-colors ${FRAME_CLASSES[opt.id]} ${
                    isSelected ? 'border-accent bg-accent/15' : 'border-current opacity-70'
                  }`}
                />
              </span>
              <span className="font-mono text-[11px] leading-none tabular-nums">{opt.label}</span>
            </button>
          );
        })}
      </div>
    </div>
  );
}

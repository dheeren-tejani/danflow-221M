import { useEffect, useId, useRef } from 'react';
import { MAX_DANBOORU_TAGS } from '../api/types';
import { countDanbooruTags, DANBOORU_PRESETS, deduplicateTags } from '../utils/tagUtils';

interface TagPromptInputProps {
  value: string;
  onChange: (value: string) => void;
}

export function TagPromptInput({ value, onChange }: TagPromptInputProps) {
  const inputId = useId();
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const tagCount = countDanbooruTags(value);
  const deduped = deduplicateTags(value);
  const hasDuplicates = countDanbooruTags(deduped) < tagCount;
  const overLimit = tagCount > MAX_DANBOORU_TAGS;

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(144, Math.max(82, el.scrollHeight))}px`;
  }, [value]);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <label htmlFor={inputId} className="text-[12px] font-medium text-ink-primary">
          Positive Tags
        </label>

        <div className="flex items-center gap-2">
          <span
            title={
              overLimit
                ? `TagEncoder supports up to ${MAX_DANBOORU_TAGS} tags; excess tags will be truncated.`
                : `${tagCount} of ${MAX_DANBOORU_TAGS} Danbooru tags`
            }
            className={`rounded-md border px-1.5 py-0.5 font-mono text-[11px] tabular-nums transition-colors ${
              overLimit
                ? 'border-accent/50 bg-accent/15 text-accent'
                : 'border-hairline bg-elevated text-ink-secondary'
            }`}
          >
            {tagCount} / {MAX_DANBOORU_TAGS}
          </span>

          {hasDuplicates && (
            <button
              type="button"
              onClick={() => onChange(deduped)}
              className="text-[11px] text-accent transition-colors hover:text-accent-hover"
            >
              Dedupe
            </button>
          )}

          <button
            type="button"
            onClick={() => onChange('')}
            disabled={value.length === 0}
            className="text-[11px] text-ink-muted transition-colors hover:text-ink-primary disabled:pointer-events-none disabled:opacity-40"
          >
            Clear
          </button>
        </div>
      </div>

      <textarea
        ref={textareaRef}
        id={inputId}
        rows={4}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder="1girl, solo, looking at viewer, smile, long hair, blue eyes..."
        className="w-full resize-none rounded-lg border border-hairline bg-elevated px-3 py-2 text-[12px] leading-relaxed text-ink-primary placeholder:text-ink-muted transition-colors focus:border-accent/55 focus:outline-none"
      />

      {overLimit && (
        <p className="font-mono text-[11px] text-accent">
          Exceeds TagEncoder limit ({MAX_DANBOORU_TAGS} tags max). Trailing tags may be truncated.
        </p>
      )}

      {/* Curated Danbooru Presets */}
      <div className="flex flex-wrap gap-1.5 pt-0.5">
        {DANBOORU_PRESETS.map((preset) => (
          <button
            key={preset.label}
            type="button"
            onClick={() => onChange(preset.tags)}
            className="rounded-md border border-hairline bg-elevated px-2 py-1 text-[11px] text-ink-secondary transition-colors hover:border-border-hover hover:text-ink-primary"
          >
            {preset.label}
          </button>
        ))}
      </div>
    </div>
  );
}

'use client';

/**
 * GrowthTimeline — a slim "growth replay" scrubber for the Graph tab.
 *
 * It steps through the ordered, unique `firstSeenRun` values of the rendered KG
 * so the operator can watch the cross-run graph assemble run-by-run. It owns no
 * data and no animation timer (the panel drives `playing` + advances `value` on
 * an interval); this is a pure controlled widget — scrub, play/pause, reset.
 *
 * Masking (not re-layout) is the panel's job: positions stay fixed and nodes
 * are hidden via `nodeVisibility`, so playback never reshuffles the territories.
 *
 * `value == null` means "All / Live" (no time filter — the default).
 */
import { Pause, Play, History } from 'lucide-react';
import { IconButton } from '@/components/ui-v2/IconButton';
import { cn } from '@/lib/utils';

export interface GrowthTimelineProps {
  /** Ordered, unique run stops (ascending ⇒ chronological). */
  runs: string[];
  /** Active playhead run, or `null` for All/Live (no time filter). */
  value: string | null;
  playing: boolean;
  onChange: (run: string | null) => void;
  onTogglePlay: () => void;
  className?: string;
}

/** Compact run-ref label (timestamp-prefixed refs are long). */
function shortRun(run: string): string {
  // e.g. 20260601T120000Z → 2026-06-01 12:00
  const m = run.match(/^(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})/);
  if (m) return `${m[1]}-${m[2]}-${m[3]} ${m[4]}:${m[5]}`;
  return run.length > 18 ? `${run.slice(0, 17)}…` : run;
}

export function GrowthTimeline({
  runs,
  value,
  playing,
  onChange,
  onTogglePlay,
  className,
}: GrowthTimelineProps) {
  // Fewer than two stops → nothing to replay; render nothing (panel keeps the
  // full graph visible).
  if (runs.length < 2) return null;

  const max = runs.length - 1;
  // null (All/Live) sits one past the end of the run domain.
  const sliderIndex = value == null ? runs.length : runs.indexOf(value);
  const atEnd = value == null;
  const positionLabel = atEnd ? `All · ${runs.length} runs` : shortRun(value as string);

  const handleSlider = (raw: number) => {
    if (raw >= runs.length) onChange(null);
    else onChange(runs[Math.max(0, Math.min(max, raw))]);
  };

  return (
    <div
      className={cn(
        'flex items-center gap-2.5 rounded-md border border-border-subtle bg-overlay-card px-2.5 py-1.5 shadow-float backdrop-blur-md',
        className,
      )}
    >
      <span className="inline-flex shrink-0 items-center gap-1 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <History size={12} strokeWidth={1.5} aria-hidden="true" />
        Growth
      </span>

      <IconButton
        aria-label={playing ? 'Pause growth replay' : 'Play growth replay'}
        tooltip={playing ? 'Pause' : 'Play growth'}
        variant="tonal"
        size="sm"
        onClick={onTogglePlay}
      >
        {playing ? (
          <Pause size={13} strokeWidth={1.5} />
        ) : (
          <Play size={13} strokeWidth={1.5} />
        )}
      </IconButton>

      <input
        type="range"
        min={0}
        max={runs.length /* one past the end = All/Live */}
        step={1}
        value={sliderIndex < 0 ? runs.length : sliderIndex}
        onChange={(e) => handleSlider(Number(e.target.value))}
        aria-label="Growth playhead"
        aria-valuetext={positionLabel}
        className="h-1.5 w-[160px] cursor-pointer accent-brand-green-700 sm:w-[220px]"
      />

      <span className="w-[124px] shrink-0 truncate text-right text-caption-xs tabular-nums-strict text-text-secondary">
        {positionLabel}
      </span>

      <button
        type="button"
        onClick={() => onChange(null)}
        disabled={atEnd}
        className={cn(
          'shrink-0 rounded-sm px-1.5 py-0.5 text-caption-xs font-medium transition-colors duration-micro',
          'focus-visible:outline-none focus-visible:shadow-focus-green',
          atEnd
            ? 'text-text-muted opacity-50'
            : 'text-brand-green-700 hover:bg-brand-green-100/60',
        )}
      >
        Live
      </button>
    </div>
  );
}

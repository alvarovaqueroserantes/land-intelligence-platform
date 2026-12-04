'use client';

/**
 * Agent Console — system-prompt override editor.
 *
 * A full-replacement prompt override (empty = use the code/registry default).
 * Guardrail hint mirrors the backend sanitiser (≤8 KB, control chars stripped,
 * validated server-side). Commits via `onSave(text)`.
 */
import { useState } from 'react';
import { FileText, Save } from 'lucide-react';
import { cn } from '@/lib/utils';

const MAX_LEN = 8192;

export function SystemPromptEditor({
  value,
  saving,
  onSave,
  placeholder = 'Full prompt override — leave empty to use the default prompt.',
}: {
  value: string;
  saving?: boolean;
  onSave: (text: string) => void;
  placeholder?: string;
}) {
  const [text, setText] = useState(value);
  const dirty = text !== value;
  const tooLong = text.length > MAX_LEN;

  return (
    <div>
      <label className="mb-1 flex items-center gap-1 text-caption-xs font-medium text-text-muted">
        <FileText size={12} strokeWidth={1.75} aria-hidden="true" />
        System prompt override
      </label>
      <textarea
        value={text}
        disabled={saving}
        onChange={(e) => setText(e.target.value)}
        rows={4}
        placeholder={placeholder}
        className={cn(
          'w-full rounded-md border bg-surface-canvas px-2 py-1.5 font-mono text-[11px] leading-relaxed text-text-primary',
          'transition-colors duration-micro focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-60',
          tooLong ? 'border-signal-halt/50' : 'border-border-strong focus-visible:border-border-focus',
        )}
      />
      <div className="mt-1 flex items-center justify-between gap-2">
        <span className={cn('text-caption-xs', tooLong ? 'text-signal-halt' : 'text-text-muted')}>
          {text.length.toLocaleString('en-US')} / {MAX_LEN.toLocaleString('en-US')} · empty = default
        </span>
        <button
          type="button"
          onClick={() => onSave(text)}
          disabled={saving || !dirty || tooLong}
          className={cn(
            'inline-flex items-center gap-1 rounded-md border border-border-strong bg-surface-canvas px-2 py-1 text-caption-xs font-medium text-text-secondary',
            'transition-colors duration-micro hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-50',
          )}
        >
          <Save size={11} strokeWidth={1.75} aria-hidden="true" />
          Save prompt
        </button>
      </div>
    </div>
  );
}

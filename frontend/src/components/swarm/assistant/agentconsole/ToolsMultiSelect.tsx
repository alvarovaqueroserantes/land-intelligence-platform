'use client';

/**
 * Agent Console — tool allow-list multi-select.
 *
 * Toggle chips from the catalog tool registry (`overview.availableTools`). The
 * backend validates the set is a subset of the registry. Commits the full set
 * via `onSave(tools)`.
 */
import { useState } from 'react';
import { Save, Wrench } from 'lucide-react';
import { Chip } from '@/components/ui-v2/Chip';
import { cn } from '@/lib/utils';

function sameSet(a: string[], b: string[]): boolean {
  if (a.length !== b.length) return false;
  const sb = new Set(b);
  return a.every((x) => sb.has(x));
}

export function ToolsMultiSelect({
  value,
  available,
  saving,
  onSave,
}: {
  value: string[];
  available: string[];
  saving?: boolean;
  onSave: (tools: string[]) => void;
}) {
  const [selected, setSelected] = useState<string[]>(value);
  const dirty = !sameSet(selected, value);
  // Show the union so an already-assigned tool not in the registry still renders.
  const options = Array.from(new Set([...available, ...value])).sort((a, b) => a.localeCompare(b));

  const toggle = (tool: string) =>
    setSelected((prev) => (prev.includes(tool) ? prev.filter((t) => t !== tool) : [...prev, tool]));

  return (
    <div>
      <label className="mb-1 flex items-center gap-1 text-caption-xs font-medium text-text-muted">
        <Wrench size={12} strokeWidth={1.75} aria-hidden="true" />
        Tools ({selected.length})
      </label>
      {options.length === 0 ? (
        <p className="text-caption-xs text-text-muted">No tools reported by the backend.</p>
      ) : (
        <div className="flex flex-wrap gap-1">
          {options.map((tool) => {
            const on = selected.includes(tool);
            return (
              <Chip
                key={tool}
                interactive
                selected={on}
                variant={on ? 'brand' : 'neutral'}
                size="sm"
                disabled={saving}
                onClick={() => toggle(tool)}
                aria-pressed={on}
              >
                {tool}
              </Chip>
            );
          })}
        </div>
      )}
      <div className="mt-1 flex justify-end">
        <button
          type="button"
          onClick={() => onSave(selected)}
          disabled={saving || !dirty}
          className={cn(
            'inline-flex items-center gap-1 rounded-md border border-border-strong bg-surface-canvas px-2 py-1 text-caption-xs font-medium text-text-secondary',
            'transition-colors duration-micro hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-50',
          )}
        >
          <Save size={11} strokeWidth={1.75} aria-hidden="true" />
          Save tools
        </button>
      </div>
    </div>
  );
}

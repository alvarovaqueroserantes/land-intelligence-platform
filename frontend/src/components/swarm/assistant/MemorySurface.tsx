'use client';

/**
 * Agent Inspector → "What I remember" (long-term memory, Phase 4).
 *
 * Shows the agent's memory in two groups from `GET /api/v1/assistant/memory`:
 *   • Core profile — always-in-context facts (pinned).
 *   • Long-term notes — retrieved on demand.
 * Each item has a forget (✕) control. An input adds a memory with a "pin to
 * core" toggle (`POST /api/v1/assistant/memory`).
 *
 * When `enabled:false` (the default — `REOS_AGENT_MEMORY=0`) the surface is a
 * clear disabled state explaining how to turn it on.
 */
import { useCallback, useState, type KeyboardEvent } from 'react';
import { Brain, Loader2, Pin, Plus, RefreshCw, Star, X } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { Card } from '@/components/ui-v2/Card';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { toast } from '@/components/ui-v2/Toast';
import { useAgentMemory } from '@/hooks/useAgentMemory';
import type { MemoryItem } from '@/lib/api/agentMemory';
import { cn } from '@/lib/utils';

function MemoryRow({
  item,
  onForget,
  forgetting,
}: {
  item: MemoryItem;
  onForget: (id: string) => void;
  forgetting: boolean;
}) {
  return (
    <li className="flex items-start justify-between gap-2 rounded-md border border-border-subtle bg-surface-sheet px-2.5 py-1.5">
      <span className="min-w-0">
        <span className="block text-caption-sm text-text-secondary">{item.text}</span>
        {item.kind || item.source ? (
          <span className="mt-0.5 block text-caption-xs text-text-muted">
            {[item.kind, item.source].filter(Boolean).join(' · ')}
          </span>
        ) : null}
      </span>
      <IconButton
        aria-label={`Forget: ${item.text}`}
        tooltip="Forget"
        variant="ghost"
        size="sm"
        onClick={() => onForget(item.id)}
        disabled={forgetting}
      >
        {forgetting ? (
          <Loader2 size={13} strokeWidth={1.75} className="motion-safe:animate-spin" />
        ) : (
          <X size={13} strokeWidth={1.75} />
        )}
      </IconButton>
    </li>
  );
}

function MemoryGroup({
  title,
  icon,
  items,
  emptyHint,
  onForget,
  forgettingId,
}: {
  title: string;
  icon: React.ReactNode;
  items: MemoryItem[];
  emptyHint: string;
  onForget: (id: string) => void;
  forgettingId: string | null;
}) {
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        {icon}
        {title}
        <span className="tabular-nums-strict text-text-muted/70">({items.length})</span>
      </p>
      {items.length === 0 ? (
        <p className="text-caption-sm text-text-muted">{emptyHint}</p>
      ) : (
        <ul className="space-y-1">
          {items.map((m) => (
            <MemoryRow key={m.id} item={m} onForget={onForget} forgetting={forgettingId === m.id} />
          ))}
        </ul>
      )}
    </section>
  );
}

export interface MemorySurfaceProps {
  /** Dormant when the Inspector sheet is closed (no fetch). */
  enabled: boolean;
}

export function MemorySurface({ enabled }: MemorySurfaceProps) {
  const { data, loading, error, refresh, add, forget } = useAgentMemory({ enabled });

  const [draft, setDraft] = useState('');
  const [pinCore, setPinCore] = useState(false);
  const [adding, setAdding] = useState(false);
  const [forgettingId, setForgettingId] = useState<string | null>(null);

  const submit = useCallback(async () => {
    const text = draft.trim();
    if (!text || adding) return;
    setAdding(true);
    try {
      const ok = await add(text, pinCore);
      if (ok) {
        setDraft('');
        toast.success('Memory saved', pinCore ? 'Pinned to your core profile.' : undefined);
      } else {
        toast.error('Could not save memory');
      }
    } catch (err) {
      toast.error('Could not save memory', err instanceof Error ? err.message : undefined);
    } finally {
      setAdding(false);
    }
  }, [draft, pinCore, adding, add]);

  const onForget = useCallback(
    async (id: string) => {
      setForgettingId(id);
      try {
        const ok = await forget(id);
        if (!ok) toast.error('Could not forget the memory');
      } catch (err) {
        toast.error('Could not forget the memory', err instanceof Error ? err.message : undefined);
      } finally {
        setForgettingId(null);
      }
    },
    [forget],
  );

  const onKeyDown = useCallback(
    (e: KeyboardEvent<HTMLInputElement>) => {
      if (e.key === 'Enter') {
        e.preventDefault();
        void submit();
      }
    },
    [submit],
  );

  /* Disabled (default) ----------------------------------------------------- */
  if (data && !data.enabled) {
    return (
      <Card variant="flat" padding="md" className="bg-surface-canvas">
        <EmptyState
          icon={<Brain size={36} strokeWidth={1} />}
          title="Memory is off"
          description="Long-term memory is disabled by default. Enable it on the backend with REOS_AGENT_MEMORY=1 so the assistant can remember your preferences and project facts across conversations."
          tone="neutral"
          className="border-none bg-transparent"
        />
      </Card>
    );
  }

  return (
    <Card variant="flat" padding="md" className="bg-surface-canvas">
      <div className="mb-3 flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-body-sm font-medium text-text-primary">
          <Brain size={15} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          What I remember
          <span className="text-caption-sm font-normal text-text-muted">you · this project</span>
        </span>
        <IconButton aria-label="Refresh memory" tooltip="Refresh" variant="ghost" size="sm" onClick={() => void refresh()}>
          <RefreshCw size={14} strokeWidth={1.5} aria-hidden="true" />
        </IconButton>
      </div>

      {error ? (
        <p role="alert" className="mb-3 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt">
          {error}
        </p>
      ) : null}

      {loading && !data ? (
        <div className="space-y-3" aria-busy="true">
          <Skeleton className="h-16 w-full" />
          <Skeleton className="h-16 w-full" />
        </div>
      ) : data ? (
        <div className="space-y-4">
          <MemoryGroup
            title="Core profile"
            icon={<Star size={12} strokeWidth={1.5} aria-hidden="true" />}
            items={data.core}
            emptyHint="No pinned profile facts yet."
            onForget={onForget}
            forgettingId={forgettingId}
          />
          <MemoryGroup
            title="Long-term notes"
            icon={<Brain size={12} strokeWidth={1.5} aria-hidden="true" />}
            items={data.longTerm}
            emptyHint="No long-term notes yet."
            onForget={onForget}
            forgettingId={forgettingId}
          />

          {/* Add a memory */}
          <div className="border-t border-border-subtle pt-3">
            <div className="flex items-end gap-2">
              <div className="min-w-0 flex-1">
                <label htmlFor="memory-add" className="mb-1.5 block text-caption-sm font-medium text-text-secondary">
                  Teach the assistant something
                </label>
                <input
                  id="memory-add"
                  type="text"
                  value={draft}
                  onChange={(e) => setDraft(e.target.value)}
                  onKeyDown={onKeyDown}
                  placeholder="e.g. I focus on industrial land in CountryA"
                  disabled={adding}
                  className="h-10 w-full rounded-md border border-border-strong bg-surface-sheet px-3 text-body-sm text-text-primary placeholder:text-text-muted transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
                />
              </div>
              <Button
                variant="primary"
                size="md"
                onClick={() => void submit()}
                disabled={!draft.trim() || adding}
                loading={adding}
                iconLeft={!adding ? <Plus size={14} strokeWidth={1.75} /> : undefined}
              >
                Add
              </Button>
            </div>
            <button
              type="button"
              onClick={() => setPinCore((v) => !v)}
              aria-pressed={pinCore}
              className={cn(
                'mt-2 inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-caption-sm transition-colors duration-micro',
                'focus-visible:outline-none focus-visible:shadow-focus-green',
                pinCore
                  ? 'border-brand-green-300 bg-brand-green-100 text-brand-green-700'
                  : 'border-border-subtle bg-surface-sheet text-text-secondary hover:border-border-strong',
              )}
            >
              <Pin size={12} strokeWidth={1.75} aria-hidden="true" className={pinCore ? 'fill-brand-green-300' : ''} />
              Pin to core profile
            </button>
          </div>
        </div>
      ) : null}
    </Card>
  );
}

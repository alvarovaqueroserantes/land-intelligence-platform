'use client';

/**
 * Agent Inspector → Conversations (left list — the "Redis inspector").
 *
 * Lists every stored conversation (title · msg count · updated · pinned) from
 * `GET /api/v1/assistant/conversations` via `useConversations`. Selecting a row
 * loads its full thread into the trace pane — proving the Redis/JSON persistence
 * visibly. Read-only here: rename/pin/delete stay in the main Assistant sidebar;
 * this surface only inspects.
 */
import { MessagesSquare, Pin, Search } from 'lucide-react';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Input } from '@/components/ui-v2/Input';
import { SkeletonListRow } from '@/components/ui-v2/Skeleton';
import type { ConversationSummary } from '@/lib/api/conversations';
import { useConversations } from '@/hooks/useConversations';
import { cn } from '@/lib/utils';

/** Compact, locale-stable relative-ish timestamp ("Jun 18, 10:04"). */
function fmtUpdated(iso: string): string {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  return d.toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

function ConversationRow({
  conversation,
  active,
  onSelect,
}: {
  conversation: ConversationSummary;
  active: boolean;
  onSelect: (id: string) => void;
}) {
  return (
    <li>
      <button
        type="button"
        onClick={() => onSelect(conversation.id)}
        aria-current={active ? 'true' : undefined}
        className={cn(
          'flex w-full flex-col gap-0.5 rounded-md border px-2.5 py-2 text-left transition-colors duration-micro',
          'focus-visible:outline-none focus-visible:shadow-focus-green',
          active
            ? 'border-brand-green-300 bg-brand-green-50'
            : 'border-transparent hover:border-border-subtle hover:bg-stone-100/60',
        )}
      >
        <span className="flex items-center gap-1.5">
          {conversation.pinned ? (
            <Pin
              size={11}
              strokeWidth={2}
              aria-label="Pinned"
              className="shrink-0 text-brand-green-700"
            />
          ) : null}
          <span className="truncate text-caption-sm font-medium text-text-primary" title={conversation.title}>
            {conversation.title}
          </span>
        </span>
        <span className="flex items-center gap-2 text-caption-xs text-text-muted">
          <span className="tabular-nums-strict">{conversation.messageCount} msgs</span>
          {conversation.updatedAt ? (
            <>
              <span aria-hidden="true">·</span>
              <span className="truncate tabular-nums-strict">{fmtUpdated(conversation.updatedAt)}</span>
            </>
          ) : null}
        </span>
      </button>
    </li>
  );
}

export interface InspectorConversationListProps {
  selectedId: string | null;
  onSelect: (id: string) => void;
}

export function InspectorConversationList({
  selectedId,
  onSelect,
}: InspectorConversationListProps) {
  const { conversations, loading, error, query, setQuery } = useConversations({ limit: 100 });

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="mb-2 px-0.5">
        <Input
          id="inspector-conversation-search"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Search stored conversations"
          aria-label="Search stored conversations"
          size="sm"
          prefix={<Search size={13} strokeWidth={1.5} aria-hidden="true" />}
        />
      </div>

      {error ? (
        <p
          role="alert"
          className="mb-2 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-xs text-signal-halt"
        >
          {error}
        </p>
      ) : null}

      <div className="min-h-0 flex-1 overflow-y-auto">
        {loading && conversations.length === 0 ? (
          <div aria-busy="true">
            {Array.from({ length: 6 }, (_, i) => (
              <SkeletonListRow key={i} />
            ))}
          </div>
        ) : conversations.length === 0 ? (
          <EmptyState
            icon={<MessagesSquare size={32} strokeWidth={1} />}
            title="No conversations stored"
            description={
              query
                ? 'No stored conversation matches that search.'
                : 'Ask the assistant something — every thread is persisted here.'
            }
            tone="neutral"
            className="border-none bg-transparent py-8"
          />
        ) : (
          <ul className="space-y-1">
            {conversations.map((c) => (
              <ConversationRow
                key={c.id}
                conversation={c}
                active={c.id === selectedId}
                onSelect={onSelect}
              />
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}

'use client';

/**
 * ConversationSidebar — the Assistant tab's resumable-thread rail.
 *
 * Lists conversations (pinned first, as the backend returns them) with title +
 * preview + relative time, a "＋ New chat" button, a search box, and per-row
 * actions: pin toggle, rename (dialog), delete (ConfirmDialog). Selecting a row
 * resumes that conversation; the active row is highlighted. Empty + loading +
 * error states are first-class. Driven by `useConversations`.
 *
 * Rendered as a fixed left column on `md+` and inside a `Sheet` drawer below
 * `md` (the parent panel owns the responsive switch).
 */
import { useEffect, useRef, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { MessageSquarePlus, Pencil, Pin, PinOff, Search, Trash2 } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { ConfirmDialog } from '@/components/ui-v2/ConfirmDialog';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import { Input } from '@/components/ui-v2/Input';
import { SkeletonListRow } from '@/components/ui-v2/Skeleton';
import { useConversations } from '@/hooks/useConversations';
import type { ConversationSummary } from '@/lib/api/conversations';
import { cn } from '@/lib/utils';

/** Compact relative time ("just now" / "5m" / "3h" / "2d" / date). Pure. */
export function relativeTime(iso: string, now: number = Date.now()): string {
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return '';
  const diffMs = now - ts;
  if (diffMs < 0) return 'just now';
  const sec = Math.floor(diffMs / 1000);
  if (sec < 45) return 'just now';
  const min = Math.floor(sec / 60);
  if (min < 60) return `${min}m`;
  const hr = Math.floor(min / 60);
  if (hr < 24) return `${hr}h`;
  const day = Math.floor(hr / 24);
  if (day < 7) return `${day}d`;
  return new Date(ts).toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
}

export interface ConversationSidebarProps {
  /** The conversation currently loaded in the thread (highlighted). */
  activeId: string | null;
  onSelect: (id: string) => void;
  onNew: () => void;
  /** Notified when the active conversation is deleted (so the thread can reset). */
  onDeleteActive?: () => void;
  className?: string;
}

export function ConversationSidebar({
  activeId,
  onSelect,
  onNew,
  onDeleteActive,
  className,
}: ConversationSidebarProps) {
  const { conversations, loading, error, query, setQuery, rename, togglePin, remove } =
    useConversations();

  const [renameTarget, setRenameTarget] = useState<ConversationSummary | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ConversationSummary | null>(null);
  const [deleting, setDeleting] = useState(false);

  const handleDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    const ok = await remove(deleteTarget.id);
    setDeleting(false);
    if (ok && deleteTarget.id === activeId) onDeleteActive?.();
    setDeleteTarget(null);
  };

  const showEmpty = !loading && conversations.length === 0;

  return (
    <div className={cn('flex h-full min-h-0 flex-col', className)}>
      {/* New chat */}
      <div className="px-3 pt-3">
        <Button variant="secondary" size="sm" fullWidth onClick={onNew} className="justify-start">
          <MessageSquarePlus size={15} strokeWidth={1.75} aria-hidden="true" />
          New chat
        </Button>
      </div>

      {/* Search */}
      <div className="px-3 pt-2">
        <Input
          size="sm"
          aria-label="Search conversations"
          placeholder="Search conversations"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          prefix={<Search size={14} strokeWidth={1.5} aria-hidden="true" />}
        />
      </div>

      {/* Error (non-fatal) */}
      {error ? (
        <p
          role="alert"
          className="mx-3 mt-2 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-xs text-signal-halt"
        >
          {error}
        </p>
      ) : null}

      {/* List */}
      <div className="mt-2 min-h-0 flex-1 overflow-y-auto px-2 pb-3">
        {loading && conversations.length === 0 ? (
          <ul aria-busy="true" className="space-y-1">
            {Array.from({ length: 6 }, (_, i) => (
              <li key={i}>
                <SkeletonListRow />
              </li>
            ))}
          </ul>
        ) : showEmpty ? (
          <div className="px-2 py-6">
            <EmptyState
              title={query ? 'No matches' : 'No conversations yet'}
              description={
                query
                  ? 'Try a different search term.'
                  : 'Start a new chat — your threads are saved here and resume on reload.'
              }
              tone="neutral"
              className="border-none bg-transparent px-2 py-4"
            />
          </div>
        ) : (
          <ul className="space-y-0.5">
            {conversations.map((c) => (
              <ConversationRow
                key={c.id}
                conversation={c}
                active={c.id === activeId}
                onSelect={() => onSelect(c.id)}
                onPinToggle={() => void togglePin(c.id, !c.pinned)}
                onRename={() => setRenameTarget(c)}
                onDelete={() => setDeleteTarget(c)}
              />
            ))}
          </ul>
        )}
      </div>

      {/* Rename dialog */}
      <RenameDialog
        target={renameTarget}
        onClose={() => setRenameTarget(null)}
        onSubmit={(title) => {
          if (renameTarget) void rename(renameTarget.id, title);
          setRenameTarget(null);
        }}
      />

      {/* Delete confirm */}
      <ConfirmDialog
        open={deleteTarget !== null}
        onOpenChange={(open) => {
          if (!open) setDeleteTarget(null);
        }}
        title="Delete conversation?"
        description={
          deleteTarget
            ? `“${deleteTarget.title}” and its messages will be permanently removed.`
            : undefined
        }
        confirmLabel="Delete"
        tone="destructive"
        loading={deleting}
        onConfirm={handleDelete}
      />
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Row                                                                        */
/* -------------------------------------------------------------------------- */

function ConversationRow({
  conversation: c,
  active,
  onSelect,
  onPinToggle,
  onRename,
  onDelete,
}: {
  conversation: ConversationSummary;
  active: boolean;
  onSelect: () => void;
  onPinToggle: () => void;
  onRename: () => void;
  onDelete: () => void;
}) {
  return (
    <li className="group relative">
      <button
        type="button"
        onClick={onSelect}
        aria-current={active ? 'true' : undefined}
        className={cn(
          'flex w-full flex-col gap-0.5 rounded-md px-2.5 py-2 pr-[5.5rem] text-left',
          'transition-colors duration-micro focus-visible:outline-none focus-visible:shadow-focus-green',
          active ? 'bg-brand-green-100' : 'hover:bg-stone-100',
        )}
      >
        <span className="flex items-center gap-1.5">
          {c.pinned ? (
            <Pin
              size={11}
              strokeWidth={2}
              aria-label="Pinned"
              className="shrink-0 text-brand-green-700"
            />
          ) : null}
          <span
            className={cn(
              'truncate text-body-sm font-medium',
              active ? 'text-brand-green-700' : 'text-text-primary',
            )}
          >
            {c.title}
          </span>
        </span>
        {c.preview ? (
          <span className="truncate text-caption-xs text-text-muted">{c.preview}</span>
        ) : null}
        <span className="text-caption-xs text-text-muted">
          <time dateTime={c.updatedAt}>{relativeTime(c.updatedAt)}</time>
          {c.messageCount > 0 ? ` · ${c.messageCount} msg` : ''}
        </span>
      </button>

      {/* Row actions — revealed on hover/focus, but always reachable by keyboard. */}
      <div className="absolute right-1.5 top-1.5 flex items-center gap-0.5 opacity-0 transition-opacity duration-micro focus-within:opacity-100 group-hover:opacity-100">
        <IconButton
          aria-label={c.pinned ? `Unpin ${c.title}` : `Pin ${c.title}`}
          tooltip={c.pinned ? 'Unpin' : 'Pin'}
          variant="ghost"
          size="sm"
          className="bg-surface-sheet/80"
          onClick={onPinToggle}
        >
          {c.pinned ? <PinOff size={14} strokeWidth={1.75} /> : <Pin size={14} strokeWidth={1.75} />}
        </IconButton>
        <IconButton
          aria-label={`Rename ${c.title}`}
          tooltip="Rename"
          variant="ghost"
          size="sm"
          className="bg-surface-sheet/80"
          onClick={onRename}
        >
          <Pencil size={14} strokeWidth={1.75} />
        </IconButton>
        <IconButton
          aria-label={`Delete ${c.title}`}
          tooltip="Delete"
          variant="ghost"
          size="sm"
          className="bg-surface-sheet/80 hover:text-signal-halt"
          onClick={onDelete}
        >
          <Trash2 size={14} strokeWidth={1.75} />
        </IconButton>
      </div>
    </li>
  );
}

/* -------------------------------------------------------------------------- */
/* Rename dialog                                                              */
/* -------------------------------------------------------------------------- */

function RenameDialog({
  target,
  onClose,
  onSubmit,
}: {
  target: ConversationSummary | null;
  onClose: () => void;
  onSubmit: (title: string) => void;
}) {
  const [value, setValue] = useState('');
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (target) setValue(target.title);
  }, [target]);

  const open = target !== null;
  const submit = () => {
    const trimmed = value.trim();
    if (trimmed) onSubmit(trimmed);
  };

  return (
    <Dialog.Root open={open} onOpenChange={(o) => (!o ? onClose() : undefined)}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-modal bg-overlay-scrim backdrop-blur-sm data-[state=open]:animate-in data-[state=open]:fade-in" />
        <Dialog.Content
          onOpenAutoFocus={(e) => {
            e.preventDefault();
            inputRef.current?.focus();
            inputRef.current?.select();
          }}
          className={cn(
            'fixed left-1/2 top-1/2 z-modal w-[min(420px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2',
            'overflow-hidden rounded-lg border border-border-subtle bg-surface-sheet shadow-modal',
            'data-[state=open]:animate-in data-[state=open]:fade-in data-[state=open]:zoom-in-95',
          )}
        >
          <div className="px-5 pt-5">
            <Dialog.Title className="text-title-sm font-semibold text-text-primary">
              Rename conversation
            </Dialog.Title>
            <div className="mt-3">
              <Input
                ref={inputRef}
                aria-label="Conversation title"
                value={value}
                maxLength={200}
                onChange={(e) => setValue(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    e.preventDefault();
                    submit();
                  }
                }}
              />
            </div>
          </div>
          <footer className="mt-5 flex items-center justify-end gap-2 border-t border-border-subtle bg-stone-50 px-5 py-3">
            <Dialog.Close asChild>
              <Button variant="ghost" size="sm">
                Cancel
              </Button>
            </Dialog.Close>
            <Button variant="primary" size="sm" onClick={submit} disabled={!value.trim()}>
              Save
            </Button>
          </footer>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

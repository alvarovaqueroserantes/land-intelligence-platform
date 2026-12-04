'use client';

/**
 * /swarm → "Wiki" tab — the LLM Self-Improving Memory surface.
 *
 * Displays the index of entries compiled by the overnight Drift/Consolidation
 * daemon (heuristics, regional profiles, asset-class verticals) and lets the
 * operator drill into any entry to read the full synthesised Markdown.
 *
 * A "Run Consolidation" button triggers the daemon manually so the operator
 * doesn't have to wait for the overnight cron.
 */

import { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  BookOpen,
  ChevronRight,
  FileText,
  Globe,
  Layers,
  Play,
  RefreshCcw,
  Zap,
} from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { Card } from '@/components/ui-v2/Card';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import { useSwarmWiki } from '@/hooks/useSwarmWiki';
import type { SwarmWikiEntry } from '@/lib/api/swarm';

/* -------------------------------------------------------------------------- */
/* Helpers                                                                     */
/* -------------------------------------------------------------------------- */

const SECTION_META: Record<string, { label: string; icon: React.ReactNode; color: string }> = {
  root: {
    label: 'Global Heuristics',
    icon: <Zap size={14} strokeWidth={1.5} aria-hidden="true" />,
    color: 'text-amber-600',
  },
  regions: {
    label: 'Regional Profiles',
    icon: <Globe size={14} strokeWidth={1.5} aria-hidden="true" />,
    color: 'text-sky-600',
  },
  // Backend consolidation daemon writes wiki sections under `asset_classes/<…>`
  // (see src/runtime/swarm/consolidation_daemon.py).
  asset_classes: {
    label: 'Asset-Class Verticals',
    icon: <Layers size={14} strokeWidth={1.5} aria-hidden="true" />,
    color: 'text-brand-green-700',
  },
};

function sectionMeta(section: string) {
  // Normalise "." (root path on Windows) or "regions/..." to a top-level key.
  const key = section === '.' || section === '' ? 'root' : section.split('/')[0];
  return (
    SECTION_META[key] ?? {
      label: section,
      icon: <FileText size={14} strokeWidth={1.5} aria-hidden="true" />,
      color: 'text-text-muted',
    }
  );
}

function humanName(name: string): string {
  // Convert snake_case / kebab-case to Title Case.
  return name
    .replace(/[-_]/g, ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function fmtBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

/* -------------------------------------------------------------------------- */
/* Sub-components                                                              */
/* -------------------------------------------------------------------------- */

function EntryRow({
  entry,
  selected,
  onClick,
}: {
  entry: SwarmWikiEntry;
  selected: boolean;
  onClick: () => void;
}) {
  const meta = sectionMeta(entry.section);
  return (
    <button
      type="button"
      id={`wiki-entry-${entry.path.replace(/[^a-zA-Z0-9]/g, '-')}`}
      onClick={onClick}
      className={[
        'flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left transition-colors',
        'hover:bg-surface-sheet focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-border-focus',
        selected ? 'bg-surface-sheet ring-1 ring-border-subtle' : '',
      ].join(' ')}
    >
      <span className={`shrink-0 ${meta.color}`}>{meta.icon}</span>
      <span className="min-w-0 flex-1">
        <span className="block truncate text-body-sm font-medium text-text-primary">
          {humanName(entry.name)}
        </span>
        <span className="block truncate text-caption-xs text-text-muted">
          {meta.label} · {fmtBytes(entry.sizeBytes)}
        </span>
      </span>
      <ChevronRight
        size={12}
        strokeWidth={1.5}
        className={`shrink-0 text-text-muted transition-transform ${selected ? 'rotate-90' : ''}`}
        aria-hidden="true"
      />
    </button>
  );
}

function EntryViewer({
  section,
  name,
  content,
  loading,
}: {
  section: string;
  name: string;
  content: string;
  loading: boolean;
}) {
  const meta = sectionMeta(section);
  return (
    <div className="flex h-full flex-col overflow-hidden rounded-lg border border-border-subtle bg-surface-canvas">
      {/* Header */}
      <header className="flex items-center gap-2 border-b border-border-subtle px-4 py-3">
        <span className={`shrink-0 ${meta.color}`}>{meta.icon}</span>
        <div className="min-w-0 flex-1">
          <p className="truncate text-body-sm font-semibold text-text-primary">
            {humanName(name)}
          </p>
          <p className="text-caption-xs text-text-muted">{meta.label}</p>
        </div>
      </header>
      {/* Body */}
      {loading ? (
        <div className="flex flex-1 items-center justify-center p-8">
          <span className="h-5 w-5 animate-spin rounded-full border-2 border-brand-green-700 border-t-transparent" />
        </div>
      ) : (
        <div
          className="flex-1 overflow-auto p-4 prose prose-sm prose-stone max-w-none"
          aria-label={`Wiki content for ${name}`}
        >
          {content ? (
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{content}</ReactMarkdown>
          ) : (
            <p className="text-text-muted">(empty)</p>
          )}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Main Panel                                                                  */
/* -------------------------------------------------------------------------- */

export function SwarmWikiPanel() {
  const {
    index,
    content,
    indexLoading,
    contentLoading,
    error,
    consolidationResult,
    consolidating,
    refreshIndex,
    fetchEntry,
    runConsolidation,
  } = useSwarmWiki();

  const [selected, setSelected] = useState<{ section: string; name: string } | null>(null);

  const handleSelect = (entry: SwarmWikiEntry) => {
    setSelected({ section: entry.section, name: entry.name });
    void fetchEntry(entry.section, entry.name);
  };

  const entries = index?.entries ?? [];

  // Group entries by top-level section for display.
  const grouped: Record<string, SwarmWikiEntry[]> = {};
  for (const entry of entries) {
    const key = entry.section === '.' || entry.section === '' ? 'root' : entry.section.split('/')[0];
    (grouped[key] ??= []).push(entry);
  }
  const sectionOrder = ['root', 'regions', 'asset_classes'];
  const sortedGroups = [
    ...sectionOrder.filter((k) => grouped[k]),
    ...Object.keys(grouped).filter((k) => !sectionOrder.includes(k)),
  ];

  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      {/* Top bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2">
          <BookOpen size={16} strokeWidth={1.5} className="text-brand-green-700" aria-hidden="true" />
          <p className="text-body-sm font-medium text-text-primary">LLM Wiki</p>
          <span className="text-caption-sm text-text-muted">
            {indexLoading
              ? 'loading…'
              : entries.length === 0
                ? 'no entries yet — run consolidation to populate'
                : `${entries.length} entr${entries.length === 1 ? 'y' : 'ies'} · synthesised by Drift daemon`}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Button
            id="wiki-consolidate-btn"
            variant="secondary"
            size="sm"
            onClick={() => void runConsolidation(false)}
            disabled={consolidating}
            className="gap-1.5"
          >
            <Play size={13} strokeWidth={1.5} aria-hidden="true" />
            {consolidating ? 'Synthesising…' : 'Run Consolidation'}
          </Button>
          <Button
            id="wiki-force-consolidate-btn"
            variant="ghost"
            size="sm"
            onClick={() => void runConsolidation(true)}
            disabled={consolidating}
            className="gap-1.5 text-text-muted"
            title="Force re-synthesise even when no new logs exist"
          >
            Force
          </Button>
          <IconButton
            aria-label="Refresh wiki index"
            variant="ghost"
            size="sm"
            onClick={() => void refreshIndex()}
          >
            <RefreshCcw
              size={14}
              strokeWidth={1.5}
              className={indexLoading ? 'motion-safe:animate-spin' : ''}
              aria-hidden="true"
            />
          </IconButton>
        </div>
      </header>

      {/* Consolidation result banner */}
      {consolidationResult && (
        <div
          className={[
            'border-t border-border-subtle px-4 py-2 text-caption-sm',
            consolidationResult.status === 'success'
              ? 'bg-emerald-50 text-emerald-800'
              : 'bg-amber-50 text-amber-800',
          ].join(' ')}
          role="status"
        >
          {consolidationResult.status === 'success'
            ? `✓ Consolidation complete — ${consolidationResult.sections_compiled?.length ?? 0} sections synthesised, ${consolidationResult.entities_pruned ?? 0} KG entities pruned`
            : `Consolidation skipped — ${consolidationResult.reason ?? 'no new data'}`}
        </div>
      )}

      {/* Error banner */}
      {error && (
        <div className="border-t border-border-subtle bg-rose-50 px-4 py-2 text-caption-sm text-rose-700" role="alert">
          {error}
        </div>
      )}

      {/* Body: two-column layout — index sidebar + content viewer */}
      <div className="flex border-t border-border-subtle" style={{ minHeight: '480px', maxHeight: 'calc(100vh - 280px)' }}>
        {/* Left: entry list */}
        <aside className="flex w-64 shrink-0 flex-col overflow-y-auto border-r border-border-subtle bg-surface-sheet">
          {indexLoading ? (
            <div className="flex flex-1 items-center justify-center p-6">
              <span className="h-5 w-5 animate-spin rounded-full border-2 border-brand-green-700 border-t-transparent" />
            </div>
          ) : entries.length === 0 ? (
            <div className="p-4">
              <EmptyState
                icon={<BookOpen size={18} strokeWidth={1.5} aria-hidden="true" />}
                title="No wiki entries yet"
                description={'Click \u201cRun Consolidation\u201d to synthesise lessons and tips into the LLM Wiki.'}
              />
            </div>
          ) : (
            <div className="flex flex-col gap-1 p-2">
              {sortedGroups.map((groupKey) => {
                const groupMeta = sectionMeta(groupKey);
                const groupEntries = grouped[groupKey] ?? [];
                return (
                  <div key={groupKey}>
                    <p className={`mb-1 mt-2 px-3 text-caption-xs font-semibold uppercase tracking-[0.08em] ${groupMeta.color}`}>
                      {groupMeta.label}
                    </p>
                    {groupEntries.map((entry) => (
                      <EntryRow
                        key={entry.path}
                        entry={entry}
                        selected={
                          selected?.section === entry.section && selected?.name === entry.name
                        }
                        onClick={() => handleSelect(entry)}
                      />
                    ))}
                  </div>
                );
              })}
            </div>
          )}
        </aside>

        {/* Right: content viewer */}
        <main className="flex flex-1 flex-col overflow-hidden p-3">
          {selected && content ? (
            <EntryViewer
              section={selected.section}
              name={selected.name}
              content={content.content}
              loading={contentLoading}
            />
          ) : (
            <div className="flex flex-1 items-center justify-center rounded-lg border border-dashed border-border-subtle">
              <EmptyState
                icon={<FileText size={18} strokeWidth={1.5} aria-hidden="true" />}
                title="Select a wiki entry"
                description="Click any entry in the sidebar to read its synthesised Markdown."
              />
            </div>
          )}
        </main>
      </div>
    </Card>
  );
}

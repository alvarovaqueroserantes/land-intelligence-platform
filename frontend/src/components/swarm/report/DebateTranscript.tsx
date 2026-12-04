'use client';

/**
 * Report → Decision — the CFO ⇄ Risk adversarial debate as a two-lane timeline.
 * Each round shows the speaker, their recommendation, the argument snippet, data
 * citations, and any field-operations tasks.
 */
import { Handshake, ShieldAlert } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { verdictWord, type DebateRound } from '@/lib/api/dashboard';
import { cn } from '@/lib/utils';

function recChipVariant(rec: string): 'proceed' | 'halt' | 'conditional' {
  const word = verdictWord(rec);
  return word === 'PROCEED' ? 'proceed' : word === 'HALT' ? 'halt' : 'conditional';
}

function RoundRow({ round }: { round: DebateRound }) {
  const isCfo = round.role === 'cfo';
  return (
    <li className={cn('flex gap-3', isCfo ? 'flex-row' : 'flex-row-reverse')}>
      {/* speaker gutter */}
      <div className="flex w-24 shrink-0 flex-col items-center gap-1 pt-1">
        <span
          className={cn(
            'inline-flex h-7 w-7 items-center justify-center rounded-full',
            isCfo ? 'bg-signal-proceed-soft text-brand-green-700' : 'bg-signal-halt-soft text-signal-halt',
          )}
          aria-hidden="true"
        >
          {isCfo ? <Handshake size={14} strokeWidth={1.5} /> : <ShieldAlert size={14} strokeWidth={1.5} />}
        </span>
        <span className="text-caption-xs font-medium uppercase tracking-wider text-text-muted">
          {isCfo ? 'CFO' : 'Risk'}
        </span>
        <span className="text-caption-xs text-text-muted">round {round.round}</span>
      </div>

      {/* message */}
      <div
        className={cn(
          'min-w-0 flex-1 rounded-md border px-3 py-2.5',
          isCfo ? 'border-brand-green-300/60 bg-surface-canvas' : 'border-signal-halt/20 bg-surface-canvas',
        )}
      >
        <div className={cn('mb-1.5 flex items-center gap-2', isCfo ? '' : 'justify-end')}>
          <Chip variant={recChipVariant(round.recommendation)} size="sm">
            {verdictWord(round.recommendation)}
          </Chip>
        </div>
        {round.argumentSnippet ? (
          <p className={cn('text-body-sm text-text-primary', isCfo ? '' : 'text-right')}>
            {round.argumentSnippet}
          </p>
        ) : null}
        {round.dataCitations.length > 0 ? (
          <div className={cn('mt-2 flex flex-wrap gap-1', isCfo ? '' : 'justify-end')}>
            {round.dataCitations.map((c, i) => (
              <Chip key={i} variant="neutral" size="sm">
                {c}
              </Chip>
            ))}
          </div>
        ) : null}
        {round.fieldOperationsTasks.length > 0 ? (
          <ul className={cn('mt-2 space-y-1', isCfo ? '' : 'text-right')}>
            {round.fieldOperationsTasks.map((t, i) => (
              <li key={i} className="text-caption-sm text-text-secondary">
                <span className="font-medium text-text-primary">{t.action}</span>
                {t.target ? ` — ${t.target}` : ''}
              </li>
            ))}
          </ul>
        ) : null}
      </div>
    </li>
  );
}

export interface DebateTranscriptProps {
  debate: DebateRound[];
}

export function DebateTranscript({ debate }: DebateTranscriptProps) {
  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="border-b border-border-subtle px-4 py-3">
        <p className="text-body-sm font-medium text-text-primary">
          CFO ⇄ Risk debate {debate.length > 0 ? `· ${debate.length} rounds` : ''}
        </p>
      </header>
      {debate.length === 0 ? (
        <EmptyState title="No debate transcript" description="This run produced no adversarial debate rounds." />
      ) : (
        <ol className="space-y-3 p-4">
          {debate.map((round, i) => (
            <RoundRow key={`${round.role}-${round.round}-${i}`} round={round} />
          ))}
        </ol>
      )}
    </Card>
  );
}

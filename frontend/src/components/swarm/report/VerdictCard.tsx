'use client';

/**
 * Report → Decision — the investment verdict headline.
 *
 * Activates the previously-dead `verdictSignal` map + `StatusPill` verdict-*
 * variants: the recommendation word drives the pill colour. Renders defensively
 * — only the fields present on `InvestmentVerdictModel` are shown.
 */
import { Gavel, Handshake, ShieldAlert } from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { Chip } from '@/components/ui-v2/Chip';
import { verdictSignal } from '@/lib/designTokens';
import { verdictWord, type InvestmentVerdict } from '@/lib/api/dashboard';

function pillVariant(rec: string): 'verdict-proceed' | 'verdict-halt' | 'verdict-conditional' {
  return `verdict-${verdictSignal[verdictWord(rec)]}` as
    | 'verdict-proceed'
    | 'verdict-halt'
    | 'verdict-conditional';
}

function positionChip(rec: string) {
  const word = verdictWord(rec);
  const variant = word === 'PROCEED' ? 'proceed' : word === 'HALT' ? 'halt' : 'conditional';
  return (
    <Chip variant={variant} size="sm">
      {word}
    </Chip>
  );
}

export interface VerdictCardProps {
  verdict: InvestmentVerdict;
  runRef?: string | null;
}

export function VerdictCard({ verdict, runRef }: VerdictCardProps) {
  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
        <div className="flex items-center gap-2">
          <Gavel size={16} strokeWidth={1.5} className="text-brand-green-700" aria-hidden="true" />
          <p className="text-body-sm font-medium text-text-primary">Investment verdict</p>
          {runRef ? <code className="text-mono-xs text-text-muted">{runRef}</code> : null}
        </div>
        <StatusPill variant={pillVariant(verdict.consensus)} size="lg">
          {verdictWord(verdict.consensus)}
        </StatusPill>
      </header>

      <div className="grid grid-cols-1 gap-4 p-4 sm:grid-cols-2">
        {/* CFO vs Risk final positions */}
        <div className="rounded-md border border-border-subtle bg-surface-canvas px-3 py-2.5">
          <CardKicker>Final positions</CardKicker>
          <div className="mt-2 space-y-2">
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-body-sm text-text-secondary">
                <Handshake size={13} strokeWidth={1.5} aria-hidden="true" /> CFO
              </span>
              {positionChip(verdict.cfoFinalPosition)}
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="inline-flex items-center gap-1.5 text-body-sm text-text-secondary">
                <ShieldAlert size={13} strokeWidth={1.5} aria-hidden="true" /> Risk
              </span>
              {positionChip(verdict.riskFinalPosition)}
            </div>
          </div>
        </div>

        {/* Consensus meta */}
        <div className="rounded-md border border-border-subtle bg-surface-canvas px-3 py-2.5">
          <CardKicker>Consensus</CardKicker>
          <div className="mt-2 space-y-1.5 text-body-sm">
            <div className="flex items-center justify-between gap-2">
              <span className="text-text-secondary">Reached</span>
              <Chip variant={verdict.consensusReached ? 'proceed' : 'neutral'} size="sm">
                {verdict.consensusReached ? 'yes' : 'no'}
              </Chip>
            </div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-text-secondary">Debate rounds</span>
              <span className="tabular-nums-strict text-text-primary">{verdict.roundsCompleted}</span>
            </div>
          </div>
        </div>
      </div>

      {verdict.fieldOperationsTasks.length > 0 ? (
        <div className="border-t border-border-subtle px-4 py-3">
          <CardKicker>Field operations ({verdict.fieldOperationsTasks.length})</CardKicker>
          <ul className="mt-2 space-y-1.5">
            {verdict.fieldOperationsTasks.map((t, i) => (
              <li key={i} className="flex items-start gap-2 text-body-sm text-text-secondary">
                <span className="mt-1.5 h-1 w-1 shrink-0 rounded-full bg-brand-green-500" aria-hidden="true" />
                <span>
                  <span className="font-medium text-text-primary">{t.action}</span>
                  {t.target ? ` — ${t.target}` : ''}
                  {t.coordinates ? (
                    <span className="ml-1 text-caption-xs tabular-nums-strict text-text-muted">
                      ({t.coordinates})
                    </span>
                  ) : null}
                </span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </Card>
  );
}

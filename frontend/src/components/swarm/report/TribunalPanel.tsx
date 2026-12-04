'use client';

/**
 * Report → Decision segment — the Tribunal decision for a run.
 *
 * Owns the verdict fetch (`useInvestmentVerdict`) and composes the VerdictCard +
 * DebateTranscript. `runRef` null → the latest run; a deep-link (from a parcel /
 * report row) opens a specific run. Reads only — a signed verdict is an artifact.
 */
import { Gavel, RefreshCcw } from 'lucide-react';
import { IconButton } from '@/components/ui-v2/IconButton';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { useInvestmentVerdict } from '@/hooks/useInvestmentVerdict';
import { VerdictCard } from './VerdictCard';
import { DebateTranscript } from './DebateTranscript';

export interface TribunalPanelProps {
  /** Open a specific run's decision; null → the latest run. */
  runRef?: string | null;
  /** Only fetch when the Decision segment is active. */
  enabled?: boolean;
}

export function TribunalPanel({ runRef = null, enabled = true }: TribunalPanelProps) {
  const { data, loading, error, refresh } = useInvestmentVerdict(runRef, enabled);

  if (loading && !data) {
    return (
      <div className="space-y-4">
        <Skeleton className="h-40 w-full rounded-lg" />
        <Skeleton className="h-56 w-full rounded-lg" />
      </div>
    );
  }

  if (error && !data) {
    return (
      <EmptyState
        icon={<Gavel size={48} />}
        title="Could not load the decision"
        description={error}
        tone="error"
      />
    );
  }

  if (!data || data.status === 'empty') {
    return (
      <EmptyState
        icon={<Gavel size={48} />}
        title="No tribunal decision yet"
        description={
          data?.message ??
          'Run a site pipeline with the Tribunal enabled, or open a parcel’s decision from the Graph/Report.'
        }
      />
    );
  }

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-end">
        <IconButton aria-label="Refresh decision" variant="ghost" size="sm" onClick={() => void refresh()}>
          <RefreshCcw size={14} strokeWidth={1.5} className={loading ? 'motion-safe:animate-spin' : ''} />
        </IconButton>
      </div>
      <VerdictCard verdict={data.verdict} runRef={data.runRef} />
      <DebateTranscript debate={data.debate} />
    </div>
  );
}

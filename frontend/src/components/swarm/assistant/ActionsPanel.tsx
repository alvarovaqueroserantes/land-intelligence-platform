'use client';

/**
 * Agent Inspector → Actions (operator-gated actions, Phase 3).
 *
 * Lists the action catalog from `GET /api/v1/assistant/actions` — each with a
 * danger badge + reversibility + the remaining per-conversation budget. Picking
 * one opens a param form (`ActionParamForm`); Propose calls `/propose` (a safe
 * dry-run) and renders an **approval card** (summary · danger · reversibility ·
 * estimate · details). Approve → `/execute` (operator-gated; 401/403 surface as
 * a not-authorized message); Reject dismisses. High-danger actions require an
 * explicit confirm before execute. A recent-audit trail sits at the bottom.
 *
 * When `enabled:false` (the default — `REOS_AGENT_ACTIONS_ENABLED=0`) the whole
 * surface is a clear disabled state explaining how to turn it on.
 */
import { useCallback, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  ChevronLeft,
  History,
  Loader2,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Wand2,
  X,
} from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { Card } from '@/components/ui-v2/Card';
import { ConfirmDialog } from '@/components/ui-v2/ConfirmDialog';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { toast } from '@/components/ui-v2/Toast';
import { useAgentActions } from '@/hooks/useAgentActions';
import {
  type ActionAuditEntry,
  type ActionDanger,
  type ActionDescriptor,
  type ActionProposal,
} from '@/lib/api/agentActions';
import { type ChangeOpInput } from '@/lib/api/changeset';
import { initialParamsFor } from '@/lib/swarm/actionSpecs';
import { cn } from '@/lib/utils';
import { ActionParamForm } from './ActionParamForm';
import { ChangeSetReview } from './changeset/ChangeSetReview';

/* -------------------------------------------------------------------------- */
/* Danger badge                                                               */
/* -------------------------------------------------------------------------- */

const DANGER_STYLE: Record<ActionDanger, string> = {
  low: 'bg-signal-proceed-soft text-brand-green-700 border-brand-green-300',
  medium: 'bg-signal-conditional-soft text-stone-900 border-signal-conditional/40',
  high: 'bg-signal-halt-soft text-signal-halt border-signal-halt/30',
};

const DANGER_LABEL: Record<ActionDanger, string> = {
  low: 'Low risk',
  medium: 'Medium risk',
  high: 'High risk',
};

function DangerBadge({ danger }: { danger: ActionDanger }) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1 rounded-sm border px-1.5 py-0.5 text-[10px] font-medium uppercase leading-none tracking-wide',
        DANGER_STYLE[danger],
      )}
    >
      {danger === 'high' ? <ShieldAlert size={10} strokeWidth={2} aria-hidden="true" /> : null}
      {DANGER_LABEL[danger]}
    </span>
  );
}

/* -------------------------------------------------------------------------- */
/* Approval card                                                              */
/* -------------------------------------------------------------------------- */

function formatDetailValue(value: unknown): string {
  if (value == null) return '—';
  if (Array.isArray(value)) return value.join(', ');
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function ApprovalCard({
  proposal,
  executing,
  onApprove,
  onReject,
}: {
  proposal: ActionProposal;
  executing: boolean;
  onApprove: () => void;
  onReject: () => void;
}) {
  const details = Object.entries(proposal.details);
  return (
    <Card variant="flat" padding="md" className="bg-surface-sheet" role="group" aria-label="Approval card">
      <div className="mb-2 flex items-start justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 text-body-sm font-medium text-text-primary">
          <Wand2 size={14} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          Approve action
        </span>
        <div className="flex items-center gap-1.5">
          <DangerBadge danger={proposal.danger} />
          <span
            className={cn(
              'inline-flex items-center gap-1 rounded-sm border border-border-subtle px-1.5 py-0.5 text-[10px] font-medium uppercase leading-none tracking-wide',
              proposal.reversible ? 'text-text-secondary' : 'text-signal-halt',
            )}
            title={proposal.reversible ? 'This action can be undone' : 'This action cannot be undone'}
          >
            <RotateCcw size={10} strokeWidth={2} aria-hidden="true" />
            {proposal.reversible ? 'Reversible' : 'Irreversible'}
          </span>
        </div>
      </div>

      <p className="text-body-sm text-text-secondary">{proposal.summary}</p>

      {proposal.estimate ? (
        <p className="mt-1.5 text-caption-sm text-text-muted">
          <span className="font-medium text-text-secondary">Estimate:</span> {proposal.estimate}
        </p>
      ) : null}

      {details.length > 0 ? (
        <dl className="mt-2 grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 rounded-md border border-border-subtle bg-surface-canvas px-3 py-2">
          {details.map(([key, value]) => (
            <div key={key} className="contents">
              <dt className="text-caption-xs text-text-muted">{key}</dt>
              <dd className="truncate text-caption-sm tabular-nums-strict text-text-secondary" title={formatDetailValue(value)}>
                {formatDetailValue(value)}
              </dd>
            </div>
          ))}
        </dl>
      ) : null}

      <div className="mt-3 flex items-center justify-end gap-2">
        <Button variant="ghost" size="sm" onClick={onReject} disabled={executing} iconLeft={<X size={14} strokeWidth={1.75} />}>
          Reject
        </Button>
        <Button
          variant={proposal.danger === 'high' ? 'destructive' : 'primary'}
          size="sm"
          onClick={onApprove}
          loading={executing}
          iconLeft={!executing ? <Check size={14} strokeWidth={1.75} /> : undefined}
        >
          Approve
        </Button>
      </div>
    </Card>
  );
}

/* -------------------------------------------------------------------------- */
/* Audit trail                                                               */
/* -------------------------------------------------------------------------- */

function AuditTrail({ entries }: { entries: ActionAuditEntry[] }) {
  if (entries.length === 0) return null;
  return (
    <section>
      <p className="mb-1.5 flex items-center gap-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        <History size={12} strokeWidth={1.5} aria-hidden="true" />
        Recent actions
      </p>
      <ul className="space-y-1">
        {entries.map((e, i) => (
          <li
            key={`${e.action}-${e.ts}-${i}`}
            className="flex items-center justify-between gap-3 rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5"
          >
            <span className="min-w-0">
              <span className="block truncate font-mono text-caption-sm text-text-secondary">{e.action}</span>
              {e.phase ? <span className="text-caption-xs text-text-muted">{e.phase}</span> : null}
            </span>
            {e.ts ? (
              <time className="shrink-0 text-caption-xs tabular-nums-strict text-text-muted" dateTime={e.ts}>
                {e.ts}
              </time>
            ) : null}
          </li>
        ))}
      </ul>
    </section>
  );
}

/* -------------------------------------------------------------------------- */
/* Panel                                                                     */
/* -------------------------------------------------------------------------- */

type Stage = 'list' | 'form' | 'card' | 'changeset';

export interface ActionsPanelProps {
  conversationId: string | null;
  /** Dormant when the Inspector sheet is closed (no polling/fetch). */
  enabled: boolean;
}

export function ActionsPanel({ conversationId, enabled }: ActionsPanelProps) {
  const { catalog, loading, error, refresh, propose, execute } = useAgentActions({
    conversationId,
    enabled,
  });

  const [stage, setStage] = useState<Stage>('list');
  const [selected, setSelected] = useState<ActionDescriptor | null>(null);
  const [params, setParams] = useState<Record<string, unknown>>({});
  const [proposal, setProposal] = useState<ActionProposal | null>(null);
  const [proposing, setProposing] = useState(false);
  const [executing, setExecuting] = useState(false);
  const [stageError, setStageError] = useState<string | null>(null);
  const [confirmOpen, setConfirmOpen] = useState(false);
  // Phase 3 — change-set stage. Dry-run/apply/undo now live in ChangeSetReview
  // (the shared surface used across Graph curation + candidate edits).
  const [changeSetOps, setChangeSetOps] = useState<ChangeOpInput[]>([]);

  const budgetExhausted = catalog?.remaining === 0;

  const reset = useCallback(() => {
    setStage('list');
    setSelected(null);
    setParams({});
    setProposal(null);
    setStageError(null);
    setChangeSetOps([]);
  }, []);

  const pick = useCallback((descriptor: ActionDescriptor) => {
    setSelected(descriptor);
    setParams(initialParamsFor(descriptor.name));
    setProposal(null);
    setStageError(null);
    setStage('form');
  }, []);

  const doPropose = useCallback(async () => {
    if (!selected) return;
    setProposing(true);
    setStageError(null);
    try {
      const result = await propose(selected.name, params);
      if (!result.enabled) {
        setStageError('Actions are disabled on the backend.');
        return;
      }
      if (!result.ok || !result.proposal) {
        setStageError(result.error ?? 'Could not build a proposal for this action.');
        return;
      }
      setProposal(result.proposal);
      // A change-set proposal routes to the diff/apply stage (dry-run first);
      // everything else keeps the single-shot approval card.
      const ops = result.proposal.changeSet;
      if (ops && ops.length > 0) {
        setChangeSetOps(ops);
        setStage('changeset');
        return;
      }
      setStage('card');
    } catch (err) {
      setStageError(err instanceof Error ? err.message : 'Could not propose the action.');
    } finally {
      setProposing(false);
    }
  }, [selected, params, propose]);

  const runExecute = useCallback(async () => {
    if (!selected) return;
    setExecuting(true);
    setStageError(null);
    try {
      const result = await execute(selected.name, params);
      if (!result.ok) {
        setStageError(result.error ?? 'The action could not be executed.');
        return;
      }
      toast.success('Action executed', result.summary || selected.label);
      reset();
    } catch (err) {
      setStageError(err instanceof Error ? err.message : 'The action could not be executed.');
    } finally {
      setExecuting(false);
    }
  }, [selected, params, execute, reset]);

  const onApprove = useCallback(() => {
    if (proposal?.danger === 'high') {
      setConfirmOpen(true);
      return;
    }
    void runExecute();
  }, [proposal, runExecute]);

  const remainingLabel = useMemo(() => {
    if (!catalog) return null;
    if (catalog.remaining == null) return `${catalog.maxPerConversation || '∞'} per chat`;
    return `${catalog.remaining} of ${catalog.maxPerConversation || '∞'} left`;
  }, [catalog]);

  /* Disabled (default) ----------------------------------------------------- */
  if (catalog && !catalog.enabled) {
    return (
      <Card variant="flat" padding="md" className="bg-surface-canvas">
        <EmptyState
          icon={<ShieldAlert size={36} strokeWidth={1} />}
          title="Actions are off"
          description="Operator-gated actions are disabled by default. Enable them on the backend with REOS_AGENT_ACTIONS_ENABLED=1 to launch runs, optimize the portfolio, or curate the knowledge graph from here."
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
          <Wand2 size={15} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          Actions
        </span>
        <div className="flex items-center gap-2">
          {remainingLabel ? (
            <span
              className={cn(
                'text-caption-xs tabular-nums-strict',
                budgetExhausted ? 'text-signal-halt' : 'text-text-muted',
              )}
            >
              {remainingLabel}
            </span>
          ) : null}
          <IconButton aria-label="Refresh actions" tooltip="Refresh" variant="ghost" size="sm" onClick={() => void refresh()}>
            <RefreshCw size={14} strokeWidth={1.5} aria-hidden="true" />
          </IconButton>
        </div>
      </div>

      {error ? (
        <p role="alert" className="mb-3 rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt">
          {error}
        </p>
      ) : null}

      {loading && !catalog ? (
        <div className="space-y-2" aria-busy="true">
          <Skeleton className="h-12 w-full" />
          <Skeleton className="h-12 w-full" />
          <Skeleton className="h-12 w-full" />
        </div>
      ) : stage === 'list' ? (
        <div className="space-y-1.5">
          {budgetExhausted ? (
            <p className="mb-1 inline-flex items-center gap-1.5 rounded-md border border-signal-conditional/40 bg-signal-conditional-soft px-2.5 py-1.5 text-caption-sm text-stone-900">
              <AlertTriangle size={13} strokeWidth={1.75} aria-hidden="true" />
              Action budget reached for this conversation.
            </p>
          ) : null}
          {catalog && catalog.actions.length > 0 ? (
            catalog.actions.map((a) => (
              <button
                key={a.name}
                type="button"
                onClick={() => pick(a)}
                disabled={budgetExhausted}
                className={cn(
                  'flex w-full items-start gap-2 rounded-md border border-border-subtle bg-surface-sheet px-3 py-2 text-left transition-colors duration-micro',
                  'hover:border-border-strong focus-visible:outline-none focus-visible:shadow-focus-green',
                  'disabled:cursor-not-allowed disabled:opacity-50',
                )}
              >
                <span className="min-w-0 flex-1">
                  <span className="flex flex-wrap items-center gap-2">
                    <span className="text-body-sm font-medium text-text-primary">{a.label}</span>
                    <DangerBadge danger={a.danger} />
                  </span>
                  <span className="mt-0.5 block text-caption-sm text-text-secondary">{a.description}</span>
                </span>
                <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" className="mt-1 shrink-0 rotate-180 text-text-muted" />
              </button>
            ))
          ) : (
            <p className="text-caption-sm text-text-muted">No actions are available.</p>
          )}
        </div>
      ) : null}

      {stage === 'form' && selected ? (
        <div className="space-y-3">
          <div className="flex items-center justify-between gap-2">
            <button
              type="button"
              onClick={reset}
              className="inline-flex items-center gap-1 text-caption-sm text-text-secondary hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
            >
              <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" />
              Back
            </button>
            <DangerBadge danger={selected.danger} />
          </div>
          <div>
            <p className="text-body-sm font-medium text-text-primary">{selected.label}</p>
            <p className="text-caption-sm text-text-secondary">{selected.description}</p>
          </div>
          <ActionParamForm action={selected.name} params={params} onChange={setParams} disabled={proposing} />
          {stageError ? (
            <p role="alert" className="rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt">
              {stageError}
            </p>
          ) : null}
          <div className="flex items-center justify-end gap-2">
            <Button variant="ghost" size="sm" onClick={reset} disabled={proposing}>
              Cancel
            </Button>
            <Button
              variant="primary"
              size="sm"
              onClick={() => void doPropose()}
              loading={proposing}
              iconLeft={!proposing ? <Wand2 size={14} strokeWidth={1.75} /> : undefined}
            >
              Propose
            </Button>
          </div>
        </div>
      ) : null}

      {stage === 'card' && proposal ? (
        <div className="space-y-2">
          <button
            type="button"
            onClick={() => setStage('form')}
            disabled={executing}
            className="inline-flex items-center gap-1 text-caption-sm text-text-secondary hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
          >
            <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" />
            Edit params
          </button>
          <ApprovalCard proposal={proposal} executing={executing} onApprove={onApprove} onReject={reset} />
          {stageError ? (
            <p role="alert" className="rounded-md border border-signal-halt/30 bg-signal-halt-soft/40 px-2.5 py-1.5 text-caption-sm text-signal-halt">
              {stageError}
            </p>
          ) : null}
        </div>
      ) : null}

      {stage === 'changeset' ? (
        <div className="space-y-3">
          <button
            type="button"
            onClick={reset}
            className="inline-flex items-center gap-1 text-caption-sm text-text-secondary hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
          >
            <ChevronLeft size={14} strokeWidth={2} aria-hidden="true" />
            Back
          </button>
          <ChangeSetReview
            ops={changeSetOps}
            ctx={{ conversationId }}
            onDone={() => {
              reset();
              void refresh();
            }}
            onCancel={reset}
          />
        </div>
      ) : null}

      {stage === 'list' && catalog ? (
        <div className="mt-4 border-t border-border-subtle pt-3">
          <AuditTrail entries={catalog.recentAudit} />
        </div>
      ) : null}

      <ConfirmDialog
        open={confirmOpen}
        onOpenChange={setConfirmOpen}
        tone="destructive"
        title="Run a high-risk action?"
        description={
          proposal
            ? `${proposal.summary}${proposal.reversible ? '' : ' This action cannot be undone.'}`
            : 'This action is high-risk.'
        }
        confirmLabel="Run it"
        loading={executing}
        onConfirm={() => {
          setConfirmOpen(false);
          void runExecute();
        }}
      />

      {executing && stage === 'card' ? (
        <p className="mt-2 inline-flex items-center gap-1.5 text-caption-xs text-text-muted" aria-live="polite">
          <Loader2 size={12} strokeWidth={1.75} aria-hidden="true" className="motion-safe:animate-spin" />
          Executing…
        </p>
      ) : null}
    </Card>
  );
}

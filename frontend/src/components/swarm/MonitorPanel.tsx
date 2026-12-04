'use client';

/**
 * Autonomous Asset-Class Swarm — Monitor tab.
 *
 * One understandable surface that replaces the former "Insights" + "Mission
 * Control" tabs. A segmented Live | History control switches between:
 *
 *   • Live    — what is happening right now: a hero status card (running/idle,
 *               posture, countries, provider, elapsed, PIDs, inline Stop), a
 *               plain-language throughput strip (each metric tooltip-explained),
 *               a simplified spend card, the latest cycle, and an "Advanced"
 *               disclosure that keeps the model-mix + agent-tree depth but
 *               hidden by default — the core "make it understandable" fix.
 *   • History — past runs: a sortable table of sessions (newest first), each
 *               expandable to its in-window cycle cards. Falls back to the full
 *               cycle history when no sessions have been recorded.
 *
 * Reuses the same telemetry + insights polls as the shared NotificationCenter,
 * so no metric the old panels showed is lost — only re-organised.
 */
import { useCallback, useMemo, useState } from 'react';
import {
  ChevronDown,
  Gauge,
  Layers,
  Moon,
  Network,
  RefreshCcw,
  ShieldCheck,
  Square,
  Zap,
} from 'lucide-react';
import { Card, CardKicker } from '@/components/ui-v2/Card';
import { Chip } from '@/components/ui-v2/Chip';
import { Button } from '@/components/ui-v2/Button';
import { StatusPill } from '@/components/ui-v2/StatusPill';
import { IconButton } from '@/components/ui-v2/IconButton';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { DataTable, type DataTableColumn } from '@/components/ui-v2/DataTable';
import { ConfirmDialog } from '@/components/ui-v2/ConfirmDialog';
import { SimpleTooltip } from '@/components/ui-v2/Tooltip';
import { toast } from '@/components/ui-v2/Toast';
import { useSwarmRunStatus } from '@/hooks/useSwarmRunStatus';
import { useSwarmTelemetry } from '@/hooks/useSwarmTelemetry';
import { useSwarmInsights } from '@/hooks/useSwarmInsights';
import { useSwarmSessions } from '@/hooks/useSwarmSessions';
import { stopSwarmRun, type SwarmCycleReport, type SwarmSession } from '@/lib/api/swarm';
import { SpendPanel } from './monitor/SpendPanel';
import { BackbonePanel } from './monitor/BackbonePanel';
import { ModelMixPanel } from './monitor/ModelMixPanel';
import { AgentTreePanel } from './monitor/AgentTreePanel';
import { SwarmCycleCard } from './monitor/SwarmCycleCard';
import { LandKpiStrip } from './monitor/LandKpiStrip';
import { cn } from '@/lib/utils';

type MonitorView = 'live' | 'history' | 'backbone';

/* ── formatting helpers ──────────────────────────────────────────────────── */
function fmtNum(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v.toLocaleString('en-US');
}

function fmtUsd(v?: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `$${v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`;
}

function fmtDuration(seconds?: number | null): string {
  if (seconds == null || !Number.isFinite(seconds) || seconds < 0) return '—';
  const s = Math.floor(seconds);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const sec = s % 60;
  if (h > 0) return `${h}h ${m}m`;
  if (m > 0) return `${m}m ${sec}s`;
  return `${sec}s`;
}

function fmtDateTime(iso?: string | null): string {
  if (!iso) return '—';
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return iso;
  return new Date(ts).toISOString().replace('T', ' ').slice(0, 16);
}

/** Elapsed seconds between an ISO start and now (or a stop). Null when unknown. */
function elapsedSeconds(startedAt?: string | null, stoppedAt?: string | null): number | null {
  if (!startedAt) return null;
  const start = Date.parse(startedAt);
  if (!Number.isFinite(start)) return null;
  const end = stoppedAt ? Date.parse(stoppedAt) : Date.now();
  if (!Number.isFinite(end)) return null;
  return Math.max(0, Math.floor((end - start) / 1000));
}

/* ── segmented Live | History control ────────────────────────────────────── */
function ViewToggle({
  view,
  onChange,
}: {
  view: MonitorView;
  onChange: (next: MonitorView) => void;
}) {
  return (
    <div
      role="tablist"
      aria-label="Monitor view"
      className="inline-flex items-center gap-1 rounded-md bg-stone-100 p-1"
    >
      {(['live', 'history', 'backbone'] as const).map((value) => {
        const active = view === value;
        return (
          <button
            key={value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => onChange(value)}
            className={cn(
              'h-7 rounded-sm px-3 text-body-sm font-medium capitalize transition-colors duration-micro ease-out-expo',
              'focus-visible:outline-none focus-visible:shadow-focus-green',
              active
                ? 'bg-surface-sheet text-text-primary shadow-float'
                : 'text-text-secondary hover:text-text-primary',
            )}
          >
            {value}
          </button>
        );
      })}
    </div>
  );
}

/* ── a single plain-language throughput metric with a tooltip ───────────────── */
function ThroughputMetric({
  label,
  value,
  help,
  loading,
}: {
  label: string;
  value: React.ReactNode;
  help: string;
  loading?: boolean;
}) {
  return (
    <SimpleTooltip content={help}>
      <div className="min-w-0 cursor-help rounded-md px-1 py-0.5">
        <p className="text-caption-xs font-medium uppercase tracking-[0.14em] text-text-muted">
          {label}
        </p>
        {loading ? (
          <Skeleton className="mt-1 h-6 w-14" />
        ) : (
          <p className="mt-0.5 truncate font-display text-title-sm tabular-nums-strict text-text-primary">
            {value}
          </p>
        )}
      </div>
    </SimpleTooltip>
  );
}

/* ── collapsible "Advanced" disclosure ──────────────────────────────────────── */
function Advanced({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="rounded-lg border border-border-subtle">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center justify-between gap-2 rounded-lg px-4 py-3 text-left transition-colors duration-micro hover:bg-surface-sheet focus-visible:outline-none focus-visible:shadow-focus-green"
      >
        <span className="flex items-center gap-2">
          <Layers size={15} strokeWidth={1.5} aria-hidden="true" className="text-text-muted" />
          <span className="text-body-sm font-medium text-text-primary">Advanced</span>
          <span className="text-caption-sm text-text-muted">model mix · agent tree</span>
        </span>
        <ChevronDown
          size={16}
          strokeWidth={1.5}
          aria-hidden="true"
          className={cn(
            'shrink-0 text-text-muted transition-transform duration-micro',
            open && 'rotate-180',
          )}
        />
      </button>
      {open ? <div className="space-y-6 border-t border-border-subtle p-4">{children}</div> : null}
    </div>
  );
}

/* ── Live view ──────────────────────────────────────────────────────────────── */
function LiveView() {
  const status = useSwarmRunStatus();
  const telemetry = useSwarmTelemetry();
  const insights = useSwarmInsights();
  // The active session is the authoritative source for the launch provider +
  // chosen countries + start time (telemetry posture does not carry them).
  const sessions = useSwarmSessions();

  const [confirmStop, setConfirmStop] = useState(false);
  const [stopping, setStopping] = useState(false);

  const posture = telemetry.data?.posture;
  const enabled = posture?.enabled ?? insights.data?.enabled ?? false;
  const mode = posture?.mode ?? insights.data?.mode ?? 'shadow';
  const isSpending = enabled && mode === 'live';
  const running = status.data?.running ?? false;

  const failedNoData = !!telemetry.error && !telemetry.data && !telemetry.loading;
  const firstLoad = telemetry.loading && !telemetry.data;

  const activeSession = sessions.data?.sessions.find((s) => s.status === 'running') ?? null;
  const countries =
    activeSession?.countries && activeSession.countries.length > 0
      ? activeSession.countries
      : posture?.countryIso2
        ? [posture.countryIso2]
        : insights.data?.countryIso2
          ? [insights.data.countryIso2]
          : [];
  const provider = activeSession?.provider ?? null;
  const startedAt =
    activeSession?.startedAt ??
    telemetry.data?.agentTree.startedAt ??
    insights.data?.latest?.startedAt ??
    null;
  const elapsed = elapsedSeconds(startedAt);
  const throughput = telemetry.data?.throughput;
  const latestCycle = insights.data?.latest ?? insights.data?.cycles?.[0] ?? null;
  const daemonPid = status.data?.daemonPid ?? null;
  const workerPids = status.data?.workerPids ?? [];

  const doStop = useCallback(async () => {
    setConfirmStop(false);
    setStopping(true);
    try {
      await stopSwarmRun();
      toast.success('Swarm run stopping', 'Daemon + worker signalled; budget + KG persist.');
      void status.refresh();
    } catch (err) {
      toast.error('Could not stop run', err instanceof Error ? err.message : 'Unknown error');
    } finally {
      setStopping(false);
    }
  }, [status]);

  return (
    <div className="space-y-6">
      {/* Hero status card */}
      <Card variant="flat" padding="none" className="overflow-hidden">
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-border-subtle px-4 py-3">
          <div className="flex items-center gap-2">
            <Gauge size={16} strokeWidth={1.5} className="text-brand-green-700" />
            <p className="text-body-sm font-medium text-text-primary">Live status</p>
            <StatusPill
              variant={
                failedNoData
                  ? 'provider-down'
                  : running
                    ? 'provider-ready'
                    : 'provider-warming'
              }
              size="sm"
            >
              {failedNoData ? 'UNAVAILABLE' : running ? 'RUNNING' : 'IDLE'}
            </StatusPill>
          </div>
          <div className="flex items-center gap-2">
            {running ? (
              <Button
                variant="destructive"
                size="sm"
                onClick={() => setConfirmStop(true)}
                loading={stopping}
                iconLeft={!stopping ? <Square size={14} strokeWidth={1.75} /> : undefined}
              >
                Stop run
              </Button>
            ) : null}
            <IconButton
              aria-label="Refresh live status"
              variant="ghost"
              size="md"
              tooltip="Refresh"
              onClick={() => {
                void status.refresh();
                void telemetry.refresh();
                void insights.refresh();
              }}
            >
              <RefreshCcw
                size={16}
                strokeWidth={1.5}
                className={status.loading || telemetry.loading ? 'motion-safe:animate-spin' : ''}
              />
            </IconButton>
          </div>
        </header>

        <div className="grid grid-cols-2 gap-4 p-4 sm:grid-cols-3 lg:grid-cols-6">
          <Fact label="Posture" value={isSpending ? 'Live (spending)' : enabled ? 'Shadow' : 'Off'} loading={firstLoad} />
          <Fact label="Mode" value={mode} loading={firstLoad} />
          <Fact
            label="Countries"
            value={countries.length > 0 ? countries.join(', ') : '—'}
            loading={firstLoad}
          />
          <Fact label="Provider" value={provider || '—'} loading={firstLoad} />
          <Fact label="Elapsed" value={running ? fmtDuration(elapsed) : '—'} loading={firstLoad} />
          <Fact label="Daemon PID" value={daemonPid != null ? String(daemonPid) : '—'} loading={firstLoad} />
          <Fact
            label="Worker PIDs"
            value={workerPids.length > 0 ? workerPids.join(', ') : '—'}
            loading={firstLoad}
          />
        </div>

        {/* Spec 5: prominent live spend bar (shown when telemetry has spend data) */}
        {telemetry.data?.spend ? (
          <div className="mx-4 mb-3 rounded-md border border-border-subtle bg-surface-canvas px-4 py-2.5">
            <div className="flex items-center justify-between gap-3">
              <span className="text-caption-sm font-medium text-text-secondary">Spend today</span>
              <span className="text-body-sm font-semibold tabular-nums-strict text-text-primary">
                ${((telemetry.data.spend.usd?.spent ?? 0)).toFixed(2)} / ${((telemetry.data.spend.usd?.ceiling ?? 0)).toFixed(0)}
              </span>
            </div>
            <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-stone-200" role="meter" aria-label="Budget used">
              <span className="block h-full rounded-full bg-brand-gradient transition-[width]"
                style={{ width: `${Math.min(100, ((telemetry.data.spend.usd?.spent ?? 0) / (telemetry.data.spend.usd?.ceiling || 1)) * 100)}%` }} />
            </div>
            <p className="mt-1 text-caption-xs text-text-muted">
              ${(((telemetry.data.spend.usd?.ceiling ?? 0) - (telemetry.data.spend.usd?.spent ?? 0))).toFixed(2)} remaining
              {telemetry.data.spend.usd?.ceiling ? ` · ${Math.round(((telemetry.data.spend.usd?.spent ?? 0) / telemetry.data.spend.usd.ceiling) * 100)}% used` : ''}
            </p>
          </div>
        ) : null}
      </Card>

      {/* No-spend banner (kept loud) */}
      {!isSpending ? (
        <div
          role="status"
          className="flex items-start gap-3 rounded-lg border border-signal-conditional/40 bg-signal-conditional-soft/40 px-4 py-3"
        >
          <span aria-hidden="true" className="mt-0.5 text-stone-900">
            {enabled ? <Moon size={16} strokeWidth={1.5} /> : <ShieldCheck size={16} strokeWidth={1.5} />}
          </span>
          <div className="min-w-0">
            <p className="text-body-sm font-medium text-stone-900">
              {enabled ? 'Swarm is in SHADOW mode — no spend' : 'Swarm is OFF — shadow mode (no spend)'}
            </p>
            <p className="mt-0.5 text-caption-sm text-text-secondary">
              Desks plan queries and read KG priors but never enqueue paid discovery jobs. This is
              an experimental, off-by-default feature.
            </p>
          </div>
        </div>
      ) : null}

      {/* Non-fatal telemetry error */}
      {telemetry.error && !telemetry.loading ? (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-signal-halt/30 bg-signal-halt-soft/40 px-4 py-3 text-body-sm text-signal-halt"
        >
          <Zap size={14} strokeWidth={1.5} aria-hidden="true" className="mt-0.5 shrink-0" />
          <div className="min-w-0">
            <p className="font-medium">{telemetry.error}</p>
            {failedNoData ? (
              <p className="mt-0.5 text-caption-sm text-text-secondary">
                The cockpit reached the backend but the swarm telemetry endpoint did not respond.
                Confirm the FastAPI server is running with the latest routes (
                <code className="rounded-sm bg-surface-sheet px-1 py-0.5 font-mono text-mono-sm">
                  uvicorn src.api.app:app --port 8000
                </code>
                ), then retry.
              </p>
            ) : null}
          </div>
        </div>
      ) : null}

      {/* Land KPIs at a glance — the headline of the Live view. */}
      <LandKpiStrip />

      {/* Plain-language throughput strip (how the swarm got there) */}
      <Card variant="flat" padding="none" className="overflow-hidden">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">How the swarm is working</p>
        </header>
        <div className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-3 lg:grid-cols-5">
          <ThroughputMetric
            label="Cycles"
            value={fmtNum(throughput?.cycleCount)}
            help="How many planning cycles the swarm has completed. Each cycle walks a batch of regions and runs the asset-class desks."
            loading={firstLoad}
          />
          <ThroughputMetric
            label="Regions walked"
            value={fmtNum(throughput?.regionsCovered)}
            help="Geographic regions the autonomous walk has visited across all cycles."
            loading={firstLoad}
          />
          <ThroughputMetric
            label="Desks run"
            value={fmtNum(throughput?.desksRun)}
            help="Asset-class-specialist desks executed (one per asset class per region per cycle)."
            loading={firstLoad}
          />
          <ThroughputMetric
            label="KG entities"
            value={fmtNum(throughput?.kgEntities)}
            help="Total entities in the cross-run Knowledge Graph — the accumulated memory the swarm reads and writes."
            loading={firstLoad}
          />
          <ThroughputMetric
            label="LLM calls"
            value={fmtNum(telemetry.data?.spend.llmCalls)}
            help="Language-model calls made so far. Each call is metered toward the budget."
            loading={firstLoad}
          />
        </div>
      </Card>

      {/* Simplified spend */}
      <SpendPanel spend={telemetry.data?.spend} loading={telemetry.loading} unavailable={failedNoData} />

      {/* Latest cycle */}
      <div>
        <CardKicker className="mb-2 px-1">Latest cycle</CardKicker>
        {firstLoad ? (
          <Card variant="flat" padding="md">
            <div className="space-y-3" aria-busy="true">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="h-5 w-2/5" />
              <div className="flex gap-4 pt-2">
                <Skeleton className="h-10 w-20" />
                <Skeleton className="h-10 w-20" />
                <Skeleton className="h-10 w-20" />
              </div>
            </div>
          </Card>
        ) : latestCycle ? (
          <SwarmCycleCard cycle={latestCycle} defaultOpen />
        ) : (
          <EmptyState
            icon={<Gauge size={40} strokeWidth={1} />}
            title="No cycle yet"
            description="The swarm has not completed a cycle. Start a run from the Map tab; the latest cycle will appear here."
            tone="neutral"
          />
        )}
      </div>

      {/* Advanced — model mix + agent tree, hidden by default; collapsed when empty (Spec 5) */}
      {(telemetry.data?.modelMix?.length || telemetry.data?.agentTree?.regions?.length) ? (
      <Advanced>
        <ModelMixPanel
          modelMix={telemetry.data?.modelMix}
          loading={telemetry.loading}
          unavailable={failedNoData}
        />
        <AgentTreePanel
          agentTree={telemetry.data?.agentTree}
          loading={telemetry.loading}
          unavailable={failedNoData}
        />
      </Advanced>
      ) : null}

      <ConfirmDialog
        open={confirmStop}
        onOpenChange={setConfirmStop}
        tone="destructive"
        title="Stop the active swarm run?"
        description="This signals the daemon + worker to halt. Spend already recorded and KG entities already written are preserved."
        confirmLabel="Stop run"
        loading={stopping}
        onConfirm={() => void doStop()}
      />
    </div>
  );
}

/** A labelled fact in the hero card. */
function Fact({
  label,
  value,
  loading,
}: {
  label: string;
  value: React.ReactNode;
  loading?: boolean;
}) {
  return (
    <div className="min-w-0">
      <p className="text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
        {label}
      </p>
      {loading ? (
        <Skeleton className="mt-1 h-4 w-16" />
      ) : (
        <p className="mt-0.5 truncate text-body-md capitalize tabular-nums-strict text-text-primary">
          {value}
        </p>
      )}
    </div>
  );
}

/* ── History view ─────────────────────────────────────────────────────────── */
function statusPillVariant(status: SwarmSession['status']) {
  if (status === 'running') return 'provider-ready' as const;
  if (status === 'stopped') return 'provider-warming' as const;
  return 'provider-down' as const;
}

function HistoryView() {
  const sessions = useSwarmSessions();
  const insights = useSwarmInsights();
  const [expanded, setExpanded] = useState<string[]>([]);

  const rows = sessions.data?.sessions ?? [];
  // Memoised so its identity only changes with the feed — keeps the
  // `cyclesForSession` callback (and thus DataTable) stable across polls.
  const allCycles = useMemo(() => insights.data?.cycles ?? [], [insights.data?.cycles]);

  /** The cycles that fall inside a session's [startedAt, stoppedAt|now] window. */
  const cyclesForSession = useCallback(
    (session: SwarmSession): SwarmCycleReport[] => {
      const start = Date.parse(session.startedAt);
      if (!Number.isFinite(start)) return [];
      const end = session.stoppedAt ? Date.parse(session.stoppedAt) : Date.now();
      return allCycles.filter((c) => {
        const t = Date.parse(c.startedAt);
        return Number.isFinite(t) && t >= start && t <= (Number.isFinite(end) ? end : Date.now());
      });
    },
    [allCycles],
  );

  const columns = useMemo<DataTableColumn<SwarmSession>[]>(
    () => [
      {
        id: 'started',
        header: 'Started',
        width: 150,
        sortBy: (a, b) => a.startedAt.localeCompare(b.startedAt),
        cell: (s) => (
          <span className="font-mono text-mono-sm tabular-nums-strict text-text-primary">
            {fmtDateTime(s.startedAt)}
          </span>
        ),
      },
      {
        id: 'status',
        header: 'Status',
        width: 100,
        cell: (s) => (
          <StatusPill variant={statusPillVariant(s.status)} size="sm">
            {s.status.toUpperCase()}
          </StatusPill>
        ),
      },
      {
        id: 'duration',
        header: 'Duration',
        align: 'right',
        sortBy: (a, b) => (a.durationSeconds ?? -1) - (b.durationSeconds ?? -1),
        cell: (s) => fmtDuration(s.durationSeconds),
      },
      {
        id: 'countries',
        header: 'Countries',
        cell: (s) => (
          <span className="truncate text-text-secondary">
            {s.countries.length > 0 ? s.countries.join(', ') : '—'}
          </span>
        ),
      },
      {
        id: 'provider',
        header: 'Provider',
        cell: (s) => <span className="capitalize text-text-secondary">{s.provider || '—'}</span>,
      },
      {
        id: 'mode',
        header: 'Mode',
        cell: (s) => (
          <Chip variant={s.mode === 'live' ? 'proceed' : 'neutral'} size="sm">
            {s.mode || '—'}
          </Chip>
        ),
      },
      {
        id: 'cycles',
        header: 'Cycles',
        align: 'right',
        sortBy: (a, b) => a.cycles - b.cycles,
        cell: (s) => fmtNum(s.cycles),
      },
      {
        id: 'regions',
        header: 'Regions',
        align: 'right',
        sortBy: (a, b) => a.regionsCovered - b.regionsCovered,
        cell: (s) => fmtNum(s.regionsCovered),
      },
      {
        id: 'candidates',
        header: 'Candidates',
        align: 'right',
        sortBy: (a, b) => (a.candidatesDiscovered ?? -1) - (b.candidatesDiscovered ?? -1),
        cell: (s) => fmtNum(s.candidatesDiscovered),
      },
      {
        id: 'usd',
        header: 'USD',
        align: 'right',
        sortBy: (a, b) => a.usdSpent - b.usdSpent,
        cell: (s) => fmtUsd(s.usdSpent),
      },
    ],
    [],
  );

  const renderExpanded = useCallback(
    (s: SwarmSession) => {
      const cyc = cyclesForSession(s);
      if (cyc.length === 0) {
        return (
          <p className="text-body-sm text-text-muted">
            No per-cycle reports fall within this session&rsquo;s window.
          </p>
        );
      }
      return (
        <div className="space-y-4">
          {cyc.map((cycle, i) => (
            <SwarmCycleCard key={cycle.cycleId || `cycle-${i}`} cycle={cycle} defaultOpen={false} />
          ))}
        </div>
      );
    },
    [cyclesForSession],
  );

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-body-sm text-text-secondary">
          Past and active runs, newest first. Expand a row for its cycle reports.
        </p>
        <div className="flex items-center gap-2">
          <Chip variant={sessions.transport === 'polling' ? 'info' : 'neutral'} size="sm">
            {sessions.transport === 'polling' ? 'Polling' : 'Idle'}
          </Chip>
          <IconButton
            aria-label="Refresh sessions"
            variant="ghost"
            size="md"
            tooltip="Refresh"
            onClick={() => void sessions.refresh()}
          >
            <RefreshCcw
              size={16}
              strokeWidth={1.5}
              className={sessions.loading ? 'motion-safe:animate-spin' : ''}
            />
          </IconButton>
        </div>
      </div>

      {/* Session ledger error (non-fatal) */}
      {sessions.error && !sessions.loading && rows.length === 0 ? (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-lg border border-signal-halt/30 bg-signal-halt-soft/40 px-4 py-3 text-body-sm text-signal-halt"
        >
          <Zap size={14} strokeWidth={1.5} aria-hidden="true" className="mt-0.5 shrink-0" />
          <p className="font-medium">{sessions.error}</p>
        </div>
      ) : null}

      {rows.length > 0 ? (
        <DataTable<SwarmSession>
          rows={rows}
          columns={columns}
          rowKey={(s) => s.sessionId}
          defaultSortId="started"
          defaultSortDir="desc"
          ariaLabel="Swarm run sessions"
          loading={sessions.loading && !sessions.data}
          expandedKeys={expanded}
          onRowClick={(s) =>
            setExpanded((prev) =>
              prev.includes(s.sessionId)
                ? prev.filter((id) => id !== s.sessionId)
                : [...prev, s.sessionId],
            )
          }
          renderExpanded={renderExpanded}
        />
      ) : sessions.loading && !sessions.data ? (
        <DataTable<SwarmSession>
          rows={[]}
          columns={columns}
          rowKey={(s) => s.sessionId}
          loading
          ariaLabel="Swarm run sessions"
        />
      ) : (
        // No session ledger yet — fall back to the full cycle history so the
        // History view is never blank when cycles exist.
        <HistoryCycleFallback cycles={allCycles} loading={insights.loading && !insights.data} />
      )}
    </div>
  );
}

/** Fallback for History when no run sessions are recorded: the raw cycle feed. */
function HistoryCycleFallback({
  cycles,
  loading,
}: {
  cycles: SwarmCycleReport[];
  loading: boolean;
}) {
  if (loading) {
    return (
      <div className="space-y-4">
        {[0, 1].map((i) => (
          <Card key={i} variant="flat" padding="md">
            <div className="space-y-3" aria-busy="true">
              <Skeleton className="h-3 w-24" />
              <Skeleton className="h-5 w-2/5" />
            </div>
          </Card>
        ))}
      </div>
    );
  }
  if (cycles.length === 0) {
    return (
      <EmptyState
        icon={<Network size={48} strokeWidth={1} />}
        title="No runs yet"
        description={
          <>
            No run sessions have been recorded. Launch one from the Map tab, or start the swarm with{' '}
            <code className="rounded-sm bg-surface-sheet px-1.5 py-0.5 font-mono text-mono-sm text-text-secondary">
              python -m src.runtime.swarm
            </code>
            .
          </>
        }
        tone="neutral"
      />
    );
  }
  return (
    <div className="space-y-4">
      <p className="text-caption-sm text-text-muted">
        No session ledger yet — showing the raw cycle history.
      </p>
      {cycles.map((cycle, i) => (
        <SwarmCycleCard key={cycle.cycleId || `cycle-${i}`} cycle={cycle} defaultOpen={i === 0} />
      ))}
    </div>
  );
}

/* ── shell ──────────────────────────────────────────────────────────────────── */
export function MonitorPanel() {
  const [view, setView] = useState<MonitorView>('live');

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between gap-3">
        <ViewToggle view={view} onChange={setView} />
      </div>
      {view === 'live' ? <LiveView /> : view === 'history' ? <HistoryView /> : <BackbonePanel />}
    </div>
  );
}

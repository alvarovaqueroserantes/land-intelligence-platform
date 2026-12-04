'use client';

/**
 * Swarm run launcher — the top control row of the /swarm Map tab.
 *
 * Gives the operator the two pre-run choices the product owner asked for, in one
 * place, without leaving the map:
 *   1. Country focus — which countries the autonomous random-region walk looks
 *      at (the load-bearing business case). Backed by a curated ISO-3166 list so
 *      undiscovered countries are selectable; discovered-count badges come from
 *      the live candidate summary.
 *   2. LLM provider — Claude (default) vs DeepSeek for the discovery tiers.
 *      Google Places / Brave are unaffected.
 *
 * Start is confirmed (a live run spends) and disabled while a run is active;
 * Stop halts the daemon + worker. Everything else on the tab (the map, the
 * other tabs) is unchanged.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { CircleStop, Clock, DollarSign, Infinity as InfinityIcon, Layers, Loader2, Play, Search, ShieldCheck, Square } from 'lucide-react';
import { Card, CardHeader, CardTitle, CardDescription } from '@/components/ui-v2/Card';
import { Button } from '@/components/ui-v2/Button';
import { Chip } from '@/components/ui-v2/Chip';
import { ConfirmDialog } from '@/components/ui-v2/ConfirmDialog';
import { toast } from '@/components/ui-v2/Toast';
import { useSwarmCandidates } from '@/hooks/useSwarmCandidates';
import {
  getSwarmRunStatus,
  startSwarmRun,
  stopSwarmRun,
  WEB_SEARCH_PROVIDERS,
  type SwarmGeoProvider,
  type SwarmProvider,
  type SwarmWebSearchProvider,
} from '@/lib/api/swarm';
import { SE_ASIA_CODES, SWARM_COUNTRY_GROUPS } from '@/lib/swarm/countries';

const PROVIDERS: { value: SwarmProvider; label: string; hint: string }[] = [
  { value: 'deepseek', label: 'DeepSeek', hint: 'Default — low cost ($0.14/M), OpenAI-compatible' },
  { value: 'claude', label: 'Claude', hint: 'Anthropic — premium quality; requires a valid Claude key' },
];

const GEO_PROVIDERS: { value: SwarmGeoProvider; label: string; hint: string }[] = [
  { value: 'google', label: 'Google', hint: 'Google Places, Routes, Elevation — full signal, paid' },
  { value: 'free', label: 'Free/OSM', hint: 'Overpass, OSRM, Open Topo Data — zero-cost, open data' },
];

// Moved to @/lib/api/swarm — imported below as WEB_SEARCH_PROVIDERS

// Run-duration presets. `hours: 0` = unlimited (run until manually stopped).
const DURATION_PRESETS: { label: string; hours: number; hint: string }[] = [
  { label: '6h', hours: 6, hint: 'Stop automatically after 6 wall-clock hours' },
  { label: '12h', hours: 12, hint: 'Stop automatically after 12 wall-clock hours' },
  { label: '24h', hours: 24, hint: 'Stop automatically after 24 wall-clock hours' },
  { label: '48h', hours: 48, hint: 'Stop automatically after 48 wall-clock hours' },
  { label: 'Unlimited', hours: 0, hint: 'Run until you press Stop — no time limit' },
];

// H3 discovery depth. Higher resolution = smaller cells = more coverage + more cost.
const DEPTH_PRESETS: { label: string; value: number; hint: string }[] = [
  { label: 'Coarse', value: 2, hint: '≈1–2 cells/country, fastest & cheapest' },
  { label: 'Balanced', value: 3, hint: 'More cells, more parcels' },
  { label: 'Deep', value: 4, hint: 'Dozens of cells/country — richest, higher cost' },
];

// Per-run money fuse (USD). `value: 0` = uncapped (run until time/exhaustion/manual stop).
const SPEND_PRESETS: { label: string; value: number; hint: string }[] = [
  { label: '$25', value: 25, hint: 'Pause the day cleanly once spend reaches $25' },
  { label: '$50', value: 50, hint: 'Pause the day cleanly once spend reaches $50' },
  { label: '$100', value: 100, hint: 'Pause the day cleanly once spend reaches $100' },
  { label: '$250', value: 250, hint: 'Pause the day cleanly once spend reaches $250' },
  { label: 'Uncapped', value: 0, hint: 'No money limit — run until time / exhaustion / manual stop' },
];

const STATUS_POLL_MS = 8000;

export function SwarmRunControl() {
  // Discovered-count badges (live candidate facet counts).
  const { data: candidates } = useSwarmCandidates({});
  const byCountry = candidates?.summary.byCountry ?? {};

  const [selected, setSelected] = useState<Set<string>>(() => new Set(SE_ASIA_CODES));
  const [provider, setProvider] = useState<SwarmProvider>('deepseek');
  const [geoProvider, setGeoProvider] = useState<SwarmGeoProvider>('free');
  // Multi-select ordered web search providers — first in list = highest priority
  const [webSearchProviders, setWebSearchProviders] = useState<SwarmWebSearchProvider[]>(['tavily', 'deepseek_ddg']);
  // Run autonomy: wall-clock cap in hours (0 = unlimited) + auto-stop-on-exhaustion.
  const [hours, setHours] = useState<number>(12);
  const [stopWhenExhausted, setStopWhenExhausted] = useState<boolean>(false);
  // Discovery depth (H3 resolution: 2 Coarse / 3 Balanced / 4 Deep) + per-run USD fuse (0 = uncapped).
  const [regionResolution, setRegionResolution] = useState<number>(2);
  const [usdCeiling, setUsdCeiling] = useState<number>(0);  // Uncapped by default (no daily budget)
  const [query, setQuery] = useState('');
  const [confirmOpen, setConfirmOpen] = useState(false);
  const [starting, setStarting] = useState(false);
  const [stopping, setStopping] = useState(false);
  const [running, setRunning] = useState(false);

  const mountedRef = useRef(true);

  const refreshStatus = useCallback(async () => {
    try {
      const status = await getSwarmRunStatus();
      if (mountedRef.current) setRunning(status.running);
    } catch {
      /* status is best-effort — leave the last known value */
    }
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    void refreshStatus();
    const timer = setInterval(() => void refreshStatus(), STATUS_POLL_MS);
    return () => {
      mountedRef.current = false;
      clearInterval(timer);
    };
  }, [refreshStatus]);

  const toggle = useCallback((code: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(code)) next.delete(code);
      else next.add(code);
      return next;
    });
  }, []);

  const groups = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return SWARM_COUNTRY_GROUPS;
    return SWARM_COUNTRY_GROUPS.map((g) => ({
      region: g.region,
      countries: g.countries.filter(
        (c) => c.name.toLowerCase().includes(q) || c.code.toLowerCase().includes(q),
      ),
    })).filter((g) => g.countries.length > 0);
  }, [query]);

  const selectedCount = selected.size;
  const canStart = selectedCount > 0 && !running && !starting;

  // Human-readable summary of the chosen stop policy, for the confirm dialog.
  const durationSummary =
    (hours > 0 ? `max ${hours}h` : 'no time limit') +
    (stopWhenExhausted ? ', auto-stop when exhausted' : '');

  // Depth label for the confirm dialog (falls back to the raw resolution).
  const depthLabel =
    DEPTH_PRESETS.find((d) => d.value === regionResolution)?.label ?? `r${regionResolution}`;

  const doStart = useCallback(async () => {
    setConfirmOpen(false);
    setStarting(true);
    try {
      const res = await startSwarmRun({
        countries: Array.from(selected),
        provider,
        geoProvider,
        webSearchProviders,
        mode: 'live',
        hours,
        stopWhenExhausted,
        regionResolution,
        usdCeiling,
      });
      if (res.started) {
        toast.success(
          'Swarm run started',
          `${res.countries?.length ?? selectedCount} countries · ${provider} · daemon ${res.daemonPid ?? '?'}`,
        );
        setRunning(true);
      } else {
        toast.error('Could not start run', res.error ?? 'Unknown error');
      }
    } catch (err) {
      toast.error('Could not start run', err instanceof Error ? err.message : 'Unknown error');
    } finally {
      if (mountedRef.current) setStarting(false);
      void refreshStatus();
    }
  }, [
    selected,
    provider,
    geoProvider,
    webSearchProviders,
    hours,
    stopWhenExhausted,
    regionResolution,
    usdCeiling,
    selectedCount,
    refreshStatus,
  ]);

  const doStop = useCallback(async () => {
    setStopping(true);
    try {
      await stopSwarmRun();
      toast.success('Swarm run stopping', 'Daemon + worker signalled; budget + KG persist.');
      setRunning(false);
    } catch (err) {
      toast.error('Could not stop run', err instanceof Error ? err.message : 'Unknown error');
    } finally {
      if (mountedRef.current) setStopping(false);
      void refreshStatus();
    }
  }, [refreshStatus]);

  return (
    <Card variant="flat" padding="lg" className="mb-4">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <CardHeader className="p-0">
          <CardTitle className="text-title-sm">Start a run</CardTitle>
          <CardDescription>
            Focus the autonomous walk on chosen countries with a chosen discovery model.
            {running ? ' A run is currently active.' : ''}
          </CardDescription>
        </CardHeader>

        <div className="flex items-center gap-2">
          {running ? (
            <Button
              variant="destructive"
              size="sm"
              onClick={() => void doStop()}
              loading={stopping}
              iconLeft={!stopping ? <Square size={14} strokeWidth={1.75} /> : undefined}
            >
              Stop run
            </Button>
          ) : (
            <Button
              variant="primary"
              size="sm"
              disabled={!canStart}
              onClick={() => setConfirmOpen(true)}
              iconLeft={
                starting ? (
                  <Loader2 size={14} className="animate-spin" />
                ) : (
                  <Play size={14} strokeWidth={1.75} />
                )
              }
            >
              Start run
            </Button>
          )}
        </div>
      </div>

      {/* Provider toggle */}
      <div className="mt-4">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Discovery model
        </p>
        <div className="flex flex-wrap gap-2">
          {PROVIDERS.map((p) => (
            <Chip
              key={p.value}
              interactive
              selected={provider === p.value}
              onClick={() => setProvider(p.value)}
              title={p.hint}
              disabled={running}
            >
              {p.label}
            </Chip>
          ))}
        </div>
      </div>

      {/* Geo Provider toggle — Google (paid) vs Free/OSM (zero-cost) */}
      <div className="mt-3">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Geo & maps provider
        </p>
        <div className="flex flex-wrap gap-2">
          {GEO_PROVIDERS.map((p) => (
            <Chip
              key={p.value}
              interactive
              selected={geoProvider === p.value}
              onClick={() => setGeoProvider(p.value)}
              title={p.hint}
              disabled={running}
            >
              {p.label}
            </Chip>
          ))}
        </div>
      </div>

      {/* Web Search providers — multi-select with priority ordering */}
      <div className="mt-3">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Web search cascade <span className="normal-case font-normal tracking-normal text-text-quaternary">(first available wins, falls through)</span>
        </p>
        <div className="space-y-1">
          {WEB_SEARCH_PROVIDERS.map((p, i) => {
            const active = webSearchProviders.includes(p.value);
            const idx = active ? webSearchProviders.indexOf(p.value) : -1;
            return (
              <div
                key={p.value}
                className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-body-sm transition ${
                  active
                    ? 'border-brand-green-300 bg-brand-green-50/60 dark:border-brand-green-700 dark:bg-brand-green-950/40'
                    : 'border-border-light bg-surface-secondary'
                } ${running ? 'pointer-events-none opacity-60' : 'cursor-pointer'}`}
                onClick={() => {
                  if (running) return;
                  setWebSearchProviders((prev) => {
                    if (prev.includes(p.value)) return prev.filter((x) => x !== p.value);
                    return [...prev, p.value];
                  });
                }}
                title={p.description}
              >
                <input
                  type="checkbox"
                  checked={active}
                  readOnly
                  className="h-4 w-4 accent-brand-green-700"
                />
                <div className="flex-1 min-w-0">
                  <span className="font-medium text-text-primary">{p.label}</span>
                  <span className="ml-2 text-text-quaternary">{p.description}</span>
                </div>
                {active && (
                  <span className="shrink-0 rounded-full bg-brand-green-700 px-2 py-0.5 text-xs font-semibold text-white">
                    #{idx + 1}
                  </span>
                )}
                <span className="text-caption-xs text-text-quaternary">{p.cost}</span>
              </div>
            );
          })}
        </div>
        {webSearchProviders.length === 0 && (
          <p className="mt-1 text-caption-sm text-amber-700 dark:text-amber-400">
            ⚠️ At least one provider required — DDG will be added automatically
          </p>
        )}
      </div>

      {/* Run duration — how long the autonomous walk runs before it stops itself */}
      <div className="mt-3">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Run duration
        </p>
        <div className="flex flex-wrap gap-2">
          {DURATION_PRESETS.map((d) => (
            <Chip
              key={d.label}
              interactive
              selected={hours === d.hours}
              onClick={() => setHours(d.hours)}
              title={d.hint}
              disabled={running}
              prefix={
                d.hours === 0 ? (
                  <InfinityIcon size={14} strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <Clock size={14} strokeWidth={1.75} aria-hidden="true" />
                )
              }
            >
              {d.label}
            </Chip>
          ))}
        </div>
        <div className="mt-2 flex flex-wrap gap-2">
          <Chip
            interactive
            selected={stopWhenExhausted}
            onClick={() => setStopWhenExhausted((v) => !v)}
            title="Stop automatically once the discovery walk is exhausted (no new regions/candidates)."
            disabled={running}
            prefix={<CircleStop size={14} strokeWidth={1.75} aria-hidden="true" />}
          >
            Auto-stop when no new data
          </Chip>
        </div>
      </div>

      {/* Discovery depth — H3 resolution: coverage ↔ cost tradeoff */}
      <div className="mt-3">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Discovery depth
        </p>
        <div className="flex flex-wrap gap-2">
          {DEPTH_PRESETS.map((d) => (
            <Chip
              key={d.value}
              interactive
              selected={regionResolution === d.value}
              onClick={() => setRegionResolution(d.value)}
              title={d.hint}
              disabled={running}
              prefix={<Layers size={14} strokeWidth={1.75} aria-hidden="true" />}
            >
              {d.label}
            </Chip>
          ))}
        </div>
      </div>

      {/* Max spend — per-run money fuse; 0 = uncapped */}
      <div className="mt-3">
        <p className="mb-1.5 text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
          Max spend
        </p>
        <div className="flex flex-wrap gap-2">
          {SPEND_PRESETS.map((s) => (
            <Chip
              key={s.value}
              interactive
              selected={usdCeiling === s.value}
              onClick={() => setUsdCeiling(s.value)}
              title={s.hint}
              disabled={running}
              prefix={
                s.value === 0 ? (
                  <ShieldCheck size={14} strokeWidth={1.75} aria-hidden="true" />
                ) : (
                  <DollarSign size={14} strokeWidth={1.75} aria-hidden="true" />
                )
              }
            >
              {s.label}
            </Chip>
          ))}
        </div>
        <p className="mt-1 text-caption-sm text-text-quaternary">
          Run pauses cleanly if the day&apos;s spend hits this cap.
        </p>
      </div>

      {/* Country focus */}
      <div className="mt-4">
        <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
          <p className="text-caption-sm font-medium uppercase tracking-wide text-text-tertiary">
            Country focus · {selectedCount} selected
          </p>
          <div className="flex items-center gap-3">
            <button
              type="button"
              className="text-caption-sm text-brand-green-700 hover:underline disabled:opacity-40"
              onClick={() => setSelected(new Set(SE_ASIA_CODES))}
              disabled={running}
            >
              SE Asia
            </button>
            <button
              type="button"
              className="text-caption-sm text-text-secondary hover:underline disabled:opacity-40"
              onClick={() => setSelected(new Set())}
              disabled={running}
            >
              Clear
            </button>
          </div>
        </div>

        <div className="relative mb-3 max-w-xs">
          <Search
            size={14}
            strokeWidth={1.5}
            aria-hidden="true"
            className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-text-tertiary"
          />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search countries…"
            aria-label="Search countries"
            className="h-8 w-full rounded-md border border-border-subtle bg-surface-sheet pl-8 pr-3 text-body-sm text-text-primary placeholder:text-text-tertiary focus-visible:outline-none focus-visible:shadow-focus-green"
          />
        </div>

        <div className="space-y-3">
          {groups.map((g) => (
            <div key={g.region}>
              <p className="mb-1.5 text-caption-sm text-text-tertiary">{g.region}</p>
              <div className="flex flex-wrap gap-1.5">
                {g.countries.map((c) => {
                  const count = byCountry[c.code] ?? 0;
                  return (
                    <Chip
                      key={c.code}
                      interactive
                      size="sm"
                      selected={selected.has(c.code)}
                      onClick={() => toggle(c.code)}
                      disabled={running}
                      suffix={
                        count > 0 ? (
                          <span className="tabular-nums text-text-tertiary">{count}</span>
                        ) : undefined
                      }
                      title={count > 0 ? `${count} discovered so far` : 'Not yet explored'}
                    >
                      {c.name}
                    </Chip>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      </div>

      <ConfirmDialog
        open={confirmOpen}
        onOpenChange={setConfirmOpen}
        tone="primary"
        title="Start a live swarm run?"
        description={`This launches a live, budget-governed run across ${selectedCount} ${
          selectedCount === 1 ? 'country' : 'countries'
        } using ${provider === 'claude' ? 'Claude' : 'DeepSeek'} for discovery. It spends real provider + LLM budget until the daily cap or the chosen run limit (${durationSummary} · depth ${depthLabel} · cap ${usdCeiling > 0 ? '$' + usdCeiling : 'uncapped'}).`}
        confirmLabel="Start run"
        loading={starting}
        onConfirm={() => void doStart()}
      />
    </Card>
  );
}

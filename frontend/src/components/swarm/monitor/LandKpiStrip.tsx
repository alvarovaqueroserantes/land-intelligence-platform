'use client';

/**
 * LandKpiStrip — the land-discovery KPIs at a glance for the Monitor → Live
 * view. Derives every figure from the cross-run candidate GeoJSON + the latest
 * land run's voids summary (no extra endpoint), so it degrades to zeros / "—"
 * when the swarm has discovered nothing yet (graceful offline).
 *
 * KPIs: plots discovered · catalysts found · voids detected · asset classes
 * walked · rezoning candidates · % below regional price · avg price/m² · total
 * GDV potential. Each tile carries a tooltip explaining what it measures.
 */
import { useMemo } from 'react';
import { Landmark } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { SimpleTooltip } from '@/components/ui-v2/Tooltip';
import { useSwarmCandidates } from '@/hooks/useSwarmCandidates';
import { useSwarmVoids } from '@/hooks/useSwarmVoids';
import { useLatestLandRun } from '@/hooks/useLandRuns';
import type { SwarmCandidateProperties } from '@/lib/api/swarm';

type Row = SwarmCandidateProperties;

function fmtInt(v: number): string {
  return v.toLocaleString('en-US');
}

/** Compact money: 12.3M / 4.5K / 980. */
function fmtCompact(v: number | null, currency: string | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  let body: string;
  if (abs >= 1e9) body = `${(v / 1e9).toFixed(1)}B`;
  else if (abs >= 1e6) body = `${(v / 1e6).toFixed(1)}M`;
  else if (abs >= 1e3) body = `${(v / 1e3).toFixed(1)}K`;
  else body = Math.round(v).toLocaleString('en-US');
  return currency ? `${body} ${currency}` : body;
}

function fmtPct(v: number | null): string {
  return v == null || !Number.isFinite(v) ? '—' : `${Math.round(v)}%`;
}

/** Text colour for the housing-demand regime: hot=green, neutral=amber, cold=red. */
function macroRegimeClass(regime: string): string {
  if (regime === 'hot') return 'text-brand-green-700';
  if (regime === 'cold') return 'text-rose-700';
  if (regime === 'neutral') return 'text-amber-600';
  return 'text-text-primary';
}

interface LandKpis {
  plots: number;
  catalysts: number;
  voids: number;
  assetClasses: number;
  rezoningCandidates: number;
  pctBelowRegionalPrice: number | null;
  avgPricePerSqm: number | null;
  totalGdv: number | null;
  currency: string | null;
}

/** Most common non-null currency across the rows (for the money tiles). */
function dominantCurrency(rows: Row[]): string | null {
  const counts = new Map<string, number>();
  for (const r of rows) {
    if (r.currency) counts.set(r.currency, (counts.get(r.currency) ?? 0) + 1);
  }
  let best: string | null = null;
  let bestN = 0;
  for (const [cur, n] of counts) {
    if (n > bestN) {
      best = cur;
      bestN = n;
    }
  }
  return best;
}

function computeKpis(rows: Row[], voidCount: number): LandKpis {
  const parcels = rows.filter((r) => (r.entityType ?? 'parcel') === 'parcel');
  const catalysts = rows.filter((r) => r.entityType === 'catalyst').length;
  const assetClasses = new Set(rows.map((r) => r.assetClass).filter(Boolean)).size;
  const rezoningCandidates = rows.filter(
    (r) => r.rezoningProbability && r.rezoningProbability.toLowerCase() !== 'low',
  ).length;

  // Avg price/m² across parcels that carry a price.
  const priced = parcels.filter((r) => r.pricePerSqm != null && Number.isFinite(r.pricePerSqm));
  const avgPricePerSqm =
    priced.length > 0
      ? priced.reduce((s, r) => s + (r.pricePerSqm as number), 0) / priced.length
      : null;

  // % of priced parcels below their region's mean price/m² ("below regional price").
  let pctBelowRegionalPrice: number | null = null;
  if (priced.length > 0) {
    const byRegion = new Map<string, { sum: number; n: number }>();
    for (const r of priced) {
      const key = r.region ?? r.countryIso2 ?? '—';
      const acc = byRegion.get(key) ?? { sum: 0, n: 0 };
      acc.sum += r.pricePerSqm as number;
      acc.n += 1;
      byRegion.set(key, acc);
    }
    const below = priced.filter((r) => {
      const key = r.region ?? r.countryIso2 ?? '—';
      const acc = byRegion.get(key);
      if (!acc || acc.n === 0) return false;
      return (r.pricePerSqm as number) < acc.sum / acc.n;
    }).length;
    pctBelowRegionalPrice = (below / priced.length) * 100;
  }

  const gdvRows = parcels.filter((r) => r.gdv != null && Number.isFinite(r.gdv));
  const totalGdv =
    gdvRows.length > 0 ? gdvRows.reduce((s, r) => s + (r.gdv as number), 0) : null;

  return {
    plots: parcels.length,
    catalysts,
    voids: voidCount,
    assetClasses,
    rezoningCandidates,
    pctBelowRegionalPrice,
    avgPricePerSqm,
    totalGdv,
    currency: dominantCurrency(parcels),
  };
}

function KpiTile({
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

export function LandKpiStrip() {
  // Read-only aggregation over the same KG-backed feeds the Map/Report use.
  const { data, loading } = useSwarmCandidates({ limit: 20000 });
  const { data: voidsData } = useSwarmVoids();
  // Latest land run drives the portfolio / arbitrage / macro tiles.
  const { data: landRun, loading: landLoading } = useLatestLandRun();

  const rows = useMemo<Row[]>(() => (data?.features ?? []).map((f) => f.properties), [data]);
  const kpis = useMemo(
    () => computeKpis(rows, voidsData?.summary.total ?? 0),
    [rows, voidsData],
  );

  const firstLoad = loading && !data;
  const landFirstLoad = landLoading && !landRun;
  const regime = landRun?.macroRegimeDemand;

  return (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex items-center gap-2 border-b border-border-subtle px-4 py-3">
        <Landmark size={16} strokeWidth={1.5} className="text-brand-green-700" aria-hidden="true" />
        <p className="text-body-sm font-medium text-text-primary">Land discovered</p>
        <span className="text-caption-sm text-text-muted">cross-run totals</span>
      </header>
      <div className="grid grid-cols-2 gap-3 p-4 sm:grid-cols-4 lg:grid-cols-6 xl:grid-cols-12">
        <KpiTile
          label="Plots"
          value={fmtInt(kpis.plots)}
          help="Land parcels discovered across all runs — the unit of discovery."
          loading={firstLoad}
        />
        <KpiTile
          label="Catalysts"
          value={fmtInt(kpis.catalysts)}
          help="Predictive infrastructure anchors found (HSR, substation, data center, port). Value is what will be there, not what is."
          loading={firstLoad}
        />
        <KpiTile
          label="Voids"
          value={fmtInt(kpis.voids)}
          help="Topological voids detected by the latest land run — probable vacant land surrounded by high-value infrastructure."
          loading={firstLoad}
        />
        <KpiTile
          label="Asset classes"
          value={fmtInt(kpis.assetClasses)}
          help="Distinct land verticals the swarm has walked (industrial / residential / commercial / …)."
          loading={firstLoad}
        />
        <KpiTile
          label="Rezoning"
          value={fmtInt(kpis.rezoningCandidates)}
          help="Parcels flagged as rezoning candidates — e.g. agriculture-zoned land near a just-rezoned industrial parcel."
          loading={firstLoad}
        />
        <KpiTile
          label="% below price"
          value={fmtPct(kpis.pctBelowRegionalPrice)}
          help="Share of priced parcels listed below their region's mean price per m²."
          loading={firstLoad}
        />
        <KpiTile
          label="Avg price/m²"
          value={fmtCompact(kpis.avgPricePerSqm, kpis.currency)}
          help="Average asking price per square metre across parcels that carry a price."
          loading={firstLoad}
        />
        <KpiTile
          label="GDV potential"
          value={fmtCompact(kpis.totalGdv, kpis.currency)}
          help="Total gross development value across parcels with a GDV estimate."
          loading={firstLoad}
        />
        <KpiTile
          label="Portfolio sites"
          value={fmtInt(landRun?.portfolioSites ?? 0)}
          help="GA-optimized portfolio sites in the latest land run — the set of parcels recommended for investment."
          loading={landFirstLoad}
        />
        <KpiTile
          label="Best spread"
          value={fmtCompact(landRun?.topArbitrageSpreadEur ?? null, 'EUR')}
          help="Highest arbitrage spread found (FAR × sale_price − land_cost − capex) — the raw alpha signal."
          loading={landFirstLoad}
        />
        <KpiTile
          label="Fast-track"
          value={fmtInt(landRun?.fastTrackEligibleCount ?? 0)}
          help="Parcels eligible for IBS/DfMA/SNI government fast-track planning (40–50% approval time saving)."
          loading={landFirstLoad}
        />
        <KpiTile
          label="Macro regime"
          value={regime ? <span className={macroRegimeClass(regime)}>{regime}</span> : '—'}
          help="Current housing market demand regime across the scanned countries."
          loading={landFirstLoad}
        />
      </div>
    </Card>
  );
}

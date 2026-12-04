'use client';

/**
 * /swarm → "Report" tab.
 *
 * A region-selectable, exportable table of every candidate in the cross-run KG.
 * Reuses the shipped `useSwarmCandidates` hook (Neo4j-backed GeoJSON) + the
 * `ui-v2/DataTable` primitive, and exports the current view to CSV via
 * `lib/exportCsv`. Filters cascade Country → Region → Asset class; the export
 * scopes to the selected rows when any are checked, else the filtered view.
 */
import { type Key, useMemo, useState } from 'react';
import { Download, FileText, PencilLine, RefreshCcw, Search } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { Card } from '@/components/ui-v2/Card';
import { DataTable, type DataTableColumn } from '@/components/ui-v2/DataTable';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { IconButton } from '@/components/ui-v2/IconButton';
import { useSwarmCandidates } from '@/hooks/useSwarmCandidates';
import { type SwarmCandidateProperties, swarmGoogleMapsUrl } from '@/lib/api/swarm';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';
import { downloadCsv, type CsvColumn } from '@/lib/exportCsv';
import { TribunalPanel } from './report/TribunalPanel';
import { CurateEntitySheet, type CurateEntityTarget } from './graph/CurateEntitySheet';
import { cn } from '@/lib/utils';

type Row = SwarmCandidateProperties;

const ALL = '__all__';

function fmtNum(v: number | null, suffix = ''): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${Math.round(v).toLocaleString('en-US')}${suffix}`;
}
function fmtPct(v: number | null): string {
  return v == null || !Number.isFinite(v) ? '—' : `${Math.round(v * 100)}%`;
}
/** Metres → drive-style label (km when ≥ 1 km). For distance-to-motorway. */
function fmtDist(v: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return v >= 1000 ? `${(v / 1000).toFixed(1)} km` : `${Math.round(v)} m`;
}
/** True when ANY row carries a finite value for `pick` — gates a land column so
 *  it appears only when the KG actually has that field (degrades gracefully). */
function anyNum(rows: Row[], pick: (r: Row) => number | null): boolean {
  return rows.some((r) => {
    const v = pick(r);
    return v != null && Number.isFinite(v);
  });
}
/** True when ANY row carries a non-empty string for `pick`. */
function anyStr(rows: Row[], pick: (r: Row) => string | null): boolean {
  return rows.some((r) => !!pick(r));
}
/** True when ANY row carries a non-null boolean for `pick`. */
function anyBool(rows: Row[], pick: (r: Row) => boolean | null): boolean {
  return rows.some((r) => pick(r) != null);
}
function fmtCoords(p: Row): string {
  return p.latitude != null && p.longitude != null
    ? `${p.latitude.toFixed(5)}, ${p.longitude.toFixed(5)}`
    : '';
}

function uniqueSorted(values: (string | null)[]): string[] {
  return Array.from(new Set(values.filter((v): v is string => !!v))).sort((a, b) =>
    a.localeCompare(b),
  );
}

// Investment-grade land-parcel export — land economics only (no legacy capacity
// columns). `pricePerSqm`, `gdv`, etc. fall back to empty cells when the KG
// node lacks them, so the CSV degrades gracefully on a partial dataset.
const CSV_COLUMNS: CsvColumn<Row>[] = [
  { header: 'Name', value: (r) => r.name },
  { header: 'Asset class', value: (r) => r.assetClass },
  { header: 'Country', value: (r) => r.countryIso2 },
  { header: 'Region', value: (r) => r.region },
  { header: 'Locality', value: (r) => r.locality },
  { header: 'Address', value: (r) => r.formattedAddress },
  { header: 'Latitude', value: (r) => r.latitude },
  { header: 'Longitude', value: (r) => r.longitude },
  { header: 'Zoning', value: (r) => r.currentZoningType },
  { header: 'Price/m²', value: (r) => r.pricePerSqm },
  { header: 'Currency', value: (r) => r.currency },
  { header: 'Area (m²)', value: (r) => r.areaSqm },
  { header: 'Total asking price', value: (r) => r.totalAskingPrice },
  { header: 'Slope (%)', value: (r) => r.terrainSlopePct },
  { header: 'Flood risk', value: (r) => r.floodRiskRating },
  { header: 'Drive→motorway (m)', value: (r) => r.distanceToMotorwayM },
  { header: 'Drive→port (m)', value: (r) => r.distanceToPortM },
  { header: 'Viability', value: (r) => r.viability },
  { header: 'Investment score', value: (r) => r.investmentScore },
  { header: 'Rezoning', value: (r) => r.rezoningProbability },
  { header: 'Owner', value: (r) => r.ownerName },
  { header: 'GDV', value: (r) => r.gdv },
  { header: 'Industry', value: (r) => r.industryLabel },
  { header: 'Website', value: (r) => r.website },
  { header: 'Phone', value: (r) => r.phone },
  { header: 'Assessment', value: (r) => r.assessmentSummary },
  { header: 'Evidence URL', value: (r) => r.evidenceUrl },
  { header: 'Google Maps', value: (r) => swarmGoogleMapsUrl(r) },
  { header: 'First seen', value: (r) => r.firstSeenRun },
  { header: 'Last seen', value: (r) => r.lastSeenRun },
  // 24-stage enrichment
  { header: 'Arbitrage tier', value: (r) => r.arbitrageTier },
  { header: 'Arb. spread (€)', value: (r) => r.arbitrageSpreadEur },
  { header: 'Fast-track', value: (r) => r.fastTrackEligible == null ? null : r.fastTrackEligible ? 'yes' : 'no' },
  { header: 'Fast-track program', value: (r) => r.fastTrackProgram },
  { header: 'Title clean', value: (r) => r.titleClean == null ? null : r.titleClean ? 'yes' : 'no' },
  { header: 'Title type', value: (r) => r.titleType },
  { header: 'Tenure (yr)', value: (r) => r.titleTenureYearsRemaining },
  { header: 'Utility power', value: (r) => r.utilityPower },
  { header: 'Utility water', value: (r) => r.utilityWater },
  { header: 'Utility sewage', value: (r) => r.utilitySewage },
  { header: 'Utility conn. cost (€)', value: (r) => r.utilityConnectionCostEur },
  { header: 'TOD walk (min)', value: (r) => r.todWalkTimeMinutes },
  { header: 'TOD station', value: (r) => r.todNearestStation },
  { header: 'TOD premium factor', value: (r) => r.todPremiumFactor },
  { header: 'Street view score', value: (r) => r.streetViewScore },
  { header: 'Truck access', value: (r) => r.streetViewTruckAccess == null ? null : r.streetViewTruckAccess ? 'yes' : 'no' },
  { header: 'Moat score', value: (r) => r.moatScore },
  { header: 'Competitor density', value: (r) => r.competitorDensityScore },
  { header: 'Cluster ID', value: (r) => r.clusterId },
  { header: 'Cluster parcels', value: (r) => r.clusterParcelCount },
  { header: 'Equity IRR (%)', value: (r) => r.equityIrrPct },
  { header: 'WACC (%)', value: (r) => r.waccPct },
  { header: 'DSCR', value: (r) => r.dscr },
  { header: 'Grant capture (€)', value: (r) => r.grantCaptureEur },
  { header: 'Macro demand', value: (r) => r.macroRegimeDemand },
  { header: 'Macro feasible', value: (r) => r.macroFeasible == null ? null : r.macroFeasible ? 'yes' : 'no' },
];

export function SwarmReportPanel() {
  const { data, loading, error, refresh } = useSwarmCandidates({ limit: 20000 });
  const [country, setCountry] = useState<string>(ALL);
  const [region, setRegion] = useState<string>(ALL);
  const [assetClass, setAssetClass] = useState<string>(ALL);
  const [selectedKeys, setSelectedKeys] = useState<Key[]>([]);
  const [expandedKeys, setExpandedKeys] = useState<Key[]>([]);
  const [searchQuery, setSearchQuery] = useState('');
  const [reportView, setReportView] = useState<'candidates' | 'decision'>('candidates');
  const [curateTarget, setCurateTarget] = useState<CurateEntityTarget | null>(null);

  const keyOf = (r: Row): Key => r.entityId ?? `${r.name}:${r.latitude},${r.longitude}`;

  const allRows = useMemo<Row[]>(
    () => (data?.features ?? []).map((f) => f.properties),
    [data],
  );

  const countries = useMemo(() => uniqueSorted(allRows.map((r) => r.countryIso2)), [allRows]);
  const assetClasses = useMemo(() => uniqueSorted(allRows.map((r) => r.assetClass)), [allRows]);
  const regions = useMemo(
    () =>
      uniqueSorted(
        allRows
          .filter((r) => country === ALL || r.countryIso2 === country)
          .map((r) => r.region),
      ),
    [allRows, country],
  );

  const rows = useMemo(
    () =>
      allRows.filter(
        (r) => {
          const matchFilter =
            (country === ALL || r.countryIso2 === country) &&
            (region === ALL || r.region === region) &&
            (assetClass === ALL || r.assetClass === assetClass);
          if (!matchFilter) return false;
          if (!searchQuery.trim()) return true;
          const q = searchQuery.toLowerCase();
          return (
            (r.name ?? '').toLowerCase().includes(q) ||
            (r.formattedAddress ?? '').toLowerCase().includes(q) ||
            (r.ownerName ?? '').toLowerCase().includes(q) ||
            (r.locality ?? '').toLowerCase().includes(q)
          );
        },
      ),
    [allRows, country, region, assetClass, searchQuery],
  );

  const columns = useMemo<DataTableColumn<Row>[]>(
    () => [
      {
        id: 'name',
        header: 'Name',
        cell: (r) => {
          const url = swarmGoogleMapsUrl(r);
          return url ? (
            <a
              href={url}
              target="_blank"
              rel="noopener noreferrer"
              className="font-medium text-brand-green-700 underline-offset-2 hover:underline"
            >
              {r.name ?? '—'}
            </a>
          ) : (
            <span className="font-medium text-text-primary">{r.name ?? '—'}</span>
          );
        },
        sortBy: (a, b) => (a.name ?? '').localeCompare(b.name ?? ''),
      },
      {
        id: 'assetClass',
        header: 'Asset class',
        cell: (r) => (
          <span className="inline-flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: entityTypeColor(r.assetClass) }}
            />
            {r.assetClass ?? '—'}
          </span>
        ),
        sortBy: (a, b) => (a.assetClass ?? '').localeCompare(b.assetClass ?? ''),
      },
      {
        id: 'country',
        header: 'Country',
        cell: (r) => r.countryIso2 ?? '—',
        sortBy: (a, b) => (a.countryIso2 ?? '').localeCompare(b.countryIso2 ?? ''),
        width: 88,
      },
      {
        id: 'region',
        header: 'Region',
        cell: (r) => r.region ?? '—',
        sortBy: (a, b) => (a.region ?? '').localeCompare(b.region ?? ''),
      },
      {
        id: 'locality',
        header: 'Locality',
        cell: (r) => r.locality ?? '—',
        sortBy: (a, b) => (a.locality ?? '').localeCompare(b.locality ?? ''),
      },
      {
        id: 'coords',
        header: 'Coordinates',
        cell: (r) => <span className="tabular-nums-strict">{fmtCoords(r) || '—'}</span>,
        width: 160,
      },
      // ── LandIntel parcel economics ──────────────────────────────────────
      // Each column is included only when at least one row in the full dataset
      // carries that field, so the table never shows a wall of "—" when the KG
      // has no land economics yet (graceful degradation per the spec).
      ...(anyStr(allRows, (r) => r.currentZoningType)
        ? [
            {
              id: 'zoning',
              header: 'Zoning',
              cell: (r: Row) => r.currentZoningType ?? '—',
              sortBy: (a: Row, b: Row) =>
                (a.currentZoningType ?? '').localeCompare(b.currentZoningType ?? ''),
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.pricePerSqm)
        ? [
            {
              id: 'pricePerSqm',
              header: 'Price/m²',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.pricePerSqm != null
                    ? `${fmtNum(r.pricePerSqm)}${r.currency ? ` ${r.currency}` : ''}`
                    : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) => (a.pricePerSqm ?? -1) - (b.pricePerSqm ?? -1),
              width: 120,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.areaSqm)
        ? [
            {
              id: 'areaSqm',
              header: 'Area',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtNum(r.areaSqm, ' m²')}</span>
              ),
              sortBy: (a: Row, b: Row) => (a.areaSqm ?? -1) - (b.areaSqm ?? -1),
              width: 110,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.terrainSlopePct)
        ? [
            {
              id: 'slope',
              header: 'Slope',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.terrainSlopePct != null ? `${r.terrainSlopePct.toFixed(1)}%` : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) => (a.terrainSlopePct ?? -1) - (b.terrainSlopePct ?? -1),
              width: 90,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.distanceToMotorwayM)
        ? [
            {
              id: 'driveMotorway',
              header: '→ Motorway',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtDist(r.distanceToMotorwayM)}</span>
              ),
              sortBy: (a: Row, b: Row) =>
                (a.distanceToMotorwayM ?? Infinity) - (b.distanceToMotorwayM ?? Infinity),
              width: 110,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyStr(allRows, (r) => r.floodRiskRating)
        ? [
            {
              id: 'flood',
              header: 'Flood risk',
              cell: (r: Row) => r.floodRiskRating ?? '—',
              sortBy: (a: Row, b: Row) =>
                (a.floodRiskRating ?? '').localeCompare(b.floodRiskRating ?? ''),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.nonlinearViability)
        ? [
            {
              id: 'nonlinearViability',
              header: 'Site score',
              align: 'right',
              width: 100,
              sortBy: (a: Row, b: Row) => (a.nonlinearViability ?? 0) - (b.nonlinearViability ?? 0),
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtPct(r.nonlinearViability)}</span>
              ),
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.viability)
        ? [
            {
              id: 'viability',
              header: 'Viability',
              align: 'right',
              cell: (r: Row) => <span className="tabular-nums-strict">{fmtPct(r.viability)}</span>,
              sortBy: (a: Row, b: Row) => (a.viability ?? -1) - (b.viability ?? -1),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyStr(allRows, (r) => r.ownerName)
        ? [
            {
              id: 'owner',
              header: 'Owner',
              cell: (r: Row) => r.ownerName ?? '—',
              sortBy: (a: Row, b: Row) => (a.ownerName ?? '').localeCompare(b.ownerName ?? ''),
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyStr(allRows, (r) => r.rezoningProbability)
        ? [
            {
              id: 'rezoning',
              header: 'Rezoning',
              cell: (r: Row) =>
                r.rezoningProbability ? (
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      aria-hidden="true"
                      className="inline-block h-2 w-2 rounded-full"
                      style={{ backgroundColor: entityTypeColor('zoning_district') }}
                    />
                    {r.rezoningProbability}
                  </span>
                ) : (
                  '—'
                ),
              sortBy: (a: Row, b: Row) =>
                (a.rezoningProbability ?? '').localeCompare(b.rezoningProbability ?? ''),
              width: 110,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.gdv)
        ? [
            {
              id: 'gdv',
              header: 'GDV',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.gdv != null ? `${fmtNum(r.gdv)}${r.currency ? ` ${r.currency}` : ''}` : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) => (a.gdv ?? -1) - (b.gdv ?? -1),
              width: 130,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.totalAskingPrice)
        ? [
            {
              id: 'totalPrice',
              header: 'Total price',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.totalAskingPrice != null
                    ? `${fmtNum(r.totalAskingPrice)}${r.currency ? ` ${r.currency}` : ''}`
                    : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) => (a.totalAskingPrice ?? -1) - (b.totalAskingPrice ?? -1),
              width: 130,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.distanceToPortM)
        ? [
            {
              id: 'drivePort',
              header: '→ Port',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtDist(r.distanceToPortM)}</span>
              ),
              sortBy: (a: Row, b: Row) =>
                (a.distanceToPortM ?? Infinity) - (b.distanceToPortM ?? Infinity),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.investmentScore)
        ? [
            {
              id: 'investment',
              header: 'Investment',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtPct(r.investmentScore)}</span>
              ),
              sortBy: (a: Row, b: Row) => (a.investmentScore ?? -1) - (b.investmentScore ?? -1),
              width: 110,
            } as DataTableColumn<Row>,
          ]
        : []),
      // ── 24-stage DAG enrichment (appear only when the KG carries these fields) ──
      ...(anyStr(allRows, (r) => r.arbitrageTier)
        ? [
            {
              id: 'arbitrageTier',
              header: 'Arb. tier',
              cell: (r: Row) => {
                const tier = r.arbitrageTier;
                const color =
                  tier === 'high' ? '#16a34a' : tier === 'medium' ? '#d97706' : '#6b7280';
                return tier ? (
                  <span
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-semibold"
                    style={{ color, backgroundColor: `${color}1a` }}
                  >
                    {tier.toUpperCase()}
                  </span>
                ) : (
                  '—'
                );
              },
              sortBy: (a: Row, b: Row) =>
                (a.arbitrageTier ?? '').localeCompare(b.arbitrageTier ?? ''),
              width: 90,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.arbitrageSpreadEur)
        ? [
            {
              id: 'arbitrageSpread',
              header: 'Spread (€/m²)',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtNum(r.arbitrageSpreadEur, ' €')}</span>
              ),
              sortBy: (a: Row, b: Row) => (a.arbitrageSpreadEur ?? -1) - (b.arbitrageSpreadEur ?? -1),
              width: 120,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyBool(allRows, (r) => r.fastTrackEligible)
        ? [
            {
              id: 'fastTrack',
              header: 'Fast-track',
              cell: (r: Row) =>
                r.fastTrackEligible == null ? '—' : r.fastTrackEligible ? (
                  <span className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[11px] font-semibold text-emerald-700 bg-emerald-50">
                    ✓ Eligible
                  </span>
                ) : (
                  <span className="text-text-muted text-[11px]">No</span>
                ),
              sortBy: (a: Row, b: Row) =>
                (a.fastTrackEligible ? 1 : 0) - (b.fastTrackEligible ? 1 : 0),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyBool(allRows, (r) => r.titleClean)
        ? [
            {
              id: 'titleClean',
              header: 'Title',
              cell: (r: Row) =>
                r.titleClean == null ? '—' : r.titleClean ? (
                  <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-emerald-700">
                    ✓ Clean
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-red-600">
                    ✗ Issues
                  </span>
                ),
              sortBy: (a: Row, b: Row) =>
                (a.titleClean ? 1 : 0) - (b.titleClean ? 1 : 0),
              width: 90,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyStr(allRows, (r) => r.utilityPower)
        ? [
            {
              id: 'utilityPower',
              header: 'Power',
              cell: (r: Row) => r.utilityPower ?? '—',
              sortBy: (a: Row, b: Row) =>
                (a.utilityPower ?? '').localeCompare(b.utilityPower ?? ''),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.todWalkTimeMinutes)
        ? [
            {
              id: 'todWalk',
              header: 'TOD walk',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.todWalkTimeMinutes != null ? `${r.todWalkTimeMinutes} min` : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) =>
                (a.todWalkTimeMinutes ?? Infinity) - (b.todWalkTimeMinutes ?? Infinity),
              width: 90,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.moatScore)
        ? [
            {
              id: 'moat',
              header: 'Moat',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">{fmtPct(r.moatScore)}</span>
              ),
              sortBy: (a: Row, b: Row) => (a.moatScore ?? -1) - (b.moatScore ?? -1),
              width: 80,
            } as DataTableColumn<Row>,
          ]
        : []),
      ...(anyNum(allRows, (r) => r.equityIrrPct)
        ? [
            {
              id: 'equityIrr',
              header: 'Equity IRR',
              align: 'right',
              cell: (r: Row) => (
                <span className="tabular-nums-strict">
                  {r.equityIrrPct != null ? `${r.equityIrrPct.toFixed(1)}%` : '—'}
                </span>
              ),
              sortBy: (a: Row, b: Row) => (a.equityIrrPct ?? -1) - (b.equityIrrPct ?? -1),
              width: 100,
            } as DataTableColumn<Row>,
          ]
        : []),
    ],
    [allRows],
  );

  // Default sort: investment score (the investment-grade headline) when present,
  // else viability, else asset class. Falls back gracefully when the KG carries
  // no land economics yet so the table is never sorted on a missing column.
  const defaultSortId = useMemo(() => {
    if (anyNum(allRows, (r) => r.investmentScore)) return 'investment';
    if (anyNum(allRows, (r) => r.viability)) return 'viability';
    return 'assetClass';
  }, [allRows]);

  const exportRows = useMemo(
    () =>
      selectedKeys.length > 0
        ? rows.filter((r) => r.entityId != null && selectedKeys.includes(r.entityId))
        : rows,
    [rows, selectedKeys],
  );

  const handleExport = () => {
    const scope = country === ALL ? 'all' : region === ALL ? country : `${country}-${region}`;
    const date = new Date().toISOString().slice(0, 10);
    downloadCsv(exportRows, CSV_COLUMNS, `land-parcels-${scope}-${date}.csv`);
  };

  return (
    <div className="space-y-4">
      <div
        role="tablist"
        aria-label="Report view"
        className="inline-flex items-center gap-1 rounded-md bg-stone-100 p-1"
      >
        {(['candidates', 'decision'] as const).map((value) => {
          const active = reportView === value;
          return (
            <button
              key={value}
              type="button"
              role="tab"
              aria-selected={active}
              onClick={() => setReportView(value)}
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

      {reportView === 'decision' ? (
        <TribunalPanel enabled={reportView === 'decision'} />
      ) : (
    <Card variant="flat" padding="none" className="overflow-hidden">
      <header className="flex flex-wrap items-center justify-between gap-3 px-4 py-3">
        <div className="flex items-center gap-2">
          <FileText size={16} strokeWidth={1.5} className="text-brand-green-700" aria-hidden="true" />
          <p className="text-body-sm font-medium text-text-primary">Report</p>
          <span className="text-caption-sm text-text-muted">
            {loading
              ? 'loading…'
              : `${rows.length.toLocaleString('en-US')} parcels · ${rows.filter((r) => r.assessmentSummary).length} with AI assessment · click a row for detail`}
            {selectedKeys.length > 0 ? ` · ${selectedKeys.length} selected` : ''}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <Button
            variant="secondary"
            size="sm"
            onClick={handleExport}
            disabled={exportRows.length === 0}
            className="gap-1.5"
          >
            <Download size={14} strokeWidth={1.5} aria-hidden="true" />
            Export CSV
          </Button>
          <IconButton
            aria-label="Refresh"
            variant="ghost"
            size="sm"
            onClick={() => void refresh()}
          >
            <RefreshCcw
              size={14}
              strokeWidth={1.5}
              className={loading ? 'motion-safe:animate-spin' : ''}
              aria-hidden="true"
            />
          </IconButton>
        </div>
      </header>

      {/* Filters — cascading Country → Region → Asset class + free-text search (Spec 7). */}
      <div className="flex flex-wrap items-center gap-2 border-t border-border-subtle px-4 py-2.5">
        <FilterSelect
          label="Country"
          value={country}
          options={countries}
          onChange={(v) => {
            setCountry(v);
            setRegion(ALL);
          }}
        />
        <FilterSelect label="Region" value={region} options={regions} onChange={setRegion} />
        <FilterSelect
          label="Asset class"
          value={assetClass}
          options={assetClasses}
          onChange={setAssetClass}
        />
        <div className="relative ml-auto">
          <Search size={14} strokeWidth={1.5} className="pointer-events-none absolute left-2 top-1/2 -translate-y-1/2 text-text-muted" />
          <input
            type="search"
            placeholder="Search name, address, owner…"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            className="h-8 w-56 rounded-md border border-border-strong bg-surface-sheet pl-7 pr-2 text-caption-sm text-text-primary placeholder:text-text-muted focus-visible:outline-none focus-visible:shadow-focus-green"
          />
        </div>
      </div>

      <div className="border-t border-border-subtle">
        <DataTable<Row>
          rows={rows}
          columns={columns}
          rowKey={keyOf}
          defaultSortId={defaultSortId}
          defaultSortDir="desc"
          selection="multi"
          selectedKeys={selectedKeys}
          onSelectionChange={setSelectedKeys}
          onRowClick={(r) => {
            const k = keyOf(r);
            setExpandedKeys((prev) =>
              prev.includes(k) ? prev.filter((x) => x !== k) : [...prev, k],
            );
          }}
          loading={loading}
          // Render as a normal contained <table> (StaticBody) rather than the
          // virtualized path, whose absolute-positioned rows escape the card +
          // misalign columns. The SE-Asia dataset (a few thousand rows, usually
          // filtered down) renders fine statically; server-side paging is the
          // path if the global KG ever dwarfs this.
          virtualizeAt={1_000_000}
          maxHeight="calc(100vh - 320px)"
          ariaLabel="Discovered land parcels"
          error={error ? `Failed to load parcels: ${error}` : undefined}
          emptyState={
            <EmptyState
              icon={<FileText size={18} strokeWidth={1.5} aria-hidden="true" />}
              title="No parcels match these filters"
              description="Adjust the Country / Region / Asset class filters, or run a LandIntel discovery cycle."
            />
          }
          renderExpanded={(r) => (
            <div className="space-y-1.5 bg-surface-sheet px-4 py-3 text-caption-sm text-text-secondary">
              {!r.assessmentSummary ? (
                <p className="italic text-text-muted">
                  No AI assessment captured for this parcel (discovered before rich
                  capture, or not re-discovered since).
                </p>
              ) : null}
              {r.formattedAddress ? (
                <p>
                  <span className="font-medium text-text-primary">Address:</span> {r.formattedAddress}
                </p>
              ) : null}
              {r.assessmentSummary ? (
                <p>
                  <span className="font-medium text-text-primary">Assessment:</span>{' '}
                  {r.assessmentSummary}
                </p>
              ) : null}
              <p className="flex flex-wrap gap-x-4 gap-y-1">
                {r.industryLabel ? <span>Industry: {r.industryLabel}</span> : null}
                {r.website ? (
                  <a
                    href={r.website}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-brand-green-700 hover:underline"
                  >
                    Website
                  </a>
                ) : null}
                {r.phone ? <span>{r.phone}</span> : null}
                {r.evidenceUrl ? (
                  <a
                    href={r.evidenceUrl}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="text-brand-green-700 hover:underline"
                  >
                    Evidence
                  </a>
                ) : null}
              </p>
              {/* 24-stage enrichment detail */}
              {(r.fastTrackProgram || r.titleType || r.utilityPower || r.todNearestStation || r.clusterId || r.equityIrrPct != null) ? (
                <p className="flex flex-wrap gap-x-4 gap-y-1 pt-1 border-t border-border-subtle mt-1">
                  {r.fastTrackProgram ? <span>Fast-track: <strong>{r.fastTrackProgram}</strong></span> : null}
                  {r.titleType ? <span>Title: {r.titleType}{r.titleTenureYearsRemaining ? ` (${r.titleTenureYearsRemaining} yr)` : ''}</span> : null}
                  {r.utilityPower ? <span>Power: {r.utilityPower}{r.utilityWater ? ` · Water: ${r.utilityWater}` : ''}</span> : null}
                  {r.todNearestStation ? <span>TOD: {r.todNearestStation}{r.todWalkTimeMinutes != null ? ` (${r.todWalkTimeMinutes} min walk)` : ''}</span> : null}
                  {r.clusterId ? <span>Cluster: {r.clusterId}{r.clusterParcelCount != null ? ` (${r.clusterParcelCount} parcels)` : ''}</span> : null}
                  {r.equityIrrPct != null ? <span>Equity IRR: {r.equityIrrPct.toFixed(1)}%{r.dscr != null ? ` · DSCR: ${r.dscr.toFixed(2)}` : ''}</span> : null}
                  {r.grantCaptureEur != null ? <span>Grant: {fmtNum(r.grantCaptureEur, ' €')}</span> : null}
                </p>
              ) : null}
            </div>
          )}
          expandedKeys={expandedKeys}
          rowActions={(r) =>
            r.entityId ? (
              <IconButton
                aria-label={`Curate ${r.name ?? 'entity'}`}
                variant="ghost"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  setCurateTarget({
                    entityId: r.entityId as string,
                    name: r.name ?? '',
                    assetClass: r.assetClass,
                    country: r.countryIso2,
                    investmentScore: r.investmentScore,
                  });
                }}
              >
                <PencilLine size={14} strokeWidth={1.5} aria-hidden="true" />
              </IconButton>
            ) : null
          }
        />
      </div>
    </Card>
      )}

      {/* Change-set curation for a candidate's KG entity (dry-run → confirm → undo). */}
      <CurateEntitySheet
        open={!!curateTarget}
        onOpenChange={(o) => {
          if (!o) setCurateTarget(null);
        }}
        entity={curateTarget}
        onApplied={() => void refresh()}
      />
    </div>
  );
}

function FilterSelect({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: string;
  options: string[];
  onChange: (value: string) => void;
}) {
  const id = `swarm-report-${label.toLowerCase()}`;
  return (
    <div className="flex items-center gap-1.5">
      <label
        htmlFor={id}
        className="text-caption-xs font-medium uppercase tracking-[0.1em] text-text-muted"
      >
        {label}
      </label>
      <select
        id={id}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className="rounded-md border border-border-subtle bg-surface-canvas px-2 py-1 text-caption-sm text-text-primary focus:border-border-focus focus:outline-none"
      >
        <option value={ALL}>All</option>
        {options.map((opt) => (
          <option key={opt} value={opt}>
            {opt}
          </option>
        ))}
      </select>
    </div>
  );
}

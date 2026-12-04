'use client';

/**
 * Flow-1 "Swarm Map" — a clustered MapLibre world map of every candidate the
 * Autonomous Asset-Class Swarm has discovered (geocoded KG entities).
 *
 * Map setup mirrors `site-v2/SiteMap`: same `react-map-gl/maplibre` lib +
 * `getMapLib()` PMTiles protocol + style precedence
 *   1. NEXT_PUBLIC_MAP_STYLE_URL  → hosted style JSON
 *   2. NEXT_PUBLIC_PMTILES_URL    → Platform Standard vector style
 *   3. fallback                   → OpenFreeMap "positron" (free, no key)
 *
 * Candidates render as a clustered GeoJSON source: cluster circles + counts,
 * unclustered points colored by asset class. Filters (asset class + country) drive
 * the server-side query. Clicking a point opens a detail popup.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import Map, {
  Source,
  Layer,
  Popup,
  NavigationControl,
  type MapLayerMouseEvent,
  type MapRef,
} from 'react-map-gl/maplibre';
import { Bot, RefreshCcw, Filter, X, Download } from 'lucide-react';
import { getMapLib } from '@/lib/map/mapLib';
import { buildArxStyle } from '@/lib/map/platformStyle';
import { Card } from '@/components/ui-v2/Card';
import { IconButton } from '@/components/ui-v2/IconButton';
import { Button } from '@/components/ui-v2/Button';
import { Chip } from '@/components/ui-v2/Chip';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { useSwarmCandidates } from '@/hooks/useSwarmCandidates';
import { useSwarmVoids } from '@/hooks/useSwarmVoids';
import { type SwarmCandidateProperties, swarmGoogleMapsUrl } from '@/lib/api/swarm';
import {
  ENTITY_TYPE_COLOR,
  entityTypeColor,
  landColorExpression,
} from '@/lib/swarm/entityTypeColors';
import { cn } from '@/lib/utils';

const OPENFREE_POSITRON = 'https://tiles.openfreemap.org/styles/positron';
// Reliable fallback — CartoDB Positron (free, stable, no API key)
const CARTODB_POSITRON = 'https://basemaps.cartocdn.com/gl/positron-gl-style/style.json';

const UNCLUSTERED_SOURCE = 'swarm-candidates';
const VOIDS_SOURCE = 'swarm-voids';

// ── Spec 4: theme-aware canvas colors via CSS custom properties ──────────
// Fallback literals match the Platform light theme tokens. MapLibre paint can't
// consume CSS vars directly, so we read them once at mount via getComputedStyle;
// the theme-switch scenario re-reads on the next render (see useEffect below).
const cssVar = (name: string, fallback: string): string => {
  if (typeof window === 'undefined') return fallback;
  return window.getComputedStyle(document.documentElement)
    .getPropertyValue(name)
    .trim() || fallback;
};

/** Platform-themed cluster accent — land-green tone (success token). */
const CLUSTER_FILL = () => cssVar('--platform-success', '#4A7C2A');
const CLUSTER_STROKE = () => cssVar('--platform-surface', '#FAFAF9');
const CLUSTER_TEXT = () => cssVar('--platform-surface', '#FAFAF9');
const VOID_FILL_FN = () => cssVar('--platform-text-muted', '#64748B');

interface SelectedPoint {
  longitude: number;
  latitude: number;
  properties: SwarmCandidateProperties;
}

function fmtScore(v: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return `${Math.round(v * 100)}%`;
}

function fmtInt(v: number | null): string {
  if (v == null || !Number.isFinite(v)) return '—';
  return Math.round(v).toLocaleString('en-US');
}

/** Metres → a drive-style label (km when ≥ 1 km). */
function fmtDriveTime(meters: number | null): string {
  if (meters == null || !Number.isFinite(meters)) return '—';
  return meters >= 1000 ? `${(meters / 1000).toFixed(1)} km` : `${Math.round(meters)} m`;
}

/** Spec 4: universal distance formatter — "850 m" / "5.2 km". */
function fmtDistance(m: number | null): string {
  if (m == null || !Number.isFinite(m)) return '—';
  return m >= 1000 ? `${(m / 1000).toFixed(1)} km` : `${Math.round(m)} m`;
}

// ── Spec 4: GeoJSON / KML export ─────────────────────────────────────────────

function downloadBlob(content: string, filename: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function exportGeoJSON(features: GeoJSON.Feature[], filenameBase: string) {
  const fc = { type: 'FeatureCollection' as const, features };
  downloadBlob(JSON.stringify(fc, null, 2), `${filenameBase}.geojson`, 'application/geo+json');
}

function exportKML(features: GeoJSON.Feature[], filenameBase: string) {
  // Minimal KML: each Point feature → a Placemark with name + coordinates.
  const placemarks = features
    .filter((f) => f.geometry?.type === 'Point')
    .map((f) => {
      const p = f.properties as Record<string, unknown> | undefined;
      const name = (p?.name as string) ?? (p?.canonical_name as string) ?? 'Unnamed';
      const coords = (f.geometry as GeoJSON.Point).coordinates;
      return `  <Placemark>
    <name>${String(name).replace(/&/g, '&amp;').replace(/</g, '&lt;')}</name>
    <Point><coordinates>${coords[0]},${coords[1]},0</coordinates></Point>
  </Placemark>`;
    });
  const kml = `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2">
<Document>
  <name>Platform LandIntel — ${filenameBase}</name>
${placemarks.join('\n')}
</Document>
</kml>`;
  downloadBlob(kml, `${filenameBase}.kml`, 'application/vnd.google-earth.kml+xml');
}

const ENTITY_TYPE_LABELS: Record<string, string> = {
  catalyst: 'Catalyst',
  parcel: 'Plot',
  zoning_district: 'Zoning district',
  company: 'Owner',
  region: 'Region',
};

function entityTypeLabel(t: string | null): string | null {
  if (!t) return null;
  return ENTITY_TYPE_LABELS[t] ?? t;
}

function PopupRow({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <span className="text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
        {label}
      </span>
      <span className="truncate text-caption-sm tabular-nums-strict text-text-primary">{value}</span>
    </div>
  );
}

export interface SwarmMapProps {
  className?: string;
}

export function SwarmMap({ className }: SwarmMapProps) {
  const [assetClass, setAssetClass] = useState<string>('');
  const [country, setCountry] = useState<string>('');
  const { data, loading, error, refresh } = useSwarmCandidates({
    assetClass: assetClass || undefined,
    country: country || undefined,
  });
  const { data: voidsData, refresh: refreshVoids } = useSwarmVoids();
  const [showVoids, setShowVoids] = useState(true);

  const [selected, setSelected] = useState<SelectedPoint | null>(null);
  const [clusterTooltip, setClusterTooltip] = useState<{
    x: number; y: number; count: number; assetClasses: string[];
  } | null>(null);
  const mapRef = useRef<MapRef | null>(null);

  // Stable filter option sets: union of every facet seen so far, so changing a
  // filter never makes the other filter's options disappear.
  const [assetClassOpts, setAssetClassOpts] = useState<string[]>([]);
  const [countryOpts, setCountryOpts] = useState<string[]>([]);
  useEffect(() => {
    if (!data) return;
    setAssetClassOpts((prev) =>
      Array.from(new Set([...prev, ...Object.keys(data.summary.byAssetClass)])).sort(),
    );
    setCountryOpts((prev) =>
      Array.from(new Set([...prev, ...Object.keys(data.summary.byCountry)])).sort(),
    );
  }, [data]);

  const mapLib = useMemo(
    () => (typeof window !== 'undefined' ? getMapLib() : undefined),
    [],
  );
  const mapStyle = useMemo(() => {
    const explicitStyleUrl = process.env.NEXT_PUBLIC_MAP_STYLE_URL;
    const pmtilesUrl = process.env.NEXT_PUBLIC_PMTILES_URL;
    if (explicitStyleUrl) return explicitStyleUrl;
    if (pmtilesUrl) return buildArxStyle(pmtilesUrl);
    return CARTODB_POSITRON;
  }, []);

  const geojson = useMemo(
    () => ({ type: 'FeatureCollection' as const, features: data?.features ?? [] }),
    [data],
  );

  const voidsGeojson = useMemo(
    () => ({ type: 'FeatureCollection' as const, features: voidsData?.features ?? [] }),
    [voidsData],
  );
  const voidCount = voidsData?.summary.total ?? 0;

  const total = data?.summary.total ?? 0;
  const hasFilters = !!assetClass || !!country;

  const onMapClick = useCallback((e: MapLayerMouseEvent) => {
    const feature = e.features?.[0];
    if (!feature) {
      setSelected(null);
      return;
    }
    // Cluster: zoom in (click), tooltip (hover — see onMapMouseMove).
    if (feature.properties?.cluster) {
      const map = mapRef.current;
      const coords = (feature.geometry as GeoJSON.Point).coordinates as [number, number];
      map?.easeTo({ center: coords, zoom: (map.getZoom() ?? 1.3) + 2, duration: 400 });
      setClusterTooltip(null);
      return;
    }
    const coords = (feature.geometry as GeoJSON.Point).coordinates as [number, number];
    setSelected({
      longitude: coords[0],
      latitude: coords[1],
      properties: feature.properties as unknown as SwarmCandidateProperties,
    });
  }, []);

  // Spec 4: cluster hover → breakdown tooltip (point_count + asset classes).
  const onMapMouseMove = useCallback(
    (e: MapLayerMouseEvent) => {
      const feature = e.features?.[0];
      if (!feature?.properties?.cluster) {
        setClusterTooltip(null);
        return;
      }
      const count = feature.properties.point_count ?? 0;
      // Asset-class breakdown from the cluster's leaves (MapLibre clusters
      // expose 'point_count' but not a per-group breakdown. We approximate
      // with the data summary.)
      const byAc: string[] = [];
      if (data?.summary.byAssetClass) {
        for (const [ac, cnt] of Object.entries(data.summary.byAssetClass)) {
          if (cnt > 0) byAc.push(`${cnt} ${ac}`);
        }
      }
      setClusterTooltip({
        x: e.point.x + 10,
        y: e.point.y - 10,
        count,
        assetClasses: byAc.slice(0, 5),
      });
    },
    [data],
  );

  // Land legend — Catalysts · Plots · (Voids appended below from the overlay).
  // Counts come from the entity_type of the rendered features, so a LandIntel
  // run (catalysts + parcels) and a generic swarm run both read correctly.
  const landLegend = useMemo(() => {
    const features = data?.features ?? [];
    const byEntityType: Record<string, number> = {};
    for (const f of features) {
      const t = f.properties.entityType ?? 'parcel';
      byEntityType[t] = (byEntityType[t] ?? 0) + 1;
    }
    const LABELS: Record<string, string> = {
      catalyst: 'Catalysts',
      parcel: 'Plots',
      zoning_district: 'Zoning districts',
      company: 'Owners',
      region: 'Regions',
    };
    // Stable order: catalysts, plots, then anything else seen.
    const order = ['catalyst', 'parcel', 'zoning_district', 'company', 'region'];
    const keys = Array.from(new Set([...order, ...Object.keys(byEntityType)]));
    return keys
      .filter((k) => (byEntityType[k] ?? 0) > 0)
      .map((key) => ({
        key,
        label: LABELS[key] ?? key,
        color: ENTITY_TYPE_COLOR[key] ?? entityTypeColor(key),
        count: byEntityType[key] ?? 0,
      }));
  }, [data]);

  return (
    <div
      className={cn(
        'relative h-[calc(100vh-220px)] min-h-[480px] w-full overflow-hidden rounded-lg border border-border-subtle bg-surface-sheet',
        className,
      )}
    >
      {/* Map canvas */}
      {mapLib ? (
        <Map
          ref={mapRef}
          mapLib={mapLib}
          initialViewState={{ longitude: 10, latitude: 25, zoom: 1.3 }}
          style={{ position: 'absolute', inset: 0 }}
          mapStyle={mapStyle}
          attributionControl={false}
          interactiveLayerIds={['clusters', 'unclustered-point']}
          onClick={onMapClick}
          onMouseMove={onMapMouseMove}
        >
          <NavigationControl position="bottom-right" showCompass={false} />

          {/* Voids overlay — translucent topological void polygons (probable
              vacant land) under the entity markers. Renders nothing when the
              latest land run produced no voids (graceful offline). */}
          {showVoids && voidCount > 0 ? (
            <Source id={VOIDS_SOURCE} type="geojson" data={voidsGeojson}>
              <Layer
                id="voids-fill"
                type="fill"
                filter={['==', ['geometry-type'], 'Polygon']}
                paint={{ 'fill-color': VOID_FILL_FN(), 'fill-opacity': 0.18 }}
              />
              <Layer
                id="voids-outline"
                type="line"
                filter={['==', ['geometry-type'], 'Polygon']}
                paint={{
                  'line-color': VOID_FILL_FN(),
                  'line-width': 1.25,
                  'line-opacity': 0.6,
                  'line-dasharray': [2, 2],
                }}
              />
              {/* Centroid markers for voids that lack a radius (Point geometry). */}
              <Layer
                id="voids-point"
                type="circle"
                filter={['==', ['geometry-type'], 'Point']}
                paint={{
                  'circle-color': VOID_FILL_FN(),
                  'circle-opacity': 0.35,
                  'circle-radius': 10,
                  'circle-stroke-width': 1.25,
                  'circle-stroke-color': VOID_FILL_FN(),
                }}
              />
            </Source>
          ) : null}

          <Source
            id={UNCLUSTERED_SOURCE}
            type="geojson"
            data={geojson}
            cluster
            clusterMaxZoom={6}
            clusterRadius={48}
          >
            {/* Cluster bubbles */}
            <Layer
              id="clusters"
              type="circle"
              filter={['has', 'point_count']}
              paint={{
                'circle-color': CLUSTER_FILL(),
                'circle-opacity': 0.85,
                'circle-radius': ['step', ['get', 'point_count'], 14, 25, 18, 100, 24, 500, 32],
                'circle-stroke-width': 2,
                'circle-stroke-color': CLUSTER_STROKE(),
              }}
            />
            <Layer
              id="cluster-count"
              type="symbol"
              filter={['has', 'point_count']}
              layout={{
                'text-field': ['get', 'point_count_abbreviated'],
                'text-font': ['Noto Sans Regular'],
                'text-size': 12,
              }}
              paint={{ 'text-color': CLUSTER_TEXT() }}
            />
            {/* Unclustered points, colored by entity type (catalyst / parcel /
                zoning) with an asset-class fallback. */}
            <Layer
              id="unclustered-point"
              type="circle"
              filter={['!', ['has', 'point_count']]}
              paint={{
                'circle-color': landColorExpression() as never,
                'circle-radius': 6,
                'circle-stroke-width': 1.5,
                'circle-stroke-color': CLUSTER_STROKE(),
                'circle-opacity': 0.92,
              }}
            />
          </Source>

          {selected ? (
            <Popup
              longitude={selected.longitude}
              latitude={selected.latitude}
              anchor="bottom"
              closeOnClick={false}
              closeOnMove={false}
              onClose={() => setSelected(null)}
              maxWidth="320px"
              className="platform-popup"
            >
              {(() => {
                const p = selected.properties;
                const mapsUrl = swarmGoogleMapsUrl(p);
                const place = [p.locality, p.region].filter(Boolean).join(', ') || null;
                const coords =
                  p.latitude != null && p.longitude != null
                    ? `${p.latitude.toFixed(5)}, ${p.longitude.toFixed(5)}`
                    : '—';
                return (
                  <div className="min-w-[260px] space-y-2 p-1">
                    <div className="flex items-start justify-between gap-2">
                      <button
                        type="button"
                        onClick={() => setSelected(null)}
                        className="ml-auto inline-flex h-6 w-6 items-center justify-center rounded-sm text-text-muted hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
                        aria-label="Close popup"
                      >
                        <X size={14} strokeWidth={1.5} />
                      </button>
                    </div>
                    <div className="flex items-start justify-between gap-2">
                      {mapsUrl ? (
                        <a
                          href={mapsUrl}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="text-body-sm font-semibold text-brand-green-700 underline-offset-2 hover:underline"
                          title="Open in Google Maps"
                        >
                          {p.name ?? 'Unnamed parcel'}
                        </a>
                      ) : (
                        <p className="text-body-sm font-semibold text-text-primary">
                          {p.name ?? 'Unnamed parcel'}
                        </p>
                      )}
                    </div>
                    <div className="space-y-1">
                      <PopupRow
                        label="Type"
                        value={
                          <span className="inline-flex items-center gap-1.5" style={{ color: 'inherit' }}>
                            <span
                              aria-hidden="true"
                              className="inline-block h-2 w-2 rounded-full"
                              style={{
                                backgroundColor: entityTypeColor(p.entityType ?? p.assetClass),
                              }}
                            />
                            {entityTypeLabel(p.entityType) ?? p.assetClass ?? '—'}
                          </span>
                        }
                      />
                      {p.assetClass ? (
                        <PopupRow label="Asset class" value={p.assetClass} />
                      ) : null}
                      <PopupRow label="Country" value={p.countryIso2 ?? '—'} />
                      <PopupRow label="Locality" value={place ?? '—'} />
                      {p.formattedAddress ? (
                        <PopupRow label="Address" value={p.formattedAddress} />
                      ) : null}
                      <PopupRow label="Coordinates" value={coords} />
                      {/* LandIntel parcel economics — each row shown only when
                          the KG entity carries that field (degrades gracefully). */}
                      {p.areaSqm != null ? (
                        <PopupRow label="Area" value={`${fmtInt(p.areaSqm)} m²`} />
                      ) : null}
                      {p.pricePerSqm != null ? (
                        <PopupRow
                          label="Price / m²"
                          value={`${fmtInt(p.pricePerSqm)}${p.currency ? ` ${p.currency}` : ''}`}
                        />
                      ) : null}
                      {p.totalAskingPrice != null ? (
                        <PopupRow
                          label="Total price"
                          value={`${fmtInt(p.totalAskingPrice)}${p.currency ? ` ${p.currency}` : ''}`}
                        />
                      ) : null}
                      {p.currentZoningType ? (
                        <PopupRow label="Zoning" value={p.currentZoningType} />
                      ) : null}
                      {p.terrainSlopePct != null ? (
                        <PopupRow label="Slope" value={`${p.terrainSlopePct.toFixed(1)}%`} />
                      ) : null}
                      {p.floodRiskRating ? (
                        <PopupRow label="Flood risk" value={p.floodRiskRating} />
                      ) : null}
                      {p.distanceToMotorwayM != null ? (
                        <PopupRow label="→ Motorway" value={fmtDistance(p.distanceToMotorwayM)} />
                      ) : null}
                      {p.distanceToPortM != null ? (
                        <PopupRow label="→ Port" value={fmtDistance(p.distanceToPortM)} />
                      ) : null}
                      {p.nonlinearViability != null ? (
                        <PopupRow
                          label="Site score"
                          value={`${Math.round(p.nonlinearViability * 100)}%`}
                        />
                      ) : p.viability != null ? (
                        <PopupRow label="Viability" value={fmtScore(p.viability)} />
                      ) : null}
                      {p.investmentScore != null ? (
                        <PopupRow label="Investment" value={fmtScore(p.investmentScore)} />
                      ) : null}
                      {p.gdv != null ? (
                        <PopupRow
                          label="GDV"
                          value={`${fmtInt(p.gdv)}${p.currency ? ` ${p.currency}` : ''}`}
                        />
                      ) : null}
                      {p.rezoningProbability ? (
                        <PopupRow
                          label="Rezoning"
                          value={
                            <span className="inline-flex items-center gap-1.5">
                              <span
                                aria-hidden="true"
                                className="inline-block h-1.5 w-1.5 rounded-full"
                                style={{ backgroundColor: ENTITY_TYPE_COLOR.zoning_district }}
                              />
                              {p.rezoningProbability}
                            </span>
                          }
                        />
                      ) : null}
                      {p.ownerName ? <PopupRow label="Owner" value={p.ownerName} /> : null}
                      {/* 24-stage enrichment badges */}
                      {p.arbitrageTier ? (
                        <PopupRow
                          label="Arbitrage"
                          value={
                            <span
                              className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase"
                              style={{
                                color: p.arbitrageTier === 'high' ? '#16a34a' : p.arbitrageTier === 'medium' ? '#d97706' : '#6b7280',
                                backgroundColor: p.arbitrageTier === 'high' ? '#f0fdf4' : p.arbitrageTier === 'medium' ? '#fffbeb' : '#f9fafb',
                              }}
                            >
                              {p.arbitrageTier}
                              {p.arbitrageSpreadEur != null ? ` · €${Math.round(p.arbitrageSpreadEur)}/m²` : ''}
                            </span>
                          }
                        />
                      ) : null}
                      {p.fastTrackEligible != null ? (
                        <PopupRow
                          label="Fast-track"
                          value={
                            p.fastTrackEligible ? (
                              <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-emerald-700">
                                ✓ {p.fastTrackProgram ?? 'Eligible'}
                              </span>
                            ) : (
                              <span className="text-text-muted text-[10px]">Not eligible</span>
                            )
                          }
                        />
                      ) : null}
                      {p.titleType ? (
                        <PopupRow
                          label="Title"
                          value={`${p.titleType}${p.titleTenureYearsRemaining != null ? ` · ${p.titleTenureYearsRemaining} yr` : ''}${p.titleClean === true ? ' ✓' : p.titleClean === false ? ' ✗' : ''}`}
                        />
                      ) : null}
                      {p.utilityPower ? (
                        <PopupRow
                          label="Utilities"
                          value={[p.utilityPower && `Power: ${p.utilityPower}`, p.utilityWater && `Water: ${p.utilityWater}`].filter(Boolean).join(' · ') || '—'}
                        />
                      ) : null}
                      {p.todNearestStation ? (
                        <PopupRow
                          label="TOD"
                          value={`${p.todNearestStation}${p.todWalkTimeMinutes != null ? ` (${p.todWalkTimeMinutes} min)` : ''}${p.todPremiumFactor != null ? ` +${Math.round((p.todPremiumFactor - 1) * 100)}%` : ''}`}
                        />
                      ) : null}
                      {p.equityIrrPct != null ? (
                        <PopupRow
                          label="Equity IRR"
                          value={`${p.equityIrrPct.toFixed(1)}%${p.grantCaptureEur != null ? ` · Grant: €${Math.round(p.grantCaptureEur).toLocaleString()}` : ''}`}
                        />
                      ) : null}
                      {p.website || p.phone ? (
                        <PopupRow
                          label="Contact"
                          value={
                            <span className="inline-flex items-center gap-2">
                              {p.website ? (
                                <a
                                  href={p.website}
                                  target="_blank"
                                  rel="noopener noreferrer"
                                  className="text-brand-green-700 hover:underline"
                                >
                                  web
                                </a>
                              ) : null}
                              {p.phone ? <span>{p.phone}</span> : null}
                            </span>
                          }
                        />
                      ) : null}
                      {p.geocodeSource === 'h3_cell_centroid' ? (
                        <PopupRow
                          label="Location"
                          value={
                            <span className="text-signal-conditional">
                              ≈ approximate (cell centroid)
                            </span>
                          }
                        />
                      ) : null}
                      <PopupRow label="Last seen" value={p.lastSeenRun ?? '—'} />
                    </div>
                    {p.assessmentSummary ? (
                      <p className="border-t border-border-subtle pt-1.5 text-caption-xs leading-snug text-text-secondary">
                        {p.assessmentSummary}
                      </p>
                    ) : null}
                    {p.evidenceUrl ? (
                      <a
                        href={p.evidenceUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="inline-block text-caption-xs font-medium text-brand-green-700 hover:underline"
                      >
                        View evidence →
                      </a>
                    ) : null}
                  </div>
                );
              })()}
            </Popup>
          ) : null}
        </Map>
      ) : null}

      {/* Filter controls (top-left) */}
      <Card
        variant="floating"
        padding="sm"
        className="absolute left-3 top-3 z-chrome flex flex-wrap items-center gap-2"
      >
        <span className="inline-flex items-center gap-1.5 text-caption-sm font-medium text-text-secondary">
          <Filter size={14} strokeWidth={1.5} aria-hidden="true" />
          Filters
        </span>
        <label className="sr-only" htmlFor="swarm-map-asset-class">
          Filter by asset class
        </label>
        <select
          id="swarm-map-asset-class"
          value={assetClass}
          onChange={(e) => {
            setSelected(null);
            setAssetClass(e.target.value);
          }}
          className="h-8 rounded-md border border-border-strong bg-surface-sheet px-2 text-body-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
        >
          <option value="">All asset classes</option>
          {assetClassOpts.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
        <label className="sr-only" htmlFor="swarm-map-country">
          Filter by country
        </label>
        <select
          id="swarm-map-country"
          value={country}
          onChange={(e) => {
            setSelected(null);
            setCountry(e.target.value);
          }}
          className="h-8 rounded-md border border-border-strong bg-surface-sheet px-2 text-body-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green"
        >
          <option value="">All countries</option>
          {countryOpts.map((c) => (
            <option key={c} value={c}>
              {c}
            </option>
          ))}
        </select>
        {hasFilters ? (
          <Chip
            interactive
            variant="neutral"
            size="sm"
            suffix={<X size={12} strokeWidth={1.5} />}
            onClick={() => {
              setAssetClass('');
              setCountry('');
              setSelected(null);
            }}
          >
            Clear
          </Chip>
        ) : null}
        <IconButton
          aria-label="Refresh candidates"
          variant="ghost"
          size="sm"
          tooltip="Refresh"
          onClick={() => {
            void refresh();
            void refreshVoids();
          }}
        >
          <RefreshCcw size={14} strokeWidth={1.5} className={loading ? 'motion-safe:animate-spin' : ''} />
        </IconButton>
      </Card>

      {/* Cluster breakdown tooltip (Spec 4) */}
      {clusterTooltip ? (
        <div
          className="pointer-events-none absolute z-tooltip rounded-md border border-border-subtle bg-surface-sheet px-2.5 py-1.5 shadow-md"
          style={{ left: clusterTooltip.x, top: clusterTooltip.y }}
        >
          <p className="text-caption-sm font-semibold text-text-primary">
            {clusterTooltip.count.toLocaleString('en-US')} entities
          </p>
          {clusterTooltip.assetClasses.length > 0 ? (
            <p className="text-caption-xs text-text-secondary">
              {clusterTooltip.assetClasses.join(' · ')}
            </p>
          ) : null}
        </div>
      ) : null}

      {/* Land legend (bottom-left) — Catalysts · Plots · Voids + Export. */}
      {total > 0 || voidCount > 0 ? (
        <Card
          variant="floating"
          padding="sm"
          className="absolute bottom-3 left-3 z-chrome max-w-[250px]"
        >
          <div className="mb-1.5 flex items-center justify-between gap-2">
            <p className="text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
              Land
            </p>
            <span className="text-caption-sm tabular-nums-strict text-text-secondary">
              {total.toLocaleString('en-US')} entities
            </span>
          </div>
          <ul className="space-y-1">
            {landLegend.map((entry) => (
              <li key={entry.key} className="flex items-center justify-between gap-3">
                <span className="inline-flex items-center gap-2 text-caption-sm text-text-primary">
                  <span
                    aria-hidden="true"
                    className="inline-block h-2.5 w-2.5 rounded-full"
                    style={{ backgroundColor: entry.color }}
                  />
                  {entry.label}
                </span>
                <span className="text-caption-sm tabular-nums-strict text-text-muted">
                  {entry.count.toLocaleString('en-US')}
                </span>
              </li>
            ))}
            {voidCount > 0 ? (
              <li className="flex items-center justify-between gap-3 border-t border-border-subtle pt-1">
                <button
                  type="button"
                  onClick={() => setShowVoids((v) => !v)}
                  aria-pressed={showVoids}
                  className={cn(
                    'inline-flex items-center gap-2 text-caption-sm text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green rounded-sm',
                    !showVoids && 'opacity-50',
                  )}
                  title={showVoids ? 'Hide voids overlay' : 'Show voids overlay'}
                >
                  <span
                    aria-hidden="true"
                    className="inline-block h-2.5 w-2.5 rounded-[2px] border border-dashed"
                    style={{ borderColor: VOID_FILL_FN(), backgroundColor: `${VOID_FILL_FN()}33` }}
                  />
                  Voids
                </button>
                <span className="text-caption-sm tabular-nums-strict text-text-muted">
                  {voidCount.toLocaleString('en-US')}
                </span>
              </li>
            ) : null}
          </ul>
          {/* Spec 4: GeoJSON/KML export */}
          {data?.features?.length ? (
            <div className="mt-2 flex gap-1.5 border-t border-border-subtle pt-2">
              <Button
                variant="ghost"
                size="sm"
                onClick={() =>
                  exportGeoJSON(
                    data.features as GeoJSON.Feature[],
                    `platform-landintel-${new Date().toISOString().slice(0, 10)}`,
                  )
                }
                title="Download GeoJSON"
              >
                <Download size={12} strokeWidth={1.5} className="mr-1" />
                GeoJSON
              </Button>
              <Button
                variant="ghost"
                size="sm"
                onClick={() =>
                  exportKML(
                    data.features as GeoJSON.Feature[],
                    `platform-landintel-${new Date().toISOString().slice(0, 10)}`,
                  )
                }
                title="Download KML"
              >
                <Download size={12} strokeWidth={1.5} className="mr-1" />
                KML
              </Button>
            </div>
          ) : null}
        </Card>
      ) : null}

      {/* Loading skeleton (first load, no data yet) */}
      {loading && !data ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-surface-canvas/60 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3" aria-busy="true">
            <Skeleton className="h-10 w-10 rounded-full" />
            <Skeleton className="h-3 w-40" />
          </div>
        </div>
      ) : null}

      {/* Error (fetch failed, no data) */}
      {error && !loading && !data ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-surface-canvas/80 p-6 backdrop-blur-sm">
          <EmptyState
            icon={<Bot size={48} strokeWidth={1} />}
            title="Could not load the swarm map"
            description={error}
            tone="error"
          />
        </div>
      ) : null}

      {/* Empty (loaded, zero candidates) */}
      {!loading && !error && total === 0 ? (
        <div className="absolute inset-0 z-slot grid place-items-center bg-surface-canvas/80 p-6 backdrop-blur-sm">
          <EmptyState
            icon={<Bot size={48} strokeWidth={1} />}
            title={hasFilters ? 'No land matches these filters' : 'No land discovered yet'}
            description={
              hasFilters
                ? 'Try clearing the asset-class or country filter to see the full map.'
                : 'The LandIntel swarm and operator runs have not mapped any catalysts, voids, or plots yet.'
            }
            tone="neutral"
          />
        </div>
      ) : null}
    </div>
  );
}

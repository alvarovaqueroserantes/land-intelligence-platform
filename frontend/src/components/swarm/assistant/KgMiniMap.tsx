'use client';

/**
 * KgMiniMap — a compact MapLibre map of the points in a `MapArtifact`.
 *
 * Reuses the `SwarmMap` stack verbatim: `react-map-gl/maplibre`, the shared
 * `getMapLib()` PMTiles protocol, the same style precedence
 *   1. NEXT_PUBLIC_MAP_STYLE_URL  → hosted style JSON
 *   2. NEXT_PUBLIC_PMTILES_URL    → Platform Standard vector style
 *   3. fallback                   → OpenFreeMap "positron" (free, no key)
 * and `lib/swarm/entityTypeColors` for per-asset-class pin color. Points fit the
 * view on load; hover/click opens a small label popup.
 *
 * Mounted client-only by `MapArtifactCard` via `next/dynamic({ ssr: false })`
 * — `maplibre-gl` reads `window`.
 */
import {
  forwardRef,
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
} from 'react';
import Map, {
  Layer,
  NavigationControl,
  Popup,
  Source,
  type MapLayerMouseEvent,
  type MapRef,
} from 'react-map-gl/maplibre';
import { getMapLib } from '@/lib/map/mapLib';
import { buildArxStyle } from '@/lib/map/platformStyle';
import {
  ASSET_CLASS_COLOR,
  ENTITY_TYPE_FALLBACK,
  entityTypeColorExpression,
} from '@/lib/swarm/entityTypeColors';
import type { MapPoint } from '@/lib/api/assistant';

const OPENFREE_POSITRON = 'https://tiles.openfreemap.org/styles/positron';
const POINTS_SOURCE = 'assistant-map-points';

interface SelectedPoint {
  longitude: number;
  latitude: number;
  label: string;
  assetClass: string | null;
  country: string | null;
}

export interface KgMiniMapProps {
  points: MapPoint[];
}

export const KgMiniMap = forwardRef<MapRef | null, KgMiniMapProps>(function KgMiniMap(
  { points },
  ref,
) {
  const mapRef = useRef<MapRef | null>(null);
  // Expose the underlying MapRef to the parent so it can export the GL canvas.
  useImperativeHandle(ref, () => mapRef.current as MapRef, []);
  const [selected, setSelected] = useState<SelectedPoint | null>(null);

  const mapLib = useMemo(
    () => (typeof window !== 'undefined' ? getMapLib() : undefined),
    [],
  );

  const mapStyle = useMemo(() => {
    const explicitStyleUrl = process.env.NEXT_PUBLIC_MAP_STYLE_URL;
    const pmtilesUrl = process.env.NEXT_PUBLIC_PMTILES_URL;
    if (explicitStyleUrl) return explicitStyleUrl;
    if (pmtilesUrl) return buildArxStyle(pmtilesUrl);
    return OPENFREE_POSITRON;
  }, []);

  const geojson = useMemo(
    () => ({
      type: 'FeatureCollection' as const,
      features: points.map((p, i) => ({
        type: 'Feature' as const,
        id: i,
        geometry: { type: 'Point' as const, coordinates: [p.lon, p.lat] },
        properties: {
          label: p.label,
          assetClass: p.assetClass ?? '',
          country: p.country ?? '',
        },
      })),
    }),
    [points],
  );

  const bounds = useMemo(() => {
    if (points.length === 0) return null;
    let minLon = Infinity;
    let minLat = Infinity;
    let maxLon = -Infinity;
    let maxLat = -Infinity;
    for (const p of points) {
      minLon = Math.min(minLon, p.lon);
      minLat = Math.min(minLat, p.lat);
      maxLon = Math.max(maxLon, p.lon);
      maxLat = Math.max(maxLat, p.lat);
    }
    return [
      [minLon, minLat],
      [maxLon, maxLat],
    ] as [[number, number], [number, number]];
  }, [points]);

  const fitToPoints = useCallback(() => {
    const map = mapRef.current;
    if (!map || !bounds) return;
    const single = bounds[0][0] === bounds[1][0] && bounds[0][1] === bounds[1][1];
    if (single) {
      map.easeTo({ center: bounds[0], zoom: 9, duration: 0 });
    } else {
      map.fitBounds(bounds, { padding: 36, maxZoom: 11, duration: 0 });
    }
  }, [bounds]);

  // Re-fit whenever the point set changes (after the map is ready).
  useEffect(() => {
    if (mapRef.current) fitToPoints();
  }, [fitToPoints]);

  const onMapClick = useCallback((e: MapLayerMouseEvent) => {
    const feature = e.features?.[0];
    if (!feature) {
      setSelected(null);
      return;
    }
    const coords = (feature.geometry as GeoJSON.Point).coordinates as [number, number];
    const props = feature.properties ?? {};
    setSelected({
      longitude: coords[0],
      latitude: coords[1],
      label: typeof props.label === 'string' ? props.label : 'Point',
      assetClass:
        typeof props.assetClass === 'string' && props.assetClass ? props.assetClass : null,
      country: typeof props.country === 'string' && props.country ? props.country : null,
    });
  }, []);

  if (!mapLib) return null;

  return (
    <Map
      ref={mapRef}
      mapLib={mapLib}
      initialViewState={{ longitude: 10, latitude: 25, zoom: 1.2 }}
      style={{ position: 'absolute', inset: 0 }}
      mapStyle={mapStyle}
      attributionControl={false}
      interactiveLayerIds={['assistant-points']}
      onLoad={fitToPoints}
      onClick={onMapClick}
    >
      <NavigationControl position="bottom-right" showCompass={false} />
      <Source id={POINTS_SOURCE} type="geojson" data={geojson}>
        <Layer
          id="assistant-points"
          type="circle"
          paint={{
            'circle-color': entityTypeColorExpression() as never,
            'circle-radius': 6,
            'circle-stroke-width': 1.5,
            'circle-stroke-color': '#FAFAF9',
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
          onClose={() => setSelected(null)}
          maxWidth="240px"
        >
          <div className="min-w-[160px] space-y-1 p-1">
            <p className="text-body-sm font-semibold text-text-primary">{selected.label}</p>
            <div className="flex items-center justify-between gap-3">
              <span className="inline-flex items-center gap-1.5 text-caption-sm text-text-secondary">
                <span
                  aria-hidden="true"
                  className="inline-block h-2 w-2 rounded-full"
                  style={{
                    backgroundColor:
                      ASSET_CLASS_COLOR[selected.assetClass ?? ''] ?? ENTITY_TYPE_FALLBACK,
                  }}
                />
                {selected.assetClass ?? '—'}
              </span>
              <span className="text-caption-sm text-text-muted">{selected.country ?? '—'}</span>
            </div>
          </div>
        </Popup>
      ) : null}
    </Map>
  );
});

export default KgMiniMap;

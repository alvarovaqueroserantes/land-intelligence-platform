'use client';

/**
 * Platform · Phase 5 Slice 4.1 — react-map-gl mapLib resolver
 *
 * react-map-gl is map-vendor-agnostic — it picks up the underlying lib
 * via the `mapLib` prop. We pass MapLibre GL JS (open-source, MIT).
 *
 * Registers the Protomaps PMTiles protocol so any source URL beginning
 * with `pmtiles://` resolves through the `pmtiles` library. This is the
 * mechanism that lets us serve a single .pmtiles file (hosted or
 * self-hosted) instead of a million raster tiles.
 */
import maplibregl from 'maplibre-gl';
import { Protocol } from 'pmtiles';

let registered = false;

/**
 * Returns the maplibre-gl module configured for Platform. Idempotent —
 * the PMTiles protocol is registered once per page.
 */
export function getMapLib() {
  if (typeof window !== 'undefined' && !registered) {
    const protocol = new Protocol();
    maplibregl.addProtocol('pmtiles', protocol.tile);
    registered = true;
  }
  return maplibregl;
}

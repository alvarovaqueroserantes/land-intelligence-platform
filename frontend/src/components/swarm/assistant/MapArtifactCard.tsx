'use client';

/**
 * MapArtifactCard — renders a `MapArtifact` as a compact MapLibre map.
 *
 * The map itself (`KgMiniMap`) is dynamically imported `ssr:false` because
 * `maplibre-gl` reads `window`. WebGL canvases don't rasterize through
 * html2canvas, so PNG/PDF export here reads the live MapLibre canvas directly
 * (`map.getCanvas()`), giving a true raster rather than a blank rectangle.
 */
import dynamic from 'next/dynamic';
import { useCallback, useRef, useState } from 'react';
import type { MapRef } from 'react-map-gl/maplibre';
import { Download, ImageDown, Loader2, MapPin } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Button } from '@/components/ui-v2/Button';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { Skeleton } from '@/components/ui-v2/Skeleton';
import { entityTypeColor } from '@/lib/swarm/entityTypeColors';
import { slugifyTitle } from '@/lib/swarm/exportArtifact';
import type { MapArtifact } from '@/lib/api/assistant';

const KgMiniMap = dynamic(() => import('./KgMiniMap').then((m) => m.KgMiniMap), {
  ssr: false,
  loading: () => (
    <div className="grid h-full w-full place-items-center bg-surface-canvas">
      <Skeleton className="h-8 w-8 rounded-full" />
    </div>
  ),
});

function downloadDataUrl(dataUrl: string, filename: string): void {
  const anchor = document.createElement('a');
  anchor.href = dataUrl;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

export function MapArtifactCard({ artifact }: { artifact: MapArtifact }) {
  const mapRef = useRef<MapRef | null>(null);
  const [exporting, setExporting] = useState<'png' | 'pdf' | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const hasPoints = artifact.points.length > 0;

  // Legend from the points actually plotted.
  const legend = Array.from(
    artifact.points.reduce((acc, p) => {
      const key = p.assetClass ?? 'unknown';
      acc.set(key, (acc.get(key) ?? 0) + 1);
      return acc;
    }, new Map<string, number>()),
  ).sort((a, b) => b[1] - a[1]);

  const exportMap = useCallback(
    async (kind: 'png' | 'pdf') => {
      const map = mapRef.current?.getMap();
      if (!map || exporting) return;
      setExporting(kind);
      setExportError(null);
      try {
        // Force a synchronous repaint so the GL backbuffer is captured.
        map.triggerRepaint();
        await new Promise<void>((resolve) => map.once('idle', () => resolve()));
        const dataUrl = map.getCanvas().toDataURL('image/png');
        const stem = slugifyTitle(artifact.title, 'map');
        if (kind === 'png') {
          downloadDataUrl(dataUrl, `${stem}.png`);
        } else {
          const { jsPDF } = await import('jspdf');
          const canvas = map.getCanvas();
          const doc = new jsPDF({ orientation: 'landscape', unit: 'mm', format: 'a4' });
          const pageW = 297;
          const pageH = 210;
          const margin = 12;
          const maxW = pageW - margin * 2;
          const maxH = pageH - margin * 2;
          const ratio = canvas.height / canvas.width;
          let drawW = maxW;
          let drawH = maxW * ratio;
          if (drawH > maxH) {
            drawH = maxH;
            drawW = maxH / ratio;
          }
          doc.addImage(dataUrl, 'PNG', (pageW - drawW) / 2, margin, drawW, drawH);
          doc.save(`${stem}.pdf`);
        }
      } catch {
        setExportError('Export failed — try again.');
      } finally {
        setExporting(null);
      }
    },
    [artifact.title, exporting],
  );

  return (
    <Card variant="flat" padding="sm" className="bg-white">
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="inline-flex min-w-0 items-center gap-1.5 text-caption-sm font-medium text-text-primary">
          <MapPin size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />
          <span className="truncate">{artifact.title}</span>
        </span>
        <div className="flex shrink-0 items-center gap-1">
          <span className="mr-1 text-caption-xs text-text-muted">
            {artifact.points.length} {artifact.points.length === 1 ? 'point' : 'points'}
          </span>
          {hasPoints ? (
            <>
              <Button
                variant="ghost"
                size="xs"
                onClick={() => void exportMap('png')}
                disabled={exporting != null}
                className="gap-1"
                aria-label={`Export ${artifact.title} as PNG`}
                title="Export PNG"
              >
                {exporting === 'png' ? (
                  <Loader2 size={12} strokeWidth={1.75} aria-hidden="true" className="motion-safe:animate-spin" />
                ) : (
                  <ImageDown size={12} strokeWidth={1.5} aria-hidden="true" />
                )}
                PNG
              </Button>
              <Button
                variant="ghost"
                size="xs"
                onClick={() => void exportMap('pdf')}
                disabled={exporting != null}
                className="gap-1"
                aria-label={`Export ${artifact.title} as PDF`}
                title="Export PDF"
              >
                {exporting === 'pdf' ? (
                  <Loader2 size={12} strokeWidth={1.75} aria-hidden="true" className="motion-safe:animate-spin" />
                ) : (
                  <Download size={12} strokeWidth={1.5} aria-hidden="true" />
                )}
                PDF
              </Button>
            </>
          ) : null}
        </div>
      </div>

      <div className="relative h-[280px] w-full overflow-hidden rounded-md border border-border-subtle">
        {hasPoints ? (
          <KgMiniMap ref={mapRef} points={artifact.points} />
        ) : (
          <div className="grid h-full place-items-center">
            <EmptyState
              icon={<MapPin size={40} strokeWidth={1} />}
              title="No mappable points"
              description="The assistant did not return any points with coordinates for this map."
              tone="neutral"
              className="border-none bg-transparent"
            />
          </div>
        )}
      </div>

      {hasPoints && legend.length > 0 ? (
        <ul className="mt-1.5 flex flex-wrap gap-x-3 gap-y-1">
          {legend.map(([key, count]) => (
            <li key={key} className="inline-flex items-center gap-1.5 text-caption-xs text-text-secondary">
              <span
                aria-hidden="true"
                className="inline-block h-2 w-2 rounded-full"
                style={{ backgroundColor: entityTypeColor(key) }}
              />
              {key}
              <span className="tabular-nums-strict text-text-muted">{count}</span>
            </li>
          ))}
        </ul>
      ) : null}

      {exportError ? (
        <p role="alert" className="mt-1.5 text-caption-xs text-signal-halt">
          {exportError}
        </p>
      ) : null}
    </Card>
  );
}

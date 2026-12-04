'use client';

/**
 * ArtifactShell — the shared chrome around every Assistant artifact card: a
 * brand-styled surface with a title row + a quiet export toolbar (PNG / PDF,
 * plus optional extra actions like Copy or CSV supplied per renderer).
 *
 * The shell owns the card `ref` and the PNG/PDF export flow so each renderer
 * (map / table / code / image) stays focused on drawing its payload. Export
 * rasterizes this card node via `lib/swarm/exportArtifact` (lazy html2canvas +
 * jspdf), so it captures exactly what the user sees.
 */
import { useCallback, useRef, useState, type ReactNode } from 'react';
import { Download, FileText, ImageDown, Loader2 } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Button } from '@/components/ui-v2/Button';
import {
  exportNodeAsPdf,
  exportNodeAsPng,
  slugifyTitle,
} from '@/lib/swarm/exportArtifact';
import { cn } from '@/lib/utils';

export interface ArtifactShellProps {
  title: string;
  /** Icon shown before the title (lucide node at size 13). */
  icon?: ReactNode;
  /** A trailing status/meta line on the title row (e.g. "12 rows"). */
  meta?: ReactNode;
  /** Renderer-specific actions placed before the PNG/PDF buttons (Copy, CSV…). */
  actions?: ReactNode;
  /** When false, the PNG/PDF buttons are hidden (e.g. nothing to rasterize). */
  exportable?: boolean;
  children: ReactNode;
  className?: string;
}

type ExportKind = 'png' | 'pdf' | null;

export function ArtifactShell({
  title,
  icon,
  meta,
  actions,
  exportable = true,
  children,
  className,
}: ArtifactShellProps) {
  const cardRef = useRef<HTMLDivElement | null>(null);
  const [exporting, setExporting] = useState<ExportKind>(null);
  const [exportError, setExportError] = useState<string | null>(null);

  const runExport = useCallback(
    async (kind: 'png' | 'pdf') => {
      const node = cardRef.current;
      if (!node || exporting) return;
      setExporting(kind);
      setExportError(null);
      try {
        const stem = slugifyTitle(title);
        if (kind === 'png') await exportNodeAsPng(node, stem);
        else await exportNodeAsPdf(node, stem);
      } catch {
        setExportError('Export failed — try again.');
      } finally {
        setExporting(null);
      }
    },
    [title, exporting],
  );

  return (
    <Card ref={cardRef} variant="flat" padding="sm" className={cn('bg-white', className)}>
      <div className="mb-2 flex items-center justify-between gap-2">
        <span className="inline-flex min-w-0 items-center gap-1.5 text-caption-sm font-medium text-text-primary">
          {icon}
          <span className="truncate">{title}</span>
        </span>
        <div className="flex shrink-0 items-center gap-1">
          {meta ? <span className="mr-1 text-caption-xs text-text-muted">{meta}</span> : null}
          {actions}
          {exportable ? (
            <>
              <Button
                variant="ghost"
                size="xs"
                onClick={() => void runExport('png')}
                disabled={exporting != null}
                className="gap-1"
                aria-label={`Export ${title} as PNG`}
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
                onClick={() => void runExport('pdf')}
                disabled={exporting != null}
                className="gap-1"
                aria-label={`Export ${title} as PDF`}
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
      {children}
      {exportError ? (
        <p role="alert" className="mt-1.5 inline-flex items-center gap-1 text-caption-xs text-signal-halt">
          <FileText size={11} strokeWidth={1.5} aria-hidden="true" />
          {exportError}
        </p>
      ) : null}
    </Card>
  );
}

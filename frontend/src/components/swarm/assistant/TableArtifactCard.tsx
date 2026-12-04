'use client';

/**
 * TableArtifactCard — renders a `TableArtifact` with the shared sortable
 * `ui-v2/DataTable`. Numeric columns (`align: 'right'`) right-align and use
 * tabular numerals; their sort comparator is numeric, others lexical. A CSV
 * export (via the existing `lib/exportCsv`) sits alongside the PNG/PDF actions.
 */
import { useCallback, useMemo } from 'react';
import { Sheet, Table as TableIcon } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { DataTable, type DataTableColumn } from '@/components/ui-v2/DataTable';
import { downloadCsv, type CsvColumn } from '@/lib/exportCsv';
import { slugifyTitle } from '@/lib/swarm/exportArtifact';
import type { TableArtifact } from '@/lib/api/assistant';
import { ArtifactShell } from './ArtifactShell';

type Row = Record<string, unknown>;

/** Render a cell value, formatting finite numbers with thousands separators. */
function renderCell(value: unknown): string {
  if (value == null) return '—';
  if (typeof value === 'number' && Number.isFinite(value)) {
    return value.toLocaleString('en-US', { maximumFractionDigits: 2 });
  }
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}

function numericValue(value: unknown): number {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string') {
    const n = Number(value);
    if (Number.isFinite(n)) return n;
  }
  return Number.NEGATIVE_INFINITY;
}

export function TableArtifactCard({ artifact }: { artifact: TableArtifact }) {
  const columns = useMemo<DataTableColumn<Row>[]>(
    () =>
      artifact.columns.map((col) => ({
        id: col.key,
        header: col.label,
        align: col.align,
        cell: (row) => renderCell(row[col.key]),
        sortBy:
          col.align === 'right'
            ? (a, b) => numericValue(a[col.key]) - numericValue(b[col.key])
            : (a, b) => String(a[col.key] ?? '').localeCompare(String(b[col.key] ?? '')),
      })),
    [artifact.columns],
  );

  const exportCsv = useCallback(() => {
    const csvColumns: CsvColumn<Row>[] = artifact.columns.map((col) => ({
      header: col.label,
      value: (row) => row[col.key],
    }));
    downloadCsv(artifact.rows, csvColumns, `${slugifyTitle(artifact.title, 'table')}.csv`);
  }, [artifact]);

  const hasData = artifact.columns.length > 0 && artifact.rows.length > 0;

  return (
    <ArtifactShell
      title={artifact.title}
      icon={<TableIcon size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />}
      meta={`${artifact.rows.length} ${artifact.rows.length === 1 ? 'row' : 'rows'}`}
      exportable={hasData}
      actions={
        hasData ? (
          <Button
            variant="ghost"
            size="xs"
            onClick={exportCsv}
            className="gap-1"
            aria-label={`Export ${artifact.title} as CSV`}
            title="Export CSV"
          >
            <Sheet size={12} strokeWidth={1.5} aria-hidden="true" />
            CSV
          </Button>
        ) : null
      }
    >
      {artifact.columns.length === 0 ? (
        <p className="text-caption-xs text-text-muted">No columns in this table.</p>
      ) : (
        <DataTable<Row>
          rows={artifact.rows}
          columns={columns}
          rowKey={(_row, i) => i}
          maxHeight="320px"
          ariaLabel={artifact.title}
          emptyState={
            <p className="px-6 py-8 text-center text-caption-sm text-text-muted">No rows.</p>
          }
        />
      )}
    </ArtifactShell>
  );
}

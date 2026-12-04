'use client';

/**
 * Platform · Phase 5 Slice 3.5 — DataTable
 *
 * Headless-first table primitive with typed columns, sortable headers,
 * row selection, sticky header, inline row expansion, and optional
 * virtualization via TanStack Virtual when row count exceeds the
 * `virtualizeAt` threshold (default 100).
 *
 * Powers `/runs` (Slice 11) and the candidate-comparison drawer.
 */
import {
  type Key,
  type ReactNode,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import { useVirtualizer } from '@tanstack/react-virtual';
import { ChevronDown, ChevronUp, ChevronsUpDown } from 'lucide-react';
import { cn } from '@/lib/utils';
import { SkeletonListRow } from './Skeleton';

export interface DataTableColumn<TRow> {
  /** Stable column id. */
  id: string;
  /** Header content. */
  header: ReactNode;
  /** Cell renderer. */
  cell: (row: TRow, index: number) => ReactNode;
  /** Sort comparator (omit for non-sortable). Negative if a<b. */
  sortBy?: (a: TRow, b: TRow) => number;
  /** Width — px number or any CSS string. */
  width?: number | string;
  /** Alignment. */
  align?: 'left' | 'center' | 'right';
  /** Optional className applied to <th>/<td>. */
  className?: string;
}

export type DataTableSelection = 'none' | 'single' | 'multi';

export interface DataTableProps<TRow> {
  rows: TRow[];
  columns: DataTableColumn<TRow>[];
  /** Stable row key derivation. */
  rowKey: (row: TRow, index: number) => Key;
  /** Default sort column id. */
  defaultSortId?: string;
  /** Default sort direction. */
  defaultSortDir?: 'asc' | 'desc';
  /** Selection mode. Default 'none'. */
  selection?: DataTableSelection;
  selectedKeys?: Key[];
  onSelectionChange?: (keys: Key[]) => void;
  /** Click handler for a whole row. */
  onRowClick?: (row: TRow) => void;
  /** Renders below a row when its key is in `expandedKeys`. */
  renderExpanded?: (row: TRow) => ReactNode;
  expandedKeys?: Key[];
  /** Optional row actions slot (hover-reveal IconButtons). */
  rowActions?: (row: TRow) => ReactNode;
  /** Loading state — renders 10 SkeletonListRow placeholders. */
  loading?: boolean;
  /** Empty state node. */
  emptyState?: ReactNode;
  /** Error node, shown when truthy. */
  error?: ReactNode;
  /** Row-count threshold above which virtualization kicks in. Default 100. */
  virtualizeAt?: number;
  /** Fixed row height for virtualization. Default 56. */
  rowHeight?: number;
  /** Max height of the scrollable region. Default `auto`. */
  maxHeight?: string;
  className?: string;
  ariaLabel?: string;
}

interface SortState {
  id: string;
  dir: 'asc' | 'desc';
}

export function DataTable<TRow>({
  rows,
  columns,
  rowKey,
  defaultSortId,
  defaultSortDir = 'desc',
  selection = 'none',
  selectedKeys,
  onSelectionChange,
  onRowClick,
  renderExpanded,
  expandedKeys,
  rowActions,
  loading,
  emptyState,
  error,
  virtualizeAt = 100,
  rowHeight = 56,
  maxHeight,
  className,
  ariaLabel,
}: DataTableProps<TRow>) {
  const [sort, setSort] = useState<SortState | null>(
    defaultSortId ? { id: defaultSortId, dir: defaultSortDir } : null,
  );
  const [internalSelection, setInternalSelection] = useState<Key[]>(selectedKeys ?? []);

  useEffect(() => {
    if (selectedKeys) setInternalSelection(selectedKeys);
  }, [selectedKeys]);

  const sortedRows = useMemo(() => {
    if (!sort) return rows;
    const col = columns.find((c) => c.id === sort.id);
    if (!col || !col.sortBy) return rows;
    const sorted = [...rows].sort(col.sortBy);
    return sort.dir === 'asc' ? sorted : sorted.reverse();
  }, [rows, columns, sort]);

  const onHeaderClick = useCallback(
    (col: DataTableColumn<TRow>) => {
      if (!col.sortBy) return;
      setSort((s) => {
        if (!s || s.id !== col.id) return { id: col.id, dir: 'desc' };
        return { id: col.id, dir: s.dir === 'desc' ? 'asc' : 'desc' };
      });
    },
    [],
  );

  const toggleSelection = useCallback(
    (key: Key) => {
      if (selection === 'none') return;
      const next: Key[] =
        selection === 'single'
          ? [key]
          : internalSelection.includes(key)
            ? internalSelection.filter((k) => k !== key)
            : [...internalSelection, key];
      setInternalSelection(next);
      onSelectionChange?.(next);
    },
    [internalSelection, selection, onSelectionChange],
  );

  // Loading state
  if (loading) {
    return (
      <div className={cn('overflow-hidden rounded-lg border border-border-subtle', className)}>
        {Array.from({ length: 8 }, (_, i) => (
          <SkeletonListRow key={i} className="border-b border-border-subtle last:border-b-0" />
        ))}
      </div>
    );
  }

  // Error state
  if (error) {
    return (
      <div
        role="alert"
        className={cn(
          'rounded-lg border border-signal-halt/30 bg-signal-halt-soft/30 p-6 text-center text-body-sm text-signal-halt',
          className,
        )}
      >
        {error}
      </div>
    );
  }

  // Empty state
  if (sortedRows.length === 0) {
    return (
      <div className={cn('rounded-lg border border-dashed border-border-subtle', className)}>
        {emptyState ?? (
          <p className="px-6 py-12 text-center text-body-sm text-text-muted">No rows.</p>
        )}
      </div>
    );
  }

  const shouldVirtualize = sortedRows.length > virtualizeAt;

  return (
    <div
      className={cn(
        'overflow-hidden rounded-lg border border-border-subtle bg-surface-sheet',
        className,
      )}
    >
      {shouldVirtualize ? (
        <VirtualBody
          rows={sortedRows}
          columns={columns}
          rowKey={rowKey}
          rowHeight={rowHeight}
          maxHeight={maxHeight ?? '60vh'}
          sort={sort}
          onHeaderClick={onHeaderClick}
          selection={selection}
          selectedKeys={internalSelection}
          toggleSelection={toggleSelection}
          onRowClick={onRowClick}
          renderExpanded={renderExpanded}
          expandedKeys={expandedKeys ?? []}
          rowActions={rowActions}
          ariaLabel={ariaLabel}
        />
      ) : (
        <StaticBody
          rows={sortedRows}
          columns={columns}
          rowKey={rowKey}
          sort={sort}
          onHeaderClick={onHeaderClick}
          selection={selection}
          selectedKeys={internalSelection}
          toggleSelection={toggleSelection}
          onRowClick={onRowClick}
          renderExpanded={renderExpanded}
          expandedKeys={expandedKeys ?? []}
          rowActions={rowActions}
          maxHeight={maxHeight}
          ariaLabel={ariaLabel}
        />
      )}
    </div>
  );
}

// ── Shared header ────────────────────────────────────────────────────
interface HeaderProps<TRow> {
  columns: DataTableColumn<TRow>[];
  sort: SortState | null;
  onHeaderClick: (col: DataTableColumn<TRow>) => void;
  showSelect: boolean;
  hasActions: boolean;
}

function TableHeader<TRow>({
  columns,
  sort,
  onHeaderClick,
  showSelect,
  hasActions,
}: HeaderProps<TRow>) {
  return (
    <thead className="sticky top-0 z-10 bg-surface-sheet border-b border-border-subtle">
      <tr>
        {showSelect ? <th className="w-10 px-3" /> : null}
        {columns.map((col) => {
          const sortable = !!col.sortBy;
          const active = sort?.id === col.id;
          return (
            <th
              key={col.id}
              scope="col"
              style={{ width: col.width }}
              className={cn(
                'px-3 py-2 text-caption-xs font-medium uppercase tracking-wider text-text-muted',
                col.align === 'right' && 'text-right',
                col.align === 'center' && 'text-center',
                col.align !== 'right' && col.align !== 'center' && 'text-left',
                col.className,
              )}
            >
              {sortable ? (
                <button
                  type="button"
                  onClick={() => onHeaderClick(col)}
                  className="inline-flex items-center gap-1 text-left transition-colors duration-micro hover:text-text-primary focus-visible:outline-none focus-visible:shadow-focus-green rounded-sm"
                >
                  {col.header}
                  {active ? (
                    sort?.dir === 'asc' ? (
                      <ChevronUp size={12} strokeWidth={1.5} />
                    ) : (
                      <ChevronDown size={12} strokeWidth={1.5} />
                    )
                  ) : (
                    <ChevronsUpDown size={12} strokeWidth={1.5} />
                  )}
                </button>
              ) : (
                col.header
              )}
            </th>
          );
        })}
        {hasActions ? <th className="w-12" /> : null}
      </tr>
    </thead>
  );
}

// ── Static body (no virtualization) ──────────────────────────────────
interface BodyProps<TRow> {
  rows: TRow[];
  columns: DataTableColumn<TRow>[];
  rowKey: (row: TRow, i: number) => Key;
  sort: SortState | null;
  onHeaderClick: (col: DataTableColumn<TRow>) => void;
  selection: DataTableSelection;
  selectedKeys: Key[];
  toggleSelection: (k: Key) => void;
  onRowClick?: (row: TRow) => void;
  renderExpanded?: (row: TRow) => ReactNode;
  expandedKeys: Key[];
  rowActions?: (row: TRow) => ReactNode;
  maxHeight?: string;
  ariaLabel?: string;
}

function StaticBody<TRow>(props: BodyProps<TRow>) {
  const {
    rows,
    columns,
    rowKey,
    sort,
    onHeaderClick,
    selection,
    selectedKeys,
    toggleSelection,
    onRowClick,
    renderExpanded,
    expandedKeys,
    rowActions,
    maxHeight,
    ariaLabel,
  } = props;
  const showSelect = selection !== 'none';
  const hasActions = !!rowActions;
  return (
    <div className="overflow-auto" style={{ maxHeight }}>
      <table className="w-full border-collapse text-body-sm" aria-label={ariaLabel}>
        <TableHeader
          columns={columns}
          sort={sort}
          onHeaderClick={onHeaderClick}
          showSelect={showSelect}
          hasActions={hasActions}
        />
        <tbody>
          {rows.map((row, i) => {
            const key = rowKey(row, i);
            const selected = selectedKeys.includes(key);
            const expanded = expandedKeys.includes(key);
            return (
              <Row<TRow>
                key={String(key)}
                row={row}
                index={i}
                columns={columns}
                selected={selected}
                expanded={expanded}
                showSelect={showSelect}
                hasActions={hasActions}
                rowActions={rowActions}
                onSelect={() => toggleSelection(key)}
                onClick={() => onRowClick?.(row)}
                renderExpanded={renderExpanded}
              />
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ── Virtualized body ─────────────────────────────────────────────────
interface VirtualBodyProps<TRow> extends BodyProps<TRow> {
  rowHeight: number;
  maxHeight: string;
}

function VirtualBody<TRow>(props: VirtualBodyProps<TRow>) {
  const {
    rows,
    columns,
    rowKey,
    rowHeight,
    maxHeight,
    sort,
    onHeaderClick,
    selection,
    selectedKeys,
    toggleSelection,
    onRowClick,
    renderExpanded,
    expandedKeys,
    rowActions,
    ariaLabel,
  } = props;

  const parentRef = useRef<HTMLDivElement>(null);
  const showSelect = selection !== 'none';
  const hasActions = !!rowActions;

  const virtualizer = useVirtualizer({
    count: rows.length,
    estimateSize: () => rowHeight,
    getScrollElement: () => parentRef.current,
    overscan: 10,
  });

  return (
    <div ref={parentRef} className="overflow-auto" style={{ maxHeight }}>
      <table
        className="w-full border-collapse text-body-sm"
        aria-label={ariaLabel}
        style={{ height: virtualizer.getTotalSize() }}
      >
        <TableHeader
          columns={columns}
          sort={sort}
          onHeaderClick={onHeaderClick}
          showSelect={showSelect}
          hasActions={hasActions}
        />
        <tbody>
          {virtualizer.getVirtualItems().map((virtualRow) => {
            const row = rows[virtualRow.index];
            const key = rowKey(row, virtualRow.index);
            const selected = selectedKeys.includes(key);
            const expanded = expandedKeys.includes(key);
            return (
              <tr
                key={String(key)}
                style={{
                  position: 'absolute',
                  top: 0,
                  left: 0,
                  width: '100%',
                  transform: `translateY(${virtualRow.start}px)`,
                  height: rowHeight,
                }}
              >
                <RowCells
                  row={row}
                  index={virtualRow.index}
                  columns={columns}
                  selected={selected}
                  expanded={expanded}
                  showSelect={showSelect}
                  hasActions={hasActions}
                  rowActions={rowActions}
                  onSelect={() => toggleSelection(key)}
                  onClick={() => onRowClick?.(row)}
                  renderExpanded={renderExpanded}
                  virtual
                />
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

// ── Row & cells ──────────────────────────────────────────────────────
interface RowProps<TRow> {
  row: TRow;
  index: number;
  columns: DataTableColumn<TRow>[];
  selected: boolean;
  expanded: boolean;
  showSelect: boolean;
  hasActions: boolean;
  rowActions?: (row: TRow) => ReactNode;
  onSelect: () => void;
  onClick: () => void;
  renderExpanded?: (row: TRow) => ReactNode;
}

function Row<TRow>(props: RowProps<TRow>) {
  return (
    <>
      <tr
        onClick={props.onClick}
        className={cn(
          'group cursor-pointer border-b border-border-subtle transition-colors duration-micro hover:bg-stone-100/60',
          props.selected && 'bg-brand-green-50',
        )}
      >
        <RowCells {...props} />
      </tr>
      {props.expanded && props.renderExpanded ? (
        <tr className="border-b border-border-subtle bg-stone-50">
          <td
            colSpan={props.columns.length + (props.showSelect ? 1 : 0) + (props.hasActions ? 1 : 0)}
            className="p-4"
          >
            {props.renderExpanded(props.row)}
          </td>
        </tr>
      ) : null}
    </>
  );
}

function RowCells<TRow>({
  row,
  index,
  columns,
  selected,
  showSelect,
  hasActions,
  rowActions,
  onSelect,
  virtual,
}: RowProps<TRow> & { virtual?: boolean }) {
  const TD = virtual ? 'td' : 'td';
  return (
    <>
      {showSelect ? (
        <TD className="px-3" style={virtual ? { display: 'table-cell' } : undefined}>
          <input
            type="checkbox"
            checked={selected}
            onChange={onSelect}
            onClick={(e) => e.stopPropagation()}
            aria-label={`Select row ${index + 1}`}
            className="h-4 w-4 rounded-sm border-border-strong text-brand-green-500 focus-visible:shadow-focus-green"
          />
        </TD>
      ) : null}
      {columns.map((col) => (
        <TD
          key={col.id}
          style={{ width: col.width }}
          className={cn(
            'px-3 py-3 text-body-sm text-text-primary',
            col.align === 'right' && 'text-right tabular-nums-strict',
            col.align === 'center' && 'text-center',
            col.className,
          )}
        >
          {col.cell(row, index)}
        </TD>
      ))}
      {hasActions ? (
        <TD className="w-12 px-2 text-right opacity-0 transition-opacity duration-micro group-hover:opacity-100">
          {rowActions?.(row)}
        </TD>
      ) : null}
    </>
  );
}

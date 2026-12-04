/**
 * Minimal, dependency-free CSV export (client-side blob download).
 *
 * Mirrors the blob+revokeObjectURL pattern in `exportRunPdf.ts::exportRunJson`,
 * kept generic so any table view (the /swarm Report tab today) can export its
 * rows without pulling in a CSV library.
 */

export interface CsvColumn<T> {
  /** Column header text. */
  header: string;
  /** Extract the cell value for a row (any value → stringified + escaped). */
  value: (row: T) => unknown;
}

function escapeCell(value: unknown): string {
  if (value == null) return '';
  const text = String(value);
  // Quote when the cell contains a comma, quote, or newline (RFC 4180).
  return /[",\n\r]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** Build an RFC-4180 CSV string from rows + typed columns. */
export function toCsv<T>(rows: readonly T[], columns: readonly CsvColumn<T>[]): string {
  const header = columns.map((c) => escapeCell(c.header)).join(',');
  const body = rows
    .map((row) => columns.map((c) => escapeCell(c.value(row))).join(','))
    .join('\r\n');
  return body ? `${header}\r\n${body}` : header;
}

/** Trigger a browser download of `rows` as a CSV file named `filename`. */
export function downloadCsv<T>(
  rows: readonly T[],
  columns: readonly CsvColumn<T>[],
  filename: string,
): void {
  const csv = toCsv(rows, columns);
  // Prepend a UTF-8 BOM so Excel renders non-ASCII (e.g. CountryE/Malay names) correctly.
  const blob = new Blob([`﻿${csv}`], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

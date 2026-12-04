/**
 * Per-artifact export — rasterize a single artifact card to PNG, or place that
 * raster on an A4 PDF page. Heavy deps (`html2canvas`, `jspdf`) are dynamically
 * imported so they never weigh on the Assistant tab's initial load — mirrors the
 * lazy import in `lib/exportRunPdf.ts`.
 */

/** Slugify a title into a safe file stem (lowercase, hyphenated, ascii). */
export function slugifyTitle(title: string, fallback = 'artifact'): string {
  const slug = title
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/[\s_]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '');
  return slug || fallback;
}

/** Trigger a browser download of a Blob under `filename`. */
function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

async function rasterize(node: HTMLElement): Promise<HTMLCanvasElement> {
  const html2canvas = (await import('html2canvas')).default;
  return html2canvas(node, {
    backgroundColor: '#ffffff',
    scale: Math.min(2, typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1),
    useCORS: true,
    logging: false,
  });
}

/** Export a DOM node (an artifact card) as a PNG download. */
export async function exportNodeAsPng(node: HTMLElement, filenameStem: string): Promise<void> {
  const canvas = await rasterize(node);
  const blob = await new Promise<Blob | null>((resolve) =>
    canvas.toBlob((b) => resolve(b), 'image/png'),
  );
  if (!blob) throw new Error('Could not rasterize the artifact');
  downloadBlob(blob, `${filenameStem}.png`);
}

/** Export a DOM node (an artifact card) onto a single fitted A4 PDF page. */
export async function exportNodeAsPdf(node: HTMLElement, filenameStem: string): Promise<void> {
  const [{ jsPDF }, canvas] = await Promise.all([import('jspdf'), rasterize(node)]);
  const img = canvas.toDataURL('image/png');

  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageW = 210;
  const pageH = 297;
  const margin = 12;
  const maxW = pageW - margin * 2;
  const maxH = pageH - margin * 2;

  // Fit the raster within the printable area, preserving aspect ratio.
  const pxToMm = maxW / canvas.width;
  let drawW = maxW;
  let drawH = canvas.height * pxToMm;
  if (drawH > maxH) {
    const scale = maxH / drawH;
    drawH = maxH;
    drawW = maxW * scale;
  }
  const x = (pageW - drawW) / 2;
  doc.addImage(img, 'PNG', x, margin, drawW, drawH);
  doc.save(`${filenameStem}.pdf`);
}

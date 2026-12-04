/**
 * PR4 — Assistant artifact renderers (table / code / image) + export wiring.
 *
 * Covers:
 *   • TableArtifactCard — rows render; numeric columns right-align.
 *   • CodeArtifactCard — copy writes the source to the clipboard.
 *   • ImageArtifactCard — renders an <img> when src is present, nothing without.
 *   • ArtifactShell — PNG/PDF export buttons invoke the (mocked) exporter.
 *
 * The syntax highlighter is dynamically imported (`react-syntax-highlighter`)
 * and skipped in jsdom — the plain monospace fallback carries the source, which
 * is what we assert. html2canvas/jspdf are mocked so export doesn't touch a real
 * canvas.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { TableArtifactCard } from '@/components/swarm/assistant/TableArtifactCard';
import { CodeArtifactCard } from '@/components/swarm/assistant/CodeArtifactCard';
import { ImageArtifactCard } from '@/components/swarm/assistant/ImageArtifactCard';
import type {
  CodeArtifact,
  ImageArtifact,
  TableArtifact,
} from '@/lib/api/assistant';

// Per-artifact export rasterizers — mocked so the buttons are observable
// without a real canvas / jspdf in jsdom.
const exportNodeAsPng = vi.fn().mockResolvedValue(undefined);
const exportNodeAsPdf = vi.fn().mockResolvedValue(undefined);
vi.mock('@/lib/swarm/exportArtifact', () => ({
  exportNodeAsPng: (...a: unknown[]) => exportNodeAsPng(...a),
  exportNodeAsPdf: (...a: unknown[]) => exportNodeAsPdf(...a),
  slugifyTitle: (t: string, f = 'artifact') => t.toLowerCase().replace(/\s+/g, '-') || f,
}));

function renderUi(ui: React.ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

afterEach(() => {
  vi.clearAllMocks();
});

const TABLE: TableArtifact = {
  type: 'table',
  title: 'Top entities',
  columns: [
    { key: 'name', label: 'Entity', align: 'left' },
    { key: 'tpm', label: 'Capacity', align: 'right' },
  ],
  rows: [
    { name: 'PEERJ', tpm: 1200 },
    { name: 'IWK', tpm: 800 },
  ],
};

describe('TableArtifactCard', () => {
  it('renders the title, headers, and all rows', () => {
    renderUi(<TableArtifactCard artifact={TABLE} />);
    expect(screen.getByText('Top entities')).toBeInTheDocument();
    expect(screen.getByText('Entity')).toBeInTheDocument();
    expect(screen.getByText('PEERJ')).toBeInTheDocument();
    expect(screen.getByText('IWK')).toBeInTheDocument();
    expect(screen.getByText('2 rows')).toBeInTheDocument();
  });

  it('right-aligns numeric columns and formats numbers', () => {
    renderUi(<TableArtifactCard artifact={TABLE} />);
    // 1200 → "1,200" via toLocaleString, and its cell carries the right-align class.
    const cell = screen.getByText('1,200');
    expect(cell.className).toContain('text-right');
    expect(cell.className).toContain('tabular-nums-strict');
  });

  it('exposes a CSV export action alongside PNG/PDF', () => {
    renderUi(<TableArtifactCard artifact={TABLE} />);
    expect(screen.getByRole('button', { name: /export top entities as csv/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /export top entities as png/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /export top entities as pdf/i })).toBeInTheDocument();
  });
});

describe('ArtifactShell export (via TableArtifactCard)', () => {
  it('invokes the PNG exporter on click', async () => {
    const user = userEvent.setup();
    renderUi(<TableArtifactCard artifact={TABLE} />);
    await user.click(screen.getByRole('button', { name: /export top entities as png/i }));
    expect(exportNodeAsPng).toHaveBeenCalledTimes(1);
  });

  it('invokes the PDF exporter on click', async () => {
    const user = userEvent.setup();
    renderUi(<TableArtifactCard artifact={TABLE} />);
    await user.click(screen.getByRole('button', { name: /export top entities as pdf/i }));
    expect(exportNodeAsPdf).toHaveBeenCalledTimes(1);
  });
});

const CODE: CodeArtifact = {
  type: 'code',
  title: 'KG query (Cypher)',
  language: 'cypher',
  source: 'MATCH (n:Entity) RETURN n LIMIT 10',
};

describe('CodeArtifactCard', () => {
  it('renders the source (plain fallback) and the language meta', () => {
    renderUi(<CodeArtifactCard artifact={CODE} />);
    expect(screen.getByText('KG query (Cypher)')).toBeInTheDocument();
    expect(screen.getByText(/MATCH \(n:Entity\) RETURN n LIMIT 10/)).toBeInTheDocument();
    expect(screen.getByText('cypher')).toBeInTheDocument();
  });

  it('copies the source to the clipboard', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    const user = userEvent.setup();
    // Define after userEvent.setup() so its own clipboard stub doesn't replace
    // ours; jsdom's navigator.clipboard is a getter-only accessor → redefine.
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText },
    });
    renderUi(<CodeArtifactCard artifact={CODE} />);

    await user.click(screen.getByRole('button', { name: /copy code/i }));
    expect(writeText).toHaveBeenCalledWith('MATCH (n:Entity) RETURN n LIMIT 10');
    expect(await screen.findByText('Copied')).toBeInTheDocument();
  });
});

describe('ImageArtifactCard', () => {
  it('renders an <img> with alt + caption when src is present', () => {
    const img: ImageArtifact = {
      type: 'image',
      title: 'Footprint',
      src: 'https://example.test/footprint.png',
      caption: 'Sentinel-2 footprint',
    };
    renderUi(<ImageArtifactCard artifact={img} />);
    const el = screen.getByRole('img', { name: 'Sentinel-2 footprint' });
    expect(el).toHaveAttribute('src', 'https://example.test/footprint.png');
    expect(screen.getByText('Sentinel-2 footprint')).toBeInTheDocument();
  });

  it('renders nothing when src is absent', () => {
    const img = { type: 'image', title: 'Pending', src: '', caption: '' } as ImageArtifact;
    const { container } = renderUi(<ImageArtifactCard artifact={img} />);
    expect(within(container).queryByRole('img')).toBeNull();
    expect(within(container).queryByText('Pending')).toBeNull();
  });
});

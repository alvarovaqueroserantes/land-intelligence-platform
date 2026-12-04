/**
 * Whole-conversation export.
 *
 * `conversationToMarkdown` is pure (no DOM, no deps) so it is unit-testable: it
 * assembles the rendered thread — user/assistant turns, the tool-step timeline,
 * artifact titles, and citations — into a portable Markdown document. The PDF
 * exporter renders that same assembly as flowing text via `jspdf` (lazy import),
 * so a long thread paginates instead of being clipped to a screenshot.
 */
import type { AssistantArtifact } from '@/lib/api/assistant';

/** The minimal turn shape the assembler needs (a subset of the thread item). */
export interface ConversationExportToolStep {
  tool: string;
  input: Record<string, unknown>;
  summary: string | null;
  agent: string | null;
}

export interface ConversationExportCitation {
  type: 'entity' | 'passage';
  id: string;
  label: string;
}

export interface ConversationExportMessage {
  role: 'user' | 'assistant';
  content: string;
  toolSteps: ConversationExportToolStep[];
  artifacts: AssistantArtifact[];
  citations: ConversationExportCitation[];
}

export interface ConversationExportInput {
  title: string;
  messages: ConversationExportMessage[];
  /** When the export was produced (defaults to now at render time). */
  generatedAt?: Date;
}

/** Compact a tool step into `tool(arg=val, …)` for the timeline summary line. */
function formatToolStep(step: ConversationExportToolStep): string {
  const args = Object.entries(step.input)
    .filter(([, v]) => v != null && v !== '')
    .map(([k, v]) => `${k}=${typeof v === 'object' ? JSON.stringify(v) : String(v)}`)
    .join(', ');
  const head = `${step.tool}(${args})`;
  const agent = step.agent ? ` [${step.agent}]` : '';
  const summary = step.summary ? ` — ${step.summary}` : '';
  return `${head}${agent}${summary}`;
}

/** One-line human label for an artifact (type + title) for the manifest. */
function formatArtifactLine(artifact: AssistantArtifact): string {
  const title = artifact.title || artifact.type;
  return `${artifact.type} — ${title}`;
}

/** Assemble the rendered conversation into a portable Markdown document. */
export function conversationToMarkdown(input: ConversationExportInput): string {
  const generatedAt = input.generatedAt ?? new Date();
  const lines: string[] = [];

  lines.push(`# ${input.title || 'Assistant conversation'}`);
  lines.push('');
  lines.push(
    `_Exported ${generatedAt.toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })} · Platform LandIntel_`,
  );
  lines.push('');

  input.messages.forEach((message, i) => {
    const heading = message.role === 'user' ? 'You' : 'Assistant';
    lines.push(`## ${i + 1}. ${heading}`);
    lines.push('');

    if (message.role === 'assistant' && message.toolSteps.length > 0) {
      lines.push('**Tool steps**');
      lines.push('');
      for (const step of message.toolSteps) {
        lines.push(`- \`${formatToolStep(step)}\``);
      }
      lines.push('');
    }

    if (message.role === 'assistant' && message.artifacts.length > 0) {
      lines.push('**Artifacts**');
      lines.push('');
      for (const artifact of message.artifacts) {
        lines.push(`- ${formatArtifactLine(artifact)}`);
      }
      lines.push('');
    }

    if (message.content.trim()) {
      lines.push(message.content.trim());
      lines.push('');
    }

    if (message.role === 'assistant' && message.citations.length > 0) {
      const sources = message.citations
        .map((c) => `${c.label}${c.type === 'entity' ? ` (${c.id})` : ''}`)
        .join(', ');
      lines.push(`**Sources:** ${sources}`);
      lines.push('');
    }
  });

  // Collapse 3+ blank lines and trim trailing whitespace.
  return `${lines.join('\n').replace(/\n{3,}/g, '\n\n').trimEnd()}\n`;
}

/** Trigger a browser download of `content` as a UTF-8 file. */
function downloadText(content: string, filename: string, mime: string): void {
  const blob = new Blob([content], { type: `${mime};charset=utf-8;` });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

/** Default file stem from the conversation title (kept ascii-safe). */
function fileStem(title: string): string {
  const slug = (title || 'conversation')
    .toLowerCase()
    .normalize('NFKD')
    .replace(/[^\w\s-]/g, '')
    .trim()
    .replace(/[\s_]+/g, '-')
    .replace(/-+/g, '-')
    .replace(/^-|-$/g, '');
  return `assistant-${slug || 'conversation'}`;
}

/** Export the conversation as a `.md` download (uses the pure assembler). */
export function exportConversationMarkdown(input: ConversationExportInput): void {
  downloadText(conversationToMarkdown(input), `${fileStem(input.title)}.md`, 'text/markdown');
}

/** Export the conversation as a paginated text PDF (lazy `jspdf`). */
export async function exportConversationPdf(input: ConversationExportInput): Promise<void> {
  const { jsPDF } = await import('jspdf');
  const generatedAt = input.generatedAt ?? new Date();

  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const W = 210;
  const MARGIN = 16;
  const BOTTOM = 282;
  let y = MARGIN;

  const ensureSpace = (needed = 6) => {
    if (y + needed > BOTTOM) {
      doc.addPage();
      y = MARGIN;
    }
  };

  const block = (
    text: string,
    size: number,
    bold: boolean,
    color: [number, number, number],
    indent = 0,
  ) => {
    doc.setFontSize(size);
    doc.setFont('helvetica', bold ? 'bold' : 'normal');
    doc.setTextColor(...color);
    const wrapped = doc.splitTextToSize(text, W - MARGIN * 2 - indent) as string[];
    const lineH = size * 0.45 + 1.6;
    for (const l of wrapped) {
      ensureSpace(lineH);
      doc.text(l, MARGIN + indent, y);
      y += lineH;
    }
  };

  // Header
  block(input.title || 'Assistant conversation', 17, true, [74, 124, 42]);
  block(
    `Exported ${generatedAt.toLocaleString('en-GB', { dateStyle: 'medium', timeStyle: 'short' })} · Platform LandIntel`,
    8,
    false,
    [148, 163, 184],
  );
  y += 3;

  input.messages.forEach((message, i) => {
    ensureSpace(10);
    const heading = message.role === 'user' ? 'You' : 'Assistant';
    block(`${i + 1}. ${heading}`, 12, true, [15, 23, 42]);

    if (message.role === 'assistant' && message.toolSteps.length > 0) {
      block('Tool steps', 9, true, [100, 116, 139]);
      for (const step of message.toolSteps) {
        block(`• ${formatToolStep(step)}`, 8, false, [100, 116, 139], 3);
      }
      y += 1;
    }

    if (message.role === 'assistant' && message.artifacts.length > 0) {
      block('Artifacts', 9, true, [100, 116, 139]);
      for (const artifact of message.artifacts) {
        block(`• ${formatArtifactLine(artifact)}`, 8, false, [100, 116, 139], 3);
      }
      y += 1;
    }

    if (message.content.trim()) {
      block(message.content.trim(), 10, false, [51, 65, 85]);
    }

    if (message.role === 'assistant' && message.citations.length > 0) {
      const sources = message.citations
        .map((c) => `${c.label}${c.type === 'entity' ? ` (${c.id})` : ''}`)
        .join(', ');
      block(`Sources: ${sources}`, 8, false, [120, 113, 108]);
    }
    y += 4;
  });

  // Footer
  const pageCount = doc.getNumberOfPages();
  for (let p = 1; p <= pageCount; p += 1) {
    doc.setPage(p);
    doc.setFontSize(7);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(148, 163, 184);
    doc.text(`Platform LandIntel · Confidential · Page ${p} of ${pageCount}`, MARGIN, 292);
  }

  doc.save(`${fileStem(input.title)}.pdf`);
}

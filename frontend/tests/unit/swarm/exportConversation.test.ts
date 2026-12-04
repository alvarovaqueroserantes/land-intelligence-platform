/**
 * PR4 — whole-conversation Markdown assembly.
 *
 * `conversationToMarkdown` is the pure core behind the chat-header export. It
 * must assemble user/assistant turns, the tool-step timeline, artifact titles,
 * and citations into a portable document — deterministically (a fixed date), so
 * the export is unit-testable without touching jspdf or the DOM.
 */
import { describe, expect, it } from 'vitest';
import {
  conversationToMarkdown,
  type ConversationExportInput,
} from '@/lib/swarm/exportConversation';
import type { AssistantArtifact } from '@/lib/api/assistant';

const FIXED = new Date('2026-06-18T09:30:00Z');

const chart: AssistantArtifact = {
  type: 'chart',
  chartKind: 'bar',
  title: 'KG by country',
  series: [{ label: 'MY', value: 12 }],
};
const table: AssistantArtifact = {
  type: 'table',
  title: 'Top entities',
  columns: [{ key: 'name', label: 'Entity', align: 'left' }],
  rows: [{ name: 'PEERJ' }],
};

const SAMPLE: ConversationExportInput = {
  title: 'CountryA poultry',
  generatedAt: FIXED,
  messages: [
    {
      role: 'user',
      content: 'How many entities in CountryA?',
      toolSteps: [],
      artifacts: [],
      citations: [],
    },
    {
      role: 'assistant',
      content: 'CountryA has **12** known entities.',
      toolSteps: [
        { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12 entities', agent: 'kg_analyst' },
      ],
      artifacts: [chart, table],
      citations: [
        { type: 'entity', id: 'e1', label: 'PEERJ' },
        { type: 'passage', id: 'p1', label: 'KB §3' },
      ],
    },
  ],
};

describe('conversationToMarkdown', () => {
  const md = conversationToMarkdown(SAMPLE);

  it('renders the title and an export timestamp header', () => {
    expect(md).toMatch(/^# CountryA poultry\n/);
    expect(md).toContain('Platform LandIntel');
  });

  it('labels turns by role with an ordinal', () => {
    expect(md).toContain('## 1. You');
    expect(md).toContain('## 2. Assistant');
  });

  it('includes the user and assistant message bodies', () => {
    expect(md).toContain('How many entities in CountryA?');
    expect(md).toContain('CountryA has **12** known entities.');
  });

  it('summarizes the tool-step timeline with args, agent, and summary', () => {
    expect(md).toContain('**Tool steps**');
    expect(md).toContain('`kg_search(country=MY) [kg_analyst] — found 12 entities`');
  });

  it('lists artifact titles by type', () => {
    expect(md).toContain('**Artifacts**');
    expect(md).toContain('chart — KG by country');
    expect(md).toContain('table — Top entities');
  });

  it('renders citations, qualifying entities with their id', () => {
    expect(md).toContain('**Sources:** PEERJ (e1), KB §3');
  });

  it('does not emit empty tool-step / artifact / source sections for a plain turn', () => {
    const plain = conversationToMarkdown({
      title: 'x',
      generatedAt: FIXED,
      messages: [
        { role: 'assistant', content: 'Just text.', toolSteps: [], artifacts: [], citations: [] },
      ],
    });
    expect(plain).not.toContain('**Tool steps**');
    expect(plain).not.toContain('**Artifacts**');
    expect(plain).not.toContain('**Sources:**');
    expect(plain).toContain('Just text.');
  });

  it('falls back to a default title and never throws on an empty thread', () => {
    const empty = conversationToMarkdown({ title: '', generatedAt: FIXED, messages: [] });
    expect(empty).toMatch(/^# Assistant conversation\n/);
  });

  it('collapses runaway blank lines', () => {
    expect(md).not.toMatch(/\n{3,}/);
  });
});

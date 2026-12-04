/**
 * PR5 — Assistant SSE parser.
 *
 * The parser is the load-bearing link between the BFF passthrough and the chat
 * hook: it turns raw `data: {json}\n\n` frames into typed events and must (a)
 * narrow every event type in the union, (b) ignore malformed / non-data lines
 * without throwing, and (c) reassemble frames that are split across reads.
 */
import { describe, expect, it } from 'vitest';
import {
  createAssistantSSEParser,
  narrowArtifact,
  parseAssistantSSELine,
  prettyModelId,
  type AssistantArtifact,
} from '@/lib/api/assistant';

function dataLine(obj: unknown): string {
  return `data: ${JSON.stringify(obj)}`;
}

describe('parseAssistantSSELine', () => {
  it('parses a thought event', () => {
    const e = parseAssistantSSELine(dataLine({ type: 'thought', text: 'considering KG' }));
    expect(e).toEqual({ type: 'thought', text: 'considering KG' });
  });

  it('parses a tool_call with input args', () => {
    const e = parseAssistantSSELine(
      dataLine({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
    );
    expect(e).toEqual({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } });
  });

  it('parses a tool_result summary', () => {
    const e = parseAssistantSSELine(
      dataLine({ type: 'tool_result', tool: 'kg_search', summary: 'found 12 entities' }),
    );
    expect(e).toEqual({ type: 'tool_result', tool: 'kg_search', summary: 'found 12 entities' });
  });

  it('carries the native tool-use id on call + result when present', () => {
    const call = parseAssistantSSELine(
      dataLine({ type: 'tool_call', tool: 'kg_search', input: {}, id: 'tc-1' }),
    );
    expect(call).toEqual({ type: 'tool_call', tool: 'kg_search', input: {}, id: 'tc-1' });
    const result = parseAssistantSSELine(
      dataLine({ type: 'tool_result', tool: 'kg_search', summary: 'ok', id: 'tc-1' }),
    );
    expect(result).toEqual({ type: 'tool_result', tool: 'kg_search', summary: 'ok', id: 'tc-1' });
  });

  it('parses a chart artifact', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'artifact',
        artifact: {
          type: 'chart',
          chartKind: 'bar',
          title: 'KG by country',
          series: [{ label: 'MY', value: 12 }],
        },
      }),
    );
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') {
      expect(e.artifact.type).toBe('chart');
      const chart = e.artifact as Extract<AssistantArtifact, { type: 'chart' }>;
      expect(chart.series).toEqual([{ label: 'MY', value: 12 }]);
    }
  });

  it('parses a graph artifact', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'artifact',
        artifact: {
          type: 'graph',
          title: 'Competition',
          nodes: [{ id: 'a' }],
          links: [],
          truncated: false,
        },
      }),
    );
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') expect(e.artifact.type).toBe('graph');
  });

  it('parses a report artifact', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'artifact',
        artifact: {
          type: 'report',
          title: 'Memo',
          sections: [{ heading: 'Summary', body: 'text' }],
        },
      }),
    );
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') {
      const report = e.artifact as Extract<AssistantArtifact, { type: 'report' }>;
      expect(report.sections[0].heading).toBe('Summary');
    }
  });

  it('parses a token event', () => {
    expect(parseAssistantSSELine(dataLine({ type: 'token', text: 'Hello' }))).toEqual({
      type: 'token',
      text: 'Hello',
    });
  });

  it('parses a citations event and defaults the label to the id', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'citations',
        citations: [
          { type: 'entity', id: 'e1', label: 'PEERJ' },
          { type: 'passage', id: 'p1' },
        ],
      }),
    );
    expect(e).toEqual({
      type: 'citations',
      citations: [
        { type: 'entity', id: 'e1', label: 'PEERJ' },
        { type: 'passage', id: 'p1', label: 'p1' },
      ],
    });
  });

  it('parses done and error events', () => {
    expect(parseAssistantSSELine(dataLine({ type: 'done' }))).toEqual({ type: 'done' });
    expect(parseAssistantSSELine(dataLine({ type: 'error', message: 'boom' }))).toEqual({
      type: 'error',
      message: 'boom',
    });
  });

  it('returns null for malformed JSON, blank, comment, and non-data lines', () => {
    expect(parseAssistantSSELine('data: {not json')).toBeNull();
    expect(parseAssistantSSELine('')).toBeNull();
    expect(parseAssistantSSELine(': keep-alive comment')).toBeNull();
    expect(parseAssistantSSELine('event: token')).toBeNull();
    expect(parseAssistantSSELine('data: [DONE]')).toBeNull();
  });

  it('returns null for an unknown event type', () => {
    expect(parseAssistantSSELine(dataLine({ type: 'mystery', text: 'x' }))).toBeNull();
  });

  it('parses a code artifact (typed)', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'artifact',
        artifact: { type: 'code', title: 'Q', language: 'cypher', source: 'MATCH (n) RETURN n' },
      }),
    );
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') {
      expect(e.artifact.type).toBe('code');
      const code = e.artifact as Extract<AssistantArtifact, { type: 'code' }>;
      expect(code.source).toBe('MATCH (n) RETURN n');
    }
  });

  it('carries a src-less image as an UnknownArtifact passthrough (forward-ready)', () => {
    const e = parseAssistantSSELine(
      dataLine({ type: 'artifact', artifact: { type: 'image', title: 'Pending' } }),
    );
    // Not a typed artifact yet (no src) — kept as a passthrough so it isn't lost.
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') {
      expect(e.artifact.type).toBe('image');
      expect('raw' in e.artifact).toBe(true);
    }
  });
});

describe('narrowArtifact', () => {
  it('coerces a chart kind and drops series points without labels', () => {
    const a = narrowArtifact({
      type: 'chart',
      chartKind: 'pie', // unknown → falls back to bar
      title: 'x',
      series: [{ label: 'A', value: 3 }, { value: 9 }, { label: 'B', value: 'oops' }],
    });
    expect(a?.type).toBe('chart');
    if (a?.type === 'chart') {
      expect(a.chartKind).toBe('bar');
      expect(a.series).toEqual([
        { label: 'A', value: 3 },
        { label: 'B', value: 0 }, // non-finite value coerced to 0
      ]);
    }
  });

  it('returns null for a non-artifact / unknown artifact type', () => {
    expect(narrowArtifact(null)).toBeNull();
    expect(narrowArtifact({ type: 'nope' })).toBeNull();
  });
});

describe('narrowArtifact — map', () => {
  it('coerces string coords, drops malformed/out-of-range points', () => {
    const a = narrowArtifact({
      type: 'map',
      title: 'Sites',
      points: [
        { lat: 3.1, lon: 101.6, label: 'CITYA', assetClass: 'industrial_land', country: 'MY' },
        { lat: '4.2', lon: '100.3', label: 'CityC' }, // string coords → coerced
        { lat: 'nope', lon: 5, label: 'bad' }, // non-numeric lat → dropped
        { lon: 5, label: 'missing-lat' }, // missing lat → dropped
        { lat: 200, lon: 5, label: 'out-of-range' }, // lat > 90 → dropped
        'not-an-object',
      ],
    });
    expect(a?.type).toBe('map');
    if (a?.type === 'map') {
      expect(a.points).toEqual([
        { lat: 3.1, lon: 101.6, label: 'CITYA', assetClass: 'industrial_land', country: 'MY' },
        { lat: 4.2, lon: 100.3, label: 'CityC', assetClass: null, country: null },
      ]);
    }
  });

  it('defaults the title and returns an empty points array for a bad payload', () => {
    const a = narrowArtifact({ type: 'map', points: 'nope' });
    expect(a).toEqual({ type: 'map', title: 'Map', points: [] });
  });
});

describe('narrowArtifact — table', () => {
  it('keeps typed columns (right-align coerced), drops keyless columns and non-object rows', () => {
    const a = narrowArtifact({
      type: 'table',
      title: 'Top entities',
      columns: [
        { key: 'name', label: 'Entity', align: 'left' },
        { key: 'tpm', label: 'Capacity', align: 'right' },
        { label: 'no-key' }, // dropped (no key)
        { key: 'note' }, // label defaults to key; align defaults left
      ],
      rows: [{ name: 'PEERJ', tpm: 1200 }, 'not-an-object', { name: 'IWK', tpm: 800 }],
    });
    expect(a?.type).toBe('table');
    if (a?.type === 'table') {
      expect(a.columns).toEqual([
        { key: 'name', label: 'Entity', align: 'left' },
        { key: 'tpm', label: 'Capacity', align: 'right' },
        { key: 'note', label: 'note', align: 'left' },
      ]);
      expect(a.rows).toEqual([{ name: 'PEERJ', tpm: 1200 }, { name: 'IWK', tpm: 800 }]);
    }
  });
});

describe('narrowArtifact — code', () => {
  it('keeps source + language and defaults a missing language to text', () => {
    const a = narrowArtifact({
      type: 'code',
      title: 'KG query',
      language: 'cypher',
      source: 'MATCH (n) RETURN n',
    });
    expect(a).toEqual({
      type: 'code',
      title: 'KG query',
      language: 'cypher',
      source: 'MATCH (n) RETURN n',
    });

    const b = narrowArtifact({ type: 'code', source: 'print(1)' });
    expect(b).toEqual({ type: 'code', title: 'Code', language: 'text', source: 'print(1)' });
  });
});

describe('narrowArtifact — image', () => {
  it('keeps src + caption when present', () => {
    const a = narrowArtifact({
      type: 'image',
      title: 'Footprint',
      src: 'https://x/y.png',
      caption: 'Sentinel-2',
    });
    expect(a).toEqual({
      type: 'image',
      title: 'Footprint',
      src: 'https://x/y.png',
      caption: 'Sentinel-2',
    });
  });

  it('returns null when src is absent (forward-ready: render nothing)', () => {
    expect(narrowArtifact({ type: 'image', title: 'Pending', caption: 'soon' })).toBeNull();
  });
});

describe('createAssistantSSEParser', () => {
  it('reassembles a frame split across two chunks', () => {
    const parser = createAssistantSSEParser();
    const first = parser.push('data: {"type":"tok');
    expect(first).toEqual([]); // incomplete — buffered
    const second = parser.push('en","text":"Hi"}\n\n');
    expect(second).toEqual([{ type: 'token', text: 'Hi' }]);
  });

  it('yields multiple events from one multi-frame chunk', () => {
    const parser = createAssistantSSEParser();
    const chunk =
      `${dataLine({ type: 'tool_call', tool: 'kg_stats', input: {} })}\n\n` +
      `${dataLine({ type: 'token', text: 'A' })}\n\n` +
      `${dataLine({ type: 'token', text: 'B' })}\n\n`;
    const events = parser.push(chunk);
    expect(events).toHaveLength(3);
    expect(events[0]).toMatchObject({ type: 'tool_call', tool: 'kg_stats' });
    expect(events[2]).toEqual({ type: 'token', text: 'B' });
  });

  it('drains a final unterminated frame on flush', () => {
    const parser = createAssistantSSEParser();
    expect(parser.push(dataLine({ type: 'done' }))).toEqual([]); // no trailing \n\n
    expect(parser.flush()).toEqual([{ type: 'done' }]);
  });
});

describe('parseAssistantSSELine — hierarchical swarm orchestration', () => {
  it('parses a plan event with its workflows + steps', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'plan',
        strategy: 'Decompose CountryA across the graph + market workflows.',
        workflows: [
          { workflow: 'graph', label: 'Graph', rationale: 'Owns the cross-run graph.' },
          { workflow: 'market', label: 'Market', rationale: '' },
        ],
        steps: [
          {
            id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
            objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
          },
          {
            id: 's2', workflow: 'market', agent: 'market_desk', label: 'Market Desk',
            objective: 'Size the basin', complexity: 'high', model: 'claude-fable-5',
          },
        ],
      }),
    );
    expect(e?.type).toBe('plan');
    if (e?.type === 'plan') {
      expect(e.strategy).toMatch(/Decompose CountryA/);
      expect(e.workflows).toHaveLength(2);
      expect(e.steps).toHaveLength(2);
      expect(e.steps[0]).toEqual({
        id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
      });
      // Unknown complexity → normal.
      expect(e.steps[1].complexity).toBe('high');
    }
  });

  it('drops a plan with no usable steps (renders as a non-swarm turn)', () => {
    expect(
      parseAssistantSSELine(dataLine({ type: 'plan', strategy: 'x', workflows: [], steps: [] })),
    ).toBeNull();
    // Steps without an id or agent are not actionable → empty → dropped.
    expect(
      parseAssistantSSELine(
        dataLine({ type: 'plan', strategy: 'x', steps: [{ workflow: 'graph', label: 'No id' }] }),
      ),
    ).toBeNull();
  });

  it('coerces an unknown step complexity to normal + defaults the step label', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'plan',
        strategy: 's',
        steps: [{ id: 's1', workflow: 'graph', agent: 'kg_analyst', complexity: 'galaxy' }],
      }),
    );
    expect(e?.type).toBe('plan');
    if (e?.type === 'plan') {
      expect(e.steps[0].complexity).toBe('normal');
      expect(e.steps[0].label).toBe('kg_analyst');
    }
  });

  it('parses workflow_start / workflow_end boundaries', () => {
    expect(
      parseAssistantSSELine(dataLine({ type: 'workflow_start', workflow: 'graph', label: 'Graph' })),
    ).toEqual({ type: 'workflow_start', workflow: 'graph', label: 'Graph' });
    expect(parseAssistantSSELine(dataLine({ type: 'workflow_end', workflow: 'graph' }))).toEqual({
      type: 'workflow_end',
      workflow: 'graph',
    });
    // Missing label defaults to the workflow id; a missing id drops the frame.
    expect(parseAssistantSSELine(dataLine({ type: 'workflow_start', workflow: 'm' }))).toEqual({
      type: 'workflow_start',
      workflow: 'm',
      label: 'm',
    });
    expect(parseAssistantSSELine(dataLine({ type: 'workflow_start' }))).toBeNull();
  });

  it('parses a step_start with its human model label + complexity', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'high', model: 'DeepSeek (deepseek-v4-pro)',
      }),
    );
    expect(e).toEqual({
      type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
      objective: 'Pull MY entities', complexity: 'high', model: 'DeepSeek (deepseek-v4-pro)',
    });
    // Missing id or agent → dropped.
    expect(parseAssistantSSELine(dataLine({ type: 'step_start', workflow: 'graph' }))).toBeNull();
  });

  it('parses a step_result + narrows its artifacts (drops the unusable)', () => {
    const e = parseAssistantSSELine(
      dataLine({
        type: 'step_result',
        id: 's1',
        summary: 'Found 12 MY entities.',
        artifacts: [
          { type: 'chart', chartKind: 'bar', title: 'By state', series: [{ label: 'Region A', value: 5 }] },
          { not: 'an artifact' },
        ],
      }),
    );
    expect(e?.type).toBe('step_result');
    if (e?.type === 'step_result') {
      expect(e.summary).toBe('Found 12 MY entities.');
      expect(e.artifacts).toHaveLength(1);
      expect(e.artifacts[0].type).toBe('chart');
    }
    // Missing id → dropped.
    expect(parseAssistantSSELine(dataLine({ type: 'step_result', summary: 'x' }))).toBeNull();
  });

  it('caps a runaway plan to 16 workflows and 64 steps', () => {
    const workflows = Array.from({ length: 30 }, (_, i) => ({ workflow: `w${i}`, label: `W${i}` }));
    const steps = Array.from({ length: 100 }, (_, i) => ({
      id: `s${i}`, workflow: 'w0', agent: `a${i}`, label: `A${i}`,
      objective: 'o', complexity: 'normal', model: 'm',
    }));
    const e = parseAssistantSSELine(dataLine({ type: 'plan', strategy: 's', workflows, steps }));
    expect(e?.type).toBe('plan');
    if (e?.type === 'plan') {
      expect(e.workflows).toHaveLength(16);
      expect(e.steps).toHaveLength(64);
    }
  });

  it('still parses legacy subagent boundaries (back-compat)', () => {
    expect(
      parseAssistantSSELine(
        dataLine({ type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' }),
      ),
    ).toEqual({ type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' });
    expect(parseAssistantSSELine(dataLine({ type: 'subagent_end' }))).toBeNull();
  });
});

describe('prettyModelId', () => {
  it('pretty-prints the known swarm-tier model ids', () => {
    expect(prettyModelId('claude-opus-4-8')).toBe('Claude Opus 4.8');
    expect(prettyModelId('claude-fable-5')).toBe('Claude Fable 5');
    expect(prettyModelId('deepseek-v4-pro')).toBe('DeepSeek V4 Pro');
    expect(prettyModelId('deepseek-v4-flash')).toBe('DeepSeek V4 Flash');
  });

  it('is case-insensitive for known ids', () => {
    expect(prettyModelId('DeepSeek-V4-Pro')).toBe('DeepSeek V4 Pro');
  });

  it('title-cases an unknown id and uppercases version-like parts', () => {
    // Only version-like parts (leading digit, optional `v`) are uppercased;
    // word parts are title-cased.
    expect(prettyModelId('mistral-v3-large')).toBe('Mistral V3 Large');
    expect(prettyModelId('some_new_model')).toBe('Some New Model');
  });

  it('returns an empty string for a blank id', () => {
    expect(prettyModelId('')).toBe('');
    expect(prettyModelId('   ')).toBe('');
  });
});

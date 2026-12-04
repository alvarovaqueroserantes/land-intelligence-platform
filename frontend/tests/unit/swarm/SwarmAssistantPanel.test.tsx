/**
 * PR5 — SwarmAssistantPanel render + streaming integration.
 *
 * Verifies the empty-state suggested prompts, and that a mocked SSE stream
 * (tool_call → tool_result → artifact → tokens → citations → done) renders a
 * tool-step chip, an artifact card, the streamed answer text, and a citation
 * chip. The streamed body is a real `ReadableStream` so the hook's
 * `TextDecoder` + SSE-parser path is exercised end-to-end with a mocked fetch.
 *
 * `react-force-graph-2d` (canvas/WebGL) is mocked so the graph artifact renders
 * in jsdom without a real canvas.
 */
import type { ReactElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { NuqsTestingAdapter } from 'nuqs/adapters/testing';
import { SwarmAssistantPanel } from '@/components/swarm/SwarmAssistantPanel';

// Mock the force-graph lib (reads window/canvas). The dynamic import resolves
// to this stub's default export.
vi.mock('react-force-graph-2d', () => ({
  default: () => <div data-testid="force-graph" />,
}));

// The panel's busy-state Stop button is an IconButton with a tooltip (Radix
// TooltipProvider), and its conversation sidebar reads/writes `?c=` URL state
// (nuqs) — both are mounted globally by AppProviders in-app.
function renderPanel(ui: ReactElement) {
  return render(
    <NuqsTestingAdapter>
      <TooltipProvider>{ui}</TooltipProvider>
    </NuqsTestingAdapter>,
  );
}

function sseFrame(obj: unknown): string {
  return `data: ${JSON.stringify(obj)}\n\n`;
}

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** A fetch Response whose body streams the given SSE frames in order. */
function streamingResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) controller.enqueue(encoder.encode(frame));
      controller.close();
    },
  });
  return new Response(body, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });
}

/**
 * URL-aware fetch mock: the sidebar lists conversations on mount; the chat
 * composer streams a turn. Route by path so both coexist. The chat handler is
 * supplied per-test.
 */
function mockFetch(chatHandler: () => Response) {
  return vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
    const url = typeof input === 'string' ? input : (input as Request).url ?? String(input);
    if (url.startsWith('/api/assistant-conversations')) {
      return Promise.resolve(jsonResponse({ conversations: [] }));
    }
    return Promise.resolve(chatHandler());
  });
}

const TURN_FRAMES = [
  sseFrame({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
  sseFrame({ type: 'tool_result', tool: 'kg_search', summary: 'found 12 entities in MY' }),
  sseFrame({
    type: 'artifact',
    artifact: {
      type: 'chart',
      chartKind: 'bar',
      title: 'KG entities by country',
      series: [{ label: 'MY', value: 12 }],
    },
  }),
  sseFrame({ type: 'token', text: 'CountryA has ' }),
  sseFrame({ type: 'token', text: '12 known entities.' }),
  sseFrame({
    type: 'citations',
    citations: [{ type: 'entity', id: 'e1', label: 'PEERJ' }],
  }),
  sseFrame({ type: 'done' }),
];

type FetchSpy = ReturnType<typeof mockFetch>;

/** Find the `/api/assistant-chat` POST call (the sidebar also calls fetch). */
function chatCall(spy: FetchSpy): [string, RequestInit] | undefined {
  const call = spy.mock.calls.find((c) => c[0] === '/api/assistant-chat');
  return call ? [call[0] as string, call[1] as RequestInit] : undefined;
}

describe('SwarmAssistantPanel', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('shows suggested prompts on an empty thread', () => {
    mockFetch(() => streamingResponse([sseFrame({ type: 'done' })]));
    renderPanel(<SwarmAssistantPanel />);
    expect(
      screen.getByText('Which regions have the most catalyst-anchored vacant land?'),
    ).toBeInTheDocument();
    expect(screen.getByText('Show the owner network for the top parcels')).toBeInTheDocument();
    // Provider toggle is present and defaults to Auto selected.
    expect(screen.getByRole('group', { name: /model provider/i })).toBeInTheDocument();
  });

  it('streams a turn: tool step + artifact + answer + citation', async () => {
    const fetchSpy = mockFetch(() => streamingResponse(TURN_FRAMES));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);

    const composer = screen.getByLabelText(/ask the assistant/i);
    await user.type(composer, 'How many entities in CountryA?{Enter}');

    // The user turn renders immediately.
    expect(screen.getByText('How many entities in CountryA?')).toBeInTheDocument();

    // BFF route was hit with the running messages.
    await waitFor(() => expect(chatCall(fetchSpy)).toBeDefined());
    const [url, init] = chatCall(fetchSpy)!;
    expect(url).toBe('/api/assistant-chat');
    const sent = JSON.parse((init as RequestInit).body as string);
    expect(sent.messages.at(-1)).toEqual({
      role: 'user',
      content: 'How many entities in CountryA?',
    });

    // Tool-step chip (label + the kg_search tool name).
    await waitFor(() => expect(screen.getByText(/kg_search/)).toBeInTheDocument());

    // Artifact card title (chart).
    await waitFor(() =>
      expect(screen.getByText('KG entities by country')).toBeInTheDocument(),
    );

    // Streamed markdown answer.
    await waitFor(() =>
      expect(screen.getByText(/CountryA has 12 known entities\./)).toBeInTheDocument(),
    );

    // Citation chip (entity → deep-link button).
    await waitFor(() => expect(screen.getByText('PEERJ')).toBeInTheDocument());
  });

  it('deep-links an entity citation to the Graph tab', async () => {
    mockFetch(() => streamingResponse(TURN_FRAMES));
    const onOpenGraph = vi.fn();
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel onOpenGraph={onOpenGraph} />);
    await user.type(
      screen.getByLabelText(/ask the assistant/i),
      'Summarize CountryA{Enter}',
    );

    const citation = await screen.findByText('PEERJ');
    await user.click(citation);
    expect(onOpenGraph).toHaveBeenCalledTimes(1);
  });

  it('sends a suggested prompt when its chip is clicked', async () => {
    const fetchSpy = mockFetch(() => streamingResponse([sseFrame({ type: 'done' })]));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    await user.click(screen.getByText('Show the owner network for the top parcels'));

    await waitFor(() => expect(chatCall(fetchSpy)).toBeDefined());
    const sent = JSON.parse((chatCall(fetchSpy)![1] as RequestInit).body as string);
    expect(sent.messages.at(-1).content).toBe('Show the owner network for the top parcels');
    // The user turn appears in the thread (no longer the empty state).
    const thread = screen.getByText('Show the owner network for the top parcels');
    expect(thread).toBeInTheDocument();
  });

  it('renders the live swarm tree (planner → workflows → steps → tools + result) on a plan turn', async () => {
    const SWARM_FRAMES = [
      sseFrame({
        type: 'plan',
        strategy: 'Split across the graph and the market workflows.',
        workflows: [
          { workflow: 'graph', label: 'Graph', rationale: 'Owns the cross-run graph.' },
          { workflow: 'market', label: 'Market', rationale: 'Owns market intel.' },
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
      sseFrame({ type: 'workflow_start', workflow: 'graph', label: 'Graph' }),
      sseFrame({
        type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'normal', model: 'DeepSeek (deepseek-v4-pro)',
      }),
      sseFrame({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
      sseFrame({ type: 'tool_result', tool: 'kg_search', summary: 'found 12' }),
      sseFrame({ type: 'step_result', id: 's1', summary: 'Found 12 MY entities.', artifacts: [] }),
      sseFrame({ type: 'workflow_end', workflow: 'graph' }),
      sseFrame({ type: 'token', text: 'CountryA is promising.' }),
      sseFrame({ type: 'done' }),
    ];
    mockFetch(() => streamingResponse(SWARM_FRAMES));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    await user.type(screen.getByLabelText(/ask the assistant/i), 'CountryA?{Enter}');

    // The Planner Master header + the strategy.
    await waitFor(() => expect(screen.getByText('Planner Master')).toBeInTheDocument());
    expect(
      screen.getByText('Split across the graph and the market workflows.'),
    ).toBeInTheDocument();

    // Each workflow lane + each step (agent label).
    expect(screen.getByText('Graph')).toBeInTheDocument();
    expect(screen.getByText('Market')).toBeInTheDocument();
    expect(screen.getByText('KG Analyst')).toBeInTheDocument();
    expect(screen.getByText('Market Desk')).toBeInTheDocument();

    // The step objective + its tool call + its result light up under the step.
    expect(screen.getByText('Pull MY entities')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText(/kg_search/)).toBeInTheDocument());
    await waitFor(() => expect(screen.getByText('Found 12 MY entities.')).toBeInTheDocument());
  });

  it('groups tool steps under the specialist that ran them, with a model badge', async () => {
    const AGENT_FRAMES = [
      sseFrame({ type: 'conversation', id: 'conv-7', title: 'CountryA poultry' }),
      sseFrame({
        type: 'agent_start',
        agent: 'kg_analyst',
        label: 'KG Analyst',
        model: 'DeepSeek (deepseek-reasoner)',
      }),
      sseFrame({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
      sseFrame({ type: 'tool_result', tool: 'kg_search', summary: 'found 12' }),
      sseFrame({ type: 'agent_end', agent: 'kg_analyst' }),
      sseFrame({ type: 'token', text: 'Done.' }),
      sseFrame({ type: 'done' }),
    ];
    mockFetch(() => streamingResponse(AGENT_FRAMES));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    await user.type(screen.getByLabelText(/ask the assistant/i), 'CountryA?{Enter}');

    // The specialist label + model badge render above its grouped step.
    await waitFor(() => expect(screen.getByText('KG Analyst')).toBeInTheDocument());
    expect(screen.getByText('DeepSeek (deepseek-reasoner)')).toBeInTheDocument();
    await waitFor(() => expect(screen.getByText(/kg_search/)).toBeInTheDocument());
  });

  it('dispatches a streamed table artifact to its renderer', async () => {
    const TABLE_FRAMES = [
      sseFrame({
        type: 'artifact',
        artifact: {
          type: 'table',
          title: 'Top operators',
          columns: [
            { key: 'name', label: 'Operator', align: 'left' },
            { key: 'tpm', label: 'Capacity', align: 'right' },
          ],
          rows: [{ name: 'PEERJ', tpm: 1200 }],
        },
      }),
      sseFrame({ type: 'token', text: 'See the table.' }),
      sseFrame({ type: 'done' }),
    ];
    mockFetch(() => streamingResponse(TABLE_FRAMES));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    await user.type(screen.getByLabelText(/ask the assistant/i), 'Top operators?{Enter}');

    // The table renderer drew the artifact title + a row, and an export action.
    await waitFor(() => expect(screen.getByText('Top operators')).toBeInTheDocument());
    expect(screen.getByText('PEERJ')).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /export top operators as csv/i }),
    ).toBeInTheDocument();
  });

  it('offers whole-conversation Markdown/PDF export once a thread exists', async () => {
    mockFetch(() => streamingResponse([sseFrame({ type: 'token', text: 'Hi.' }), sseFrame({ type: 'done' })]));
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    // Empty thread: no export action yet.
    expect(screen.queryByRole('group', { name: /export conversation/i })).toBeNull();

    await user.type(screen.getByLabelText(/ask the assistant/i), 'hi{Enter}');

    await waitFor(() =>
      expect(screen.getByRole('group', { name: /export conversation/i })).toBeInTheDocument(),
    );
    expect(
      screen.getByRole('button', { name: /export conversation as markdown/i }),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('button', { name: /export conversation as pdf/i }),
    ).toBeInTheDocument();
  });

  it('surfaces a connection error when the BFF returns a non-ok JSON response', async () => {
    mockFetch(() =>
      new Response(JSON.stringify({ error: 'Assistant backend unavailable' }), {
        status: 502,
        headers: { 'Content-Type': 'application/json' },
      }),
    );
    const user = userEvent.setup();

    renderPanel(<SwarmAssistantPanel />);
    await user.type(screen.getByLabelText(/ask the assistant/i), 'hi{Enter}');

    const alerts = await screen.findAllByRole('alert');
    expect(
      alerts.some((el) => within(el).queryByText(/Assistant backend unavailable/)),
    ).toBe(true);
  });
});

/**
 * AgentInspector — the Agent Platform observability sub-page.
 *
 * Verifies the three sections behind the Sheet:
 *   1. Monitoring — store backend + reachability + count + LLM cost render.
 *   2. Conversations (Redis inspector) — stored conversations list.
 *   3. Per-turn trace — selecting a conversation renders its agent timeline
 *      (agentTrace), tool calls (toolSteps), and artifacts.
 *
 * Fetch is routed by path so status / list / detail each get a tailored reply;
 * no BFF/FastAPI required. The trigger is clicked to open the Radix Sheet.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { IconButton } from '@/components/ui-v2/IconButton';
import { AgentInspector } from '@/components/swarm/assistant/AgentInspector';

// ResizeObserver isn't in jsdom — the Radix Sheet (Dialog) measures its content.
class RO {
  observe() {}
  unobserve() {}
  disconnect() {}
}
vi.stubGlobal('ResizeObserver', RO);

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const STATUS = {
  store: { backend: 'redis', reachable: true, conversationCount: 4 },
  runtime: { orchestrator: true, providerDefault: 'auto', memoryEnabled: false, actionsEnabled: false },
  llm: {
    totals: { calls: 8, input_tokens: 2000, output_tokens: 900, cost_usd: 0.42 },
    byProvider: {
      claude: { calls: 5, failures: 0, input_tokens: 1500, output_tokens: 700, cost_usd: 0.4 },
      deepseek: { calls: 3, failures: 0, input_tokens: 500, output_tokens: 200, cost_usd: 0.02 },
    },
    byRole: {},
  },
};

const LIST = {
  conversations: [
    { id: 'c1', title: 'CountryA poultry brief', messageCount: 2, pinned: true, updatedAt: '2026-06-18T10:00:00Z' },
    { id: 'c2', title: 'CountryD POME scan', messageCount: 1, updatedAt: '2026-06-17T09:00:00Z' },
  ],
};

const DETAIL_C1 = {
  id: 'c1',
  title: 'CountryA poultry brief',
  provider: 'auto',
  messages: [
    { role: 'user', content: 'How many poultry sites in CountryA?' },
    {
      role: 'assistant',
      content: 'CountryA has 12 known poultry entities.',
      toolSteps: [
        { tool: 'kg_search', input: { country: 'MY', feedstock: 'poultry' }, summary: 'found 12', agent: 'kg_analyst' },
      ],
      artifacts: [
        { type: 'chart', chartKind: 'bar', title: 'Poultry by state', series: [{ label: 'Region A', value: 5 }] },
      ],
      citations: [{ type: 'entity', id: 'e1', label: 'PEERJ' }],
      agentTrace: [
        { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'DeepSeek (deepseek-reasoner)' },
        { type: 'agent_end', agent: 'kg_analyst' },
      ],
    },
  ],
};

/** Route fetch by path: status snapshot, conversation list, conversation detail. */
function mockFetch() {
  return vi.spyOn(globalThis, 'fetch').mockImplementation((input) => {
    const url = typeof input === 'string' ? input : (input as Request).url ?? String(input);
    if (url.startsWith('/api/assistant-status')) return Promise.resolve(jsonResponse(STATUS));
    if (url.startsWith('/api/assistant-conversations/c1')) {
      return Promise.resolve(jsonResponse(DETAIL_C1));
    }
    if (url.startsWith('/api/assistant-conversations')) return Promise.resolve(jsonResponse(LIST));
    return Promise.resolve(jsonResponse({}));
  });
}

function renderInspector() {
  return render(
    <TooltipProvider>
      <AgentInspector
        trigger={<IconButton aria-label="Open the Agent Inspector">i</IconButton>}
      />
    </TooltipProvider>,
  );
}

async function openInspector() {
  const user = userEvent.setup();
  renderInspector();
  await user.click(screen.getByRole('button', { name: /open the agent inspector/i }));
  // The sheet renders into a portal — wait for its heading.
  await screen.findByRole('heading', { name: /agent inspector/i });
  return user;
}

describe('AgentInspector', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders the monitoring panel: backend, reachability, count, and LLM cost', async () => {
    mockFetch();
    await openInspector();

    // Store backend (friendly label) + reachability + count.
    await waitFor(() => expect(screen.getByText('Redis')).toBeInTheDocument());
    expect(screen.getByText(/reachable/i)).toBeInTheDocument();
    expect(screen.getByText(/4 stored/)).toBeInTheDocument();

    // LLM totals: cost + a per-provider breakdown row.
    expect(screen.getByText('$0.42')).toBeInTheDocument();
    expect(screen.getByText('claude')).toBeInTheDocument();
    expect(screen.getByText('deepseek')).toBeInTheDocument();
  });

  it('lists stored conversations (the Redis inspector)', async () => {
    mockFetch();
    await openInspector();

    await waitFor(() => expect(screen.getByText('CountryA poultry brief')).toBeInTheDocument());
    expect(screen.getByText('CountryD POME scan')).toBeInTheDocument();
  });

  it('renders a selected conversation per-turn trace (timeline + tools + artifacts)', async () => {
    mockFetch();
    const user = await openInspector();

    const row = await screen.findByRole('button', { name: /CountryA poultry brief/i });
    await user.click(row);

    // Agent timeline — label + model badge from agentTrace.
    await waitFor(() => expect(screen.getByText('KG Analyst')).toBeInTheDocument());
    expect(screen.getByText('DeepSeek (deepseek-reasoner)')).toBeInTheDocument();

    // Tool call — the kg_search step.
    expect(screen.getByText(/kg_search/)).toBeInTheDocument();
    expect(screen.getByText(/found 12/)).toBeInTheDocument();

    // Artifact chip — the chart title.
    expect(screen.getByText('Poultry by state')).toBeInTheDocument();

    // Citation — the entity label.
    expect(screen.getByText('PEERJ')).toBeInTheDocument();

    // Both turns are present (user + assistant).
    const trace = screen.getByText('CountryA has 12 known poultry entities.');
    expect(trace).toBeInTheDocument();
    expect(screen.getByText('How many poultry sites in CountryA?')).toBeInTheDocument();
  });

  it('shows a select-a-conversation empty state before any selection', async () => {
    mockFetch();
    await openInspector();
    expect(
      await screen.findByText(/select a conversation/i),
    ).toBeInTheDocument();
  });
});

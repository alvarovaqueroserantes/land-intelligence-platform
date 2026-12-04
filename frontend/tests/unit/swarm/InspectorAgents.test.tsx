/**
 * InspectorAgents — the Developer Agent Console (Agent Inspector → Agents tab).
 *
 * Verifies (a) the hierarchy renders (Planner Master → Workflows → Agents) with
 * each agent's tools + complexity + effective model + a collapsible system
 * prompt, and (b) changing an agent's model selector PATCHes the backend
 * (persisted) and refreshes the row with a saved state.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { InspectorAgents } from '@/components/swarm/assistant/InspectorAgents';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const OVERVIEW = {
  master: {
    label: 'Planner Master',
    description: 'Decomposes the task into workflows and steps.',
    systemPrompt: 'You are the Planner Master.',
    model: 'claude-opus-4-8',
  },
  workflows: [
    {
      name: 'graph',
      label: 'Graph',
      description: 'Owns the cross-run graph.',
      systemPrompt: 'Graph workflow prompt.',
      model: 'deepseek-v4-pro',
      agents: [
        {
          name: 'kg_analyst',
          label: 'KG Analyst',
          workflow: 'graph',
          description: 'Queries the knowledge graph.',
          systemPrompt: 'You query the KG.',
          tools: ['kg_search', 'kg_stats'],
          defaultModel: 'deepseek-v4-pro',
          complexityDefault: 'normal',
          override: null,
          effectiveModel: 'deepseek-v4-pro',
        },
      ],
    },
  ],
  availableModels: ['claude-opus-4-8', 'deepseek-v4-pro', 'claude-fable-5'],
};

/** The PATCH reply — the agent row with its new pinned override. */
const PATCHED_AGENT = {
  ok: true,
  agent: {
    name: 'kg_analyst',
    label: 'KG Analyst',
    workflow: 'graph',
    description: 'Queries the knowledge graph.',
    systemPrompt: 'You query the KG.',
    tools: ['kg_search', 'kg_stats'],
    defaultModel: 'deepseek-v4-pro',
    complexityDefault: 'normal',
    override: 'claude-fable-5',
    effectiveModel: 'claude-fable-5',
  },
};

describe('InspectorAgents', () => {
  afterEach(() => vi.restoreAllMocks());

  it('renders the Planner Master → Workflows → Agents hierarchy with tools + effective model', async () => {
    // Fresh Response per call — the console now also fetches the routing matrix
    // (cost badge), and a Response body can only be read once.
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.resolve(jsonResponse(OVERVIEW)));
    render(<InspectorAgents />);

    // Planner Master node.
    await waitFor(() => expect(screen.getByText('Planner Master')).toBeInTheDocument());
    expect(screen.getByText('Decomposes the task into workflows and steps.')).toBeInTheDocument();

    // Workflow lane.
    expect(screen.getByText('Graph')).toBeInTheDocument();
    expect(screen.getByText('Owns the cross-run graph.')).toBeInTheDocument();

    // Agent row: label, tools, model selector + effective model.
    expect(screen.getByText('KG Analyst')).toBeInTheDocument();
    expect(screen.getByText('kg_search')).toBeInTheDocument();
    expect(screen.getByText('kg_stats')).toBeInTheDocument();
    // The selector currently sits at Auto (no override).
    const select = screen.getByLabelText(/model/i) as HTMLSelectElement;
    expect(select.value).toBe('auto');
  });

  it('changes an agent model (one click, PATCH persisted) and shows a saved state', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = typeof input === 'string' ? input : (input as Request).url ?? String(input);
      if ((init as RequestInit | undefined)?.method === 'PATCH') {
        return Promise.resolve(jsonResponse(PATCHED_AGENT));
      }
      if (url.startsWith('/api/assistant-agents')) return Promise.resolve(jsonResponse(OVERVIEW));
      return Promise.resolve(jsonResponse({}));
    });
    const user = userEvent.setup();
    render(<InspectorAgents />);

    const select = (await screen.findByLabelText(/model/i)) as HTMLSelectElement;
    await user.selectOptions(select, 'claude-fable-5');

    // The PATCH carried { model } to the agent's BFF route.
    await waitFor(() => {
      const patch = spy.mock.calls.find(
        ([, init]) => (init as RequestInit | undefined)?.method === 'PATCH',
      );
      expect(patch).toBeTruthy();
      expect(String(patch![0])).toBe('/api/assistant-agents/kg_analyst');
      expect(JSON.parse((patch![1] as RequestInit).body as string)).toEqual({
        model: 'claude-fable-5',
      });
    });

    // The row refreshes to the saved state + the new effective model.
    await waitFor(() => expect(screen.getByText('saved')).toBeInTheDocument());
    await waitFor(() =>
      expect((screen.getByLabelText(/model/i) as HTMLSelectElement).value).toBe('claude-fable-5'),
    );
  });

  it('surfaces an inline error when the model change is rejected', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = typeof input === 'string' ? input : (input as Request).url ?? String(input);
      if ((init as RequestInit | undefined)?.method === 'PATCH') {
        return Promise.resolve(jsonResponse({ error: "Model 'gpt-9' is not selectable." }, 400));
      }
      if (url.startsWith('/api/assistant-agents')) return Promise.resolve(jsonResponse(OVERVIEW));
      return Promise.resolve(jsonResponse({}));
    });
    const user = userEvent.setup();
    render(<InspectorAgents />);

    const select = (await screen.findByLabelText(/model/i)) as HTMLSelectElement;
    await user.selectOptions(select, 'claude-fable-5');

    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(/not selectable/i),
    );
  });

  it('shows the error + retry on a failed initial load', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      Promise.resolve(jsonResponse({ error: 'Agent registry unavailable' }, 500)),
    );
    render(<InspectorAgents />);
    await waitFor(() =>
      expect(screen.getByRole('alert')).toHaveTextContent(/Agent registry unavailable/),
    );
    expect(screen.getByRole('button', { name: /retry/i })).toBeInTheDocument();
  });

  it('reveals the agent system prompt when expanded', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(() => Promise.resolve(jsonResponse(OVERVIEW)));
    const user = userEvent.setup();
    render(<InspectorAgents />);

    // Each node has a "System prompt" / "* system prompt" toggle; expand the agent's.
    const toggles = await screen.findAllByRole('button', { name: /system prompt/i });
    // The agent-level toggle is the plain "System prompt" one.
    const agentToggle = toggles.find((b) => within(b).queryByText('System prompt'))!;
    await user.click(agentToggle);
    await waitFor(() => expect(screen.getByText('You query the KG.')).toBeInTheDocument());
  });
});

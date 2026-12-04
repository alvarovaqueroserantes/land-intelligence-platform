/**
 * PR3 — `useAssistantChat` multi-agent + persistence behavior.
 *
 * Verifies: (a) the `conversation` SSE event is adopted as the active id and
 * surfaced via `onConversationIdChange` (URL mirroring), and the next turn
 * sends that id back; (b) tool steps are stamped with the agent that ran them
 * (agent_start/agent_end grouping); (c) `loadConversation` hydrates a stored
 * thread (resume-on-reload) including artifacts + agentTrace.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { act, renderHook, waitFor } from '@testing-library/react';
import { useAssistantChat } from '@/hooks/useAssistantChat';

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function sseFrame(obj: unknown): string {
  return `data: ${JSON.stringify(obj)}\n\n`;
}

function streamingResponse(frames: string[]): Response {
  const encoder = new TextEncoder();
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const f of frames) controller.enqueue(encoder.encode(f));
      controller.close();
    },
  });
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

const MULTI_AGENT_TURN = [
  sseFrame({ type: 'conversation', id: 'conv-1', title: 'CountryA poultry' }),
  sseFrame({
    type: 'agent_start',
    agent: 'kg_analyst',
    label: 'KG Analyst',
    model: 'DeepSeek (deepseek-reasoner)',
  }),
  sseFrame({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
  sseFrame({ type: 'tool_result', tool: 'kg_search', summary: 'found 12' }),
  sseFrame({ type: 'agent_end', agent: 'kg_analyst' }),
  sseFrame({ type: 'tool_call', tool: 'kg_stats', input: {} }), // no active agent
  sseFrame({ type: 'token', text: 'CountryA has 12 entities.' }),
  sseFrame({ type: 'done' }),
];

/**
 * A full hierarchical swarm turn: plan FIRST (workflows + steps), then for each
 * workflow workflow_start → step_start → tool_call/tool_result → step_result →
 * workflow_end, then the synthesized answer.
 */
const SWARM_TURN = [
  sseFrame({ type: 'conversation', id: 'conv-s', title: 'CountryA swarm' }),
  sseFrame({
    type: 'plan',
    strategy: 'Split across the KG analyst and the market desk.',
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
  sseFrame({ type: 'workflow_start', workflow: 'market', label: 'Market' }),
  sseFrame({
    type: 'step_start', id: 's2', workflow: 'market', agent: 'market_desk', label: 'Market Desk',
    objective: 'Size the basin', complexity: 'high', model: 'Claude (claude-fable-5)',
  }),
  sseFrame({ type: 'tool_call', tool: 'web_evidence', input: { q: 'biogas MY' } }),
  sseFrame({ type: 'tool_result', tool: 'web_evidence', summary: 'growing demand' }),
  sseFrame({ type: 'step_result', id: 's2', summary: 'Basin is growing.', artifacts: [] }),
  sseFrame({ type: 'workflow_end', workflow: 'market' }),
  sseFrame({ type: 'token', text: 'CountryA is promising.' }),
  sseFrame({ type: 'done' }),
];

describe('useAssistantChat — persistence + multi-agent', () => {
  afterEach(() => vi.restoreAllMocks());

  it('adopts the conversation id, mirrors it out, and sends it on the next turn', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(MULTI_AGENT_TURN));
    const onChange = vi.fn();
    const { result } = renderHook(() =>
      useAssistantChat({ onConversationIdChange: onChange }),
    );

    act(() => result.current.send('How many entities in CountryA?'));
    await waitFor(() => expect(result.current.conversationId).toBe('conv-1'));
    expect(onChange).toHaveBeenCalledWith('conv-1');

    // First turn omitted the id (new conversation).
    const firstBody = JSON.parse((fetchSpy.mock.calls[0][1] as RequestInit).body as string);
    expect(firstBody.conversationId).toBeUndefined();

    // Second turn carries the adopted id.
    await waitFor(() => expect(result.current.busy).toBe(false));
    act(() => result.current.send('And CountryC?'));
    await waitFor(() => expect(fetchSpy.mock.calls.length).toBe(2));
    const secondBody = JSON.parse((fetchSpy.mock.calls[1][1] as RequestInit).body as string);
    expect(secondBody.conversationId).toBe('conv-1');
  });

  it('stamps tool steps with the agent that ran them (timeline grouping)', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(MULTI_AGENT_TURN));
    const { result } = renderHook(() => useAssistantChat());

    act(() => result.current.send('q'));
    await waitFor(() => expect(result.current.busy).toBe(false));

    const assistant = result.current.messages.find((m) => m.role === 'assistant')!;
    // The agent registry + order captured the specialist with its model badge.
    expect(assistant.agentOrder).toEqual(['kg_analyst']);
    expect(assistant.agents.kg_analyst).toEqual({
      agent: 'kg_analyst',
      label: 'KG Analyst',
      model: 'DeepSeek (deepseek-reasoner)',
    });
    // The step inside the agent is stamped; the post-agent step is not.
    const search = assistant.toolSteps.find((s) => s.tool === 'kg_search')!;
    const stats = assistant.toolSteps.find((s) => s.tool === 'kg_stats')!;
    expect(search.agent).toBe('kg_analyst');
    expect(search.summary).toBe('found 12');
    expect(stats.agent).toBeNull();
  });

  it('folds a swarm turn into a live planner → workflows → steps → tools tree', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(SWARM_TURN));
    const { result } = renderHook(() => useAssistantChat());

    act(() => result.current.send('Is CountryA promising?'));
    await waitFor(() => expect(result.current.busy).toBe(false));

    const assistant = result.current.messages.find((m) => m.role === 'assistant')!;
    const tree = assistant.swarm;
    expect(tree).not.toBeNull();
    expect(tree!.strategy).toMatch(/Split across/);
    expect(tree!.workflows.map((w) => w.workflow)).toEqual(['graph', 'market']);

    // Each workflow lane ran (done) and carries its one step.
    const graph = tree!.workflows[0];
    expect(graph.state).toBe('done');
    expect(graph.steps).toHaveLength(1);

    // The step is done, badged with its human model label + complexity, and the
    // tool call + step result landed under it.
    const s1 = graph.steps[0];
    expect(s1.state).toBe('done');
    expect(s1.objective).toBe('Pull MY entities');
    expect(s1.model).toBe('DeepSeek (deepseek-v4-pro)');
    expect(s1.complexity).toBe('normal');
    expect(s1.toolSteps).toEqual([
      { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12' },
    ]);
    expect(s1.result).toBe('Found 12 MY entities.');

    const s2 = tree!.workflows[1].steps[0];
    expect(s2.complexity).toBe('high');
    expect(s2.toolSteps[0].tool).toBe('web_evidence');
    expect(s2.result).toBe('Basin is growing.');
  });

  it('leaves swarm null for a non-swarm (no plan) turn', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(MULTI_AGENT_TURN));
    const { result } = renderHook(() => useAssistantChat());

    act(() => result.current.send('q'));
    await waitFor(() => expect(result.current.busy).toBe(false));

    const assistant = result.current.messages.find((m) => m.role === 'assistant')!;
    expect(assistant.swarm).toBeNull();
  });

  it('rebuilds the swarm tree from a stored turn (resume) with a persisted hierarchical plan', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        id: 'conv-sr',
        title: 'Stored swarm',
        provider: 'auto',
        messages: [
          { role: 'user', content: 'Is CountryA promising?' },
          {
            role: 'assistant',
            content: 'CountryA is promising.',
            toolSteps: [
              { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12', agent: 'kg_analyst' },
            ],
            artifacts: [],
            citations: [],
            agentTrace: [
              {
                type: 'plan',
                strategy: 'Split across the KG analyst.',
                workflows: [{ workflow: 'graph', label: 'Graph', rationale: 'Owns the graph.' }],
                steps: [
                  {
                    id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
                    objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
                  },
                ],
              },
              { type: 'workflow_start', workflow: 'graph', label: 'Graph' },
              {
                type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
                objective: 'Pull MY entities', complexity: 'normal', model: 'DeepSeek (deepseek-v4-pro)',
              },
              { type: 'step_result', id: 's1', summary: 'Found 12 MY entities.', artifacts: [] },
              { type: 'workflow_end', workflow: 'graph' },
            ],
          },
        ],
      }),
    );

    const { result } = renderHook(() => useAssistantChat());
    await act(async () => {
      await result.current.loadConversation('conv-sr');
    });

    const assistant = result.current.messages[1];
    const tree = assistant.swarm;
    expect(tree).not.toBeNull();
    expect(tree!.strategy).toMatch(/Split across/);
    expect(tree!.workflows[0].workflow).toBe('graph');
    const step = tree!.workflows[0].steps[0];
    expect(step.objective).toBe('Pull MY entities');
    expect(step.model).toBe('DeepSeek (deepseek-v4-pro)');
    expect(step.result).toBe('Found 12 MY entities.');
    // The stored agent-stamped tool step was distributed into the step.
    expect(step.toolSteps[0].tool).toBe('kg_search');
  });

  it('loadConversation hydrates a stored thread (resume-on-reload)', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        id: 'conv-9',
        title: 'Region brief',
        provider: 'deepseek',
        messages: [
          { role: 'user', content: 'Summarize CountryA' },
          {
            role: 'assistant',
            content: 'Here is the brief.',
            toolSteps: [
              { tool: 'kg_search', input: { country: 'MY' }, summary: 'ok', agent: 'kg_analyst' },
            ],
            artifacts: [
              { type: 'chart', chartKind: 'bar', title: 'By country', series: [{ label: 'MY', value: 12 }] },
            ],
            citations: [{ type: 'entity', id: 'e1', label: 'PEERJ' }],
            agentTrace: [
              { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'DeepSeek' },
              { type: 'agent_end', agent: 'kg_analyst' },
            ],
          },
        ],
      }),
    );

    const { result } = renderHook(() => useAssistantChat());
    await act(async () => {
      await result.current.loadConversation('conv-9');
    });

    expect(result.current.conversationId).toBe('conv-9');
    expect(result.current.provider).toBe('deepseek');
    expect(result.current.messages).toHaveLength(2);
    const assistant = result.current.messages[1];
    expect(assistant.content).toBe('Here is the brief.');
    expect(assistant.artifacts[0].type).toBe('chart');
    expect(assistant.toolSteps[0].agent).toBe('kg_analyst');
    expect(assistant.agents.kg_analyst.label).toBe('KG Analyst');
    expect(assistant.citations[0].label).toBe('PEERJ');
  });

  it('folds the plan strategy + thoughts into the thinking stream and collapses on first token', async () => {
    const THINKING_TURN = [
      sseFrame({ type: 'conversation', id: 'conv-t', title: 'Thinking turn' }),
      sseFrame({
        type: 'plan',
        strategy: 'Decompose across the graph workflow.',
        workflows: [{ workflow: 'graph', label: 'Graph', rationale: 'Owns the graph.' }],
        steps: [
          {
            id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
            objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
          },
        ],
      }),
      sseFrame({ type: 'workflow_start', workflow: 'graph', label: 'Graph' }),
      sseFrame({
        type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'normal', model: 'DeepSeek (deepseek-v4-pro)',
      }),
      sseFrame({ type: 'thought', text: 'Checking CountryA entities first.' }),
      sseFrame({ type: 'tool_call', tool: 'kg_search', input: { country: 'MY' } }),
      sseFrame({ type: 'tool_result', tool: 'kg_search', summary: 'found 12' }),
      sseFrame({ type: 'step_result', id: 's1', summary: 'Found 12.', artifacts: [] }),
      sseFrame({ type: 'workflow_end', workflow: 'graph' }),
      sseFrame({ type: 'token', text: 'CountryA has 12 entities.' }),
      sseFrame({ type: 'done' }),
    ];
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(THINKING_TURN));
    const { result } = renderHook(() => useAssistantChat());

    act(() => result.current.send('How many in CountryA?'));
    await waitFor(() => expect(result.current.busy).toBe(false));

    const assistant = result.current.messages.find((m) => m.role === 'assistant')!;
    // At plan time: strategy, the workflow rationale (agent kind), and the step
    // objective (subagent kind). Then the in-step thought arrives last.
    expect(assistant.thinking.map((e) => e.kind)).toEqual([
      'strategy',
      'agent',
      'subagent',
      'thought',
    ]);
    expect(assistant.thinking[0].text).toBe('Decompose across the graph workflow.');
    expect(assistant.thinking[1]).toEqual({
      kind: 'agent',
      text: 'Owns the graph.',
      agentLabel: 'Graph',
    });
    expect(assistant.thinking[2].text).toBe('Pull MY entities');
    expect(assistant.thinking[3]).toEqual({
      kind: 'thought',
      text: 'Checking CountryA entities first.',
      agentLabel: 'KG Analyst',
    });

    // The first answer token closed the thinking phase (collapse trigger).
    expect(assistant.thinkingEndedAt).not.toBeNull();
    expect(assistant.thinkingEndedAt!).toBeGreaterThanOrEqual(assistant.thinkingStartedAt);
  });

  it('reconstructs the thinking stream from a stored turn (resume)', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        id: 'conv-tr',
        title: 'Stored thinking',
        provider: 'auto',
        messages: [
          { role: 'user', content: 'Is CountryA promising?' },
          {
            role: 'assistant',
            content: 'CountryA is promising.',
            toolSteps: [],
            artifacts: [],
            citations: [],
            agentTrace: [
              {
                type: 'plan',
                strategy: 'Split across the KG analyst.',
                agents: [
                  { agent: 'kg_analyst', label: 'KG Analyst', rationale: 'Owns the graph.', subtasks: [] },
                ],
              },
              { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'm' },
              { type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' },
              { type: 'subagent_end', agent: 'kg_analyst', objective: 'Pull MY entities' },
              { type: 'agent_end', agent: 'kg_analyst' },
            ],
          },
        ],
      }),
    );

    const { result } = renderHook(() => useAssistantChat());
    await act(async () => {
      await result.current.loadConversation('conv-tr');
    });

    const assistant = result.current.messages[1];
    expect(assistant.thinking.map((e) => e.kind)).toEqual(['strategy', 'agent', 'subagent']);
    expect(assistant.thinking[0].text).toBe('Split across the KG analyst.');
    // A stored (complete) turn renders collapsed: ended is set.
    expect(assistant.thinkingEndedAt).toBe(0);
  });

  it('narrates a non-swarm turn from its thoughts alone (no plan)', async () => {
    const THOUGHT_ONLY = [
      sseFrame({ type: 'thought', text: 'Let me reason about this.' }),
      sseFrame({ type: 'token', text: 'Here is the answer.' }),
      sseFrame({ type: 'done' }),
    ];
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(THOUGHT_ONLY));
    const { result } = renderHook(() => useAssistantChat());

    act(() => result.current.send('q'));
    await waitFor(() => expect(result.current.busy).toBe(false));

    const assistant = result.current.messages.find((m) => m.role === 'assistant')!;
    expect(assistant.swarm).toBeNull();
    expect(assistant.thinking).toEqual([{ kind: 'thought', text: 'Let me reason about this.' }]);
  });

  it('newConversation clears the thread and the id', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(streamingResponse(MULTI_AGENT_TURN));
    const onChange = vi.fn();
    const { result } = renderHook(() => useAssistantChat({ onConversationIdChange: onChange }));

    act(() => result.current.send('q'));
    await waitFor(() => expect(result.current.conversationId).toBe('conv-1'));

    act(() => result.current.newConversation());
    expect(result.current.messages).toHaveLength(0);
    expect(result.current.conversationId).toBeNull();
    expect(onChange).toHaveBeenLastCalledWith(null);
  });
});

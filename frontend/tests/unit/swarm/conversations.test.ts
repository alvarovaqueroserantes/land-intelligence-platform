/**
 * PR3 — Assistant conversations: defensive normalizers + fetchers, plus the
 * new SSE events (`conversation` / `agent_start` / `agent_end`) and the
 * forward-compatible unknown-artifact passthrough.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  __test,
  deleteConversation,
  getAssistantStatus,
  getConversation,
  listConversations,
  patchConversation,
  searchConversations,
} from '@/lib/api/conversations';
import {
  narrowArtifactEvent,
  parseAssistantSSELine,
  type AssistantArtifact,
  type UnknownArtifact,
} from '@/lib/api/assistant';

const {
  normalizeConversationSummary,
  normalizeConversation,
  normalizeTurn,
  narrowSummaryList,
  normalizeAgentStatus,
} = __test;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

function dataLine(obj: unknown): string {
  return `data: ${JSON.stringify(obj)}`;
}

/* -------------------------------------------------------------------------- */
/* Normalizers                                                                */
/* -------------------------------------------------------------------------- */

describe('normalizeConversationSummary', () => {
  it('forwards a complete summary and defaults updatedAt to createdAt', () => {
    const out = normalizeConversationSummary({
      id: 'c1',
      title: 'CountryA poultry',
      createdAt: '2026-06-18T10:00:00Z',
      pinned: true,
      provider: 'deepseek',
      messageCount: 4,
      preview: 'How many entities…',
    });
    expect(out).not.toBeNull();
    expect(out!.id).toBe('c1');
    expect(out!.pinned).toBe(true);
    expect(out!.provider).toBe('deepseek');
    expect(out!.updatedAt).toBe('2026-06-18T10:00:00Z'); // fell back to createdAt
    expect(out!.messageCount).toBe(4);
  });

  it('coerces a bad provider to auto and a missing title to a placeholder', () => {
    const out = normalizeConversationSummary({ id: 'c2', provider: 'gpt5' });
    expect(out!.provider).toBe('auto');
    expect(out!.title).toBe('Untitled chat');
    expect(out!.pinned).toBe(false);
    expect(out!.messageCount).toBe(0);
  });

  it('rejects a record without a usable id', () => {
    expect(normalizeConversationSummary({ title: 'no id' })).toBeNull();
    expect(normalizeConversationSummary(null)).toBeNull();
    expect(normalizeConversationSummary('nope')).toBeNull();
  });

  it('narrowSummaryList drops malformed rows', () => {
    const list = narrowSummaryList({
      conversations: [{ id: 'a' }, { title: 'no id' }, null, { id: 'b', pinned: true }],
    });
    expect(list.map((c) => c.id)).toEqual(['a', 'b']);
  });
});

describe('normalizeTurn', () => {
  it('hydrates tool steps (agent-stamped), artifacts, citations, and agentTrace', () => {
    const turn = normalizeTurn({
      role: 'assistant',
      content: 'CountryA has 12 entities.',
      toolSteps: [
        { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12', agent: 'kg_analyst' },
        { tool: 'kg_stats' }, // sparse — defaults fill in
      ],
      artifacts: [
        { type: 'chart', chartKind: 'bar', title: 'By country', series: [{ label: 'MY', value: 12 }] },
        { type: 'map', title: 'Sites', points: [{ lat: 1, lon: 2, label: 'A' }] }, // PR4: typed
        { type: 'mystery', payload: 99 }, // still-unknown → passthrough
      ],
      citations: [{ type: 'entity', id: 'e1', label: 'PEERJ' }],
      agentTrace: [
        { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'DeepSeek (deepseek-reasoner)' },
        { type: 'agent_end', agent: 'kg_analyst' },
      ],
    });
    expect(turn).not.toBeNull();
    expect(turn!.role).toBe('assistant');
    expect(turn!.toolSteps).toHaveLength(2);
    expect(turn!.toolSteps[0].agent).toBe('kg_analyst');
    expect(turn!.toolSteps[1]).toEqual({ tool: 'kg_stats', input: {}, summary: null, agent: null });
    // Chart + map kept typed (PR4 promoted map); still-unknown type passes through.
    expect(turn!.artifacts).toHaveLength(3);
    expect(turn!.artifacts[0].type).toBe('chart');
    expect(turn!.artifacts[1].type).toBe('map');
    expect((turn!.artifacts[1] as Extract<AssistantArtifact, { type: 'map' }>).points).toEqual([
      { lat: 1, lon: 2, label: 'A', assetClass: null, country: null },
    ]);
    expect(turn!.artifacts[2].type).toBe('mystery');
    expect((turn!.artifacts[2] as UnknownArtifact).raw).toMatchObject({ payload: 99 });
    // agentTrace preserved with label + model.
    expect(turn!.agentTrace[0]).toEqual({
      type: 'agent_start',
      agent: 'kg_analyst',
      label: 'KG Analyst',
      model: 'DeepSeek (deepseek-reasoner)',
    });
  });

  it('defaults role to user and tolerates a sparse turn', () => {
    const turn = normalizeTurn({ content: 'hi' });
    expect(turn).toEqual({
      role: 'user',
      content: 'hi',
      toolSteps: [],
      artifacts: [],
      citations: [],
      agentTrace: [],
    });
  });
});

describe('normalizeConversation', () => {
  it('narrows the full thread and drops malformed turns', () => {
    const out = normalizeConversation({
      id: 'c9',
      title: 'Region brief',
      createdAt: '2026-06-18T09:00:00Z',
      updatedAt: '2026-06-18T09:30:00Z',
      provider: 'claude',
      messages: [{ role: 'user', content: 'q' }, 42, { role: 'assistant', content: 'a' }],
    });
    expect(out).not.toBeNull();
    expect(out!.messages).toHaveLength(2);
    expect(out!.provider).toBe('claude');
  });

  it('rejects a conversation without a usable id', () => {
    expect(normalizeConversation({ messages: [] })).toBeNull();
  });
});

/* -------------------------------------------------------------------------- */
/* Agent Platform status (Inspector monitoring)                              */
/* -------------------------------------------------------------------------- */

describe('normalizeAgentStatus', () => {
  it('maps the full backend snapshot (snake_case LLM fields → camelCase)', () => {
    const out = normalizeAgentStatus({
      store: { backend: 'redis', reachable: true, conversationCount: 42 },
      runtime: {
        orchestrator: true,
        providerDefault: 'auto',
        memoryEnabled: false,
        actionsEnabled: true,
      },
      llm: {
        totals: { calls: 10, input_tokens: 1000, output_tokens: 500, cost_usd: 0.1234 },
        byProvider: {
          claude: { calls: 6, failures: 1, input_tokens: 800, output_tokens: 400, cost_usd: 0.12 },
          deepseek: { calls: 4, failures: 0, input_tokens: 200, output_tokens: 100, cost_usd: 0.0034 },
        },
        byRole: {
          reasoning: { calls: 4, failures: 0, input_tokens: 600, output_tokens: 300, cost_usd: 0.09 },
        },
      },
    });
    expect(out.store).toEqual({ backend: 'redis', reachable: true, conversationCount: 42 });
    expect(out.runtime).toEqual({
      orchestrator: true,
      orchestratorMode: 'single', // absent → default
      providerDefault: 'auto',
      memoryEnabled: false,
      actionsEnabled: true,
      runtime: '',
      memoryCount: 0,
    });
    expect(out.llm.totals).toEqual({
      calls: 10,
      inputTokens: 1000,
      outputTokens: 500,
      costUsd: 0.1234,
    });
    expect(out.llm.byProvider.claude).toEqual({
      calls: 6,
      failures: 1,
      inputTokens: 800,
      outputTokens: 400,
      costUsd: 0.12,
    });
    expect(out.llm.byProvider.deepseek.costUsd).toBe(0.0034);
    expect(out.llm.byRole.reasoning.calls).toBe(4);
  });

  it('falls back to safe zeroed defaults on a partial / missing payload', () => {
    const out = normalizeAgentStatus({ store: { backend: 'json' } });
    expect(out.store).toEqual({ backend: 'json', reachable: false, conversationCount: 0 });
    expect(out.runtime).toEqual({
      orchestrator: false,
      orchestratorMode: 'single',
      providerDefault: 'auto',
      memoryEnabled: false,
      actionsEnabled: false,
      runtime: '',
      memoryCount: 0,
    });
    expect(out.llm.totals).toEqual({ calls: 0, inputTokens: 0, outputTokens: 0, costUsd: 0 });
    expect(out.llm.byProvider).toEqual({});
    expect(out.llm.byRole).toEqual({});
    // Capabilities default to empty arrays + empty model tiers + empty swarm on a partial payload.
    expect(out.capabilities).toEqual({
      mcpTools: [],
      skills: [],
      actions: [],
      models: { planner: '', reason: '', fast: '', synthesis: '' },
      swarm: { workflows: [], agentCount: 0, overrides: {} },
    });
  });

  it('narrows the swarm summary (workflows + agent count + overrides)', () => {
    const out = normalizeAgentStatus({
      capabilities: {
        swarm: {
          workflows: [
            { name: 'graph', label: 'Graph', agents: 2 },
            { name: 'market', label: 'Market', agents: 1 },
            { label: 'no name' }, // dropped
          ],
          agentCount: 3,
          overrides: { kg_analyst: 'deepseek-v4-pro', bad: 5 }, // non-string dropped
        },
      },
    });
    expect(out.capabilities.swarm.workflows).toEqual([
      { name: 'graph', label: 'Graph', agents: 2 },
      { name: 'market', label: 'Market', agents: 1 },
    ]);
    expect(out.capabilities.swarm.agentCount).toBe(3);
    expect(out.capabilities.swarm.overrides).toEqual({ kg_analyst: 'deepseek-v4-pro' });
  });

  it('narrows the orchestrator mode + model tiers (swarm cockpit)', () => {
    const out = normalizeAgentStatus({
      runtime: { orchestratorMode: 'swarm' },
      capabilities: {
        models: {
          planner: 'claude-opus-4-8',
          reason: 'deepseek-v4-pro',
          fast: 'deepseek-v4-flash',
          synthesis: 'claude-fable-5',
        },
      },
    });
    expect(out.runtime.orchestratorMode).toBe('swarm');
    expect(out.capabilities.models).toEqual({
      planner: 'claude-opus-4-8',
      reason: 'deepseek-v4-pro',
      fast: 'deepseek-v4-flash',
      synthesis: 'claude-fable-5',
    });
  });

  it('coerces an unknown orchestrator mode to single', () => {
    const out = normalizeAgentStatus({ runtime: { orchestratorMode: 'galaxy-brain' } });
    expect(out.runtime.orchestratorMode).toBe('single');
  });

  it('narrows the capabilities block + runtime mode / memory count', () => {
    const out = normalizeAgentStatus({
      runtime: { runtime: 'graph', memoryEnabled: true, memoryCount: 7 },
      capabilities: {
        mcpTools: [{ server: 'kg', name: 'kg_search', description: 'Search KG' }, { name: '' }],
        skills: [
          { name: 'analyst', label: 'KG Analyst', specialists: ['a', 'b'], tools: ['kg_search'] },
        ],
        actions: [{ name: 'launch_discovery_run', danger: 'high', reversible: false }],
      },
    });
    expect(out.runtime.runtime).toBe('graph');
    expect(out.runtime.memoryCount).toBe(7);
    expect(out.capabilities.mcpTools).toEqual([
      { server: 'kg', name: 'kg_search', description: 'Search KG' },
    ]);
    expect(out.capabilities.skills[0]).toEqual({
      name: 'analyst',
      label: 'KG Analyst',
      description: '',
      specialists: ['a', 'b'],
      tools: ['kg_search'],
    });
    expect(out.capabilities.actions[0]).toEqual({
      name: 'launch_discovery_run',
      label: 'launch_discovery_run',
      description: '',
      danger: 'high',
      reversible: false,
    });
  });

  it('coerces a non-object snapshot to defaults without throwing', () => {
    const out = normalizeAgentStatus(null);
    expect(out.store.backend).toBe('json');
    expect(out.store.reachable).toBe(false);
    expect(out.llm.totals.calls).toBe(0);
  });
});

describe('normalizeTurn — swarm agentTrace', () => {
  it('keeps a persisted plan + subagent boundaries so a resumed turn rebuilds the tree', () => {
    const turn = normalizeTurn({
      role: 'assistant',
      content: 'Done.',
      toolSteps: [{ tool: 'kg_search', input: { country: 'MY' }, summary: 'ok', agent: 'kg_analyst' }],
      artifacts: [],
      citations: [],
      agentTrace: [
        {
          type: 'plan',
          strategy: 'Split across desks.',
          agents: [
            { agent: 'kg_analyst', label: 'KG Analyst', rationale: 'graph', subtasks: ['Pull MY entities', 5] },
            { label: 'no id' }, // dropped — no agent id
          ],
        },
        { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'deepseek-v4-pro' },
        { type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' },
        { type: 'subagent_end', agent: 'kg_analyst', objective: 'Pull MY entities' },
        { type: 'agent_end', agent: 'kg_analyst' },
      ],
    });
    expect(turn).not.toBeNull();
    const trace = turn!.agentTrace;
    expect(trace[0]).toEqual({
      type: 'plan',
      strategy: 'Split across desks.',
      agents: [
        { agent: 'kg_analyst', label: 'KG Analyst', rationale: 'graph', subtasks: ['Pull MY entities'] },
      ],
    });
    expect(trace.map((e) => e.type)).toEqual([
      'plan',
      'agent_start',
      'subagent_start',
      'subagent_end',
      'agent_end',
    ]);
    expect(trace[2]).toEqual({ type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' });
  });

  it('drops a persisted legacy plan with no usable agents', () => {
    const turn = normalizeTurn({
      role: 'assistant',
      content: 'x',
      agentTrace: [{ type: 'plan', strategy: 's', agents: [{ label: 'no id' }] }],
    });
    expect(turn!.agentTrace).toEqual([]);
  });

  it('keeps a persisted hierarchical plan + workflow/step boundaries for the resumed tree', () => {
    const turn = normalizeTurn({
      role: 'assistant',
      content: 'Done.',
      toolSteps: [{ tool: 'kg_search', input: { country: 'MY' }, summary: 'ok', agent: 'kg_analyst' }],
      artifacts: [],
      citations: [],
      agentTrace: [
        {
          type: 'plan',
          strategy: 'Split across workflows.',
          workflows: [{ workflow: 'graph', label: 'Graph', rationale: 'graph' }],
          steps: [
            {
              id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
              objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
            },
            { workflow: 'graph', label: 'no id' }, // dropped — no id/agent
          ],
        },
        { type: 'workflow_start', workflow: 'graph', label: 'Graph' },
        {
          type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
          objective: 'Pull MY entities', complexity: 'high', model: 'DeepSeek (deepseek-v4-pro)',
        },
        { type: 'step_result', id: 's1', summary: 'Found 12.', artifacts: [] },
        { type: 'workflow_end', workflow: 'graph' },
      ],
    });
    expect(turn).not.toBeNull();
    const trace = turn!.agentTrace;
    expect(trace.map((e) => e.type)).toEqual([
      'plan',
      'workflow_start',
      'step_start',
      'step_result',
      'workflow_end',
    ]);
    const plan = trace[0];
    expect(plan.type).toBe('plan');
    if (plan.type === 'plan' && 'steps' in plan) {
      expect(plan.steps).toHaveLength(1);
      expect(plan.steps[0].id).toBe('s1');
      expect(plan.steps[0].complexity).toBe('normal');
    }
  });

  it('drops a persisted hierarchical plan with no usable steps', () => {
    const turn = normalizeTurn({
      role: 'assistant',
      content: 'x',
      agentTrace: [{ type: 'plan', strategy: 's', workflows: [], steps: [{ workflow: 'g' }] }],
    });
    expect(turn!.agentTrace).toEqual([]);
  });
});

/* -------------------------------------------------------------------------- */
/* New SSE events                                                             */
/* -------------------------------------------------------------------------- */

describe('assistant SSE — conversation / agent events', () => {
  it('parses a conversation event (adopts id + title)', () => {
    const e = parseAssistantSSELine(dataLine({ type: 'conversation', id: 'c1', title: 'New chat' }));
    expect(e).toEqual({ type: 'conversation', id: 'c1', title: 'New chat' });
  });

  it('drops a conversation event without an id', () => {
    expect(parseAssistantSSELine(dataLine({ type: 'conversation', title: 'x' }))).toBeNull();
  });

  it('parses agent_start with a model badge and defaults label to the agent id', () => {
    expect(
      parseAssistantSSELine(
        dataLine({ type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'DeepSeek' }),
      ),
    ).toEqual({ type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'DeepSeek' });
    expect(parseAssistantSSELine(dataLine({ type: 'agent_start', agent: 'router' }))).toEqual({
      type: 'agent_start',
      agent: 'router',
      label: 'router',
      model: '',
    });
  });

  it('parses agent_end and drops one without an agent', () => {
    expect(parseAssistantSSELine(dataLine({ type: 'agent_end', agent: 'kg_analyst' }))).toEqual({
      type: 'agent_end',
      agent: 'kg_analyst',
    });
    expect(parseAssistantSSELine(dataLine({ type: 'agent_end' }))).toBeNull();
  });
});

describe('narrowArtifactEvent — unknown passthrough', () => {
  it('keeps a typed artifact typed', () => {
    const a = narrowArtifactEvent({ type: 'report', title: 'Memo', sections: [] });
    expect(a?.type).toBe('report');
  });

  it('narrows a PR4-promoted map artifact to a typed member', () => {
    const a = narrowArtifactEvent({
      type: 'map',
      title: 'Sites',
      points: [{ lat: 1, lon: 2, label: 'A' }],
    });
    expect(a?.type).toBe('map');
    expect((a as Extract<AssistantArtifact, { type: 'map' }>).points).toEqual([
      { lat: 1, lon: 2, label: 'A', assetClass: null, country: null },
    ]);
  });

  it('passes a still-unknown artifact through with its raw payload', () => {
    const a = narrowArtifactEvent({ type: 'mystery', title: 'Future', payload: 7 });
    expect(a?.type).toBe('mystery');
    expect((a as UnknownArtifact).raw).toMatchObject({ payload: 7 });
    expect((a as UnknownArtifact).title).toBe('Future');
  });

  it('returns null when the payload has no usable type', () => {
    expect(narrowArtifactEvent(null)).toBeNull();
    expect(narrowArtifactEvent({ title: 'no type' })).toBeNull();
  });

  it('an artifact event carrying a PR4 table type parses as typed', () => {
    const e = parseAssistantSSELine(
      dataLine({ type: 'artifact', artifact: { type: 'table', title: 'Top sites', rows: [] } }),
    );
    expect(e?.type).toBe('artifact');
    if (e?.type === 'artifact') expect(e.artifact.type).toBe('table');
  });
});

/* -------------------------------------------------------------------------- */
/* Fetchers                                                                   */
/* -------------------------------------------------------------------------- */

describe('conversation fetchers', () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => vi.restoreAllMocks());

  it('listConversations hits the BFF and normalizes the rows', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ conversations: [{ id: 'a', pinned: true }, { id: 'b' }] }));
    const out = await listConversations(25);
    const url = String(spy.mock.calls[0][0]);
    expect(url).toMatch(/^\/api\/assistant-conversations\?/);
    expect(url).toContain('limit=25');
    expect(out.map((c) => c.id)).toEqual(['a', 'b']);
    expect(out[0].pinned).toBe(true);
  });

  it('searchConversations encodes q + limit', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ conversations: [{ id: 'm' }], query: 'countrya' }));
    await searchConversations('countrya', 10);
    const url = new URL(String(spy.mock.calls[0][0]), 'http://localhost');
    expect(url.pathname).toBe('/api/assistant-conversations/search');
    expect(url.searchParams.get('q')).toBe('countrya');
    expect(url.searchParams.get('limit')).toBe('10');
  });

  it('getConversation hydrates the thread', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        id: 'c1',
        title: 'Brief',
        provider: 'auto',
        messages: [{ role: 'user', content: 'q' }],
      }),
    );
    const out = await getConversation('c1');
    expect(out.id).toBe('c1');
    expect(out.messages).toHaveLength(1);
  });

  it('getConversation throws on a payload without an id', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ messages: [] }));
    await expect(getConversation('missing')).rejects.toThrow(/not found/i);
  });

  it('patchConversation PATCHes title + pinned and returns the updated record', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ id: 'c1', title: 'Renamed', pinned: true, messages: [] }));
    const out = await patchConversation('c1', { title: 'Renamed', pinned: true });
    const [, init] = spy.mock.calls[0];
    expect((init as RequestInit).method).toBe('PATCH');
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({
      title: 'Renamed',
      pinned: true,
    });
    expect(out.title).toBe('Renamed');
    expect(out.pinned).toBe(true);
  });

  it('deleteConversation returns the deleted flag', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse({ deleted: true }));
    const ok = await deleteConversation('c1');
    expect((spy.mock.calls[0][1] as RequestInit).method).toBe('DELETE');
    expect(ok).toBe(true);
  });

  it('surfaces a friendly error when the BFF returns 500', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({ error: 'KG store unavailable' }, 500),
    );
    await expect(listConversations()).rejects.toThrow(/KG store unavailable/);
  });

  it('getAssistantStatus hits the status BFF and normalizes the snapshot', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        store: { backend: 'redis', reachable: true, conversationCount: 3 },
        runtime: { orchestrator: true, providerDefault: 'auto' },
        llm: { totals: { calls: 2, cost_usd: 0.01 }, byProvider: {}, byRole: {} },
      }),
    );
    const out = await getAssistantStatus();
    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-status');
    expect(out.store.backend).toBe('redis');
    expect(out.store.reachable).toBe(true);
    expect(out.store.conversationCount).toBe(3);
    expect(out.llm.totals.calls).toBe(2);
    expect(out.llm.totals.costUsd).toBe(0.01);
  });
});

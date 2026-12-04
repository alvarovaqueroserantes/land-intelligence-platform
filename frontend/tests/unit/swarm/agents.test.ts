/**
 * Developer Agent Console client — defensive narrowing + fetchers.
 *
 * Covers (a) `normalizeAgentsOverview` mapping the master → workflows → agents
 * hierarchy and dropping malformed rows, and (b) the fetchers hitting the BFF
 * (`/api/assistant-agents[...]`) with the right verbs/bodies and returning the
 * narrowed result.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  __test,
  clearAgentModel,
  getAgentsOverview,
  listAgentModels,
  setAgentModel,
} from '@/lib/api/agents';

const { normalizeAgentsOverview, normalizeAgentRow } = __test;

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

const OVERVIEW = {
  master: {
    label: 'Planner Master',
    description: 'Decomposes the task.',
    systemPrompt: 'You are the planner.',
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
          description: 'Queries the KG.',
          systemPrompt: 'You query the KG.',
          tools: ['kg_search', 'kg_stats'],
          defaultModel: 'deepseek-v4-pro',
          complexityDefault: 'normal',
          override: null,
          effectiveModel: 'deepseek-v4-pro',
        },
        { label: 'no name' }, // dropped — no name
      ],
    },
    { label: 'no name workflow' }, // dropped — no name
  ],
  availableModels: ['claude-opus-4-8', 'deepseek-v4-pro', 'deepseek-v4-flash', ''],
};

describe('normalizeAgentsOverview', () => {
  it('maps the master → workflows → agents hierarchy and drops malformed rows', () => {
    const out = normalizeAgentsOverview(OVERVIEW);
    expect(out.master.label).toBe('Planner Master');
    expect(out.master.model).toBe('claude-opus-4-8');
    // The keyless workflow + agent are dropped; blank models are dropped.
    expect(out.workflows).toHaveLength(1);
    expect(out.availableModels).toEqual(['claude-opus-4-8', 'deepseek-v4-pro', 'deepseek-v4-flash']);

    const wf = out.workflows[0];
    expect(wf.name).toBe('graph');
    expect(wf.agents).toHaveLength(1);
    expect(wf.agents[0]).toEqual({
      name: 'kg_analyst',
      label: 'KG Analyst',
      workflow: 'graph',
      description: 'Queries the KG.',
      systemPrompt: 'You query the KG.',
      tools: ['kg_search', 'kg_stats'],
      defaultModel: 'deepseek-v4-pro',
      complexityDefault: 'normal',
      override: null,
      effectiveModel: 'deepseek-v4-pro',
      // Phase 2 additive catalog fields (defaults when the payload omits them).
      tier: 'medium',
      role: '',
      kind: 'subagent',
      autonomy: 'hybrid',
      stage: null,
      system: 'assistant',
    });
  });

  it('coerces a partial agent row + carries a pinned override', () => {
    const row = normalizeAgentRow({
      name: 'research',
      override: 'claude-fable-5',
      complexityDefault: 'galaxy', // unknown → normal
      defaultModel: 'deepseek-v4-pro',
    });
    expect(row).not.toBeNull();
    expect(row!.label).toBe('research'); // defaults to name
    expect(row!.complexityDefault).toBe('normal');
    expect(row!.override).toBe('claude-fable-5');
    // effectiveModel falls back to defaultModel when omitted.
    expect(row!.effectiveModel).toBe('deepseek-v4-pro');
  });

  it('coerces a non-object payload to safe defaults', () => {
    const out = normalizeAgentsOverview(null);
    expect(out.master.label).toBe('Planner Master');
    expect(out.workflows).toEqual([]);
    expect(out.availableModels).toEqual([]);
  });
});

describe('agent console fetchers', () => {
  beforeEach(() => vi.restoreAllMocks());
  afterEach(() => vi.restoreAllMocks());

  it('getAgentsOverview hits the BFF and normalizes the hierarchy', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(jsonResponse(OVERVIEW));
    const out = await getAgentsOverview();
    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-agents');
    expect(out.workflows[0].agents[0].name).toBe('kg_analyst');
  });

  it('listAgentModels reads the models list from the BFF', async () => {
    const spy = vi
      .spyOn(globalThis, 'fetch')
      .mockResolvedValue(jsonResponse({ models: ['claude-opus-4-8', 'deepseek-v4-pro'] }));
    const out = await listAgentModels();
    expect(String(spy.mock.calls[0][0])).toBe('/api/assistant-agents/models');
    expect(out).toEqual(['claude-opus-4-8', 'deepseek-v4-pro']);
  });

  it('setAgentModel PATCHes { model } and returns the refreshed agent row', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        ok: true,
        agent: {
          name: 'kg_analyst',
          label: 'KG Analyst',
          workflow: 'graph',
          tools: [],
          defaultModel: 'deepseek-v4-pro',
          complexityDefault: 'normal',
          override: 'claude-fable-5',
          effectiveModel: 'claude-fable-5',
        },
      }),
    );
    const out = await setAgentModel('kg_analyst', 'claude-fable-5');
    const [url, init] = spy.mock.calls[0];
    expect(String(url)).toBe('/api/assistant-agents/kg_analyst');
    expect((init as RequestInit).method).toBe('PATCH');
    expect(JSON.parse((init as RequestInit).body as string)).toEqual({ model: 'claude-fable-5' });
    expect(out.override).toBe('claude-fable-5');
    expect(out.effectiveModel).toBe('claude-fable-5');
  });

  it('clearAgentModel DELETEs and returns the cleared row', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({
        ok: true,
        agent: {
          name: 'kg_analyst',
          label: 'KG Analyst',
          workflow: 'graph',
          tools: [],
          defaultModel: 'deepseek-v4-pro',
          complexityDefault: 'normal',
          override: null,
          effectiveModel: 'deepseek-v4-pro',
        },
      }),
    );
    const out = await clearAgentModel('kg_analyst');
    expect((spy.mock.calls[0][1] as RequestInit).method).toBe('DELETE');
    expect(out.override).toBeNull();
  });

  it('surfaces a friendly error when the BFF returns a 4xx with a message', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(
      jsonResponse({ error: "Model 'gpt-9' is not selectable." }, 400),
    );
    await expect(setAgentModel('kg_analyst', 'gpt-9')).rejects.toThrow(/not selectable/);
  });
});

/**
 * thinking — the pure view-model behind the Assistant's ChatGPT/Claude-style
 * "thinking" display.
 *
 * Covers (a) `thinkingFromStored` reconstructing the narrative reasoning from a
 * stored turn's `agentTrace` (plan strategy + agent rationale + subagent
 * objectives, attributed to their agent labels), (b) `summarizeThinking`
 * producing the collapsed-summary numbers, and (c) `appendThinking` trimming
 * blanks and respecting the defensive cap.
 */
import { describe, expect, it } from 'vitest';
import {
  appendThinking,
  summarizeThinking,
  thinkingFromStored,
  type ThinkingEntry,
} from '@/lib/swarm/thinking';
import type {
  ConversationAgentEvent,
  TurnToolStep,
} from '@/lib/api/conversations';

describe('thinkingFromStored', () => {
  it('returns [] for a turn with no reasoning structure', () => {
    expect(thinkingFromStored([])).toEqual([]);
  });

  it('rebuilds strategy, workflow rationale, and step objectives in order (hierarchical)', () => {
    const trace: ConversationAgentEvent[] = [
      {
        type: 'plan',
        strategy: 'Split across the graph and the market workflows.',
        workflows: [
          { workflow: 'graph', label: 'Graph', rationale: 'Owns the graph.' },
          { workflow: 'market', label: 'Market', rationale: 'Sizes the basin.' },
        ],
        steps: [
          {
            id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
            objective: 'Pull MY entities', complexity: 'normal', model: 'm',
          },
        ],
      },
      { type: 'workflow_start', workflow: 'graph', label: 'Graph' },
      {
        type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'normal', model: 'm',
      },
      { type: 'step_result', id: 's1', summary: 'done', artifacts: [] },
      { type: 'workflow_end', workflow: 'graph' },
    ];

    const entries = thinkingFromStored(trace);
    expect(entries.map((e) => e.kind)).toEqual(['strategy', 'agent', 'agent', 'subagent']);
    expect(entries[0]).toEqual({
      kind: 'strategy',
      text: 'Split across the graph and the market workflows.',
    });
    // Workflow rationale carries the workflow label.
    expect(entries[1]).toEqual({ kind: 'agent', text: 'Owns the graph.', agentLabel: 'Graph' });
    // Step objective is attributed to the agent label from the plan.
    expect(entries[3]).toEqual({
      kind: 'subagent',
      text: 'Pull MY entities',
      agentLabel: 'KG Analyst',
    });
  });

  it('rebuilds from a legacy flat plan (back-compat)', () => {
    const trace: ConversationAgentEvent[] = [
      {
        type: 'plan',
        strategy: 'Old split.',
        agents: [{ agent: 'kg_analyst', label: 'KG Analyst', rationale: 'Owns the graph.', subtasks: [] }],
      },
      { type: 'subagent_start', agent: 'kg_analyst', objective: 'Pull MY entities' },
    ];
    const entries = thinkingFromStored(trace);
    expect(entries.map((e) => e.kind)).toEqual(['strategy', 'agent', 'subagent']);
    expect(entries[2].agentLabel).toBe('KG Analyst');
  });

  it('skips a blank strategy and blank rationale', () => {
    const trace: ConversationAgentEvent[] = [
      {
        type: 'plan',
        strategy: '   ',
        workflows: [{ workflow: 'graph', label: 'Graph', rationale: '' }],
        steps: [
          {
            id: 's1', workflow: 'graph', agent: 'a', label: 'A',
            objective: '', complexity: 'normal', model: 'm',
          },
        ],
      },
    ];
    expect(thinkingFromStored(trace)).toEqual([]);
  });
});

describe('summarizeThinking', () => {
  it('rolls up seconds (rounded), agents, steps, and entry count', () => {
    const entries: ThinkingEntry[] = [
      { kind: 'strategy', text: 's' },
      { kind: 'subagent', text: 'o' },
    ];
    const steps: TurnToolStep[] = [
      { tool: 'kg_search', input: {}, summary: null, agent: 'a' },
      { tool: 'kg_stats', input: {}, summary: null, agent: 'a' },
      { tool: 'web', input: {}, summary: null, agent: 'b' },
    ];
    const summary = summarizeThinking(entries, steps, 2, 4.6);
    expect(summary).toEqual({ seconds: 5, agents: 2, steps: 3, entries: 2 });
  });

  it('reports null seconds when untimed', () => {
    expect(summarizeThinking([], { length: 0 }, 0, null).seconds).toBeNull();
  });
});

describe('appendThinking', () => {
  it('trims and drops blank entries', () => {
    expect(appendThinking([], { kind: 'thought', text: '   ' })).toEqual([]);
    expect(appendThinking([], { kind: 'thought', text: '  hi  ' })).toEqual([
      { kind: 'thought', text: 'hi' },
    ]);
  });

  it('caps the stream so a runaway can never grow unbounded', () => {
    let entries: ThinkingEntry[] = [];
    for (let i = 0; i < 250; i += 1) {
      entries = appendThinking(entries, { kind: 'thought', text: `t${i}` });
    }
    expect(entries.length).toBe(200);
  });
});

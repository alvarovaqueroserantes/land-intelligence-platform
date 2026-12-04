/**
 * swarmTree — the pure view-model behind the Assistant's Planner Master →
 * workflows → steps → tools visualisation.
 *
 * Covers (a) `treeFromPlan` seeding every workflow + step pending (with a
 * synthetic lane for a step whose workflow wasn't declared), (b) the live
 * folders (`withWorkflowStart` / `withStepStart` / tool call/result /
 * `withStepResult`), and (c) `buildSwarmTreeFromStored` rebuilding the tree from
 * a stored turn's hierarchical `agentTrace` + agent-stamped `toolSteps`,
 * returning null without a hierarchical `plan`.
 */
import { describe, expect, it } from 'vitest';
import {
  buildSwarmTreeFromStored,
  treeFromPlan,
  withStepResult,
  withStepStart,
  withTreeToolCall,
  withTreeToolResult,
  withWorkflowEnd,
  withWorkflowStart,
} from '@/lib/swarm/swarmTree';
import type {
  ConversationAgentEvent,
  TurnToolStep,
} from '@/lib/api/conversations';
import type { SwarmPlanStep, SwarmPlanWorkflow } from '@/lib/api/assistant';

const WORKFLOWS: SwarmPlanWorkflow[] = [
  { workflow: 'graph', label: 'Graph', rationale: 'Owns the cross-run graph.' },
  { workflow: 'market', label: 'Market', rationale: 'Owns market intel.' },
];

const STEPS: SwarmPlanStep[] = [
  {
    id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
    objective: 'Pull MY entities', complexity: 'normal', model: 'deepseek-v4-pro',
  },
  {
    id: 's2', workflow: 'market', agent: 'market_desk', label: 'Market Desk',
    objective: 'Size the basin', complexity: 'high', model: 'claude-fable-5',
  },
];

describe('tool-use id correlation (Phase F)', () => {
  function startedTree() {
    let tree = treeFromPlan('Split it up.', WORKFLOWS, STEPS);
    tree = withStepStart(tree, { id: 's1', workflow: 'graph', label: 'KG Analyst', model: 'deepseek-v4-pro' });
    return tree;
  }
  const toolsOf = (tree: ReturnType<typeof startedTree>) =>
    tree.workflows[0].steps[0].toolSteps;

  it('binds parallel same-name results to their call by id (out-of-order)', () => {
    let tree = startedTree();
    tree = withTreeToolCall(tree, 's1', 'kg_search', { q: 'A' }, 'call-A');
    tree = withTreeToolCall(tree, 's1', 'kg_search', { q: 'B' }, 'call-B');
    // Result for B arrives first, then A — each must bind to its own call.
    tree = withTreeToolResult(tree, 's1', 'kg_search', 'result-B', 'call-B');
    tree = withTreeToolResult(tree, 's1', 'kg_search', 'result-A', 'call-A');
    const tools = toolsOf(tree);
    const a = tools.find((t) => t.id === 'call-A');
    const b = tools.find((t) => t.id === 'call-B');
    expect(a?.summary).toBe('result-A');
    expect(b?.summary).toBe('result-B');
  });

  it('falls back to most-recent pending same-name step when no id is present', () => {
    let tree = startedTree();
    tree = withTreeToolCall(tree, 's1', 'kg_search', { q: '1' });
    tree = withTreeToolCall(tree, 's1', 'kg_search', { q: '2' });
    tree = withTreeToolResult(tree, 's1', 'kg_search', 'obs');
    const tools = toolsOf(tree);
    // The most-recent pending call (q:2) is resolved; the first stays pending.
    expect(tools[1].summary).toBe('obs');
    expect(tools[0].summary).toBeNull();
  });
});

describe('treeFromPlan', () => {
  it('seeds every workflow + step pending, in plan order', () => {
    const tree = treeFromPlan('Split it up.', WORKFLOWS, STEPS);
    expect(tree.strategy).toBe('Split it up.');
    expect(tree.workflows.map((w) => w.workflow)).toEqual(['graph', 'market']);
    const graph = tree.workflows[0];
    expect(graph.state).toBe('pending');
    expect(graph.rationale).toBe('Owns the cross-run graph.');
    expect(graph.steps).toHaveLength(1);
    expect(graph.steps[0]).toEqual({
      id: 's1',
      agent: 'kg_analyst',
      label: 'KG Analyst',
      objective: 'Pull MY entities',
      model: 'deepseek-v4-pro',
      complexity: 'normal',
      state: 'pending',
      toolSteps: [],
      result: null,
    });
  });

  it('creates a synthetic lane for a step whose workflow was not declared', () => {
    const orphan: SwarmPlanStep = {
      id: 'x1', workflow: 'unlisted', agent: 'a', label: 'A',
      objective: 'o', complexity: 'normal', model: 'm',
    };
    const tree = treeFromPlan('s', [], [orphan]);
    expect(tree.workflows.map((w) => w.workflow)).toEqual(['unlisted']);
    expect(tree.workflows[0].steps[0].id).toBe('x1');
  });
});

describe('live folders', () => {
  it('lights a workflow + step running, attaches tools + result, then closes', () => {
    let tree = treeFromPlan('s', WORKFLOWS, STEPS);

    tree = withWorkflowStart(tree, 'graph');
    expect(tree.workflows[0].state).toBe('running');

    tree = withStepStart(tree, {
      id: 's1', workflow: 'graph', label: 'KG Analyst',
      model: 'DeepSeek (deepseek-v4-pro)',
    });
    expect(tree.workflows[0].steps[0].state).toBe('running');
    // step_start refreshes the human model label over the plan's bare id.
    expect(tree.workflows[0].steps[0].model).toBe('DeepSeek (deepseek-v4-pro)');

    tree = withTreeToolCall(tree, 's1', 'kg_search', { country: 'MY' });
    expect(tree.workflows[0].steps[0].toolSteps[0]).toEqual({
      tool: 'kg_search', input: { country: 'MY' }, summary: null,
    });

    tree = withTreeToolResult(tree, 's1', 'kg_search', 'found 12');
    expect(tree.workflows[0].steps[0].toolSteps[0].summary).toBe('found 12');

    tree = withStepResult(tree, 's1', 'Found 12 MY entities.');
    expect(tree.workflows[0].steps[0].state).toBe('done');
    expect(tree.workflows[0].steps[0].result).toBe('Found 12 MY entities.');

    tree = withWorkflowEnd(tree, 'graph');
    expect(tree.workflows[0].state).toBe('done');
  });

  it('ignores tool events with no open step (cursor null)', () => {
    const tree = treeFromPlan('s', WORKFLOWS, STEPS);
    expect(withTreeToolCall(tree, null, 'kg_search', {})).toBe(tree);
    expect(withTreeToolResult(tree, null, 'kg_search', 'x')).toBe(tree);
  });
});

describe('buildSwarmTreeFromStored', () => {
  it('returns null for a turn with no hierarchical plan (non-swarm / legacy)', () => {
    const flat: ConversationAgentEvent[] = [
      { type: 'agent_start', agent: 'kg_analyst', label: 'KG Analyst', model: 'm' },
      { type: 'agent_end', agent: 'kg_analyst' },
    ];
    expect(buildSwarmTreeFromStored(flat, [])).toBeNull();
    // A legacy flat plan (agents, no steps) also degrades to null.
    const legacy: ConversationAgentEvent[] = [
      {
        type: 'plan',
        strategy: 'old',
        agents: [{ agent: 'kg_analyst', label: 'KG Analyst', rationale: '', subtasks: [] }],
      },
    ];
    expect(buildSwarmTreeFromStored(legacy, [])).toBeNull();
  });

  it('rebuilds a done tree and distributes agent-stamped steps into the step', () => {
    const trace: ConversationAgentEvent[] = [
      { type: 'plan', strategy: 'Split it up.', workflows: WORKFLOWS, steps: STEPS },
      { type: 'workflow_start', workflow: 'graph', label: 'Graph' },
      {
        type: 'step_start', id: 's1', workflow: 'graph', agent: 'kg_analyst', label: 'KG Analyst',
        objective: 'Pull MY entities', complexity: 'normal', model: 'DeepSeek (deepseek-v4-pro)',
      },
      { type: 'step_result', id: 's1', summary: 'Found 12.', artifacts: [] },
      { type: 'workflow_end', workflow: 'graph' },
      { type: 'workflow_start', workflow: 'market', label: 'Market' },
      {
        type: 'step_start', id: 's2', workflow: 'market', agent: 'market_desk', label: 'Market Desk',
        objective: 'Size the basin', complexity: 'high', model: 'Claude (claude-fable-5)',
      },
      { type: 'step_result', id: 's2', summary: 'Growing.', artifacts: [] },
      { type: 'workflow_end', workflow: 'market' },
    ];
    const steps: TurnToolStep[] = [
      { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12', agent: 'kg_analyst' },
      { tool: 'web_evidence', input: { q: 'biogas' }, summary: 'demand up', agent: 'market_desk' },
    ];

    const tree = buildSwarmTreeFromStored(trace, steps)!;
    expect(tree.strategy).toBe('Split it up.');

    const graph = tree.workflows[0];
    expect(graph.state).toBe('done');
    const s1 = graph.steps[0];
    expect(s1.state).toBe('done');
    expect(s1.model).toBe('DeepSeek (deepseek-v4-pro)');
    expect(s1.result).toBe('Found 12.');
    expect(s1.toolSteps).toEqual([
      { tool: 'kg_search', input: { country: 'MY' }, summary: 'found 12' },
    ]);
    expect(tree.workflows[1].steps[0].toolSteps[0].tool).toBe('web_evidence');
    expect(tree.workflows[1].steps[0].result).toBe('Growing.');
  });

  it('marks every step done even when only a plan was persisted (degraded mid-run)', () => {
    const trace: ConversationAgentEvent[] = [
      { type: 'plan', strategy: 's', workflows: WORKFLOWS, steps: STEPS },
    ];
    const tree = buildSwarmTreeFromStored(trace, [])!;
    expect(tree.workflows.every((w) => w.state === 'done')).toBe(true);
    expect(tree.workflows.flatMap((w) => w.steps).every((s) => s.state === 'done')).toBe(true);
  });
});

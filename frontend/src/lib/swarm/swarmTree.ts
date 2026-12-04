/**
 * Swarm tree view-model — the shared shape behind the Assistant's live + stored
 * "Planner Master → workflows → steps → tools" visualisation.
 *
 * The hook folds streamed `plan` / `workflow_start` / `step_start` / tool /
 * `step_result` / `workflow_end` events into a `SwarmTree`; the RunTraceDrawer
 * rebuilds the same shape from a stored turn's `agentTrace` + `toolSteps`. Both
 * render it through `<SwarmTreePanel/>`, so the live and resumed views match.
 *
 * The model is intentionally additive and absent outside swarm mode: a turn
 * with no `plan` event carries no `SwarmTree` and renders exactly as before.
 * A pre-hierarchy stored turn (which only persisted `agent_start`/`agent_end`)
 * rebuilds to null and degrades to the flat agent timeline.
 */
import type { SwarmPlanStep, SwarmPlanWorkflow, SwarmStepComplexity } from '@/lib/api/assistant';
import type {
  ConversationAgentEvent,
  TurnToolStep,
} from '@/lib/api/conversations';

/** Run state of a node in the live tree. */
export type SwarmNodeState = 'pending' | 'running' | 'done';

/** One tool call attributed to a step (mirrors the chat's tool steps). */
export interface SwarmToolStep {
  tool: string;
  input: Record<string, unknown>;
  summary: string | null;
  /** Provider-native tool-use id — correlates parallel same-name calls. Optional. */
  id?: string;
}

/** One step: a single agent working one objective inside a workflow. */
export interface SwarmStep {
  id: string;
  /** The agent id running this step. */
  agent: string;
  /** The agent's display label. */
  label: string;
  /** The single objective this step works. */
  objective: string;
  /** The resolved model for this step (id from `plan`, human label from `step_start`). */
  model: string;
  /** Compute weight — drives the model badge tone. */
  complexity: SwarmStepComplexity;
  state: SwarmNodeState;
  /** Tool calls this step made, in call order. */
  toolSteps: SwarmToolStep[];
  /** The step's result summary, once `step_result` arrives. */
  result: string | null;
}

/** One workflow lane and its steps. */
export interface SwarmWorkflowNode {
  workflow: string;
  label: string;
  rationale: string;
  state: SwarmNodeState;
  steps: SwarmStep[];
}

/** The full Planner-Master-rooted tree for one assistant turn. */
export interface SwarmTree {
  strategy: string;
  workflows: SwarmWorkflowNode[];
}

/** Seed a step node from a planned step (idle until `step_start`). */
export function seedStep(plan: SwarmPlanStep): SwarmStep {
  return {
    id: plan.id,
    agent: plan.agent,
    label: plan.label,
    objective: plan.objective,
    model: plan.model,
    complexity: plan.complexity,
    state: 'pending',
    toolSteps: [],
    result: null,
  };
}

/**
 * Build the initial tree from a `plan` event (all nodes pending). Workflows
 * referenced only by a step (not declared in `workflows`) get a synthetic lane
 * so no step is orphaned; steps keep their planned order within each lane.
 */
export function treeFromPlan(
  strategy: string,
  workflows: SwarmPlanWorkflow[],
  steps: SwarmPlanStep[],
): SwarmTree {
  const lanes = new Map<string, SwarmWorkflowNode>();
  const order: string[] = [];
  for (const w of workflows) {
    if (lanes.has(w.workflow)) continue;
    lanes.set(w.workflow, {
      workflow: w.workflow,
      label: w.label,
      rationale: w.rationale,
      state: 'pending',
      steps: [],
    });
    order.push(w.workflow);
  }
  for (const s of steps) {
    let lane = lanes.get(s.workflow);
    if (!lane) {
      lane = {
        workflow: s.workflow,
        label: s.workflow || 'Workflow',
        rationale: '',
        state: 'pending',
        steps: [],
      };
      lanes.set(s.workflow, lane);
      order.push(s.workflow);
    }
    lane.steps.push(seedStep(s));
  }
  return { strategy, workflows: order.map((id) => lanes.get(id)!) };
}

/** Patch one workflow lane in the tree (immutable). */
function withWorkflow(
  tree: SwarmTree,
  workflow: string,
  patch: (node: SwarmWorkflowNode) => SwarmWorkflowNode,
): SwarmTree {
  return {
    ...tree,
    workflows: tree.workflows.map((w) => (w.workflow === workflow ? patch(w) : w)),
  };
}

/** Mark a workflow lane running. */
export function withWorkflowStart(tree: SwarmTree, workflow: string): SwarmTree {
  return withWorkflow(tree, workflow, (w) => ({ ...w, state: 'running' }));
}

/** Mark a workflow lane done. */
export function withWorkflowEnd(tree: SwarmTree, workflow: string): SwarmTree {
  return withWorkflow(tree, workflow, (w) => ({ ...w, state: 'done' }));
}

/**
 * Open a step: mark it running and refresh its agent label / human model label
 * from the `step_start` event (the plan only had the resolved model id). Marks
 * the owning workflow lane running too. Idempotent on already-running steps.
 */
export function withStepStart(
  tree: SwarmTree,
  step: { id: string; workflow: string; label: string; model: string },
): SwarmTree {
  return withWorkflow(tree, step.workflow, (w) => ({
    ...w,
    state: 'running',
    steps: w.steps.map((s) =>
      s.id === step.id
        ? { ...s, state: 'running', label: step.label || s.label, model: step.model || s.model }
        : s,
    ),
  }));
}

/** Resolve a step: mark it done and attach its result summary. */
export function withStepResult(tree: SwarmTree, id: string, summary: string): SwarmTree {
  return {
    ...tree,
    workflows: tree.workflows.map((w) => ({
      ...w,
      steps: w.steps.map((s) =>
        s.id === id ? { ...s, state: 'done', result: summary || s.result } : s,
      ),
    })),
  };
}

/** Append a pending tool step to the open (running) step under the cursor. */
export function withTreeToolCall(
  tree: SwarmTree,
  stepId: string | null,
  tool: string,
  input: Record<string, unknown>,
  id?: string,
): SwarmTree {
  if (!stepId) return tree;
  const toolStep: SwarmToolStep = { tool, input, summary: null, ...(id ? { id } : {}) };
  return {
    ...tree,
    workflows: tree.workflows.map((w) => ({
      ...w,
      steps: w.steps.map((s) =>
        s.id === stepId ? { ...s, toolSteps: [...s.toolSteps, toolStep] } : s,
      ),
    })),
  };
}

/**
 * Resolve a pending tool step under the open step. Prefers `id`-correlation
 * (parallel native tool calls); falls back to the most-recent pending same-name
 * step (the structured-output path carries no id).
 */
export function withTreeToolResult(
  tree: SwarmTree,
  stepId: string | null,
  tool: string,
  summary: string,
  id?: string,
): SwarmTree {
  if (!stepId) return tree;
  return {
    ...tree,
    workflows: tree.workflows.map((w) => ({
      ...w,
      steps: w.steps.map((s) => {
        if (s.id !== stepId) return s;
        const steps = [...s.toolSteps];
        let matched = -1;
        if (id) {
          for (let i = steps.length - 1; i >= 0; i -= 1) {
            if (steps[i].id === id && steps[i].summary == null) {
              matched = i;
              break;
            }
          }
        }
        if (matched < 0) {
          for (let i = steps.length - 1; i >= 0; i -= 1) {
            if (steps[i].tool === tool && steps[i].summary == null) {
              matched = i;
              break;
            }
          }
        }
        if (matched >= 0) {
          steps[matched] = { ...steps[matched], summary };
          return { ...s, toolSteps: steps };
        }
        return s;
      }),
    })),
  };
}

/**
 * Rebuild a `SwarmTree` from a stored turn — the persisted `agentTrace`
 * (`plan` + `workflow_*` + `step_*` boundaries) plus the `toolSteps`. Returns
 * null when the turn carried no hierarchical `plan` boundary (a non-swarm turn,
 * or a pre-hierarchy swarm turn that only persisted agent boundaries — both
 * degrade to the flat agent timeline).
 *
 * Stored tool steps carry an `agent` (not a step id), so they're distributed
 * across that agent's steps in stored order: each `step_start`/`step_result`
 * pair claims the next slice of its agent's remaining steps.
 */
export function buildSwarmTreeFromStored(
  agentTrace: ConversationAgentEvent[],
  toolSteps: TurnToolStep[],
): SwarmTree | null {
  // The hierarchical plan persists `steps`; a legacy plan has only `agents`.
  const plan = agentTrace.find(
    (e): e is Extract<ConversationAgentEvent, { type: 'plan'; steps: SwarmPlanStep[] }> =>
      e.type === 'plan' && 'steps' in e && e.steps.length > 0,
  );
  if (!plan) return null;

  const tree = treeFromPlan(plan.strategy, plan.workflows, plan.steps);
  // Index steps by id (for direct fill) and queue tool steps by agent.
  const stepById = new Map<string, SwarmStep>();
  for (const w of tree.workflows) for (const s of w.steps) stepById.set(s.id, s);

  const stepsByAgent = new Map<string, TurnToolStep[]>();
  for (const ts of toolSteps) {
    if (!ts.agent) continue;
    const list = stepsByAgent.get(ts.agent) ?? [];
    list.push(ts);
    stepsByAgent.set(ts.agent, list);
  }
  const cursorByAgent = new Map<string, number>();

  for (const ev of agentTrace) {
    if (ev.type === 'workflow_start' || ev.type === 'workflow_end') {
      const lane = tree.workflows.find((w) => w.workflow === ev.workflow);
      if (lane) lane.state = 'done'; // stored turn is complete by definition
    } else if (ev.type === 'step_start') {
      const step = stepById.get(ev.id);
      if (step) {
        step.state = 'done';
        step.label = ev.label || step.label;
        step.model = ev.model || step.model;
        // Drain this agent's next slice of tool steps into the step.
        const list = stepsByAgent.get(ev.agent) ?? [];
        const cursor = cursorByAgent.get(ev.agent) ?? 0;
        for (let i = cursor; i < list.length; i += 1) {
          step.toolSteps.push({
            tool: list[i].tool,
            input: list[i].input,
            summary: list[i].summary,
          });
        }
        cursorByAgent.set(ev.agent, list.length);
      }
    } else if (ev.type === 'step_result') {
      const step = stepById.get(ev.id);
      if (step) {
        step.state = 'done';
        step.result = ev.summary || step.result;
      }
    }
  }

  // Mark every lane done (a stored turn is complete) and any unseen step done.
  for (const w of tree.workflows) {
    w.state = 'done';
    for (const s of w.steps) if (s.state !== 'done') s.state = 'done';
  }

  return tree;
}

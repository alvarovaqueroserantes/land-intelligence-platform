'use client';

/**
 * useAssistantChat — drives the /swarm Assistant tab.
 *
 * Holds the full message thread plus the in-flight assistant turn, which
 * accumulates streamed tokens, a tool-step timeline (grouped by the specialist
 * agent that ran them), artifact cards, and citations as SSE frames arrive.
 * `send(text)` POSTs the running `messages` + `provider` + `conversationId` to
 * the BFF (`/api/assistant-chat`), reads the streamed body with a `TextDecoder`
 * + the shared SSE parser, and folds each typed event into the active turn.
 * `stop()` aborts via an `AbortController` and keeps whatever has streamed.
 *
 * Persistence: the server emits a `conversation` event first on a new thread;
 * the hook adopts that id and surfaces it via `onConversationIdChange` so the
 * caller can mirror it to the URL (`?c=`) for resume-on-reload.
 * `loadConversation(id)` hydrates the thread from the CRUD API;
 * `newConversation()` clears it.
 *
 * Mirrors the resilience posture of `usePipelineStatusStream` (out-of-order
 * safety, cleanup on unmount, non-fatal error surface).
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import {
  createAssistantSSEParser,
  readArtifactProvenanceHint,
  type AssistantArtifact,
  type AssistantCitation,
  type AssistantMessage,
  type AssistantProvider,
  type AssistantSSEEvent,
  type AssistantToolCallEvent,
  type AssistantToolResultEvent,
  type ArtifactProvenanceHint,
} from '@/lib/api/assistant';
import { getConversation, type Turn } from '@/lib/api/conversations';
import { toErrorMessage } from '@/lib/api/errors';
import {
  buildSwarmTreeFromStored,
  treeFromPlan,
  withStepResult,
  withStepStart,
  withTreeToolCall,
  withTreeToolResult,
  withWorkflowEnd,
  withWorkflowStart,
  type SwarmTree,
} from '@/lib/swarm/swarmTree';
import {
  appendThinking,
  thinkingFromStored,
  type ThinkingEntry,
} from '@/lib/swarm/thinking';

export type { ThinkingEntry } from '@/lib/swarm/thinking';

/** One step in the quiet tool-call timeline of an assistant turn. */
export interface AssistantToolStep {
  tool: string;
  input: Record<string, unknown>;
  /** First line of the observation, once the result frame arrives. */
  summary: string | null;
  /** The specialist agent that ran this step (multi-agent mode), else null. */
  agent: string | null;
  /** Provider-native tool-use id — correlates parallel same-name calls. Optional. */
  id?: string;
}

/** A specialist agent observed in the orchestration timeline. */
export interface AssistantAgentInfo {
  agent: string;
  label: string;
  model: string;
}

/** A rendered conversation turn (user or assistant). */
export interface AssistantThreadMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  /** Assistant-only: the tool-call timeline, in call order (agent-stamped). */
  toolSteps: AssistantToolStep[];
  /** Assistant-only: specialist registry, keyed by agent id (label + model). */
  agents: Record<string, AssistantAgentInfo>;
  /** Assistant-only: agent ids in first-seen order (timeline group order). */
  agentOrder: string[];
  /**
   * Assistant-only: the lead planner → agents → subagents → tools tree, when
   * the turn streamed a `plan` (swarm mode). Null in multi/single mode — the
   * turn then renders exactly as the supervisor timeline.
   */
  swarm: SwarmTree | null;
  /**
   * Assistant-only: the narrative reasoning stream (plan strategy, agent
   * rationale, subagent objectives, and `thought` lines) that arrives BEFORE
   * the answer tokens — the ChatGPT/Claude-style "thinking". Empty for a turn
   * that answered directly. Complementary to `swarm` (the structured tree).
   */
  thinking: ThinkingEntry[];
  /** Assistant-only: epoch ms when the turn began, for the "thought for Ns" summary. */
  thinkingStartedAt: number;
  /**
   * Assistant-only: epoch ms when the first answer token arrived (thinking
   * ended), or null while still reasoning / if the turn never produced tokens.
   */
  thinkingEndedAt: number | null;
  /** Assistant-only: chart/graph/report cards, in arrival order. */
  artifacts: AssistantArtifact[];
  /**
   * Assistant-only: per-artifact tool provenance (`{tool, params}` or null),
   * index-aligned with `artifacts`. Drives the inline "refresh in place"
   * controls; null where the backend reported no tool hint.
   */
  artifactProvenance: Array<ArtifactProvenanceHint | null>;
  /** Assistant-only: grounding sources. */
  citations: AssistantCitation[];
  /** True while this turn is still streaming. */
  streaming: boolean;
  /** Assistant-only: a non-fatal error surfaced mid-turn. */
  error: string | null;
}

export interface UseAssistantChatReturn {
  messages: AssistantThreadMessage[];
  send: (text: string) => void;
  stop: () => void;
  busy: boolean;
  provider: AssistantProvider;
  setProvider: (provider: AssistantProvider) => void;
  /** A connection-level error (request failed before any frame). */
  error: string | null;
  /** The active conversation id (null on a fresh, unsaved thread). */
  conversationId: string | null;
  /** Replace the thread with a stored conversation (resume). */
  loadConversation: (id: string) => Promise<void>;
  /** Clear the thread and start a fresh conversation (only when idle). */
  newConversation: () => void;
  /** True while a stored conversation is being hydrated. */
  loadingConversation: boolean;
  /** Clears the thread (alias of newConversation; kept for compatibility). */
  reset: () => void;
}

export interface UseAssistantChatOptions {
  initialProvider?: AssistantProvider;
  /** Resume target — when set on mount, the hook hydrates that conversation. */
  initialConversationId?: string | null;
  /** Notified whenever the active conversation id changes (URL mirroring). */
  onConversationIdChange?: (id: string | null) => void;
}

let idCounter = 0;
function nextId(prefix: string): string {
  idCounter += 1;
  return `${prefix}-${Date.now()}-${idCounter}`;
}

function emptyAssistantTurn(id: string): AssistantThreadMessage {
  return {
    id,
    role: 'assistant',
    content: '',
    toolSteps: [],
    agents: {},
    agentOrder: [],
    swarm: null,
    thinking: [],
    thinkingStartedAt: Date.now(),
    thinkingEndedAt: null,
    artifacts: [],
    artifactProvenance: [],
    citations: [],
    streaming: true,
    error: null,
  };
}

/** Recover a refreshable-tool provenance hint from a stored artifact's raw payload. */
function provenanceFromStored(
  artifact: AssistantArtifact,
): ArtifactProvenanceHint | null {
  return 'raw' in artifact ? readArtifactProvenanceHint(artifact.raw) : null;
}

/** Build the in-flight assistant turn shape from a stored `Turn`. */
function assistantTurnFromStored(turn: Turn): AssistantThreadMessage {
  const agents: Record<string, AssistantAgentInfo> = {};
  const agentOrder: string[] = [];
  for (const ev of turn.agentTrace) {
    if (ev.type === 'agent_start' && !agents[ev.agent]) {
      agents[ev.agent] = { agent: ev.agent, label: ev.label, model: ev.model };
      agentOrder.push(ev.agent);
    }
  }
  return {
    id: nextId('assistant'),
    role: 'assistant',
    content: turn.content,
    toolSteps: turn.toolSteps.map((s) => ({
      tool: s.tool,
      input: s.input,
      summary: s.summary,
      agent: s.agent,
    })),
    agents,
    agentOrder,
    // Rebuild the swarm tree from the persisted plan + boundaries + steps (null
    // when the stored turn carried no `plan` — i.e. a non-swarm turn).
    swarm: buildSwarmTreeFromStored(turn.agentTrace, turn.toolSteps),
    // Reconstruct the narrative reasoning from the persisted plan + boundaries
    // (`thought` events are ephemeral). A stored turn is complete, so it renders
    // collapsed: started === ended (no live duration to show).
    thinking: thinkingFromStored(turn.agentTrace),
    thinkingStartedAt: 0,
    thinkingEndedAt: 0,
    artifacts: turn.artifacts,
    artifactProvenance: turn.artifacts.map(provenanceFromStored),
    citations: turn.citations,
    streaming: false,
    error: null,
  };
}

function userTurnFromStored(turn: Turn): AssistantThreadMessage {
  return {
    id: nextId('user'),
    role: 'user',
    content: turn.content,
    toolSteps: [],
    agents: {},
    agentOrder: [],
    swarm: null,
    thinking: [],
    thinkingStartedAt: 0,
    thinkingEndedAt: 0,
    artifacts: [],
    artifactProvenance: [],
    citations: [],
    streaming: false,
    error: null,
  };
}

/**
 * The orchestration position currently open, for stamping events into the live
 * tree + the flat timeline:
 *   • `stepId`   — the swarm step open now (`step_start`→`step_result`); tool
 *                  calls + thoughts attach to it in the hierarchical tree.
 *   • `agent`    — the agent currently running (swarm `step_start` OR legacy
 *                  multi-mode `agent_start`); stamps the flat `toolSteps`.
 */
interface SwarmFoldCursor {
  stepId: string | null;
  agent: string | null;
}

/**
 * Fold one SSE event into the in-flight assistant turn (pure). `cursor` carries
 * the swarm step + agent currently running so each tool step is stamped with
 * its owning agent for the grouped flat timeline AND mirrored into the live
 * hierarchical swarm tree (Planner Master → workflows → steps → tools).
 */
function applyEvent(
  turn: AssistantThreadMessage,
  event: AssistantSSEEvent,
  cursor: SwarmFoldCursor,
): AssistantThreadMessage {
  const activeAgent = cursor.agent;
  // Resolve the label of the agent owning this event, for thinking attribution.
  const activeAgentLabel = activeAgent ? turn.agents[activeAgent]?.label : undefined;
  switch (event.type) {
    case 'token': {
      // The first answer token closes the thinking phase (collapse trigger).
      const thinkingEndedAt =
        turn.thinkingEndedAt == null && turn.content.length === 0
          ? Date.now()
          : turn.thinkingEndedAt;
      return { ...turn, content: turn.content + event.text, thinkingEndedAt };
    }
    case 'plan': {
      // The Planner Master's decomposition — seed the tree (idempotent: first
      // wins) and narrate the strategy + each workflow's rationale + each step's
      // objective into the thinking stream.
      if (turn.swarm) return turn;
      let thinking = turn.thinking;
      if (event.strategy.trim()) {
        thinking = appendThinking(thinking, { kind: 'strategy', text: event.strategy });
      }
      for (const w of event.workflows) {
        if (w.rationale.trim()) {
          thinking = appendThinking(thinking, {
            kind: 'agent',
            text: w.rationale,
            agentLabel: w.label,
          });
        }
      }
      for (const s of event.steps) {
        if (s.objective.trim()) {
          thinking = appendThinking(thinking, {
            kind: 'subagent',
            text: s.objective,
            agentLabel: s.label,
          });
        }
      }
      return {
        ...turn,
        swarm: treeFromPlan(event.strategy, event.workflows, event.steps),
        thinking,
      };
    }
    case 'workflow_start':
      return turn.swarm
        ? { ...turn, swarm: withWorkflowStart(turn.swarm, event.workflow) }
        : turn;
    case 'workflow_end':
      return turn.swarm
        ? { ...turn, swarm: withWorkflowEnd(turn.swarm, event.workflow) }
        : turn;
    case 'step_start': {
      const swarm = turn.swarm ? withStepStart(turn.swarm, event) : turn.swarm;
      // Register the step's agent (label + model) so in-step thoughts + the flat
      // timeline can attribute work to it (swarm mode emits no `agent_start`).
      const agents = turn.agents[event.agent]
        ? turn.agents
        : { ...turn.agents, [event.agent]: { agent: event.agent, label: event.label, model: event.model } };
      const agentOrder = turn.agents[event.agent]
        ? turn.agentOrder
        : [...turn.agentOrder, event.agent];
      return { ...turn, swarm, agents, agentOrder };
    }
    case 'step_result': {
      const swarm = turn.swarm ? withStepResult(turn.swarm, event.id, event.summary) : turn.swarm;
      // A step_result may carry artifacts produced by that step (the renderer
      // draws what it knows; unknown types pass through gracefully).
      if (event.artifacts.length === 0) {
        return swarm === turn.swarm ? turn : { ...turn, swarm };
      }
      return {
        ...turn,
        swarm,
        artifacts: [...turn.artifacts, ...event.artifacts],
        artifactProvenance: [...turn.artifactProvenance, ...event.artifacts.map(() => null)],
      };
    }
    case 'thought':
      // A free-form reasoning line (planner or step) — narrate it, stamped with
      // the agent currently running when there is one.
      return {
        ...turn,
        thinking: appendThinking(turn.thinking, {
          kind: 'thought',
          text: event.text,
          agentLabel: activeAgentLabel,
        }),
      };
    case 'agent_start': {
      // Legacy multi-mode supervisor boundary — registers the specialist for the
      // flat timeline. (Swarm mode uses step_start, not agent_start.)
      const agents = turn.agents[event.agent]
        ? turn.agents
        : { ...turn.agents, [event.agent]: { agent: event.agent, label: event.label, model: event.model } };
      const agentOrder = turn.agents[event.agent]
        ? turn.agentOrder
        : [...turn.agentOrder, event.agent];
      return { ...turn, agents, agentOrder };
    }
    case 'agent_end':
      // Boundary — registry/order already recorded; nothing else to fold.
      return turn;
    case 'subagent_start':
      // Legacy boundary — narrate the objective so an old-shape stream still
      // reads. The hierarchical tree is driven by step events, not this.
      return event.objective.trim()
        ? {
            ...turn,
            thinking: appendThinking(turn.thinking, {
              kind: 'subagent',
              text: event.objective,
              agentLabel: turn.agents[event.agent]?.label ?? event.agent,
            }),
          }
        : turn;
    case 'subagent_end':
      return turn;
    case 'tool_call': {
      const call = event as AssistantToolCallEvent;
      const step: AssistantToolStep = {
        tool: call.tool,
        input: call.input,
        summary: null,
        agent: activeAgent,
        ...(call.id ? { id: call.id } : {}),
      };
      const swarm = turn.swarm
        ? withTreeToolCall(turn.swarm, cursor.stepId, step.tool, step.input, call.id)
        : turn.swarm;
      return { ...turn, toolSteps: [...turn.toolSteps, step], swarm };
    }
    case 'tool_result': {
      const result = event as AssistantToolResultEvent;
      const swarm = turn.swarm
        ? withTreeToolResult(turn.swarm, cursor.stepId, result.tool, result.summary, result.id)
        : turn.swarm;
      // Prefer id-correlation (parallel native tool calls); fall back to the
      // most-recent pending same-name step (structured-output path has no id).
      const steps = [...turn.toolSteps];
      let matched = -1;
      if (result.id) {
        for (let i = steps.length - 1; i >= 0; i -= 1) {
          if (steps[i].id === result.id && steps[i].summary == null) {
            matched = i;
            break;
          }
        }
      }
      if (matched < 0) {
        for (let i = steps.length - 1; i >= 0; i -= 1) {
          if (steps[i].tool === result.tool && steps[i].summary == null) {
            matched = i;
            break;
          }
        }
      }
      if (matched >= 0) {
        steps[matched] = { ...steps[matched], summary: result.summary };
        return { ...turn, toolSteps: steps, swarm };
      }
      // No matching pending call — record a standalone step so nothing is lost.
      return {
        ...turn,
        toolSteps: [
          ...steps,
          {
            tool: result.tool,
            input: {},
            summary: result.summary,
            agent: activeAgent,
            ...(result.id ? { id: result.id } : {}),
          },
        ],
        swarm,
      };
    }
    case 'artifact':
      return {
        ...turn,
        artifacts: [...turn.artifacts, event.artifact],
        artifactProvenance: [...turn.artifactProvenance, event.provenance],
      };
    case 'citations':
      return { ...turn, citations: event.citations };
    case 'error':
      return { ...turn, error: event.message };
    case 'conversation':
    case 'done':
    default:
      return turn;
  }
}

export function useAssistantChat(
  initial?: AssistantProvider | UseAssistantChatOptions,
): UseAssistantChatReturn {
  // Back-compat: the original signature took just a provider string.
  const opts: UseAssistantChatOptions =
    typeof initial === 'string' ? { initialProvider: initial } : initial ?? {};
  const { initialProvider = 'auto', initialConversationId = null, onConversationIdChange } = opts;

  const [messages, setMessages] = useState<AssistantThreadMessage[]>([]);
  const [busy, setBusy] = useState(false);
  const [provider, setProvider] = useState<AssistantProvider>(initialProvider);
  const [error, setError] = useState<string | null>(null);
  const [conversationId, setConversationIdState] = useState<string | null>(initialConversationId);
  const [loadingConversation, setLoadingConversation] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const mountedRef = useRef(true);
  const conversationIdRef = useRef<string | null>(initialConversationId);
  const onConversationIdChangeRef = useRef(onConversationIdChange);
  onConversationIdChangeRef.current = onConversationIdChange;
  // Mirror the latest thread so `send` can build the request payload without
  // adding `messages` to its dependency list (keeps the callback stable).
  const messagesRef = useRef<AssistantThreadMessage[]>([]);
  messagesRef.current = messages;
  // Token to drop a stale `loadConversation` if a newer load/new is requested.
  const loadTokenRef = useRef(0);

  const setConversationId = useCallback((id: string | null) => {
    if (conversationIdRef.current === id) return;
    conversationIdRef.current = id;
    setConversationIdState(id);
    onConversationIdChangeRef.current?.(id);
  }, []);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      abortRef.current?.abort();
    };
  }, []);

  const finalizeTurn = useCallback((turnId: string) => {
    setMessages((prev) =>
      prev.map((m) =>
        m.id === turnId
          ? { ...m, streaming: false, thinkingEndedAt: m.thinkingEndedAt ?? Date.now() }
          : m,
      ),
    );
  }, []);

  const send = useCallback(
    (text: string) => {
      const trimmed = text.trim();
      if (!trimmed || busy) return;

      setError(null);
      const userTurn: AssistantThreadMessage = {
        id: nextId('user'),
        role: 'user',
        content: trimmed,
        toolSteps: [],
        agents: {},
        agentOrder: [],
        swarm: null,
        thinking: [],
        thinkingStartedAt: 0,
        thinkingEndedAt: 0,
        artifacts: [],
        artifactProvenance: [],
        citations: [],
        streaming: false,
        error: null,
      };
      const assistantTurn = emptyAssistantTurn(nextId('assistant'));

      // Build the wire payload from the prior thread + this user turn.
      const wireMessages: AssistantMessage[] = [
        ...messagesRef.current.map((m) => ({ role: m.role, content: m.content })),
        { role: 'user' as const, content: trimmed },
      ];
      const sentConversationId = conversationIdRef.current;

      setMessages((prev) => [...prev, userTurn, assistantTurn]);
      setBusy(true);

      const controller = new AbortController();
      abortRef.current = controller;

      void (async () => {
        const parser = createAssistantSSEParser();
        // The step + agent currently running, tracked across folds for flat-step
        // grouping and live swarm-tree attribution. Swarm mode opens a step with
        // `step_start` (carrying its agent); legacy multi mode uses `agent_start`.
        let activeStepId: string | null = null;
        let activeAgent: string | null = null;
        const fold = (event: AssistantSSEEvent) => {
          if (event.type === 'conversation') {
            setConversationId(event.id);
            return;
          }
          if (event.type === 'step_start') {
            activeStepId = event.id;
            activeAgent = event.agent;
          }
          if (event.type === 'agent_start') activeAgent = event.agent;
          // Snapshot the cursor so the fold sees the state at this event.
          const cursor: SwarmFoldCursor = { stepId: activeStepId, agent: activeAgent };
          if (event.type === 'step_result' && activeStepId === event.id) {
            activeStepId = null;
            activeAgent = null;
          }
          if (event.type === 'agent_end' && activeAgent === event.agent) {
            activeAgent = null;
          }
          setMessages((prev) =>
            prev.map((m) =>
              m.id === assistantTurn.id ? applyEvent(m, event, cursor) : m,
            ),
          );
        };

        try {
          const response = await fetch('/api/assistant-chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              messages: wireMessages,
              provider,
              ...(sentConversationId ? { conversationId: sentConversationId } : {}),
            }),
            signal: controller.signal,
          });

          if (!response.ok || !response.body) {
            const payload = await response.json().catch(() => null);
            const message =
              (payload && typeof payload === 'object' && 'error' in payload
                ? String((payload as { error: unknown }).error)
                : null) ?? `Assistant request failed (${response.status})`;
            if (mountedRef.current) {
              setError(message);
              fold({ type: 'error', message });
            }
            return;
          }

          const reader = response.body.getReader();
          const decoder = new TextDecoder();
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            const chunk = decoder.decode(value, { stream: true });
            for (const event of parser.push(chunk)) {
              if (!mountedRef.current) return;
              fold(event);
            }
          }
          for (const event of parser.flush()) {
            if (!mountedRef.current) return;
            fold(event);
          }
        } catch (err) {
          // Abort is a user action, not an error.
          if (controller.signal.aborted) return;
          const message = err instanceof Error ? err.message : 'Assistant stream failed';
          if (mountedRef.current) {
            setError(message);
            fold({ type: 'error', message });
          }
        } finally {
          if (mountedRef.current) {
            finalizeTurn(assistantTurn.id);
            setBusy(false);
          }
          if (abortRef.current === controller) abortRef.current = null;
        }
      })();
    },
    [busy, provider, finalizeTurn, setConversationId],
  );

  const stop = useCallback(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setBusy(false);
    setMessages((prev) =>
      prev.map((m) =>
        m.streaming
          ? { ...m, streaming: false, thinkingEndedAt: m.thinkingEndedAt ?? Date.now() }
          : m,
      ),
    );
  }, []);

  const newConversation = useCallback(() => {
    if (busy) return;
    loadTokenRef.current += 1;
    setMessages([]);
    setError(null);
    setConversationId(null);
  }, [busy, setConversationId]);

  const loadConversation = useCallback(
    async (id: string) => {
      if (!id) return;
      // Abort any in-flight turn and supersede any pending load.
      abortRef.current?.abort();
      abortRef.current = null;
      const token = ++loadTokenRef.current;
      setBusy(false);
      setError(null);
      setLoadingConversation(true);
      try {
        const conversation = await getConversation(id);
        if (!mountedRef.current || token !== loadTokenRef.current) return;
        const thread = conversation.messages.map((t) =>
          t.role === 'assistant' ? assistantTurnFromStored(t) : userTurnFromStored(t),
        );
        setMessages(thread);
        setProvider(conversation.provider);
        setConversationId(conversation.id);
      } catch (err) {
        if (!mountedRef.current || token !== loadTokenRef.current) return;
        setError(toErrorMessage(err, 'Could not load the conversation'));
      } finally {
        if (mountedRef.current && token === loadTokenRef.current) setLoadingConversation(false);
      }
    },
    [setConversationId],
  );

  // Hydrate the resume target on mount (deep-link / reload via `?c=`).
  const didInitialLoad = useRef(false);
  useEffect(() => {
    if (didInitialLoad.current) return;
    didInitialLoad.current = true;
    if (initialConversationId) void loadConversation(initialConversationId);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount-only resume
  }, []);

  return {
    messages,
    send,
    stop,
    busy,
    provider,
    setProvider,
    error,
    conversationId,
    loadConversation,
    newConversation,
    loadingConversation,
    reset: newConversation,
  };
}

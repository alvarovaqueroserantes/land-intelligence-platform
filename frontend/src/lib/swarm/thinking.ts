/**
 * Thinking view-model — the narrative reasoning stream behind an assistant turn.
 *
 * ChatGPT/Claude-style "thinking": the lead planner's strategy, then each
 * agent/subagent objective and `thought` line that arrives BEFORE the answer
 * tokens. The hook folds streamed events into `ThinkingEntry[]`; a resumed
 * thread rebuilds the same shape from the stored `agentTrace` (the `plan` +
 * agent/subagent boundaries — `thought` events are ephemeral and not persisted,
 * so a stored turn reconstructs the structural reasoning, which is what the
 * collapsed summary counts).
 *
 * Intentionally additive and complementary to the structured `SwarmTree`: the
 * thinking panel is the *narrative* view (a running transcript), the tree is the
 * *structured* detail. A non-swarm turn still produces thinking entries from its
 * `thought` lines, so single/multi-agent turns narrate too.
 */
import type {
  ConversationAgentEvent,
  TurnToolStep,
} from '@/lib/api/conversations';

/** What kind of reasoning line this is — drives the icon + label in the panel. */
export type ThinkingKind = 'strategy' | 'agent' | 'subagent' | 'thought';

/** One line in the narrative reasoning stream, in arrival order. */
export interface ThinkingEntry {
  kind: ThinkingKind;
  /** The reasoning text (strategy, objective, or free-form thought). */
  text: string;
  /** The owning agent label, when the entry belongs to a specialist. */
  agentLabel?: string;
}

/** A short, locale-stable "Thought for Ns · N agents · N steps" summary. */
export interface ThinkingSummary {
  /** Wall-clock seconds the reasoning streamed, rounded; null when untimed. */
  seconds: number | null;
  /** Distinct agents that reasoned in this turn. */
  agents: number;
  /** Tool calls made across the turn (the "steps"). */
  steps: number;
  /** Total reasoning lines captured. */
  entries: number;
}

/** Cap so a runaway stream of thoughts can never grow the turn unbounded. */
const MAX_THINKING_ENTRIES = 200;

/** Append an entry, respecting the defensive cap (drops oldest-free: caps tail). */
export function appendThinking(
  entries: ThinkingEntry[],
  entry: ThinkingEntry,
): ThinkingEntry[] {
  const text = entry.text.trim();
  if (!text) return entries;
  if (entries.length >= MAX_THINKING_ENTRIES) return entries;
  return [...entries, { ...entry, text }];
}

/**
 * Rebuild the narrative reasoning from a stored turn. `thought` events aren't
 * persisted, so this reconstructs the structural reasoning: the plan strategy,
 * each agent (label + rationale), and each subagent objective — in stored
 * order. Returns [] when the turn carried no reasoning structure.
 */
export function thinkingFromStored(
  agentTrace: ConversationAgentEvent[],
): ThinkingEntry[] {
  let entries: ThinkingEntry[] = [];
  const labelByAgent = new Map<string, string>();

  for (const ev of agentTrace) {
    if (ev.type === 'plan') {
      if (ev.strategy.trim()) {
        entries = appendThinking(entries, { kind: 'strategy', text: ev.strategy });
      }
      if ('steps' in ev) {
        // Hierarchical plan: workflow rationales, then each step's objective.
        for (const w of ev.workflows) {
          if (w.rationale.trim()) {
            entries = appendThinking(entries, {
              kind: 'agent',
              text: w.rationale,
              agentLabel: w.label,
            });
          }
        }
        for (const s of ev.steps) {
          labelByAgent.set(s.agent, s.label);
          if (s.objective.trim()) {
            entries = appendThinking(entries, {
              kind: 'subagent',
              text: s.objective,
              agentLabel: s.label,
            });
          }
        }
      } else {
        // Legacy flat plan: agent rationales.
        for (const a of ev.agents) {
          labelByAgent.set(a.agent, a.label);
          if (a.rationale.trim()) {
            entries = appendThinking(entries, {
              kind: 'agent',
              text: a.rationale,
              agentLabel: a.label,
            });
          }
        }
      }
    } else if (ev.type === 'step_start') {
      labelByAgent.set(ev.agent, ev.label);
    } else if (ev.type === 'agent_start') {
      labelByAgent.set(ev.agent, ev.label);
    } else if (ev.type === 'subagent_start') {
      entries = appendThinking(entries, {
        kind: 'subagent',
        text: ev.objective,
        agentLabel: labelByAgent.get(ev.agent) ?? ev.agent,
      });
    }
  }
  return entries;
}

/** Roll up a turn's reasoning + steps into the collapsed-summary numbers. */
export function summarizeThinking(
  entries: ThinkingEntry[],
  toolSteps: TurnToolStep[] | { length: number },
  agentCount: number,
  seconds: number | null,
): ThinkingSummary {
  return {
    seconds: seconds != null && Number.isFinite(seconds) ? Math.max(0, Math.round(seconds)) : null,
    agents: Math.max(0, agentCount),
    steps: Math.max(0, toolSteps.length),
    entries: entries.length,
  };
}

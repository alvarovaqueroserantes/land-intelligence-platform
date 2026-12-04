/**
 * ThinkingPanel — the ChatGPT/Claude-style collapsible reasoning display.
 *
 * Verifies: (a) a live (streaming, pre-token) turn shows "Thinking…" expanded
 * with its reasoning lines; (b) a finished turn collapses to a "Thought for Ns ·
 * N agents · N steps" summary and can be re-expanded by clicking it; (c) a turn
 * with no reasoning renders nothing.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { ThinkingPanel } from '@/components/swarm/assistant/ThinkingPanel';
import type {
  AssistantAgentInfo,
  AssistantThreadMessage,
} from '@/hooks/useAssistantChat';
import type { ThinkingEntry } from '@/lib/swarm/thinking';

/** Build a minimal assistant turn; override the thinking-relevant fields. */
function makeMessage(overrides: Partial<AssistantThreadMessage> = {}): AssistantThreadMessage {
  return {
    id: 'm1',
    role: 'assistant',
    content: '',
    toolSteps: [],
    agents: {},
    agentOrder: [],
    swarm: null,
    thinking: [],
    thinkingStartedAt: 0,
    thinkingEndedAt: null,
    artifacts: [],
    artifactProvenance: [],
    citations: [],
    streaming: false,
    error: null,
    ...overrides,
  };
}

const ENTRIES: ThinkingEntry[] = [
  { kind: 'strategy', text: 'Decompose across the KG analyst.' },
  { kind: 'subagent', text: 'Pull MY entities', agentLabel: 'KG Analyst' },
];

const AGENTS: Record<string, AssistantAgentInfo> = {
  kg_analyst: { agent: 'kg_analyst', label: 'KG Analyst', model: 'm' },
};

describe('ThinkingPanel', () => {
  it('renders nothing when the turn produced no reasoning', () => {
    const { container } = render(<ThinkingPanel message={makeMessage()} />);
    expect(container).toBeEmptyDOMElement();
  });

  it('shows the live "Thinking…" header with reasoning lines while streaming', () => {
    render(
      <ThinkingPanel
        message={makeMessage({ thinking: ENTRIES, streaming: true, thinkingEndedAt: null })}
      />,
    );
    expect(screen.getByText('Thinking…')).toBeInTheDocument();
    // Expanded by default while live — the reasoning lines are visible.
    expect(screen.getByText('Decompose across the KG analyst.')).toBeInTheDocument();
    expect(screen.getByText('Pull MY entities')).toBeInTheDocument();
  });

  it('collapses to a "Thought for Ns · agents · steps" summary once finished', () => {
    render(
      <ThinkingPanel
        message={makeMessage({
          thinking: ENTRIES,
          agents: AGENTS,
          toolSteps: [
            { tool: 'kg_search', input: {}, summary: 'ok', agent: 'kg_analyst' },
          ],
          streaming: false,
          thinkingStartedAt: 1000,
          thinkingEndedAt: 4000, // 3s elapsed
        })}
      />,
    );
    // Collapsed summary: 3s, 1 agent, 1 step.
    expect(screen.getByText('Thought for 3s · 1 agent · 1 step')).toBeInTheDocument();
    // Collapsed: the detail lines are hidden.
    expect(screen.queryByText('Decompose across the KG analyst.')).toBeNull();
  });

  it('re-expands the collapsed summary when clicked', async () => {
    const user = userEvent.setup();
    render(
      <ThinkingPanel
        message={makeMessage({
          thinking: ENTRIES,
          streaming: false,
          thinkingStartedAt: 0,
          thinkingEndedAt: 0,
        })}
      />,
    );
    const toggle = screen.getByRole('button', { expanded: false });
    await user.click(toggle);
    expect(screen.getByText('Decompose across the KG analyst.')).toBeInTheDocument();
  });
});

/**
 * InspectorCapabilities — orchestrator mode + model tiers (swarm cockpit).
 *
 * The Capabilities tab is a pure render of the `GET /api/v1/assistant/status`
 * snapshot. These tests pass a `status` prop directly (no fetch) and verify the
 * two swarm-cockpit additions: an orchestrator-mode badge (swarm/multi/single)
 * and a planner/reason/fast/synthesis model-tiers table with pretty-printed +
 * raw model ids — plus graceful degrade when an older backend omits the tiers.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { InspectorCapabilities } from '@/components/swarm/assistant/InspectorCapabilities';
import type { AgentStatus, OrchestratorMode } from '@/lib/api/conversations';

/** A minimal-but-valid status snapshot; override slices per test. */
function makeStatus(overrides: Partial<AgentStatus> = {}): AgentStatus {
  const base: AgentStatus = {
    store: { backend: 'redis', reachable: true, conversationCount: 0 },
    runtime: {
      orchestrator: true,
      orchestratorMode: 'swarm',
      providerDefault: 'auto',
      memoryEnabled: false,
      actionsEnabled: false,
      runtime: 'graph',
      memoryCount: 0,
    },
    llm: {
      totals: { calls: 0, inputTokens: 0, outputTokens: 0, costUsd: 0 },
      byProvider: {},
      byRole: {},
    },
    capabilities: {
      mcpTools: [],
      skills: [],
      actions: [],
      models: { planner: '', reason: '', fast: '', synthesis: '' },
      swarm: { workflows: [], agentCount: 0, overrides: {} },
    },
  };
  return {
    ...base,
    ...overrides,
    runtime: { ...base.runtime, ...(overrides.runtime ?? {}) },
    capabilities: { ...base.capabilities, ...(overrides.capabilities ?? {}) },
  };
}

const FULL_MODELS = {
  planner: 'claude-opus-4-8',
  reason: 'deepseek-v4-pro',
  fast: 'deepseek-v4-flash',
  synthesis: 'claude-fable-5',
};

describe('InspectorCapabilities — orchestrator mode', () => {
  it('renders a Swarm-mode badge', () => {
    render(<InspectorCapabilities status={makeStatus({ runtime: { orchestratorMode: 'swarm' } as never })} />);
    expect(screen.getByText(/swarm mode/i)).toBeInTheDocument();
  });

  it('reflects multi and single modes', () => {
    const modes: Array<[OrchestratorMode, RegExp]> = [
      ['multi', /multi-agent mode/i],
      ['single', /single mode/i],
    ];
    for (const [mode, label] of modes) {
      const { unmount } = render(
        <InspectorCapabilities status={makeStatus({ runtime: { orchestratorMode: mode } as never })} />,
      );
      expect(screen.getByText(label)).toBeInTheDocument();
      unmount();
    }
  });
});

describe('InspectorCapabilities — model tiers', () => {
  it('renders the four tiers with pretty + raw model ids', () => {
    render(
      <InspectorCapabilities
        status={makeStatus({ capabilities: { models: FULL_MODELS } as never })}
      />,
    );
    expect(screen.getByText('Model tiers')).toBeInTheDocument();

    // Tier labels.
    expect(screen.getByText('Planner')).toBeInTheDocument();
    expect(screen.getByText('Reason')).toBeInTheDocument();
    expect(screen.getByText('Fast')).toBeInTheDocument();
    expect(screen.getByText('Synthesis')).toBeInTheDocument();

    // Pretty-printed names.
    expect(screen.getByText('Claude Opus 4.8')).toBeInTheDocument();
    expect(screen.getByText('DeepSeek V4 Pro')).toBeInTheDocument();
    expect(screen.getByText('DeepSeek V4 Flash')).toBeInTheDocument();
    expect(screen.getByText('Claude Fable 5')).toBeInTheDocument();

    // Raw ids alongside.
    expect(screen.getByText('claude-opus-4-8')).toBeInTheDocument();
    expect(screen.getByText('deepseek-v4-flash')).toBeInTheDocument();
  });

  it('hides the model-tiers section entirely when no tier is reported', () => {
    render(<InspectorCapabilities status={makeStatus()} />);
    expect(screen.queryByText('Model tiers')).toBeNull();
  });

  it('renders only the tiers the backend supplied (partial)', () => {
    render(
      <InspectorCapabilities
        status={makeStatus({
          capabilities: { models: { planner: 'claude-opus-4-8', reason: '', fast: '', synthesis: '' } } as never,
        })}
      />,
    );
    expect(screen.getByText('Model tiers')).toBeInTheDocument();
    expect(screen.getByText('Planner')).toBeInTheDocument();
    expect(screen.getByText('Claude Opus 4.8')).toBeInTheDocument();
    // Empty tiers are omitted.
    expect(screen.queryByText('Reason')).toBeNull();
    expect(screen.queryByText('Synthesis')).toBeNull();
  });

  it('renders nothing when status is null', () => {
    const { container } = render(<InspectorCapabilities status={null} />);
    expect(container).toBeEmptyDOMElement();
  });
});

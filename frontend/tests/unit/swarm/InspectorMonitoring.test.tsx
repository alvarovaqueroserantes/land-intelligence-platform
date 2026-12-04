/**
 * InspectorMonitoring — the Assistant "is everything working" ops view.
 *
 * Pure render over a `GET /api/v1/assistant/status` snapshot (passed as a prop).
 * Verifies the monitoring overhaul: a Postgres-aware storage badge, the model
 * tiers + orchestrator-mode surfaced prominently in the overview, and the
 * latest-turn persistence status beside the store badge.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { TooltipProvider } from '@radix-ui/react-tooltip';
import { InspectorMonitoring } from '@/components/swarm/assistant/InspectorMonitoring';
import type { AgentStatus } from '@/lib/api/conversations';

function makeStatus(overrides: Partial<AgentStatus> = {}): AgentStatus {
  const base: AgentStatus = {
    store: { backend: 'postgres', reachable: true, conversationCount: 7 },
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
      totals: { calls: 8, inputTokens: 2000, outputTokens: 900, costUsd: 0.42 },
      byProvider: {
        claude: { calls: 5, failures: 0, inputTokens: 1500, outputTokens: 700, costUsd: 0.4 },
      },
      byRole: {},
    },
    capabilities: {
      mcpTools: [],
      skills: [],
      actions: [],
      models: {
        planner: 'claude-opus-4-8',
        reason: 'deepseek-v4-pro',
        fast: 'deepseek-v4-flash',
        synthesis: 'claude-fable-5',
      },
      swarm: {
        workflows: [
          { name: 'graph', label: 'Graph', agents: 2 },
          { name: 'market', label: 'Market', agents: 1 },
        ],
        agentCount: 3,
        overrides: { kg_analyst: 'deepseek-v4-pro' },
      },
    },
  };
  return {
    ...base,
    ...overrides,
    store: { ...base.store, ...(overrides.store ?? {}) },
    runtime: { ...base.runtime, ...(overrides.runtime ?? {}) },
    capabilities: { ...base.capabilities, ...(overrides.capabilities ?? {}) },
  };
}

function renderMonitoring(ui: React.ReactElement) {
  // The refresh IconButton carries a Radix tooltip.
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const noop = () => {};

describe('InspectorMonitoring — storage', () => {
  it('renders a Postgres-aware backend label', () => {
    renderMonitoring(
      <InspectorMonitoring status={makeStatus()} loading={false} error={null} onRefresh={noop} />,
    );
    expect(screen.getByText('Postgres')).toBeInTheDocument();
    expect(screen.getByText(/reachable/i)).toBeInTheDocument();
    expect(screen.getByText(/7 stored/)).toBeInTheDocument();
  });

  it('maps the json + redis backends to friendly labels', () => {
    const { rerender } = renderMonitoring(
      <InspectorMonitoring
        status={makeStatus({ store: { backend: 'json' } as never })}
        loading={false}
        error={null}
        onRefresh={noop}
      />,
    );
    expect(screen.getByText('JSON (file)')).toBeInTheDocument();
    rerender(
      <TooltipProvider>
        <InspectorMonitoring
          status={makeStatus({ store: { backend: 'redis' } as never })}
          loading={false}
          error={null}
          onRefresh={noop}
        />
      </TooltipProvider>,
    );
    expect(screen.getByText('Redis')).toBeInTheDocument();
  });

  it('surfaces the latest-turn persistence status when supplied', () => {
    renderMonitoring(
      <InspectorMonitoring
        status={makeStatus()}
        loading={false}
        error={null}
        onRefresh={noop}
        persistence={{ state: 'saved', turnCount: 6 }}
      />,
    );
    expect(screen.getByText('saved')).toBeInTheDocument();
    expect(screen.getByText('· 6 turns')).toBeInTheDocument();
  });
});

describe('InspectorMonitoring — swarm engine', () => {
  it('surfaces the orchestrator mode and the model tiers prominently', () => {
    renderMonitoring(
      <InspectorMonitoring status={makeStatus()} loading={false} error={null} onRefresh={noop} />,
    );
    expect(screen.getByText(/swarm mode/i)).toBeInTheDocument();
    expect(screen.getByText('Model tiers')).toBeInTheDocument();
    // Pretty-printed tier model ids.
    expect(screen.getByText('Claude Opus 4.8')).toBeInTheDocument();
    expect(screen.getByText('DeepSeek V4 Pro')).toBeInTheDocument();
    expect(screen.getByText('Planner')).toBeInTheDocument();
    expect(screen.getByText('Synthesis')).toBeInTheDocument();
  });

  it('surfaces the swarm workflows + agent count + active overrides', () => {
    renderMonitoring(
      <InspectorMonitoring status={makeStatus()} loading={false} error={null} onRefresh={noop} />,
    );
    expect(screen.getByText('Workflows')).toBeInTheDocument();
    expect(screen.getByText('(2 · 3 agents)')).toBeInTheDocument();
    expect(screen.getByText('Graph')).toBeInTheDocument();
    expect(screen.getByText('Market')).toBeInTheDocument();
    // The active override is named with its pretty model id.
    expect(screen.getByText(/1 model override/i)).toBeInTheDocument();
    expect(screen.getByText(/kg_analyst → DeepSeek V4 Pro/)).toBeInTheDocument();
  });

  it('degrades gracefully when the backend omits model tiers', () => {
    renderMonitoring(
      <InspectorMonitoring
        status={makeStatus({
          capabilities: { models: { planner: '', reason: '', fast: '', synthesis: '' } } as never,
        })}
        loading={false}
        error={null}
        onRefresh={noop}
      />,
    );
    expect(screen.queryByText('Model tiers')).toBeNull();
    expect(screen.getByText(/did not report the per-tier model ids/i)).toBeInTheDocument();
  });
});

describe('InspectorMonitoring — states', () => {
  it('shows skeletons while loading with no prior data', () => {
    const { container } = renderMonitoring(
      <InspectorMonitoring status={null} loading error={null} onRefresh={noop} />,
    );
    expect(container.querySelector('[aria-busy="true"]')).not.toBeNull();
  });

  it('surfaces a fetch error inline', () => {
    renderMonitoring(
      <InspectorMonitoring
        status={null}
        loading={false}
        error="Could not load agent status"
        onRefresh={noop}
      />,
    );
    expect(screen.getByRole('alert')).toHaveTextContent('Could not load agent status');
  });
});

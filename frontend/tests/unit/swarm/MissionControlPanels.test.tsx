/**
 * Mission Control (M5) panel smoke tests — Autonomous Feedstock Swarm.
 *
 * Verifies SpendPanel surfaces the kill-switch badge + USD/unit ledgers and
 * ModelMixPanel renders one row per provider with cost/call shares. Both panels
 * are presentational, so the tests feed mocked telemetry slices directly.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { SpendPanel } from '@/components/swarm/monitor/SpendPanel';
import { ModelMixPanel } from '@/components/swarm/monitor/ModelMixPanel';
import type { SwarmModelMixEntry, SwarmSpend } from '@/lib/api/swarm';

const SPEND_TRIPPED: SwarmSpend = {
  units: { ceiling: 10, spent: 4, remaining: 6 },
  usd: { ceiling: 5, spent: 1.5, byProvider: { google: 1.5, llm: 0.2 } },
  llmCostUsd: 0.21,
  llmCalls: 12,
  killSwitchTripped: true,
};

const SPEND_OK: SwarmSpend = {
  ...SPEND_TRIPPED,
  killSwitchTripped: false,
};

const MODEL_MIX: SwarmModelMixEntry[] = [
  { provider: 'claude', calls: 3, costUsd: 0.18, costShare: 0.85, callShare: 0.25 },
  { provider: 'deepseek', calls: 9, costUsd: 0.03, costShare: 0.15, callShare: 0.75 },
];

describe('SpendPanel', () => {
  it('renders the KILL-SWITCH badge when tripped', () => {
    render(<SpendPanel spend={SPEND_TRIPPED} />);
    expect(screen.getByText(/kill-switch/i)).toBeInTheDocument();
  });

  it('renders the OK status and per-provider spend when not tripped', () => {
    render(<SpendPanel spend={SPEND_OK} />);
    expect(screen.queryByText(/kill-switch/i)).not.toBeInTheDocument();
    expect(screen.getByText('OK')).toBeInTheDocument();
    expect(screen.getByText('google')).toBeInTheDocument();
    expect(screen.getByText('llm')).toBeInTheDocument();
  });

  it('shows an UNAVAILABLE state when telemetry is missing', () => {
    render(<SpendPanel spend={null} unavailable />);
    expect(screen.getByText('UNAVAILABLE')).toBeInTheDocument();
  });
});

describe('ModelMixPanel', () => {
  it('renders one row per provider with cost and call shares', () => {
    render(<ModelMixPanel modelMix={MODEL_MIX} />);
    expect(screen.getByText('claude')).toBeInTheDocument();
    expect(screen.getByText('deepseek')).toBeInTheDocument();
    // costShare 0.85 → 85%, callShare 0.75 → 75%
    expect(screen.getByText('85%')).toBeInTheDocument();
    expect(screen.getByText('75%')).toBeInTheDocument();
  });

  it('shows an empty state when no LLM calls are recorded', () => {
    render(<ModelMixPanel modelMix={[]} />);
    expect(screen.getByText(/no llm calls recorded/i)).toBeInTheDocument();
  });
});

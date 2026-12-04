/**
 * Tribunal Decision surface — VerdictCard (recommendation → verdict pill,
 * activating the dead verdictSignal/StatusPill assets) + DebateTranscript lanes.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import type { ReactElement } from 'react';
import { TooltipProvider } from '@/components/ui-v2/Tooltip';
import { VerdictCard } from '@/components/swarm/report/VerdictCard';
import { DebateTranscript } from '@/components/swarm/report/DebateTranscript';
import type { InvestmentVerdict, DebateRound } from '@/lib/api/dashboard';

function renderT(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const VERDICT: InvestmentVerdict = {
  consensus: 'PROCEED',
  consensusReached: true,
  roundsCompleted: 3,
  cfoFinalPosition: 'PROCEED',
  riskFinalPosition: 'CONDITIONAL',
  fieldOperationsTasks: [{ target: 'Parcel A', coordinates: '1.3,20.89279', action: 'Site survey' }],
};

describe('VerdictCard', () => {
  it('renders the consensus recommendation + positions + field ops', () => {
    renderT(<VerdictCard verdict={VERDICT} runRef="20260601T120000Z" />);
    // consensus pill (PROCEED) — appears at least once
    expect(screen.getAllByText('PROCEED').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText('CONDITIONAL')).toBeInTheDocument(); // risk position
    expect(screen.getByText('3')).toBeInTheDocument(); // rounds
    expect(screen.getByText('Site survey')).toBeInTheDocument();
    expect(screen.getByText('20260601T120000Z')).toBeInTheDocument();
  });

  it('falls back to CONDITIONAL for an unknown recommendation word', () => {
    renderT(<VerdictCard verdict={{ ...VERDICT, consensus: 'weird' }} />);
    expect(screen.getAllByText('CONDITIONAL').length).toBeGreaterThanOrEqual(1);
  });
});

const DEBATE: DebateRound[] = [
  { round: 1, role: 'cfo', recommendation: 'PROCEED', argumentSnippet: 'Strong GDV upside.', dataCitations: ['GDV model'], fieldOperationsTasks: [] },
  { round: 1, role: 'risk', recommendation: 'HALT', argumentSnippet: 'Flood exposure.', dataCitations: ['DEM'], fieldOperationsTasks: [] },
];

describe('DebateTranscript', () => {
  it('renders both lanes with arguments + citations', () => {
    renderT(<DebateTranscript debate={DEBATE} />);
    expect(screen.getByText(/2 rounds/)).toBeInTheDocument();
    expect(screen.getByText('Strong GDV upside.')).toBeInTheDocument();
    expect(screen.getByText('Flood exposure.')).toBeInTheDocument();
    expect(screen.getByText('GDV model')).toBeInTheDocument();
    expect(screen.getByText('CFO')).toBeInTheDocument();
    expect(screen.getByText('Risk')).toBeInTheDocument();
  });

  it('shows an empty state with no rounds', () => {
    renderT(<DebateTranscript debate={[]} />);
    expect(screen.getByText('No debate transcript')).toBeInTheDocument();
  });
});

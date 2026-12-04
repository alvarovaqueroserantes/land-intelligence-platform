/**
 * PersistenceIndicator — the per-turn persistence lifecycle badge.
 *
 * Verifies each state renders its expected copy: idle → nothing, streaming →
 * "streaming…", persisting → "persisting…", saved → "saved" with the stored
 * turn count.
 */
import { describe, expect, it } from 'vitest';
import { render, screen } from '@testing-library/react';
import { PersistenceIndicator } from '@/components/swarm/assistant/PersistenceIndicator';

describe('PersistenceIndicator', () => {
  it('renders nothing when idle', () => {
    const { container } = render(<PersistenceIndicator state="idle" />);
    expect(container).toBeEmptyDOMElement();
  });

  it('shows "streaming…" while the turn streams', () => {
    render(<PersistenceIndicator state="streaming" />);
    expect(screen.getByText('streaming…')).toBeInTheDocument();
  });

  it('shows "persisting…" right after the turn finishes', () => {
    render(<PersistenceIndicator state="persisting" backendLabel="Postgres" />);
    expect(screen.getByText('persisting…')).toBeInTheDocument();
  });

  it('shows "saved" with the stored turn count once confirmed', () => {
    render(<PersistenceIndicator state="saved" turnCount={4} backendLabel="Postgres" />);
    expect(screen.getByText('saved')).toBeInTheDocument();
    expect(screen.getByText('· 4 turns')).toBeInTheDocument();
  });

  it('shows "saved" without a count when none is known', () => {
    render(<PersistenceIndicator state="saved" turnCount={null} />);
    expect(screen.getByText('saved')).toBeInTheDocument();
    expect(screen.queryByText(/turns/)).toBeNull();
  });
});

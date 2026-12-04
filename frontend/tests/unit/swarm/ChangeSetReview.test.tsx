/**
 * Reusable change-set flow — ChangeSetReview (dry-run diff → confirm → apply)
 * + CurateEntitySheet (edit a field → preview appears). The Undo toast path is
 * covered by the useChangeSet apply → toast wiring.
 */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ReactElement } from 'react';
import { TooltipProvider } from '@/components/ui-v2/Tooltip';
import { ChangeSetReview } from '@/components/swarm/assistant/changeset/ChangeSetReview';
import { CurateEntitySheet } from '@/components/swarm/graph/CurateEntitySheet';
import type { ChangeOpInput } from '@/lib/api/changeset';

function renderT(ui: ReactElement) {
  return render(<TooltipProvider>{ui}</TooltipProvider>);
}

const DRY_RUN_OK = {
  ok: true,
  enabled: true,
  failedIndex: null,
  error: null,
  rows: [
    {
      index: 0,
      verb: 'update',
      entity: 'kg_entity',
      targetId: 'e1',
      summary: "Correct KG entity 'Acme'",
      before: { canonical_name: 'Acme' },
      after: { canonical_name: 'Acme Estate' },
      changedFields: ['canonical_name'],
      valuation: { gdvBefore: 100, gdvAfter: 120, investmentScoreBefore: 0.5, investmentScoreAfter: 0.6 },
    },
  ],
};

const APPLY_OK = { ok: true, enabled: true, appliedCount: 1, snapshotId: 'snap-1', auditId: 'a-1', error: null };

const OPS: ChangeOpInput[] = [
  { verb: 'update', entity: 'kg_entity', targetId: 'e1', args: { canonical_name: 'Acme Estate' }, summary: 'x' },
];

describe('ChangeSetReview', () => {
  afterEach(() => vi.restoreAllMocks());

  it('previews on mount then applies on confirm', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation((input, init) => {
      const url = typeof input === 'string' ? input : (input as Request).url ?? String(input);
      const body = url.includes('/apply') ? APPLY_OK : DRY_RUN_OK;
      void init;
      return Promise.resolve(
        new Response(JSON.stringify(body), { status: 200, headers: { 'Content-Type': 'application/json' } }),
      );
    });
    const onDone = vi.fn();
    const user = userEvent.setup();
    renderT(<ChangeSetReview ops={OPS} onDone={onDone} onCancel={() => {}} />);

    // Dry-run resolves → the Apply affordance becomes enabled.
    const apply = await screen.findByRole('button', { name: /apply/i });
    await waitFor(() => expect(apply).toBeEnabled());
    await user.click(apply);
    await waitFor(() => {
      const applied = spy.mock.calls.some(([u]) => String(u).includes('/apply'));
      expect(applied).toBe(true);
    });
    await waitFor(() => expect(onDone).toHaveBeenCalled());
  });
});

describe('CurateEntitySheet', () => {
  afterEach(() => vi.restoreAllMocks());

  it('builds an update op + previews when a field changes', async () => {
    const spy = vi.spyOn(globalThis, 'fetch').mockImplementation(() =>
      Promise.resolve(
        new Response(JSON.stringify(DRY_RUN_OK), { status: 200, headers: { 'Content-Type': 'application/json' } }),
      ),
    );
    const user = userEvent.setup();
    renderT(
      <CurateEntitySheet
        open
        onOpenChange={() => {}}
        entity={{ entityId: 'e1', name: 'Acme', assetClass: 'industrial_land', country: 'MY', investmentScore: 0.5 }}
      />,
    );

    // Before any edit, no change to preview.
    expect(screen.getByText(/Edit a field to preview/i)).toBeInTheDocument();

    // Edit the name → a dry-run preview fires.
    const dialog = screen.getByRole('dialog');
    const nameInput = within(dialog).getAllByRole('textbox')[0];
    await user.clear(nameInput);
    await user.type(nameInput, 'Acme Estate');
    await waitFor(() => {
      const previewed = spy.mock.calls.some(([u]) => String(u).includes('/dry-run'));
      expect(previewed).toBe(true);
    });
  });
});

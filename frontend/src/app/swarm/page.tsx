'use client';

/**
 * /swarm — Platform LandIntel cockpit.
 *
 * The single product surface: a thin top bar, a centered container with a
 * header strip, and the tabbed `SwarmSurface` body (Map · Monitor · Graph ·
 * Report · Assistant · Wiki).
 */
import { LandingTopBar } from '@/components/shell/LandingTopBar';
import { SwarmSurface } from '@/components/swarm/SwarmSurface';

export default function SwarmInsightsPage() {
  return (
    <>
      <LandingTopBar />
      <main className="min-h-screen bg-surface-canvas">
        <div className="mx-auto max-w-[1280px] px-6 py-8">
          <header className="mb-6">
            <p className="text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
              Autonomous discovery
            </p>
            <h1 className="mt-1 font-display text-display-sm text-text-primary">Swarm Insights</h1>
            <p className="mt-1 text-body-md text-text-muted">
              The 24/7 land-asset swarm — a world map of every discovered candidate, per-cycle desk
              reports, and Mission Control: spend ledger, model mix, throughput, and the live agent
              tree.
            </p>
          </header>

          <SwarmSurface />
        </div>
      </main>
    </>
  );
}

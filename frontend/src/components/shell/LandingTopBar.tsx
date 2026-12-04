'use client';

/**
 * Platform LandIntel — top chrome for the `/swarm` cockpit.
 *
 * Brand-only thin top bar: the Platform wordmark (home) and the ⌘K command
 * palette trigger. The cockpit is the single surface, so there are no
 * cross-route CTAs.
 */
import Link from 'next/link';
import { Search } from 'lucide-react';
import { PlatformMark } from '@/components/brand/PlatformMark';
import { useCommandPalette } from '@/components/ui-v2/CommandPalette';

export function LandingTopBar() {
  const palette = useCommandPalette();
  return (
    <header className="sticky top-0 z-topbar border-b border-border-subtle bg-surface-canvas/80 backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-[1280px] items-center justify-between gap-4 px-6">
        <Link href="/swarm" aria-label="Platform LandIntel — home" className="inline-flex items-center">
          <PlatformMark size={20} />
        </Link>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => palette.setOpen(true)}
            className="inline-flex items-center gap-2 rounded-md border border-border-subtle bg-surface-sheet px-3 py-1.5 text-body-sm text-text-muted transition-colors duration-micro hover:border-border-strong hover:text-text-secondary focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
            aria-label="Open command palette"
          >
            <Search size={14} strokeWidth={1.5} />
            <span className="hidden sm:inline">Search</span>
            <span className="hidden font-mono text-caption-xs text-text-muted md:inline">⌘K</span>
          </button>
        </div>
      </div>
    </header>
  );
}

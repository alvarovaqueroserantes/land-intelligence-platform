/**
 * Platform · Phase 5 Slice 2.3 — 404 page
 */
import Link from 'next/link';

export default function NotFound() {
  return (
    <div className="grid min-h-screen place-items-center bg-surface-canvas px-6">
      <div className="max-w-md text-center">
        <p className="font-display text-caption-xs uppercase tracking-[0.2em] text-text-muted">
          Platform
        </p>
        <h1 className="mt-4 font-display text-display-md text-text-primary">404</h1>
        <p className="mt-3 text-body-md text-text-secondary">That route doesn&apos;t exist.</p>
        <Link
          href="/"
          className="mt-6 inline-flex rounded-md bg-brand-green-500 px-4 py-2 text-body-sm font-medium text-text-inverse transition-colors duration-micro hover:bg-brand-green-600"
        >
          Back to cockpit
        </Link>
      </div>
    </div>
  );
}

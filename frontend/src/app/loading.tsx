/**
 * Platform · Phase 5 Slice 2.3 — root loading shell
 * Brand monogram centered, breathing pulse, no copy.
 */
export default function RootLoading() {
  return (
    <div
      role="status"
      aria-label="Loading"
      className="grid min-h-screen place-items-center bg-surface-canvas"
    >
      <div className="animate-pulse">
        <span
          aria-hidden="true"
          className="block h-3 w-12 rounded-full bg-brand-gradient"
        />
      </div>
    </div>
  );
}

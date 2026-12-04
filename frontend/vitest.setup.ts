/**
 * TD-007 — global setup for Vitest.
 *
 * Adds the jest-dom matchers (toBeInTheDocument, toHaveTextContent, etc.)
 * to Vitest's `expect`. Imported via the `setupFiles` entry in
 * `vitest.config.ts`.
 */
import '@testing-library/jest-dom/vitest';

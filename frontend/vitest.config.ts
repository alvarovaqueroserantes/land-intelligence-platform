/// <reference types="vitest" />
/**
 * TD-007 — Vitest configuration for the Platform frontend.
 *
 * Scope:
 *   • jsdom environment for component tests that touch the DOM.
 *   • Path alias `@` mapped to `src/` so production source imports work
 *     verbatim inside tests.
 *   • Auto-loaded setup file installs `@testing-library/jest-dom` matchers.
 *   • E2E tests (Playwright) are NOT picked up here — they live under
 *     `tests/e2e/` and run via `npm run test:e2e`.
 */
import path from 'node:path';
import { defineConfig } from 'vitest/config';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      '@': path.resolve(__dirname, 'src'),
    },
  },
  test: {
    environment: 'jsdom',
    globals: true,
    setupFiles: ['./vitest.setup.ts'],
    include: ['tests/unit/**/*.test.ts', 'tests/unit/**/*.test.tsx'],
    exclude: ['tests/e2e/**', 'node_modules/**', '.next/**'],
    coverage: {
      reporter: ['text', 'json-summary'],
      include: ['src/lib/**', 'src/components/**', 'src/hooks/**'],
    },
  },
});

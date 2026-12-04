'use client';

/**
 * Platform · Phase 5 Slice 2.1 — ThemeProvider
 *
 * Exposes theme + setTheme + prefersReducedMotion through context. Reads
 * the initial value from the FOUC-guarded `data-theme` attribute set in
 * the inline script in `layout.tsx`. Persists user changes to
 * localStorage under `arx:theme:v2`.
 *
 * LIGHT is the default theme; dark is opt-in (persisted preference applied
 * before first paint by the layout FOUC script).
 */
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';

type Theme = 'light' | 'dark';
type SystemTheme = Theme;

interface ThemeContextValue {
  theme: Theme;
  systemTheme: SystemTheme;
  setTheme: (next: Theme) => void;
  prefersReducedMotion: boolean;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

// Versioned key: bumping the key version drops any stale 'dark'
// preference so light is the default for everyone (dark stays opt-in via toggle).
const STORAGE_KEY = 'arx:theme:v2';

function readInitialTheme(): Theme {
  if (typeof document === 'undefined') return 'light';
  const attr = document.documentElement.getAttribute('data-theme');
  return attr === 'dark' ? 'dark' : 'light';
}

function readSystemTheme(): SystemTheme {
  if (typeof window === 'undefined' || !window.matchMedia) return 'light';
  return window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function readPrefersReducedMotion(): boolean {
  if (typeof window === 'undefined' || !window.matchMedia) return false;
  return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const [theme, setThemeState] = useState<Theme>('light');
  const [systemTheme, setSystemTheme] = useState<SystemTheme>('light');
  const [prefersReducedMotion, setPrefersReducedMotion] = useState(false);

  // Hydrate from DOM on first client render.
  useEffect(() => {
    setThemeState(readInitialTheme());
    setSystemTheme(readSystemTheme());
    setPrefersReducedMotion(readPrefersReducedMotion());

    const sysMq = window.matchMedia('(prefers-color-scheme: dark)');
    const motionMq = window.matchMedia('(prefers-reduced-motion: reduce)');
    const onSys = () => setSystemTheme(sysMq.matches ? 'dark' : 'light');
    const onMotion = () => setPrefersReducedMotion(motionMq.matches);
    sysMq.addEventListener('change', onSys);
    motionMq.addEventListener('change', onMotion);
    return () => {
      sysMq.removeEventListener('change', onSys);
      motionMq.removeEventListener('change', onMotion);
    };
  }, []);

  const setTheme = useCallback((next: Theme) => {
    setThemeState(next);
    try {
      localStorage.setItem(STORAGE_KEY, next);
    } catch {
      /* swallow */
    }
    document.documentElement.setAttribute('data-theme', next);
    document.documentElement.classList.toggle('dark', next === 'dark');
  }, []);

  return (
    <ThemeContext.Provider value={{ theme, systemTheme, setTheme, prefersReducedMotion }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used within <ThemeProvider>');
  return ctx;
}

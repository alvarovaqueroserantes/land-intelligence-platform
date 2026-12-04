/**
 * Platform LandIntel — typed design tokens.
 *
 * Mirrors the CSS variables declared in `src/app/globals.css` and the
 * Tailwind theme extension in `tailwind.config.ts`. Use these constants
 * when a token is needed in TypeScript (e.g. deck.gl layer colors,
 * Framer Motion durations, runtime style objects) instead of hard-coding
 * hex values or magic numbers.
 */

// ── Legacy utility classes (kept until Slice 14 for parity) ──────────
export const PANEL_BG      = 'bg-white/85 backdrop-blur-xl border border-white/60 shadow-lg';
export const PANEL_BG_DARK = 'bg-slate-900/90 backdrop-blur-md border border-slate-700/60 shadow-xl';
export const SECTION_HEADER = 'text-xs font-semibold text-slate-500 uppercase tracking-wider';
export const STATUS_DOT: Record<string, string> = {
  ok:       'bg-emerald-400',
  warning:  'bg-amber-400',
  critical: 'bg-red-400',
};

// ── Color tokens (Platform light palette: blue accent, cool slate spine) ──
export const brand = {
  ink:    '#0A0D12',
  paper:  '#FFFFFF',
  green: {
    50:  '#EFF6FF',
    100: '#DBEAFE',
    300: '#5CB8FF',
    500: '#1E90FF',
    600: '#0A5DC2',
    700: '#0A5DC2',
  },
  gradient: 'linear-gradient(94deg, #1E90FF 0%, #0A5DC2 100%)',
} as const;

export const stone = {
  50:  '#F8FAFC',
  100: '#F1F5F9',
  200: '#E2E8F0',
  300: '#CBD5E1',
  500: '#64748B',
  700: '#334155',
  900: '#0F172A',
  950: '#0A0D12',
} as const;

export const signal = {
  proceed:           '#16A34A',
  proceedSoft:       '#DCFCE7',
  halt:              '#DC2626',
  haltSoft:          '#FEE2E2',
  conditional:       '#D97706',
  conditionalSoft:   '#FEF3C7',
  info:              '#1E90FF',
  infoSoft:          '#DBEAFE',
} as const;

// Aliased exports for deck.gl (needs [r,g,b] or [r,g,b,a] tuples)
export const colorRGB = {
  brandGreen500:     [30, 144, 255]   as [number, number, number],
  brandGreen700:     [10, 93, 194]    as [number, number, number],
  brandGreen100:     [219, 234, 254]  as [number, number, number],
  brandGreen300:     [92, 184, 255]   as [number, number, number],
  brandInk:          [10, 13, 18]     as [number, number, number],
  signalHalt:        [220, 38, 38]    as [number, number, number],
  signalConditional: [217, 119, 6]    as [number, number, number],
  signalInfo:        [30, 144, 255]   as [number, number, number],
  stone100:          [241, 245, 249]  as [number, number, number],
  stone300:          [203, 213, 225]  as [number, number, number],
  stone700:          [51, 65, 85]     as [number, number, number],
} as const;

// ── Radius ───────────────────────────────────────────────────────────
export const radius = {
  sm:   6,
  md:   10,
  lg:   16,
  full: 9999,
} as const;

// ── Motion ───────────────────────────────────────────────────────────
export const duration = {
  instant:   0,
  micro:     120,
  short:     200,
  medium:    320,
  long:      480,
  narrative: 800,
} as const;

export const easing = {
  outExpo:    'cubic-bezier(0.16, 1, 0.3, 1)',
  inOutQuart: 'cubic-bezier(0.77, 0, 0.175, 1)',
} as const;

/** Framer Motion spring presets per Phase 3 §A.7 */
export const spring = {
  snap:   { type: 'spring' as const, stiffness: 380, damping: 32, mass: 1 },
  glide:  { type: 'spring' as const, stiffness: 220, damping: 28, mass: 1 },
  settle: { type: 'spring' as const, stiffness: 140, damping: 24, mass: 1.1 },
} as const;

// ── Z-index ──────────────────────────────────────────────────────────
export const zIndex = {
  chrome:  25,
  slot:    30,
  topbar:  40,
  modal:   50,
  palette: 60,
  toast:   70,
} as const;

// ── Spacing scale (px) ───────────────────────────────────────────────
export const space = {
  px:     1,
  '0.5':  2,
  1:      4,
  2:      8,
  3:      12,
  4:      16,
  5:      20,
  6:      24,
  8:      32,
  12:     48,
  16:     64,
  24:     96,
} as const;

// ── Breakpoints (Tailwind defaults, locked) ──────────────────────────
export const breakpoint = {
  sm:    640,
  md:    768,
  lg:    1024,
  xl:    1280,
  '2xl': 1536,
} as const;

// ── Type-safe accessors ──────────────────────────────────────────────
export type BrandGreen    = keyof typeof brand.green;
export type StoneShade    = keyof typeof stone;
export type SignalIntent  = 'proceed' | 'halt' | 'conditional' | 'info';
export type SpringPreset  = keyof typeof spring;
export type DurationToken = keyof typeof duration;

/**
 * Verdict-to-signal mapping — the canonical association between
 * tribunal verdict words and the brand's signal palette.
 */
export const verdictSignal: Record<'PROCEED' | 'HALT' | 'CONDITIONAL', SignalIntent> = {
  PROCEED:     'proceed',
  HALT:        'halt',
  CONDITIONAL: 'conditional',
};

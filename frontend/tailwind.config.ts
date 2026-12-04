import type { Config } from 'tailwindcss';

/**
 * Platform LandIntel — Tailwind theme extension.
 *
 * The `--platform-*` token spine drives the semantic token names (valued for the
 * Platform light palette in globals.css). On top of that the Platform palette adds
 * shadcn-style semantic tokens (`primary`/`secondary`/`muted`/`accent`/`card`/
 * `popover`/`input`/`ring`/`destructive`) plus the raw `arx.*` brand colors +
 * soft elevation shadows. LIGHT is the default theme; dark is opt-in via
 * `[data-theme="dark"]`.
 */
const config: Config = {
  darkMode: ['class', '[data-theme="dark"]'],
  content: [
    './src/pages/**/*.{js,ts,jsx,tsx,mdx}',
    './src/components/**/*.{js,ts,jsx,tsx,mdx}',
    './src/app/**/*.{js,ts,jsx,tsx,mdx}',
  ],
  theme: {
    extend: {
      fontFamily: {
        sans:     ['var(--font-sans)', 'Inter', 'system-ui', 'sans-serif'],
        display:  ['var(--font-display)', 'Inter Tight', 'Inter', 'system-ui', 'sans-serif'],
        mono:     ['var(--font-mono)', 'JetBrains Mono', 'ui-monospace', 'monospace'],
        serif:    ['var(--font-serif)', 'Lora', 'Georgia', 'serif'],
        humanist: ['var(--font-humanist)', 'Plus CityK Sans', 'Inter', 'system-ui', 'sans-serif'],
      },
      fontSize: {
        'caption-xs': ['0.6875rem', { lineHeight: '0.875rem',  letterSpacing: '0.04em' }],
        'caption-sm': ['0.75rem',   { lineHeight: '1rem',      letterSpacing: '0.02em' }],
        'body-sm':    ['0.8125rem', { lineHeight: '1.125rem',  letterSpacing: '0' }],
        'body-md':    ['0.875rem',  { lineHeight: '1.25rem',   letterSpacing: '0' }],
        'body-lg':    ['1rem',      { lineHeight: '1.5rem',    letterSpacing: '0' }],
        'title-sm':   ['1.125rem',  { lineHeight: '1.5rem',    letterSpacing: '-0.005em' }],
        'title-md':   ['1.25rem',   { lineHeight: '1.75rem',   letterSpacing: '-0.01em' }],
        'title-lg':   ['1.5rem',    { lineHeight: '2rem',      letterSpacing: '-0.015em' }],
        'display-xs': ['1.75rem',   { lineHeight: '2.25rem',   letterSpacing: '-0.02em' }],
        'display-sm': ['2.25rem',   { lineHeight: '2.625rem',  letterSpacing: '-0.025em' }],
        'display-md': ['3rem',      { lineHeight: '3.375rem',  letterSpacing: '-0.03em' }],
        'display-lg': ['4rem',      { lineHeight: '4.25rem',   letterSpacing: '-0.035em' }],
        'display-2xl':['5.5rem',    { lineHeight: '5.75rem',   letterSpacing: '-0.04em' }],
        'mono-sm':    ['0.75rem',   { lineHeight: '1.125rem',  letterSpacing: '0' }],
        'mono-md':    ['0.8125rem', { lineHeight: '1.25rem',   letterSpacing: '0' }],
      },
      colors: {
        // Legacy (kept until Slice 14)
        background: 'var(--background)',
        foreground: 'var(--foreground)',

        // ── Platform LandIntel palette ──────────────────────────────────────
        // shadcn-style semantic tokens, Platform blue on a clean white/slate
        // surface. Direct values so the Platform surface renders even where the
        // --platform-* spine isn't used. LIGHT default.
        card: 'hsl(0 0% 100%)',
        popover: 'hsl(0 0% 100%)',
        primary: {
          DEFAULT: 'hsl(210 100% 52%)',
          foreground: 'hsl(0 0% 100%)',
          50: 'hsl(210 100% 96%)',
          100: 'hsl(210 100% 90%)',
          200: 'hsl(210 100% 80%)',
          300: 'hsl(210 100% 70%)',
          400: 'hsl(210 100% 60%)',
          500: 'hsl(210 100% 52%)',
          600: 'hsl(210 100% 44%)',
          700: 'hsl(210 100% 34%)',
          800: 'hsl(210 100% 24%)',
          900: 'hsl(210 100% 12%)',
        },
        secondary: {
          DEFAULT: 'hsl(210 40% 96%)',
          foreground: 'hsl(222 25% 12%)',
        },
        muted: {
          DEFAULT: 'hsl(210 40% 96%)',
          foreground: 'hsl(215 16% 47%)',
        },
        accent: {
          DEFAULT: 'hsl(210 100% 52% / 0.10)',
          foreground: 'hsl(210 100% 38%)',
        },
        destructive: {
          DEFAULT: 'hsl(0 72% 51%)',
          foreground: 'hsl(0 0% 100%)',
        },
        input: 'hsl(214 32% 91%)',
        ring: 'hsl(210 100% 52%)',
        arx: {
          blue: '#1E90FF',
          'blue-dark': '#0A5DC2',
          'blue-light': '#5CB8FF',
          black: '#0A0D12',
          'black-light': '#141820',
          surface: '#111620',
          border: '#1E2430',
          text: '#E4E8F0',
          'text-muted': '#6B7394',
          accent: '#2E90FF',
          success: '#22C55E',
          warning: '#F59E0B',
          danger: '#EF4444',
        },

        // Brand
        brand: {
          ink:    'var(--platform-brand-ink)',
          paper:  'var(--platform-brand-paper)',
          green: {
            50:  'var(--platform-brand-green-50)',
            100: 'var(--platform-brand-green-100)',
            300: 'var(--platform-brand-green-300)',
            500: 'var(--platform-brand-green-500)',
            600: 'var(--platform-brand-green-600)',
            700: 'var(--platform-brand-green-700)',
          },
        },

        // Override stone (warm neutral spine)
        stone: {
          50:  'var(--platform-stone-50)',
          100: 'var(--platform-stone-100)',
          200: 'var(--platform-stone-200)',
          300: 'var(--platform-stone-300)',
          500: 'var(--platform-stone-500)',
          700: 'var(--platform-stone-700)',
          900: 'var(--platform-stone-900)',
          950: 'var(--platform-stone-950)',
        },

        // Signal
        signal: {
          proceed:     'var(--platform-signal-proceed)',
          'proceed-soft': 'var(--platform-signal-proceed-soft)',
          halt:        'var(--platform-signal-halt)',
          'halt-soft': 'var(--platform-signal-halt-soft)',
          conditional: 'var(--platform-signal-conditional)',
          'conditional-soft': 'var(--platform-signal-conditional-soft)',
          info:        'var(--platform-signal-info)',
          'info-soft': 'var(--platform-signal-info-soft)',
        },

        // Semantic
        surface: {
          canvas:   'var(--platform-surface-canvas)',
          sheet:    'var(--platform-surface-sheet)',
          elevated: 'var(--platform-surface-elevated)',
          sunken:   'var(--platform-surface-sunken)',
        },
        text: {
          primary:   'var(--platform-text-primary)',
          secondary: 'var(--platform-text-secondary)',
          muted:     'var(--platform-text-muted)',
          inverse:   'var(--platform-text-inverse)',
        },
        border: {
          subtle: 'var(--platform-border-subtle)',
          strong: 'var(--platform-border-strong)',
          focus:  'var(--platform-border-focus)',
        },
      },
      backgroundImage: {
        'brand-gradient': 'var(--platform-brand-gradient)',
        'overlay-sheet':  'var(--platform-overlay-sheet)',
        'overlay-card':   'var(--platform-overlay-card)',
        'overlay-pill':   'var(--platform-overlay-pill)',
        'overlay-scrim':  'var(--platform-overlay-scrim)',
      },
      borderRadius: {
        sm:   'var(--platform-radius-sm)',
        md:   'var(--platform-radius-md)',
        lg:   'var(--platform-radius-lg)',
        full: 'var(--platform-radius-full)',
      },
      boxShadow: {
        float: 'var(--platform-shadow-float)',
        modal: 'var(--platform-shadow-modal)',
        'focus-green': 'var(--platform-shadow-focus-green)',
        'focus-info':  'var(--platform-shadow-focus-info)',
        // Platform elevation shadows (soft slate, no glow) — token-driven so they
        // adapt to light/dark.
        arx:        'var(--platform-shadow)',
        'platform-lg':   'var(--platform-shadow-lg)',
        'platform-glow': 'var(--platform-shadow-glow)',
      },
      transitionDuration: {
        instant:   'var(--platform-duration-instant)',
        micro:     'var(--platform-duration-micro)',
        short:     'var(--platform-duration-short)',
        medium:    'var(--platform-duration-medium)',
        long:      'var(--platform-duration-long)',
        narrative: 'var(--platform-duration-narrative)',
      },
      transitionTimingFunction: {
        'out-expo':     'var(--platform-ease-out-expo)',
        'in-out-quart': 'var(--platform-ease-in-out-quart)',
      },
      zIndex: {
        chrome:  'var(--platform-z-chrome)',
        slot:    'var(--platform-z-slot)',
        topbar:  'var(--platform-z-topbar)',
        modal:   'var(--platform-z-modal)',
        palette: 'var(--platform-z-palette)',
        toast:   'var(--platform-z-toast)',
      },
    },
  },
  plugins: [],
};

export default config;

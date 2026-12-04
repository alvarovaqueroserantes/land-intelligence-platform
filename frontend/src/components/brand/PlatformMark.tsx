/**
 * Platform LandIntel — wordmark.
 *
 * "Platform" in brand ink + "LandIntel" in the Platform blue gradient. Geometric,
 * condensed feel. Optional "LAND INTELLIGENCE" sub-tagline.
 *
 * Sized by `size` (height in px). Defaults to 24 (top-bar chrome).
 */
import type { SVGProps } from 'react';

const VIEWBOX_W = 268;
const VIEWBOX_H = 48;

export function PlatformMark({
  size = 24,
  showTagline = false,
  className,
  title = 'Platform LandIntel',
  ...rest
}: SVGProps<SVGSVGElement> & { size?: number; showTagline?: boolean; title?: string }) {
  const totalH = showTagline ? VIEWBOX_H + 14 : VIEWBOX_H;
  const aspect = VIEWBOX_W / totalH;
  return (
    <svg
      role="img"
      aria-label={title}
      width={size * aspect}
      height={size}
      viewBox={`0 0 ${VIEWBOX_W} ${totalH}`}
      className={className}
      {...rest}
    >
      <defs>
        <linearGradient id="platform-mark-grad" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="var(--platform-brand-green-500, #1E90FF)" />
          <stop offset="100%" stopColor="var(--platform-brand-green-600, #0A5DC2)" />
        </linearGradient>
      </defs>
      <g
        fontFamily="var(--font-display, 'Inter Tight'), Inter, system-ui, sans-serif"
        fontWeight={600}
        fontSize={42}
        letterSpacing="0.01em"
        textAnchor="start"
      >
        <text x={0} y={36} fill="var(--platform-brand-ink, #0A0D12)">Platform</text>
        <text
          x={86}
          y={36}
          fill="url(#platform-mark-grad)"
          fontFamily="var(--font-sans, Inter), system-ui, sans-serif"
          fontWeight={600}
          fontSize={30}
          letterSpacing="-0.01em"
        >
          LandIntel
        </text>
      </g>
      {showTagline ? (
        <text
          x={0}
          y={VIEWBOX_H + 10}
          fontFamily="var(--font-sans, Inter), system-ui, sans-serif"
          fontWeight={500}
          fontSize={9}
          letterSpacing="0.32em"
          fill="var(--platform-stone-500, #6B7394)"
        >
          LAND INTELLIGENCE
        </text>
      ) : null}
    </svg>
  );
}

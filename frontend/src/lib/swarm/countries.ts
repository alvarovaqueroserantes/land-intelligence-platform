/**
 * Curated ISO-3166-1 alpha-2 country list for the swarm run launcher.
 *
 * Southeast Asia (the platform's primary basin) is grouped first so the
 * operator can one-click the canonical SE-Asia focus; the rest of the world
 * follows by region. Undiscovered countries are intentionally selectable —
 * the country focus seeds *where the walk looks*, not where it has already
 * found candidates. Discovered-count badges come from the live candidate
 * summary (`useSwarmCandidates().summary.byCountry`), not this list.
 */

export interface SwarmCountry {
  /** ISO-3166-1 alpha-2 code (upper-case) — the value sent to the backend. */
  code: string;
  name: string;
}

export interface SwarmCountryGroup {
  region: string;
  countries: SwarmCountry[];
}

/** The canonical Southeast-Asia focus (matches the se_asia* swarm profiles). */
export const SE_ASIA_CODES: readonly string[] = [
  'MY', 'ID', 'TH', 'VN', 'PH', 'SG', 'KH', 'LA', 'MM', 'BN', 'TL',
];

export const SWARM_COUNTRY_GROUPS: readonly SwarmCountryGroup[] = [
  {
    region: 'Southeast Asia',
    countries: [
      { code: 'MY', name: 'CountryA' },
      { code: 'ID', name: 'CountryD' },
      { code: 'TH', name: 'CountryE' },
      { code: 'VN', name: 'CountryB' },
      { code: 'PH', name: 'CountryF' },
      { code: 'SG', name: 'CountryC' },
      { code: 'KH', name: 'CountryG' },
      { code: 'LA', name: 'CountryH' },
      { code: 'MM', name: 'CountryI' },
      { code: 'BN', name: 'CountryJ' },
      { code: 'TL', name: 'Timor-Leste' },
    ],
  },
  {
    region: 'East & South Asia',
    countries: [
      { code: 'IN', name: 'India' },
      { code: 'CN', name: 'China' },
      { code: 'JP', name: 'Japan' },
      { code: 'KR', name: 'South Korea' },
      { code: 'BD', name: 'Bangladesh' },
      { code: 'PK', name: 'Pakistan' },
      { code: 'LK', name: 'Sri Lanka' },
    ],
  },
  {
    region: 'Europe',
    countries: [
      { code: 'GB', name: 'United Kingdom' },
      { code: 'DE', name: 'Germany' },
      { code: 'FR', name: 'France' },
      { code: 'ES', name: 'Spain' },
      { code: 'IT', name: 'Italy' },
      { code: 'NL', name: 'Netherlands' },
      { code: 'PL', name: 'Poland' },
    ],
  },
  {
    region: 'Americas',
    countries: [
      { code: 'US', name: 'United States' },
      { code: 'BR', name: 'Brazil' },
      { code: 'MX', name: 'Mexico' },
      { code: 'CA', name: 'Canada' },
      { code: 'AR', name: 'Argentina' },
      { code: 'CO', name: 'Colombia' },
    ],
  },
  {
    region: 'Africa & Middle East',
    countries: [
      { code: 'NG', name: 'Nigeria' },
      { code: 'ZA', name: 'South Africa' },
      { code: 'EG', name: 'Egypt' },
      { code: 'KE', name: 'Kenya' },
      { code: 'AE', name: 'United Arab Emirates' },
      { code: 'SA', name: 'Saudi Arabia' },
    ],
  },
  {
    region: 'Oceania',
    countries: [
      { code: 'AU', name: 'Australia' },
      { code: 'NZ', name: 'New Zealand' },
    ],
  },
];

/** Flat code→name lookup across every group. */
export const SWARM_COUNTRY_NAMES: Record<string, string> = Object.fromEntries(
  SWARM_COUNTRY_GROUPS.flatMap((g) => g.countries.map((c) => [c.code, c.name])),
);

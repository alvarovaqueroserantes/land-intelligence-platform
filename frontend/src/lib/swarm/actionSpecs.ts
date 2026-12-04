/**
 * Param-form specs for the four operator-gated agent actions (Phase 3).
 *
 * The backend owns the action catalog (labels / danger / reversibility); this
 * module only describes how to *collect* each action's params in the cockpit —
 * the field set, control kind, defaults, and bounds. Keyed by the action
 * `name` so the panel renders the right form when the operator picks one. An
 * action with no spec here degrades to a no-params propose (still safe).
 */
import { SE_ASIA_CODES, SWARM_COUNTRY_NAMES } from './countries';

/** One asset class the curate form offers (matches the platform set). */
export const ASSET_CLASSES = [
  'industrial_land',
  'residential_land',
  'commercial_land',
  'agricultural_land',
  'mixed_development_land',
  'transit_oriented_land',
] as const;

/** A single param field in an action form. */
export type ActionFieldKind =
  | 'number'
  | 'text'
  | 'select'
  | 'countries'; // multi-select ISO2 chips

export interface ActionFieldBase {
  key: string;
  label: string;
  hint?: string;
}

export interface NumberField extends ActionFieldBase {
  kind: 'number';
  default: number;
  min?: number;
  max?: number;
  step?: number;
  /** Optional unit suffix shown after the input (e.g. "h", "€"). */
  unit?: string;
}

export interface TextField extends ActionFieldBase {
  kind: 'text';
  default: string;
  placeholder?: string;
}

export interface SelectField extends ActionFieldBase {
  kind: 'select';
  default: string;
  options: ReadonlyArray<{ value: string; label: string }>;
}

export interface CountriesField extends ActionFieldBase {
  kind: 'countries';
  /** ISO2 codes pre-selected when the form opens. */
  default: readonly string[];
}

export type ActionField = NumberField | TextField | SelectField | CountriesField;

/** The form spec for one action: an ordered list of param fields. */
export interface ActionSpec {
  fields: ActionField[];
}

const PROVIDER_OPTIONS = [
  { value: 'claude', label: 'Claude' },
  { value: 'deepseek', label: 'DeepSeek' },
] as const;

const SOLVER_OPTIONS = [
  { value: 'mean_variance', label: 'Mean-variance' },
  { value: 'binary_greedy', label: 'Binary greedy' },
] as const;

const ASSET_CLASS_OPTIONS = ASSET_CLASSES.map((c) => ({
  value: c,
  label: c.replace(/_/g, ' '),
}));

const ENTITY_TYPE_OPTIONS = [
  { value: 'company', label: 'Company' },
  { value: 'parcel', label: 'Parcel' },
  { value: 'catalyst', label: 'Catalyst' },
  { value: 'zoning_district', label: 'Zoning district' },
  { value: 'region', label: 'Region' },
] as const;

/** Country options for a `countries` field (region-agnostic flat list). */
export const COUNTRY_OPTIONS: ReadonlyArray<{ value: string; label: string }> = Object.entries(
  SWARM_COUNTRY_NAMES,
).map(([value, label]) => ({ value, label }));

/** Action `name` → its param-form spec. Unlisted actions take no params. */
export const ACTION_SPECS: Record<string, ActionSpec> = {
  launch_discovery_run: {
    fields: [
      { kind: 'countries', key: 'countries', label: 'Country focus', default: SE_ASIA_CODES },
      { kind: 'number', key: 'hours', label: 'Run length', default: 6, min: 1, max: 12, step: 1, unit: 'h' },
      {
        kind: 'select',
        key: 'provider',
        label: 'Discovery model',
        default: 'claude',
        options: PROVIDER_OPTIONS,
      },
      {
        kind: 'number',
        key: 'workers',
        label: 'Workers',
        default: 1,
        min: 1,
        max: 8,
        step: 1,
        hint: 'Region × asset-class parallelism caps real concurrency.',
      },
    ],
  },
  stop_discovery_run: { fields: [] },
  optimize_portfolio: {
    fields: [
      {
        kind: 'number',
        key: 'budget_eur',
        label: 'Budget',
        default: 50_000_000,
        min: 0,
        step: 1_000_000,
        unit: '€',
      },
      {
        kind: 'number',
        key: 'risk_aversion',
        label: 'Risk aversion',
        default: 1,
        min: 0,
        max: 10,
        step: 0.1,
        hint: '0 = return-seeking · higher = risk-averse.',
      },
      {
        kind: 'select',
        key: 'solver',
        label: 'Solver',
        default: 'mean_variance',
        options: SOLVER_OPTIONS,
      },
    ],
  },
  curate_kg: {
    fields: [
      { kind: 'text', key: 'canonical_name', label: 'Canonical name', default: '', placeholder: 'e.g. RegionL Waterfront Holdings' },
      {
        kind: 'select',
        key: 'country_iso2',
        label: 'Country',
        default: 'MY',
        options: COUNTRY_OPTIONS,
      },
      {
        kind: 'select',
        key: 'asset_class',
        label: 'Asset class',
        default: 'industrial_land',
        options: ASSET_CLASS_OPTIONS,
      },
      {
        kind: 'select',
        key: 'entity_type',
        label: 'Entity type',
        default: 'company',
        options: ENTITY_TYPE_OPTIONS,
      },
      {
        // The backend `curate_kg` action reads `params["land_relevance_score"]`
        // (src/agentic_layer/assistant/actions/registry.py) and stores it as the
        // entity's investment_score.
        kind: 'number',
        key: 'land_relevance_score',
        label: 'Investment score',
        default: 0.8,
        min: 0,
        max: 1,
        step: 0.05,
        hint: '0–1 — confidence the entity is a real land opportunity.',
      },
    ],
  },
};

/** Build the initial param object for an action from its spec defaults. */
export function initialParamsFor(action: string): Record<string, unknown> {
  const spec = ACTION_SPECS[action];
  if (!spec) return {};
  const out: Record<string, unknown> = {};
  for (const field of spec.fields) {
    if (field.kind === 'countries') out[field.key] = Array.from(field.default);
    else out[field.key] = field.default;
  }
  return out;
}

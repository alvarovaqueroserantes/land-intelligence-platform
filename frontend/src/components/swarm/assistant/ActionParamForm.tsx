'use client';

/**
 * ActionParamForm — collects the params for one operator-gated action.
 *
 * Renders the action's field spec (`lib/swarm/actionSpecs`) as a small,
 * accessible form: number / text / select / countries (multi-select chips). It
 * owns the param state and reports it up via `onChange` so the parent can
 * propose. Actions with no spec render a quiet "no parameters" line.
 */
import { useCallback } from 'react';
import { Chip } from '@/components/ui-v2/Chip';
import { Input } from '@/components/ui-v2/Input';
import { SWARM_COUNTRY_GROUPS } from '@/lib/swarm/countries';
import { ACTION_SPECS, type ActionField } from '@/lib/swarm/actionSpecs';

export interface ActionParamFormProps {
  action: string;
  params: Record<string, unknown>;
  onChange: (params: Record<string, unknown>) => void;
  disabled?: boolean;
}

function CountriesField({
  field,
  value,
  onSet,
  disabled,
}: {
  field: Extract<ActionField, { kind: 'countries' }>;
  value: string[];
  onSet: (next: string[]) => void;
  disabled?: boolean;
}) {
  const selected = new Set(value);
  const toggle = (code: string) => {
    const next = new Set(selected);
    if (next.has(code)) next.delete(code);
    else next.add(code);
    onSet(Array.from(next));
  };
  return (
    <fieldset className="min-w-0">
      <legend className="mb-1.5 text-caption-sm font-medium text-text-secondary">
        {field.label} · {selected.size} selected
      </legend>
      <div className="max-h-40 space-y-2 overflow-y-auto rounded-md border border-border-subtle bg-surface-canvas p-2">
        {SWARM_COUNTRY_GROUPS.map((g) => (
          <div key={g.region}>
            <p className="mb-1 text-caption-xs text-text-muted">{g.region}</p>
            <div className="flex flex-wrap gap-1.5">
              {g.countries.map((c) => (
                <Chip
                  key={c.code}
                  interactive
                  size="sm"
                  selected={selected.has(c.code)}
                  disabled={disabled}
                  onClick={() => toggle(c.code)}
                >
                  {c.name}
                </Chip>
              ))}
            </div>
          </div>
        ))}
      </div>
    </fieldset>
  );
}

export function ActionParamForm({ action, params, onChange, disabled }: ActionParamFormProps) {
  const spec = ACTION_SPECS[action];

  const setField = useCallback(
    (key: string, value: unknown) => {
      onChange({ ...params, [key]: value });
    },
    [params, onChange],
  );

  if (!spec || spec.fields.length === 0) {
    return (
      <p className="text-caption-sm text-text-muted">
        This action takes no parameters.
      </p>
    );
  }

  return (
    <div className="space-y-3">
      {spec.fields.map((field) => {
        if (field.kind === 'countries') {
          const value = Array.isArray(params[field.key])
            ? (params[field.key] as string[])
            : [];
          return (
            <CountriesField
              key={field.key}
              field={field}
              value={value}
              onSet={(next) => setField(field.key, next)}
              disabled={disabled}
            />
          );
        }

        if (field.kind === 'select') {
          const value = typeof params[field.key] === 'string' ? (params[field.key] as string) : field.default;
          const selectId = `action-${action}-${field.key}`;
          return (
            <div key={field.key} className="flex flex-col gap-1.5">
              <label htmlFor={selectId} className="text-caption-sm font-medium text-text-secondary">
                {field.label}
              </label>
              <select
                id={selectId}
                value={value}
                disabled={disabled}
                onChange={(e) => setField(field.key, e.target.value)}
                className="h-10 w-full rounded-md border border-border-strong bg-surface-sheet px-3 text-body-sm text-text-primary transition-colors duration-micro focus-visible:border-border-focus focus-visible:outline-none focus-visible:shadow-focus-green disabled:opacity-40"
              >
                {field.options.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
              {field.hint ? <p className="text-caption-xs text-text-muted">{field.hint}</p> : null}
            </div>
          );
        }

        if (field.kind === 'number') {
          const value =
            typeof params[field.key] === 'number' ? (params[field.key] as number) : field.default;
          return (
            <Input
              key={field.key}
              type="number"
              size="md"
              label={field.unit ? `${field.label} (${field.unit})` : field.label}
              hint={field.hint}
              value={Number.isFinite(value) ? value : ''}
              min={field.min}
              max={field.max}
              step={field.step}
              disabled={disabled}
              onChange={(e) => {
                const n = Number(e.target.value);
                setField(field.key, Number.isFinite(n) ? n : field.default);
              }}
            />
          );
        }

        // text
        const textValue = typeof params[field.key] === 'string' ? (params[field.key] as string) : field.default;
        return (
          <Input
            key={field.key}
            type="text"
            size="md"
            label={field.label}
            hint={field.hint}
            placeholder={field.placeholder}
            value={textValue}
            disabled={disabled}
            onChange={(e) => setField(field.key, e.target.value)}
          />
        );
      })}
    </div>
  );
}

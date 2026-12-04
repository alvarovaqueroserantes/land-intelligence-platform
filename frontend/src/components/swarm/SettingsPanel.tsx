'use client';

/**
 * /swarm → "Settings" tab — API Key Manager.
 *
 * Shows every API key the platform needs, whether it's configured, and lets
 * the operator add/edit keys directly from the cockpit. Keys are persisted
 * to the backend .env file via POST /api/v1/settings/keys.
 *
 * Provider status banner at top warns when LLM / Geo / Web Search providers
 * are missing critical keys.
 */
import { useCallback, useEffect, useState } from 'react';
import { Check, Eye, EyeOff, Key, Save, X } from 'lucide-react';
import { Card } from '@/components/ui-v2/Card';
import { Button } from '@/components/ui-v2/Button';
import { Chip } from '@/components/ui-v2/Chip';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { BackboneFlagsPanel } from './settings/BackboneFlagsPanel';
import { cn } from '@/lib/utils';

interface KeyStatus {
  configured: boolean;
  masked: string;
}

interface ProviderStatus {
  llm: { claude_configured: boolean; deepseek_configured: boolean; status: string; message: string };
  geo: { google_places: boolean; provider: string; status: string; message: string };
  web_search: { brave: boolean; tavily: boolean; provider: string; status: string; message: string };
  missing_keys: Array<{ key: string; label: string; url: string; configured: boolean; required: boolean; cost: string }>;
}

function ApiKeyRow({
  label,
  envKey,
  configured,
  masked,
  url,
  cost,
  placeholder,
  onSave,
}: {
  label: string; envKey: string; configured: boolean; masked: string;
  url?: string; cost?: string; placeholder?: string;
  onSave: (key: string, value: string) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [value, setValue] = useState('');
  const [show, setShow] = useState(false);
  const [saving, setSaving] = useState(false);

  const handleSave = async () => {
    if (!value.trim()) return;
    setSaving(true);
    await onSave(envKey, value.trim());
    setSaving(false);
    setEditing(false);
    setValue('');
  };

  return (
    <div className="flex items-center justify-between gap-3 border-b border-border-subtle py-2.5 last:border-b-0">
      <div className="min-w-0 flex-1">
        <div className="flex items-center gap-2">
          <span className="text-body-sm font-medium text-text-primary">{label}</span>
          <code className="text-mono-xs text-text-muted">{envKey}</code>
          {configured ? (
            <Chip size="sm" variant="brand" prefix={<Check size={10} strokeWidth={2} />}>Set</Chip>
          ) : (
            <Chip size="sm" variant="neutral">Missing</Chip>
          )}
          {cost ? (
            <span className="text-caption-xs text-text-muted">{cost}</span>
          ) : null}
        </div>
        {configured && !editing ? (
          <p className="mt-0.5 text-caption-xs text-text-muted font-mono">{masked}</p>
        ) : null}
        {url && !configured ? (
          <a href={url} target="_blank" rel="noopener noreferrer"
             className="mt-0.5 inline-block text-caption-xs text-brand-green-700 hover:underline">
            Get a key →
          </a>
        ) : null}
      </div>

      {editing ? (
        <div className="flex items-center gap-1.5">
          <div className="relative">
            <input
              type={show ? 'text' : 'password'}
              value={value}
              onChange={(e) => setValue(e.target.value)}
              placeholder={placeholder || 'sk-...'}
              className="h-8 w-56 rounded-md border border-border-strong bg-surface-sheet px-2.5 pr-8 text-caption-sm text-text-primary placeholder:text-text-muted focus-visible:outline-none focus-visible:shadow-focus-green"
              autoFocus
            />
            <button type="button" onClick={() => setShow(!show)}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 text-text-muted hover:text-text-primary">
              {show ? <EyeOff size={14} /> : <Eye size={14} />}
            </button>
          </div>
          <Button variant="ghost" size="sm" onClick={handleSave} loading={saving}>
            <Save size={14} />
          </Button>
          <Button variant="ghost" size="sm" onClick={() => { setEditing(false); setValue(''); }}>
            <X size={14} />
          </Button>
        </div>
      ) : (
        <Button variant="ghost" size="sm" onClick={() => setEditing(true)}>
          {configured ? 'Edit' : 'Add key'}
        </Button>
      )}
    </div>
  );
}

export function SettingsPanel() {
  const [providerStatus, setProviderStatus] = useState<ProviderStatus | null>(null);
  const [keys, setKeys] = useState<Record<string, KeyStatus>>({});
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState<string | null>(null);
  const [section, setSection] = useState<'keys' | 'backbone'>('keys');

  const fetchStatus = useCallback(async () => {
    try {
      const [pr, kr] = await Promise.all([
        fetch('/api/providers-status').then(r => r.json()),
        fetch('/api/settings-keys').then(r => r.json()),
      ]);
      setProviderStatus(pr);
      setKeys(kr.keys || {});
    } catch {
      setError('Backend unavailable');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { fetchStatus(); }, [fetchStatus]);

  const handleSave = async (key: string, value: string) => {
    try {
      const resp = await fetch('/api/settings-keys', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ keys: { [key]: value } }),
      });
      const data = await resp.json();
      if (data.status === 'ok') {
        setSaved(key);
        setTimeout(() => setSaved(null), 3000);
        fetchStatus(); // refresh
      }
    } catch {
      setError('Failed to save key');
    }
  };

  const missingCount = providerStatus?.missing_keys?.filter(k => !k.configured).length ?? 0;

  const KEY_LIST = [
    { label: 'DeepSeek API Key', envKey: 'DEEPSEEK_API_KEY', url: 'https://platform.deepseek.com/api_keys', cost: '$0.14/M input' },
    { label: 'Claude API Key', envKey: 'CLAUDE_API_KEY', url: 'https://console.anthropic.com/keys', cost: '$3/M input' },
    { label: 'Google Places API Key', envKey: 'GOOGLE_PLACES_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: '$17/1K' },
    { label: 'Google Routes API Key', envKey: 'GOOGLE_ROUTES_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: '$5/1K' },
    { label: 'Google Elevation API Key', envKey: 'GOOGLE_ELEVATION_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: '$5/1K' },
    { label: 'Brave Search API Key', envKey: 'BRAVE_SEARCH_API_KEY', url: 'https://brave.com/search/api/', cost: '$5/1K' },
    { label: 'Tavily API Key', envKey: 'TAVILY_API_KEY', url: 'https://tavily.com/', cost: '$8/1K' },
    { label: 'Serper API Key', envKey: 'SERPER_API_KEY', url: 'https://serper.dev/', cost: '$0.30/1K' },
    { label: 'Google Solar API Key', envKey: 'GOOGLE_SOLAR_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: 'optional' },
    { label: 'Google Air Quality Key', envKey: 'GOOGLE_AIR_QUALITY_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: 'optional' },
    { label: 'Google Address Validation', envKey: 'GOOGLE_ADDRESS_VALIDATION_API_KEY', url: 'https://console.cloud.google.com/apis/credentials', cost: 'optional' },
    { label: 'OpenCorporates API Key', envKey: 'OPENCORPORATES_API_KEY', url: 'https://opencorporates.com/api_accounts/new', cost: 'optional' },
    { label: 'HuggingFace Token', envKey: 'HF_TOKEN', url: 'https://huggingface.co/settings/tokens', cost: 'optional' },
  ];

  const DB_KEYS = [
    { label: 'Neo4j URI', envKey: 'NEO4J_URI', url: 'https://console.neo4j.io', cost: 'AuraDB',
      placeholder: 'neo4j+s://xxxx.databases.neo4j.io' },
    { label: 'Neo4j Username', envKey: 'NEO4J_USERNAME', url: 'https://console.neo4j.io', cost: 'AuraDB',
      placeholder: 'neo4j' },
    { label: 'Neo4j Password', envKey: 'NEO4J_PASSWORD', url: 'https://console.neo4j.io', cost: 'AuraDB',
      placeholder: 'your-password' },
    { label: 'Neo4j Database', envKey: 'NEO4J_DATABASE', url: 'https://console.neo4j.io', cost: 'AuraDB',
      placeholder: 'neo4j' },
    { label: 'Postgres DSN', envKey: 'REOS_POSTGRES_DSN', url: '', cost: 'optional',
      placeholder: '<REDACTED>host:5432/landintel' },
  ];

  const hasLlmKey = !!(
    providerStatus?.llm?.claude_configured || providerStatus?.llm?.deepseek_configured
  );

  const segment = (
    <div
      role="tablist"
      aria-label="Settings section"
      className="inline-flex items-center gap-1 rounded-md bg-stone-100 p-1"
    >
      {(['keys', 'backbone'] as const).map((value) => {
        const active = section === value;
        return (
          <button
            key={value}
            type="button"
            role="tab"
            aria-selected={active}
            onClick={() => setSection(value)}
            className={cn(
              'h-7 rounded-sm px-3 text-body-sm font-medium capitalize transition-colors duration-micro ease-out-expo',
              'focus-visible:outline-none focus-visible:shadow-focus-green',
              active
                ? 'bg-surface-sheet text-text-primary shadow-float'
                : 'text-text-secondary hover:text-text-primary',
            )}
          >
            {value}
          </button>
        );
      })}
    </div>
  );

  if (section === 'backbone') {
    return (
      <div className="space-y-4">
        {segment}
        <BackboneFlagsPanel llmKeyPresent={hasLlmKey} />
      </div>
    );
  }

  if (loading) {
    return (
      <div className="space-y-4">
        {segment}
        <div className="flex items-center justify-center py-20">
          <span className="block h-3 w-32 rounded-full bg-brand-gradient animate-pulse" />
        </div>
      </div>
    );
  }

  if (error && !providerStatus) {
    return (
      <div className="space-y-4">
        {segment}
        <EmptyState icon={<Key size={48} />} title="Backend unavailable" description={error} tone="error" />
      </div>
    );
  }

  return (
    <div className="space-y-4">
      {segment}
      {/* Provider status banner */}
      {missingCount > 0 ? (
        <div role="alert" className="flex items-start gap-3 rounded-lg border border-signal-conditional/40 bg-signal-conditional-soft/40 px-4 py-3">
          <Key size={18} className="mt-0.5 shrink-0 text-amber-600" />
          <div>
            <p className="text-body-sm font-medium text-stone-900">
              {missingCount} API key{missingCount > 1 ? 's' : ''} missing
            </p>
            <p className="text-caption-sm text-stone-600">
              {providerStatus?.llm?.status !== 'ready' ? 'LLM provider needs a key to run. ' : ''}
              Add keys below or switch to Free/OSM mode in the Map tab.
            </p>
          </div>
        </div>
      ) : (
        <div className="flex items-center gap-2 rounded-lg border border-border-subtle bg-surface-sheet px-4 py-3">
          <Check size={16} className="text-green-600" />
          <p className="text-body-sm text-text-primary">All API keys configured — platform ready.</p>
        </div>
      )}

      {/* LLM Keys */}
      <Card variant="flat" padding="none">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">LLM Providers</p>
        </header>
        <div className="px-4 py-1">
          {KEY_LIST.filter(k => k.envKey.includes('DEEPSEEK') || k.envKey.includes('CLAUDE')).map(k => (
            <ApiKeyRow key={k.envKey} {...k} configured={keys[k.envKey]?.configured ?? false} masked={keys[k.envKey]?.masked ?? ''} onSave={handleSave} />
          ))}
        </div>
      </Card>

      {/* Google Cloud Keys */}
      <Card variant="flat" padding="none">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">Google Cloud APIs</p>
        </header>
        <div className="px-4 py-1">
          {KEY_LIST.filter(k => k.envKey.startsWith('GOOGLE_')).map(k => (
            <ApiKeyRow key={k.envKey} {...k} configured={keys[k.envKey]?.configured ?? false} masked={keys[k.envKey]?.masked ?? ''} onSave={handleSave} />
          ))}
        </div>
      </Card>

      {/* Web Search Keys */}
      <Card variant="flat" padding="none">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">Web Search APIs</p>
        </header>
        <div className="px-4 py-1">
          {KEY_LIST.filter(k => ['BRAVE_SEARCH_API_KEY', 'TAVILY_API_KEY', 'SERPER_API_KEY'].includes(k.envKey)).map(k => (
            <ApiKeyRow key={k.envKey} {...k} configured={keys[k.envKey]?.configured ?? false} masked={keys[k.envKey]?.masked ?? ''} onSave={handleSave} />
          ))}
        </div>
      </Card>

      {/* Other Keys */}
      <Card variant="flat" padding="none">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">Other</p>
        </header>
        <div className="px-4 py-1">
          {KEY_LIST.filter(k => !k.envKey.includes('DEEPSEEK') && !k.envKey.includes('CLAUDE') && !k.envKey.startsWith('GOOGLE_') && !['BRAVE_SEARCH_API_KEY', 'TAVILY_API_KEY', 'SERPER_API_KEY'].includes(k.envKey)).map(k => (
            <ApiKeyRow key={k.envKey} {...k} configured={keys[k.envKey]?.configured ?? false} masked={keys[k.envKey]?.masked ?? ''} onSave={handleSave} />
          ))}
        </div>
      </Card>

      {/* Database Connections */}
      <Card variant="flat" padding="none">
        <header className="border-b border-border-subtle px-4 py-3">
          <p className="text-body-sm font-medium text-text-primary">Databases</p>
          <p className="text-caption-xs text-text-muted mt-0.5">Neo4j AuraDB + Postgres — optional, JSON store is the default</p>
        </header>
        <div className="px-4 py-1">
          {DB_KEYS.map(k => (
            <ApiKeyRow key={k.envKey} {...k} configured={keys[k.envKey]?.configured ?? false} masked={keys[k.envKey]?.masked ?? ''} onSave={handleSave} />
          ))}
        </div>
      </Card>

      {saved ? (
        <p className="text-caption-sm text-green-600 text-center">✓ {saved} saved successfully</p>
      ) : null}
    </div>
  );
}

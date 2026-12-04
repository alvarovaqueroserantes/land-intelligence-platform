'use client';

/**
 * CodeArtifactCard — renders a `CodeArtifact` (e.g. a generated Cypher query)
 * as a syntax-highlighted block with a copy button.
 *
 * Highlighter: `react-syntax-highlighter` (prism-light), dynamically imported
 * with only the languages we register, so it stays off the initial bundle and
 * adds nothing until a code artifact actually renders. The theme is a custom,
 * brand-aligned light palette matching the existing `prose-code` look (green
 * keywords on a stone surface) rather than a heavy prebuilt theme.
 */
import dynamic from 'next/dynamic';
import { useCallback, useState, type ComponentType } from 'react';
import { Check, Code2, Copy } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import type { CodeArtifact } from '@/lib/api/assistant';
import { ArtifactShell } from './ArtifactShell';

/* Languages we register on prism-light (keeps the chunk small). */
const SUPPORTED_LANGUAGES = ['cypher', 'sql', 'python', 'json', 'bash', 'javascript'] as const;
type SupportedLanguage = (typeof SUPPORTED_LANGUAGES)[number];

function resolveLanguage(lang: string): SupportedLanguage | 'text' {
  const l = lang.toLowerCase();
  if ((SUPPORTED_LANGUAGES as readonly string[]).includes(l)) return l as SupportedLanguage;
  if (l === 'py') return 'python';
  if (l === 'js' || l === 'ts' || l === 'typescript') return 'javascript';
  if (l === 'sh' || l === 'shell') return 'bash';
  return 'text';
}

interface HighlighterProps {
  language: string;
  children: string;
  /** Fired once the highlighter has mounted, so the plain fallback can hide. */
  onReady?: () => void;
}

// A self-contained, lazily-loaded highlighter: registers languages + a brand
// theme inside the dynamic chunk so nothing leaks into the main bundle.
const Highlighter = dynamic<HighlighterProps>(
  async () => {
    const [{ PrismLight }, cypher, sql, python, json, bash, javascript] = await Promise.all([
      import('react-syntax-highlighter'),
      import('react-syntax-highlighter/dist/esm/languages/prism/cypher'),
      import('react-syntax-highlighter/dist/esm/languages/prism/sql'),
      import('react-syntax-highlighter/dist/esm/languages/prism/python'),
      import('react-syntax-highlighter/dist/esm/languages/prism/json'),
      import('react-syntax-highlighter/dist/esm/languages/prism/bash'),
      import('react-syntax-highlighter/dist/esm/languages/prism/javascript'),
    ]);
    PrismLight.registerLanguage('cypher', cypher.default);
    PrismLight.registerLanguage('sql', sql.default);
    PrismLight.registerLanguage('python', python.default);
    PrismLight.registerLanguage('json', json.default);
    PrismLight.registerLanguage('bash', bash.default);
    PrismLight.registerLanguage('javascript', javascript.default);

    // Brand-aligned light theme (green keywords on stone), matching prose-code.
    const theme: Record<string, React.CSSProperties> = {
      'pre[class*="language-"]': { background: 'transparent', margin: 0 },
      'code[class*="language-"]': { color: '#1c1917', fontFamily: 'inherit' },
      comment: { color: '#a8a29e', fontStyle: 'italic' },
      keyword: { color: '#4A7C2A', fontWeight: 600 },
      'class-name': { color: '#0f766e' },
      function: { color: '#0f766e' },
      string: { color: '#b45309' },
      number: { color: '#b45309' },
      operator: { color: '#57534e' },
      punctuation: { color: '#78716c' },
      property: { color: '#0f766e' },
      boolean: { color: '#4A7C2A' },
    };

    function Inner({ language, children, onReady }: HighlighterProps) {
      const resolved = resolveLanguage(language);
      // Signal the parent on first paint so the plain fallback can step aside.
      if (onReady) queueMicrotask(onReady);
      return (
        <PrismLight
          language={resolved === 'text' ? undefined : resolved}
          style={theme}
          customStyle={{ background: 'transparent', padding: 0, margin: 0, fontSize: '0.8125rem' }}
          codeTagProps={{ className: 'font-mono' }}
          PreTag="div"
        >
          {children}
        </PrismLight>
      );
    }
    return Inner as ComponentType<HighlighterProps>;
  },
  {
    ssr: false,
    // Pre-highlight fallback: plain monospace so the source is readable instantly
    // (and html2canvas can capture it even before the highlighter chunk loads).
    loading: () => null,
  },
);

/** Plain, dependency-free monospace fallback — always present beneath the highlighter. */
function PlainCode({ source }: { source: string }) {
  return (
    <pre className="m-0 whitespace-pre font-mono text-[0.8125rem] leading-relaxed text-text-primary">
      {source}
    </pre>
  );
}

export function CodeArtifactCard({ artifact }: { artifact: CodeArtifact }) {
  const [copied, setCopied] = useState(false);
  const [highlighted, setHighlighted] = useState(false);

  const copy = useCallback(async () => {
    try {
      await navigator.clipboard.writeText(artifact.source);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard denied — no-op; the source stays on screen.
    }
  }, [artifact.source]);

  return (
    <ArtifactShell
      title={artifact.title}
      icon={<Code2 size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />}
      meta={artifact.language}
      actions={
        <Button
          variant="ghost"
          size="xs"
          onClick={copy}
          className="gap-1"
          aria-label={copied ? 'Copied' : 'Copy code'}
          title="Copy code"
        >
          {copied ? (
            <Check size={12} strokeWidth={1.75} aria-hidden="true" className="text-brand-green-700" />
          ) : (
            <Copy size={12} strokeWidth={1.5} aria-hidden="true" />
          )}
          {copied ? 'Copied' : 'Copy'}
        </Button>
      }
    >
      <div className="overflow-x-auto rounded-md border border-border-subtle bg-stone-50 p-3">
        {artifact.source ? (
          <>
            {/* Plain source renders instantly (and stays for html2canvas + a11y
                fallback); the colored highlighter swaps in once its chunk loads. */}
            {!highlighted ? <PlainCode source={artifact.source} /> : null}
            <div className={highlighted ? '' : 'sr-only'} aria-hidden={!highlighted}>
              <Highlighter language={artifact.language} onReady={() => setHighlighted(true)}>
                {artifact.source}
              </Highlighter>
            </div>
          </>
        ) : (
          <p className="text-caption-xs text-text-muted">No source.</p>
        )}
      </div>
    </ArtifactShell>
  );
}

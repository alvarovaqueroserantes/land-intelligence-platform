'use client';

/**
 * ImageArtifactCard — renders an `ImageArtifact`. Forward-ready: draws nothing
 * unless `src` is present (the narrower already drops src-less images, but we
 * guard here too). Uses a plain <img> (not next/image) because the source is an
 * arbitrary agent-supplied URL with no known loader/domain allowlist.
 */
import { useState } from 'react';
import { ImageIcon } from 'lucide-react';
import type { ImageArtifact } from '@/lib/api/assistant';
import { ArtifactShell } from './ArtifactShell';

export function ImageArtifactCard({ artifact }: { artifact: ImageArtifact }) {
  const [errored, setErrored] = useState(false);

  // No src → render nothing (forward-ready contract).
  if (!artifact.src) return null;

  return (
    <ArtifactShell
      title={artifact.title}
      icon={<ImageIcon size={13} strokeWidth={1.5} aria-hidden="true" className="text-brand-green-700" />}
    >
      <figure className="m-0">
        <div className="overflow-hidden rounded-md border border-border-subtle bg-stone-50">
          {errored ? (
            <p className="px-4 py-8 text-center text-caption-sm text-text-muted">
              Could not load this image.
            </p>
          ) : (
            // eslint-disable-next-line @next/next/no-img-element -- arbitrary agent URL, no next/image loader allowlist
            <img
              src={artifact.src}
              alt={artifact.caption || artifact.title}
              className="block h-auto max-h-[420px] w-full object-contain"
              loading="lazy"
              onError={() => setErrored(true)}
            />
          )}
        </div>
        {artifact.caption ? (
          <figcaption className="mt-1.5 text-caption-xs text-text-muted">{artifact.caption}</figcaption>
        ) : null}
      </figure>
    </ArtifactShell>
  );
}

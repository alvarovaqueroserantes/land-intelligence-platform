'use client';

/**
 * Platform · Phase 5 — ConfirmDialog
 *
 * Reusable destructive-action confirmation. Centered modal, focus-trap
 * via @radix-ui/react-dialog. Two buttons (Cancel / Confirm) with the
 * Confirm button tinted by `tone` (default 'destructive').
 */
import { type ReactNode, useEffect, useState } from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { AlertTriangle } from 'lucide-react';
import { Button } from './Button';
import { cn } from '@/lib/utils';

export interface ConfirmDialogProps {
  open: boolean;
  onOpenChange: (next: boolean) => void;
  title: ReactNode;
  description?: ReactNode;
  confirmLabel?: string;
  cancelLabel?: string;
  /** 'destructive' (rose) or 'primary' (brand green). Default destructive. */
  tone?: 'destructive' | 'primary';
  loading?: boolean;
  /**
   * When set, the operator must type this exact string (e.g. "DELETE") before the
   * confirm button enables — a friction gate for irreversible actions. Additive;
   * omit it and the dialog behaves exactly as before.
   */
  requireTypedText?: string;
  onConfirm: () => void | Promise<void>;
}

export function ConfirmDialog({
  open,
  onOpenChange,
  title,
  description,
  confirmLabel = 'Confirm',
  cancelLabel = 'Cancel',
  tone = 'destructive',
  loading = false,
  requireTypedText,
  onConfirm,
}: ConfirmDialogProps) {
  const [typed, setTyped] = useState('');
  useEffect(() => {
    if (!open) setTyped('');
  }, [open]);
  const typedOk = !requireTypedText || typed === requireTypedText;
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay
          className={cn(
            'fixed inset-0 z-modal bg-overlay-scrim backdrop-blur-sm',
            'data-[state=open]:animate-in data-[state=open]:fade-in',
            'data-[state=closed]:animate-out data-[state=closed]:fade-out',
          )}
        />
        <Dialog.Content
          className={cn(
            'fixed left-1/2 top-1/2 z-modal w-[min(440px,calc(100vw-32px))] -translate-x-1/2 -translate-y-1/2',
            'overflow-hidden rounded-lg border border-border-subtle bg-surface-sheet shadow-modal',
            'data-[state=open]:animate-in data-[state=open]:fade-in data-[state=open]:zoom-in-95',
            'data-[state=closed]:animate-out data-[state=closed]:fade-out',
          )}
        >
          <header className="flex items-start gap-3 px-5 pt-5">
            <span
              className={cn(
                'inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-full',
                tone === 'destructive' ? 'bg-signal-halt-soft text-signal-halt' : 'bg-signal-proceed-soft text-brand-green-700',
              )}
              aria-hidden="true"
            >
              <AlertTriangle size={16} strokeWidth={1.75} />
            </span>
            <div className="min-w-0">
              <Dialog.Title className="text-title-sm font-semibold text-text-primary">
                {title}
              </Dialog.Title>
              {description ? (
                <Dialog.Description className="mt-1 text-body-sm text-text-secondary">
                  {description}
                </Dialog.Description>
              ) : null}
              {requireTypedText ? (
                <div className="mt-3">
                  <label className="block text-caption-sm text-text-secondary">
                    Type <span className="font-mono font-semibold text-text-primary">{requireTypedText}</span> to confirm
                  </label>
                  <input
                    type="text"
                    value={typed}
                    onChange={(e) => setTyped(e.target.value)}
                    disabled={loading}
                    autoComplete="off"
                    aria-label={`Type ${requireTypedText} to confirm`}
                    className={cn(
                      'mt-1.5 w-full rounded-md border border-border-subtle bg-surface-canvas px-2.5 py-1.5',
                      'font-mono text-body-sm text-text-primary',
                      'focus-visible:outline-none focus-visible:shadow-focus-green',
                    )}
                  />
                </div>
              ) : null}
            </div>
          </header>
          <footer className="mt-5 flex items-center justify-end gap-2 border-t border-border-subtle bg-stone-50 px-5 py-3">
            <Dialog.Close asChild>
              <Button variant="ghost" size="sm" disabled={loading}>
                {cancelLabel}
              </Button>
            </Dialog.Close>
            <Button
              size="sm"
              variant={tone === 'destructive' ? 'destructive' : 'primary'}
              loading={loading}
              disabled={!typedOk}
              onClick={() => void onConfirm()}
            >
              {confirmLabel}
            </Button>
          </footer>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

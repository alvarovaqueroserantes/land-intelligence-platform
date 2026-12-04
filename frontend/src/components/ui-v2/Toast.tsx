'use client';

/**
 * Platform · Phase 5 Slice 3.2 — Toast + ToastPortal
 *
 * Zustand-backed toast queue with a single global portal mount. Replaces
 * the unmounted `components/ui/Toast.tsx` (legacy) and the inline
 * `useState` toast pattern in `/runs`.
 *
 * Variants: info · success · warning · error. Error toasts are
 * manual-dismiss; others auto-dismiss after `duration` (default 4000ms).
 */
import { useEffect, useId, useState } from 'react';
import { create } from 'zustand';
import { CheckCircle2, AlertTriangle, XCircle, Info, X } from 'lucide-react';
import { cn } from '@/lib/utils';

export type ToastVariant = 'info' | 'success' | 'warning' | 'error';

export interface ToastInput {
  id?: string;
  variant?: ToastVariant;
  title: string;
  description?: string;
  action?: { label: string; onClick: () => void };
  duration?: number;
}

interface Toast extends Required<Omit<ToastInput, 'description' | 'action' | 'duration'>> {
  description?: string;
  action?: { label: string; onClick: () => void };
  duration: number;
}

interface ToastState {
  toasts: Toast[];
  show: (input: ToastInput) => string;
  dismiss: (id: string) => void;
  clear: () => void;
}

const MAX_TOASTS = 3;

export const useToastStore = create<ToastState>((set) => ({
  toasts: [],
  show: (input) => {
    const id = input.id ?? `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    const toast: Toast = {
      id,
      variant: input.variant ?? 'info',
      title: input.title,
      description: input.description,
      action: input.action,
      duration:
        input.duration ?? (input.variant === 'error' ? Number.POSITIVE_INFINITY : 4000),
    };
    set((s) => ({
      toasts: [...s.toasts.slice(-(MAX_TOASTS - 1)), toast],
    }));
    return id;
  },
  dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
  clear: () => set({ toasts: [] }),
}));

const variantStyles: Record<ToastVariant, { ring: string; icon: React.ReactNode }> = {
  info: {
    ring: 'border-signal-info/30 bg-signal-info-soft',
    icon: <Info size={18} strokeWidth={1.5} className="text-signal-info" />,
  },
  success: {
    ring: 'border-brand-green-300 bg-signal-proceed-soft',
    icon: <CheckCircle2 size={18} strokeWidth={1.5} className="text-brand-green-700" />,
  },
  warning: {
    ring: 'border-signal-conditional/40 bg-signal-conditional-soft',
    icon: <AlertTriangle size={18} strokeWidth={1.5} className="text-signal-conditional" />,
  },
  error: {
    ring: 'border-signal-halt/30 bg-signal-halt-soft',
    icon: <XCircle size={18} strokeWidth={1.5} className="text-signal-halt" />,
  },
};

function ToastCard({ toast }: { toast: Toast }) {
  const dismiss = useToastStore((s) => s.dismiss);
  const styles = variantStyles[toast.variant];

  useEffect(() => {
    if (!Number.isFinite(toast.duration)) return;
    const t = setTimeout(() => dismiss(toast.id), toast.duration);
    return () => clearTimeout(t);
  }, [toast.id, toast.duration, dismiss]);

  return (
    <div
      role={toast.variant === 'error' || toast.variant === 'warning' ? 'alert' : 'status'}
      aria-live={toast.variant === 'error' ? 'assertive' : 'polite'}
      className={cn(
        'pointer-events-auto flex w-[360px] items-start gap-3 rounded-md border bg-surface-sheet p-3 shadow-float',
        styles.ring,
        'animate-in slide-in-from-bottom-2 fade-in duration-medium',
      )}
    >
      <span className="mt-0.5 inline-flex shrink-0">{styles.icon}</span>
      <div className="min-w-0 flex-1">
        <p className="text-body-sm font-medium text-text-primary">{toast.title}</p>
        {toast.description ? (
          <p className="mt-0.5 text-caption-sm text-text-secondary">{toast.description}</p>
        ) : null}
        {toast.action ? (
          <button
            type="button"
            onClick={() => {
              toast.action?.onClick();
              dismiss(toast.id);
            }}
            className="mt-2 text-caption-sm font-medium text-brand-green-700 underline-offset-2 hover:underline"
          >
            {toast.action.label}
          </button>
        ) : null}
      </div>
      <button
        type="button"
        aria-label="Dismiss"
        onClick={() => dismiss(toast.id)}
        className="-mr-1 -mt-1 inline-flex h-7 w-7 items-center justify-center rounded-sm text-text-muted transition-colors duration-micro hover:bg-stone-100 focus-visible:outline-none focus-visible:shadow-focus-green"
      >
        <X size={14} strokeWidth={1.5} />
      </button>
    </div>
  );
}

export function ToastPortal() {
  const toasts = useToastStore((s) => s.toasts);
  const portalId = useId();
  // Hydration guard
  const [mounted, setMounted] = useState(false);
  useEffect(() => setMounted(true), []);
  if (!mounted) return null;
  return (
    <div
      id={portalId}
      className="pointer-events-none fixed bottom-6 left-1/2 z-toast flex -translate-x-1/2 flex-col items-center gap-2"
    >
      {toasts.map((t) => (
        <ToastCard key={t.id} toast={t} />
      ))}
    </div>
  );
}

/** Imperative helper — `toast.success("Saved")` from anywhere. */
export const toast = {
  show: (input: ToastInput) => useToastStore.getState().show(input),
  info:    (title: string, description?: string) =>
    useToastStore.getState().show({ variant: 'info', title, description }),
  success: (title: string, description?: string) =>
    useToastStore.getState().show({ variant: 'success', title, description }),
  warning: (title: string, description?: string) =>
    useToastStore.getState().show({ variant: 'warning', title, description }),
  error:   (title: string, description?: string) =>
    useToastStore.getState().show({ variant: 'error', title, description }),
  dismiss: (id: string) => useToastStore.getState().dismiss(id),
};

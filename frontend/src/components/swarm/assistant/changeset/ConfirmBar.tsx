'use client';

/**
 * ConfirmBar — apply / cancel gate for a previewed change-set (Phase 3).
 *
 * Apply is disabled until the dry-run is clean (`applicable`). When any op is a
 * delete, the operator must type "DELETE" in the {@link ConfirmDialog}
 * (`requireTypedText`) before the commit fires — friction for irreversible work.
 */
import { useState } from 'react';
import { Check, X } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';
import { ConfirmDialog } from '@/components/ui-v2/ConfirmDialog';

export interface ConfirmBarProps {
  /** True when the dry-run staged cleanly (apply is safe to offer). */
  applicable: boolean;
  /** True when any staged op deletes — forces a typed confirm. */
  hasDelete: boolean;
  applying: boolean;
  onApply: () => void | Promise<void>;
  onCancel: () => void;
}

export function ConfirmBar({ applicable, hasDelete, applying, onApply, onCancel }: ConfirmBarProps) {
  const [confirmOpen, setConfirmOpen] = useState(false);

  const requestApply = () => {
    if (hasDelete) {
      setConfirmOpen(true);
      return;
    }
    void onApply();
  };

  return (
    <div className="flex items-center justify-end gap-2">
      <Button variant="ghost" size="sm" onClick={onCancel} disabled={applying} iconLeft={<X size={14} strokeWidth={1.75} />}>
        Cancel
      </Button>
      <Button
        variant={hasDelete ? 'destructive' : 'primary'}
        size="sm"
        onClick={requestApply}
        loading={applying}
        disabled={!applicable}
        iconLeft={!applying ? <Check size={14} strokeWidth={1.75} /> : undefined}
      >
        Apply changes
      </Button>

      <ConfirmDialog
        open={confirmOpen}
        onOpenChange={setConfirmOpen}
        tone="destructive"
        title="Apply a deletion?"
        description="This change-set deletes one or more records. This is applied atomically and can be undone from the audit trail, but type DELETE to confirm."
        confirmLabel="Apply changes"
        requireTypedText="DELETE"
        loading={applying}
        onConfirm={() => {
          setConfirmOpen(false);
          void onApply();
        }}
      />
    </div>
  );
}

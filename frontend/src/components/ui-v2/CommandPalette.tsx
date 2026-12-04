'use client';

/**
 * Platform · Phase 5 Slice 3.4 — CommandPalette shell
 *
 * Wraps `cmdk` into the Platform visual language. The actual command
 * sections (Navigate / Run / Search / Map / Open / Help) are wired in
 * Slice 9 — this primitive is the surface they will register against.
 *
 * Open: ⌘K / Ctrl+K from anywhere. Closes on Esc.
 */
import {
  createContext,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from 'react';
import { Command } from 'cmdk';
import * as Dialog from '@radix-ui/react-dialog';
import { Search } from 'lucide-react';
import { cn } from '@/lib/utils';

interface CommandPaletteContextValue {
  open: boolean;
  setOpen: (next: boolean) => void;
  toggle: () => void;
}

const CommandPaletteContext = createContext<CommandPaletteContextValue | null>(null);

export function useCommandPalette() {
  const ctx = useContext(CommandPaletteContext);
  if (!ctx) throw new Error('useCommandPalette must be used within <CommandPaletteProvider>');
  return ctx;
}

export function CommandPaletteProvider({ children }: { children: ReactNode }) {
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.key === 'k' || e.key === 'K') && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        setOpen((o) => !o);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <CommandPaletteContext.Provider
      value={{ open, setOpen, toggle: () => setOpen((o) => !o) }}
    >
      {children}
    </CommandPaletteContext.Provider>
  );
}

/** Group container — visually separates command sections. */
export function CommandGroup({
  heading,
  children,
}: {
  heading: string;
  children: ReactNode;
}) {
  return (
    <Command.Group
      heading={heading}
      className="px-2 py-1.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted [&_[cmdk-group-heading]]:px-2 [&_[cmdk-group-heading]]:py-1.5"
    >
      {children}
    </Command.Group>
  );
}

export interface CommandItemProps {
  /** Shown as the label. */
  children: ReactNode;
  /** Optional leading icon. */
  icon?: ReactNode;
  /** Optional trailing keyboard hint, e.g. "⌘1" or "G then S". */
  shortcut?: string;
  /** Stable key for search ranking and selection. */
  value?: string;
  /** Called when the item is selected via mouse or Enter. */
  onSelect?: () => void;
  /** Disable the item. */
  disabled?: boolean;
}

export function CommandItem({
  children,
  icon,
  shortcut,
  value,
  onSelect,
  disabled,
}: CommandItemProps) {
  return (
    <Command.Item
      value={value}
      disabled={disabled}
      onSelect={onSelect}
      className={cn(
        'flex h-9 cursor-pointer select-none items-center gap-3 rounded-md px-3 text-body-sm text-text-primary',
        'aria-selected:bg-stone-100 aria-selected:text-text-primary',
        'data-[disabled=true]:opacity-40 data-[disabled=true]:cursor-not-allowed',
      )}
    >
      {icon ? (
        <span className="text-text-muted" aria-hidden="true">
          {icon}
        </span>
      ) : null}
      <span className="flex-1">{children}</span>
      {shortcut ? (
        <span className="font-mono text-caption-xs text-text-muted">{shortcut}</span>
      ) : null}
    </Command.Item>
  );
}

/**
 * Root command palette. The `children` prop is where Slice 9 will mount
 * the sectioned command list. Empty state shipped here as default.
 */
export function CommandPaletteShell({
  children,
  placeholder = 'Search runs, scenarios, places…',
}: {
  children?: ReactNode;
  placeholder?: string;
}) {
  const { open, setOpen } = useCommandPalette();

  return (
    <Dialog.Root open={open} onOpenChange={setOpen}>
      <Dialog.Portal>
        <Dialog.Overlay
          className={cn(
            'fixed inset-0 z-palette bg-overlay-scrim backdrop-blur-sm',
            'data-[state=open]:animate-in data-[state=open]:fade-in',
            'data-[state=closed]:animate-out data-[state=closed]:fade-out',
          )}
        />
        <Dialog.Content
          className={cn(
            'fixed left-1/2 top-1/4 z-palette w-[min(640px,calc(100vw-32px))] -translate-x-1/2 overflow-hidden rounded-lg border border-border-subtle bg-surface-sheet shadow-modal',
            'data-[state=open]:animate-in data-[state=open]:fade-in data-[state=open]:zoom-in-95',
            'data-[state=closed]:animate-out data-[state=closed]:fade-out',
          )}
        >
          <Dialog.Title className="sr-only">Command palette</Dialog.Title>
          <Command
            label="Command palette"
            loop
            className="flex flex-col"
          >
            <div className="flex items-center gap-2 border-b border-border-subtle px-3">
              <Search size={16} strokeWidth={1.5} className="text-text-muted" />
              <Command.Input
                placeholder={placeholder}
                className="h-12 flex-1 bg-transparent text-body-md text-text-primary placeholder:text-text-muted focus:outline-none"
              />
              <span className="hidden font-mono text-caption-xs text-text-muted md:inline">
                Esc
              </span>
            </div>
            <Command.List className="max-h-[420px] overflow-y-auto py-2">
              <Command.Empty className="px-4 py-6 text-center text-body-sm text-text-muted">
                No matches.
              </Command.Empty>
              {children}
            </Command.List>
          </Command>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

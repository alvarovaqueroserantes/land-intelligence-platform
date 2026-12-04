'use client';

/**
 * Platform · Phase 5 Slice 3.2 — Sheet
 *
 * Backbone primitive. Powers slots B (left), C (right), and F (modal stack).
 * Built on @radix-ui/react-dialog. Headless behavior (focus trap, ARIA,
 * Esc-to-close, scroll lock) + Platform visual layer (overlay-sheet,
 * spring-glide motion, depth-of-stack-ready z-index).
 */
import {
  forwardRef,
  type ComponentPropsWithoutRef,
  type ElementRef,
  type ReactNode,
} from 'react';
import * as Dialog from '@radix-ui/react-dialog';
import { cva, type VariantProps } from 'class-variance-authority';
import { X } from 'lucide-react';
import { cn } from '@/lib/utils';

const sheetVariants = cva(
  [
    'fixed z-modal bg-overlay-sheet text-text-primary',
    'shadow-modal backdrop-blur-xl backdrop-saturate-150',
    'flex flex-col',
    'transition-transform duration-medium ease-out-expo',
    'data-[state=open]:animate-in data-[state=closed]:animate-out',
  ],
  {
    variants: {
      position: {
        left:
          'inset-y-0 left-0 h-full border-r border-border-subtle ' +
          'data-[state=open]:slide-in-from-left data-[state=closed]:slide-out-to-left',
        right:
          'inset-y-0 right-0 h-full border-l border-border-subtle ' +
          'data-[state=open]:slide-in-from-right data-[state=closed]:slide-out-to-right',
        top:
          'inset-x-0 top-0 w-full border-b border-border-subtle ' +
          'data-[state=open]:slide-in-from-top data-[state=closed]:slide-out-to-top',
        bottom:
          'inset-x-0 bottom-0 w-full border-t border-border-subtle ' +
          'data-[state=open]:slide-in-from-bottom data-[state=closed]:slide-out-to-bottom',
        center:
          'left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-lg border border-border-subtle',
      },
      size: {
        sm: '',
        md: '',
        lg: '',
        xl: '',
        full: '',
      },
    },
    compoundVariants: [
      // Width for left/right sheets
      { position: 'left',  size: 'sm',  className: 'w-[320px]' },
      { position: 'left',  size: 'md',  className: 'w-[420px]' },
      { position: 'left',  size: 'lg',  className: 'w-[560px]' },
      { position: 'left',  size: 'xl',  className: 'w-[720px]' },
      { position: 'left',  size: 'full', className: 'w-full' },
      { position: 'right', size: 'sm',  className: 'w-[320px]' },
      { position: 'right', size: 'md',  className: 'w-[420px]' },
      { position: 'right', size: 'lg',  className: 'w-[560px]' },
      { position: 'right', size: 'xl',  className: 'w-[720px]' },
      { position: 'right', size: 'full', className: 'w-full' },
      // Height for top/bottom sheets
      { position: 'top',    size: 'sm',  className: 'max-h-[40vh]' },
      { position: 'top',    size: 'md',  className: 'max-h-[60vh]' },
      { position: 'top',    size: 'lg',  className: 'max-h-[80vh]' },
      { position: 'bottom', size: 'sm',  className: 'max-h-[40vh]' },
      { position: 'bottom', size: 'md',  className: 'max-h-[60vh]' },
      { position: 'bottom', size: 'lg',  className: 'max-h-[80vh]' },
      // Size for centered sheets
      { position: 'center', size: 'sm',  className: 'w-[400px] max-h-[80vh]' },
      { position: 'center', size: 'md',  className: 'w-[560px] max-h-[80vh]' },
      { position: 'center', size: 'lg',  className: 'w-[720px] max-h-[80vh]' },
    ],
    defaultVariants: {
      position: 'right',
      size: 'md',
    },
  },
);

export const Sheet = Dialog.Root;
export const SheetTrigger = Dialog.Trigger;
export const SheetClose = Dialog.Close;
export const SheetPortal = Dialog.Portal;

export const SheetOverlay = forwardRef<
  ElementRef<typeof Dialog.Overlay>,
  ComponentPropsWithoutRef<typeof Dialog.Overlay>
>(function SheetOverlay({ className, ...props }, ref) {
  return (
    <Dialog.Overlay
      ref={ref}
      className={cn(
        'fixed inset-0 z-modal bg-overlay-scrim backdrop-blur-sm',
        'data-[state=open]:animate-in data-[state=open]:fade-in',
        'data-[state=closed]:animate-out data-[state=closed]:fade-out',
        className,
      )}
      {...props}
    />
  );
});

export interface SheetContentProps
  extends ComponentPropsWithoutRef<typeof Dialog.Content>,
    VariantProps<typeof sheetVariants> {
  /** Render the default `Esc` close button. */
  showClose?: boolean;
  /** Render the scrim overlay. */
  overlay?: boolean;
}

export const SheetContent = forwardRef<
  ElementRef<typeof Dialog.Content>,
  SheetContentProps
>(function SheetContent(
  { className, children, position, size, showClose = true, overlay = true, ...props },
  ref,
) {
  return (
    <SheetPortal>
      {overlay ? <SheetOverlay /> : null}
      <Dialog.Content
        ref={ref}
        className={cn(sheetVariants({ position, size }), className)}
        {...props}
      >
        {children}
        {showClose ? (
          <Dialog.Close
            className="absolute right-3 top-3 inline-flex h-8 w-8 items-center justify-center rounded-md text-text-muted transition-colors duration-micro hover:bg-stone-100 focus-visible:outline-none focus-visible:shadow-focus-green"
            aria-label="Close"
          >
            <X size={18} strokeWidth={1.5} />
          </Dialog.Close>
        ) : null}
      </Dialog.Content>
    </SheetPortal>
  );
});

export function SheetHeader({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <header
      className={cn(
        'flex items-start justify-between gap-3 border-b border-border-subtle px-5 py-4',
        className,
      )}
    >
      {children}
    </header>
  );
}

export function SheetBody({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn('flex-1 overflow-y-auto px-5 py-4', className)}>{children}</div>
  );
}

export function SheetFooter({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <footer
      className={cn(
        'flex items-center justify-end gap-2 border-t border-border-subtle px-5 py-3',
        className,
      )}
    >
      {children}
    </footer>
  );
}

export const SheetTitle = forwardRef<
  ElementRef<typeof Dialog.Title>,
  ComponentPropsWithoutRef<typeof Dialog.Title>
>(function SheetTitle({ className, ...props }, ref) {
  return (
    <Dialog.Title
      ref={ref}
      className={cn(
        'mt-1 font-serif text-[22px] font-medium leading-tight tracking-tight text-text-primary',
        className,
      )}
      {...props}
    />
  );
});

export const SheetDescription = forwardRef<
  ElementRef<typeof Dialog.Description>,
  ComponentPropsWithoutRef<typeof Dialog.Description>
>(function SheetDescription({ className, ...props }, ref) {
  return (
    <Dialog.Description
      ref={ref}
      className={cn('mt-1 text-body-sm text-text-secondary', className)}
      {...props}
    />
  );
});

export { sheetVariants };

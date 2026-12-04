/**
 * Button regression — `asChild` must not leak `className` onto a Fragment.
 *
 * Before the fix, `<Button asChild>` wrapped children + icons in a bare
 * Fragment, so Radix `Slot` merged the computed `className` onto that
 * Fragment and React logged: "Invalid prop `className` supplied to
 * `React.Fragment`". `Slottable` keeps `children` as Slot's single merge
 * target, so the class lands on the real element instead.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { ChevronRight } from 'lucide-react';
import { Button } from '@/components/ui-v2/Button';

describe('Button', () => {
  let errorSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    errorSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
  });
  afterEach(() => {
    errorSpy.mockRestore();
  });

  function fragmentClassNameErrors(): unknown[][] {
    return (errorSpy.mock.calls as unknown[][]).filter((args) =>
      args.some((a) => typeof a === 'string' && a.includes('React.Fragment')),
    );
  }

  it('forwards className to the slotted child without a Fragment warning', () => {
    render(
      <Button asChild iconRight={<ChevronRight size={14} data-testid="icon" />}>
        <a href="/site">Open</a>
      </Button>,
    );
    const link = screen.getByRole('link', { name: /open/i });
    expect(screen.getByTestId('icon')).toBeInTheDocument();
    // Primary regression: no className-on-Fragment warning.
    expect(fragmentClassNameErrors()).toHaveLength(0);
    // The computed button class must land on the real anchor element.
    expect(link.className).toContain('inline-flex');
  });

  it('renders a plain button with icons and no Fragment warning', () => {
    render(
      <Button iconLeft={<ChevronRight size={14} />}>Click</Button>,
    );
    expect(screen.getByRole('button', { name: /click/i })).toBeInTheDocument();
    expect(fragmentClassNameErrors()).toHaveLength(0);
  });
});

import { describe, it, expect } from 'vitest';

import { cn } from '@/lib/utils';

describe('cn()', () => {
  it('joins class names', () => {
    expect(cn('a', 'b')).toBe('a b');
  });

  it('drops falsy values', () => {
    expect(cn('px-2', false, null, undefined)).toBe('px-2');
  });

  it('applies conditional object syntax', () => {
    expect(cn('text-red-500', { 'font-bold': true, italic: false })).toBe(
      'text-red-500 font-bold',
    );
  });

  it('merges conflicting Tailwind utilities (last wins)', () => {
    expect(cn('p-2', 'p-4')).toBe('p-4');
    expect(cn('text-sm', 'text-lg')).toBe('text-lg');
  });
});

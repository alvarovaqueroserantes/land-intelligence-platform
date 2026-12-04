'use client';

/**
 * Platform LandIntel — CommandPalette sectioned content.
 *
 * The cockpit is the only surface, so the palette navigates to the `/swarm`
 * tabs and offers the keyboard-help affordance. Mounted globally by
 * AppProviders inside the palette shell.
 */
import { useRouter } from 'next/navigation';
import { Bot, FileText, Gauge, Map as MapIcon, Network, Sparkles, BookOpen } from 'lucide-react';
import { CommandGroup, CommandItem, useCommandPalette } from '@/components/ui-v2/CommandPalette';

export function CommandPaletteContent() {
  const router = useRouter();
  const palette = useCommandPalette();

  const go = (path: string) => {
    palette.setOpen(false);
    router.push(path);
  };

  return (
    <>
      <CommandGroup heading="Navigate">
        <CommandItem icon={<Bot size={14} />} shortcut="G S" onSelect={() => go('/swarm')}>
          Swarm cockpit
        </CommandItem>
        <CommandItem icon={<MapIcon size={14} />} onSelect={() => go('/swarm')}>
          Map
        </CommandItem>
        <CommandItem icon={<Gauge size={14} />} onSelect={() => go('/swarm')}>
          Monitor
        </CommandItem>
        <CommandItem icon={<Network size={14} />} onSelect={() => go('/swarm')}>
          Graph
        </CommandItem>
        <CommandItem icon={<FileText size={14} />} onSelect={() => go('/swarm')}>
          Report
        </CommandItem>
        <CommandItem icon={<Sparkles size={14} />} onSelect={() => go('/swarm')}>
          Assistant
        </CommandItem>
        <CommandItem icon={<BookOpen size={14} />} onSelect={() => go('/swarm')}>
          Wiki
        </CommandItem>
      </CommandGroup>
    </>
  );
}

'use client';

/**
 * /swarm body — tabbed surface for the Autonomous Asset-Class Swarm.
 *
 * Six peers: "Map" (the Flow-1 clustered world map of every discovered
 * candidate — primary/default), "Monitor" (the unified Live + History surface:
 * what the swarm is doing right now, plus past runs), "Graph", "Report",
 * "Assistant" (the agentic chat over the platform + knowledge graph), and
 * "Wiki" (the LLM self-improving memory surface — Drift/Consolidation layer).
 * Keeps a single `/swarm` nav entry. Controlled tab state so the Assistant's
 * entity-citation chips can deep-link to the Graph tab.
 */
import { useState } from 'react';
import dynamic from 'next/dynamic';
import { BookOpen, FileText, Gauge, Key, Map as MapIcon, Network, Sparkles } from 'lucide-react';
import { SettingsPanel } from './SettingsPanel';
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui-v2/Tabs';
import { MonitorPanel } from './MonitorPanel';
import { SwarmAssistantPanel } from './SwarmAssistantPanel';
import { SwarmReportPanel } from './SwarmReportPanel';
import { SwarmRunControl } from './SwarmRunControl';
import { SwarmWikiPanel } from './SwarmWikiPanel';
import { NotificationCenter } from './NotificationCenter';

// Map carries maplibre-gl (~300 KB). Code-split it out of the /swarm initial
// payload and render client-only, mirroring how /site lazy-loads SiteMap.
const SwarmMap = dynamic(() => import('./SwarmMap').then((m) => m.SwarmMap), {
  ssr: false,
  loading: () => (
    <div className="grid h-[calc(100vh-220px)] min-h-[480px] place-items-center rounded-lg border border-border-subtle bg-surface-sheet">
      <span className="block h-3 w-12 rounded-full bg-brand-gradient animate-pulse" />
    </div>
  ),
});

// The Graph panel carries react-force-graph-2d (canvas/WebGL). Code-split it
// out of the /swarm initial payload and render client-only, like SwarmMap.
const SwarmGraphPanel = dynamic(
  () => import('./SwarmGraphPanel').then((m) => m.SwarmGraphPanel),
  {
    ssr: false,
    loading: () => (
      <div className="grid h-[calc(100vh-220px)] min-h-[480px] place-items-center rounded-lg border border-border-subtle bg-white">
        <span className="block h-3 w-12 rounded-full bg-brand-gradient animate-pulse" />
      </div>
    ),
  },
);

/** One-line purpose for each top-level tab — shown as a tooltip + a header line
 *  so each surface explains what it is (the user "didn't understand the tabs"). */
const TAB_HELP: Record<string, string> = {
  map: 'The land-discovery map — catalysts, topological voids (probable vacant land), and plots the swarm has found. Pan, filter, and launch a run.',
  monitor: 'Live ops + run history: what the swarm is doing right now, plus every past run and its metrics.',
  graph: 'The cross-run knowledge graph — owners, parcels, and land relations the swarm has learned.',
  report: 'Exportable, investment-grade table of every discovered land parcel and its economics.',
  assistant: 'Ask the platform anything — a multi-agent chat grounded in the knowledge graph, with its reasoning shown.',
  wiki: 'The LLM self-improving memory — heuristics, regional profiles, and asset-class verticals synthesised overnight by the Drift daemon.',
  settings: 'API key manager — add, edit, and verify the keys the platform needs to run.',
};

export function SwarmSurface() {
  const [tab, setTab] = useState('map');
  const [focusedEntityId, setFocusedEntityId] = useState<string | null>(null);

  const handleOpenGraph = (entityId?: string) => {
    if (entityId) setFocusedEntityId(entityId);
    setTab('graph');
  };

  // Clear the focused entity after the Graph tab has consumed it.
  const handleClearFocus = () => setFocusedEntityId(null);

  return (
    <Tabs value={tab} onValueChange={setTab} className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <TabsList variant="underline" aria-label="Swarm views">
          <TabsTrigger value="map" className="gap-1.5" title={TAB_HELP.map}>
            <MapIcon size={14} strokeWidth={1.5} aria-hidden="true" />
            Map
          </TabsTrigger>
          <TabsTrigger value="monitor" className="gap-1.5" title={TAB_HELP.monitor}>
            <Gauge size={14} strokeWidth={1.5} aria-hidden="true" />
            Monitor
          </TabsTrigger>
          <TabsTrigger value="graph" className="gap-1.5" title={TAB_HELP.graph}>
            <Network size={14} strokeWidth={1.5} aria-hidden="true" />
            Graph
          </TabsTrigger>
          <TabsTrigger value="report" className="gap-1.5" title={TAB_HELP.report}>
            <FileText size={14} strokeWidth={1.5} aria-hidden="true" />
            Report
          </TabsTrigger>
          <TabsTrigger value="assistant" className="gap-1.5" title={TAB_HELP.assistant}>
            <Sparkles size={14} strokeWidth={1.5} aria-hidden="true" />
            Assistant
          </TabsTrigger>
          <TabsTrigger value="wiki" className="gap-1.5" title={TAB_HELP.wiki}>
            <BookOpen size={14} strokeWidth={1.5} aria-hidden="true" />
            Wiki
          </TabsTrigger>
          <TabsTrigger value="settings" className="gap-1.5" title={TAB_HELP.settings}>
            <Key size={14} strokeWidth={1.5} aria-hidden="true" />
            Settings
          </TabsTrigger>
        </TabsList>

        {/* Operator alert surface — bell + badge + persistent banners + toasts.
            Lives in the header so it stays visible across every tab. */}
        <NotificationCenter />
      </div>

      {/* A quiet, one-line description of the active surface so each tab is
          self-explanatory. */}
      <p className="-mt-1 text-caption-sm text-text-muted">{TAB_HELP[tab]}</p>

      <TabsContent value="map">
        <SwarmRunControl />
        <SwarmMap />
      </TabsContent>

      <TabsContent value="monitor">
        <MonitorPanel />
      </TabsContent>

      <TabsContent value="graph">
        <SwarmGraphPanel focusedEntityId={focusedEntityId} onFocusConsumed={handleClearFocus} />
      </TabsContent>

      <TabsContent value="report">
        <SwarmReportPanel />
      </TabsContent>

      {/* Assistant is force-mounted: keeps its chat thread + in-progress stream
          alive across tab switches (no `?c=` refetch / flicker on return).
          Radix `forceMount` stops auto-hiding inactive content, so we hide it
          ourselves on `data-state=inactive`. Map/Graph stay unmounted —
          they carry heavy WebGL and must not run while another tab is active. */}
      <TabsContent
        value="assistant"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <SwarmAssistantPanel onOpenGraph={handleOpenGraph} />
      </TabsContent>

      {/* Wiki is force-mounted: preserves selected entry + scroll position
          across tab switches so the operator can refer back to heuristics while
          working in another tab. */}
      <TabsContent
        value="wiki"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <SwarmWikiPanel />
      </TabsContent>

      <TabsContent
        value="settings"
        forceMount
        className="data-[state=inactive]:hidden"
      >
        <SettingsPanel />
      </TabsContent>
    </Tabs>
  );
}

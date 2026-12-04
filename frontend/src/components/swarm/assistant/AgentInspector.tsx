'use client';

/**
 * Agent Inspector — the Agent Platform observability + control surface.
 *
 * A wide, full-height right-side Sheet opened from the Assistant header. Tabbed
 * so the operator can *see* and *steer* the backend:
 *   • Overview     — store backend/reachability/count, runtime posture, live LLM
 *                    cost/token/call metrics; every stored conversation (the
 *                    Redis/JSON inspector); and the selected thread's per-turn
 *                    agent trace.
 *   • Capabilities — the MCP tools, skills, and gated actions the agent exposes,
 *                    plus the runtime mode (graph|loop) + memory/actions posture.
 *   • Actions      — operator-gated actions: catalog → param form → approval
 *                    card → execute (Phase 3).
 *   • Memory       — the agent's core profile + long-term notes (Phase 4).
 *
 * The status hook is dormant (`enabled={open}`) while the sheet is closed, so it
 * polls only when the operator is looking. Selection state is local to the sheet.
 */
import { useState, type ReactNode } from 'react';
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetTitle,
  SheetTrigger,
} from '@/components/ui-v2/Sheet';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui-v2/Tabs';
import { useAgentStatus } from '@/hooks/useAgentStatus';
import { InspectorMonitoring } from './InspectorMonitoring';
import { InspectorConversationList } from './InspectorConversationList';
import { InspectorTrace } from './InspectorTrace';
import { InspectorCapabilities } from './InspectorCapabilities';
import { InspectorAgents } from './InspectorAgents';
import { ActionsPanel } from './ActionsPanel';
import { MemorySurface } from './MemorySurface';
import type { PersistenceState } from './PersistenceIndicator';

/** One-line purpose for each Inspector sub-tab, so each surface explains itself. */
const INSPECTOR_TAB_HELP: Record<string, string> = {
  overview:
    'Storage backend + persistence, the model tiers powering the swarm, live LLM cost, every stored conversation, and the selected thread’s per-turn trace.',
  capabilities:
    'What the agent can do right now — its orchestrator mode, model tiers, MCP tools, skills, and operator-gated actions.',
  agents:
    'Developer Agent Console — the swarm hierarchy (Planner Master → Workflows → Agents), each agent’s system prompt, description, and tools, with a one-click, persisted model override.',
  actions:
    'Operator-gated actions: pick one, fill its parameters, approve, and execute against the platform.',
  memory: 'The agent’s persistent profile and long-term notes it carries across conversations.',
};

export interface AgentInspectorProps {
  /** The trigger element (rendered via Radix `asChild` — e.g. an IconButton). */
  trigger: ReactNode;
  /** Pre-select a conversation when opening (e.g. the active chat). */
  initialConversationId?: string | null;
  /**
   * The active chat's latest-turn persistence lifecycle, surfaced in the
   * Monitoring panel beside the store badge. Optional.
   */
  persistence?: { state: PersistenceState; turnCount: number | null };
}

export function AgentInspector({
  trigger,
  initialConversationId = null,
  persistence,
}: AgentInspectorProps) {
  const [open, setOpen] = useState(false);
  const [selectedId, setSelectedId] = useState<string | null>(initialConversationId);
  const [tab, setTab] = useState('overview');

  // Poll the status snapshot only while the sheet is open.
  const { data, loading, error, refresh } = useAgentStatus({ enabled: open });

  return (
    <Sheet
      open={open}
      onOpenChange={(next) => {
        setOpen(next);
        // Re-seed the selection to the active chat each time the sheet opens.
        if (next && initialConversationId) setSelectedId(initialConversationId);
      }}
    >
      <SheetTrigger asChild>{trigger}</SheetTrigger>
      <SheetContent
        position="right"
        size="xl"
        showClose
        className="w-full max-w-[920px] bg-surface-sheet p-0 sm:w-[92vw]"
        aria-label="Agent Inspector"
      >
        <div className="flex h-full flex-col">
          {/* Header */}
          <header className="shrink-0 border-b border-border-subtle px-5 py-4 pr-12">
            <SheetTitle className="mt-0 font-serif text-[20px] font-medium leading-tight tracking-tight text-text-primary">
              Agent Inspector
            </SheetTitle>
            <SheetDescription className="mt-0.5 text-caption-sm text-text-secondary">
              Backend health, capabilities, operator-gated actions, memory, and the per-agent trace of every turn.
            </SheetDescription>
          </header>

          <Tabs value={tab} onValueChange={setTab} className="flex min-h-0 flex-1 flex-col">
            <div className="shrink-0 px-5 pt-3">
              <TabsList>
                <TabsTrigger value="overview" title={INSPECTOR_TAB_HELP.overview}>
                  Overview
                </TabsTrigger>
                <TabsTrigger value="capabilities" title={INSPECTOR_TAB_HELP.capabilities}>
                  Capabilities
                </TabsTrigger>
                <TabsTrigger value="agents" title={INSPECTOR_TAB_HELP.agents}>
                  Agents
                </TabsTrigger>
                <TabsTrigger value="actions" title={INSPECTOR_TAB_HELP.actions}>
                  Actions
                </TabsTrigger>
                <TabsTrigger value="memory" title={INSPECTOR_TAB_HELP.memory}>
                  Memory
                </TabsTrigger>
              </TabsList>
              <p className="mt-2 text-caption-sm text-text-muted">{INSPECTOR_TAB_HELP[tab]}</p>
            </div>

            {/* Overview — the original three-section layout, unchanged. */}
            <TabsContent
              value="overview"
              className="flex min-h-0 flex-1 flex-col gap-4 overflow-hidden px-5 py-4"
            >
              <div className="shrink-0">
                <InspectorMonitoring
                  status={data}
                  loading={loading}
                  error={error}
                  onRefresh={() => void refresh()}
                  persistence={persistence}
                />
              </div>

              <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 md:grid-cols-[280px_minmax(0,1fr)]">
                {/* Conversations (Redis inspector) */}
                <aside className="flex min-h-0 flex-col rounded-lg border border-border-subtle bg-surface-canvas p-3">
                  <p className="mb-2 px-0.5 text-caption-xs font-medium uppercase tracking-[0.12em] text-text-muted">
                    Conversations
                  </p>
                  <div className="min-h-0 flex-1">
                    <InspectorConversationList selectedId={selectedId} onSelect={setSelectedId} />
                  </div>
                </aside>

                {/* Per-turn agent trace */}
                <section className="min-h-0 overflow-y-auto rounded-lg border border-border-subtle bg-surface-sheet p-4">
                  <InspectorTrace conversationId={selectedId} />
                </section>
              </div>
            </TabsContent>

            {/* Capabilities */}
            <TabsContent value="capabilities" className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
              <InspectorCapabilities status={data} />
            </TabsContent>

            {/* Agents (Developer Console) — dormant fetch unless this tab is active. */}
            <TabsContent value="agents" className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
              <InspectorAgents enabled={open && tab === 'agents'} />
            </TabsContent>

            {/* Actions (Phase 3) — dormant fetch unless this tab is the open sheet's. */}
            <TabsContent value="actions" className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
              <ActionsPanel conversationId={selectedId} enabled={open} />
            </TabsContent>

            {/* Memory (Phase 4) */}
            <TabsContent value="memory" className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
              <MemorySurface enabled={open} />
            </TabsContent>
          </Tabs>
        </div>
      </SheetContent>
    </Sheet>
  );
}

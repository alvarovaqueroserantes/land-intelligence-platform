'use client';

/**
 * Monitor → Backbone segment.
 *
 * The agent-backbone observability surface: provider health + model-routing
 * matrix + cost attribution. Owns the three data sources and passes them down:
 *   • provider health  — dormant poll (`useProviderHealthLive`), mounts only
 *                        while this segment is active (Monitor is not force-mounted)
 *   • routing matrix   — one-shot config (`useProviderRouting`, refresh button)
 *   • cost + latency   — the shared swarm telemetry (no second poll)
 */
import { useProviderHealthLive } from '@/hooks/useProviderHealthLive';
import { useProviderRouting } from '@/hooks/useProviderRouting';
import { useSwarmTelemetry } from '@/hooks/useSwarmTelemetry';
import { ProviderHealthPanel } from './ProviderHealthPanel';
import { RoutingMatrixPanel } from './RoutingMatrixPanel';
import { CostAttributionPanel } from './CostAttributionPanel';

export function BackbonePanel() {
  const health = useProviderHealthLive({ enabled: true });
  const routing = useProviderRouting(true);
  const telemetry = useSwarmTelemetry();

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <ProviderHealthPanel
          data={health.data}
          loading={health.loading}
          error={health.error}
          latencyByRole={telemetry.data?.byRole}
        />
        <CostAttributionPanel telemetry={telemetry.data} loading={telemetry.loading} />
      </div>
      <RoutingMatrixPanel
        data={routing.data}
        loading={routing.loading}
        error={routing.error}
        onRefresh={routing.refresh}
      />
    </div>
  );
}

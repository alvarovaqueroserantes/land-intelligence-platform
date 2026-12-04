'use client';

/**
 * Autonomous Asset-Class Swarm — operator alert surface.
 *
 * A bell + badge in the /swarm header that opens a dropdown errors feed
 * (most-recent-first: severity chip, message, region/asset class, timestamp),
 * plus persistent banners for CRITICAL (kill-switch) and telemetry-down states,
 * and transient toasts for NEW error/critical events. Purely additive — it
 * reads the existing telemetry + insight polls and the derived alert list, and
 * never alters the Map / Insights / Mission Control tabs.
 */
import { useEffect, type ReactNode } from 'react';
import * as Popover from '@radix-ui/react-popover';
import { AlertTriangle, Bell, OctagonAlert, ShieldAlert, WifiOff } from 'lucide-react';
import { Chip, type ChipProps } from '@/components/ui-v2/Chip';
import { EmptyState } from '@/components/ui-v2/EmptyState';
import { ToastPortal, toast } from '@/components/ui-v2/Toast';
import { useSwarmTelemetry } from '@/hooks/useSwarmTelemetry';
import { useSwarmInsights } from '@/hooks/useSwarmInsights';
import {
  useSwarmAlerts,
  type AlertSeverity,
  type SwarmAlert,
} from '@/hooks/useSwarmAlerts';
import { cn } from '@/lib/utils';

const SEVERITY_CHIP: Record<AlertSeverity, NonNullable<ChipProps['variant']>> = {
  critical: 'halt',
  error: 'halt',
  warning: 'conditional',
};

const SEVERITY_LABEL: Record<AlertSeverity, string> = {
  critical: 'Critical',
  error: 'Error',
  warning: 'Warning',
};

function severityIcon(severity: AlertSeverity): ReactNode {
  if (severity === 'critical') {
    return <ShieldAlert size={16} strokeWidth={1.5} aria-hidden="true" />;
  }
  if (severity === 'error') {
    return <OctagonAlert size={16} strokeWidth={1.5} aria-hidden="true" />;
  }
  return <AlertTriangle size={16} strokeWidth={1.5} aria-hidden="true" />;
}

function fmtTimestamp(iso?: string): string | null {
  if (!iso) return null;
  const ts = Date.parse(iso);
  if (!Number.isFinite(ts)) return null;
  return new Date(ts).toISOString().replace('T', ' ').slice(0, 16) + ' UTC';
}

/** Persistent banner for CRITICAL (kill-switch) + telemetry-down warnings. */
function AlertBanner({ alert }: { alert: SwarmAlert }) {
  const critical = alert.severity === 'critical';
  return (
    <div
      role="alert"
      aria-live={critical ? 'assertive' : 'polite'}
      className={cn(
        'flex items-start gap-3 rounded-lg border px-4 py-3',
        critical
          ? 'border-signal-halt/40 bg-signal-halt-soft text-signal-halt'
          : 'border-signal-conditional/40 bg-signal-conditional-soft text-stone-900',
      )}
    >
      <span className="mt-0.5 inline-flex shrink-0">
        {critical ? (
          <ShieldAlert size={18} strokeWidth={1.5} aria-hidden="true" />
        ) : (
          <WifiOff size={18} strokeWidth={1.5} aria-hidden="true" />
        )}
      </span>
      <div className="min-w-0 flex-1">
        <p className="text-body-sm font-semibold">{alert.title}</p>
        {alert.detail ? (
          <p className="mt-0.5 text-caption-sm opacity-90">{alert.detail}</p>
        ) : null}
      </div>
    </div>
  );
}

/** A single row in the dropdown errors feed. */
function AlertRow({ alert }: { alert: SwarmAlert }) {
  const when = fmtTimestamp(alert.timestamp);
  const scope = [alert.region, alert.assetClass].filter(Boolean).join(' · ');
  return (
    <li className="flex items-start gap-2.5 px-3 py-2.5">
      <span
        className={cn(
          'mt-0.5 inline-flex shrink-0',
          alert.severity === 'warning' ? 'text-signal-conditional' : 'text-signal-halt',
        )}
      >
        {severityIcon(alert.severity)}
      </span>
      <div className="min-w-0 flex-1">
        <div className="flex flex-wrap items-center gap-2">
          <Chip variant={SEVERITY_CHIP[alert.severity]} size="sm">
            {SEVERITY_LABEL[alert.severity]}
          </Chip>
          {scope ? (
            <span className="truncate text-caption-sm text-text-muted">{scope}</span>
          ) : null}
        </div>
        <p className="mt-1 text-body-sm text-text-primary">{alert.title}</p>
        {alert.detail ? (
          <p className="mt-0.5 text-caption-sm text-text-secondary">{alert.detail}</p>
        ) : null}
        {when ? (
          <p className="mt-0.5 font-mono text-caption-xs tabular-nums-strict text-text-muted">
            {when}
          </p>
        ) : null}
      </div>
    </li>
  );
}

/**
 * Self-contained alert surface for /swarm. Owns its own telemetry + insight
 * polls so it stays live regardless of which tab is active.
 */
export function NotificationCenter() {
  const telemetry = useSwarmTelemetry();
  const insights = useSwarmInsights();

  const { alerts, banners, count, hasCritical, newToastAlerts } = useSwarmAlerts({
    telemetry: telemetry.data,
    insights: insights.data,
    telemetryError: telemetry.error,
    insightsError: insights.error,
  });

  // Raise a toast for each NEW error/critical alert. CRITICAL persists
  // (duration ∞ via the error variant); ERROR auto-dismisses after ~8s.
  useEffect(() => {
    for (const alert of newToastAlerts) {
      toast.show({
        id: `swarm-alert:${alert.id}`,
        variant: 'error',
        title: alert.title,
        description: alert.detail,
        duration: alert.severity === 'critical' ? Number.POSITIVE_INFINITY : 8000,
      });
    }
  }, [newToastAlerts]);

  const badgeLabel = count > 99 ? '99+' : String(count);

  return (
    <>
      <Popover.Root>
        <Popover.Trigger asChild>
          <button
            type="button"
            aria-label={
              count > 0
                ? `Swarm alerts — ${count} active${hasCritical ? ', critical' : ''}`
                : 'Swarm alerts — none active'
            }
            className={cn(
              'relative inline-flex h-8 w-8 items-center justify-center rounded-md',
              'text-text-primary transition-colors duration-micro ease-out-expo',
              'hover:bg-stone-100 active:scale-[0.95]',
              'focus-visible:outline-none focus-visible:shadow-focus-green',
            )}
          >
            <Bell size={16} strokeWidth={1.5} aria-hidden="true" />
            {count > 0 ? (
              <span
                aria-hidden="true"
                className={cn(
                  'absolute -right-1 -top-1 inline-flex min-w-4 items-center justify-center',
                  'rounded-full px-1 text-[10px] font-semibold leading-4 text-text-inverse tabular-nums-strict',
                  hasCritical
                    ? 'bg-signal-halt motion-safe:animate-pulse'
                    : 'bg-signal-conditional',
                )}
              >
                {badgeLabel}
              </span>
            ) : null}
          </button>
        </Popover.Trigger>
        <Popover.Portal>
          <Popover.Content
            align="end"
            sideOffset={8}
            className="z-chrome w-[360px] overflow-hidden rounded-lg border border-border-subtle bg-overlay-card shadow-float backdrop-blur-xl"
          >
            <header className="flex items-center justify-between border-b border-border-subtle px-3 py-2.5">
              <p className="text-caption-xs font-medium uppercase tracking-[0.16em] text-text-muted">
                Swarm alerts
              </p>
              {count > 0 ? (
                <Chip variant={hasCritical ? 'halt' : 'conditional'} size="sm">
                  {count} active
                </Chip>
              ) : null}
            </header>
            {alerts.length > 0 ? (
              <ul className="max-h-[420px] divide-y divide-border-subtle overflow-y-auto">
                {alerts.map((alert) => (
                  <AlertRow key={alert.id} alert={alert} />
                ))}
              </ul>
            ) : (
              <EmptyState
                icon={<Bell size={32} strokeWidth={1.25} />}
                title="All clear"
                description="No swarm errors or budget alerts. New issues appear here in real time."
                className="border-0 px-4 py-10"
              />
            )}
          </Popover.Content>
        </Popover.Portal>
      </Popover.Root>

      {/* Persistent banners break onto a full-width row beneath the header
          (the parent flex row uses flex-wrap; basis-full forces the wrap). */}
      {banners.length > 0 ? (
        <div className="order-last basis-full space-y-2">
          {banners.map((alert) => (
            <AlertBanner key={alert.id} alert={alert} />
          ))}
        </div>
      ) : null}

      {/* Transient toasts mount once for the /swarm surface. */}
      <ToastPortal />
    </>
  );
}

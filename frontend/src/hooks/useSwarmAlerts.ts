'use client';

/**
 * Autonomous Asset-Class Swarm — alert derivation.
 *
 * Pure, presentational derivation of operator-facing alerts from the swarm
 * telemetry + insight feeds. An operator running a 12-hour autonomous swarm
 * must instantly see when something goes wrong; this hook turns the polled
 * payloads into a ranked, de-duplicated alert list plus banner/toast cues.
 *
 * It performs NO data fetching — the caller passes already-fetched data and the
 * hook's error strings. The only state it owns is a `useRef` "seen" set so a
 * NEW desk error fires exactly once instead of re-toasting every 15s poll.
 */
import { useEffect, useMemo, useRef } from 'react';
import type { SwarmInsightsResponse, SwarmTelemetry } from '@/lib/api/swarm';

export type AlertSeverity = 'critical' | 'error' | 'warning';

export interface SwarmAlert {
  /** Stable identity — drives de-dupe + React keys. */
  id: string;
  severity: AlertSeverity;
  /** Short, scannable headline. */
  title: string;
  /** Optional supporting line. */
  detail?: string;
  /** Region label when the alert is desk- or cycle-scoped. */
  region?: string;
  /** Asset class when the alert is desk-scoped. */
  assetClass?: string;
  /** ISO timestamp the alert relates to, when known. */
  timestamp?: string;
  /** True for the persistent kill-switch / telemetry-down banners. */
  banner: boolean;
  /** True for alerts that should raise a transient toast (error/critical events). */
  toastable: boolean;
}

export interface UseSwarmAlertsInput {
  telemetry: SwarmTelemetry | null;
  insights: SwarmInsightsResponse | null;
  /** `useSwarmTelemetry().error` — non-null when Mission Control is unreachable. */
  telemetryError?: string | null;
  /** `useSwarmInsights().error` — non-null when the insight feed is unreachable. */
  insightsError?: string | null;
}

export interface UseSwarmAlertsReturn {
  /** All active alerts, most-severe-then-most-recent first. */
  alerts: SwarmAlert[];
  /** Persistent banner alerts (kill-switch, telemetry/insights unreachable). */
  banners: SwarmAlert[];
  /** Alert count for the bell badge. */
  count: number;
  /** True when any critical alert is active. */
  hasCritical: boolean;
  /**
   * Alerts that are NEW since the previous derivation and want a toast. Empty on
   * steady-state polls so the operator is not re-notified every cycle.
   */
  newToastAlerts: SwarmAlert[];
}

const SEVERITY_RANK: Record<AlertSeverity, number> = {
  critical: 0,
  error: 1,
  warning: 2,
};

function fmtUsd(value: number): string {
  return value.toLocaleString('en-US', {
    style: 'currency',
    currency: 'USD',
    maximumFractionDigits: 2,
  });
}

/** Build the full alert list from a single snapshot. Deterministic + side-effect-free. */
function deriveAlerts(input: UseSwarmAlertsInput): SwarmAlert[] {
  const { telemetry, insights, telemetryError, insightsError } = input;
  const alerts: SwarmAlert[] = [];

  // 1. Kill-switch tripped → persistent CRITICAL banner.
  if (telemetry?.spend.killSwitchTripped) {
    const spent = fmtUsd(telemetry.spend.usd.spent);
    const ceiling = fmtUsd(telemetry.spend.usd.ceiling);
    alerts.push({
      id: 'kill-switch',
      severity: 'critical',
      title: 'Daily $ budget kill-switch tripped — swarm paused for the UTC day.',
      detail: `Spent ${spent} / ${ceiling}.`,
      banner: true,
      toastable: true,
    });
  }

  // 2. Desk errors → one ERROR alert per (region, asset class, cycle).
  const cycleId = telemetry?.agentTree.cycleId ?? '';
  for (const region of telemetry?.agentTree.regions ?? []) {
    for (const desk of region.desks) {
      if (desk.action !== 'error') continue;
      const assetClass = desk.assetClass ?? 'unknown';
      alerts.push({
        id: `desk-error:${region.regionLabel}:${assetClass}:${cycleId}`,
        severity: 'error',
        title: `Desk ${assetClass} failed in ${region.regionLabel}`,
        detail: desk.specialist ? `Specialist: ${desk.specialist}` : undefined,
        region: region.regionLabel,
        assetClass,
        timestamp: telemetry?.agentTree.startedAt ?? undefined,
        banner: false,
        toastable: true,
      });
    }
  }

  // 3. Paused cycles → WARNING in the feed (most recent cycles only).
  for (const cycle of insights?.cycles ?? []) {
    if (!cycle.paused) continue;
    alerts.push({
      id: `cycle-paused:${cycle.cycleId}`,
      severity: 'warning',
      title: 'Swarm cycle paused — daily budget reached.',
      detail: `Spent ${fmtUsd(cycle.spentUsdToday)} today.`,
      timestamp: cycle.startedAt || undefined,
      banner: false,
      toastable: false,
    });
  }

  // 4. Telemetry / insights backend unreachable → WARNING banner.
  if (telemetryError) {
    alerts.push({
      id: 'telemetry-unreachable',
      severity: 'warning',
      title: 'Mission Control telemetry unavailable — retrying.',
      detail: telemetryError,
      banner: true,
      toastable: false,
    });
  }
  if (insightsError) {
    alerts.push({
      id: 'insights-unreachable',
      severity: 'warning',
      title: 'Swarm insight feed unavailable — retrying.',
      detail: insightsError,
      banner: true,
      toastable: false,
    });
  }

  alerts.sort((a, b) => {
    const bySeverity = SEVERITY_RANK[a.severity] - SEVERITY_RANK[b.severity];
    if (bySeverity !== 0) return bySeverity;
    // Most-recent first within a severity tier; undefined timestamps sort last.
    return (b.timestamp ?? '').localeCompare(a.timestamp ?? '');
  });

  return alerts;
}

/**
 * Derive swarm alerts from polled telemetry + insights. Recomputes on every
 * render but memoizes on the inputs, and tracks a seen-set so toastable
 * error/critical alerts surface exactly once.
 */
export function useSwarmAlerts(input: UseSwarmAlertsInput): UseSwarmAlertsReturn {
  const { telemetry, insights, telemetryError, insightsError } = input;

  const alerts = useMemo(
    () => deriveAlerts({ telemetry, insights, telemetryError, insightsError }),
    [telemetry, insights, telemetryError, insightsError],
  );

  // Seen-set keyed by alert id → only NEW toastable alerts fire a toast.
  const seenRef = useRef<Set<string>>(new Set());
  const newToastAlerts = useMemo(() => {
    const fresh: SwarmAlert[] = [];
    for (const alert of alerts) {
      if (!alert.toastable) continue;
      if (seenRef.current.has(alert.id)) continue;
      fresh.push(alert);
    }
    return fresh;
  }, [alerts]);

  // Commit the current toastable ids to the seen-set AFTER render so the same
  // condition does not re-toast on the next poll. Prune ids that have cleared so
  // a recurrence (e.g. a desk recovering then failing again) re-notifies.
  useEffect(() => {
    const next = new Set<string>();
    for (const alert of alerts) {
      if (alert.toastable) next.add(alert.id);
    }
    seenRef.current = next;
  }, [alerts]);

  return {
    alerts,
    banners: alerts.filter((a) => a.banner),
    count: alerts.length,
    hasCritical: alerts.some((a) => a.severity === 'critical'),
    newToastAlerts,
  };
}

/** Exposed for unit tests — the pure snapshot derivation without React state. */
export const __deriveAlertsForTest = deriveAlerts;

export class FrontendApiError extends Error {
  status: number;
  payload: unknown;

  constructor(message: string, status: number, payload: unknown = null) {
    super(message);
    this.name = 'FrontendApiError';
    this.status = status;
    this.payload = payload;
  }
}

export function apiErrorMessage(payload: unknown, fallback: string): string {
  if (!payload || typeof payload !== 'object') return fallback;
  const record = payload as Record<string, unknown>;
  if (typeof record.error === 'string') return record.error;
  if (typeof record.message === 'string') return record.message;
  const detail = record.detail;
  if (typeof detail === 'string') return detail;
  if (detail && typeof detail === 'object') {
    const detailRecord = detail as Record<string, unknown>;
    if (typeof detailRecord.error === 'string') return detailRecord.error;
    if (typeof detailRecord.message === 'string') return detailRecord.message;
  }
  return fallback;
}

export async function fetchJson<T>(url: string, init?: RequestInit, fallback = 'Request failed'): Promise<T> {
  const response = await fetch(url, {
    ...init,
    cache: 'no-store',
    headers: {
      ...(init?.body ? { 'Content-Type': 'application/json' } : {}),
      ...init?.headers,
    },
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    throw new FrontendApiError(apiErrorMessage(payload, fallback), response.status, payload);
  }
  return payload as T;
}

export function toErrorMessage(error: unknown, fallback = 'Request failed'): string {
  if (error instanceof Error && error.message) return error.message;
  return fallback;
}

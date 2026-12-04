import { spawn } from 'node:child_process';
import { existsSync, mkdirSync, openSync } from 'node:fs';
import path from 'node:path';
import { FastApiUnavailableError } from '@/lib/server/backendStatus';

const FASTAPI_BASE_URL = (process.env.FASTAPI_BASE_URL ?? 'http://127.0.0.1:8000').replace(/\/+$/, '');
const FASTAPI_HEALTH_PATH = '/api/v1/llm-status';
const FASTAPI_HEALTH_TIMEOUT_MS = Number(process.env.REOS_FASTAPI_HEALTH_TIMEOUT_MS ?? '1500');
const FASTAPI_BOOT_TIMEOUT_MS = Number(process.env.REOS_FASTAPI_BOOT_TIMEOUT_MS ?? '20000');

declare global {
  // eslint-disable-next-line no-var
  var __arxFastApiBootPromise: Promise<void> | undefined;
}

function repoRoot(): string {
  const cwd = process.cwd();
  if (existsSync(path.join(cwd, 'src', 'api', 'app.py'))) return cwd;

  const parent = path.resolve(cwd, '..');
  if (existsSync(path.join(parent, 'src', 'api', 'app.py'))) return parent;

  return cwd;
}

function resolvePythonPath(): string {
  const root = repoRoot();
  return process.platform === 'win32'
    ? path.join(root, '.venv', 'Scripts', 'python.exe')
    : path.join(root, '.venv', 'bin', 'python');
}

function isLocalFastApiTarget(): boolean {
  try {
    const url = new URL(FASTAPI_BASE_URL);
    return ['127.0.0.1', 'localhost'].includes(url.hostname);
  } catch {
    return false;
  }
}

function shouldAutostartFastApi(): boolean {
  // D-042: never spawn a Python uvicorn child outside development — it breaks on
  // serverless/edge runtimes and Docker-without-venv and leaks zombie processes.
  // In production, autostart is OFF unless explicitly forced.
  if (process.env.NODE_ENV === 'production' && process.env.REOS_AUTOSTART_FASTAPI !== 'true') {
    return false;
  }
  return isLocalFastApiTarget() && process.env.REOS_AUTOSTART_FASTAPI !== 'false';
}

async function sleep(ms: number): Promise<void> {
  await new Promise((resolve) => setTimeout(resolve, ms));
}

async function checkFastApiHealth(): Promise<boolean> {
  try {
    const response = await fetch(buildFastApiUrl(FASTAPI_HEALTH_PATH), {
      cache: 'no-store',
      signal: AbortSignal.timeout(FASTAPI_HEALTH_TIMEOUT_MS),
    });
    return response.ok;
  } catch {
    return false;
  }
}

function spawnFastApiProcess(): void {
  const pythonPath = resolvePythonPath();
  if (!existsSync(pythonPath)) {
    throw new FastApiUnavailableError(`Python runtime not found at ${pythonPath}.`);
  }

  const root = repoRoot();
  const dataDir = path.join(root, 'data');
  mkdirSync(dataDir, { recursive: true });
  const logFd = openSync(path.join(dataDir, '.fastapi_dev.log'), 'a');
  const url = new URL(FASTAPI_BASE_URL);

  const child = spawn(
    pythonPath,
    ['-m', 'uvicorn', 'src.api.app:app', '--host', url.hostname, '--port', url.port || '8000'],
    {
      cwd: root,
      detached: true,
      stdio: ['ignore', logFd, logFd],
      windowsHide: true,
      env: {
        ...process.env,
        PYTHONIOENCODING: 'utf-8',
        PYTHONUTF8: '1',
      },
    },
  );
  child.unref();
}

async function waitForFastApi(): Promise<void> {
  const startedAt = Date.now();
  while (Date.now() - startedAt < FASTAPI_BOOT_TIMEOUT_MS) {
    if (await checkFastApiHealth()) return;
    await sleep(400);
  }
  throw new FastApiUnavailableError(
    `FastAPI backend did not become ready within ${Math.round(FASTAPI_BOOT_TIMEOUT_MS / 1000)} seconds.`,
  );
}

async function ensureFastApiAvailable(): Promise<void> {
  if (await checkFastApiHealth()) return;

  if (!shouldAutostartFastApi()) {
    throw new FastApiUnavailableError(
      `FastAPI backend is unavailable at ${FASTAPI_BASE_URL}. Start the backend or set FASTAPI_BASE_URL correctly.`,
    );
  }

  if (!globalThis.__arxFastApiBootPromise) {
    globalThis.__arxFastApiBootPromise = (async () => {
      if (await checkFastApiHealth()) return;
      spawnFastApiProcess();
      await waitForFastApi();
    })().finally(() => {
      globalThis.__arxFastApiBootPromise = undefined;
    });
  }

  await globalThis.__arxFastApiBootPromise;
}

export function buildFastApiUrl(path: string): string {
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return `${FASTAPI_BASE_URL}${normalized}`;
}

export async function fetchFastApiJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetchFastApiResponse(path, init);
  if (!response.ok) {
    throw new Error(`FastAPI request failed (${response.status}): ${await response.text()}`);
  }
  return await response.json() as T;
}

export async function fetchFastApiResponse(path: string, init?: RequestInit): Promise<Response> {
  await ensureFastApiAvailable();
  try {
    return await fetch(buildFastApiUrl(path), {
      ...init,
      cache: 'no-store',
      duplex: init?.body ? 'half' : undefined,
    } as RequestInit & { duplex?: 'half' });
  } catch (error) {
    if (!shouldAutostartFastApi()) {
      throw new FastApiUnavailableError(error instanceof Error ? error.message : 'FastAPI request failed.');
    }
    await ensureFastApiAvailable();
    return fetch(buildFastApiUrl(path), {
      ...init,
      cache: 'no-store',
      duplex: init?.body ? 'half' : undefined,
    } as RequestInit & { duplex?: 'half' });
  }
}

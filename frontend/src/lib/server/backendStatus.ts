export class FastApiUnavailableError extends Error {
  constructor(message = 'FastAPI backend is unavailable.') {
    super(message);
    this.name = 'FastApiUnavailableError';
  }
}

export function isFastApiUnavailableError(error: unknown): error is FastApiUnavailableError {
  return error instanceof FastApiUnavailableError;
}

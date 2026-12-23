/**
 * Typed API client.
 *
 * One place that knows the wire format. Errors are normalised into `ApiError`
 * so components can render `error.message` without unwrapping a fetch failure,
 * an HTTP status and a JSON error body separately.
 */

import type {
  CallDetail,
  CallFilters,
  CallSummaryRow,
  Paginated,
  PipelineAnalytics,
} from './types';

const BASE_URL = (
  process.env.NEXT_PUBLIC_API_URL ?? 'http://localhost:8000'
).replace(/\/$/, '');

const API_PREFIX = '/api/v1';

/** Set when the deployment has AUTH_ENABLED=true. */
const API_KEY = process.env.NEXT_PUBLIC_API_KEY ?? '';

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
    readonly code: string = 'error',
    readonly context: Record<string, unknown> = {},
    readonly requestId: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
  }

  /** True for errors the user can fix by changing their input. */
  get isUserError(): boolean {
    return this.status >= 400 && this.status < 500;
  }
}

interface RequestOptions extends RequestInit {
  /** Abort the request after this many milliseconds. */
  timeoutMs?: number;
}

async function toApiError(response: Response): Promise<ApiError> {
  const requestId = response.headers.get('X-Request-ID');
  let code = `http_${response.status}`;
  let message = response.statusText || 'Request failed';
  let context: Record<string, unknown> = {};
  try {
    const body = await response.json();
    code = body.code ?? code;
    message = body.message ?? message;
    context = body.context ?? {};
  } catch {
    // Non-JSON error body (a proxy error page, say). Keep the status text.
  }
  return new ApiError(message, response.status, code, context, requestId);
}

/** Send a request and `read` the response, or throw an `ApiError`. */
async function send<T>(
  path: string,
  options: RequestOptions,
  read: (response: Response) => Promise<T>,
): Promise<T> {
  const { timeoutMs = 30_000, headers, ...rest } = options;

  const requestHeaders: Record<string, string> = { ...(headers as object) };
  if (API_KEY) requestHeaders['X-API-Key'] = API_KEY;

  // Without a timeout a hung backend leaves the UI spinning forever. `read` runs
  // under it too, because a response can also stall after its headers.
  const signal = AbortSignal.timeout(timeoutMs);
  try {
    const response = await fetch(`${BASE_URL}${path}`, {
      ...rest,
      headers: requestHeaders,
      signal,
    });
    if (!response.ok) throw await toApiError(response);
    return await read(response);
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (signal.aborted) throw new ApiError('The request timed out.', 0, 'timeout');
    throw new ApiError(
      `Could not reach the API at ${BASE_URL}. Is the backend running?`,
      0,
      'network_error',
    );
  }
}

function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  return send(path, options, async (response) =>
    response.status === 204 ? (undefined as T) : ((await response.json()) as T),
  );
}

function buildQuery(filters: CallFilters): string {
  const params = new URLSearchParams();
  if (filters.search) params.set('search', filters.search);
  // Repeated key, not a comma list — matches FastAPI's list query parsing.
  filters.band?.forEach((b) => params.append('band', b));
  params.set('page', String(filters.page ?? 1));
  params.set('page_size', String(filters.page_size ?? 20));
  return params.toString();
}

export const api = {
  listCalls(filters: CallFilters = {}): Promise<Paginated<CallSummaryRow>> {
    return request(`${API_PREFIX}/calls?${buildQuery(filters)}`);
  },

  getCall(id: string, includeTranscript = false): Promise<CallDetail> {
    return request(
      `${API_PREFIX}/calls/${encodeURIComponent(id)}` +
        `?include_transcript=${includeTranscript}`,
    );
  },

  createCall(payload: {
    title: string;
    transcript: string;
    owner?: string;
    tags?: string[];
  }): Promise<CallDetail> {
    return request(`${API_PREFIX}/calls`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
      timeoutMs: 60_000,
    });
  },

  uploadCall(file: File, title?: string, owner?: string): Promise<CallDetail> {
    const form = new FormData();
    form.append('file', file);
    if (title) form.append('title', title);
    if (owner) form.append('owner', owner);
    // Content-Type is omitted deliberately: the browser must set the
    // multipart boundary itself.
    return request(`${API_PREFIX}/calls/upload`, {
      method: 'POST',
      body: form,
      timeoutMs: 120_000,
    });
  },

  reanalyse(id: string): Promise<CallDetail> {
    return request(`${API_PREFIX}/calls/${encodeURIComponent(id)}/reanalyse`, {
      method: 'POST',
      timeoutMs: 60_000,
    });
  },

  deleteCall(id: string): Promise<void> {
    return request(`${API_PREFIX}/calls/${encodeURIComponent(id)}`, {
      method: 'DELETE',
    });
  },

  analytics(days = 30): Promise<PipelineAnalytics> {
    return request(`${API_PREFIX}/analytics/pipeline?days=${days}`);
  },

  /**
   * Fetched rather than linked: a plain `<a href>` cannot send the API key, so
   * the export returned 401 on every deployment with authentication on.
   */
  exportCsv(): Promise<{ csv: Blob; truncated: boolean }> {
    return send(
      `${API_PREFIX}/export/calls.csv`,
      { timeoutMs: 120_000 },
      async (response) => ({
        csv: await response.blob(),
        truncated: response.headers.get('X-Export-Truncated') === 'true',
      }),
    );
  },
};

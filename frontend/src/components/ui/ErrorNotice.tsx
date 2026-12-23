import { ApiError } from '@/lib/api';

/** Refusals that have nothing to do with what the user typed. */
const TITLES: Record<number, string> = {
  401: 'API key missing or wrong',
  403: 'This API key is not allowed to do that',
  404: 'Not found',
  429: 'Too many requests: wait a minute, then try again',
};

/**
 * Error display that distinguishes "you typed something wrong" from "the
 * system broke", and surfaces the request id so a user can quote it in a bug
 * report that is actually traceable in the server logs.
 */
export function ErrorNotice({
  error,
  onRetry,
}: {
  error: ApiError | Error;
  onRetry?: () => void;
}) {
  const api = error instanceof ApiError ? error : null;
  const critical = !api || !api.isUserError;

  return (
    <div
      className={`notice ${critical ? 'notice-critical' : 'notice-warning'}`}
      role="alert"
    >
      <strong>
        {critical
          ? 'Something went wrong'
          : (TITLES[api.status] ?? 'Check your input')}
      </strong>
      <p>{error.message}</p>
      {api?.requestId && (
        <p className="muted small">Request ID: {api.requestId}</p>
      )}
      {onRetry && (
        <button
          type="button"
          onClick={(e) => {
            // This button goes away with the notice, so hand the keyboard focus
            // to the page area around it first.
            e.currentTarget
              .closest<HTMLElement>('[tabindex="-1"]')
              ?.focus({ preventScroll: true });
            onRetry();
          }}
        >
          Retry
        </button>
      )}
    </div>
  );
}

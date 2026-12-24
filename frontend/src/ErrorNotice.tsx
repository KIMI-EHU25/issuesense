import { errorMessageFor, type UiError } from "./errors";

export default function ErrorNotice({
  error,
  onRetry,
}: {
  readonly error: UiError;
  readonly onRetry?: () => void;
}) {
  return (
    <div className="error-notice" role="alert">
      <p className="error-message">{errorMessageFor(error)}</p>
      <p className="error-code">Error code: {error.code}</p>
      {error.requestId ? <p className="request-id">Request ID: {error.requestId}</p> : null}
      {onRetry ? (
        <button type="button" className="retry-button" onClick={onRetry}>
          Try again
        </button>
      ) : null}
    </div>
  );
}

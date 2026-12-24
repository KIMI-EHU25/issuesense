import { errorMessageFor, type UiError } from "./errors";

export default function ErrorNotice({ error }: { readonly error: UiError }) {
  return (
    <div className="error-notice" role="alert">
      <p className="error-message">{errorMessageFor(error)}</p>
      <p className="error-code">Error code: {error.code}</p>
      {error.requestId ? <p className="request-id">Request ID: {error.requestId}</p> : null}
    </div>
  );
}

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import ErrorNotice from "./ErrorNotice";
import type { ErrorCode } from "./contracts";
import { ERROR_MESSAGES } from "./errors";

const CODES = Object.keys(ERROR_MESSAGES) as ErrorCode[];

describe("error messages", () => {
  it.each(CODES)("has a useful message for %s", (code) => {
    render(
      <ErrorNotice
        error={{ code, message: "raw server text", requestId: "req-77" }}
      />,
    );
    const alert = screen.getByRole("alert");
    expect(alert).toHaveTextContent(ERROR_MESSAGES[code]);
    expect(alert).toHaveTextContent(`Error code: ${code}`);
    expect(alert).toHaveTextContent("Request ID: req-77");
    expect(ERROR_MESSAGES[code].length).toBeGreaterThan(20);
  });

  it("covers all contract error codes", () => {
    expect(CODES).toHaveLength(11);
  });

  it("falls back to the server message for an unknown code", () => {
    render(<ErrorNotice error={{ code: "network_error", message: "Could not reach the API." }} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Could not reach the API.");
  });
});

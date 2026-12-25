import { render } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import InlineText, { splitInlineCode } from "./InlineText";

describe("inline text", () => {
  it("renders one or more code spans as code elements and keeps text around them", () => {
    const { container } = render(
      <InlineText text={"Pass `--no-cache` to `uv sync` before continuing."} />,
    );
    const code = Array.from(container.querySelectorAll("code.inline-code"));
    expect(code.map((node) => node.textContent)).toEqual(["--no-cache", "uv sync"]);
    expect(container.textContent).toBe("Pass --no-cache to uv sync before continuing.");
  });

  it("leaves an unmatched backtick as text and never inserts HTML", () => {
    const { container } = render(
      <InlineText text={"Use `<script>alert(1)</script>` then leave `open."} />,
    );
    const code = Array.from(container.querySelectorAll("code.inline-code"));
    expect(code.map((node) => node.textContent)).toEqual(["<script>alert(1)</script>"]);
    expect(container.querySelector("script")).toBeNull();
    expect(container.textContent).toBe("Use <script>alert(1)</script> then leave `open.");
  });

  it("supports longer backtick runs and returns plain text when no span is present", () => {
    expect(splitInlineCode("a `` b ` c `` d")).toEqual([
      { type: "text", text: "a " },
      { type: "code", text: " b ` c " },
      { type: "text", text: " d" },
    ]);
    expect(splitInlineCode("plain text")).toEqual([{ type: "text", text: "plain text" }]);
    expect(splitInlineCode("")).toEqual([]);
  });
});

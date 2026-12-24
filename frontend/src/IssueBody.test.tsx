import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import IssueBody, { splitBodyBlocks } from "./IssueBody";

describe("plain-text issue body", () => {
  it("splits fenced code from text without interpreting HTML", () => {
    const body = "Before <b>not bold</b>\n```python\nprint('<script>x</script>')\n```\nAfter";
    expect(splitBodyBlocks(body)).toEqual([
      { type: "text", text: "Before <b>not bold</b>" },
      { type: "code", text: "print('<script>x</script>')", language: "python" },
      { type: "text", text: "After" },
    ]);

    const { container } = render(<IssueBody body={body} />);
    expect(screen.getByText("Before <b>not bold</b>")).toBeInTheDocument();
    expect(screen.getByLabelText("Code block")).toHaveTextContent("print('<script>x</script>')");
    expect(container.querySelector("script")).toBeNull();
    expect(container.querySelector("b")).toBeNull();
  });

  it("treats an unclosed fence as code and an empty body as empty", () => {
    expect(splitBodyBlocks("text\n```\nunclosed")).toEqual([
      { type: "text", text: "text" },
      { type: "code", text: "unclosed", language: "" },
    ]);
    render(<IssueBody body={null} />);
    expect(screen.getByText("No body text is stored for this issue.")).toBeInTheDocument();
  });
});

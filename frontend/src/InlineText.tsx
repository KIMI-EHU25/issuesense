import type { ReactNode } from "react";

export type InlineTextPart =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "code"; readonly text: string };

/**
 * Split Markdown-style inline code spans into React text and code nodes.
 * Unmatched backticks stay as text. No HTML is interpreted.
 */
export function splitInlineCode(text: string): InlineTextPart[] {
  const parts: InlineTextPart[] = [];
  let cursor = 0;

  while (cursor < text.length) {
    const open = text.indexOf("`", cursor);
    if (open === -1) {
      parts.push({ type: "text", text: text.slice(cursor) });
      break;
    }
    let run = 1;
    while (text[open + run] === "`") {
      run += 1;
    }
    const closing = text.indexOf("`".repeat(run), open + run);
    if (closing === -1) {
      parts.push({ type: "text", text: text.slice(cursor) });
      break;
    }
    if (open > cursor) {
      parts.push({ type: "text", text: text.slice(cursor, open) });
    }
    parts.push({ type: "code", text: text.slice(open + run, closing).replace(/\n/g, " ") });
    cursor = closing + run;
  }

  return parts;
}

export default function InlineText({ text }: { readonly text: string }): ReactNode {
  return (
    <>
      {splitInlineCode(text).map((part, index) =>
        part.type === "code" ? (
          <code className="inline-code" key={`code-${index}`}>
            {part.text}
          </code>
        ) : (
          part.text
        ),
      )}
    </>
  );
}

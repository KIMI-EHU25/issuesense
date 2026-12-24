export type BodyBlock =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "code"; readonly text: string; readonly language: string };

const FENCE = /^\s*```(.*)$/;

export function splitBodyBlocks(body: string): BodyBlock[] {
  const lines = body.replace(/\r\n?/g, "\n").split("\n");
  const blocks: BodyBlock[] = [];
  const textLines: string[] = [];
  let codeLines: string[] | null = null;
  let language = "";

  function flushText() {
    if (textLines.length > 0) {
      blocks.push({ type: "text", text: textLines.join("\n") });
      textLines.length = 0;
    }
  }

  for (const line of lines) {
    const fence = FENCE.exec(line);
    if (codeLines !== null) {
      if (fence) {
        blocks.push({ type: "code", text: codeLines.join("\n"), language });
        codeLines = null;
        language = "";
      } else {
        codeLines.push(line);
      }
    } else if (fence) {
      flushText();
      codeLines = [];
      language = (fence[1] ?? "").trim().split(/\s+/)[0] ?? "";
    } else {
      textLines.push(line);
    }
  }
  if (codeLines !== null) {
    blocks.push({ type: "code", text: codeLines.join("\n"), language });
  } else {
    flushText();
  }
  return blocks;
}

export default function IssueBody({ body }: { readonly body: string | null | undefined }) {
  if (!body || body.trim() === "") {
    return <p className="issue-body-empty">No body text is stored for this issue.</p>;
  }
  const blocks = splitBodyBlocks(body);
  return (
    <div className="issue-body" role="group" aria-label="Issue body">
      {blocks.map((block, index) =>
        block.type === "code" ? (
          <div className="code-block-wrap" key={`code-${index}`}>
            {block.language ? <p className="code-language">{block.language}</p> : null}
            <pre className="code-block" role="group" aria-label="Code block">
              <code>{block.text}</code>
            </pre>
          </div>
        ) : (
          <p className="body-text" key={`text-${index}`}>
            {block.text}
          </p>
        ),
      )}
    </div>
  );
}

import type { ReactNode } from "react";

export function isGitHubUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return (
      url.protocol === "https:" &&
      url.hostname === "github.com" &&
      url.port === "" &&
      url.username === "" &&
      url.password === ""
    );
  } catch {
    return false;
  }
}

interface GitHubAnchorProps {
  readonly url: string;
  readonly children: ReactNode;
  readonly className?: string;
}

/**
 * Only https://github.com/ URLs become links. Everything else stays text, so a
 * javascript: or data: URL from issue text can never be inserted into an href.
 */
export function GitHubAnchor({ url, children, className }: GitHubAnchorProps): ReactNode {
  if (!isGitHubUrl(url)) {
    return <span className={className}>{children}</span>;
  }
  return (
    <a className={className} href={url} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  );
}

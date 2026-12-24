import { useEffect, useState } from "react";

import IssueView from "./IssueView";
import { issueRoute, parseRoute, type Route } from "./routing";
import SearchPage from "./SearchPage";

export default function App() {
  const [route, setRoute] = useState<Route>(() => parseRoute(window.location.hash));

  useEffect(() => {
    const sync = () => setRoute(parseRoute(window.location.hash));
    window.addEventListener("hashchange", sync);
    window.addEventListener("popstate", sync);
    return () => {
      window.removeEventListener("hashchange", sync);
      window.removeEventListener("popstate", sync);
    };
  }, []);

  useEffect(() => {
    document.title =
      route.kind === "issue"
        ? `Issue #${route.number} · IssueSense`
        : "IssueSense — local issue history";
  }, [route]);

  function openIssue(repository: string, number: number) {
    const hash = issueRoute(repository, number);
    window.history.pushState(null, "", hash);
    setRoute(parseRoute(hash));
  }

  function backToSearch() {
    window.history.pushState(null, "", "#/");
    setRoute({ kind: "search" });
  }

  return (
    <div className="page">
      <header className="page-header">
        <h1>IssueSense</h1>
        <p className="tagline">
          Find similar historical GitHub issues and see, with sources, what is known about their
          resolution.
        </p>
      </header>
      <main>
        <div hidden={route.kind === "issue"}>
          <SearchPage onOpenIssue={openIssue} />
        </div>
        {route.kind === "issue" ? (
          <IssueView
            repository={route.repository}
            number={route.number}
            onBack={backToSearch}
          />
        ) : null}
      </main>
      <footer className="page-footer">
        <p>
          Runs locally on 127.0.0.1. Issue text is untrusted data and is shown as plain text; links
          only point to github.com.
        </p>
      </footer>
    </div>
  );
}

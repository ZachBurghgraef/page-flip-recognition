## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for ZachBurghgraef/page-flip-recognition, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Multi-context: `GLOSSARY-MAP.md` points to the page-flip Project's glossary (repo root) and the ML Framework's (`packages/ml-framework/`), each beside its own `docs/adr/`. Project-independent code belongs in `packages/ml-framework/` (ADR 0005). See `docs/agents/domain.md`.

### Adding an Architecture

An Architecture subclasses `Architecture`, declares its name, Unit, input rank and default Search Space, builds its network from the input shape and number of outputs, and carries `@register_architecture`. Loss, optimizer and metrics are injected by the Project, never set by the Architecture. See `docs/agents/architectures.md`.

### Feature review pages

After a feature PR's review fixes land and before merge, the user reviews it on an HTML page that traces real data through the PR's own code. The agent that built the PR supplies the facts and artifacts; the main session builds and delivers the page. See `docs/agents/feature-review.md`.

### Parallel issues

To work several unblocked issues at once, the main session fans them out to background agents in worktrees, batches their `/tdd` seam questions to the user, and has them build, open PRs and report `/matt-code-review` findings for the user to choose from. This workflow is likely to change soon: confirm with the user that it still holds before following it. See `docs/agents/parallel-issues.md`.

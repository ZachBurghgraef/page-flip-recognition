## Agent skills

### Issue tracker

Issues and specs live in GitHub Issues for ZachBurghgraef/page-flip-recognition, managed with the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels (needs-triage, needs-info, ready-for-agent, ready-for-human, wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Multi-context: `GLOSSARY-MAP.md` points to the page-flip Project's glossary (repo root) and the ML Framework's (`packages/ml-framework/`), each beside its own `docs/adr/`. Project-independent code belongs in `packages/ml-framework/` (ADR 0005). See `docs/agents/domain.md`.

### Adding an Architecture

Put a new module in `packages/ml-framework/src/ml_framework/architectures/` (or a Project's own architectures package), subclass `Architecture`, set `name`, `unit` and `search_space`, implement `build_network(input_shape, <hyperparameters with defaults>)`, and decorate the class with `@register_architecture`. The training contract (loss, optimizer, metrics) comes from the base class; don't override it. `load_architectures(package)` finds the module by walking the package, and `test_architecture_registry.py` fails if the decorator is missing or the name is taken. A Project keeping its own Architectures adds the same `unregistered_architectures(package) == []` test for its package.

### Feature review pages

After a feature PR's review fixes land and before merge, the user reviews it on an HTML page that traces real data through the PR's own code. The agent that built the PR supplies the facts and artifacts; the main session builds and delivers the page. See `docs/agents/feature-review.md`.

### Parallel issues

To work several unblocked issues at once, the main session fans them out to background agents in worktrees, batches their `/tdd` seam questions to the user, and has them build, open PRs and report `/matt-code-review` findings for the user to choose from. This workflow is likely to change soon: confirm with the user that it still holds before following it. See `docs/agents/parallel-issues.md`.

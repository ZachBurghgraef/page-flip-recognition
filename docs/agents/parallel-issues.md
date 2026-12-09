# Working issues in parallel

> **Likely to change.** This records the workflow as of December 2026. Before following it, confirm with the user that it is still how they want to work.

The main session fans unblocked issues out to background agents, one per issue, and acts as the hub: it relays every question to the user, and the user makes every decision. Agents build; only the user merges.

## Steps

1. **Pick the issues.** Open issues labelled `ready-for-agent` with no open blockers (see `issue-tracker.md` for counting blockers). Leave out `needs-triage` and `needs-info` issues unless the user names them. Note which issues touch the same files: they will need a merge order.
   _Done when_ the user has agreed the list.

2. **Start one background agent per issue**, each in its own git worktree. Give every agent:
   - its branch, `agent/<issue>-<slug>`, made from `origin/organize/initial_mlflow` (the base branch for now, not `main`), and `uv sync`;
   - the absolute path of the main checkout's `data/` folder, read-only: it is gitignored, so worktrees don't have it. Agents never write into the main checkout;
   - where the issue text is out of date with the code, glossaries or ADRs, the current names and paths;
   - the phases below, and that it never merges, closes issues, or pushes to the base branch.
   _Done when_ every agent is running.

3. **Seams first, batched.** Each agent invokes `/tdd`, explores, and stops with its proposed seams (interface, what each catches and misses), open questions with a recommended answer, and conflicts between the issue and the code or ADRs. It writes no code. The main session waits for all agents, then puts every proposal to the user in one message, numbering each decision so the user can answer "yes except D7".
   _Done when_ the user has answered every decision.

4. **Build.** Send each agent its confirmed seams and decisions. It builds test-first, mutation-checks every new guard, keeps `ruff` and both test suites green, opens a PR into `organize/initial_mlflow` with the `pr` skill (body starting "Closes #N (targets organize/initial_mlflow, so close by hand after merge)"), and waits for CI.

5. **Review, report only.** The agent runs `/matt-code-review` with fixed point `origin/organize/initial_mlflow` and hands back the findings with suggested fixes, applying none. The main session summarises them per PR with a recommendation, separating real defects from polish, and the user picks. The agent applies the chosen fixes. Run another review round only when the user asks.
   _Done when_ the chosen fixes are pushed and CI is green.

6. **Feature review page.** For features that transform or measure data, follow `feature-review.md`: the agent saves the facts and artifacts; the main session builds the HTML page and delivers it.

7. **Merge and close.** The user merges. PRs into `organize/initial_mlflow` don't trigger "Closes #N", so the main session closes the issue by hand with a comment summarising what was delivered, then pulls the base branch. Tell agents whose PRs touch the same files to bring in the new base.

## Gotchas

- `gh issue view <n>` and `gh pr edit` fail on a GraphQL deprecation error. Read with `gh issue view <n> --json ...`; edit PR bodies with `gh api --method PATCH repos/<owner>/<repo>/pulls/<n> -F body=@file`.
- The user's git hook blocks force-pushes and `git branch -D`. To catch up with the base, merge it into the PR branch rather than rebasing.
- A PR the user merged and then reverted can't simply be merged again: start a new branch from the base, `git revert` the revert commit, then apply fixes, and open a new PR.
- Agents' throwaway Item Stores and artifacts go in their worktree's gitignored `outputs/`; scratch files are deleted when done.

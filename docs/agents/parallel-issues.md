# Working issues in parallel

The main session fans unblocked issues out to background agents, one agent and one PR per issue, and acts as the hub: it relays every question and review to the user, and the user makes every decision. Agents build; only the user merges.

This adapts `/implement-spec` with two changes: each agent opens its own PR into `organize/initial_mlflow` instead of merging into a shared integration branch, and agents build without invoking `/tdd` (they still write tests with the code).

## Steps

1. **Pick the issues.** Open issues labelled `ready-for-agent` with no open blockers (see `issue-tracker.md` for counting blockers). Leave out `needs-triage` and `needs-info` issues unless the user names them. Note which issues touch the same files: they will need a merge order.
   _Done when_ the user has agreed the list.

2. **Start one background agent per issue**, each in its own git worktree. Give every agent:
   - its issue number, read with `gh issue view <n> --json title,body,comments`;
   - its base: confirm the worktree's HEAD is the tip of `origin/organize/initial_mlflow` (the base branch for now, not `main`) and reset onto it if not, then branch `agent/<issue>-<slug>` and `uv sync`;
   - the absolute path of the main checkout's `data/` folder, read-only: it is gitignored, so worktrees don't have it. Agents write only inside their own worktree;
   - where the issue text is out of date with the code, glossaries or ADRs, the current names and paths;
   - the other issues in flight, so it knows the base will move under it;
   - steps 3 and 4 below, and that it leaves merging, closing issues and the base branch to the user and main session.
   _Done when_ every agent is running.

3. **Build and open the PR.** The agent builds the issue with tests alongside the code, mutation-checks every new guard, and keeps `ruff` and both test suites green. Before opening the PR it merges the latest `origin/organize/initial_mlflow` into its branch, then pushes and opens a PR into `organize/initial_mlflow` with the `pr` skill (body starting "Closes #N (targets organize/initial_mlflow, so close by hand after merge)").
   _Done when_ the PR is open and CI is green.

4. **Review, report only.** The agent runs `/matt-code-review` with fixed point `origin/organize/initial_mlflow`, applies none of the findings, and reports back the PR URL, a one-paragraph summary, and the findings as a numbered list, each with severity and a suggested fix.
   _Done when_ the report reaches the main session.

5. **The user picks fixes.** The main session summarises each PR's findings with a recommendation, separating real defects from polish, and numbers every finding so the user can answer "fix 1 and 3". It sends the chosen fixes back to the agent that built the PR. Run another review round only when the user asks.
   _Done when_ the chosen fixes are pushed and CI is green.

6. **Feature review page.** For features that transform or measure data, follow `feature-review.md`: the agent saves the facts and artifacts; the main session builds the HTML page and delivers it.

7. **Merge, close, clean up.** The user merges. PRs into `organize/initial_mlflow` don't trigger "Closes #N", so the main session closes the issue by hand with a comment summarising what was delivered and reports which issues that unblocks. It then pulls the base branch, removes the merged PR's worktree, and tells agents whose PRs touch the same files to merge in the new base.

## Gotchas

- `gh issue view <n>` and `gh pr edit` fail on a GraphQL deprecation error. Read with `gh issue view <n> --json ...`; edit PR bodies with `gh api --method PATCH repos/<owner>/<repo>/pulls/<n> -F body=@file`.
- The user's git hook blocks force-pushes and `git branch -D`. To catch up with the base, merge it into the PR branch rather than rebasing.
- A PR the user merged and then reverted can't simply be merged again: start a new branch from the base, `git revert` the revert commit, then apply fixes, and open a new PR.
- Agents' throwaway Item Stores and artifacts go in their worktree's gitignored `outputs/`; scratch files are deleted when done.

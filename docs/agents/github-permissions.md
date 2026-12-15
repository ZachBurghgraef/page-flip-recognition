# Agent permissions on GitHub

Goal: agents work on their own branches and open pull requests into branches a human made. Only a human merges into `main`.

```
main  ◀── you merge ── feature/x or dev  ◀── PR, you merge ── agent/<issue#>-<slug>
                       (you create these)                    (agents create and push these)
```

There are three layers. They add up; no single one is enough by itself.

| Layer | Where it lives | Stops | Status |
|---|---|---|---|
| 1. Claude Code hook | `~/.claude/hooks/block-dangerous-git.sh` (all projects on this machine) | Claude Code agents pushing anywhere but `agent/*`, merging PRs, editing rulesets | **Installed** |
| 2. Ruleset on `main` | GitHub repo settings | Anyone without admin pushing directly, force-pushing or deleting `main` | **Active** (ruleset `protect-main`, id 28876486) |
| 3. Separate agent identity | A second GitHub account or a GitHub App | Agents doing anything to human branches, enforced by GitHub | Later (`TODO.local.md`) |

Why layer 3 matters: until agents sign in as someone else, GitHub sees them as **you**. You're an admin, so whatever you can bypass, they can bypass. Layers 1 and 2 are guardrails against mistakes. Only layer 3 is a real security boundary.

---

## Layer 1: the Claude Code hook (installed)

Runs before every Bash command Claude Code issues. Exit code 2 blocks the command and tells the agent why.

- `git push`: allowed only when every target branch starts with `agent/`. A bare `git push` checks the current branch. Pushes with `--all`, `--mirror`, `--delete` or `:branch` are blocked.
- Always blocked: force pushes, `reset --hard`, `clean -f`, `branch -D`, `checkout .` / `restore .`, `gh pr merge`, `gh repo edit/delete`, `gh ruleset`, and `gh api` calls that touch rulesets, branch protection or collaborators.
- Allowed: `gh pr create`, so agents can open PRs.

To change the allowed prefix, edit `AGENT_PREFIX` at the top of the script.

Limit: the hook reads the command text. A command that merely *mentions* a blocked string (e.g. in a commit message) is also blocked. A script that pushes would get past it. It's a guardrail, not a security boundary.

---

## Layer 2: ruleset protecting `main` (you do this)

A ruleset is GitHub's current form of branch protection. This repo is public, so rulesets are free.

**What it does:** changes to `main` must go through a pull request; `main` can't be force-pushed or deleted. Repository admins (you) can bypass, so you can still push to `main` by hand.

### Option A: in the browser

1. Open the repo → **Settings** → **Rules** → **Rulesets** → **New ruleset** → **New branch ruleset**.
2. **Ruleset name:** `protect-main`. **Enforcement status:** Active.
3. **Bypass list** → **Add bypass** → **Repository admin** → set to **Always allow**.
4. **Target branches** → **Add target** → **Include default branch**.
5. Under **Rules**, tick:
   - **Restrict deletions**
   - **Block force pushes**
   - **Require a pull request before merging**, with **Required approvals** set to **0**. While agents use your account, their PRs are authored by you, and GitHub doesn't let you approve your own PRs. A value above 0 would make you bypass the rule on every merge.
6. **Create**.

### Option B: from this terminal

The hook blocks agents from doing this, so run it yourself. In Claude Code, type the `!` prefix so the output lands in the conversation:

```bash
! gh api --method POST repos/ZachBurghgraef/page-flip-recognition/rulesets --input - <<'EOF'
{
  "name": "protect-main",
  "target": "branch",
  "enforcement": "active",
  "conditions": { "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] } },
  "bypass_actors": [ { "actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always" } ],
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    { "type": "pull_request", "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": false,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false } }
  ]
}
EOF
```

`actor_id: 5` is GitHub's fixed ID for the Repository admin role.

### Check it worked

```bash
gh api repos/ZachBurghgraef/page-flip-recognition/rulesets --jq '.[] | {name, enforcement}'
```

The repo's **Settings → Rules → Rulesets** page should list `protect-main` as Active.

---

## Layer 3: a separate identity for agents (later)

Do this before letting agents run unattended, e.g. cloud agents or scheduled jobs.

### Choose an identity

| | Machine user | GitHub App |
|---|---|---|
| What it is | A second, ordinary GitHub account used only by agents | An app installed on the repo that acts as itself |
| Setup effort | Low: new account, invite, token | Higher: register the app, install it, generate short-lived tokens |
| Token | A fine-grained personal access token that you rotate by hand | Tokens that expire after an hour, minted from the app's private key |
| Good for | Getting started, local agents | Many repos, cloud or CI agents |

Start with a machine user. GitHub's terms allow one free machine account per person.

### Steps (machine user)

1. Create the account, e.g. `<you>-agent`, with its own email address.
2. In this repo: **Settings → Collaborators → Add people** → invite the account. On a personal repo, collaborators get **Write**, which is enough to push branches and open PRs. Accept the invite from the agent account.
3. Signed in as the agent account: **Settings → Developer settings → Fine-grained tokens → Generate**. Scope it to this repo with **Contents: Read and write**, **Pull requests: Read and write** and **Issues: Read and write**. Set an expiry date.
4. Widen the ruleset so it covers your branches as well as `main`. Edit `protect-main`, or add a second ruleset:
   - **Target branches:** default branch, `dev`, `feature/**`.
   - **Rule:** **Restrict updates** (and optionally **Restrict creations**), so only the bypass list can push to these branches.
   - **Bypass list:** Repository admin only. The agent account has Write, not Admin, so it can't bypass.
   
   GitHub now refuses any agent push or PR merge into human branches, while `agent/*` stays open.
5. Give agents the token **only when launching them**. Don't put it in a committed file:
   ```bash
   GH_TOKEN=<agent token> claude
   ```
   `gh` uses `GH_TOKEN` for API calls. If `gh auth setup-git` is configured, git pushes over HTTPS use it too.
6. Check from inside that session: `gh api user --jq .login` should print the agent account, not yours.

### What changes after layer 3

- PRs opened by agents show the agent account as author, so you can approve them, and **Required approvals** on `main` can go up to 1.
- The hook from layer 1 stays as a fast first check; GitHub does the real enforcement.

---

## Day-to-day workflow

1. You create `dev` or `feature/<topic>` from `main` and push it.
2. Pick an issue labelled `ready-for-agent` with no open blockers.
3. The agent branches `agent/<issue#>-<slug>` from your branch, commits, pushes and opens a PR with `--base feature/<topic>`.
4. You review (e.g. with the `matt-code-review` skill) and merge.
5. When `feature/<topic>` is ready, you open a PR into `main` and merge it yourself.

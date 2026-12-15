# Feature review pages

A **feature review page** is a self-contained HTML page that shows the user what a feature PR actually does, traced on real data through the PR branch's own code. It is part of reviewing a feature, alongside `/matt-code-review`: the code review checks the code, the page lets the user *see* the behaviour and spot problems the code review can't (a distorted image, a suspicious number, a flag that fires on everything).

## When

Build one when a feature PR's review fixes have landed and before the user merges it, if the user asks for one or the feature transforms or measures data (pipelines, profiles, splits, stores, training runs). A rename or pure refactor needs none.

Who does what: the agent that built the PR supplies the facts and artifacts (step 1); the main session builds and delivers the page (steps 2–5).

## Steps

1. **Gather from the PR branch.** In the PR's worktree, using its own `.venv`, run the real code on real data from the main checkout's `data/` (read-only). Save what the page needs to the worktree's gitignored `outputs/explainer/` (traces, profile JSON, embeddings, row metadata), and hand back: the concrete facts (each step's name, version, settings, output shape and value range on a real example), the public API signatures, and the absolute paths of the saved files.
   _Done when_ every number the page will show comes from running the PR's code, not from re-implementing it.

2. **Generate the page with a script.** Write a Python generator in the session scratchpad that reads the saved artifacts and writes one HTML file: images inlined as base64, data inlined as JSON, no CDN or network requests. Edit the generator and regenerate; never hand-edit the output.
   _Done when_ the page opens from a file with no network.

3. **Cover these sections**, skipping any that don't apply:
   1. **Who owns what.** The Project and the ML Framework as two lanes, from the Project's declaration to where the result is used (ADR 0005).
   2. **One real example, step by step.** An interactive step-through of a real Item through every stage of the feature, showing after each one: the data (image, table or chart), shape, type, value range and settings, plus a plain-English line on what the step does and why. Name the real file used.
   3. **Variation.** Where the feature is random or aggregates many Items: several real draws, or the real distribution, not one cherry-picked case.
   4. **What the feature refuses.** The checks and errors it enforces, shown as what goes in and what comes out.
   5. **Identity.** Where the feature has a hash or version: a playground where editing a setting changes the hash live, recomputed in the browser and matching the Python value when unchanged.
   6. **Downstream.** How the output feeds the next component (e.g. tensor shapes through the Architecture).
   7. **Public API.** The signatures a caller uses.
   8. **Worth noticing.** Findings from the real run that may need a decision (e.g. distortion, leakage, a flag that always fires), each stated with its consequence and the option it leaves open.
   _Done when_ every applicable section shows real output from step 1.

4. **Verify before delivering.**
   - Charts follow the `dataviz` skill (run its palette validator).
   - `node --check` the page's script.
   - Click through the page in jsdom (installed in the scratchpad, deleted afterwards): every control changes what it should, and no script errors.
   - Anything the browser recomputes (hashes, statistics) equals the Python value.
   - Look at the images: build a contact sheet and view it.
   _Done when_ each check has passed, not been reasoned about.

5. **Deliver.** Run `~/.local/bin/to-win <file>`: it copies the page to the user's Windows Downloads folder and opens it. Name it `<feature>-explainer.html`. Tell the user the Windows path, what each section shows, and the worth-noticing findings.

## Rules

- **Real data stays local.** The page holds real Frames, so it is never committed, published or uploaded: Downloads and the scratchpad only.
- **Style.** Match the existing pages: light background, system fonts, one column of numbered sections each with a one-paragraph lead, stage kinds colour-coded consistently, keyboard arrows for step-throughs. `data-pipeline-explainer.html` (PR #29) is the reference.
- **Say what's shown.** When a random step is shown applied with certainty for illustration, say so on the page, and show its real probability.

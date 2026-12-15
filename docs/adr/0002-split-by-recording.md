# Splits are judged by Recording; frame-level splits are allowed but flagged as leaking

Neighbouring Frames of one **Recording** are near-duplicates. The provider's `training/` and `testing/` folders share almost every Recording (63 of 65 flip Recordings and all 52 not-flip Recordings), so scores on `testing/` are too high; early models reached about 98% accuracy, which fits this leak. A Recording is identified by its label folder plus its file-name prefix: `flip/0005_*` and `notflip/0005_*` are different scenes. We keep a frame-level **Split** (the provider's) as its own **Dataset Variant** rather than hiding it, so the effect of the leak can be seen by comparing **Experiments** that differ only in that variant. Every **Dataset Profile** carries a **leakage flag** when any Recording appears in more than one set. A leaking variant can still produce a **Candidate**, but **Champions** are chosen by a person, so its score never wins by default. How Splits are drawn, and how a **Holdout** is named, is the ML Framework's rule (ADR 0006); this ADR is page-flip's choice to keep a leaking variant.

The provider's folders are recorded as the **Waves** `training` and `testing`. The first three variants, all using the same Frames: Frame unit with a **Holdout** of the Wave `testing`, opted in as a leaking Split; Frame unit with the default Split grouped by Recording; Recording unit with the default Split.

## Considered Options

- **Use the provider's split as the only split.** Matches the brief, but every score leaks.
- **Drop the provider's split entirely.** Hides the leak instead of showing how large it is.

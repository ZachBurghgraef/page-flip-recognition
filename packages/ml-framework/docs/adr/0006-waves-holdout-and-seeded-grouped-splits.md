# Splits are seeded and grouped by default; a Project can name a Holdout by Wave or opt into a leaking Split

Every **Record** names its **Wave**, a label the **Project** chooses. A Wave is unordered to the ML Framework; a Project that needs an order, such as one with continually arriving data, uses sortable values like timestamps. A **Split** always has a **Training set** and a **Test set**, and a **Validation set** when the **Dataset Profile** says there is enough data. A Project may name a **Holdout**: the Waves whose Items form the Test set. The other sets then come from the remaining Waves. With no Holdout, the Test set is drawn by a seeded split that is stratified by label and grouped by **Group** (scikit-learn's `StratifiedGroupKFold`) over all Items. An Item with no declared Group is its own Group.

What we guarantee is reproducibility, not stability. The same **Manifest** and seed always give the same Split, but a Group may land in a different set once the Manifest changes. A changed Manifest makes a new **Dataset Variant** anyway. To see how an old model does on new data, a Project builds a variant whose Holdout is the new Wave and scores the old **Candidate** on it; the ML Framework doesn't manage this.

A Split that puts one Group in more than one set leaks. The ML Framework flags it every time, and builds one only when the Project explicitly asks to allow it. That request is stored with the Dataset Variant. Keeping a leaking variant to measure the leak is therefore a Project decision (page-flip's is ADR 0002), not a Framework default.

## Considered Options

- **Assign each Group by a hash of its ID, so no Group ever moves when data is added.** This was the plan in #6. On small datasets it gives inexact, unbalanced set sizes (a 20% Test set over 65 Groups can land between about 15% and 25%), and reproducibility is enough because changed data makes a new variant.
- **A Holdout as a fourth set, shared across variants and managed by the ML Framework.** It adds a set alongside Training, Validation and Test, and makes the ML Framework track which Wave is newest. Naming the Test set by Wave covers the same need.
- **A "provider split" as its own concept.** A provider's division is a one-off. Labelling its folders as Waves and naming a Holdout covers it, with nothing specific to providers in the ML Framework.
- **`torch.utils.data.random_split`.** It ignores Groups, so every split it makes leaks.

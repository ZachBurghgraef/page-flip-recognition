# Cross-validation is not offered for training neural networks, until it is researched further

Neural-network training uses only **Split Strategies** with a **Validation set** share: the **Training set** fits weights, and the **Validation set** drives early stopping, checkpoint choice and the **Study**. An **Experiment** declaration that pairs `CrossValidation(k)` with a neural-network **Architecture** is refused when it is parsed, with an error that says why. Every Architecture says whether it is a neural network through its class attribute `neural_network`, which defaults to `True`. Every Architecture today builds a torch network, so every one is refused cross-validation. A **Dataset Variant**'s recommendation names no cross-validation `k`, and a Split Strategy with no Validation share can't train a neural network.

The cross-validation machinery from #11 stays, with its tests: `draw_folds`, `DatasetVariant.folds` and `fold_dataset`, the k-fold **Trial** loop, and the **Retrained Candidate**. Its tests declare a stand-in Architecture whose `neural_network` is `False`.

We chose this because a review of the literature on cross-validating neural networks left open questions that our implementation answers one way without evidence:

- **How many epochs the Retrained Candidate trains.** We use the median of the **Folds**' best epochs. The only direct ablation found (an MLP on tabular data) found that the best epoch of the fold-averaged validation curve beats each fold's own best epoch for a single refit. Nothing has tested the median. Whether to carry over epochs or optimizer steps to the larger refit set is also unresolved: the textbook treatment (Goodfellow et al., Algorithm 7.2) says there is no good way to know.
- **Retraining once or ensembling the fold models.** Textbooks and medical-imaging guides retrain once on all the data. nnU-Net, TabArena and Kaggle practice average the k fold models instead. In the same ablation, five models beat a single refit. No comparison exists for CNNs on images.
- **Seeding every fold the same.** Weight initialisation and data order each cause variance comparable to each other, often about half of what the split causes (Bouthillier et al.; Dodge et al.). With one seed, a Trial's score describes one seed's luck, and the Study can overfit to it.
- **Optimistic Trial scores.** Each Fold's best epoch is chosen on the Fold that then scores it. This is a selection bias of the kind Cawley & Talbot describe, made worse by noisy F1 on few **Groups** per Fold.

Deep-learning practice mostly validates on one fixed Validation set (Raschka; Goodfellow et al.). It is cheaper, by about k times, and it is what we know how to do correctly now. Cross-validation is the norm where data is small or grouped, and the same review supports our grouped Folds. So the decision is about evidence, not about cross-validation's worth.

This is a limit on what the **ML Framework** offers, not a **Project**'s policy (ADR 0005). The open questions are about the Framework's own machinery, not a Project's preferences. A Project still chooses its Split Strategy and whether to cross-validate a model the Framework offers it for. Whether an Architecture is a neural network is a fact about the Architecture, declared alongside its **Unit** and input rank.

Cross-validation is to be offered again:

- for classical models (Architectures that are not neural networks), once the ML Framework supports one: such an Architecture sets `neural_network = False`;
- for neural networks only after further research settles the questions above, which may change the epoch rule, the seeding or the Candidate.

## Considered Options

- **Delete the cross-validation code.** It is correct for what it does, grouped and leak-free, and classical models will need it. Deleting it would throw away tested work that would only be rebuilt later.
- **Keep offering it, with a warning.** A warning is easy to miss, and a person would compare a cross-validated Candidate's score against those of Candidates validated on a Validation set as if they were measured the same way.
- **Let a Project opt in, as it can opt into a leaking Split (ADR 0006).** A leaking Split is a known effect that a Project may want to measure. Here the Framework doesn't yet know how to cross-validate a neural network correctly, so there is nothing sound for a Project to opt into.
- **Tell a neural network apart by what `build_network` returns (`nn.Module`).** That needs the network built, which parsing a declaration doesn't do. Every Architecture returns one today anyway, so a declared attribute says the same thing more simply.

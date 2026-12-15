# ML Framework

The **Project**-independent machinery that Projects plug into: it stores **Items**, versions **Dataset Variants** and runs **Experiments**. Each **Project** keeps its own glossary for its own data and maps its terms onto these.

## Framework

**ML Framework**:
The **Project**-independent machinery for storing data, versioning **Dataset Variants** and running **Experiments**. **Projects** plug into it; it never names any one **Project**'s data.
_Avoid_: ML server, ML system, pipeline, platform

**Item**:
One stored data file that a **Dataset Variant** is built from, such as one image or one measurement file.
_Avoid_: sample, example, data point

**Group**:
A set of **Items** that must stay together in one set of a **Split**, because they are near-duplicates or otherwise not independent, such as the **Items** taken from one recording or one physical sample. An **Item** with no declared **Group** is its own **Group**.
_Avoid_: cluster, batch, sequence

**Item Store**:
Where a **Project** keeps each **Item** once, under the hash of its content. Each **Project** has its own. It is moved only as a whole, never in parts.
_Avoid_: frame store, file store, cache

**Quarantine**:
The part of an **Item Store** where a stored copy goes once its content no longer matches its hash. A copy in quarantine is kept for inspection, never used, and never overwritten.
_Avoid_: bad folder, trash, corrupt store

**Orphan**:
An **Item** in an **Item Store** that none of the **Manifests** being checked names. It may still belong to another **Dataset Variant**, so it is reported, never deleted.
_Avoid_: unused file, garbage, dangling Item

**Stray temp**:
A partly written file left in an **Item Store** by a write that never finished. It was never an **Item** and is safe to delete.
_Avoid_: partial Item, temp Item, leftover

**Corrupt Item**:
A stored copy whose content no longer matches its hash, because it was edited, cut short or damaged on disk. It goes to **Quarantine** and is written afresh from its source the next time it is stored.
_Avoid_: broken file, bad Item, invalid Item

**Unknown entry**:
Anything in an **Item Store** that is not an **Item**, such as a file not named by a hash, a link, or a file outside the folders Items are kept in. It is reported and left alone.
_Avoid_: junk, foreign file, stray file

**Duplicate**:
One of several stored copies of the same content under different names, such as the same bytes arriving once as `.jpg` and once as `.JPG`. Each copy is reported; none is removed.
_Avoid_: copy, clone, double

**Writable Item**:
A stored **Item** that is not read-only, as in an **Item Store** written before **Items** were protected. It is intact; storing it again makes it read-only.
_Avoid_: unprotected file, open Item

**Misplaced Item**:
A file named like an **Item** but kept where the **Item Store** never looks for that hash. It does not count as stored, so a **Manifest** that needs it finds it missing.
_Avoid_: lost Item, moved Item, wrong-folder file

**Record**:
One **Item**'s entry in a **Manifest**: its content hash and what is known about it, including its **Group**.
_Avoid_: row, entry, sample

**Manifest**:
The list of **Records** that defines a **Source Dataset** or **Dataset Variant**. Its hash is that dataset's identity.
_Avoid_: index, listing, catalogue

**Wave**:
A labelled portion of a **Source Dataset**'s **Items**, named by the **Project**, such as a top-up received later or one folder of a provider's own division. Every **Record** names its **Wave**.
_Avoid_: batch, delivery, intake, cohort, drop

## Data

**Unit**:
What one example in a **Dataset Variant** is: a single **Item**, or a whole **Group**. Two variants with different **Units** are different datasets even when they hold the same **Items**, because they are counted and trained on differently.
_Avoid_: granularity, level, view

**Source Dataset**:
The **Items** exactly as received, labelled by **Wave**. **Items** are only ever added, never changed.
_Avoid_: raw data (when the versioned thing is meant), original dataset

**Dataset Variant**:
A separately tracked, versioned dataset derived from the **Source Dataset**, such as one with a different **Split** or with **Items** added or relabelled. It stays a draft until it is **finalized**: locked, logged, and kept indefinitely. Only finalized variants feed an **Experiment**; any further change makes a new variant.
_Avoid_: dataset version, processed data, copy

**Split**:
The assignment of every **Item** in a **Dataset Variant** to the **Training set**, **Validation set** or **Test set**. A **grouped Split** keeps every **Group** within one set; any other **Split** leaks.
_Avoid_: train/test folders

**Training set** / **Validation set** / **Test set**:
The **Test set** is carved off first and is unseen until a model is finished. The **Validation set** is taken out of what remains and drives early stopping, checkpoint choice and the **Study**. The **Training set** is the rest, and fits weights. Under cross-validation, the **Training set** and **Validation set** are pooled and divided into **Folds** instead; each **Fold** plays the **Validation set** in turn, and the **Validation set** as drawn plays no part of its own.
_Avoid_: using "val" and "test" interchangeably, evaluation set

**Fold**:
One of the k parts that cross-validation divides the pooled **Training set** and **Validation set** into, drawn seeded, stratified by label and grouped by **Group**, so no **Group** is in two **Folds** and the **Test set** is in none. Each **Trial** trains once per **Fold** from fresh weights: that **Fold** validates (early stopping and checkpoint choice), the others train. The **Trial**'s score is the mean of its **Folds**' best scores. Cross-validation is not offered for training a neural network, which every **Architecture** today is (ADR 0007), so no **Experiment** draws **Folds** for now.
_Avoid_: split (a **Split** is the three sets), partition, chunk

**Holdout**:
The **Waves** a **Project** names to form a **Split**'s **Test set**, instead of a Test share drawn at random by **Group**. A **Split** takes its **Test set** from exactly one of the two. With a **Holdout**, the **Split Strategy** gives only the **Training set** and **Validation set** shares of the remaining **Waves**, such as 70:10.
_Avoid_: fresh data, new-data set, a fourth set

**Split Strategy**:
The shape of a **Split**: each set's share, such as 70/10/20 or 60/20/20, or, with a **Holdout** giving the **Test set**, only the **Training set** and **Validation set** shares, such as 70:10. It is always chosen by a person; the **ML Framework** only recommends. Training a neural network takes a **Split Strategy** with a **Validation set** share: cross-validation is not offered for it (ADR 0007), so no **Fold** count is recommended or accepted. It stays for classical models, once the **ML Framework** supports them. The **Dataset Profile** says which shapes give every label enough examples, counted in the variant's **Unit**, in every set.
_Avoid_: split config, fold setup

**Dataset Profile**:
The measurements and flags computed for a **Dataset Variant** and stored with it: class balance, examples per set in its **Unit**, effective sample size, diversity, whether each **Split Strategy** is viable, an imbalance flag, and a leakage flag when any **Group** appears in more than one set.
_Avoid_: EDA (the activity, not the record), stats, report

**Imbalance**:
A **Dataset Variant** is imbalanced when any class's share, counted in its **Unit**, falls outside the even share (100% divided by the number of classes) by more than a set fraction of that share.
_Avoid_: lopsided, skew

**Data Pipeline**:
The ordered set of **Pipeline Stages** that turns raw **Items** into model inputs. It declares the input shape that every **Architecture** must accept.
_Avoid_: transform, processing pipeline

**Pipeline Stage**:
One independently versioned step of a **Data Pipeline**, which can be swapped or tuned without touching the other stages.
_Avoid_: transform, step, helper

**Source**:
The **Pipeline Stage** that reads one **Item** from storage. Every **Data Pipeline** has exactly one, and it comes first.
_Avoid_: loader, reader

**Preprocessing**:
A fixed **Pipeline Stage** that runs in every variant of a **Data Pipeline** and may change the shape of its input.
_Avoid_: transform, prep

**Augmentation**:
A random **Pipeline Stage** that runs only when fitting weights and never changes the shape of its input.
_Avoid_: transform, distortion

## Modeling

**Project**:
A research question worked on through many **Experiments**. It plugs its own data and choices into the **ML Framework**. **Experiments** are compared and a **Champion** is chosen at this level.
_Avoid_: application, workspace, MLflow experiment

**Architecture**:
A distinct model family, such as a U-Net versus a PSPNet. It takes its input shape from the **Data Pipeline** and declares its own **Search Space**, and whether it is a neural network. Every **Architecture** today is a network family; a classical model, one that is not a neural network, would be an **Architecture** too once the **ML Framework** supports one (ADR 0007). Adding or repeating layers of the same family changes a hyperparameter, not the **Architecture**.
_Avoid_: net, model (when the untrained design is meant)

**Search Space**:
The hyperparameter bounds an **Architecture** allows a **Study** to explore, including depth and width. It belongs to the **Architecture**, not to the training loop: each **Architecture** declares a default one, which an **Experiment** may narrow.
_Avoid_: param grid, objective params

**Experiment**:
One finalized **Dataset Variant**, one **Data Pipeline** and one **Architecture**, tuned together by a **Study**. It produces one model: its **Candidate**. Swapping any of the three makes a different **Experiment**.
_Avoid_: run config, run, MLflow experiment (when this is meant)

**Study**:
The hyperparameter search inside one **Experiment**, made up of **Trials**. Its best **Trial** is promoted automatically to become the **Experiment**'s **Candidate**.

**Trial**:
One training run of an **Experiment** with a single point from the **Search Space**. Individual **Trials** are working material, not results to keep.
_Avoid_: run (MLflow's word for the record of a Trial)

**Candidate**:
The model an **Experiment** produces: its **Study**'s best **Trial**, or under cross-validation, the **Retrained Candidate**. Every **Experiment** yields a **Candidate** by default; a person can mark one as a non-candidate to drop it from comparison.
_Avoid_: challenger, top-k, best trial

**Retrained Candidate**:
The **Candidate** of a cross-validated **Experiment**: the best **Trial**'s hyperparameters trained once more, from fresh weights, on every **Item** outside the **Test set**, for a fixed number of epochs the **Project** chooses a rule for from the **Folds**' best epochs. No **Validation set** is held out, so nothing stops it early. It is scored on the **Test set** like any **Candidate**. No neural-network **Experiment** has one for now: how many epochs it should train, and whether to retrain once or keep the **Folds**' models, are still open for neural networks (ADR 0007).
_Avoid_: final model, refit, best trial

**Champion**:
The **Candidate** a person picks as a **Project**'s model, after comparing **Candidates** across **Experiments**. It is never chosen automatically, so a leaky **Dataset Variant**'s high score can't win by default.
_Avoid_: production model, best model

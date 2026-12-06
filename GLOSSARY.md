# Page-flip recognition

Detects whether a phone-camera image of a document shows a page being flipped. The training setup is meant to work as a reusable model CI/CD loop: improve the data, retrain, validate, promote.

## Data

**Frame**:
A single image from a phone-camera recording of someone reading a document.
_Avoid_: picture, sample, image (when the domain thing is meant)

**Flip** / **Not-flip**:
The two labels a **Frame** can carry: a page is being turned, or it isn't.
_Avoid_: positive/negative, 1/0

**Recording**:
One phone-camera video that a run of consecutive **Frames** was cut from. Neighbouring **Frames** of a **Recording** are near-duplicates.
_Avoid_: video, clip, sequence

**Unit**:
What one example in a **Dataset Variant** is: a single **Frame**, or a whole **Recording**. Two variants with different **Units** are different datasets even when they hold the same **Frames**, because they are counted and trained on differently.
_Avoid_: granularity, level, view

**Source Dataset**:
The **Frames** exactly as received, including the provider's own training/testing folders. It is never modified.
_Avoid_: raw data (when the versioned thing is meant), original dataset

**Dataset Variant**:
A separately tracked, versioned dataset derived from the **Source Dataset**, such as one with a different **Split** or with **Frames** added or relabelled. It stays a draft until it is **finalized**: locked, logged, and kept indefinitely. Only finalized variants feed an **Experiment**; any further change makes a new variant.
_Avoid_: dataset version, processed data, copy

**Split**:
The assignment of every **Recording** in a **Dataset Variant** to the **Training set**, **Validation set** or **Test set**. The provider's split is one **Split**; the Recording-grouped split is another.
_Avoid_: train/test folders

**Training set** / **Validation set** / **Test set**:
The **Test set** is carved off first and is unseen until a model is finished. The **Validation set** is taken out of what remains and drives early stopping, checkpoint choice and the **Study**. The **Training set** is the rest, and fits weights.
_Avoid_: using "val" and "test" interchangeably, evaluation set

**Split Strategy**:
The shape of a **Split**: 70/10/20, 60/20/20, or **Training set** + **Test set** with cross-validation. It is always chosen by a person. The **Dataset Profile** says which shapes give every label enough examples, counted in the variant's **Unit**, in every set.
_Avoid_: split config, fold setup

**Dataset Profile**:
The measurements and flags computed for a **Dataset Variant** and stored with it: class balance, examples per set in its **Unit**, effective sample size, diversity, whether each **Split Strategy** is viable, an imbalance flag, and a leakage flag when any **Recording** appears in more than one set.
_Avoid_: EDA (the activity, not the record), stats, report

**Imbalance**:
A **Dataset Variant** is imbalanced when any class's share, counted in its **Unit**, falls outside the even share (100% divided by the number of classes) by more than a set fraction of that share.
_Avoid_: lopsided, skew

**Data Pipeline**:
The ordered set of **Pipeline Stages** that turns raw **Frames** into model inputs. It declares the input shape that every **Architecture** must accept.
_Avoid_: transform, processing pipeline

**Pipeline Stage**:
One independently versioned step of a **Data Pipeline**, which can be swapped or tuned without touching the other stages.
_Avoid_: transform, step, helper

## Modeling

**Project**:
A research question worked on through many **Experiments**, such as page-flip detection. **Experiments** are compared and a **Champion** is chosen at this level.
_Avoid_: workspace, MLflow experiment

**Architecture**:
A distinct network family, such as a U-Net versus a PSPNet. It takes its input shape from the **Data Pipeline** and declares its own **Search Space**. Adding or repeating layers of the same family changes a hyperparameter, not the **Architecture**.
_Avoid_: net, model (when the untrained design is meant)

**Search Space**:
The hyperparameter bounds an **Architecture** allows a **Study** to explore, including depth and width. It belongs to the **Architecture**, not to the training loop.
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
The model an **Experiment** produces: its **Study**'s best **Trial**. Every **Experiment** yields a **Candidate** by default; a person can mark one as a non-candidate to drop it from comparison.
_Avoid_: challenger, top-k, best trial

**Champion**:
The **Candidate** a person picks as a **Project**'s model, after comparing **Candidates** across **Experiments**. It is never chosen automatically, so a leaky **Dataset Variant**'s high score can't win by default.
_Avoid_: production model, best model

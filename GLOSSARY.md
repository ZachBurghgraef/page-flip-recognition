# Page-flip recognition

Detects whether a phone-camera image of a document shows a page being flipped. This **Project** plugs into the **ML Framework**; every term not defined here (Item, Group, Wave, Split, Holdout, Experiment, ...) is defined in [the ML Framework glossary](packages/ml-framework/GLOSSARY.md).

## Language

**Frame**:
This **Project**'s **Item**: a single image from a phone-camera recording of someone reading a document.
_Avoid_: picture, sample, image (when the domain thing is meant)

**Flip** / **Not-flip**:
The two labels a **Frame** can carry: a page is being turned, or it isn't.
_Avoid_: positive/negative, 1/0

**Recording**:
This **Project**'s **Group**: one phone-camera video that a run of consecutive **Frames** was cut from. Neighbouring **Frames** of a **Recording** are near-duplicates.
_Avoid_: video, clip, sequence

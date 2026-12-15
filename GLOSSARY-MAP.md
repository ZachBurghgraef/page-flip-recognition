# Glossary Map

## Contexts

- [Page-flip recognition](./GLOSSARY.md): the page-flip **Project**: Frames, their Flip / Not-flip labels, and Recordings
- [ML Framework](./packages/ml-framework/GLOSSARY.md): the Project-independent machinery: Items, Groups, Waves, Manifests, Splits, Experiments

## Relationships

- **Page-flip → ML Framework**: page-flip depends on the ML Framework, never the reverse (ADR 0005). Its **Frame** is the Framework's **Item**, its **Recording** is the Framework's **Group**, and its provider's `training/` and `testing/` folders are its **Waves**.

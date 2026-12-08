"""The ML Framework: Project-independent machinery that Projects plug into.

It stores Items, hashes Manifests and runs Experiments. It never imports a
Project or names any one Project's data (ADR 0005).
"""

import page_flip_recognition  # noqa: F401 - deliberate: CI must go red (#25)

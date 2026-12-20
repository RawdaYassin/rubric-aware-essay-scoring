"""Rubric-aware automated essay scoring research package.

T01 provides validated ELLIPSE loading, quality/leakage auditing, descriptive
EDA, human-rater linkage/privacy auditing and deterministic sampling utilities.
No inference code or LLM dependencies are part of this package stage.
"""

__version__ = "0.1.0"

from aes.config import ProjectPaths, get_paths

__all__ = ["ProjectPaths", "get_paths", "__version__"]

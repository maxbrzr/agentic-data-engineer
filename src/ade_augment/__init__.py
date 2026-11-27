"""ade_augment: the only way augment.py may augment training data.

See ``docs/dcat-ap-hub-interface.md`` (section 3) for the contract.
"""

from . import audio, image, tabular
from ._core import AUDIT_COLUMNS, AUDIT_NAME, Augmenter, Method, derive_seed

__version__ = "0.2.0"

__all__ = [
    "AUDIT_COLUMNS",
    "AUDIT_NAME",
    "Augmenter",
    "Method",
    "audio",
    "derive_seed",
    "image",
    "tabular",
]

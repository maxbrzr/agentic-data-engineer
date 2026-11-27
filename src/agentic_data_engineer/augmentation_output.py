"""Host-side check of the augmentation audit (``augmentation.csv``) an augmented run must contain."""

import csv
from pathlib import Path

from .contracts import AUGMENTATION_AUDIT_NAME

# Optional agent artifacts written only when --augment is enabled.
AUGMENTATION_PREVIEW_NAME = "augmentation_preview.png"


def augmentation_audit_error(output_dir: Path) -> str | None:
    """Check that the augmentation audit has a header and at least one entry."""
    path = output_dir / AUGMENTATION_AUDIT_NAME
    if not path.is_file():
        return f"{AUGMENTATION_AUDIT_NAME} is missing"
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.reader(stream, strict=True)
            header = next(rows, ())
            if any(cell.strip() for cell in header) and any(
                any(cell.strip() for cell in row) for row in rows
            ):
                return None
    except (OSError, UnicodeError, csv.Error):
        return f"{AUGMENTATION_AUDIT_NAME} is unreadable"
    return f"{AUGMENTATION_AUDIT_NAME} must contain a header and at least one audit entry"

"""Small validation helpers for SISSO output files."""

from __future__ import annotations

from pathlib import Path


def is_complete_output(path: str | Path) -> bool:
    """Return whether a SISSO.out file contains the normal completion footer."""

    output_path = Path(path)
    if not output_path.exists():
        return False
    return "Have a nice day" in output_path.read_text(encoding="utf-8", errors="replace")

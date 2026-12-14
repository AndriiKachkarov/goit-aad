"""Безпечний JSON writer для подій мультиагентної системи."""

from pathlib import Path
from typing import Any

from logger import write_trajectory


def write_mas_trajectory(
    runs: list[dict[str, Any]],
    path: Path,
) -> None:
    """Серіалізує MAS-траєкторію наявним безпечним JSON writer-ом."""
    write_trajectory(runs, path)

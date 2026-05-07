"""Execution helpers for external SISSO runs."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class SISSORunResult:
    """Files and process metadata from one SISSO run."""

    command: list[str]
    returncode: int
    work_dir: Path
    stdout_path: Path
    stderr_path: Path
    output_path: Path


def resolve_executable(executable: str) -> str:
    path = shutil.which(executable)
    if path is None:
        executable_path = Path(executable)
        if executable_path.exists():
            return str(executable_path)
        raise FileNotFoundError(
            f"SISSO executable {executable!r} was not found. Compile SISSO 3.5 "
            "separately and pass its path via executable=..."
        )
    return path


def run_sisso(
    *,
    work_dir: str | Path,
    executable: str = "SISSO",
    mpi_command: Sequence[str] | None = None,
    timeout: float | None = None,
    stdout_file: str = "SISSO.log",
    stderr_file: str = "SISSO.err",
) -> SISSORunResult:
    """Run the external SISSO executable in ``work_dir``."""

    work_path = Path(work_dir)
    command = [resolve_executable(executable)]
    if mpi_command is not None:
        command = list(mpi_command) + command

    stdout_path = work_path / stdout_file
    stderr_path = work_path / stderr_file
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(
            command,
            cwd=work_path,
            stdout=stdout,
            stderr=stderr,
            timeout=timeout,
            check=False,
        )

    output_path = work_path / "SISSO.out"
    if completed.returncode != 0:
        stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
        raise RuntimeError(
            f"SISSO failed with return code {completed.returncode}. "
            f"stderr: {stderr_text.strip()}"
        )
    if not output_path.exists():
        raise RuntimeError("SISSO finished without writing SISSO.out.")

    return SISSORunResult(
        command=command,
        returncode=completed.returncode,
        work_dir=work_path,
        stdout_path=stdout_path,
        stderr_path=stderr_path,
        output_path=output_path,
    )

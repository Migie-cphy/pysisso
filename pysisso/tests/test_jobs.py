import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import pysisso.jobs
from pysisso.jobs import resolve_executable, run_sisso


def test_resolve_executable_missing():
    with pytest.raises(FileNotFoundError, match="SISSO executable"):
        resolve_executable("definitely_missing_sisso_binary")


def test_run_sisso_writes_logs_and_requires_output(monkeypatch, tmp_path):
    def fake_run(command, cwd, stdout, stderr, timeout, check):
        Path(cwd, "SISSO.out").write_text(
            """
             Version SISSO.3.5, August, 2024.

  1D descriptor/model(y=sum(ci*di)+c0) :
================================================================================
     d001 = (feature_1)    feature_ID:000001

        coeff.(ci):     0.1000000000E+01
                c0:     0.0000000000E+00
    RMSE and MaxAE:     0.0000000000E+00    0.0000000000E+00
================================================================================
Have a nice day !
""",
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pysisso.jobs, "resolve_executable", lambda executable: "/bin/echo")
    monkeypatch.setattr(subprocess, "run", fake_run)

    result = run_sisso(work_dir=tmp_path, executable="SISSO")

    assert result.returncode == 0
    assert result.output_path.exists()
    assert result.stdout_path.name == "SISSO.log"
    assert result.stderr_path.name == "SISSO.err"


def test_run_sisso_raises_on_nonzero_return(monkeypatch, tmp_path):
    def fake_run(command, cwd, stdout, stderr, timeout, check):
        stderr.write("failed")
        return SimpleNamespace(returncode=2)

    monkeypatch.setattr(pysisso.jobs, "resolve_executable", lambda executable: "/bin/echo")
    monkeypatch.setattr(subprocess, "run", fake_run)

    with pytest.raises(RuntimeError, match="return code 2"):
        run_sisso(work_dir=tmp_path, executable="SISSO")

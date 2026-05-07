from dataclasses import replace

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import pysisso.sklearn
from pysisso.jobs import SISSORunResult
from pysisso.sklearn import SISSORegressor


def _write_linear_output(path):
    path.write_text(
        """
             Version SISSO.3.5, August, 2024.

  1D descriptor/model(y=sum(ci*di)+c0) :
================================================================================
     d001 = (feature_1)    feature_ID:000001

        coeff.(ci):     0.2000000000E+01
                c0:     0.1000000000E+01
    RMSE and MaxAE:     0.0000000000E+00    0.0000000000E+00
================================================================================
Have a nice day !
""",
        encoding="utf-8",
    )


def _patch_run(monkeypatch):
    def fake_run_sisso(work_dir, executable, mpi_command, timeout):
        _write_linear_output(work_dir / "SISSO.out")
        return SISSORunResult(
            command=["SISSO"],
            returncode=0,
            work_dir=work_dir,
            stdout_path=work_dir / "SISSO.log",
            stderr_path=work_dir / "SISSO.err",
            output_path=work_dir / "SISSO.out",
        )

    monkeypatch.setattr(pysisso.sklearn, "run_sisso", fake_run_sisso)


def test_sisso_regressor_fit_predict_with_dataframe(monkeypatch, tmp_path):
    _patch_run(monkeypatch)
    X = pd.DataFrame({"feature_1": [1.0, 2.0, 3.0]})
    y = np.array([3.0, 5.0, 7.0])

    estimator = SISSORegressor(work_dir=str(tmp_path))
    estimator.fit(X, y)

    assert estimator.is_fitted_ is True
    assert estimator.feature_names_in_.tolist() == ["feature_1"]
    assert estimator.coef_ == pytest.approx([2.0])
    assert estimator.intercept_ == pytest.approx(1.0)
    assert estimator.predict([[4.0], [5.0]]) == pytest.approx([9.0, 11.0])
    assert (tmp_path / "SISSO.in").exists()
    assert (tmp_path / "train.dat").exists()


def test_sisso_regressor_rejects_wrong_predict_shape(monkeypatch, tmp_path):
    _patch_run(monkeypatch)
    estimator = SISSORegressor(work_dir=str(tmp_path)).fit([[1.0], [2.0]], [3.0, 5.0])

    with pytest.raises(ValueError, match="2 features"):
        estimator.predict([[1.0, 2.0]])


def test_sisso_regressor_is_sklearn_cloneable():
    estimator = SISSORegressor(desc_dim=2, nf_sis=[10, 20], executable="/tmp/SISSO")
    cloned = clone(estimator)

    assert cloned.desc_dim == 2
    assert cloned.nf_sis == [10, 20]
    assert cloned.executable == "/tmp/SISSO"


def test_sisso_regressor_pipeline_smoke(monkeypatch):
    _patch_run(monkeypatch)
    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("sisso", SISSORegressor(keep_work_dir=False)),
        ]
    )

    pipeline.fit(np.array([[1.0], [2.0], [3.0]]), np.array([3.0, 5.0, 7.0]))
    assert pipeline.predict([[4.0]]).shape == (1,)


def test_sisso_regressor_is_joblib_serializable(monkeypatch, tmp_path):
    _patch_run(monkeypatch)
    estimator = SISSORegressor(work_dir=str(tmp_path)).fit([[1.0], [2.0]], [3.0, 5.0])

    model_path = tmp_path / "model.joblib"
    joblib.dump(estimator, model_path)
    loaded = joblib.load(model_path)

    assert loaded.predict([[3.0]]) == pytest.approx([7.0])

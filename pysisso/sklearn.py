"""Scikit-learn estimator for SISSO 3.5 regression."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted

from pysisso.inputs import SISSOInput, TrainingData
from pysisso.jobs import run_sisso
from pysisso.outputs import SISSOOutput


class SISSORegressor(RegressorMixin, BaseEstimator):
    """Regression estimator backed by an external SISSO 3.5 executable."""

    def __init__(
        self,
        desc_dim: int = 1,
        ops: str = "(+)(-)",
        fcomplexity: int = 0,
        nf_sis: int | Sequence[int] = 20,
        method_so: str = "L0",
        fit_intercept: bool = True,
        metric: str = "RMSE",
        nmodel: int = 100,
        fstore: int = 1,
        fmax_min: float = 1e-3,
        fmax_max: float = 1e5,
        work_dir: str | None = None,
        keep_work_dir: bool = True,
        executable: str = "SISSO",
        mpi_command: Sequence[str] | None = None,
        timeout: float | None = None,
    ):
        self.desc_dim = desc_dim
        self.ops = ops
        self.fcomplexity = fcomplexity
        self.nf_sis = nf_sis
        self.method_so = method_so
        self.fit_intercept = fit_intercept
        self.metric = metric
        self.nmodel = nmodel
        self.fstore = fstore
        self.fmax_min = fmax_min
        self.fmax_max = fmax_max
        self.work_dir = work_dir
        self.keep_work_dir = keep_work_dir
        self.executable = executable
        self.mpi_command = mpi_command
        self.timeout = timeout

    def fit(self, X, y, sample_names: Sequence[str] | None = None):
        """Fit SISSO on single-target regression data."""

        feature_names = _feature_names(X)
        X_checked, y_checked = check_X_y(X, y, y_numeric=True, ensure_2d=True)
        if y_checked.ndim != 1:
            raise ValueError("Only single-target regression is supported.")

        self.n_features_in_ = X_checked.shape[1]
        self.feature_names_in_ = np.asarray(feature_names, dtype=object)

        training_data = TrainingData.from_arrays(
            X_checked,
            y_checked,
            feature_names=feature_names,
            sample_names=sample_names,
        )
        sisso_input = SISSOInput(
            nsample=training_data.nsample,
            nsf=training_data.nsf,
            desc_dim=self.desc_dim,
            fstore=self.fstore,
            ops=self.ops,
            fcomplexity=self.fcomplexity,
            fmax_min=self.fmax_min,
            fmax_max=self.fmax_max,
            nf_sis=self.nf_sis,
            method_so=self.method_so,
            fit_intercept=self.fit_intercept,
            metric=self.metric,
            nmodel=self.nmodel,
        )

        if self.work_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="pysisso_")
            work_path = Path(temp_dir.name)
        else:
            temp_dir = None
            work_path = Path(self.work_dir)
            work_path.mkdir(parents=True, exist_ok=True)

        training_data.write(work_path / "train.dat")
        sisso_input.write(work_path / "SISSO.in")

        run_result = run_sisso(
            work_dir=work_path,
            executable=self.executable,
            mpi_command=self.mpi_command,
            timeout=self.timeout,
        )
        sisso_output = SISSOOutput.from_file(run_result.output_path)

        self.sisso_input_ = sisso_input
        self.sisso_output_ = sisso_output
        self.run_result_ = run_result
        self.work_dir_ = str(work_path)
        self.model_ = sisso_output.model
        self.descriptors_ = self.model_.descriptors
        self.coef_ = self.model_.coefficients
        self.intercept_ = self.model_.intercept
        self.is_fitted_ = True

        if temp_dir is not None:
            if self.keep_work_dir:
                self._temp_dir = temp_dir
            else:
                temp_dir.cleanup()
                self._temp_dir = None
        else:
            self._temp_dir = None
        return self

    def predict(self, X):
        """Predict using the fitted SISSO model."""

        check_is_fitted(self, "is_fitted_")
        X_checked = check_array(X, ensure_2d=True)
        if X_checked.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {X_checked.shape[1]} features, but this estimator was fitted "
                f"with {self.n_features_in_} features."
            )
        frame = pd.DataFrame(X_checked, columns=list(self.feature_names_in_))
        return self.model_.predict(frame)


def _feature_names(X) -> list[str]:
    if isinstance(X, pd.DataFrame):
        return [str(column) for column in X.columns]
    X_array = np.asarray(X)
    if X_array.ndim != 2:
        raise ValueError("X must be a 2D array or pandas DataFrame.")
    return [f"feature_{idx}" for idx in range(1, X_array.shape[1] + 1)]

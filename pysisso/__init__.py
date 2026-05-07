"""Modern scikit-learn interface for SISSO 3.5."""

from pysisso.inputs import SISSOInput, TrainingData
from pysisso.jobs import SISSORunResult, run_sisso
from pysisso.outputs import SISSODescriptor, SISSOModel, SISSOOutput
from pysisso.sklearn import SISSORegressor

__all__ = [
    "SISSODescriptor",
    "SISSOInput",
    "SISSOModel",
    "SISSOOutput",
    "SISSORegressor",
    "SISSORunResult",
    "TrainingData",
    "run_sisso",
]

__version__ = "1.0.0"

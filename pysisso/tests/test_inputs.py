import numpy as np
import pandas as pd
import pytest

from pysisso.inputs import SISSOInput, TrainingData


def test_training_data_from_dataframe_preserves_feature_names():
    X = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    data = TrainingData.from_arrays(X, np.array([5.0, 6.0]), sample_names=["s1", "s2"])

    assert data.nsample == 2
    assert data.nsf == 2
    assert data.feature_names == ["a", "b"]
    text = data.to_string()
    assert "materials" in text
    assert "property" in text
    assert "a" in text
    assert "s1" in text


def test_training_data_rejects_multitarget_y():
    X = np.array([[1.0], [2.0]])
    y = np.array([[1.0, 2.0], [3.0, 4.0]])

    with pytest.raises(ValueError, match="Only single-target regression"):
        TrainingData.from_arrays(X, y)


def test_sisso_input_uses_sisso_35_keywords():
    sisso_input = SISSOInput(
        nsample=5,
        nsf=3,
        desc_dim=2,
        ops="(+)(-)(*)",
        fcomplexity=3,
        nf_sis=[10, 20],
        fstore=2,
        method_so="L0",
        nmodel=50,
    )

    text = sisso_input.to_string()
    assert "ptype=1" in text
    assert "fstore=2" in text
    assert "ops='(+)(-)(*)'" in text
    assert "fcomplexity=3" in text
    assert "nf_sis=10,20" in text
    assert "method_so='L0'" in text
    assert "nmodel=50" in text
    assert "opset" not in text
    assert "subs_sis" not in text

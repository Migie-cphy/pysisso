import numpy as np
import pandas as pd
import pytest

from pysisso.outputs import SISSODescriptor, SISSOOutput, scd


SISSO_35_OUT = """
             Version SISSO.3.5, August, 2024.
Read in data from SISSO.in
--------------------------------------------------------------------------------

  1D descriptor/model(y=sum(ci*di)+c0) :
================================================================================
     d001 = (feature_1)    feature_ID:000001

        coeff.(ci):     0.2000000000E+01
                c0:     0.1000000000E+01
    RMSE and MaxAE:     0.0000000000E+00    0.0000000000E+00
================================================================================

  2D descriptor/model(y=sum(ci*di)+c0) :
================================================================================
     d001 = (feature_1)    feature_ID:000001
     d002 = ((feature_2)^2)    feature_ID:000002

        coeff.(ci):     0.2000000000E+01   -0.5000000000E+00
                c0:     0.1000000000E+01
    RMSE and MaxAE:     0.1000000000E+00    0.2000000000E+00
================================================================================
Have a nice day !
"""


def test_parse_sisso_35_output_and_predict():
    output = SISSOOutput.from_string(SISSO_35_OUT)

    assert output.version_header == "Version SISSO.3.5, August, 2024."
    assert len(output.models) == 2
    assert [str(descriptor) for descriptor in output.model.descriptors] == [
        "(feature_1)",
        "((feature_2)^2)",
    ]
    assert output.model.coefficients == pytest.approx([2.0, -0.5])
    assert output.model.intercept == pytest.approx(1.0)
    assert output.model.rmse == pytest.approx(0.1)
    assert output.model.maxae == pytest.approx(0.2)

    X = pd.DataFrame({"feature_1": [1.0, 2.0], "feature_2": [2.0, 3.0]})
    assert output.model.predict(X) == pytest.approx([1.0, 0.5])


def test_descriptor_expression_supports_sisso_operators():
    descriptor = SISSODescriptor("((sin(feature_1))^-1+scd(feature_2))")
    X = pd.DataFrame({"feature_1": [np.pi / 2], "feature_2": [0.0]})

    assert descriptor.evaluate(X)[0] == pytest.approx(1.0 + scd(0.0))


def test_parse_rejects_output_without_model():
    with pytest.raises(ValueError, match="No SISSO descriptor/model block"):
        SISSOOutput.from_string("Version SISSO.3.5, August, 2024.")

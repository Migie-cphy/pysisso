pysisso
=======

``pysisso`` is a modern Python 3.11+ scikit-learn wrapper for the official
SISSO 3.5 executable.

The package does not bundle or compile SISSO. Compile SISSO separately from the
official repository, make the executable available on ``PATH`` as ``SISSO``, or
pass its path with ``executable=...``.

Basic usage
-----------

.. code-block:: python

    import numpy as np
    from pysisso import SISSORegressor

    X = np.array([[1.0], [2.0], [3.0]])
    y = np.array([3.0, 5.0, 7.0])

    model = SISSORegressor(
        desc_dim=1,
        ops="(+)(-)",
        fcomplexity=0,
        nf_sis=20,
        executable="SISSO",
    )
    model.fit(X, y)
    print(model.predict([[4.0]]))

Current scope
-------------

- Regression only.
- SISSO 3.5 input keywords, including ``ops``, ``fcomplexity``, ``funit``,
  ``nf_sis``, ``method_so``, and ``nmodel``.
- scikit-learn-style ``fit``/``predict``, cloning, pipelines, and serialization.
- SISSO is treated as an external executable.


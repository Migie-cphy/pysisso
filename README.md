# pysisso

`pysisso` is a modern Python 3.11+ scikit-learn wrapper for the official SISSO
3.5 executable.

The package does not bundle or compile SISSO. Compile SISSO separately from the
official repository, make the executable available on `PATH` as `SISSO`, or pass
its path with `executable=...`.

## Basic Usage

```python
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
```

## Current Scope

- Regression only.
- SISSO 3.5 input keywords, including `ops`, `fcomplexity`, `funit`, `nf_sis`, `method_so`, and `nmodel`.
- scikit-learn-style `fit`/`predict`, cloning, pipelines, and serialization.
- SISSO is treated as an external executable.

## Quickstart

This workflow assumes you compile SISSO on the Linux server first, then install and test `pysisso` against that executable.

1. Prepare Python and compiler environment.

Use any Python 3.11 environment manager. For conda:

```bash
conda create -n pysisso python=3.11 -y
conda activate pysisso
```

Load or install a Fortran MPI compiler. 

The required compiler command is `mpifort`. If your site exposes `mpiifort` or `mpif90` instead, use that command consistently below.

2. Compile SISSO.

Clone the official SISSO repository or use an existing checkout, then compile the executable from `SISSO/src`:

```bash
git clone https://github.com/rouyang2017/SISSO.git
cd SISSO/src
mkdir ~/bin
mpiifort -fp-model precise var_global.f90 libsisso.f90 DI.f90 FC.f90 FCse.f90 SISSO.f90 -o ~/bin/SISSO
export PATH="$HOME/bin:$PATH"
which SISSO
```

If the compiler reports MPI-related errors, check the official SISSO README for the compiler-specific notes. The SISSO source is not vendored by `pysisso`.

3. Install `pysisso`.

```bash
git clone git@github.com:Migie-cphy/pysisso.git
cd pysisso
pip install -e .
```

4. Run a real scikit-learn dataset test.

This test uses the built-in diabetes regression dataset from scikit-learn. It is
small, deterministic, and does not require network access.

```bash
python - <<'PY'
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from pysisso import SISSORegressor

sisso = shutil.which("SISSO")
if sisso is None:
    raise RuntimeError('SISSO executable not found. Run: export PATH="$HOME/bin:$PATH"')

data = load_diabetes(as_frame=True)
X = data.data[["bmi", "s5", "bp", "s1"]]
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X.iloc[:120],
    y.iloc[:120],
    test_size=0.25,
    random_state=0,
)

run_dir = Path("sisso_diabetes_run")
model = SISSORegressor(
    desc_dim=2,
    ops="(+)(-)(*)(/)(^2)(sqrt)(log)",
    fcomplexity=2,
    nf_sis=50,
    nmodel=20,
    work_dir=str(run_dir),
    keep_work_dir=True,
    executable=sisso,
    timeout=300,
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

print("SISSO executable:", sisso)
print("work_dir:", model.work_dir_)
print("descriptors:", [str(d) for d in model.descriptors_])
print("coef:", model.coef_)
print("intercept:", model.intercept_)
print("R2:", r2_score(y_test, pred))
print("MAE:", mean_absolute_error(y_test, pred))
print("first 10 predictions:")
print(pd.DataFrame({"y_true": y_test.to_numpy(), "y_pred": pred}).head(10))

assert np.all(np.isfinite(pred))
assert len(pred) == len(y_test)
assert (run_dir / "SISSO.in").exists()
assert (run_dir / "train.dat").exists()
assert (run_dir / "SISSO.out").exists()

print("pysisso sklearn diabetes test passed.")
PY
```

One validated Linux-server run produced:

```text
descriptors: ['((bmi+s5)+s5)', '((bmi/bp)/s5)']
R2: 0.2855214500212161
MAE: 35.647991606637675
pysisso sklearn diabetes test passed.
```

The exact descriptor can change if SISSO is compiled with different floating
point options or MPI/compiler versions. Treat this as a smoke test for end-to-end
execution, not as a benchmark.

## Troubleshooting

- `FileNotFoundError: SISSO executable ... was not found`: add the compiled binary directory to `PATH` or pass `executable="/absolute/path/to/SISSO"`.
- SISSO compile fails: confirm `which mpifort` points to the intended MPI Fortran compiler and that the correct cluster module is loaded.
- `model.fit` fails after launching SISSO: inspect `sisso_smoke_run/SISSO.err` first, then `SISSO.log` and `SISSO.out`.
- For the diabetes test, inspect `sisso_diabetes_run/SISSO.err`, `SISSO.log`, and `SISSO.out`.
- Parser errors usually mean the output format differs from SISSO 3.5. Save the failing `SISSO.out` and add it as a new parser fixture before changing parser logic.

"""Parser and prediction objects for SISSO 3.5 output."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def scd(x):
    """Standard Cauchy distribution used by SISSO descriptors."""

    return 1.0 / (np.pi * (1.0 + x * x))


@dataclass(frozen=True)
class SISSODescriptor:
    """One SISSO descriptor expression."""

    expression: str
    feature_id: int | None = None

    def __str__(self) -> str:
        return self.expression

    def evaluate(self, X: pd.DataFrame) -> np.ndarray:
        env = {
            "np": np,
            "scd": scd,
            "X": X,
        }
        return np.asarray(eval(self.to_python_expression(), {"__builtins__": {}}, env))

    def to_python_expression(self) -> str:
        expr = self.expression.strip()
        tokens = _feature_tokens(expr)
        for token in sorted(tokens, key=len, reverse=True):
            expr = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", f"X[{token!r}]", expr)
        expr = expr.replace("exp-", "exp(-")
        expr = expr.replace("sin(", "np.sin(")
        expr = expr.replace("cos(", "np.cos(")
        expr = expr.replace("exp(", "np.exp(")
        expr = expr.replace("log(", "np.log(")
        expr = expr.replace("sqrt(", "np.sqrt(")
        expr = expr.replace("cbrt(", "np.cbrt(")
        expr = expr.replace("abs(", "np.abs(")
        expr = _replace_inverse(expr)
        expr = expr.replace("^", "**")
        return expr


@dataclass(frozen=True)
class SISSOModel:
    """Linear regression model selected by SISSO."""

    descriptors: list[SISSODescriptor]
    coefficients: np.ndarray
    intercept: float
    rmse: float | None = None
    maxae: float | None = None

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        y = np.full(len(X), self.intercept, dtype=float)
        for coefficient, descriptor in zip(self.coefficients, self.descriptors):
            y = y + coefficient * descriptor.evaluate(X)
        return y


@dataclass(frozen=True)
class SISSOOutput:
    """Parsed SISSO.out content."""

    version_header: str
    models: list[SISSOModel]
    raw_text: str

    @classmethod
    def from_file(cls, path: str | Path) -> "SISSOOutput":
        return cls.from_string(Path(path).read_text(encoding="utf-8"))

    @classmethod
    def from_string(cls, text: str) -> "SISSOOutput":
        lines = text.splitlines()
        version_header = next((line.strip() for line in lines if "Version SISSO" in line), "")
        blocks = _model_blocks(text)
        models = [_parse_model_block(block) for block in blocks]
        if not models:
            raise ValueError("No SISSO descriptor/model block found in SISSO.out.")
        return cls(version_header=version_header, models=models, raw_text=text)

    @property
    def model(self) -> SISSOModel:
        return self.models[-1]


def _feature_tokens(expression: str) -> set[str]:
    operators = {"sin", "cos", "exp", "log", "sqrt", "cbrt", "abs", "scd"}
    return {
        token
        for token in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expression)
        if token not in operators
    }


def _replace_inverse(expression: str) -> str:
    while ")^-1" in expression:
        end = expression.index(")^-1")
        depth = 0
        start = None
        for idx in range(end, -1, -1):
            if expression[idx] == ")":
                depth += 1
            elif expression[idx] == "(":
                depth -= 1
            if depth == 0:
                start = idx
                break
        if start is None:
            raise ValueError(f"Could not parse inverse operator in {expression!r}.")
        expression = expression[:start] + "1.0/" + expression[start:end + 1] + expression[end + 4 :]
    return expression


def _model_blocks(text: str) -> list[str]:
    pattern = re.compile(
        r"\n\s*\d+\s*D descriptor(?:/model\(y=sum\(ci\*di\)\+c0\))?\s*:\s*\n={80}\n.*?\n={80}",
        re.DOTALL,
    )
    return [match.group(0) for match in pattern.finditer(text)]


def _parse_model_block(block: str) -> SISSOModel:
    descriptors = []
    for match in re.finditer(r"d(\d+)\s*=\s*(.*?)\s+feature_ID:\s*(\d+)", block):
        descriptors.append(
            SISSODescriptor(
                expression=match.group(2).strip(),
                feature_id=int(match.group(3)),
            )
        )
    if not descriptors:
        raise ValueError("No descriptors found in SISSO model block.")

    coeff_match = re.search(r"coeff\.\(ci\):\s*(.+)", block)
    intercept_match = re.search(r"\bc0:\s*([-+0-9.Ee]+)", block)
    error_match = re.search(r"RMSE and MaxAE:\s*([-+0-9.Ee]+)\s+([-+0-9.Ee]+)", block)
    if coeff_match is None or intercept_match is None:
        raise ValueError("Could not parse SISSO coefficients or intercept.")

    coefficients = np.array([float(value) for value in coeff_match.group(1).split()], dtype=float)
    if len(coefficients) != len(descriptors):
        raise ValueError("Number of coefficients does not match number of descriptors.")

    rmse = maxae = None
    if error_match is not None:
        rmse = float(error_match.group(1))
        maxae = float(error_match.group(2))

    return SISSOModel(
        descriptors=descriptors,
        coefficients=coefficients,
        intercept=float(intercept_match.group(1)),
        rmse=rmse,
        maxae=maxae,
    )

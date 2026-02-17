import numpy as np
import pandas as pd

def psi(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """
    Population Stability Index (PSI) for one feature.
    Lower is better. Typical interpretation:
      <0.1 no drift, 0.1-0.25 moderate, >0.25 major
    """
    expected = pd.Series(expected).replace([np.inf, -np.inf], np.nan).dropna()
    actual = pd.Series(actual).replace([np.inf, -np.inf], np.nan).dropna()
    if expected.empty or actual.empty:
        return float("nan")

    quantiles = np.linspace(0, 1, buckets + 1)
    cuts = expected.quantile(quantiles).values
    cuts[0] = -np.inf
    cuts[-1] = np.inf

    e_counts = pd.cut(expected, bins=cuts, duplicates="drop").value_counts(normalize=True, sort=False).values
    a_counts = pd.cut(actual, bins=cuts, duplicates="drop").value_counts(normalize=True, sort=False).values


    # Avoid zeros
    e_counts = np.clip(e_counts, 1e-6, None)
    a_counts = np.clip(a_counts, 1e-6, None)

    return float(np.sum((a_counts - e_counts) * np.log(a_counts / e_counts)))

def psi_report(train_df: pd.DataFrame, new_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        rows.append({"feature": c, "psi": psi(train_df[c].values, new_df[c].values)})
    out = pd.DataFrame(rows).sort_values("psi", ascending=False)
    return out

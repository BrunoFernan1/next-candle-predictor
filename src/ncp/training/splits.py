"""Walk-forward mensal com purga.

Cada fold testa um mês do calendário e treina com tudo que vem antes dele, menos os
`purge` candles imediatamente anteriores ao mês (os targets deles olham para dentro do teste).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Fold:
    test_month: pd.Period
    train_idx: np.ndarray   # posições (iloc) no dataset
    test_idx: np.ndarray

    @property
    def test_start(self) -> pd.Timestamp:
        return self.test_month.start_time


def walk_forward_folds(datetimes: pd.Series, start_month: str, purge: int) -> list[Fold]:
    """datetimes ordenados; testa de start_month até o último mês presente."""
    dt = pd.Series(pd.to_datetime(datetimes)).reset_index(drop=True)
    if not dt.is_monotonic_increasing:
        raise ValueError("datetimes precisam estar ordenados")
    month = dt.dt.to_period("M")
    folds = []
    for m in pd.period_range(pd.Period(start_month, "M"), month.max(), freq="M"):
        test_idx = np.flatnonzero(month == m)
        if len(test_idx) == 0:
            continue
        train_end = max(0, test_idx[0] - purge)
        folds.append(Fold(m, np.arange(train_end), test_idx))
    return folds

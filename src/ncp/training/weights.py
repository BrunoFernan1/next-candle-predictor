"""Esquemas de peso no recente: sem peso, meia-vida exponencial ou janela deslizante."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ncp.config import get_settings

DAYS_PER_MONTH = 365.25 / 12


@dataclass(frozen=True)
class WeightScheme:
    kind: str          # "none" | "half_life" | "window"
    months: int = 0

    @property
    def name(self) -> str:
        return "sem_peso" if self.kind == "none" else f"{self.kind}_{self.months}m"

    def weights(self, train_datetimes: pd.Series, reference: pd.Timestamp) -> np.ndarray:
        """Peso de cada linha de treino em relação à data de referência (início do teste)."""
        age_days = (reference - pd.to_datetime(train_datetimes)).dt.total_seconds().to_numpy() / 86400
        if self.kind == "none":
            return np.ones(len(age_days))
        if self.kind == "half_life":
            return 0.5 ** (age_days / (self.months * DAYS_PER_MONTH))
        if self.kind == "window":
            start = reference - pd.DateOffset(months=self.months)
            return (pd.to_datetime(train_datetimes) >= start).to_numpy().astype(float)
        raise ValueError(self.kind)


def configured_schemes() -> list[WeightScheme]:
    cfg = get_settings()["weighting"]
    schemes = [WeightScheme("none")] if cfg["include_unweighted"] else []
    schemes += [WeightScheme("half_life", m) for m in cfg["half_life_months"]]
    schemes += [WeightScheme("window", m) for m in cfg["sliding_window_months"]]
    return schemes

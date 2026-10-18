"""Modelo MLflow único: recebe features e devolve P(alta) para cada horizonte.

É o que o app ao vivo carrega via models:/<nome>@champion.
"""
import mlflow
import numpy as np
import pandas as pd


class DirectionModel(mlflow.pyfunc.PythonModel):
    def __init__(self, models_by_horizon: dict, feature_columns: list[str], coverage_thresholds: dict):
        """coverage_thresholds: {horizonte: {cobertura: limiar de |p - 0.5|}} (medidos no walk-forward)."""
        self.models_by_horizon = models_by_horizon
        self.feature_columns = feature_columns
        self.coverage_thresholds = coverage_thresholds

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        X = model_input[self.feature_columns]
        return pd.DataFrame(
            {f"prob_up_{n}": np.asarray(m.predict_up(X), dtype=float) for n, m in self.models_by_horizon.items()},
            index=model_input.index,
        )
